#include <metal_stdlib>
using namespace metal;

struct block_q8_0 {
    half d;
    int8_t qs[32];
};

struct Dflash2ConcatParams {
    uint d4;
    uint m;
    uint tap_stride;
};

struct Dflash2CtxKvParams {
    uint pos0;
    uint m;
    uint capacity;
    float eps;
    float rope_theta;
};

struct Dflash2GemmParams {
    uint m;
    uint n;
    uint k;
};

struct Dflash2ConvParams {
    uint d;
    uint block_size;
    uint side;
    uint add_res;
};

struct Dflash2QkRopeParams {
    uint pos0;
    float eps;
    float rope_theta;
};

struct Dflash2AttnParams {
    uint pos0;
    uint capacity;
    float scale;
};

struct Dflash2TopkStage1Params {
    uint vocab;
    uint n_chunks;
};

struct Dflash2TopkStage2Params {
    uint n_cand;
};

struct Dflash2SelectorParams {
    uint k_draft;
    uint anchor_tok;
    float cap;
    float temperature;
};

inline float reduce_team8(float v) {
    v += simd_shuffle_xor(v, 4);
    v += simd_shuffle_xor(v, 2);
    v += simd_shuffle_xor(v, 1);
    return v;
}

inline float bf16_to_f32(ushort b) {
    return as_type<float>(uint(b) << 16);
}

kernel void dflash2_concat_taps_f32(
    constant Dflash2ConcatParams & p [[buffer(0)]],
    device const float4 * taps [[buffer(1)]],
    device float4 * out [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint total4 = 4u * p.d4;
    const uint i4 = gid.x;
    const uint tok = gid.y;
    if (i4 >= total4 || tok >= p.m) {
        return;
    }
    const uint tap_idx = i4 / p.d4;
    const uint c4 = i4 - tap_idx * p.d4;
    out[tok * total4 + i4] = taps[(tap_idx * p.tap_stride + tok) * p.d4 + c4];
}

kernel void dflash2_ctx_kv_store_f16(
    constant Dflash2CtxKvParams & p [[buffer(0)]],
    device const float * k_raw [[buffer(1)]],
    device const float * v_raw [[buffer(2)]],
    device const float * k_norm [[buffer(3)]],
    device half * k_cache [[buffer(4)]],
    device half * v_cache [[buffer(5)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    const uint kh = tgp.x;
    const uint tok = tgp.y;
    const uint src_base = (tok * 8u + kh) * 128u;
    const float k0 = k_raw[src_base + tid];
    const float k1 = k_raw[src_base + tid + 64u];
    const float v0 = v_raw[src_base + tid];
    const float v1 = v_raw[src_base + tid + 64u];

    const float sg_sq = simd_sum(k0 * k0 + k1 * k1);
    threadgroup float s_sq[2];
    if (lane == 0) {
        s_sq[sg] = sg_sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv = rsqrt((s_sq[0] + s_sq[1]) / 128.0f + p.eps);
    const float kn0 = k0 * inv * k_norm[tid];
    const float kn1 = k1 * inv * k_norm[tid + 64u];

    const uint pos = p.pos0 + tok;
    const float theta = float(pos) * pow(p.rope_theta, (-2.0f / 128.0f) * float(tid));
    const float c = cos(theta);
    const float s = sin(theta);
    const float kr0 = kn0 * c - kn1 * s;
    const float kr1 = kn0 * s + kn1 * c;

    const uint slot_pos = pos & (p.capacity - 1u);
    const uint dst_base = (kh * p.capacity + slot_pos) * 128u;
    k_cache[dst_base + tid] = half(kr0);
    k_cache[dst_base + tid + 64u] = half(kr1);
    v_cache[dst_base + tid] = half(v0);
    v_cache[dst_base + tid + 64u] = half(v1);
}

kernel void dflash2_build_block_input(
    constant uint & d [[buffer(0)]],
    device const float * anchor_normed [[buffer(1)]],
    device const float * mask_normed [[buffer(2)]],
    device float * out [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint c = gid.x;
    const uint row = gid.y;
    if (c >= d || row >= 8u) {
        return;
    }
    out[row * d + c] = (row == 0u) ? anchor_normed[c] : mask_normed[c];
}

inline void dflash2_q8_row_m8(
    uint m,
    uint n,
    uint k,
    uint row,
    device const block_q8_0 * weights,
    device const float4 * x4,
    device float * out,
    ushort tid,
    uint sub,
    threadgroup half4 s_x[8][64]
) {
    const uint nb = k >> 5;
    const uint k4 = k >> 2;
    const uint r_tid = tid >> 6;
    const uint c_tid = tid & 63u;
    const uint sx_base = sub << 3;
    const bool valid = row < n;
    device const block_q8_0 * w_row = valid ? (weights + ulong(row) * ulong(nb)) : weights;

    if (m <= 4u) {
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        for (uint b0 = 0; b0 < nb; b0 += 8u) {
            const uint base4 = b0 << 3;
            if (r_tid < m) {
                s_x[r_tid][c_tid] = half4(x4[r_tid * k4 + base4 + c_tid]) * 0.0625h;
            }
            if ((r_tid + 2u) < m) {
                s_x[r_tid + 2u][c_tid] = half4(x4[(r_tid + 2u) * k4 + base4 + c_tid]) * 0.0625h;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (valid) {
                device const block_q8_0 * blk = w_row + b0 + sub;
                const float d16 = float(blk->d) * 16.0f;
                device const char2 * q2 = (device const char2 *)blk->qs;
                half4 a0 = half4(0.0h), a1 = half4(0.0h), a2 = half4(0.0h), a3 = half4(0.0h);
                #pragma clang loop unroll(full)
                for (uint i = 0; i < 8; ++i) {
                    const char2 c0 = q2[2 * i];
                    const char2 c1 = q2[2 * i + 1];
                    const half4 w = half4(half(c0.x), half(c0.y), half(c1.x), half(c1.y));
                    const uint sx = sx_base + i;
                    a0 = fma(w, s_x[0][sx], a0);
                    a1 = fma(w, s_x[1][sx], a1);
                    a2 = fma(w, s_x[2][sx], a2);
                    a3 = fma(w, s_x[3][sx], a3);
                }
                s0 = fma(d16, float(a0.x + a0.y) + float(a0.z + a0.w), s0);
                s1 = fma(d16, float(a1.x + a1.y) + float(a1.z + a1.w), s1);
                s2 = fma(d16, float(a2.x + a2.y) + float(a2.z + a2.w), s2);
                s3 = fma(d16, float(a3.x + a3.y) + float(a3.z + a3.w), s3);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        s0 = reduce_team8(s0); s1 = reduce_team8(s1); s2 = reduce_team8(s2); s3 = reduce_team8(s3);
        if (valid && sub == 0) {
            out[row] = s0;
            if (1u < m) { out[n + row] = s1; }
            if (2u < m) { out[2u * n + row] = s2; }
            if (3u < m) { out[3u * n + row] = s3; }
        }
    } else {
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
        for (uint b0 = 0; b0 < nb; b0 += 8u) {
            const uint base4 = b0 << 3;
            s_x[r_tid][c_tid] = half4(x4[r_tid * k4 + base4 + c_tid]) * 0.0625h;
            s_x[r_tid + 2u][c_tid] = half4(x4[(r_tid + 2u) * k4 + base4 + c_tid]) * 0.0625h;
            if ((r_tid + 4u) < m) {
                s_x[r_tid + 4u][c_tid] = half4(x4[(r_tid + 4u) * k4 + base4 + c_tid]) * 0.0625h;
            }
            if ((r_tid + 6u) < m) {
                s_x[r_tid + 6u][c_tid] = half4(x4[(r_tid + 6u) * k4 + base4 + c_tid]) * 0.0625h;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (valid) {
                device const block_q8_0 * blk = w_row + b0 + sub;
                const float d16 = float(blk->d) * 16.0f;
                device const char2 * q2 = (device const char2 *)blk->qs;
                half4 a0 = half4(0.0h), a1 = half4(0.0h), a2 = half4(0.0h), a3 = half4(0.0h);
                half4 a4 = half4(0.0h), a5 = half4(0.0h), a6 = half4(0.0h), a7 = half4(0.0h);
                #pragma clang loop unroll(full)
                for (uint i = 0; i < 8; ++i) {
                    const char2 c0 = q2[2 * i];
                    const char2 c1 = q2[2 * i + 1];
                    const half4 w = half4(half(c0.x), half(c0.y), half(c1.x), half(c1.y));
                    const uint sx = sx_base + i;
                    a0 = fma(w, s_x[0][sx], a0); a1 = fma(w, s_x[1][sx], a1);
                    a2 = fma(w, s_x[2][sx], a2); a3 = fma(w, s_x[3][sx], a3);
                    a4 = fma(w, s_x[4][sx], a4); a5 = fma(w, s_x[5][sx], a5);
                    a6 = fma(w, s_x[6][sx], a6); a7 = fma(w, s_x[7][sx], a7);
                }
                s0 = fma(d16, float(a0.x + a0.y) + float(a0.z + a0.w), s0);
                s1 = fma(d16, float(a1.x + a1.y) + float(a1.z + a1.w), s1);
                s2 = fma(d16, float(a2.x + a2.y) + float(a2.z + a2.w), s2);
                s3 = fma(d16, float(a3.x + a3.y) + float(a3.z + a3.w), s3);
                s4 = fma(d16, float(a4.x + a4.y) + float(a4.z + a4.w), s4);
                s5 = fma(d16, float(a5.x + a5.y) + float(a5.z + a5.w), s5);
                s6 = fma(d16, float(a6.x + a6.y) + float(a6.z + a6.w), s6);
                s7 = fma(d16, float(a7.x + a7.y) + float(a7.z + a7.w), s7);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        s0 = reduce_team8(s0); s1 = reduce_team8(s1); s2 = reduce_team8(s2); s3 = reduce_team8(s3);
        s4 = reduce_team8(s4); s5 = reduce_team8(s5); s6 = reduce_team8(s6); s7 = reduce_team8(s7);
        if (valid && sub == 0) {
            out[row] = s0;
            out[n + row] = s1;
            out[2u * n + row] = s2;
            out[3u * n + row] = s3;
            out[4u * n + row] = s4;
            if (5u < m) { out[5u * n + row] = s5; }
            if (6u < m) { out[6u * n + row] = s6; }
            if (7u < m) { out[7u * n + row] = s7; }
        }
    }
}

kernel void dflash2_gemm_q8_small(
    constant Dflash2GemmParams & p [[buffer(0)]],
    device const block_q8_0 * weights [[buffer(1)]],
    device const float4 * x [[buffer(2)]],
    device float * out [[buffer(3)]],
    uint tgp [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    threadgroup half4 s_x[8][64];
    const uint team = lane >> 3;
    const uint sub = lane & 7u;
    const uint row = tgp * 16u + sg * 4u + team;
    dflash2_q8_row_m8(p.m, p.n, p.k, row, weights, x, out, tid, sub, s_x);
}

kernel void dflash2_qkv_q8_m8(
    constant uint & k [[buffer(0)]],
    device const block_q8_0 * wq [[buffer(1)]],
    device const block_q8_0 * wk [[buffer(2)]],
    device const block_q8_0 * wv [[buffer(3)]],
    device const float4 * x [[buffer(4)]],
    device float * out_q [[buffer(5)]],
    device float * out_k [[buffer(6)]],
    device float * out_v [[buffer(7)]],
    uint tgp [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    threadgroup half4 s_x[8][64];
    const uint team = lane >> 3;
    const uint sub = lane & 7u;
    const uint local = sg * 4u + team;
    device const block_q8_0 * w;
    device float * dst;
    uint row;
    uint mat_n;
    if (tgp < 256u) {
        w = wq; dst = out_q; row = tgp * 16u + local; mat_n = 4096u;
    } else if (tgp < 320u) {
        w = wk; dst = out_k; row = (tgp - 256u) * 16u + local; mat_n = 1024u;
    } else {
        w = wv; dst = out_v; row = (tgp - 320u) * 16u + local; mat_n = 1024u;
    }
    dflash2_q8_row_m8(8u, mat_n, k, row, w, x, dst, tid, sub, s_x);
}

kernel void dflash2_swiglu_q8_m8(
    constant Dflash2GemmParams & p [[buffer(0)]],
    device const block_q8_0 * w_gate [[buffer(1)]],
    device const block_q8_0 * w_up [[buffer(2)]],
    device const float4 * x [[buffer(3)]],
    device float * out [[buffer(4)]],
    uint tgp [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    threadgroup half4 s_x[8][64];
    const uint team = lane >> 3;
    const uint sub = lane & 7u;
    const uint row = tgp * 16u + sg * 4u + team;
    const bool valid = row < p.n;
    const uint nb = p.k >> 5;
    const uint k4 = p.k >> 2;
    const uint r_tid = tid >> 6;
    const uint c_tid = tid & 63u;
    const uint sx_base = sub << 3;
    device const block_q8_0 * wg_row = valid ? (w_gate + ulong(row) * ulong(nb)) : w_gate;
    device const block_q8_0 * wu_row = valid ? (w_up + ulong(row) * ulong(nb)) : w_up;

    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
    float g4 = 0.0f, g5 = 0.0f, g6 = 0.0f, g7 = 0.0f;
    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
    float u4 = 0.0f, u5 = 0.0f, u6 = 0.0f, u7 = 0.0f;

    for (uint b0 = 0; b0 < nb; b0 += 8u) {
        const uint base4 = b0 << 3;
        s_x[r_tid][c_tid] = half4(x[r_tid * k4 + base4 + c_tid]) * 0.0625h;
        s_x[r_tid + 2u][c_tid] = half4(x[(r_tid + 2u) * k4 + base4 + c_tid]) * 0.0625h;
        s_x[r_tid + 4u][c_tid] = half4(x[(r_tid + 4u) * k4 + base4 + c_tid]) * 0.0625h;
        s_x[r_tid + 6u][c_tid] = half4(x[(r_tid + 6u) * k4 + base4 + c_tid]) * 0.0625h;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (valid) {
            {
                device const block_q8_0 * blk = wg_row + b0 + sub;
                const float d16 = float(blk->d) * 16.0f;
                device const char2 * q2 = (device const char2 *)blk->qs;
                half4 a0 = half4(0.0h), a1 = half4(0.0h), a2 = half4(0.0h), a3 = half4(0.0h);
                half4 a4 = half4(0.0h), a5 = half4(0.0h), a6 = half4(0.0h), a7 = half4(0.0h);
                #pragma clang loop unroll(full)
                for (uint i = 0; i < 8; ++i) {
                    const char2 c0 = q2[2 * i];
                    const char2 c1 = q2[2 * i + 1];
                    const half4 w = half4(half(c0.x), half(c0.y), half(c1.x), half(c1.y));
                    const uint sx = sx_base + i;
                    a0 = fma(w, s_x[0][sx], a0); a1 = fma(w, s_x[1][sx], a1);
                    a2 = fma(w, s_x[2][sx], a2); a3 = fma(w, s_x[3][sx], a3);
                    a4 = fma(w, s_x[4][sx], a4); a5 = fma(w, s_x[5][sx], a5);
                    a6 = fma(w, s_x[6][sx], a6); a7 = fma(w, s_x[7][sx], a7);
                }
                g0 = fma(d16, float(a0.x + a0.y) + float(a0.z + a0.w), g0);
                g1 = fma(d16, float(a1.x + a1.y) + float(a1.z + a1.w), g1);
                g2 = fma(d16, float(a2.x + a2.y) + float(a2.z + a2.w), g2);
                g3 = fma(d16, float(a3.x + a3.y) + float(a3.z + a3.w), g3);
                g4 = fma(d16, float(a4.x + a4.y) + float(a4.z + a4.w), g4);
                g5 = fma(d16, float(a5.x + a5.y) + float(a5.z + a5.w), g5);
                g6 = fma(d16, float(a6.x + a6.y) + float(a6.z + a6.w), g6);
                g7 = fma(d16, float(a7.x + a7.y) + float(a7.z + a7.w), g7);
            }
            {
                device const block_q8_0 * blk = wu_row + b0 + sub;
                const float d16 = float(blk->d) * 16.0f;
                device const char2 * q2 = (device const char2 *)blk->qs;
                half4 a0 = half4(0.0h), a1 = half4(0.0h), a2 = half4(0.0h), a3 = half4(0.0h);
                half4 a4 = half4(0.0h), a5 = half4(0.0h), a6 = half4(0.0h), a7 = half4(0.0h);
                #pragma clang loop unroll(full)
                for (uint i = 0; i < 8; ++i) {
                    const char2 c0 = q2[2 * i];
                    const char2 c1 = q2[2 * i + 1];
                    const half4 w = half4(half(c0.x), half(c0.y), half(c1.x), half(c1.y));
                    const uint sx = sx_base + i;
                    a0 = fma(w, s_x[0][sx], a0); a1 = fma(w, s_x[1][sx], a1);
                    a2 = fma(w, s_x[2][sx], a2); a3 = fma(w, s_x[3][sx], a3);
                    a4 = fma(w, s_x[4][sx], a4); a5 = fma(w, s_x[5][sx], a5);
                    a6 = fma(w, s_x[6][sx], a6); a7 = fma(w, s_x[7][sx], a7);
                }
                u0 = fma(d16, float(a0.x + a0.y) + float(a0.z + a0.w), u0);
                u1 = fma(d16, float(a1.x + a1.y) + float(a1.z + a1.w), u1);
                u2 = fma(d16, float(a2.x + a2.y) + float(a2.z + a2.w), u2);
                u3 = fma(d16, float(a3.x + a3.y) + float(a3.z + a3.w), u3);
                u4 = fma(d16, float(a4.x + a4.y) + float(a4.z + a4.w), u4);
                u5 = fma(d16, float(a5.x + a5.y) + float(a5.z + a5.w), u5);
                u6 = fma(d16, float(a6.x + a6.y) + float(a6.z + a6.w), u6);
                u7 = fma(d16, float(a7.x + a7.y) + float(a7.z + a7.w), u7);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    g0 = reduce_team8(g0); u0 = reduce_team8(u0);
    g1 = reduce_team8(g1); u1 = reduce_team8(u1);
    g2 = reduce_team8(g2); u2 = reduce_team8(u2);
    g3 = reduce_team8(g3); u3 = reduce_team8(u3);
    g4 = reduce_team8(g4); u4 = reduce_team8(u4);
    g5 = reduce_team8(g5); u5 = reduce_team8(u5);
    g6 = reduce_team8(g6); u6 = reduce_team8(u6);
    g7 = reduce_team8(g7); u7 = reduce_team8(u7);
    if (valid && sub == 0) {
        out[row] = (g0 / (1.0f + exp(-g0))) * u0;
        out[p.n + row] = (g1 / (1.0f + exp(-g1))) * u1;
        out[2u * p.n + row] = (g2 / (1.0f + exp(-g2))) * u2;
        out[3u * p.n + row] = (g3 / (1.0f + exp(-g3))) * u3;
        out[4u * p.n + row] = (g4 / (1.0f + exp(-g4))) * u4;
        out[5u * p.n + row] = (g5 / (1.0f + exp(-g5))) * u5;
        out[6u * p.n + row] = (g6 / (1.0f + exp(-g6))) * u6;
        out[7u * p.n + row] = (g7 / (1.0f + exp(-g7))) * u7;
    }
}

kernel void dflash2_grouped_conv_f32(
    constant Dflash2ConvParams & p [[buffer(0)]],
    device const float * x [[buffer(1)]],
    device const float * delta [[buffer(2)]],
    device const float * base_kernel [[buffer(3)]],
    device float * out [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint c = gid.x;
    const uint r = gid.y;
    if (c >= p.d || r >= p.block_size) {
        return;
    }
    const uint num_groups = p.d >> 4;
    const uint g = c >> 4;
    const uint base_side_off = p.side * 2u * p.d;
    const uint delta_side_off = r * (4u * num_groups) + p.side * (2u * num_groups);

    const float coef0 = base_kernel[base_side_off + c] + delta[delta_side_off + g];
    float val = coef0 * x[r * p.d + c];
    if (r >= 1u) {
        const float coef1 = base_kernel[base_side_off + p.d + c] + delta[delta_side_off + num_groups + g];
        val = fma(coef1, x[(r - 1u) * p.d + c], val);
    }
    if (p.add_res != 0u) {
        out[r * p.d + c] += val;
    } else {
        out[r * p.d + c] = val;
    }
}

kernel void dflash2_qk_norm_rope_f32(
    constant Dflash2QkRopeParams & p [[buffer(0)]],
    device float * q [[buffer(1)]],
    device float * k [[buffer(2)]],
    device const float * q_norm [[buffer(3)]],
    device const float * k_norm [[buffer(4)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    const uint tok = tgp.y;
    const bool is_q = tgp.x < 32u;
    const uint h = is_q ? tgp.x : (tgp.x - 32u);
    device float * vec = is_q ? (q + (tok * 32u + h) * 128u) : (k + (tok * 8u + h) * 128u);
    device const float * nw = is_q ? q_norm : k_norm;

    const float x0 = vec[tid];
    const float x1 = vec[tid + 64u];
    const float sg_sq = simd_sum(x0 * x0 + x1 * x1);
    threadgroup float s_sq[2];
    if (lane == 0) {
        s_sq[sg] = sg_sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv = rsqrt((s_sq[0] + s_sq[1]) / 128.0f + p.eps);
    const float n0 = x0 * inv * nw[tid];
    const float n1 = x1 * inv * nw[tid + 64u];

    const uint pos = p.pos0 + tok;
    const float theta = float(pos) * pow(p.rope_theta, (-2.0f / 128.0f) * float(tid));
    const float c = cos(theta);
    const float s = sin(theta);
    vec[tid] = n0 * c - n1 * s;
    vec[tid + 64u] = n0 * s + n1 * c;
}

kernel void dflash2_block_attn_f16(
    constant Dflash2AttnParams & p [[buffer(0)]],
    device const float4 * q [[buffer(1)]],
    device const float4 * blk_k [[buffer(2)]],
    device const float4 * blk_v [[buffer(3)]],
    device const half4 * k_cache [[buffer(4)]],
    device const half4 * v_cache [[buffer(5)]],
    device float4 * out [[buffer(6)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    const uint head = tgp.x;
    const uint tok = tgp.y;
    const uint kv_head = head >> 2;
    const float4 q_val = q[(tok * 32u + head) * 32u + lane] * p.scale;
    device const half4 * k_head = k_cache + (kv_head * p.capacity) * 32u;
    device const half4 * v_head = v_cache + (kv_head * p.capacity) * 32u;

    const uint q_pos = p.pos0 + tok;
    const uint t_start = (q_pos >= p.capacity) ? (q_pos + 1u - p.capacity) : 0u;
    const uint n_ctx = p.pos0 - t_start;
    const uint total = n_ctx + 8u;

    float m_sg = -1.0e30f;
    float l_sg = 0.0f;
    float4 acc_sg = float4(0.0f);

    for (uint idx = sg; idx < total; idx += 4u) {
        float4 k_val;
        float4 v_val;
        if (idx < n_ctx) {
            const uint t = t_start + idx;
            const uint phys_t = t & (p.capacity - 1u);
            k_val = float4(k_head[phys_t * 32u + lane]);
            v_val = float4(v_head[phys_t * 32u + lane]);
        } else {
            const uint b = idx - n_ctx;
            const uint b_off = (b * 8u + kv_head) * 32u + lane;
            k_val = blk_k[b_off];
            v_val = blk_v[b_off];
        }
        const float logit = simd_sum(dot(q_val, k_val));
        const float new_m = (l_sg == 0.0f) ? logit : max(m_sg, logit);
        const float alpha = (l_sg == 0.0f) ? 0.0f : exp(m_sg - new_m);
        const float prob = exp(logit - new_m);
        acc_sg = fma(float4(prob), v_val, acc_sg * alpha);
        l_sg = l_sg * alpha + prob;
        m_sg = new_m;
    }

    threadgroup float s_m[4];
    threadgroup float s_l[4];
    threadgroup float4 s_acc[4][32];
    if (lane == 0) {
        s_m[sg] = m_sg;
        s_l[sg] = l_sg;
    }
    s_acc[sg][lane] = acc_sg;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0) {
        float m = -1.0e30f;
        for (uint s = 0; s < 4u; ++s) {
            if (s_l[s] > 0.0f) {
                m = max(m, s_m[s]);
            }
        }
        float total_l = 0.0f;
        float4 total_acc = float4(0.0f);
        for (uint s = 0; s < 4u; ++s) {
            if (s_l[s] > 0.0f) {
                const float c = exp(s_m[s] - m);
                total_l += s_l[s] * c;
                total_acc = fma(s_acc[s][lane], float4(c), total_acc);
            }
        }
        out[(tok * 32u + head) * 32u + lane] = total_acc / total_l;
    }
}

kernel void dflash2_topk16_stage1(
    constant Dflash2TopkStage1Params & p [[buffer(0)]],
    device const float * logits [[buffer(1)]],
    device float * part_val [[buffer(2)]],
    device uint * part_idx [[buffer(3)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    const uint chunk = tgp.x;
    const uint row = tgp.y;
    const uint base = chunk * 512u;
    const uint idx0 = base + tid;
    const uint idx1 = base + tid + 256u;
    device const float * lrow = logits + row * p.vocab;
    float v0 = (idx0 < p.vocab) ? lrow[idx0] : -1.0e30f;
    float v1 = (idx1 < p.vocab) ? lrow[idx1] : -1.0e30f;

    threadgroup float s_val[8];
    threadgroup uint s_idx[8];
    threadgroup uint s_win_idx;
    const uint dst_base = (row * p.n_chunks + chunk) * 16u;

    for (uint pick = 0; pick < 16u; ++pick) {
        const bool pick0 = (v0 > v1) || (v0 == v1 && idx0 < idx1);
        const float lv = pick0 ? v0 : v1;
        const uint li = pick0 ? idx0 : idx1;

        const float sg_max = simd_max(lv);
        const uint cand_i = (lv == sg_max) ? li : 0xFFFFFFFFu;
        const uint sg_idx = simd_min(cand_i);
        if (lane == 0) {
            s_val[sg] = sg_max;
            s_idx[sg] = sg_idx;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0) {
            float bv = s_val[0];
            uint bi = s_idx[0];
            for (uint s = 1u; s < 8u; ++s) {
                if (s_val[s] > bv || (s_val[s] == bv && s_idx[s] < bi)) {
                    bv = s_val[s];
                    bi = s_idx[s];
                }
            }
            part_val[dst_base + pick] = bv;
            part_idx[dst_base + pick] = bi;
            s_win_idx = bi;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (idx0 == s_win_idx) {
            v0 = -1.0e30f;
        } else if (idx1 == s_win_idx) {
            v1 = -1.0e30f;
        }
    }
}

kernel void dflash2_topk16_stage2(
    constant Dflash2TopkStage2Params & p [[buffer(0)]],
    device float * part_val [[buffer(1)]],
    device const uint * part_idx [[buffer(2)]],
    device uint * out_ids [[buffer(3)]],
    device float * out_vals [[buffer(4)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    const uint row = tgp.y;
    device float * vals = part_val + row * p.n_cand;
    device const uint * ids = part_idx + row * p.n_cand;

    threadgroup float s_val[8];
    threadgroup uint s_id[8];
    threadgroup uint s_pos[8];

    for (uint pick = 0; pick < 16u; ++pick) {
        float lv = -1.0e30f;
        uint lid = 0xFFFFFFFFu;
        uint lpos = 0xFFFFFFFFu;
        for (uint i = tid; i < p.n_cand; i += 256u) {
            const float v = vals[i];
            const uint id = ids[i];
            if (v > lv || (v == lv && id < lid)) {
                lv = v;
                lid = id;
                lpos = i;
            }
        }
        const float sg_max = simd_max(lv);
        const uint cand_id = (lv == sg_max) ? lid : 0xFFFFFFFFu;
        const uint win_id = simd_min(cand_id);
        const uint win_pos = simd_min((lv == sg_max && lid == win_id) ? lpos : 0xFFFFFFFFu);
        if (lane == 0) {
            s_val[sg] = sg_max;
            s_id[sg] = win_id;
            s_pos[sg] = win_pos;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0) {
            float bv = s_val[0];
            uint bid = s_id[0];
            uint bpos = s_pos[0];
            for (uint s = 1u; s < 8u; ++s) {
                if (s_val[s] > bv || (s_val[s] == bv && s_id[s] < bid)) {
                    bv = s_val[s];
                    bid = s_id[s];
                    bpos = s_pos[s];
                }
            }
            out_ids[row * 16u + pick] = bid;
            out_vals[row * 16u + pick] = bv;
            if (bpos < p.n_cand) {
                vals[bpos] = -1.0e30f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void dflash2_selector_walk(
    constant Dflash2SelectorParams & p [[buffer(0)]],
    device const float * h_proj [[buffer(1)]],
    device const uint * cand_ids [[buffer(2)]],
    device const float * unary_logits [[buffer(3)]],
    device const ushort * pred_codebook [[buffer(4)]],
    device const ushort * succ_codebook [[buffer(5)]],
    device const float * uniforms [[buffer(6)]],
    device uint * draft_tokens [[buffer(7)]],
    device float * draft_probs [[buffer(8)]],
    device float * q_rows [[buffer(9)]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    threadgroup float s_red[8];
    threadgroup float s_scores[16];
    threadgroup float s_exps[16];
    threadgroup uint s_next_tok;

    uint prev_tok = p.anchor_tok;
    for (uint step = 0; step < p.k_draft; ++step) {
        const float hp = h_proj[step * 256u + tid];
        const float a = bf16_to_f32(pred_codebook[ulong(prev_tok) * 256u + tid]);
        const float ah = a * hp;

        for (uint c = 0; c < 16u; ++c) {
            const uint cid = cand_ids[step * 16u + c];
            const float b = bf16_to_f32(succ_codebook[ulong(cid) * 256u + tid]);
            const float sg_sum = simd_sum(ah * b);
            if (lane == 0) {
                s_red[sg] = sg_sum;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0) {
                const float dot_v = s_red[0] + s_red[1] + s_red[2] + s_red[3]
                    + s_red[4] + s_red[5] + s_red[6] + s_red[7];
                const float raw = unary_logits[step * 16u + c] + dot_v;
                s_scores[c] = p.cap * precise::tanh(raw / p.cap);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (tid == 0) {
            float max_s = s_scores[0];
            uint best_c = 0u;
            for (uint c = 1u; c < 16u; ++c) {
                if (s_scores[c] > max_s) {
                    max_s = s_scores[c];
                    best_c = c;
                }
            }
            const float inv_t = (p.temperature > 0.0f) ? (1.0f / p.temperature) : 1.0f;
            float sum_e = 0.0f;
            for (uint c = 0; c < 16u; ++c) {
                const float e = exp((s_scores[c] - max_s) * inv_t);
                s_exps[c] = e;
                sum_e += e;
            }
            const float inv_e = 1.0f / sum_e;
            for (uint c = 0; c < 16u; ++c) {
                q_rows[step * 16u + c] = s_exps[c] * inv_e;
            }
            uint chosen = best_c;
            if (p.temperature > 0.0f) {
                const float u = uniforms[step];
                float cdf = 0.0f;
                chosen = 15u;
                for (uint c = 0; c < 16u; ++c) {
                    cdf += s_exps[c] * inv_e;
                    if (u < cdf) {
                        chosen = c;
                        break;
                    }
                }
            }
            const uint tok_id = cand_ids[step * 16u + chosen];
            s_next_tok = tok_id;
            draft_tokens[step] = tok_id;
            draft_probs[step] = s_exps[chosen] * inv_e;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prev_tok = s_next_tok;
    }
}
