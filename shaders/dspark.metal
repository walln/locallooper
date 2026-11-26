#include <metal_stdlib>
using namespace metal;

struct block_q8_0 {
    half d;
    int8_t qs[32];
};

struct DsparkCtxMixParams {
    uint d;
    uint m;
    uint tap_stride;
    uint tok_offset;
    float eps;
};

struct DsparkCtxKvParams {
    uint pos0;
    uint m;
    uint capacity;
    uint is_swa;
    float eps;
    float rope_theta;
};

struct DsparkGemmQ8Params {
    uint m;
    uint n;
    uint k;
};

struct DsparkQkRopeParams {
    uint pos0;
    float eps;
    float rope_theta;
};

struct DsparkAttnParams {
    uint pos0;
    uint capacity;
    uint is_swa;
    float scale;
};

struct DsparkMarkovJointParams {
    uint rank;
    uint d;
    uint step_row;
};

struct DsparkW2Params {
    uint vocab;
    uint rank;
    float cap;
};

struct DsparkStage2Params {
    uint n_partials;
    uint step_idx;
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

inline float4 bf16x4_to_f32x4(ushort4 b) {
    return float4(
        bf16_to_f32(b.x),
        bf16_to_f32(b.y),
        bf16_to_f32(b.z),
        bf16_to_f32(b.w)
    );
}

kernel void dspark_ctx_mix_norm_f32(
    constant DsparkCtxMixParams & p [[buffer(0)]],
    device const float4 * taps [[buffer(1)]],
    device const float * mix_w [[buffer(2)]],
    device const float4 * norm_w [[buffer(3)]],
    device float4 * out [[buffer(4)]],
    uint tok [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    if (tok >= p.m) {
        return;
    }
    const uint d4 = p.d >> 2;
    const uint tap_stride4 = p.tap_stride * d4;
    const uint src_tok = p.tok_offset + tok;
    const float w0 = mix_w[0];
    const float w1 = mix_w[1];
    const float w2 = mix_w[2];
    const float w3 = mix_w[3];

    float sq = 0.0f;
    for (uint i = tid; i < d4; i += 128u) {
        const float4 v0 = taps[0u * tap_stride4 + src_tok * d4 + i];
        const float4 v1 = taps[1u * tap_stride4 + src_tok * d4 + i];
        const float4 v2 = taps[2u * tap_stride4 + src_tok * d4 + i];
        const float4 v3 = taps[3u * tap_stride4 + src_tok * d4 + i];
        const float4 mixed = fma(float4(w0), v0, fma(float4(w1), v1, fma(float4(w2), v2, float4(w3) * v3)));
        out[tok * d4 + i] = mixed;
        sq += dot(mixed, mixed);
    }

    const float sg_sum = simd_sum(sq);
    threadgroup float s_red[4];
    if (lane == 0) {
        s_red[sg] = sg_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float total = s_red[0] + s_red[1] + s_red[2] + s_red[3];
    const float inv = rsqrt(total / float(p.d) + p.eps);
    for (uint i = tid; i < d4; i += 128u) {
        out[tok * d4 + i] = out[tok * d4 + i] * inv * norm_w[i];
    }
}

kernel void dspark_ctx_kv_store_f16(
    constant DsparkCtxKvParams & p [[buffer(0)]],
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

    const uint slot_pos = p.is_swa ? (pos & 1023u) : pos;
    const uint dst_base = (kh * p.capacity + slot_pos) * 128u;
    k_cache[dst_base + tid] = half(kr0);
    k_cache[dst_base + tid + 64u] = half(kr1);
    v_cache[dst_base + tid] = half(v0);
    v_cache[dst_base + tid + 64u] = half(v1);
}

kernel void dspark_build_block_input(
    constant uint & d [[buffer(0)]],
    device const float * anchor_normed [[buffer(1)]],
    device const ushort * mask_embd [[buffer(2)]],
    device float * out [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint c = gid.x;
    const uint row = gid.y;
    if (c >= d || row >= 8u) {
        return;
    }
    if (row == 0u) {
        out[c] = anchor_normed[c];
    } else {
        out[row * d + c] = bf16_to_f32(mask_embd[(row - 1u) * d + c]);
    }
}

kernel void dspark_gemm_q8_small(
    constant DsparkGemmQ8Params & p [[buffer(0)]],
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
    const bool valid = row < p.n;
    const uint nb = p.k >> 5;
    const uint k4 = p.k >> 2;
    const uint r_tid = tid >> 6;
    const uint c_tid = tid & 63u;
    const uint sx_base = sub << 3;
    device const block_q8_0 * w_row = valid ? (weights + ulong(row) * ulong(nb)) : weights;

    if (p.m <= 4u) {
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        for (uint b0 = 0; b0 < nb; b0 += 8u) {
            const uint base4 = b0 << 3;
            if (r_tid < p.m) {
                s_x[r_tid][c_tid] = half4(x[r_tid * k4 + base4 + c_tid]) * 0.0625h;
            }
            if ((r_tid + 2u) < p.m) {
                s_x[r_tid + 2u][c_tid] = half4(x[(r_tid + 2u) * k4 + base4 + c_tid]) * 0.0625h;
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
            if (1u < p.m) { out[p.n + row] = s1; }
            if (2u < p.m) { out[2u * p.n + row] = s2; }
            if (3u < p.m) { out[3u * p.n + row] = s3; }
        }
    } else {
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
        for (uint b0 = 0; b0 < nb; b0 += 8u) {
            const uint base4 = b0 << 3;
            s_x[r_tid][c_tid] = half4(x[r_tid * k4 + base4 + c_tid]) * 0.0625h;
            s_x[r_tid + 2u][c_tid] = half4(x[(r_tid + 2u) * k4 + base4 + c_tid]) * 0.0625h;
            if ((r_tid + 4u) < p.m) {
                s_x[r_tid + 4u][c_tid] = half4(x[(r_tid + 4u) * k4 + base4 + c_tid]) * 0.0625h;
            }
            if ((r_tid + 6u) < p.m) {
                s_x[r_tid + 6u][c_tid] = half4(x[(r_tid + 6u) * k4 + base4 + c_tid]) * 0.0625h;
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
                    a0 = fma(w, s_x[0][sx], a0);
                    a1 = fma(w, s_x[1][sx], a1);
                    a2 = fma(w, s_x[2][sx], a2);
                    a3 = fma(w, s_x[3][sx], a3);
                    a4 = fma(w, s_x[4][sx], a4);
                    a5 = fma(w, s_x[5][sx], a5);
                    a6 = fma(w, s_x[6][sx], a6);
                    a7 = fma(w, s_x[7][sx], a7);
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
            out[p.n + row] = s1;
            out[2u * p.n + row] = s2;
            out[3u * p.n + row] = s3;
            out[4u * p.n + row] = s4;
            if (5u < p.m) { out[5u * p.n + row] = s5; }
            if (6u < p.m) { out[6u * p.n + row] = s6; }
            if (7u < p.m) { out[7u * p.n + row] = s7; }
        }
    }
}

kernel void dspark_swiglu_q8_m8(
    constant DsparkGemmQ8Params & p [[buffer(0)]],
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

kernel void dspark_qk_norm_rope_f32(
    constant DsparkQkRopeParams & p [[buffer(0)]],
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
    const bool is_q = tgp.x < 24u;
    const uint h = is_q ? tgp.x : (tgp.x - 24u);
    device float * vec = is_q ? (q + (tok * 24u + h) * 128u) : (k + (tok * 8u + h) * 128u);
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

kernel void dspark_block_attn_f16(
    constant DsparkAttnParams & p [[buffer(0)]],
    device const float4 * q [[buffer(1)]],
    device const float4 * k_self [[buffer(2)]],
    device const float4 * v_self [[buffer(3)]],
    device const half4 * k_cache [[buffer(4)]],
    device const half4 * v_cache [[buffer(5)]],
    device float4 * out [[buffer(6)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    const uint head = tgp.x;
    const uint tok = tgp.y;
    const uint kv_head = head / 3u;
    const float4 q_val = q[(tok * 24u + head) * 32u + lane] * p.scale;
    device const half4 * k_head = k_cache + (kv_head * p.capacity) * 32u;
    device const half4 * v_head = v_cache + (kv_head * p.capacity) * 32u;

    const uint t_start = (p.is_swa && p.pos0 >= 1024u) ? (p.pos0 - 1024u) : 0u;
    float m_sg = -1.0e30f;
    float l_sg = 0.0f;
    float4 acc_sg = float4(0.0f);

    for (uint t = t_start + sg; t < p.pos0; t += 4u) {
        const uint phys_t = p.is_swa ? (t & 1023u) : t;
        const float4 k_val = float4(k_head[phys_t * 32u + lane]);
        const float logit = simd_sum(dot(q_val, k_val));
        const float new_m = (l_sg == 0.0f) ? logit : max(m_sg, logit);
        const float alpha = (l_sg == 0.0f) ? 0.0f : exp(m_sg - new_m);
        const float prob = exp(logit - new_m);
        const float4 v_val = float4(v_head[phys_t * 32u + lane]);
        acc_sg = fma(float4(prob), v_val, acc_sg * alpha);
        l_sg = l_sg * alpha + prob;
        m_sg = new_m;
    }

    for (uint s = sg; s < 8u; s += 4u) {
        const uint idx = (s * 8u + kv_head) * 32u + lane;
        const float4 k_val = k_self[idx];
        const float logit = simd_sum(dot(q_val, k_val));
        const float new_m = (l_sg == 0.0f) ? logit : max(m_sg, logit);
        const float alpha = (l_sg == 0.0f) ? 0.0f : exp(m_sg - new_m);
        const float prob = exp(logit - new_m);
        const float4 v_val = v_self[idx];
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
        for (uint s = 0; s < 4; ++s) {
            if (s_l[s] > 0.0f) {
                m = max(m, s_m[s]);
            }
        }
        float total_l = 0.0f;
        float4 total_acc = float4(0.0f);
        for (uint s = 0; s < 4; ++s) {
            if (s_l[s] > 0.0f) {
                const float c = exp(s_m[s] - m);
                total_l += s_l[s] * c;
                total_acc = fma(s_acc[s][lane], float4(c), total_acc);
            }
        }
        out[(tok * 24u + head) * 32u + lane] = total_acc / total_l;
    }
}

kernel void dspark_res_add_f32(
    constant uint & n4 [[buffer(0)]],
    device float4 * cur [[buffer(1)]],
    device const float4 * delta [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < n4) {
        cur[gid] += delta[gid];
    }
}

kernel void dspark_zero_f32(
    constant uint & n [[buffer(0)]],
    device float * dst [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < n) {
        dst[gid] = 0.0f;
    }
}

kernel void dspark_markov_joint_step(
    constant DsparkMarkovJointParams & p [[buffer(0)]],
    device const ushort4 * joint_proj [[buffer(1)]],
    device const float * joint_proj_b [[buffer(2)]],
    device const ushort4 * markov_w1 [[buffer(3)]],
    device const uint * prev_tok [[buffer(4)]],
    device const float4 * state [[buffer(5)]],
    device const float4 * hidden_block [[buffer(6)]],
    device const float4 * f_rnn [[buffer(7)]],
    device float * joint_out [[buffer(8)]],
    uint tgp [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    const uint team = lane >> 3;
    const uint sub = lane & 7u;
    const uint row = tgp * 8u + sg * 4u + team;
    if (row >= p.rank * 3u) {
        return;
    }
    const uint r4 = p.rank >> 2;
    const uint d4 = p.d >> 2;
    const uint width4 = 2u * r4 + 2u * d4;
    const uint prev_id = prev_tok[0];
    device const ushort4 * w_row = joint_proj + ulong(row) * ulong(width4);
    device const ushort4 * w1_row = markov_w1 + ulong(prev_id) * ulong(r4);
    device const float4 * hid_row = hidden_block + ulong(p.step_row) * ulong(d4);

    float sum = 0.0f;
    for (uint i = sub; i < r4; i += 8u) {
        sum += dot(bf16x4_to_f32x4(w_row[i]), state[i]);
    }
    w_row += r4;
    for (uint i = sub; i < r4; i += 8u) {
        sum += dot(bf16x4_to_f32x4(w_row[i]), bf16x4_to_f32x4(w1_row[i]));
    }
    w_row += r4;
    for (uint i = sub; i < d4; i += 8u) {
        sum += dot(bf16x4_to_f32x4(w_row[i]), hid_row[i]);
    }
    w_row += d4;
    for (uint i = sub; i < d4; i += 8u) {
        sum += dot(bf16x4_to_f32x4(w_row[i]), f_rnn[i]);
    }

    sum = reduce_team8(sum);
    if (sub == 0) {
        joint_out[row] = sum + joint_proj_b[row];
    }
}

kernel void dspark_markov_gru_update(
    constant uint & rank [[buffer(0)]],
    device const float * joint_out [[buffer(1)]],
    device float * state [[buffer(2)]],
    device float * latent [[buffer(3)]],
    ushort tid [[thread_index_in_threadgroup]]
) {
    if (tid >= rank) {
        return;
    }
    const float gate = 1.0f / (1.0f + exp(-joint_out[tid]));
    const float cand = precise::tanh(joint_out[rank + tid]);
    const float prev = state[tid];
    state[tid] = cand + gate * (prev - cand);
    latent[tid] = precise::tanh(joint_out[2u * rank + tid]);
}

kernel void dspark_markov_w2_stage1(
    constant DsparkW2Params & p [[buffer(0)]],
    device const ushort4 * markov_w2 [[buffer(1)]],
    device const float * markov_w2_b [[buffer(2)]],
    device const float * base_row [[buffer(3)]],
    device const float * latent [[buffer(4)]],
    device float * partial_val [[buffer(5)]],
    device uint * partial_idx [[buffer(6)]],
    device float * partial_sum_exp [[buffer(7)]],
    uint tgp [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    threadgroup float s_lat[256];
    s_lat[tid] = latent[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint team = lane >> 3;
    const uint sub = lane & 7u;
    const uint local_row = sg * 4u + team;
    const uint row = tgp * 32u + local_row;

    float val = -1.0e30f;
    uint idx = 0xFFFFFFFFu;
    if (row < p.vocab) {
        const uint r4 = p.rank >> 2;
        device const ushort4 * w_row = markov_w2 + ulong(row) * ulong(r4);
        float sum = 0.0f;
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 8; ++j) {
            const uint i = sub + j * 8u;
            const float4 lv = float4(
                s_lat[i * 4u + 0u],
                s_lat[i * 4u + 1u],
                s_lat[i * 4u + 2u],
                s_lat[i * 4u + 3u]
            );
            sum += dot(bf16x4_to_f32x4(w_row[i]), lv);
        }
        sum = reduce_team8(sum);
        if (sub == 0) {
            const float raw = base_row[row] + sum + markov_w2_b[row];
            val = p.cap * precise::tanh(raw / p.cap);
            idx = row;
        }
    }

    threadgroup float s_v[32];
    threadgroup uint s_i[32];
    if (sub == 0) {
        s_v[local_row] = val;
        s_i[local_row] = idx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0) {
        const float lv = s_v[lane];
        const uint li = s_i[lane];
        const float tg_max = simd_max(lv);
        const uint tg_idx = simd_min((lv == tg_max) ? li : 0xFFFFFFFFu);
        const float tg_se = simd_sum((li != 0xFFFFFFFFu) ? exp(lv - tg_max) : 0.0f);
        if (lane == 0) {
            partial_val[tgp] = tg_max;
            partial_idx[tgp] = tg_idx;
            partial_sum_exp[tgp] = tg_se;
        }
    }
}

kernel void dspark_markov_stage2(
    constant DsparkStage2Params & p [[buffer(0)]],
    device const float * partial_val [[buffer(1)]],
    device const uint * partial_idx [[buffer(2)]],
    device const float * partial_sum_exp [[buffer(3)]],
    device uint * prev_tok [[buffer(4)]],
    device uint * draft_tokens [[buffer(5)]],
    device float * draft_probs [[buffer(6)]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    float v = -1.0e30f;
    uint best_i = 0xFFFFFFFFu;
    for (uint i = tid; i < p.n_partials; i += 256u) {
        const float pv = partial_val[i];
        const uint pi = partial_idx[i];
        if (pv > v || (pv == v && pi < best_i)) {
            v = pv;
            best_i = pi;
        }
    }
    const float sg_max = simd_max(v);
    const uint sg_idx = simd_min((v == sg_max) ? best_i : 0xFFFFFFFFu);

    threadgroup float s_v[8];
    threadgroup uint s_i[8];
    threadgroup float s_global_m;
    threadgroup uint s_global_i;
    if (lane == 0) {
        s_v[sg] = sg_max;
        s_i[sg] = sg_idx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        float m = s_v[0];
        uint mi = s_i[0];
        for (uint k = 1; k < 8; ++k) {
            if (s_v[k] > m || (s_v[k] == m && s_i[k] < mi)) {
                m = s_v[k];
                mi = s_i[k];
            }
        }
        s_global_m = m;
        s_global_i = mi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float gm = s_global_m;
    float se = 0.0f;
    for (uint i = tid; i < p.n_partials; i += 256u) {
        se += partial_sum_exp[i] * exp(partial_val[i] - gm);
    }
    const float sg_se = simd_sum(se);
    if (lane == 0) {
        s_v[sg] = sg_se;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        float total_se = 0.0f;
        for (uint k = 0; k < 8; ++k) {
            total_se += s_v[k];
        }
        const uint mi = s_global_i;
        prev_tok[0] = mi;
        draft_tokens[p.step_idx] = mi;
        draft_probs[p.step_idx] = (total_se > 0.0f) ? (1.0f / total_se) : 0.0f;
    }
}
