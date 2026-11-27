#include <metal_stdlib>
using namespace metal;

struct block_af4_g64 {
    half scale;
    half bias;
    uchar qs[32];
};

struct Dflash2ConcatParams {
    uint d4;
    uint m;
    uint tap_stride;
    uint use_path;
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
    uint n_cols;
    uint n_chunks;
    uint leading;
    uint trailing;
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

inline float bf16_to_f32(ushort b) {
    return as_type<float>(uint(b) << 16);
}

kernel void dflash2_concat_taps_f32(
    constant Dflash2ConcatParams & p [[buffer(0)]],
    device const float4 * taps [[buffer(1)]],
    device float4 * out [[buffer(2)]],
    device const uint * path_rows [[buffer(3)]],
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
    const uint src_tok = (p.use_path != 0u) ? path_rows[tok] : tok;
    out[tok * total4 + i4] = taps[(tap_idx * p.tap_stride + src_tok) * p.d4 + c4];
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

inline void dflash2_af4_sg_m8(
    uint m,
    uint n,
    uint k,
    uint n0,
    uint tgp,
    device const block_af4_g64 * weights,
    device const float * x,
    device float * out,
    ushort tid,
    ushort sg,
    threadgroup half s_x[2][8][72],
    threadgroup half s_w[2][16][72],
    threadgroup float s_out[2][8][16]
) {
    simdgroup_float8x8 acc(0.0f);
    const uint nb = k >> 6;
    const uint pairs = nb >> 1;
    const uint b_start = ((((tgp * 40503u) & 0xFFFFu) * pairs) >> 16) << 1;
    const uint kh = tid >> 6;
    const uint lt = tid & 63u;
    const uint xr = lt >> 3;
    const uint xq = lt & 7u;
    const uint wr_loc = lt >> 2;
    const uint wq = lt & 3u;
    const uint wr = n0 + wr_loc;
    const uint sg_k = sg >> 1;
    const uint sg_c = (sg & 1u) << 3;

    for (uint step = 0; step < nb; step += 2u) {
        uint b0 = step + b_start;
        if (b0 >= nb) { b0 -= nb; }
        const uint b = b0 + kh;
        if (xr < m) {
            device const float4 * xp = (device const float4 *)(x + xr * k + (b << 6) + (xq << 3));
            const half4 h0 = half4(xp[0]);
            const half4 h1 = half4(xp[1]);
            const uint xo = xq << 3;
            s_x[kh][xr][xo + 0u] = h0.x;
            s_x[kh][xr][xo + 1u] = h0.y;
            s_x[kh][xr][xo + 2u] = h0.z;
            s_x[kh][xr][xo + 3u] = h0.w;
            s_x[kh][xr][xo + 4u] = h1.x;
            s_x[kh][xr][xo + 5u] = h1.y;
            s_x[kh][xr][xo + 6u] = h1.z;
            s_x[kh][xr][xo + 7u] = h1.w;
        } else {
            const uint xo = xq << 3;
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 8; ++i) {
                s_x[kh][xr][xo + i] = 0.0h;
            }
        }

        if (wr < n) {
            device const block_af4_g64 * blk = weights + ulong(wr) * ulong(nb) + b;
            const half sc = blk->scale;
            const half bs = blk->bias;
            device const uchar4 * q4 = (device const uchar4 *)blk->qs + (wq << 1);
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 2; ++j) {
                const uchar4 pk = q4[j];
                const half4 lo = fma(half4(pk & 0x0Fu), sc, bs);
                const half4 hi = fma(half4(pk >> 4), sc, bs);
                const uint lo_off = (wq << 3) + (j << 2);
                const uint hi_off = 32u + lo_off;
                s_w[kh][wr_loc][lo_off + 0u] = lo.x;
                s_w[kh][wr_loc][lo_off + 1u] = lo.y;
                s_w[kh][wr_loc][lo_off + 2u] = lo.z;
                s_w[kh][wr_loc][lo_off + 3u] = lo.w;
                s_w[kh][wr_loc][hi_off + 0u] = hi.x;
                s_w[kh][wr_loc][hi_off + 1u] = hi.y;
                s_w[kh][wr_loc][hi_off + 2u] = hi.z;
                s_w[kh][wr_loc][hi_off + 3u] = hi.w;
            }
        } else {
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 8; ++i) {
                s_w[kh][wr_loc][(wq << 3) + i] = 0.0h;
                s_w[kh][wr_loc][32u + (wq << 3) + i] = 0.0h;
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint k8 = 0; k8 < 64u; k8 += 8u) {
            simdgroup_half8x8 a_mat, b_mat;
            simdgroup_load(a_mat, &s_x[sg_k][0][k8], 72);
            simdgroup_load(b_mat, &s_w[sg_k][sg_c][k8], 72, 0, true);
            simdgroup_multiply_accumulate(acc, a_mat, b_mat, acc);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc, &s_out[sg_k][0][sg_c], 16);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < m * 16u) {
        const uint rr = tid >> 4;
        const uint cc = tid & 15u;
        if (n0 + cc < n) {
            out[rr * n + (n0 + cc)] = s_out[0][rr][cc] + s_out[1][rr][cc];
        }
    }
}

kernel void dflash2_gemm_af4_small(
    constant Dflash2GemmParams & p [[buffer(0)]],
    device const block_af4_g64 * weights [[buffer(1)]],
    device const float * x [[buffer(2)]],
    device float * out [[buffer(3)]],
    uint tgp [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half s_x[2][8][72];
    threadgroup half s_w[2][16][72];
    threadgroup float s_out[2][8][16];
    dflash2_af4_sg_m8(p.m, p.n, p.k, tgp * 16u, tgp, weights, x, out, tid, sg, s_x, s_w, s_out);
}

kernel void dflash2_qkv_af4_m8(
    constant uint & k [[buffer(0)]],
    device const block_af4_g64 * wq [[buffer(1)]],
    device const block_af4_g64 * wk [[buffer(2)]],
    device const block_af4_g64 * wv [[buffer(3)]],
    device const float * x [[buffer(4)]],
    device float * out_q [[buffer(5)]],
    device float * out_k [[buffer(6)]],
    device float * out_v [[buffer(7)]],
    uint tgp [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half s_x[2][8][72];
    threadgroup half s_w[2][16][72];
    threadgroup float s_out[2][8][16];
    device const block_af4_g64 * w;
    device float * dst;
    uint n0;
    uint mat_n;
    if (tgp < 256u) {
        w = wq; dst = out_q; n0 = tgp * 16u; mat_n = 4096u;
    } else if (tgp < 320u) {
        w = wk; dst = out_k; n0 = (tgp - 256u) * 16u; mat_n = 1024u;
    } else {
        w = wv; dst = out_v; n0 = (tgp - 320u) * 16u; mat_n = 1024u;
    }
    dflash2_af4_sg_m8(8u, mat_n, k, n0, tgp, w, x, dst, tid, sg, s_x, s_w, s_out);
}

kernel void dflash2_swiglu_af4_m8(
    constant Dflash2GemmParams & p [[buffer(0)]],
    device const block_af4_g64 * w_gate [[buffer(1)]],
    device const block_af4_g64 * w_up [[buffer(2)]],
    device const float * x [[buffer(3)]],
    device float * out [[buffer(4)]],
    uint tgp [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half s_x[8][72];
    threadgroup half s_w[2][16][72];
    threadgroup float s_out[2][8][16];

    simdgroup_float8x8 acc(0.0f);
    const uint n0 = tgp * 16u;
    const uint nb = p.k >> 6;
    const uint b_start = (((tgp * 40503u) & 0xFFFFu) * nb) >> 16;
    const uint xr = tid >> 4;
    const uint xq = tid & 15u;
    const uint branch = tid >> 6;
    const uint lt = tid & 63u;
    const uint wr_loc = lt >> 2;
    const uint wq = lt & 3u;
    const uint wr = n0 + wr_loc;
    const uint sg_b = sg >> 1;
    const uint sg_c = (sg & 1u) << 3;
    device const block_af4_g64 * w_src = (branch == 0u) ? w_gate : w_up;

    for (uint step = 0; step < nb; ++step) {
        uint b = step + b_start;
        if (b >= nb) { b -= nb; }
        {
            device const float4 * xp = (device const float4 *)(x + xr * p.k + (b << 6) + (xq << 2));
            const half4 h = half4(xp[0]);
            const uint xo = xq << 2;
            s_x[xr][xo + 0u] = h.x;
            s_x[xr][xo + 1u] = h.y;
            s_x[xr][xo + 2u] = h.z;
            s_x[xr][xo + 3u] = h.w;
        }

        if (wr < p.n) {
            device const block_af4_g64 * blk = w_src + ulong(wr) * ulong(nb) + b;
            const half sc = blk->scale;
            const half bs = blk->bias;
            device const uchar4 * q4 = (device const uchar4 *)blk->qs + (wq << 1);
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 2; ++j) {
                const uchar4 pk = q4[j];
                const half4 lo = fma(half4(pk & 0x0Fu), sc, bs);
                const half4 hi = fma(half4(pk >> 4), sc, bs);
                const uint lo_off = (wq << 3) + (j << 2);
                const uint hi_off = 32u + lo_off;
                s_w[branch][wr_loc][lo_off + 0u] = lo.x;
                s_w[branch][wr_loc][lo_off + 1u] = lo.y;
                s_w[branch][wr_loc][lo_off + 2u] = lo.z;
                s_w[branch][wr_loc][lo_off + 3u] = lo.w;
                s_w[branch][wr_loc][hi_off + 0u] = hi.x;
                s_w[branch][wr_loc][hi_off + 1u] = hi.y;
                s_w[branch][wr_loc][hi_off + 2u] = hi.z;
                s_w[branch][wr_loc][hi_off + 3u] = hi.w;
            }
        } else {
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 8; ++i) {
                s_w[branch][wr_loc][(wq << 3) + i] = 0.0h;
                s_w[branch][wr_loc][32u + (wq << 3) + i] = 0.0h;
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint k8 = 0; k8 < 64u; k8 += 8u) {
            simdgroup_half8x8 a_mat, b_mat;
            simdgroup_load(a_mat, &s_x[0][k8], 72);
            simdgroup_load(b_mat, &s_w[sg_b][sg_c][k8], 72, 0, true);
            simdgroup_multiply_accumulate(acc, a_mat, b_mat, acc);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc, &s_out[sg_b][0][sg_c], 16);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint rr = tid >> 4;
    const uint cc = tid & 15u;
    if (n0 + cc < p.n) {
        const float g = s_out[0][rr][cc];
        const float u = s_out[1][rr][cc];
        out[rr * p.n + (n0 + cc)] = (g / (1.0f + exp(-g))) * u;
    }
}

kernel void dflash2_gemm_af4_tiled(
    constant Dflash2GemmParams & p [[buffer(0)]],
    device const block_af4_g64 * weights [[buffer(1)]],
    device const float * x [[buffer(2)]],
    device float * out [[buffer(3)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    const uint n0 = tgp.x * 32u;
    const uint m0 = tgp.y * 32u;
    if (n0 >= p.n || m0 >= p.m) {
        return;
    }

    threadgroup half s_x[32][72];
    threadgroup half s_w[32][72];

    simdgroup_float8x8 c00(0.0f);
    simdgroup_float8x8 c01(0.0f);
    simdgroup_float8x8 c10(0.0f);
    simdgroup_float8x8 c11(0.0f);

    const uint nb = p.k >> 6;
    const uint r = tid >> 2;
    const uint q = tid & 3u;
    const uint sg_m = (sg >> 1) * 16u;
    const uint sg_n = (sg & 1u) * 16u;

    for (uint b = 0; b < nb; ++b) {
        const uint xr = m0 + r;
        const uint xc0 = (b << 6) + (q << 4);
        if (xr < p.m) {
            device const float4 * xp = (device const float4 *)(x + xr * p.k + xc0);
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 4; ++j) {
                const half4 h = half4(xp[j]);
                s_x[r][(q << 4) + (j << 2) + 0u] = h.x;
                s_x[r][(q << 4) + (j << 2) + 1u] = h.y;
                s_x[r][(q << 4) + (j << 2) + 2u] = h.z;
                s_x[r][(q << 4) + (j << 2) + 3u] = h.w;
            }
        } else {
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 16; ++i) {
                s_x[r][(q << 4) + i] = 0.0h;
            }
        }

        const uint wr = n0 + r;
        if (wr < p.n) {
            device const block_af4_g64 * blk = weights + ulong(wr) * ulong(nb) + b;
            const half sc = blk->scale;
            const half bs = blk->bias;
            device const uchar4 * q4 = (device const uchar4 *)blk->qs + (q << 1);
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 2; ++j) {
                const uchar4 pk = q4[j];
                const half4 lo = fma(half4(pk & 0x0Fu), sc, bs);
                const half4 hi = fma(half4(pk >> 4), sc, bs);
                const uint lo_off = (q << 3) + (j << 2);
                const uint hi_off = 32u + lo_off;
                s_w[r][lo_off + 0u] = lo.x;
                s_w[r][lo_off + 1u] = lo.y;
                s_w[r][lo_off + 2u] = lo.z;
                s_w[r][lo_off + 3u] = lo.w;
                s_w[r][hi_off + 0u] = hi.x;
                s_w[r][hi_off + 1u] = hi.y;
                s_w[r][hi_off + 2u] = hi.z;
                s_w[r][hi_off + 3u] = hi.w;
            }
        } else {
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 8; ++i) {
                s_w[r][(q << 3) + i] = 0.0h;
                s_w[r][32u + (q << 3) + i] = 0.0h;
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint k8 = 0; k8 < 64u; k8 += 8u) {
            simdgroup_half8x8 a0, a1, b0, b1;
            simdgroup_load(a0, &s_x[sg_m][k8], 72);
            simdgroup_load(a1, &s_x[sg_m + 8u][k8], 72);
            simdgroup_load(b0, &s_w[sg_n][k8], 72, 0, true);
            simdgroup_load(b1, &s_w[sg_n + 8u][k8], 72, 0, true);
            simdgroup_multiply_accumulate(c00, a0, b0, c00);
            simdgroup_multiply_accumulate(c01, a0, b1, c01);
            simdgroup_multiply_accumulate(c10, a1, b0, c10);
            simdgroup_multiply_accumulate(c11, a1, b1, c11);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float s_out[32][32];
    simdgroup_store(c00, &s_out[sg_m][sg_n], 32);
    simdgroup_store(c01, &s_out[sg_m][sg_n + 8u], 32);
    simdgroup_store(c10, &s_out[sg_m + 8u][sg_n], 32);
    simdgroup_store(c11, &s_out[sg_m + 8u][sg_n + 8u], 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < 1024u; i += 128u) {
        const uint rr = i >> 5;
        const uint cc = i & 31u;
        if (m0 + rr < p.m && n0 + cc < p.n) {
            out[(m0 + rr) * p.n + (n0 + cc)] = s_out[rr][cc];
        }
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
    const uint col0 = base + tid;
    const uint col1 = base + tid + 256u;
    const uint tok0 = (col0 < p.leading) ? col0 : (col0 - p.leading + p.trailing);
    const uint tok1 = (col1 < p.leading) ? col1 : (col1 - p.leading + p.trailing);
    device const float * lrow = logits + row * p.n_cols;
    float v0 = (col0 < p.n_cols) ? lrow[col0] : -1.0e30f;
    float v1 = (col1 < p.n_cols) ? lrow[col1] : -1.0e30f;

    threadgroup float s_val[8];
    threadgroup uint s_idx[8];
    threadgroup uint s_win_idx;
    const uint dst_base = (row * p.n_chunks + chunk) * 16u;

    for (uint pick = 0; pick < 16u; ++pick) {
        const bool pick0 = (v0 > v1) || (v0 == v1 && tok0 < tok1);
        const float lv = pick0 ? v0 : v1;
        const uint li = pick0 ? tok0 : tok1;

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

        if (tok0 == s_win_idx) {
            v0 = -1.0e30f;
        } else if (tok1 == s_win_idx) {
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

struct Dflash2LatticeParams {
    uint k_draft;
    uint anchor_tok;
    float cap;
};

kernel void dflash2_selector_lattice(
    constant Dflash2LatticeParams & p [[buffer(0)]],
    device const float * h_proj [[buffer(1)]],
    device const uint * cand_ids [[buffer(2)]],
    device const float * unary_logits [[buffer(3)]],
    device const ushort * pred_codebook [[buffer(4)]],
    device const ushort * succ_codebook [[buffer(5)]],
    device float * lattice_probs [[buffer(6)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    const uint prev = tgp.x;
    const uint step = tgp.y;
    if (step >= p.k_draft || (step == 0u && prev > 0u)) {
        return;
    }
    const uint prev_tok = (step == 0u) ? p.anchor_tok : cand_ids[(step - 1u) * 16u + prev];
    const uint base_r = uint(lane) << 3;
    device const ushort * pred_row = pred_codebook + ulong(prev_tok) * 256u + base_r;
    device const float * hp_row = h_proj + step * 256u + base_r;
    float ah[8];
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 8u; ++i) {
        ah[i] = bf16_to_f32(pred_row[i]) * hp_row[i];
    }

    threadgroup float s_scores[16];
    for (uint j = 0; j < 4u; ++j) {
        const uint c = uint(sg) + (j << 2);
        const uint cid = cand_ids[step * 16u + c];
        device const ushort * succ_row = succ_codebook + ulong(cid) * 256u + base_r;
        float acc = 0.0f;
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 8u; ++i) {
            acc = fma(ah[i], bf16_to_f32(succ_row[i]), acc);
        }
        const float dot_v = simd_sum(acc);
        if (lane == 0u) {
            const float raw = unary_logits[step * 16u + c] + dot_v;
            s_scores[c] = p.cap * precise::tanh(raw / p.cap);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        const float sc = (lane < 16u) ? s_scores[lane] : -1.0e30f;
        const float max_s = simd_max(sc);
        const float e = (lane < 16u) ? exp(sc - max_s) : 0.0f;
        const float sum_e = simd_sum(e);
        if (lane < 16u) {
            lattice_probs[(step * 16u + prev) * 16u + lane] = e / sum_e;
        }
    }
}
