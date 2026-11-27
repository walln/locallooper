struct GemmParams {
    uint m;
    uint n;
    uint k;
};

struct AttnProjBatchParams {
    uint m;
    uint k;
    uint has_dyn;
    uint in_k_off4;
    uint in_v_off4;
};

struct Conv4BatchParams {
    uint channels;
    uint m;
    uint has_dynamic;
    uint head_dim;
    float inv_sqrt_scale;
};

struct TreeRow {
    uint ancestors;
    ushort parent;
    ushort depth;
};

struct Conv4CommitParams {
    uint total_channels;
    uint tape_step_stride;
    uint n_keep;
};

struct KvPathCommitParams {
    uint pos0;
    uint capacity;
    uint is_swa;
    uint n_keep;
    uint global_idx;
};

struct AttnPrepBatchParams {
    uint pos0;
    uint m;
    uint capacity;
    uint is_swa;
    uint has_dyn;
    float inv_sqrt_scale;
    uint use_tree;
    uint global_idx;
};

struct AttnPrefillParams {
    uint pos0;
    uint m;
    uint capacity;
    uint is_swa;
    float scale;
    uint use_tree;
    uint global_idx;
};

struct BlockMixBatchParams {
    uint d;
    uint m;
    uint n_blocks;
    uint n_queries;
    uint norm_mode;
};

struct CtrlPrepM8Params {
    uint d;
    uint m;
    uint is_swa;
    uint batch;
};

struct CtrlApplyM8Params {
    uint m;
    uint n;
    uint k;
    uint is_swa;
};

struct Conv4VerifyKvParams {
    uint m;
    uint has_dynamic;
    float inv_sqrt_scale;
    uint tape_step_stride;
    uint tape_chan_offset;
    uint use_tree;
};

struct WoPostConvVerifyParams {
    uint d;
    uint m;
    uint n_blocks_before;
    uint push_block;
    float inv_sqrt_scale;
    uint tape_step_stride;
    uint tape_chan_offset;
    uint use_tree;
};

struct MoeReduceConvVerifyParams {
    uint d;
    uint m;
    float inv_sqrt_scale;
    uint tape_step_stride;
    uint tape_chan_offset;
    uint use_tree;
};

struct MoeBatchParams {
    uint k;
    uint n;
    uint expert_stride_bytes;
    uint m;
};

kernel void embed_q4_k_batch(
    constant uint & k [[buffer(0)]],
    constant uint & m [[buffer(1)]],
    device const uint * token_ids [[buffer(2)]],
    device const block_q4_K * table [[buffer(3)]],
    device float * out [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint c = gid.x;
    const uint t = gid.y;
    if (c >= k || t >= m) {
        return;
    }
    const uint token_id = token_ids[t];
    const uint nb = k >> 8;
    const uint blk_idx = c >> 8;
    const uint local = c & 255u;
    const uint j = local >> 6;
    const uint in_chunk = local & 63u;
    const uint hi = in_chunk >> 5;
    const uint l = in_chunk & 31u;

    device const block_q4_K * blk = table + ulong(token_id) * ulong(nb) + blk_idx;
    const uchar2 sm = decode_k4_scale_min(2 * j + hi, blk->scales);
    const uchar byte = blk->qs[(j << 5) + l];
    const uchar q = hi ? (byte >> 4) : (byte & 0xFu);
    out[t * k + c] = float(blk->d) * float(sm.x) * float(q) - float(blk->dmin) * float(sm.y);
}

kernel void gemm_q8_0_f32(
    constant GemmParams & p [[buffer(0)]],
    device const block_q8_0 * weights [[buffer(1)]],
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

    threadgroup half s_x[32][40];
    threadgroup half s_w[32][40];

    simdgroup_float8x8 c00(0.0f);
    simdgroup_float8x8 c01(0.0f);
    simdgroup_float8x8 c10(0.0f);
    simdgroup_float8x8 c11(0.0f);

    const uint nb = p.k >> 5;
    const uint r = tid >> 2;
    const uint q = tid & 3u;
    const uint sg_m = (sg >> 1) * 16u;
    const uint sg_n = (sg & 1u) * 16u;

    for (uint b = 0; b < nb; ++b) {
        const uint xr = m0 + r;
        const uint xc0 = (b << 5) + (q << 3);
        if (xr < p.m) {
            device const float4 * xp = (device const float4 *)(x + xr * p.k + xc0);
            const half4 h0 = half4(xp[0]);
            const half4 h1 = half4(xp[1]);
            s_x[r][q * 8u + 0u] = h0.x;
            s_x[r][q * 8u + 1u] = h0.y;
            s_x[r][q * 8u + 2u] = h0.z;
            s_x[r][q * 8u + 3u] = h0.w;
            s_x[r][q * 8u + 4u] = h1.x;
            s_x[r][q * 8u + 5u] = h1.y;
            s_x[r][q * 8u + 6u] = h1.z;
            s_x[r][q * 8u + 7u] = h1.w;
        } else {
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 8; ++i) {
                s_x[r][q * 8u + i] = 0.0h;
            }
        }

        const uint wr = n0 + r;
        if (wr < p.n) {
            device const block_q8_0 * blk = weights + ulong(wr) * ulong(nb) + b;
            const half d = blk->d;
            device const ushort * qs16 = (device const ushort *)blk->qs + (q << 2);
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 4; ++j) {
                const ushort pair = qs16[j];
                s_w[r][(q << 3) + 2u * j] = d * half(int8_t(pair & 0xFFu));
                s_w[r][(q << 3) + 2u * j + 1u] = d * half(int8_t(pair >> 8));
            }
        } else {
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 8; ++i) {
                s_w[r][q * 8u + i] = 0.0h;
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint k8 = 0; k8 < 32u; k8 += 8u) {
            simdgroup_half8x8 a0, a1, b0, b1;
            simdgroup_load(a0, &s_x[sg_m][k8], 40);
            simdgroup_load(a1, &s_x[sg_m + 8u][k8], 40);
            simdgroup_load(b0, &s_w[sg_n][k8], 40, 0, true);
            simdgroup_load(b1, &s_w[sg_n + 8u][k8], 40, 0, true);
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

inline void gemm_q8_0_direct_m2(
    uint m,
    uint n,
    uint k,
    uint n0,
    device const block_q8_0 * weights,
    device const float4 * x4,
    device float * out,
    ushort sg,
    ushort lane
) {
    const uint team = lane >> 3;
    const uint sub = lane & 7u;
    const uint row0 = n0 + (sg * 4u + team) * 2u;
    if (row0 >= n) {
        return;
    }
    const bool has_r1 = (row0 + 1u) < n;
    const uint nb = k >> 5;
    const uint k4 = k >> 2;
    const uint k4_1 = (m > 1u) ? k4 : 0u;
    device const block_q8_0 * w0 = weights + ulong(row0) * ulong(nb);
    device const block_q8_0 * w1 = has_r1 ? (w0 + nb) : w0;

    float s00 = 0.0f, s01 = 0.0f;
    float s10 = 0.0f, s11 = 0.0f;
    for (uint b = sub; b < nb; b += 8u) {
        device const block_q8_0 * blk0 = w0 + b;
        device const block_q8_0 * blk1 = w1 + b;
        device const char2 * q0 = (device const char2 *)blk0->qs;
        device const char2 * q1 = (device const char2 *)blk1->qs;
        device const float4 * xp = x4 + (b << 3);
        float a00 = 0.0f, a01 = 0.0f, a10 = 0.0f, a11 = 0.0f;
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 8u; ++i) {
            const float4 xv0 = xp[i];
            const float4 xv1 = xp[k4_1 + i];
            const char2 c0a = q0[2u * i];
            const char2 c0b = q0[2u * i + 1u];
            const float4 wf0 = float4(float(c0a.x), float(c0a.y), float(c0b.x), float(c0b.y));
            a00 += dot(wf0, xv0);
            a01 += dot(wf0, xv1);
            const char2 c1a = q1[2u * i];
            const char2 c1b = q1[2u * i + 1u];
            const float4 wf1 = float4(float(c1a.x), float(c1a.y), float(c1b.x), float(c1b.y));
            a10 += dot(wf1, xv0);
            a11 += dot(wf1, xv1);
        }
        const float d0 = float(blk0->d);
        const float d1 = float(blk1->d);
        s00 = fma(d0, a00, s00);
        s01 = fma(d0, a01, s01);
        s10 = fma(d1, a10, s10);
        s11 = fma(d1, a11, s11);
    }
    s00 = reduce_team8(s00);
    s01 = reduce_team8(s01);
    s10 = reduce_team8(s10);
    s11 = reduce_team8(s11);
    if (sub == 0u) {
        out[row0] = s00;
        if (m > 1u) {
            out[n + row0] = s01;
        }
        if (has_r1) {
            out[row0 + 1u] = s10;
            if (m > 1u) {
                out[n + row0 + 1u] = s11;
            }
        }
    }
}

kernel void gemm_q8_0_m2(
    constant GemmParams & p [[buffer(0)]],
    device const block_q8_0 * weights [[buffer(1)]],
    device const float4 * x4 [[buffer(2)]],
    device float * out [[buffer(3)]],
    uint tgp [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    gemm_q8_0_direct_m2(p.m, p.n, p.k, tgp * 16u, weights, x4, out, sg, lane);
}

kernel void gemm_q8_0_attn_proj_m2(
    constant AttnProjBatchParams & p [[buffer(0)]],
    device const block_q8_0 * wq [[buffer(1)]],
    device const block_q8_0 * wg [[buffer(2)]],
    device const block_q8_0 * wr_mat [[buffer(3)]],
    device const block_q8_0 * ws [[buffer(4)]],
    device const block_q8_0 * wk [[buffer(5)]],
    device const block_q8_0 * wv [[buffer(6)]],
    device const block_q8_0 * wk_dyn [[buffer(7)]],
    device const block_q8_0 * wv_dyn [[buffer(8)]],
    device const float4 * x_base [[buffer(9)]],
    device float * out_q [[buffer(10)]],
    device float * out_g [[buffer(11)]],
    device float * out_r [[buffer(12)]],
    device float * out_s [[buffer(13)]],
    device float * out_k [[buffer(14)]],
    device float * out_v [[buffer(15)]],
    device float * out_kdyn [[buffer(16)]],
    device float * out_vdyn [[buffer(17)]],
    uint tgp [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    device const block_q8_0 * base;
    device const float4 * x4;
    device float * dst;
    uint n0;
    uint mat_n;
    if (tgp < 192u) {
        base = wq; x4 = x_base; dst = out_q; n0 = tgp * 16u; mat_n = 3072u;
    } else if (tgp < 384u) {
        base = wg; x4 = x_base; dst = out_g; n0 = (tgp - 192u) * 16u; mat_n = 3072u;
    } else if (tgp < 408u) {
        base = wr_mat; x4 = x_base; dst = out_r; n0 = (tgp - 384u) * 16u; mat_n = 384u;
    } else if (tgp < 410u) {
        base = ws; x4 = x_base; dst = out_s; n0 = (tgp - 408u) * 16u; mat_n = 24u;
    } else if (tgp < 474u) {
        base = wk; x4 = x_base + p.in_k_off4; dst = out_k; n0 = (tgp - 410u) * 16u; mat_n = 1024u;
    } else if (tgp < 538u) {
        base = wv; x4 = x_base + p.in_v_off4; dst = out_v; n0 = (tgp - 474u) * 16u; mat_n = 1024u;
    } else if (tgp < 540u) {
        base = wk_dyn; x4 = x_base + p.in_k_off4; dst = out_kdyn; n0 = (tgp - 538u) * 16u; mat_n = 32u;
    } else {
        base = wv_dyn; x4 = x_base + p.in_v_off4; dst = out_vdyn; n0 = (tgp - 540u) * 16u; mat_n = 32u;
    }
    gemm_q8_0_direct_m2(p.m, mat_n, p.k, n0, base, x4, dst, sg, lane);
}

inline void gemm_q8_0_cached_m4(
    uint m,
    uint n,
    uint k,
    uint n0,
    device const block_q8_0 * weights,
    device const float4 * x4,
    device float * out,
    ushort tid,
    ushort sg,
    ushort lane,
    threadgroup half4 s_x[4][64]
) {
    const uint team = lane >> 3;
    const uint sub = lane & 7u;
    const uint row = n0 + sg * 4u + team;
    const bool valid = row < n;
    const uint nb = k >> 5;
    const uint k4 = k >> 2;
    const uint r_tid = tid >> 6;
    const uint c_tid = tid & 63u;
    device const block_q8_0 * w_row = valid ? (weights + ulong(row) * ulong(nb)) : weights;

    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (uint b0 = 0; b0 < nb; b0 += 8u) {
        const uint base4 = b0 << 3;
        s_x[r_tid][c_tid] = half4(x4[r_tid * k4 + base4 + c_tid]) * 0.25h;
        if (r_tid + 2u < m) {
            s_x[r_tid + 2u][c_tid] = half4(x4[(r_tid + 2u) * k4 + base4 + c_tid]) * 0.25h;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (valid) {
            const uint b = b0 + sub;
            device const block_q8_0 * blk = w_row + b;
            const float d4 = float(blk->d) * 4.0f;
            device const char2 * q2 = (device const char2 *)blk->qs;
            const uint sx = sub << 3;
            half4 a0 = half4(0.0h), a1 = half4(0.0h), a2 = half4(0.0h), a3 = half4(0.0h);
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 8u; ++i) {
                const char2 ca = q2[2u * i];
                const char2 cb = q2[2u * i + 1u];
                const half4 wh = half4(half(ca.x), half(ca.y), half(cb.x), half(cb.y));
                a0 = fma(wh, s_x[0][sx + i], a0);
                a1 = fma(wh, s_x[1][sx + i], a1);
                a2 = fma(wh, s_x[2][sx + i], a2);
                a3 = fma(wh, s_x[3][sx + i], a3);
            }
            s0 = fma(d4, float(a0.x) + float(a0.y) + float(a0.z) + float(a0.w), s0);
            s1 = fma(d4, float(a1.x) + float(a1.y) + float(a1.z) + float(a1.w), s1);
            s2 = fma(d4, float(a2.x) + float(a2.y) + float(a2.z) + float(a2.w), s2);
            s3 = fma(d4, float(a3.x) + float(a3.y) + float(a3.z) + float(a3.w), s3);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    s0 = reduce_team8(s0);
    s1 = reduce_team8(s1);
    s2 = reduce_team8(s2);
    s3 = reduce_team8(s3);
    if (valid && sub == 0u) {
        out[row] = s0;
        out[n + row] = s1;
        out[2u * n + row] = s2;
        if (3u < m) { out[3u * n + row] = s3; }
    }
}

kernel void gemm_q8_0_m4(
    constant GemmParams & p [[buffer(0)]],
    device const block_q8_0 * weights [[buffer(1)]],
    device const float4 * x4 [[buffer(2)]],
    device float * out [[buffer(3)]],
    uint tgp [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    threadgroup half4 s_x[4][64];
    gemm_q8_0_cached_m4(p.m, p.n, p.k, tgp * 16u, weights, x4, out, tid, sg, lane, s_x);
}

kernel void gemm_q8_0_attn_proj_m4(
    constant AttnProjBatchParams & p [[buffer(0)]],
    device const block_q8_0 * wq [[buffer(1)]],
    device const block_q8_0 * wg [[buffer(2)]],
    device const block_q8_0 * wr_mat [[buffer(3)]],
    device const block_q8_0 * ws [[buffer(4)]],
    device const block_q8_0 * wk [[buffer(5)]],
    device const block_q8_0 * wv [[buffer(6)]],
    device const block_q8_0 * wk_dyn [[buffer(7)]],
    device const block_q8_0 * wv_dyn [[buffer(8)]],
    device const float4 * x_base [[buffer(9)]],
    device float * out_q [[buffer(10)]],
    device float * out_g [[buffer(11)]],
    device float * out_r [[buffer(12)]],
    device float * out_s [[buffer(13)]],
    device float * out_k [[buffer(14)]],
    device float * out_v [[buffer(15)]],
    device float * out_kdyn [[buffer(16)]],
    device float * out_vdyn [[buffer(17)]],
    uint tgp [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    threadgroup half4 s_x[4][64];
    device const block_q8_0 * base;
    device const float4 * x4;
    device float * dst;
    uint n0;
    uint mat_n;
    if (tgp < 192u) {
        base = wq; x4 = x_base; dst = out_q; n0 = tgp * 16u; mat_n = 3072u;
    } else if (tgp < 384u) {
        base = wg; x4 = x_base; dst = out_g; n0 = (tgp - 192u) * 16u; mat_n = 3072u;
    } else if (tgp < 408u) {
        base = wr_mat; x4 = x_base; dst = out_r; n0 = (tgp - 384u) * 16u; mat_n = 384u;
    } else if (tgp < 410u) {
        base = ws; x4 = x_base; dst = out_s; n0 = (tgp - 408u) * 16u; mat_n = 24u;
    } else if (tgp < 474u) {
        base = wk; x4 = x_base + p.in_k_off4; dst = out_k; n0 = (tgp - 410u) * 16u; mat_n = 1024u;
    } else if (tgp < 538u) {
        base = wv; x4 = x_base + p.in_v_off4; dst = out_v; n0 = (tgp - 474u) * 16u; mat_n = 1024u;
    } else if (tgp < 540u) {
        base = wk_dyn; x4 = x_base + p.in_k_off4; dst = out_kdyn; n0 = (tgp - 538u) * 16u; mat_n = 32u;
    } else {
        base = wv_dyn; x4 = x_base + p.in_v_off4; dst = out_vdyn; n0 = (tgp - 540u) * 16u; mat_n = 32u;
    }
    gemm_q8_0_cached_m4(p.m, mat_n, p.k, n0, base, x4, dst, tid, sg, lane, s_x);
}

inline void gemm_q8_0_sg_m8(
    uint m,
    uint n,
    uint k,
    uint n0,
    uint tgp,
    device const block_q8_0 * weights,
    device const float * x,
    device float * out,
    ushort tid,
    ushort sg,
    threadgroup half s_x[4][8][40],
    threadgroup half s_w[4][16][40],
    threadgroup float s_out[4][8][16]
) {
    simdgroup_float8x8 acc0(0.0f);
    simdgroup_float8x8 acc1(0.0f);
    const uint nb = k >> 5;
    const uint kh = tid >> 5;
    const uint lt = tid & 31u;
    const uint xr = lt >> 2;
    const uint xq = lt & 3u;
    const uint wr_loc = lt >> 1;
    const uint wh = lt & 1u;
    const uint wr = n0 + wr_loc;

    for (uint b0 = 0; b0 < nb; b0 += 4u) {
        const uint b = b0 + kh;
        const uint xo = xq << 3;
        if (xr < m && b < nb) {
            device const float4 * xp = (device const float4 *)(x + xr * k + (b << 5) + xo);
            const half4 h0 = half4(xp[0]);
            const half4 h1 = half4(xp[1]);
            s_x[kh][xr][xo + 0u] = h0.x;
            s_x[kh][xr][xo + 1u] = h0.y;
            s_x[kh][xr][xo + 2u] = h0.z;
            s_x[kh][xr][xo + 3u] = h0.w;
            s_x[kh][xr][xo + 4u] = h1.x;
            s_x[kh][xr][xo + 5u] = h1.y;
            s_x[kh][xr][xo + 6u] = h1.z;
            s_x[kh][xr][xo + 7u] = h1.w;
        } else {
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 8u; ++i) {
                s_x[kh][xr][xo + i] = 0.0h;
            }
        }

        const uint wo = wh << 4;
        if (wr < n && b < nb) {
            device const block_q8_0 * blk = weights + ulong(wr) * ulong(nb) + b;
            const half d = blk->d;
            device const char2 * q2 = (device const char2 *)blk->qs + (wh << 3);
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 8u; ++j) {
                const char2 cv = q2[j];
                s_w[kh][wr_loc][wo + 2u * j] = d * half(cv.x);
                s_w[kh][wr_loc][wo + 2u * j + 1u] = d * half(cv.y);
            }
        } else {
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 16u; ++i) {
                s_w[kh][wr_loc][wo + i] = 0.0h;
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint k8 = 0; k8 < 32u; k8 += 8u) {
            simdgroup_half8x8 a_mat, b0_mat, b1_mat;
            simdgroup_load(a_mat, &s_x[sg][0][k8], 40);
            simdgroup_load(b0_mat, &s_w[sg][0][k8], 40, 0, true);
            simdgroup_load(b1_mat, &s_w[sg][8][k8], 40, 0, true);
            simdgroup_multiply_accumulate(acc0, a_mat, b0_mat, acc0);
            simdgroup_multiply_accumulate(acc1, a_mat, b1_mat, acc1);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc0, &s_out[sg][0][0], 16);
    simdgroup_store(acc1, &s_out[sg][0][8], 16);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < m * 16u) {
        const uint rr = tid >> 4;
        const uint cc = tid & 15u;
        if (n0 + cc < n) {
            out[rr * n + (n0 + cc)] = s_out[0][rr][cc] + s_out[1][rr][cc] + s_out[2][rr][cc] + s_out[3][rr][cc];
        }
    }
}

kernel void gemm_q8_0_m8(
    constant GemmParams & p [[buffer(0)]],
    device const block_q8_0 * weights [[buffer(1)]],
    device const float * x [[buffer(2)]],
    device float * out [[buffer(3)]],
    uint tgp [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half s_x[4][8][40];
    threadgroup half s_w[4][16][40];
    threadgroup float s_out[4][8][16];
    gemm_q8_0_sg_m8(p.m, p.n, p.k, tgp * 16u, tgp, weights, x, out, tid, sg, s_x, s_w, s_out);
}

kernel void gemm_q8_0_attn_proj_m8(
    constant AttnProjBatchParams & p [[buffer(0)]],
    device const block_q8_0 * wq [[buffer(1)]],
    device const block_q8_0 * wg [[buffer(2)]],
    device const block_q8_0 * wr_mat [[buffer(3)]],
    device const block_q8_0 * ws [[buffer(4)]],
    device const block_q8_0 * wk [[buffer(5)]],
    device const block_q8_0 * wv [[buffer(6)]],
    device const block_q8_0 * wk_dyn [[buffer(7)]],
    device const block_q8_0 * wv_dyn [[buffer(8)]],
    device const float * x_base [[buffer(9)]],
    device float * out_q [[buffer(10)]],
    device float * out_g [[buffer(11)]],
    device float * out_r [[buffer(12)]],
    device float * out_s [[buffer(13)]],
    device float * out_k [[buffer(14)]],
    device float * out_v [[buffer(15)]],
    device float * out_kdyn [[buffer(16)]],
    device float * out_vdyn [[buffer(17)]],
    uint tgp [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half s_x[4][8][40];
    threadgroup half s_w[4][16][40];
    threadgroup float s_out[4][8][16];

    device const block_q8_0 * base;
    device const float * x;
    device float * dst;
    uint n0;
    uint mat_n;
    if (tgp < 192u) {
        base = wq; x = x_base; dst = out_q; n0 = tgp * 16u; mat_n = 3072u;
    } else if (tgp < 384u) {
        base = wg; x = x_base; dst = out_g; n0 = (tgp - 192u) * 16u; mat_n = 3072u;
    } else if (tgp < 408u) {
        base = wr_mat; x = x_base; dst = out_r; n0 = (tgp - 384u) * 16u; mat_n = 384u;
    } else if (tgp < 410u) {
        base = ws; x = x_base; dst = out_s; n0 = (tgp - 408u) * 16u; mat_n = 24u;
    } else if (tgp < 474u) {
        base = wk; x = x_base + (p.in_k_off4 << 2); dst = out_k; n0 = (tgp - 410u) * 16u; mat_n = 1024u;
    } else if (tgp < 538u) {
        base = wv; x = x_base + (p.in_v_off4 << 2); dst = out_v; n0 = (tgp - 474u) * 16u; mat_n = 1024u;
    } else if (tgp < 540u) {
        base = wk_dyn; x = x_base + (p.in_k_off4 << 2); dst = out_kdyn; n0 = (tgp - 538u) * 16u; mat_n = 32u;
    } else {
        base = wv_dyn; x = x_base + (p.in_v_off4 << 2); dst = out_vdyn; n0 = (tgp - 540u) * 16u; mat_n = 32u;
    }
    gemm_q8_0_sg_m8(p.m, mat_n, p.k, n0, tgp, base, x, dst, tid, sg, s_x, s_w, s_out);
}

inline void gemm_q8_0_sg_m16(
    uint m,
    uint n,
    uint k,
    uint n0,
    uint tgp,
    device const block_q8_0 * weights,
    device const float * x,
    device float * out,
    ushort tid,
    ushort sg,
    threadgroup half s_x[2][16][40],
    threadgroup half s_w[2][16][40],
    threadgroup float s_out[2][16][16]
) {
    simdgroup_float8x8 acc0(0.0f);
    simdgroup_float8x8 acc1(0.0f);
    const uint nb = k >> 5;
    const uint kh = tid >> 6;
    const uint lt = tid & 63u;
    const uint xr = lt >> 2;
    const uint xq = lt & 3u;
    const uint wr_loc = lt >> 2;
    const uint wq = lt & 3u;
    const uint wr = n0 + wr_loc;
    const uint sg_k = sg >> 1;
    const uint sg_c = (sg & 1u) << 3;

    for (uint b0 = 0; b0 < nb; b0 += 2u) {
        const uint b = b0 + kh;
        const uint xo = xq << 3;
        if (xr < m) {
            device const float4 * xp = (device const float4 *)(x + xr * k + (b << 5) + xo);
            const half4 h0 = half4(xp[0]);
            const half4 h1 = half4(xp[1]);
            s_x[kh][xr][xo + 0u] = h0.x;
            s_x[kh][xr][xo + 1u] = h0.y;
            s_x[kh][xr][xo + 2u] = h0.z;
            s_x[kh][xr][xo + 3u] = h0.w;
            s_x[kh][xr][xo + 4u] = h1.x;
            s_x[kh][xr][xo + 5u] = h1.y;
            s_x[kh][xr][xo + 6u] = h1.z;
            s_x[kh][xr][xo + 7u] = h1.w;
        } else {
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 8u; ++i) {
                s_x[kh][xr][xo + i] = 0.0h;
            }
        }

        const uint wo = wq << 3;
        if (wr < n) {
            device const block_q8_0 * blk = weights + ulong(wr) * ulong(nb) + b;
            const half d = blk->d;
            device const char2 * q2 = (device const char2 *)blk->qs + (wq << 2);
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 4u; ++j) {
                const char2 cv = q2[j];
                s_w[kh][wr_loc][wo + 2u * j] = d * half(cv.x);
                s_w[kh][wr_loc][wo + 2u * j + 1u] = d * half(cv.y);
            }
        } else {
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 8u; ++i) {
                s_w[kh][wr_loc][wo + i] = 0.0h;
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint k8 = 0; k8 < 32u; k8 += 8u) {
            simdgroup_half8x8 a0, a1, b_mat;
            simdgroup_load(a0, &s_x[sg_k][0][k8], 40);
            simdgroup_load(a1, &s_x[sg_k][8][k8], 40);
            simdgroup_load(b_mat, &s_w[sg_k][sg_c][k8], 40, 0, true);
            simdgroup_multiply_accumulate(acc0, a0, b_mat, acc0);
            simdgroup_multiply_accumulate(acc1, a1, b_mat, acc1);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc0, &s_out[sg_k][0][sg_c], 16);
    simdgroup_store(acc1, &s_out[sg_k][8][sg_c], 16);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < m * 16u; idx += 128u) {
        const uint rr = idx >> 4;
        const uint cc = idx & 15u;
        if (n0 + cc < n) {
            out[rr * n + (n0 + cc)] = s_out[0][rr][cc] + s_out[1][rr][cc];
        }
    }
}

kernel void gemm_q8_0_m16(
    constant GemmParams & p [[buffer(0)]],
    device const block_q8_0 * weights [[buffer(1)]],
    device const float * x [[buffer(2)]],
    device float * out [[buffer(3)]],
    uint tgp [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half s_x[2][16][40];
    threadgroup half s_w[2][16][40];
    threadgroup float s_out[2][16][16];
    gemm_q8_0_sg_m16(p.m, p.n, p.k, tgp * 16u, tgp, weights, x, out, tid, sg, s_x, s_w, s_out);
}

kernel void gemm_q8_0_attn_proj_m16(
    constant AttnProjBatchParams & p [[buffer(0)]],
    device const block_q8_0 * wq [[buffer(1)]],
    device const block_q8_0 * wg [[buffer(2)]],
    device const block_q8_0 * wr_mat [[buffer(3)]],
    device const block_q8_0 * ws [[buffer(4)]],
    device const block_q8_0 * wk [[buffer(5)]],
    device const block_q8_0 * wv [[buffer(6)]],
    device const block_q8_0 * wk_dyn [[buffer(7)]],
    device const block_q8_0 * wv_dyn [[buffer(8)]],
    device const float * x_base [[buffer(9)]],
    device float * out_q [[buffer(10)]],
    device float * out_g [[buffer(11)]],
    device float * out_r [[buffer(12)]],
    device float * out_s [[buffer(13)]],
    device float * out_k [[buffer(14)]],
    device float * out_v [[buffer(15)]],
    device float * out_kdyn [[buffer(16)]],
    device float * out_vdyn [[buffer(17)]],
    uint tgp [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half s_x[2][16][40];
    threadgroup half s_w[2][16][40];
    threadgroup float s_out[2][16][16];

    device const block_q8_0 * base;
    device const float * x;
    device float * dst;
    uint n0;
    uint mat_n;
    if (tgp < 192u) {
        base = wq; x = x_base; dst = out_q; n0 = tgp * 16u; mat_n = 3072u;
    } else if (tgp < 384u) {
        base = wg; x = x_base; dst = out_g; n0 = (tgp - 192u) * 16u; mat_n = 3072u;
    } else if (tgp < 408u) {
        base = wr_mat; x = x_base; dst = out_r; n0 = (tgp - 384u) * 16u; mat_n = 384u;
    } else if (tgp < 410u) {
        base = ws; x = x_base; dst = out_s; n0 = (tgp - 408u) * 16u; mat_n = 24u;
    } else if (tgp < 474u) {
        base = wk; x = x_base + (p.in_k_off4 << 2); dst = out_k; n0 = (tgp - 410u) * 16u; mat_n = 1024u;
    } else if (tgp < 538u) {
        base = wv; x = x_base + (p.in_v_off4 << 2); dst = out_v; n0 = (tgp - 474u) * 16u; mat_n = 1024u;
    } else if (tgp < 540u) {
        base = wk_dyn; x = x_base + (p.in_k_off4 << 2); dst = out_kdyn; n0 = (tgp - 538u) * 16u; mat_n = 32u;
    } else {
        base = wv_dyn; x = x_base + (p.in_v_off4 << 2); dst = out_vdyn; n0 = (tgp - 540u) * 16u; mat_n = 32u;
    }
    gemm_q8_0_sg_m16(p.m, mat_n, p.k, n0, tgp, base, x, dst, tid, sg, s_x, s_w, s_out);
}

kernel void control_concat_rms_m8_batched(
    constant CtrlPrepM8Params & p [[buffer(0)]],
    device const float4 * cur_base [[buffer(1)]],
    device const float4 * msg_base [[buffer(2)]],
    device float4 * out_base [[buffer(3)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    const uint d4 = p.d >> 2;
    const uint half_idx = tgp.x;
    const uint tok = tgp.y;
    const uint j = tgp.z;
    const uint cur_slice = p.is_swa ? 0u : j;
    device const float4 * src = (half_idx == 0u)
        ? (cur_base + (cur_slice * p.m + tok) * d4)
        : (msg_base + (j * p.m + tok) * d4);
    device float4 * dst = out_base + ((j * p.m + tok) * 2u + half_idx) * d4;

    float partial = 0.0f;
    for (uint i = tid; i < d4; i += 128u) {
        const float4 v = src[i];
        partial += dot(v, v);
    }
    const float sg_sum = simd_sum(partial);
    threadgroup float s_red[4];
    if (lane == 0) {
        s_red[sg] = sg_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float total = s_red[0] + s_red[1] + s_red[2] + s_red[3];
    const float inv = rsqrt(total / float(p.d) + 1.0e-6f);
    for (uint i = tid; i < d4; i += 128u) {
        dst[i] = src[i] * inv;
    }
}

kernel void control_down_q8_m8_batched(
    constant GemmParams & p [[buffer(0)]],
    device const block_q8_0 * w0 [[buffer(1)]],
    device const block_q8_0 * w1 [[buffer(2)]],
    device const block_q8_0 * w2 [[buffer(3)]],
    device const float * x_base [[buffer(4)]],
    device float * out_base [[buffer(5)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half s_x[4][8][40];
    threadgroup half s_w[4][8][40];
    threadgroup float s_out[4][8][8];

    const uint j = tgp.y;
    const uint n0 = tgp.x * 8u;
    const uint nb = p.k >> 5;
    device const block_q8_0 * w_mat = (j == 0u) ? w0 : ((j == 1u) ? w1 : w2);
    device const float * x = x_base + j * p.m * p.k;
    device float * dst = out_base + j * p.m * p.n;

    simdgroup_float8x8 acc(0.0f);
    const uint kh = tid >> 5;
    const uint lt = tid & 31u;
    const uint xr = lt >> 2;
    const uint xq = lt & 3u;
    const uint wr_loc = lt >> 2;
    const uint wq = lt & 3u;
    const uint wr = n0 + wr_loc;

    for (uint b0 = 0; b0 < nb; b0 += 4u) {
        const uint b = b0 + kh;
        const uint xo = xq << 3;
        if (xr < p.m) {
            device const float4 * xp = (device const float4 *)(x + xr * p.k + (b << 5) + xo);
            const half4 h0 = half4(xp[0]);
            const half4 h1 = half4(xp[1]);
            s_x[kh][xr][xo + 0u] = h0.x;
            s_x[kh][xr][xo + 1u] = h0.y;
            s_x[kh][xr][xo + 2u] = h0.z;
            s_x[kh][xr][xo + 3u] = h0.w;
            s_x[kh][xr][xo + 4u] = h1.x;
            s_x[kh][xr][xo + 5u] = h1.y;
            s_x[kh][xr][xo + 6u] = h1.z;
            s_x[kh][xr][xo + 7u] = h1.w;
        } else {
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 8u; ++i) {
                s_x[kh][xr][xo + i] = 0.0h;
            }
        }

        const uint wo = wq << 3;
        if (wr < p.n) {
            device const block_q8_0 * blk = w_mat + ulong(wr) * ulong(nb) + b;
            const half d = blk->d;
            device const char2 * q2 = (device const char2 *)blk->qs + (wq << 2);
            #pragma clang loop unroll(full)
            for (uint q = 0; q < 4u; ++q) {
                const char2 cv = q2[q];
                s_w[kh][wr_loc][wo + 2u * q] = d * half(cv.x);
                s_w[kh][wr_loc][wo + 2u * q + 1u] = d * half(cv.y);
            }
        } else {
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 8u; ++i) {
                s_w[kh][wr_loc][wo + i] = 0.0h;
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint k8 = 0; k8 < 32u; k8 += 8u) {
            simdgroup_half8x8 a_mat, b_mat;
            simdgroup_load(a_mat, &s_x[sg][0][k8], 40);
            simdgroup_load(b_mat, &s_w[sg][0][k8], 40, 0, true);
            simdgroup_multiply_accumulate(acc, a_mat, b_mat, acc);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc, &s_out[sg][0][0], 8);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < p.m * 8u) {
        const uint rr = tid >> 3;
        const uint cc = tid & 7u;
        if (n0 + cc < p.n) {
            dst[rr * p.n + (n0 + cc)] = s_out[0][rr][cc] + s_out[1][rr][cc] + s_out[2][rr][cc] + s_out[3][rr][cc];
        }
    }
}

kernel void control_apply_q8_m8_batched(
    constant CtrlApplyM8Params & p [[buffer(0)]],
    device const block_q8_0 * wg0 [[buffer(1)]],
    device const block_q8_0 * wg1 [[buffer(2)]],
    device const block_q8_0 * wg2 [[buffer(3)]],
    device const block_q8_0 * wf0 [[buffer(4)]],
    device const block_q8_0 * wf1 [[buffer(5)]],
    device const block_q8_0 * wf2 [[buffer(6)]],
    device const float4 * gate_base [[buffer(7)]],
    device const float * cur_base [[buffer(8)]],
    device const float * msg_base [[buffer(9)]],
    device float * out_base [[buffer(10)]],
    device float * out_sq_partials [[buffer(11)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half s_gate[8][72];
    threadgroup half s_w[2][16][72];
    threadgroup float s_out[2][8][16];

    const uint j = tgp.y;
    const uint n0 = tgp.x * 16u;
    const uint gr = tid >> 4;
    const uint gq = tid & 15u;
    const uint go = gq << 2;
    if (gr < p.m) {
        const half4 h = half4(gate_base[(j * p.m + gr) * 16u + gq]);
        s_gate[gr][go + 0u] = h.x;
        s_gate[gr][go + 1u] = h.y;
        s_gate[gr][go + 2u] = h.z;
        s_gate[gr][go + 3u] = h.w;
    } else {
        s_gate[gr][go + 0u] = 0.0h;
        s_gate[gr][go + 1u] = 0.0h;
        s_gate[gr][go + 2u] = 0.0h;
        s_gate[gr][go + 3u] = 0.0h;
    }

    const uint branch = tid >> 6;
    const uint lt = tid & 63u;
    const uint wr_loc = lt >> 2;
    const uint wq = lt & 3u;
    const uint b = wq >> 1;
    const uint hb = wq & 1u;
    const uint wr = n0 + wr_loc;
    const uint wo = (b << 5) + (hb << 4);
    device const block_q8_0 * w_mat = (branch == 0u)
        ? ((j == 0u) ? wg0 : ((j == 1u) ? wg1 : wg2))
        : ((j == 0u) ? wf0 : ((j == 1u) ? wf1 : wf2));
    if (wr < p.n) {
        device const block_q8_0 * blk = w_mat + ulong(wr) * 2u + b;
        const half d = blk->d;
        device const char2 * q2 = (device const char2 *)blk->qs + (hb << 3);
        #pragma clang loop unroll(full)
        for (uint q = 0; q < 8u; ++q) {
            const char2 cv = q2[q];
            s_w[branch][wr_loc][wo + 2u * q] = d * half(cv.x);
            s_w[branch][wr_loc][wo + 2u * q + 1u] = d * half(cv.y);
        }
    } else {
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 16u; ++i) {
            s_w[branch][wr_loc][wo + i] = 0.0h;
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 acc(0.0f);
    const uint sg_b = sg >> 1;
    const uint sg_c = (sg & 1u) << 3;
    #pragma clang loop unroll(full)
    for (uint k8 = 0; k8 < 64u; k8 += 8u) {
        simdgroup_half8x8 a_mat, b_mat;
        simdgroup_load(a_mat, &s_gate[0][k8], 72);
        simdgroup_load(b_mat, &s_w[sg_b][sg_c][k8], 72, 0, true);
        simdgroup_multiply_accumulate(acc, a_mat, b_mat, acc);
    }

    simdgroup_store(acc, &s_out[sg_b][0][sg_c], 16);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint cur_slice = p.is_swa ? 0u : j;
    const uint rr = tid >> 4;
    const uint cc = tid & 15u;
    const uint row = n0 + cc;
    float y = 0.0f;
    if (rr < p.m && row < p.n) {
        const float x = cur_base[(cur_slice * p.m + rr) * p.n + row];
        const float mv = msg_base[(j * p.m + rr) * p.n + row];
        y = (x - precise::tanh(s_out[1][rr][cc]) * x) + precise::tanh(s_out[0][rr][cc]) * mv;
        out_base[(j * p.m + rr) * p.n + row] = y;
    }
    float sq = y * y;
    sq += simd_shuffle_down(sq, 8);
    sq += simd_shuffle_down(sq, 4);
    sq += simd_shuffle_down(sq, 2);
    sq += simd_shuffle_down(sq, 1);
    if (rr < p.m && cc == 0u) {
        out_sq_partials[(j * p.m + rr) * 144u + tgp.x] = sq;
    }
}

kernel void control_down_q8_m16_batched(
    constant GemmParams & p [[buffer(0)]],
    device const block_q8_0 * w0 [[buffer(1)]],
    device const block_q8_0 * w1 [[buffer(2)]],
    device const block_q8_0 * w2 [[buffer(3)]],
    device const float * x_base [[buffer(4)]],
    device float * out_base [[buffer(5)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half s_x[4][16][40];
    threadgroup half s_w[4][8][40];
    threadgroup float s_out[4][16][8];

    const uint j = tgp.y;
    const uint n0 = tgp.x * 8u;
    const uint nb = p.k >> 5;
    device const block_q8_0 * w_mat = (j == 0u) ? w0 : ((j == 1u) ? w1 : w2);
    device const float * x = x_base + j * p.m * p.k;
    device float * dst = out_base + j * p.m * p.n;

    simdgroup_float8x8 acc0(0.0f);
    simdgroup_float8x8 acc1(0.0f);
    const uint kh = tid >> 5;
    const uint lt = tid & 31u;
    const uint xr = lt >> 1;
    const uint xh = lt & 1u;
    const uint wr_loc = lt >> 2;
    const uint wq = lt & 3u;
    const uint wr = n0 + wr_loc;

    for (uint b0 = 0; b0 < nb; b0 += 4u) {
        const uint b = b0 + kh;
        const uint xo = xh << 4;
        if (xr < p.m) {
            device const float4 * xp = (device const float4 *)(x + xr * p.k + (b << 5) + xo);
            #pragma clang loop unroll(full)
            for (uint q = 0; q < 4u; ++q) {
                const half4 hv = half4(xp[q]);
                s_x[kh][xr][xo + (q << 2) + 0u] = hv.x;
                s_x[kh][xr][xo + (q << 2) + 1u] = hv.y;
                s_x[kh][xr][xo + (q << 2) + 2u] = hv.z;
                s_x[kh][xr][xo + (q << 2) + 3u] = hv.w;
            }
        } else {
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 16u; ++i) {
                s_x[kh][xr][xo + i] = 0.0h;
            }
        }

        const uint wo = wq << 3;
        if (wr < p.n) {
            device const block_q8_0 * blk = w_mat + ulong(wr) * ulong(nb) + b;
            const half d = blk->d;
            device const char2 * q2 = (device const char2 *)blk->qs + (wq << 2);
            #pragma clang loop unroll(full)
            for (uint q = 0; q < 4u; ++q) {
                const char2 cv = q2[q];
                s_w[kh][wr_loc][wo + 2u * q] = d * half(cv.x);
                s_w[kh][wr_loc][wo + 2u * q + 1u] = d * half(cv.y);
            }
        } else {
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 8u; ++i) {
                s_w[kh][wr_loc][wo + i] = 0.0h;
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint k8 = 0; k8 < 32u; k8 += 8u) {
            simdgroup_half8x8 a0, a1, b_mat;
            simdgroup_load(a0, &s_x[sg][0][k8], 40);
            simdgroup_load(a1, &s_x[sg][8][k8], 40);
            simdgroup_load(b_mat, &s_w[sg][0][k8], 40, 0, true);
            simdgroup_multiply_accumulate(acc0, a0, b_mat, acc0);
            simdgroup_multiply_accumulate(acc1, a1, b_mat, acc1);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc0, &s_out[sg][0][0], 8);
    simdgroup_store(acc1, &s_out[sg][8][0], 8);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < p.m * 8u) {
        const uint rr = tid >> 3;
        const uint cc = tid & 7u;
        if (n0 + cc < p.n) {
            dst[rr * p.n + (n0 + cc)] = s_out[0][rr][cc] + s_out[1][rr][cc] + s_out[2][rr][cc] + s_out[3][rr][cc];
        }
    }
}

kernel void control_apply_q8_m16_batched(
    constant CtrlApplyM8Params & p [[buffer(0)]],
    device const block_q8_0 * wg0 [[buffer(1)]],
    device const block_q8_0 * wg1 [[buffer(2)]],
    device const block_q8_0 * wg2 [[buffer(3)]],
    device const block_q8_0 * wf0 [[buffer(4)]],
    device const block_q8_0 * wf1 [[buffer(5)]],
    device const block_q8_0 * wf2 [[buffer(6)]],
    device const float4 * gate_base [[buffer(7)]],
    device const float * cur_base [[buffer(8)]],
    device const float * msg_base [[buffer(9)]],
    device float * out_base [[buffer(10)]],
    device float * out_sq_partials [[buffer(11)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half s_gate[16][72];
    threadgroup half s_w[2][16][72];
    threadgroup float s_out[2][16][16];

    const uint j = tgp.y;
    const uint n0 = tgp.x * 16u;
    const uint gr = tid >> 3;
    const uint gq = tid & 7u;
    const uint go = gq << 3;
    if (gr < p.m) {
        device const float4 * gp = gate_base + (j * p.m + gr) * 16u + (gq << 1);
        const half4 h0 = half4(gp[0]);
        const half4 h1 = half4(gp[1]);
        s_gate[gr][go + 0u] = h0.x;
        s_gate[gr][go + 1u] = h0.y;
        s_gate[gr][go + 2u] = h0.z;
        s_gate[gr][go + 3u] = h0.w;
        s_gate[gr][go + 4u] = h1.x;
        s_gate[gr][go + 5u] = h1.y;
        s_gate[gr][go + 6u] = h1.z;
        s_gate[gr][go + 7u] = h1.w;
    } else {
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 8u; ++i) {
            s_gate[gr][go + i] = 0.0h;
        }
    }

    const uint branch = tid >> 6;
    const uint lt = tid & 63u;
    const uint wr_loc = lt >> 2;
    const uint wq = lt & 3u;
    const uint b = wq >> 1;
    const uint hb = wq & 1u;
    const uint wr = n0 + wr_loc;
    const uint wo = (b << 5) + (hb << 4);
    device const block_q8_0 * w_mat = (branch == 0u)
        ? ((j == 0u) ? wg0 : ((j == 1u) ? wg1 : wg2))
        : ((j == 0u) ? wf0 : ((j == 1u) ? wf1 : wf2));
    if (wr < p.n) {
        device const block_q8_0 * blk = w_mat + ulong(wr) * 2u + b;
        const half d = blk->d;
        device const char2 * q2 = (device const char2 *)blk->qs + (hb << 3);
        #pragma clang loop unroll(full)
        for (uint q = 0; q < 8u; ++q) {
            const char2 cv = q2[q];
            s_w[branch][wr_loc][wo + 2u * q] = d * half(cv.x);
            s_w[branch][wr_loc][wo + 2u * q + 1u] = d * half(cv.y);
        }
    } else {
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 16u; ++i) {
            s_w[branch][wr_loc][wo + i] = 0.0h;
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 acc0(0.0f);
    simdgroup_float8x8 acc1(0.0f);
    const uint sg_b = sg >> 1;
    const uint sg_c = (sg & 1u) << 3;
    #pragma clang loop unroll(full)
    for (uint k8 = 0; k8 < 64u; k8 += 8u) {
        simdgroup_half8x8 a0, a1, b_mat;
        simdgroup_load(a0, &s_gate[0][k8], 72);
        simdgroup_load(a1, &s_gate[8][k8], 72);
        simdgroup_load(b_mat, &s_w[sg_b][sg_c][k8], 72, 0, true);
        simdgroup_multiply_accumulate(acc0, a0, b_mat, acc0);
        simdgroup_multiply_accumulate(acc1, a1, b_mat, acc1);
    }

    simdgroup_store(acc0, &s_out[sg_b][0][sg_c], 16);
    simdgroup_store(acc1, &s_out[sg_b][8][sg_c], 16);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint cur_slice = p.is_swa ? 0u : j;
    const uint cc = tid & 15u;
    const uint row = n0 + cc;
    for (uint base_r = 0u; base_r < p.m; base_r += 8u) {
        const uint rr = base_r + (tid >> 4);
        float y = 0.0f;
        if (rr < p.m && row < p.n) {
            const float x = cur_base[(cur_slice * p.m + rr) * p.n + row];
            const float mv = msg_base[(j * p.m + rr) * p.n + row];
            y = (x - precise::tanh(s_out[1][rr][cc]) * x) + precise::tanh(s_out[0][rr][cc]) * mv;
            out_base[(j * p.m + rr) * p.n + row] = y;
        }
        float sq = y * y;
        sq += simd_shuffle_down(sq, 8);
        sq += simd_shuffle_down(sq, 4);
        sq += simd_shuffle_down(sq, 2);
        sq += simd_shuffle_down(sq, 1);
        if (rr < p.m && cc == 0u) {
            out_sq_partials[(j * p.m + rr) * 144u + tgp.x] = sq;
        }
    }
}

kernel void block_mix_batch_stage1_f32(
    constant BlockMixBatchParams & p [[buffer(0)]],
    device const float4 * blocks [[buffer(1)]],
    device const float4 * cur [[buffer(2)]],
    device const float4 * queries [[buffer(3)]],
    device float * partials [[buffer(4)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    const uint chunk = tgp.x;
    const uint tok = tgp.y;
    const uint d4 = p.d >> 2;
    const uint i = chunk * 32u + lane;
    const uint m_states = p.n_blocks + 1u;
    const uint nq = p.n_queries;

    float4 qv[4];
    for (uint q = 0; q < nq; ++q) {
        qv[q] = queries[q * d4 + i];
    }
    device float * dst = partials + (tok * 18u + chunk) * 25u;
    for (uint s = 0; s < m_states; ++s) {
        const float4 v = (s < p.n_blocks)
            ? blocks[(s * p.m + tok) * d4 + i]
            : cur[tok * d4 + i];
        const float sq = simd_sum(dot(v, v));
        if (lane == 0) {
            dst[s] = sq;
        }
        for (uint q = 0; q < nq; ++q) {
            const float qd = simd_sum(dot(v, qv[q]));
            if (lane == 0) {
                dst[5u + q * 5u + s] = qd;
            }
        }
    }
}

kernel void block_mix_batch_stage2_f32(
    constant BlockMixBatchParams & p [[buffer(0)]],
    device const float4 * blocks [[buffer(1)]],
    device const float4 * cur [[buffer(2)]],
    device const float * partials [[buffer(3)]],
    device float4 * out [[buffer(4)]],
    device float * out_sq_partials [[buffer(5)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    const uint chunk = tgp.x;
    const uint tok = tgp.y;
    const uint d4 = p.d >> 2;
    const uint i = chunk * 32u + lane;
    const uint m_states = p.n_blocks + 1u;
    const uint nq = p.n_queries;
    const float scale = rsqrt(float(p.d));
    device const float * tok_part = partials + tok * (18u * 25u);

    float inv[5];
    for (uint s = 0; s < m_states; ++s) {
        const float v = (lane < 18u) ? tok_part[lane * 25u + s] : 0.0f;
        inv[s] = rsqrt(simd_sum(v) / float(p.d) + 1.0e-6f);
    }

    float4 vs[5];
    for (uint s = 0; s < m_states; ++s) {
        vs[s] = (s < p.n_blocks)
            ? blocks[(s * p.m + tok) * d4 + i]
            : cur[tok * d4 + i];
    }

    for (uint q = 0; q < nq; ++q) {
        float logits[5];
        float max_v = -1.0e30f;
        for (uint s = 0; s < m_states; ++s) {
            const float v = (lane < 18u) ? tok_part[lane * 25u + 5u + q * 5u + s] : 0.0f;
            logits[s] = simd_sum(v) * inv[s] * scale;
            max_v = max(max_v, logits[s]);
        }
        float sum_e = 0.0f;
        for (uint s = 0; s < m_states; ++s) {
            logits[s] = exp(logits[s] - max_v);
            sum_e += logits[s];
        }
        const float inv_e = 1.0f / sum_e;
        float4 acc = float4(0.0f);
        for (uint s = 0; s < m_states; ++s) {
            acc = fma(float4((logits[s] * inv_e) * inv[s]), vs[s], acc);
        }
        out[(q * p.m + tok) * d4 + i] = acc;
        if (p.norm_mode != 0u) {
            const float sq = simd_sum(dot(acc, acc));
            if (lane == 0) {
                out_sq_partials[(tok * 4u + q) * 18u + chunk] = sq;
            }
        }
    }
}

kernel void rms_norm_batch_finish_f32(
    constant BlockMixBatchParams & p [[buffer(0)]],
    device const float * out_sq_partials [[buffer(1)]],
    device const float4 * w0 [[buffer(2)]],
    device const float4 * w1 [[buffer(3)]],
    device const float4 * w2 [[buffer(4)]],
    device float4 * data [[buffer(5)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    const uint chunk = tgp.x;
    const uint tok = tgp.y;
    const uint d4 = p.d >> 2;
    const uint i = chunk * 32u + lane;
    for (uint q = 0; q < p.n_queries; ++q) {
        const float v = (lane < 18u) ? out_sq_partials[(tok * 4u + q) * 18u + lane] : 0.0f;
        const float inv = rsqrt(simd_sum(v) / float(p.d) + 1.0e-6f);
        device const float4 * nw = (p.norm_mode == 1u || q == 0u) ? w0 : ((q == 1u) ? w1 : w2);
        data[(q * p.m + tok) * d4 + i] = data[(q * p.m + tok) * d4 + i] * inv * nw[i];
    }
}

kernel void block_mix_batch_f32(
    constant BlockMixBatchParams & p [[buffer(0)]],
    device const float4 * blocks [[buffer(1)]],
    device const float4 * cur [[buffer(2)]],
    device const float4 * queries [[buffer(3)]],
    device const float4 * nw0 [[buffer(4)]],
    device const float4 * nw1 [[buffer(5)]],
    device const float4 * nw2 [[buffer(6)]],
    device float4 * out [[buffer(7)]],
    uint tok [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    if (tok >= p.m) {
        return;
    }
    const uint d4 = p.d >> 2;
    const uint m_states = p.n_blocks + 1u;
    const uint nq = p.n_queries;

    threadgroup float s_sq[4][5];
    threadgroup float s_qd[4][4][5];
    threadgroup float s_w[4][5];
    threadgroup float s_osq[4][3];
    threadgroup float s_oinv[3];

    for (uint s = 0; s < m_states; ++s) {
        float sq_s = 0.0f;
        float qd0 = 0.0f, qd1 = 0.0f, qd2 = 0.0f, qd3 = 0.0f;
        for (uint i = tid; i < d4; i += 128u) {
            const float4 v = (s < p.n_blocks)
                ? blocks[(s * p.m + tok) * d4 + i]
                : cur[tok * d4 + i];
            sq_s += dot(v, v);
            qd0 += dot(v, queries[i]);
            if (nq > 1u) { qd1 += dot(v, queries[d4 + i]); }
            if (nq > 2u) { qd2 += dot(v, queries[2u * d4 + i]); }
            if (nq > 3u) { qd3 += dot(v, queries[3u * d4 + i]); }
        }
        const float sum_sq = simd_sum(sq_s);
        const float sum_q0 = simd_sum(qd0);
        const float sum_q1 = (nq > 1u) ? simd_sum(qd1) : 0.0f;
        const float sum_q2 = (nq > 2u) ? simd_sum(qd2) : 0.0f;
        const float sum_q3 = (nq > 3u) ? simd_sum(qd3) : 0.0f;
        if (lane == 0) {
            s_sq[sg][s] = sum_sq;
            s_qd[sg][0][s] = sum_q0;
            if (nq > 1u) { s_qd[sg][1][s] = sum_q1; }
            if (nq > 2u) { s_qd[sg][2][s] = sum_q2; }
            if (nq > 3u) { s_qd[sg][3][s] = sum_q3; }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        float inv[5];
        for (uint s = 0; s < m_states; ++s) {
            const float tot = s_sq[0][s] + s_sq[1][s] + s_sq[2][s] + s_sq[3][s];
            inv[s] = rsqrt(tot / float(p.d) + 1.0e-6f);
        }
        const float scale = rsqrt(float(p.d));
        for (uint q = 0; q < nq; ++q) {
            float logits[5];
            float max_v = -1.0e30f;
            for (uint s = 0; s < m_states; ++s) {
                const float tot = s_qd[0][q][s] + s_qd[1][q][s] + s_qd[2][q][s] + s_qd[3][q][s];
                logits[s] = tot * inv[s] * scale;
                max_v = max(max_v, logits[s]);
            }
            float sum_e = 0.0f;
            for (uint s = 0; s < m_states; ++s) {
                logits[s] = exp(logits[s] - max_v);
                sum_e += logits[s];
            }
            const float inv_e = 1.0f / sum_e;
            for (uint s = 0; s < m_states; ++s) {
                s_w[q][s] = (logits[s] * inv_e) * inv[s];
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint q = 0; q < nq; ++q) {
        float osq_q = 0.0f;
        for (uint i = tid; i < d4; i += 128u) {
            float4 acc = float4(0.0f);
            for (uint s = 0; s < m_states; ++s) {
                const float4 v = (s < p.n_blocks)
                    ? blocks[(s * p.m + tok) * d4 + i]
                    : cur[tok * d4 + i];
                acc = fma(float4(s_w[q][s]), v, acc);
            }
            out[(q * p.m + tok) * d4 + i] = acc;
            if (p.norm_mode != 0u) {
                osq_q += dot(acc, acc);
            }
        }
        if (p.norm_mode != 0u) {
            const float sum_o = simd_sum(osq_q);
            if (lane == 0) {
                s_osq[sg][q] = sum_o;
            }
        }
    }
    if (p.norm_mode == 0u) {
        return;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        for (uint q = 0; q < nq; ++q) {
            const float tot = s_osq[0][q] + s_osq[1][q] + s_osq[2][q] + s_osq[3][q];
            s_oinv[q] = rsqrt(tot / float(p.d) + 1.0e-6f);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint q = 0; q < nq; ++q) {
        device const float4 * nw = (p.norm_mode == 1u || q == 0u) ? nw0 : ((q == 1u) ? nw1 : nw2);
        const float inv_o = s_oinv[q];
        for (uint i = tid; i < d4; i += 128u) {
            out[(q * p.m + tok) * d4 + i] = out[(q * p.m + tok) * d4 + i] * inv_o * nw[i];
        }
    }
}

kernel void control_concat_batch_f32(
    constant uint & d [[buffer(0)]],
    device const float4 * cur [[buffer(1)]],
    device const float4 * msg [[buffer(2)]],
    device float4 * out [[buffer(3)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    const uint d4 = d >> 2;
    const uint tok = tgp.y;
    device const float4 * src = (tgp.x == 0u) ? (cur + tok * d4) : (msg + tok * d4);
    device float4 * dst = out + (tok * 2u + tgp.x) * d4;

    float partial = 0.0f;
    for (uint i = tid; i < d4; i += 128u) {
        const float4 v = src[i];
        partial += dot(v, v);
    }
    const float sg_sum = simd_sum(partial);
    threadgroup float s_red[4];
    if (lane == 0) {
        s_red[sg] = sg_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float total = s_red[0] + s_red[1] + s_red[2] + s_red[3];
    const float inv = rsqrt(total / float(d) + 1.0e-6f);
    for (uint i = tid; i < d4; i += 128u) {
        dst[i] = src[i] * inv;
    }
}

kernel void control_combine_batch_f32(
    constant uint & n4 [[buffer(0)]],
    device const float4 * cur [[buffer(1)]],
    device const float4 * msg [[buffer(2)]],
    device const float4 * gain [[buffer(3)]],
    device const float4 * forget [[buffer(4)]],
    device float4 * out [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= n4) {
        return;
    }
    const float4 x = cur[gid];
    const float4 fg = precise::tanh(forget[gid]) * x;
    const float4 gn = precise::tanh(gain[gid]) * msg[gid];
    out[gid] = (x - fg) + gn;
}

kernel void conv4_batch_f32(
    constant Conv4BatchParams & p [[buffer(0)]],
    device const float * cur [[buffer(1)]],
    device const float4 * weight [[buffer(2)]],
    device const float * dynamic [[buffer(3)]],
    device float * state [[buffer(4)]],
    device float * out [[buffer(5)]],
    uint c [[thread_position_in_grid]]
) {
    if (c >= p.channels) {
        return;
    }
    device float * st = state + c * 3u;
    float s0 = st[0];
    float s1 = st[1];
    float s2 = st[2];
    const float4 cw = weight[c];
    const uint head = c / p.head_dim;

    for (uint t = 0; t < p.m; ++t) {
        const float s3 = cur[t * p.channels + c];
        const float4 sample = float4(s0, s1, s2, s3);
        float acc = dot(sample, cw);
        if (p.has_dynamic) {
            device const float * dyn = dynamic + t * 32u + head * 4u;
            acc += s3 * dyn[0] + s2 * dyn[1] + s1 * dyn[2] + s0 * dyn[3];
        }
        out[t * p.channels + c] = (s3 + acc) * p.inv_sqrt_scale;
        s0 = s1;
        s1 = s2;
        s2 = s3;
    }
    st[0] = s0;
    st[1] = s1;
    st[2] = s2;
}

inline float4 conv4_tree_sample(
    uint t,
    uint use_tree,
    device const TreeRow * tree,
    float st0,
    float st1,
    float st2,
    thread const float own[16]
) {
    const float s3 = own[t];
    if (use_tree == 0u) {
        const float s2 = (t >= 1u) ? own[t - 1u] : st2;
        const float s1 = (t >= 2u) ? own[t - 2u] : ((t == 1u) ? st2 : st1);
        const float s0 = (t >= 3u) ? own[t - 3u] : ((t == 2u) ? st2 : ((t == 1u) ? st1 : st0));
        return float4(s0, s1, s2, s3);
    }
    const ushort p1 = tree[t].parent;
    if (p1 == 0xFFFFu) {
        return float4(st0, st1, st2, s3);
    }
    const ushort p2 = tree[p1].parent;
    if (p2 == 0xFFFFu) {
        return float4(st1, st2, own[p1], s3);
    }
    const ushort p3 = tree[p2].parent;
    if (p3 == 0xFFFFu) {
        return float4(st2, own[p2], own[p1], s3);
    }
    return float4(own[p3], own[p2], own[p1], s3);
}

kernel void conv4_verify_kv_f32(
    constant Conv4VerifyKvParams & p [[buffer(0)]],
    device const float * k_raw [[buffer(1)]],
    device const float * v_raw [[buffer(2)]],
    device const float4 * k_w [[buffer(3)]],
    device const float4 * v_w [[buffer(4)]],
    device const float * k_dyn [[buffer(5)]],
    device const float * v_dyn [[buffer(6)]],
    device const float * state [[buffer(7)]],
    device float * k_out [[buffer(8)]],
    device float * v_out [[buffer(9)]],
    device float * conv_tape [[buffer(10)]],
    device const TreeRow * tree [[buffer(11)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= 2048u) {
        return;
    }
    const bool is_v = gid >= 1024u;
    const uint c = is_v ? (gid - 1024u) : gid;
    device const float * cur = is_v ? v_raw : k_raw;
    const float4 cw = is_v ? v_w[c] : k_w[c];
    device const float * dyn_base = is_v ? v_dyn : k_dyn;
    device const float * st = state + gid * 3u;
    device float * dst = is_v ? v_out : k_out;
    const uint head = c >> 7;

    const float st0 = st[0];
    const float st1 = st[1];
    const float st2 = st[2];
    float own[16];
    for (uint t = 0; t < p.m; ++t) {
        const float s3 = cur[t * 1024u + c];
        own[t] = s3;
        conv_tape[t * p.tape_step_stride + p.tape_chan_offset + gid] = s3;
        const float4 sample = conv4_tree_sample(t, p.use_tree, tree, st0, st1, st2, own);
        float acc = dot(sample, cw);
        if (p.has_dynamic) {
            device const float * dyn = dyn_base + t * 32u + head * 4u;
            acc += sample.w * dyn[0] + sample.z * dyn[1] + sample.y * dyn[2] + sample.x * dyn[3];
        }
        dst[t * 1024u + c] = (s3 + acc) * p.inv_sqrt_scale;
    }
}

kernel void wo_post_conv_verify_f32(
    constant WoPostConvVerifyParams & p [[buffer(0)]],
    device const float * wo_out [[buffer(1)]],
    device const float4 * weight [[buffer(2)]],
    device const float * state [[buffer(3)]],
    device const float * cur [[buffer(4)]],
    device float * blocks [[buffer(5)]],
    device float * ffn_inp [[buffer(6)]],
    device float * conv_tape [[buffer(7)]],
    device const TreeRow * tree [[buffer(8)]],
    uint c [[thread_position_in_grid]]
) {
    if (c >= p.d) {
        return;
    }
    device const float * st = state + c * 3u;
    const float st0 = st[0];
    const float st1 = st[1];
    const float st2 = st[2];
    const float4 cw = weight[c];
    float own[16];

    for (uint t = 0; t < p.m; ++t) {
        const uint idx = t * p.d + c;
        const float s3 = wo_out[idx];
        own[t] = s3;
        conv_tape[t * p.tape_step_stride + p.tape_chan_offset + c] = s3;
        const float4 sample = conv4_tree_sample(t, p.use_tree, tree, st0, st1, st2, own);
        const float post = (s3 + dot(sample, cw)) * p.inv_sqrt_scale;
        const float cv = cur[idx];
        if (p.push_block != 0u) {
            blocks[(p.n_blocks_before * p.m + t) * p.d + c] = cv;
            ffn_inp[idx] = post;
        } else {
            ffn_inp[idx] = cv + post;
        }
    }
}

kernel void moe_reduce_conv4_verify_add_f32(
    constant MoeReduceConvVerifyParams & p [[buffer(0)]],
    device const float * partial [[buffer(1)]],
    device const float * expert_weights [[buffer(2)]],
    device const float4 * weight [[buffer(3)]],
    device const float * state [[buffer(4)]],
    device const float * ffn_inp [[buffer(5)]],
    device float * cur [[buffer(6)]],
    device float * conv_tape [[buffer(7)]],
    device const TreeRow * tree [[buffer(8)]],
    uint c [[thread_position_in_grid]]
) {
    if (c >= p.d) {
        return;
    }
    device const float * st = state + c * 3u;
    const float st0 = st[0];
    const float st1 = st[1];
    const float st2 = st[2];
    const float4 cw = weight[c];
    float own[16];

    for (uint t = 0; t < p.m; ++t) {
        float s3 = 0.0f;
        #pragma clang loop unroll(full)
        for (uint slot = 0; slot < 8; ++slot) {
            s3 = fma(expert_weights[t * 8u + slot], partial[(t * 8u + slot) * p.d + c], s3);
        }
        own[t] = s3;
        conv_tape[t * p.tape_step_stride + p.tape_chan_offset + c] = s3;
        const float4 sample = conv4_tree_sample(t, p.use_tree, tree, st0, st1, st2, own);
        const float post = (s3 + dot(sample, cw)) * p.inv_sqrt_scale;
        const uint idx = t * p.d + c;
        cur[idx] = ffn_inp[idx] + post;
    }
}

kernel void conv4_commit_path_f32(
    constant Conv4CommitParams & p [[buffer(0)]],
    device const float * conv_tape [[buffer(1)]],
    device const uint * path_rows [[buffer(2)]],
    device float * conv_state [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.total_channels) {
        return;
    }
    device float * st = conv_state + gid * 3u;
    const float old0 = st[0];
    const float old1 = st[1];
    const float old2 = st[2];
    const int n_keep = int(p.n_keep);
    float out_st[3];
    #pragma clang loop unroll(full)
    for (int j = 0; j < 3; ++j) {
        const int idx = n_keep - 3 + j;
        if (idx < 0) {
            out_st[j] = (idx == -3) ? old0 : ((idx == -2) ? old1 : old2);
        } else {
            const uint row = path_rows[idx];
            out_st[j] = conv_tape[row * p.tape_step_stride + gid];
        }
    }
    st[0] = out_st[0];
    st[1] = out_st[1];
    st[2] = out_st[2];
}

kernel void kv_path_commit_f16(
    constant KvPathCommitParams & p [[buffer(0)]],
    device const uint * path_rows [[buffer(1)]],
    device half4 * k_cache [[buffer(2)]],
    device half4 * v_cache [[buffer(3)]],
    device const uint * page_table [[buffer(4)]],
    uint kh [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    device half4 * k_head = k_cache + (kh * p.capacity) * 32u;
    device half4 * v_head = v_cache + (kh * p.capacity) * 32u;
    for (uint d = 1u; d < p.n_keep; ++d) {
        const uint src_row = path_rows[d];
        if (src_row == d) {
            continue;
        }
        if (p.is_swa != 0u) {
            const uint src_pos = (p.pos0 + src_row) & 1023u;
            const uint dst_pos = (p.pos0 + d) & 1023u;
            k_head[dst_pos * 32u + lane] = k_head[src_pos * 32u + lane];
            v_head[dst_pos * 32u + lane] = v_head[src_pos * 32u + lane];
        } else {
            const ulong src_off = paged_kv_row(page_table, p.global_idx, kh, p.pos0 + src_row) * 32ul + ulong(lane);
            const ulong dst_off = paged_kv_row(page_table, p.global_idx, kh, p.pos0 + d) * 32ul + ulong(lane);
            k_cache[dst_off] = k_cache[src_off];
            v_cache[dst_off] = v_cache[src_off];
        }
    }
}

kernel void kv_path_commit_turbo(
    constant KvPathCommitParams & p [[buffer(0)]],
    device const uint * path_rows [[buffer(1)]],
    device block_q8_0 * k_cache_q8 [[buffer(2)]],
    device uchar * v_cache_t3 [[buffer(3)]],
    device half * v_scales_t3 [[buffer(4)]],
    device const uint * page_table [[buffer(5)]],
    uint kh [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    for (uint d = 1u; d < p.n_keep; ++d) {
        const uint src_row = path_rows[d];
        if (src_row == d) {
            continue;
        }
        const ulong src_idx = paged_kv_row(page_table, p.global_idx, kh, p.pos0 + src_row);
        const ulong dst_idx = paged_kv_row(page_table, p.global_idx, kh, p.pos0 + d);
        device const uchar * ks = (device const uchar *)(k_cache_q8 + src_idx * 4ul);
        device uchar * kd = (device uchar *)(k_cache_q8 + dst_idx * 4ul);
        for (uint b = lane; b < 136u; b += 32u) {
            kd[b] = ks[b];
        }
        device const uchar * vs = v_cache_t3 + src_idx * 48ul;
        device uchar * vd = v_cache_t3 + dst_idx * 48ul;
        for (uint b = lane; b < 48u; b += 32u) {
            vd[b] = vs[b];
        }
        if (lane == 0u) {
            v_scales_t3[dst_idx] = v_scales_t3[src_idx];
        }
    }
}

kernel void attn_prep_batch_f16(
    constant AttnPrepBatchParams & p [[buffer(0)]],
    device float4 * q [[buffer(1)]],
    device const float4 * q_clip [[buffer(2)]],
    device const float * r [[buffer(3)]],
    device const float * r_clip [[buffer(4)]],
    device const float4 * rel_bias [[buffer(5)]],
    device float * rel_table [[buffer(6)]],
    device const float4 * k_conv [[buffer(7)]],
    device const float4 * v_conv [[buffer(8)]],
    device half4 * k_cache [[buffer(9)]],
    device half4 * v_cache [[buffer(10)]],
    device const TreeRow * tree [[buffer(11)]],
    device const uint * page_table [[buffer(12)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    const uint tok = tgp.y;
    const uint pos_phys = p.pos0 + tok;
    const uint pos_t = p.pos0 + (p.use_tree ? uint(tree[tok].depth) : tok);
    const float tau = p.is_swa ? 1.0f : (1.0f + 0.1f * log(max(1.0f, float(pos_t + 1u) / 8192.0f)));

    if (tgp.x < 24u) {
        const uint h = tgp.x;
        const uint idx4 = (tok * 24u + h) * 32u + lane;
        float4 qv = q[idx4] * q_clip[h * 32u + lane];
        const float qn = sqrt(simd_sum(dot(qv, qv))) + 1.0e-6f;
        q[idx4] = qv * (clamp(22.627417f / qn, 0.0f, 1.0f) * tau);

        const uint ridx = (tok * 24u + h) * 16u + lane;
        float rv = (lane < 16u) ? (r[ridx] * r_clip[h * 16u + lane]) : 0.0f;
        const float rn = sqrt(simd_sum(rv * rv)) + 1.0e-6f;
        threadgroup float s_r[16];
        if (lane < 16u) {
            s_r[lane] = rv * (clamp(8.0f / rn, 0.0f, 1.0f) * tau);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float4 r0 = float4(s_r[0], s_r[1], s_r[2], s_r[3]);
        const float4 r1 = float4(s_r[4], s_r[5], s_r[6], s_r[7]);
        const float4 r2 = float4(s_r[8], s_r[9], s_r[10], s_r[11]);
        const float4 r3 = float4(s_r[12], s_r[13], s_r[14], s_r[15]);
        const uint n_dist = min(pos_t + 1u, 1024u);
        device float * table_h = rel_table + (tok * 24u + h) * 1024u;
        for (uint d = lane; d < n_dist; d += 32u) {
            device const float4 * bp = rel_bias + d * 4u;
            table_h[d] = dot(r0, bp[0]) + dot(r1, bp[1]) + dot(r2, bp[2]) + dot(r3, bp[3]);
        }
        return;
    }

    const uint kh = tgp.x - 24u;
    const uint src4 = (tok * 8u + kh) * 32u + lane;
    float4 kv = k_conv[src4];
    const float kn = sqrt(simd_sum(dot(kv, kv))) + 1.0e-6f;
    kv *= clamp(22.627417f / kn, 0.0f, 1.0f);

    float4 vv = v_conv[src4];
    const float v_inv = rsqrt(simd_sum(dot(vv, vv)) / 128.0f + 1.0e-6f);
    vv *= v_inv;

    const ulong dst = (p.is_swa != 0u)
        ? (ulong(kh * p.capacity + (pos_phys & 1023u)) * 32ul + ulong(lane))
        : (paged_kv_row(page_table, p.global_idx, kh, pos_phys) * 32ul + ulong(lane));
    k_cache[dst] = half4(kv);
    v_cache[dst] = half4(vv);
}

kernel void attn_prep_batch_turbo(
    constant AttnPrepBatchParams & p [[buffer(0)]],
    device float4 * q [[buffer(1)]],
    device const float4 * q_clip [[buffer(2)]],
    device const float * r [[buffer(3)]],
    device const float * r_clip [[buffer(4)]],
    device const float4 * rel_bias [[buffer(5)]],
    device float * rel_table [[buffer(6)]],
    device const float4 * k_conv [[buffer(7)]],
    device const float4 * v_conv [[buffer(8)]],
    device block_q8_0 * k_cache_q8 [[buffer(9)]],
    device uchar * v_cache_t3 [[buffer(10)]],
    device half * v_scales_t3 [[buffer(11)]],
    device const TreeRow * tree [[buffer(12)]],
    device const uint * page_table [[buffer(13)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    const uint tok = tgp.y;
    const uint pos_phys = p.pos0 + tok;
    const uint pos_t = p.pos0 + (p.use_tree ? uint(tree[tok].depth) : tok);
    const float tau = 1.0f + 0.1f * log(max(1.0f, float(pos_t + 1u) / 8192.0f));

    if (tgp.x < 24u) {
        const uint h = tgp.x;
        const uint idx4 = (tok * 24u + h) * 32u + lane;
        float4 qv = q[idx4] * q_clip[h * 32u + lane];
        const float qn = sqrt(simd_sum(dot(qv, qv))) + 1.0e-6f;
        q[idx4] = qv * (clamp(22.627417f / qn, 0.0f, 1.0f) * tau);

        const uint ridx = (tok * 24u + h) * 16u + lane;
        float rv = (lane < 16u) ? (r[ridx] * r_clip[h * 16u + lane]) : 0.0f;
        const float rn = sqrt(simd_sum(rv * rv)) + 1.0e-6f;
        threadgroup float s_r[16];
        if (lane < 16u) {
            s_r[lane] = rv * (clamp(8.0f / rn, 0.0f, 1.0f) * tau);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float4 r0 = float4(s_r[0], s_r[1], s_r[2], s_r[3]);
        const float4 r1 = float4(s_r[4], s_r[5], s_r[6], s_r[7]);
        const float4 r2 = float4(s_r[8], s_r[9], s_r[10], s_r[11]);
        const float4 r3 = float4(s_r[12], s_r[13], s_r[14], s_r[15]);
        const uint n_dist = min(pos_t + 1u, 1024u);
        device float * table_h = rel_table + (tok * 24u + h) * 1024u;
        for (uint d = lane; d < n_dist; d += 32u) {
            device const float4 * bp = rel_bias + d * 4u;
            table_h[d] = dot(r0, bp[0]) + dot(r1, bp[1]) + dot(r2, bp[2]) + dot(r3, bp[3]);
        }
        return;
    }

    const uint kh = tgp.x - 24u;
    const uint src4 = (tok * 8u + kh) * 32u + lane;
    float4 kv = k_conv[src4];
    const float kn = sqrt(simd_sum(dot(kv, kv))) + 1.0e-6f;
    kv *= clamp(22.627417f / kn, 0.0f, 1.0f);

    float amax = max(max(fabs(kv.x), fabs(kv.y)), max(fabs(kv.z), fabs(kv.w)));
    amax = max(amax, simd_shuffle_xor(amax, 4));
    amax = max(amax, simd_shuffle_xor(amax, 2));
    amax = max(amax, simd_shuffle_xor(amax, 1));
    const float k_d = amax / 127.0f;
    const float k_inv_d = (k_d > 0.0f) ? (1.0f / k_d) : 0.0f;
    const ulong row_idx = paged_kv_row(page_table, p.global_idx, kh, pos_phys);
    device block_q8_0 * k_blk = k_cache_q8 + row_idx * 4ul + ulong(lane >> 3);
    const uint sub = lane & 7u;
    if (sub == 0u) {
        k_blk->d = half(k_d);
    }
    const float4 kq = clamp(rint(kv * k_inv_d), -127.0f, 127.0f);
    k_blk->qs[sub * 4u + 0u] = int8_t(kq.x);
    k_blk->qs[sub * 4u + 1u] = int8_t(kq.y);
    k_blk->qs[sub * 4u + 2u] = int8_t(kq.z);
    k_blk->qs[sub * 4u + 3u] = int8_t(kq.w);

    float4 vv = v_conv[src4];
    const float v_inv = rsqrt(simd_sum(dot(vv, vv)) / 128.0f + 1.0e-6f);
    vv *= v_inv;
    const float4 y = wht128_simd(vv * turbo_sign4(lane), lane);
    const float y_rms = sqrt(simd_sum(dot(y, y)) / 128.0f);
    const float y_inv = (y_rms > 1.0e-8f) ? (1.0f / y_rms) : 0.0f;
    const float4 yn = y * y_inv;
    const uint bits12 = quant_turbo3(yn.x)
        | (quant_turbo3(yn.y) << 3)
        | (quant_turbo3(yn.z) << 6)
        | (quant_turbo3(yn.w) << 9);
    const uint hi12 = simd_shuffle_down(bits12, 1);
    if ((lane & 1u) == 0u) {
        const uint packed24 = bits12 | (hi12 << 12);
        device uchar * v_row = v_cache_t3 + row_idx * 48ul + ulong((lane >> 1) * 3u);
        v_row[0] = uchar(packed24 & 0xFFu);
        v_row[1] = uchar((packed24 >> 8) & 0xFFu);
        v_row[2] = uchar((packed24 >> 16) & 0xFFu);
    }
    if (lane == 0u) {
        v_scales_t3[row_idx] = half(y_rms);
    }
}

kernel void inkling_attn_prefill_f16(
    constant AttnPrefillParams & p [[buffer(0)]],
    device const float4 * q [[buffer(1)]],
    device const half4 * k_cache [[buffer(2)]],
    device const half4 * v_cache [[buffer(3)]],
    device const float * rel_table [[buffer(4)]],
    device const float * sinks [[buffer(5)]],
    device const float4 * gate [[buffer(6)]],
    device float4 * out [[buffer(7)]],
    device const TreeRow * tree [[buffer(8)]],
    device const uint * page_table [[buffer(9)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    const uint head = tgp.x;
    const uint tok = tgp.y;
    const uint depth_q = p.use_tree ? uint(tree[tok].depth) : tok;
    const uint pos_q = p.pos0 + depth_q;
    const uint qh = tok * 24u + head;
    const uint kv_head = head / 3u;
    const float4 q_val = q[qh * 32u + lane] * p.scale;
    const float sink_h = sinks[qh];
    device const half4 * k_head = k_cache + (kv_head * p.capacity) * 32u;
    device const half4 * v_head = v_cache + (kv_head * p.capacity) * 32u;
    device const float * rel_h = rel_table + qh * 1024u;

    const uint t_start = (p.is_swa && pos_q >= 1024u) ? (pos_q - 1023u) : 0u;
    float m_sg = -1.0e30f;
    float l_sg = 0.0f;
    float4 acc_sg = float4(0.0f);

    if (p.use_tree == 0u) {
        for (uint t = t_start + sg; t <= pos_q; t += 4u) {
            float4 k_val;
            float4 v_val;
            if (p.is_swa != 0u) {
                const uint phys_t = t & 1023u;
                k_val = float4(k_head[phys_t * 32u + lane]);
                v_val = float4(v_head[phys_t * 32u + lane]);
            } else {
                const ulong off = paged_kv_row(page_table, p.global_idx, kv_head, t) * 32ul + ulong(lane);
                k_val = float4(k_cache[off]);
                v_val = float4(v_cache[off]);
            }
            const float qk = simd_sum(dot(q_val, k_val));
            const uint dist = pos_q - t;
            const float bias = (dist < 1024u) ? rel_h[dist] : 0.0f;
            const float logit = qk + bias - sink_h;

            const float new_m = (l_sg == 0.0f) ? logit : max(m_sg, logit);
            const float alpha = (l_sg == 0.0f) ? 0.0f : exp(m_sg - new_m);
            const float prob = exp(logit - new_m);
            acc_sg = fma(float4(prob), v_val, acc_sg * alpha);
            l_sg = l_sg * alpha + prob;
            m_sg = new_m;
        }
    } else {
        for (uint t = t_start + sg; t < p.pos0; t += 4u) {
            float4 k_val;
            float4 v_val;
            if (p.is_swa != 0u) {
                const uint phys_t = t & 1023u;
                k_val = float4(k_head[phys_t * 32u + lane]);
                v_val = float4(v_head[phys_t * 32u + lane]);
            } else {
                const ulong off = paged_kv_row(page_table, p.global_idx, kv_head, t) * 32ul + ulong(lane);
                k_val = float4(k_cache[off]);
                v_val = float4(v_cache[off]);
            }
            const float qk = simd_sum(dot(q_val, k_val));
            const uint dist = pos_q - t;
            const float bias = (dist < 1024u) ? rel_h[dist] : 0.0f;
            const float logit = qk + bias - sink_h;

            const float new_m = (l_sg == 0.0f) ? logit : max(m_sg, logit);
            const float alpha = (l_sg == 0.0f) ? 0.0f : exp(m_sg - new_m);
            const float prob = exp(logit - new_m);
            acc_sg = fma(float4(prob), v_val, acc_sg * alpha);
            l_sg = l_sg * alpha + prob;
            m_sg = new_m;
        }
        const uint anc = tree[tok].ancestors;
        for (uint j = sg; j < p.m; j += 4u) {
            if ((anc & (1u << j)) == 0u) {
                continue;
            }
            float4 k_val;
            float4 v_val;
            if (p.is_swa != 0u) {
                const uint phys_t = (p.pos0 + j) & 1023u;
                k_val = float4(k_head[phys_t * 32u + lane]);
                v_val = float4(v_head[phys_t * 32u + lane]);
            } else {
                const ulong off = paged_kv_row(page_table, p.global_idx, kv_head, p.pos0 + j) * 32ul + ulong(lane);
                k_val = float4(k_cache[off]);
                v_val = float4(v_cache[off]);
            }
            const float qk = simd_sum(dot(q_val, k_val));
            const uint dist = depth_q - uint(tree[j].depth);
            const float bias = (dist < 1024u) ? rel_h[dist] : 0.0f;
            const float logit = qk + bias - sink_h;

            const float new_m = (l_sg == 0.0f) ? logit : max(m_sg, logit);
            const float alpha = (l_sg == 0.0f) ? 0.0f : exp(m_sg - new_m);
            const float prob = exp(logit - new_m);
            acc_sg = fma(float4(prob), v_val, acc_sg * alpha);
            l_sg = l_sg * alpha + prob;
            m_sg = new_m;
        }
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
        float m = 0.0f;
        for (uint s = 0; s < 4; ++s) {
            if (s_l[s] > 0.0f) {
                m = max(m, s_m[s]);
            }
        }
        float total_l = exp(-m);
        float4 total_acc = float4(0.0f);
        for (uint s = 0; s < 4; ++s) {
            if (s_l[s] > 0.0f) {
                const float c = exp(s_m[s] - m);
                total_l += s_l[s] * c;
                total_acc = fma(s_acc[s][lane], float4(c), total_acc);
            }
        }
        const float4 g_val = gate[qh * 32u + lane];
        const float4 g_sig = 1.0f / (1.0f + exp(-g_val));
        out[qh * 32u + lane] = (total_acc / total_l) * g_sig;
    }
}

kernel void inkling_attn_prefill_turbo(
    constant AttnPrefillParams & p [[buffer(0)]],
    device const float4 * q [[buffer(1)]],
    device const block_q8_0 * k_cache_q8 [[buffer(2)]],
    device const uchar * v_cache_t3 [[buffer(3)]],
    device const half * v_scales_t3 [[buffer(4)]],
    device const float * rel_table [[buffer(5)]],
    device const float * sinks [[buffer(6)]],
    device const float4 * gate [[buffer(7)]],
    device float4 * out [[buffer(8)]],
    device const TreeRow * tree [[buffer(9)]],
    device const uint * page_table [[buffer(10)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    threadgroup float s_c[8];
    load_turbo3_centroids(s_c, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint head = tgp.x;
    const uint tok = tgp.y;
    const uint depth_q = p.use_tree ? uint(tree[tok].depth) : tok;
    const uint pos_q = p.pos0 + depth_q;
    const uint qh = tok * 24u + head;
    const uint kv_head = head / 3u;
    const float4 q_val = q[qh * 32u + lane] * p.scale;
    const float sink_h = sinks[qh];
    device const float * rel_h = rel_table + qh * 1024u;

    float m_sg = -1.0e30f;
    float l_sg = 0.0f;
    float4 acc_sg = float4(0.0f);

    if (p.use_tree == 0u) {
        for (uint t = sg; t <= pos_q; t += 4u) {
            const ulong row_idx = paged_kv_row(page_table, p.global_idx, kv_head, t);
            const float4 k_val = decode_k_q8(k_cache_q8 + row_idx * 4ul, lane);
            const float qk = simd_sum(dot(q_val, k_val));
            const uint dist = pos_q - t;
            const float bias = (dist < 1024u) ? rel_h[dist] : 0.0f;
            const float logit = qk + bias - sink_h;

            const float new_m = (l_sg == 0.0f) ? logit : max(m_sg, logit);
            const float alpha = (l_sg == 0.0f) ? 0.0f : exp(m_sg - new_m);
            const float prob = exp(logit - new_m);
            const float4 v_val = decode_v_turbo3(v_cache_t3 + row_idx * 48ul, float(v_scales_t3[row_idx]), s_c, lane);
            acc_sg = fma(float4(prob), v_val, acc_sg * alpha);
            l_sg = l_sg * alpha + prob;
            m_sg = new_m;
        }
    } else {
        for (uint t = sg; t < p.pos0; t += 4u) {
            const ulong row_idx = paged_kv_row(page_table, p.global_idx, kv_head, t);
            const float4 k_val = decode_k_q8(k_cache_q8 + row_idx * 4ul, lane);
            const float qk = simd_sum(dot(q_val, k_val));
            const uint dist = pos_q - t;
            const float bias = (dist < 1024u) ? rel_h[dist] : 0.0f;
            const float logit = qk + bias - sink_h;

            const float new_m = (l_sg == 0.0f) ? logit : max(m_sg, logit);
            const float alpha = (l_sg == 0.0f) ? 0.0f : exp(m_sg - new_m);
            const float prob = exp(logit - new_m);
            const float4 v_val = decode_v_turbo3(v_cache_t3 + row_idx * 48ul, float(v_scales_t3[row_idx]), s_c, lane);
            acc_sg = fma(float4(prob), v_val, acc_sg * alpha);
            l_sg = l_sg * alpha + prob;
            m_sg = new_m;
        }
        const uint anc = tree[tok].ancestors;
        for (uint j = sg; j < p.m; j += 4u) {
            if ((anc & (1u << j)) == 0u) {
                continue;
            }
            const ulong row_idx = paged_kv_row(page_table, p.global_idx, kv_head, p.pos0 + j);
            const float4 k_val = decode_k_q8(k_cache_q8 + row_idx * 4ul, lane);
            const float qk = simd_sum(dot(q_val, k_val));
            const uint dist = depth_q - uint(tree[j].depth);
            const float bias = (dist < 1024u) ? rel_h[dist] : 0.0f;
            const float logit = qk + bias - sink_h;

            const float new_m = (l_sg == 0.0f) ? logit : max(m_sg, logit);
            const float alpha = (l_sg == 0.0f) ? 0.0f : exp(m_sg - new_m);
            const float prob = exp(logit - new_m);
            const float4 v_val = decode_v_turbo3(v_cache_t3 + row_idx * 48ul, float(v_scales_t3[row_idx]), s_c, lane);
            acc_sg = fma(float4(prob), v_val, acc_sg * alpha);
            l_sg = l_sg * alpha + prob;
            m_sg = new_m;
        }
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
        float m = 0.0f;
        for (uint s = 0; s < 4; ++s) {
            if (s_l[s] > 0.0f) {
                m = max(m, s_m[s]);
            }
        }
        float total_l = exp(-m);
        float4 total_acc = float4(0.0f);
        for (uint s = 0; s < 4; ++s) {
            if (s_l[s] > 0.0f) {
                const float c = exp(s_m[s] - m);
                total_l += s_l[s] * c;
                total_acc = fma(s_acc[s][lane], float4(c), total_acc);
            }
        }
        const float4 v_recon = wht128_simd(total_acc / total_l, lane) * turbo_sign4(lane);
        const float4 g_val = gate[qh * 32u + lane];
        const float4 g_sig = 1.0f / (1.0f + exp(-g_val));
        out[qh * 32u + lane] = v_recon * g_sig;
    }
}

inline void tiled_attn_softmax_row(
    uint qr,
    uint q_cnt,
    uint tok0,
    uint head,
    uint pos0,
    uint is_swa,
    uint t0,
    uint t_cnt,
    float sink_v,
    device const float * rel_table,
    threadgroup float s_scores[16][16],
    thread float & m_v,
    thread float & l_v,
    thread float4 & acc_v,
    ushort lane
) {
    if (qr >= q_cnt) {
        if (lane < 16u) {
            s_scores[qr][lane] = 0.0f;
        }
        return;
    }
    const uint pos_q = pos0 + tok0 + qr;
    const uint t_lane = t0 + uint(lane);
    const bool valid_t = (uint(lane) < t_cnt)
        && (t_lane <= pos_q)
        && (is_swa == 0u || (pos_q - t_lane) < 1024u);
    float logit = -1.0e30f;
    if (valid_t) {
        const uint dist = pos_q - t_lane;
        const float bias = (dist < 1024u)
            ? rel_table[((tok0 + qr) * 24u + head) * 1024u + dist]
            : 0.0f;
        logit = s_scores[qr][lane] + bias - sink_v;
    }
    const float tile_m = simd_max(logit);
    if (tile_m <= -1.0e29f) {
        if (lane < 16u) {
            s_scores[qr][lane] = 0.0f;
        }
        return;
    }
    const float new_m = (l_v == 0.0f) ? tile_m : max(m_v, tile_m);
    const float alpha = (l_v == 0.0f) ? 0.0f : exp(m_v - new_m);
    const float prob = valid_t ? exp(logit - new_m) : 0.0f;
    const float tile_l = simd_sum(prob);
    acc_v *= alpha;
    l_v = l_v * alpha + tile_l;
    m_v = new_m;
    if (lane < 16u) {
        s_scores[qr][lane] = prob;
    }
}

inline void tiled_attn_finish_row(
    uint qr,
    uint q_cnt,
    uint tok0,
    uint head,
    float m_v,
    float l_v,
    float4 acc_v,
    bool is_turbo,
    device const float4 * gate,
    device float4 * out,
    ushort lane
) {
    if (qr >= q_cnt) {
        return;
    }
    const float m_fin = max(0.0f, m_v);
    const float c = (l_v > 0.0f) ? exp(m_v - m_fin) : 0.0f;
    const float total_l = exp(-m_fin) + l_v * c;
    float4 res = (acc_v * c) / total_l;
    if (is_turbo) {
        res = wht128_simd(res, lane) * turbo_sign4(lane);
    }
    const uint qh = (tok0 + qr) * 24u + head;
    const float4 g_val = gate[qh * 32u + lane];
    const float4 g_sig = 1.0f / (1.0f + exp(-g_val));
    out[qh * 32u + lane] = res * g_sig;
}

kernel void inkling_attn_prefill_tiled_f16(
    constant AttnPrefillParams & p [[buffer(0)]],
    device const float4 * q [[buffer(1)]],
    device const half4 * k_cache [[buffer(2)]],
    device const half4 * v_cache [[buffer(3)]],
    device const float * rel_table [[buffer(4)]],
    device const float * sinks [[buffer(5)]],
    device const float4 * gate [[buffer(6)]],
    device float4 * out [[buffer(7)]],
    device const TreeRow * tree [[buffer(8)]],
    device const uint * page_table [[buffer(9)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    threadgroup half s_q[16][136];
    threadgroup half s_kv[16][136];
    threadgroup float s_scores[16][16];

    const uint head = tgp.x;
    const uint tok0 = tgp.y * 16u;
    if (tok0 >= p.m) {
        return;
    }
    const uint q_cnt = min(16u, p.m - tok0);
    const uint kv_head = head / 3u;
    device const half4 * k_head = k_cache + (kv_head * p.capacity) * 32u;
    device const half4 * v_head = v_cache + (kv_head * p.capacity) * 32u;

    for (uint i = tid; i < 512u; i += 128u) {
        const uint qr = i >> 5;
        const uint qc = i & 31u;
        const half4 qh4 = (qr < q_cnt)
            ? half4(q[((tok0 + qr) * 24u + head) * 32u + qc] * p.scale)
            : half4(0.0h);
        *(threadgroup half4 *)(&s_q[qr][qc << 2]) = qh4;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint r0 = sg * 4u;
    const uint r1 = r0 + 1u;
    const uint r2 = r0 + 2u;
    const uint r3 = r0 + 3u;
    const float sink0 = (r0 < q_cnt) ? sinks[(tok0 + r0) * 24u + head] : 0.0f;
    const float sink1 = (r1 < q_cnt) ? sinks[(tok0 + r1) * 24u + head] : 0.0f;
    const float sink2 = (r2 < q_cnt) ? sinks[(tok0 + r2) * 24u + head] : 0.0f;
    const float sink3 = (r3 < q_cnt) ? sinks[(tok0 + r3) * 24u + head] : 0.0f;

    float m0 = -1.0e30f, m1 = -1.0e30f, m2 = -1.0e30f, m3 = -1.0e30f;
    float l0 = 0.0f, l1 = 0.0f, l2 = 0.0f, l3 = 0.0f;
    float4 acc0 = float4(0.0f), acc1 = float4(0.0f), acc2 = float4(0.0f), acc3 = float4(0.0f);

    const uint pos_q_min = p.pos0 + tok0;
    const uint pos_q_max = p.pos0 + tok0 + q_cnt - 1u;
    const uint t_start = (p.is_swa != 0u && pos_q_min >= 1024u) ? (pos_q_min - 1023u) : 0u;
    const uint sg_q = (sg >> 1) * 8u;
    const uint sg_k = (sg & 1u) * 8u;

    for (uint t0 = t_start; t0 <= pos_q_max; t0 += 16u) {
        const uint t_cnt = min(16u, pos_q_max + 1u - t0);
        for (uint i = tid; i < 512u; i += 128u) {
            const uint kr = i >> 5;
            const uint kc = i & 31u;
            half4 kv4 = half4(0.0h);
            if (kr < t_cnt) {
                const uint t = t0 + kr;
                if (p.is_swa != 0u) {
                    kv4 = k_head[(t & 1023u) * 32u + kc];
                } else {
                    const ulong off = paged_kv_row(page_table, p.global_idx, kv_head, t) * 32ul + ulong(kc);
                    kv4 = k_cache[off];
                }
            }
            *(threadgroup half4 *)(&s_kv[kr][kc << 2]) = kv4;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 s_mat(0.0f);
        #pragma clang loop unroll(full)
        for (uint k8 = 0; k8 < 128u; k8 += 8u) {
            simdgroup_half8x8 a_mat, b_mat;
            simdgroup_load(a_mat, &s_q[sg_q][k8], 136);
            simdgroup_load(b_mat, &s_kv[sg_k][k8], 136, 0, true);
            simdgroup_multiply_accumulate(s_mat, a_mat, b_mat, s_mat);
        }
        simdgroup_store(s_mat, &s_scores[sg_q][sg_k], 16);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        tiled_attn_softmax_row(r0, q_cnt, tok0, head, p.pos0, p.is_swa, t0, t_cnt, sink0, rel_table, s_scores, m0, l0, acc0, lane);
        tiled_attn_softmax_row(r1, q_cnt, tok0, head, p.pos0, p.is_swa, t0, t_cnt, sink1, rel_table, s_scores, m1, l1, acc1, lane);
        tiled_attn_softmax_row(r2, q_cnt, tok0, head, p.pos0, p.is_swa, t0, t_cnt, sink2, rel_table, s_scores, m2, l2, acc2, lane);
        tiled_attn_softmax_row(r3, q_cnt, tok0, head, p.pos0, p.is_swa, t0, t_cnt, sink3, rel_table, s_scores, m3, l3, acc3, lane);

        for (uint i = tid; i < 512u; i += 128u) {
            const uint vr = i >> 5;
            const uint vc = i & 31u;
            half4 vv4 = half4(0.0h);
            if (vr < t_cnt) {
                const uint t = t0 + vr;
                if (p.is_swa != 0u) {
                    vv4 = v_head[(t & 1023u) * 32u + vc];
                } else {
                    const ulong off = paged_kv_row(page_table, p.global_idx, kv_head, t) * 32ul + ulong(vc);
                    vv4 = v_cache[off];
                }
            }
            *(threadgroup half4 *)(&s_kv[vr][vc << 2]) = vv4;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kt = 0; kt < t_cnt; ++kt) {
            const float4 vv = float4(*(threadgroup const half4 *)(&s_kv[kt][lane << 2]));
            acc0 = fma(float4(s_scores[r0][kt]), vv, acc0);
            acc1 = fma(float4(s_scores[r1][kt]), vv, acc1);
            acc2 = fma(float4(s_scores[r2][kt]), vv, acc2);
            acc3 = fma(float4(s_scores[r3][kt]), vv, acc3);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    tiled_attn_finish_row(r0, q_cnt, tok0, head, m0, l0, acc0, false, gate, out, lane);
    tiled_attn_finish_row(r1, q_cnt, tok0, head, m1, l1, acc1, false, gate, out, lane);
    tiled_attn_finish_row(r2, q_cnt, tok0, head, m2, l2, acc2, false, gate, out, lane);
    tiled_attn_finish_row(r3, q_cnt, tok0, head, m3, l3, acc3, false, gate, out, lane);
}

kernel void inkling_attn_prefill_tiled_turbo(
    constant AttnPrefillParams & p [[buffer(0)]],
    device const float4 * q [[buffer(1)]],
    device const block_q8_0 * k_cache_q8 [[buffer(2)]],
    device const uchar * v_cache_t3 [[buffer(3)]],
    device const half * v_scales_t3 [[buffer(4)]],
    device const float * rel_table [[buffer(5)]],
    device const float * sinks [[buffer(6)]],
    device const float4 * gate [[buffer(7)]],
    device float4 * out [[buffer(8)]],
    device const TreeRow * tree [[buffer(9)]],
    device const uint * page_table [[buffer(10)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    threadgroup float s_c[8];
    threadgroup half s_q[16][136];
    threadgroup half s_kv[16][136];
    threadgroup float s_scores[16][16];
    load_turbo3_centroids(s_c, tid);

    const uint head = tgp.x;
    const uint tok0 = tgp.y * 16u;
    if (tok0 >= p.m) {
        return;
    }
    const uint q_cnt = min(16u, p.m - tok0);
    const uint kv_head = head / 3u;

    for (uint i = tid; i < 512u; i += 128u) {
        const uint qr = i >> 5;
        const uint qc = i & 31u;
        const half4 qh4 = (qr < q_cnt)
            ? half4(q[((tok0 + qr) * 24u + head) * 32u + qc] * p.scale)
            : half4(0.0h);
        *(threadgroup half4 *)(&s_q[qr][qc << 2]) = qh4;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint r0 = sg * 4u;
    const uint r1 = r0 + 1u;
    const uint r2 = r0 + 2u;
    const uint r3 = r0 + 3u;
    const float sink0 = (r0 < q_cnt) ? sinks[(tok0 + r0) * 24u + head] : 0.0f;
    const float sink1 = (r1 < q_cnt) ? sinks[(tok0 + r1) * 24u + head] : 0.0f;
    const float sink2 = (r2 < q_cnt) ? sinks[(tok0 + r2) * 24u + head] : 0.0f;
    const float sink3 = (r3 < q_cnt) ? sinks[(tok0 + r3) * 24u + head] : 0.0f;

    float m0 = -1.0e30f, m1 = -1.0e30f, m2 = -1.0e30f, m3 = -1.0e30f;
    float l0 = 0.0f, l1 = 0.0f, l2 = 0.0f, l3 = 0.0f;
    float4 acc0 = float4(0.0f), acc1 = float4(0.0f), acc2 = float4(0.0f), acc3 = float4(0.0f);

    const uint pos_q_max = p.pos0 + tok0 + q_cnt - 1u;
    const uint sg_q = (sg >> 1) * 8u;
    const uint sg_k = (sg & 1u) * 8u;

    for (uint t0 = 0; t0 <= pos_q_max; t0 += 16u) {
        const uint t_cnt = min(16u, pos_q_max + 1u - t0);
        for (uint step = 0; step < 4u; ++step) {
            const uint kr = sg + step * 4u;
            half4 kv4 = half4(0.0h);
            if (kr < t_cnt) {
                const ulong row_idx = paged_kv_row(page_table, p.global_idx, kv_head, t0 + kr);
                kv4 = half4(decode_k_q8(k_cache_q8 + row_idx * 4ul, lane));
            }
            *(threadgroup half4 *)(&s_kv[kr][lane << 2]) = kv4;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 s_mat(0.0f);
        #pragma clang loop unroll(full)
        for (uint k8 = 0; k8 < 128u; k8 += 8u) {
            simdgroup_half8x8 a_mat, b_mat;
            simdgroup_load(a_mat, &s_q[sg_q][k8], 136);
            simdgroup_load(b_mat, &s_kv[sg_k][k8], 136, 0, true);
            simdgroup_multiply_accumulate(s_mat, a_mat, b_mat, s_mat);
        }
        simdgroup_store(s_mat, &s_scores[sg_q][sg_k], 16);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        tiled_attn_softmax_row(r0, q_cnt, tok0, head, p.pos0, 0u, t0, t_cnt, sink0, rel_table, s_scores, m0, l0, acc0, lane);
        tiled_attn_softmax_row(r1, q_cnt, tok0, head, p.pos0, 0u, t0, t_cnt, sink1, rel_table, s_scores, m1, l1, acc1, lane);
        tiled_attn_softmax_row(r2, q_cnt, tok0, head, p.pos0, 0u, t0, t_cnt, sink2, rel_table, s_scores, m2, l2, acc2, lane);
        tiled_attn_softmax_row(r3, q_cnt, tok0, head, p.pos0, 0u, t0, t_cnt, sink3, rel_table, s_scores, m3, l3, acc3, lane);

        for (uint step = 0; step < 4u; ++step) {
            const uint vr = sg + step * 4u;
            half4 vv4 = half4(0.0h);
            if (vr < t_cnt) {
                const ulong row_idx = paged_kv_row(page_table, p.global_idx, kv_head, t0 + vr);
                vv4 = half4(decode_v_turbo3(v_cache_t3 + row_idx * 48ul, float(v_scales_t3[row_idx]), s_c, lane));
            }
            *(threadgroup half4 *)(&s_kv[vr][lane << 2]) = vv4;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kt = 0; kt < t_cnt; ++kt) {
            const float4 vv = float4(*(threadgroup const half4 *)(&s_kv[kt][lane << 2]));
            acc0 = fma(float4(s_scores[r0][kt]), vv, acc0);
            acc1 = fma(float4(s_scores[r1][kt]), vv, acc1);
            acc2 = fma(float4(s_scores[r2][kt]), vv, acc2);
            acc3 = fma(float4(s_scores[r3][kt]), vv, acc3);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    tiled_attn_finish_row(r0, q_cnt, tok0, head, m0, l0, acc0, true, gate, out, lane);
    tiled_attn_finish_row(r1, q_cnt, tok0, head, m1, l1, acc1, true, gate, out, lane);
    tiled_attn_finish_row(r2, q_cnt, tok0, head, m2, l2, acc2, true, gate, out, lane);
    tiled_attn_finish_row(r3, q_cnt, tok0, head, m3, l3, acc3, true, gate, out, lane);
}

kernel void gemm_f32_router_batch(
    constant GemmParams & p [[buffer(0)]],
    device const float4 * weights [[buffer(1)]],
    device const float4 * x [[buffer(2)]],
    device float * out [[buffer(3)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    const uint row = tgp.x * 2u + sg;
    const uint tok0 = tgp.y * 16u;
    if (row >= p.n || tok0 >= p.m) {
        return;
    }
    const uint sub_m = min(16u, p.m - tok0);
    const uint k4 = p.k >> 2;
    device const float4 * w = weights + row * k4;
    device const float4 * x_sub = x + tok0 * k4;
    device float * out_sub = out + tok0 * p.n;

    if (sub_m <= 4u) {
        const uint o1 = (1u < sub_m) ? k4 : 0u;
        const uint o2 = (2u < sub_m) ? (2u * k4) : 0u;
        const uint o3 = (3u < sub_m) ? (3u * k4) : 0u;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        for (uint i = lane; i < k4; i += 32u) {
            const float4 wv = w[i];
            s0 += dot(wv, x_sub[i]);
            s1 += dot(wv, x_sub[o1 + i]);
            s2 += dot(wv, x_sub[o2 + i]);
            s3 += dot(wv, x_sub[o3 + i]);
        }
        s0 = simd_sum(s0); s1 = simd_sum(s1); s2 = simd_sum(s2); s3 = simd_sum(s3);
        if (lane == 0) {
            out_sub[row] = s0;
            if (1u < sub_m) { out_sub[p.n + row] = s1; }
            if (2u < sub_m) { out_sub[2u * p.n + row] = s2; }
            if (3u < sub_m) { out_sub[3u * p.n + row] = s3; }
        }
    } else if (sub_m <= 8u) {
        const uint o5 = (5u < sub_m) ? (5u * k4) : 0u;
        const uint o6 = (6u < sub_m) ? (6u * k4) : 0u;
        const uint o7 = (7u < sub_m) ? (7u * k4) : 0u;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
        for (uint i = lane; i < k4; i += 32u) {
            const float4 wv = w[i];
            s0 += dot(wv, x_sub[i]);
            s1 += dot(wv, x_sub[k4 + i]);
            s2 += dot(wv, x_sub[2u * k4 + i]);
            s3 += dot(wv, x_sub[3u * k4 + i]);
            s4 += dot(wv, x_sub[4u * k4 + i]);
            s5 += dot(wv, x_sub[o5 + i]);
            s6 += dot(wv, x_sub[o6 + i]);
            s7 += dot(wv, x_sub[o7 + i]);
        }
        s0 = simd_sum(s0); s1 = simd_sum(s1); s2 = simd_sum(s2); s3 = simd_sum(s3);
        s4 = simd_sum(s4); s5 = simd_sum(s5); s6 = simd_sum(s6); s7 = simd_sum(s7);
        if (lane == 0) {
            out_sub[row] = s0;
            out_sub[p.n + row] = s1;
            out_sub[2u * p.n + row] = s2;
            out_sub[3u * p.n + row] = s3;
            out_sub[4u * p.n + row] = s4;
            if (5u < sub_m) { out_sub[5u * p.n + row] = s5; }
            if (6u < sub_m) { out_sub[6u * p.n + row] = s6; }
            if (7u < sub_m) { out_sub[7u * p.n + row] = s7; }
        }
    } else {
        const uint o9 = (9u < sub_m) ? (9u * k4) : 0u;
        const uint o10 = (10u < sub_m) ? (10u * k4) : 0u;
        const uint o11 = (11u < sub_m) ? (11u * k4) : 0u;
        const uint o12 = (12u < sub_m) ? (12u * k4) : 0u;
        const uint o13 = (13u < sub_m) ? (13u * k4) : 0u;
        const uint o14 = (14u < sub_m) ? (14u * k4) : 0u;
        const uint o15 = (15u < sub_m) ? (15u * k4) : 0u;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
        float s8 = 0.0f, s9 = 0.0f, s10 = 0.0f, s11 = 0.0f;
        float s12 = 0.0f, s13 = 0.0f, s14 = 0.0f, s15 = 0.0f;
        for (uint i = lane; i < k4; i += 32u) {
            const float4 wv = w[i];
            s0 += dot(wv, x_sub[i]);
            s1 += dot(wv, x_sub[k4 + i]);
            s2 += dot(wv, x_sub[2u * k4 + i]);
            s3 += dot(wv, x_sub[3u * k4 + i]);
            s4 += dot(wv, x_sub[4u * k4 + i]);
            s5 += dot(wv, x_sub[5u * k4 + i]);
            s6 += dot(wv, x_sub[6u * k4 + i]);
            s7 += dot(wv, x_sub[7u * k4 + i]);
            s8 += dot(wv, x_sub[8u * k4 + i]);
            s9 += dot(wv, x_sub[o9 + i]);
            s10 += dot(wv, x_sub[o10 + i]);
            s11 += dot(wv, x_sub[o11 + i]);
            s12 += dot(wv, x_sub[o12 + i]);
            s13 += dot(wv, x_sub[o13 + i]);
            s14 += dot(wv, x_sub[o14 + i]);
            s15 += dot(wv, x_sub[o15 + i]);
        }
        s0 = simd_sum(s0); s1 = simd_sum(s1); s2 = simd_sum(s2); s3 = simd_sum(s3);
        s4 = simd_sum(s4); s5 = simd_sum(s5); s6 = simd_sum(s6); s7 = simd_sum(s7);
        s8 = simd_sum(s8); s9 = simd_sum(s9); s10 = simd_sum(s10); s11 = simd_sum(s11);
        s12 = simd_sum(s12); s13 = simd_sum(s13); s14 = simd_sum(s14); s15 = simd_sum(s15);
        if (lane == 0) {
            out_sub[row] = s0;
            out_sub[p.n + row] = s1;
            out_sub[2u * p.n + row] = s2;
            out_sub[3u * p.n + row] = s3;
            out_sub[4u * p.n + row] = s4;
            out_sub[5u * p.n + row] = s5;
            out_sub[6u * p.n + row] = s6;
            out_sub[7u * p.n + row] = s7;
            out_sub[8u * p.n + row] = s8;
            if (9u < sub_m) { out_sub[9u * p.n + row] = s9; }
            if (10u < sub_m) { out_sub[10u * p.n + row] = s10; }
            if (11u < sub_m) { out_sub[11u * p.n + row] = s11; }
            if (12u < sub_m) { out_sub[12u * p.n + row] = s12; }
            if (13u < sub_m) { out_sub[13u * p.n + row] = s13; }
            if (14u < sub_m) { out_sub[14u * p.n + row] = s14; }
            if (15u < sub_m) { out_sub[15u * p.n + row] = s15; }
        }
    }
}

kernel void moe_topk8_batch(
    constant uint & n_experts [[buffer(0)]],
    constant float & weight_scale [[buffer(1)]],
    device const float * logits [[buffer(2)]],
    device const float * bias [[buffer(3)]],
    device uint * out_ids [[buffer(4)]],
    device float * out_weights [[buffer(5)]],
    uint tok [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    device const float * lrow = logits + tok * n_experts;
    float probs[4];
    float scores[4];
    uint eids[4];
    bool used[4];
    #pragma clang loop unroll(full)
    for (uint j = 0; j < 4; ++j) {
        const uint e = lane + j * 32u;
        eids[j] = e;
        if (e < n_experts) {
            const float pr = 1.0f / (1.0f + exp(-lrow[e]));
            probs[j] = pr;
            scores[j] = pr + bias[e];
            used[j] = false;
        } else {
            probs[j] = 0.0f;
            scores[j] = -1.0e30f;
            used[j] = true;
        }
    }

    uint sel_ids[8];
    float sel_probs[8];
    for (uint k = 0; k < 8; ++k) {
        float best_s = -1.0e30f;
        uint best_e = 0xFFFFFFFFu;
        float best_p = 0.0f;
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 4; ++j) {
            if (!used[j] && (scores[j] > best_s || (scores[j] == best_s && eids[j] < best_e))) {
                best_s = scores[j];
                best_e = eids[j];
                best_p = probs[j];
            }
        }
        const float global_s = simd_max(best_s);
        const uint cand_e = (best_s == global_s) ? best_e : 0xFFFFFFFFu;
        const uint win_e = simd_min(cand_e);
        const float win_p = simd_sum((best_e == win_e) ? best_p : 0.0f);
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 4; ++j) {
            if (eids[j] == win_e) {
                used[j] = true;
            }
        }
        if (lane == 0) {
            sel_ids[k] = win_e;
            sel_probs[k] = win_p;
        }
    }

    if (lane == 0) {
        float sum = 1.0e-20f;
        #pragma clang loop unroll(full)
        for (uint k = 0; k < 8; ++k) {
            sum += sel_probs[k];
        }
        const float scale = weight_scale / sum;
        #pragma clang loop unroll(full)
        for (uint k = 0; k < 8; ++k) {
            out_ids[tok * 8u + k] = sel_ids[k];
            out_weights[tok * 8u + k] = sel_probs[k] * scale;
        }
    }
}

kernel void moe_build_buckets(
    constant uint & m [[buffer(0)]],
    device const uint * expert_ids [[buffer(1)]],
    device uint * exp_counts [[buffer(2)]],
    device uint * exp_offsets [[buffer(3)]],
    device uint * bucket_pairs [[buffer(4)]],
    device uint * active_exps [[buffer(5)]],
    device uint * active_count [[buffer(6)]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    const uint total = m * 8u;
    uint cnt = 0u;
    for (uint i = 0; i < total; ++i) {
        if (expert_ids[i] == uint(tid)) {
            cnt += 1u;
        }
    }
    const uint act = (cnt > 0u) ? 1u : 0u;
    const uint off_in_sg = simd_prefix_exclusive_sum(cnt);
    const uint act_in_sg = simd_prefix_exclusive_sum(act);
    const uint sg_cnt = simd_sum(cnt);
    const uint sg_act = simd_sum(act);

    threadgroup uint s_sg_cnt[4];
    threadgroup uint s_sg_act[4];
    if (lane == 0) {
        s_sg_cnt[sg] = sg_cnt;
        s_sg_act[sg] = sg_act;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sg_off = 0u;
    uint sg_aoff = 0u;
    for (uint s = 0; s < sg; ++s) {
        sg_off += s_sg_cnt[s];
        sg_aoff += s_sg_act[s];
    }
    const uint base = sg_off + off_in_sg;
    if (act != 0u) {
        active_exps[sg_aoff + act_in_sg] = uint(tid);
    }
    if (tid == 0) {
        active_count[0] = s_sg_act[0] + s_sg_act[1] + s_sg_act[2] + s_sg_act[3];
    }

    exp_counts[tid] = cnt;
    exp_offsets[tid] = base;
    uint pos = 0u;
    for (uint i = 0; i < total; ++i) {
        if (expert_ids[i] == uint(tid)) {
            bucket_pairs[base + pos] = i;
            pos += 1u;
        }
    }
}

inline float situ_act(float g, float u) {
    return (4.0f * precise::tanh(g * 0.25f) / (1.0f + exp(-g))) * (25.0f * precise::tanh(u * 0.04f));
}

inline void iq2_xxs_sub32_2tok(
    device const block_iq2_xxs * blk,
    uint sub,
    uint sx_off,
    threadgroup const ushort4 * s_grid,
    threadgroup const half4 s_x[4][64],
    thread float & s0,
    thread float & s1
) {
    device const ushort * q2 = blk->qs + (sub << 2);
    const uint aux_g = uint(q2[0]) | (uint(q2[1]) << 16);
    const uint aux_s = uint(q2[2]) | (uint(q2[3]) << 16);
    const float dl = float(blk->d) * (0.5f + float(aux_s >> 28));
    half4 a0 = half4(0.0h), a1 = half4(0.0h);
    #pragma clang loop unroll(full)
    for (uint l = 0; l < 4u; ++l) {
        const uint gi = ((aux_g >> (8 * l)) & 0xFFu) << 1;
        const uint s7 = (aux_s >> (7 * l)) & 0x7Fu;
        const uint signs = s7 | ((popcount(s7) & 1u) << 7);
        const ushort4 m0 = ushort4(ushort((signs & 1u) << 15), ushort((signs & 2u) << 14), ushort((signs & 4u) << 13), ushort((signs & 8u) << 12));
        const ushort4 m1 = ushort4(ushort((signs & 16u) << 11), ushort((signs & 32u) << 10), ushort((signs & 64u) << 9), ushort((signs & 128u) << 8));
        const half4 w0 = as_type<half4>(s_grid[gi] ^ m0);
        const half4 w1 = as_type<half4>(s_grid[gi + 1] ^ m1);
        a0 = fma(w0, s_x[0][sx_off + 2 * l], fma(w1, s_x[0][sx_off + 2 * l + 1], a0));
        a1 = fma(w0, s_x[1][sx_off + 2 * l], fma(w1, s_x[1][sx_off + 2 * l + 1], a1));
    }
    s0 = fma(dl, float(a0.x) + float(a0.y) + float(a0.z) + float(a0.w), s0);
    s1 = fma(dl, float(a1.x) + float(a1.y) + float(a1.z) + float(a1.w), s1);
}

inline void iq2_xxs_sub32_4tok(
    device const block_iq2_xxs * blk,
    uint sub,
    uint sx_off,
    threadgroup const ushort4 * s_grid,
    threadgroup const half4 s_x[4][64],
    thread float & s0,
    thread float & s1,
    thread float & s2,
    thread float & s3
) {
    device const ushort * q2 = blk->qs + (sub << 2);
    const uint aux_g = uint(q2[0]) | (uint(q2[1]) << 16);
    const uint aux_s = uint(q2[2]) | (uint(q2[3]) << 16);
    const float dl = float(blk->d) * (0.5f + float(aux_s >> 28));
    half4 a0 = half4(0.0h), a1 = half4(0.0h), a2 = half4(0.0h), a3 = half4(0.0h);
    #pragma clang loop unroll(full)
    for (uint l = 0; l < 4u; ++l) {
        const uint gi = ((aux_g >> (8 * l)) & 0xFFu) << 1;
        const uint s7 = (aux_s >> (7 * l)) & 0x7Fu;
        const uint signs = s7 | ((popcount(s7) & 1u) << 7);
        const ushort4 m0 = ushort4(ushort((signs & 1u) << 15), ushort((signs & 2u) << 14), ushort((signs & 4u) << 13), ushort((signs & 8u) << 12));
        const ushort4 m1 = ushort4(ushort((signs & 16u) << 11), ushort((signs & 32u) << 10), ushort((signs & 64u) << 9), ushort((signs & 128u) << 8));
        const half4 w0 = as_type<half4>(s_grid[gi] ^ m0);
        const half4 w1 = as_type<half4>(s_grid[gi + 1] ^ m1);
        a0 = fma(w0, s_x[0][sx_off + 2 * l], fma(w1, s_x[0][sx_off + 2 * l + 1], a0));
        a1 = fma(w0, s_x[1][sx_off + 2 * l], fma(w1, s_x[1][sx_off + 2 * l + 1], a1));
        a2 = fma(w0, s_x[2][sx_off + 2 * l], fma(w1, s_x[2][sx_off + 2 * l + 1], a2));
        a3 = fma(w0, s_x[3][sx_off + 2 * l], fma(w1, s_x[3][sx_off + 2 * l + 1], a3));
    }
    s0 = fma(dl, float(a0.x) + float(a0.y) + float(a0.z) + float(a0.w), s0);
    s1 = fma(dl, float(a1.x) + float(a1.y) + float(a1.z) + float(a1.w), s1);
    s2 = fma(dl, float(a2.x) + float(a2.y) + float(a2.z) + float(a2.w), s2);
    s3 = fma(dl, float(a3.x) + float(a3.y) + float(a3.z) + float(a3.w), s3);
}

kernel void moe_iq2_xxs_situ_grouped(
    constant MoeBatchParams & p [[buffer(0)]],
    device const uchar * weights_base [[buffer(1)]],
    device const uint * exp_counts [[buffer(2)]],
    device const uint * exp_offsets [[buffer(3)]],
    device const uint * bucket_pairs [[buffer(4)]],
    device const uint * active_exps [[buffer(5)]],
    device const uint * active_count [[buffer(6)]],
    device const float4 * x [[buffer(7)]],
    device float * out [[buffer(8)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    if (tgp.y >= active_count[0]) {
        return;
    }
    const uint exp_id = active_exps[tgp.y];
    const uint cnt = exp_counts[exp_id];

    threadgroup ushort4 s_grid[512];
    threadgroup half4 s_x[4][64];
    for (uint i = tid; i < 256u; i += 128u) {
        const ulong g64 = IQ2XXS_GRID[i];
        const uint lo = uint(g64);
        const uint hi = uint(g64 >> 32);
        s_grid[2 * i] = as_type<ushort4>(half4(
            half(lo & 0xFFu),
            half((lo >> 8) & 0xFFu),
            half((lo >> 16) & 0xFFu),
            half((lo >> 24) & 0xFFu)
        ) * 0.0625h);
        s_grid[2 * i + 1] = as_type<ushort4>(half4(
            half(hi & 0xFFu),
            half((hi >> 8) & 0xFFu),
            half((hi >> 16) & 0xFFu),
            half((hi >> 24) & 0xFFu)
        ) * 0.0625h);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint team = lane >> 3;
    const uint sub = lane & 7u;
    const uint row = tgp.x * 16u + sg * 4u + team;
    if (row >= p.n) {
        return;
    }
    const uint nb = p.k >> 8;
    const uint k4 = p.k >> 2;
    const uint base_off = exp_offsets[exp_id];
    device const block_iq2_xxs * exp_w = (device const block_iq2_xxs *)(weights_base + ulong(exp_id) * ulong(p.expert_stride_bytes));
    device const block_iq2_xxs * wg = exp_w + row * nb;
    device const block_iq2_xxs * wu = exp_w + (row + p.n) * nb;
    const uint sx_off = sub << 3;
    const uint lane64 = tid & 63u;

    for (uint b0 = 0; b0 < cnt; b0 += 4u) {
        const uint batch = min(4u, cnt - b0);
        const uint p0 = bucket_pairs[base_off + b0];
        const uint p1 = (batch > 1u) ? bucket_pairs[base_off + b0 + 1u] : p0;
        const uint p2 = (batch > 2u) ? bucket_pairs[base_off + b0 + 2u] : p0;
        const uint p3 = (batch > 3u) ? bucket_pairs[base_off + b0 + 3u] : p0;
        const uint t0 = (p0 >> 3) * k4;
        const uint t1 = (p1 >> 3) * k4;
        const uint t2 = (p2 >> 3) * k4;
        const uint t3 = (p3 >> 3) * k4;

        if (batch == 1u) {
            float g0 = 0.0f, u0 = 0.0f;
            for (uint ibl = 0; ibl < nb; ++ibl) {
                device const float4 * xp = x + t0 + ((ibl << 6) | sx_off);
                half4 hxv[8];
                #pragma clang loop unroll(full)
                for (uint i = 0; i < 8u; ++i) {
                    hxv[i] = half4(xp[i]);
                }
                g0 += dot_iq2_xxs_sub32_xor(wg + ibl, sub, s_grid, hxv);
                u0 += dot_iq2_xxs_sub32_xor(wu + ibl, sub, s_grid, hxv);
            }
            g0 = reduce_team8(g0) * 4.0f;
            u0 = reduce_team8(u0) * 4.0f;
            if (sub == 0u) {
                out[p0 * p.n + row] = situ_act(g0, u0);
            }
        } else if (batch == 2u) {
            float g0 = 0.0f, g1 = 0.0f, u0 = 0.0f, u1 = 0.0f;
            for (uint ibl = 0; ibl < nb; ++ibl) {
                const uint k_off = ibl << 6;
                if (tid < 64u) {
                    s_x[0][lane64] = half4(x[t0 + k_off + lane64]);
                } else {
                    s_x[1][lane64] = half4(x[t1 + k_off + lane64]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                iq2_xxs_sub32_2tok(wg + ibl, sub, sx_off, s_grid, s_x, g0, g1);
                iq2_xxs_sub32_2tok(wu + ibl, sub, sx_off, s_grid, s_x, u0, u1);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            g0 = reduce_team8(g0) * 4.0f; u0 = reduce_team8(u0) * 4.0f;
            g1 = reduce_team8(g1) * 4.0f; u1 = reduce_team8(u1) * 4.0f;
            if (sub == 0u) {
                out[p0 * p.n + row] = situ_act(g0, u0);
                out[p1 * p.n + row] = situ_act(g1, u1);
            }
        } else {
            float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
            float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
            for (uint ibl = 0; ibl < nb; ++ibl) {
                const uint k_off = ibl << 6;
                if (tid < 64u) {
                    s_x[0][lane64] = half4(x[t0 + k_off + lane64]);
                    s_x[2][lane64] = half4(x[t2 + k_off + lane64]);
                } else {
                    s_x[1][lane64] = half4(x[t1 + k_off + lane64]);
                    s_x[3][lane64] = half4(x[t3 + k_off + lane64]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                iq2_xxs_sub32_4tok(wg + ibl, sub, sx_off, s_grid, s_x, g0, g1, g2, g3);
                iq2_xxs_sub32_4tok(wu + ibl, sub, sx_off, s_grid, s_x, u0, u1, u2, u3);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            g0 = reduce_team8(g0) * 4.0f; u0 = reduce_team8(u0) * 4.0f;
            g1 = reduce_team8(g1) * 4.0f; u1 = reduce_team8(u1) * 4.0f;
            g2 = reduce_team8(g2) * 4.0f; u2 = reduce_team8(u2) * 4.0f;
            g3 = reduce_team8(g3) * 4.0f; u3 = reduce_team8(u3) * 4.0f;
            if (sub == 0u) {
                out[p0 * p.n + row] = situ_act(g0, u0);
                out[p1 * p.n + row] = situ_act(g1, u1);
                out[p2 * p.n + row] = situ_act(g2, u2);
                if (batch > 3u) {
                    out[p3 * p.n + row] = situ_act(g3, u3);
                }
            }
        }
    }
}

kernel void moe_q2_0_down_grouped(
    constant MoeBatchParams & p [[buffer(0)]],
    device const uchar * weights_base [[buffer(1)]],
    device const uint * exp_counts [[buffer(2)]],
    device const uint * exp_offsets [[buffer(3)]],
    device const uint * bucket_pairs [[buffer(4)]],
    device const uint * active_exps [[buffer(5)]],
    device const uint * active_count [[buffer(6)]],
    device const float4 * hidden [[buffer(7)]],
    device float * partial [[buffer(8)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    if (tgp.y >= active_count[0]) {
        return;
    }
    const uint exp_id = active_exps[tgp.y];
    const uint cnt = exp_counts[exp_id];

    threadgroup half4 s_q2[256];
    threadgroup half4 s_x[4][32];
    for (uint i = tid; i < 256u; i += 64u) {
        s_q2[i] = half4(
            half((i >> 0) & 3u) - 1.0h,
            half((i >> 2) & 3u) - 1.0h,
            half((i >> 4) & 3u) - 1.0h,
            half((i >> 6) & 3u) - 1.0h
        );
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint team = lane >> 3;
    const uint sub = lane & 7u;
    const uint row0 = (tgp.x * 8u + sg * 4u + team) * 2u;
    if (row0 >= p.n) {
        return;
    }
    const uint nb = p.k >> 6;
    const uint k4 = p.k >> 2;
    const uint base_off = exp_offsets[exp_id];
    device const block_q2_0 * exp_w = (device const block_q2_0 *)(weights_base + ulong(exp_id) * ulong(p.expert_stride_bytes));
    device const block_q2_0 * w0 = exp_w + row0 * nb;
    device const block_q2_0 * w1 = w0 + nb;
    const uint sub_b = sub >> 2;
    const uint sub_p = sub & 3u;
    const uint l32 = tid & 31u;

    for (uint b0 = 0; b0 < cnt; b0 += 4u) {
        const uint batch = min(4u, cnt - b0);
        const uint p0 = bucket_pairs[base_off + b0];
        const uint p1 = (batch > 1u) ? bucket_pairs[base_off + b0 + 1u] : p0;
        const uint p2 = (batch > 2u) ? bucket_pairs[base_off + b0 + 2u] : p0;
        const uint p3 = (batch > 3u) ? bucket_pairs[base_off + b0 + 3u] : p0;
        device const float4 * h0 = hidden + p0 * k4;
        device const float4 * h1 = hidden + p1 * k4;
        device const float4 * h2 = hidden + p2 * k4;
        device const float4 * h3 = hidden + p3 * k4;

        if (batch == 1u) {
            float s0 = 0.0f, s1 = 0.0f;
            for (uint g = sub; g < (nb << 2); g += 8u) {
                const uint b = g >> 2;
                const uint part = g & 3u;
                device const float4 * xp = h0 + (g << 2);
                const half4 x0 = half4(xp[0]), x1 = half4(xp[1]), x2 = half4(xp[2]), x3 = half4(xp[3]);
                device const uchar * q0 = (w0 + b)->qs + (part << 2);
                const half4 a0 = fma(s_q2[q0[0]], x0, fma(s_q2[q0[1]], x1, fma(s_q2[q0[2]], x2, s_q2[q0[3]] * x3)));
                s0 = fma(float((w0 + b)->d), float(a0.x) + float(a0.y) + float(a0.z) + float(a0.w), s0);
                device const uchar * q1 = (w1 + b)->qs + (part << 2);
                const half4 a1 = fma(s_q2[q1[0]], x0, fma(s_q2[q1[1]], x1, fma(s_q2[q1[2]], x2, s_q2[q1[3]] * x3)));
                s1 = fma(float((w1 + b)->d), float(a1.x) + float(a1.y) + float(a1.z) + float(a1.w), s1);
            }
            s0 = reduce_team8(s0);
            s1 = reduce_team8(s1);
            if (sub == 0) {
                partial[p0 * p.n + row0] = s0;
                partial[p0 * p.n + row0 + 1u] = s1;
            }
        } else if (batch == 2u) {
            float s0_0 = 0.0f, s0_1 = 0.0f, s1_0 = 0.0f, s1_1 = 0.0f;
            for (uint blk2 = 0; blk2 < nb; blk2 += 2u) {
                const uint base4 = blk2 << 4;
                if (tid < 32u) {
                    s_x[0][l32] = half4(h0[base4 + l32]);
                } else {
                    s_x[1][l32] = half4(h1[base4 + l32]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const uint b = blk2 + sub_b;
                const uint sx = sub << 2;
                const float d0 = float((w0 + b)->d);
                const float d1 = float((w1 + b)->d);
                device const uchar * q0 = (w0 + b)->qs + (sub_p << 2);
                device const uchar * q1 = (w1 + b)->qs + (sub_p << 2);
                const half4 w00 = s_q2[q0[0]], w01 = s_q2[q0[1]], w02 = s_q2[q0[2]], w03 = s_q2[q0[3]];
                const half4 w10 = s_q2[q1[0]], w11 = s_q2[q1[1]], w12 = s_q2[q1[2]], w13 = s_q2[q1[3]];
                {
                    const half4 x0 = s_x[0][sx], x1 = s_x[0][sx + 1u], x2 = s_x[0][sx + 2u], x3 = s_x[0][sx + 3u];
                    const half4 a0 = fma(w00, x0, fma(w01, x1, fma(w02, x2, w03 * x3)));
                    const half4 a1 = fma(w10, x0, fma(w11, x1, fma(w12, x2, w13 * x3)));
                    s0_0 = fma(d0, float(a0.x) + float(a0.y) + float(a0.z) + float(a0.w), s0_0);
                    s1_0 = fma(d1, float(a1.x) + float(a1.y) + float(a1.z) + float(a1.w), s1_0);
                }
                {
                    const half4 x0 = s_x[1][sx], x1 = s_x[1][sx + 1u], x2 = s_x[1][sx + 2u], x3 = s_x[1][sx + 3u];
                    const half4 a0 = fma(w00, x0, fma(w01, x1, fma(w02, x2, w03 * x3)));
                    const half4 a1 = fma(w10, x0, fma(w11, x1, fma(w12, x2, w13 * x3)));
                    s0_1 = fma(d0, float(a0.x) + float(a0.y) + float(a0.z) + float(a0.w), s0_1);
                    s1_1 = fma(d1, float(a1.x) + float(a1.y) + float(a1.z) + float(a1.w), s1_1);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            s0_0 = reduce_team8(s0_0); s1_0 = reduce_team8(s1_0);
            s0_1 = reduce_team8(s0_1); s1_1 = reduce_team8(s1_1);
            if (sub == 0) {
                partial[p0 * p.n + row0] = s0_0; partial[p0 * p.n + row0 + 1u] = s1_0;
                partial[p1 * p.n + row0] = s0_1; partial[p1 * p.n + row0 + 1u] = s1_1;
            }
        } else {
            float s0_0 = 0.0f, s0_1 = 0.0f, s0_2 = 0.0f, s0_3 = 0.0f;
            float s1_0 = 0.0f, s1_1 = 0.0f, s1_2 = 0.0f, s1_3 = 0.0f;
            for (uint blk2 = 0; blk2 < nb; blk2 += 2u) {
                const uint base4 = blk2 << 4;
                if (tid < 32u) {
                    s_x[0][l32] = half4(h0[base4 + l32]);
                    s_x[2][l32] = half4(h2[base4 + l32]);
                } else {
                    s_x[1][l32] = half4(h1[base4 + l32]);
                    s_x[3][l32] = half4(h3[base4 + l32]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const uint b = blk2 + sub_b;
                const uint sx = sub << 2;
                const float d0 = float((w0 + b)->d);
                const float d1 = float((w1 + b)->d);
                device const uchar * q0 = (w0 + b)->qs + (sub_p << 2);
                device const uchar * q1 = (w1 + b)->qs + (sub_p << 2);
                const half4 w00 = s_q2[q0[0]], w01 = s_q2[q0[1]], w02 = s_q2[q0[2]], w03 = s_q2[q0[3]];
                const half4 w10 = s_q2[q1[0]], w11 = s_q2[q1[1]], w12 = s_q2[q1[2]], w13 = s_q2[q1[3]];
                {
                    const half4 x0 = s_x[0][sx], x1 = s_x[0][sx + 1u], x2 = s_x[0][sx + 2u], x3 = s_x[0][sx + 3u];
                    const half4 a0 = fma(w00, x0, fma(w01, x1, fma(w02, x2, w03 * x3)));
                    const half4 a1 = fma(w10, x0, fma(w11, x1, fma(w12, x2, w13 * x3)));
                    s0_0 = fma(d0, float(a0.x) + float(a0.y) + float(a0.z) + float(a0.w), s0_0);
                    s1_0 = fma(d1, float(a1.x) + float(a1.y) + float(a1.z) + float(a1.w), s1_0);
                }
                {
                    const half4 x0 = s_x[1][sx], x1 = s_x[1][sx + 1u], x2 = s_x[1][sx + 2u], x3 = s_x[1][sx + 3u];
                    const half4 a0 = fma(w00, x0, fma(w01, x1, fma(w02, x2, w03 * x3)));
                    const half4 a1 = fma(w10, x0, fma(w11, x1, fma(w12, x2, w13 * x3)));
                    s0_1 = fma(d0, float(a0.x) + float(a0.y) + float(a0.z) + float(a0.w), s0_1);
                    s1_1 = fma(d1, float(a1.x) + float(a1.y) + float(a1.z) + float(a1.w), s1_1);
                }
                {
                    const half4 x0 = s_x[2][sx], x1 = s_x[2][sx + 1u], x2 = s_x[2][sx + 2u], x3 = s_x[2][sx + 3u];
                    const half4 a0 = fma(w00, x0, fma(w01, x1, fma(w02, x2, w03 * x3)));
                    const half4 a1 = fma(w10, x0, fma(w11, x1, fma(w12, x2, w13 * x3)));
                    s0_2 = fma(d0, float(a0.x) + float(a0.y) + float(a0.z) + float(a0.w), s0_2);
                    s1_2 = fma(d1, float(a1.x) + float(a1.y) + float(a1.z) + float(a1.w), s1_2);
                }
                {
                    const half4 x0 = s_x[3][sx], x1 = s_x[3][sx + 1u], x2 = s_x[3][sx + 2u], x3 = s_x[3][sx + 3u];
                    const half4 a0 = fma(w00, x0, fma(w01, x1, fma(w02, x2, w03 * x3)));
                    const half4 a1 = fma(w10, x0, fma(w11, x1, fma(w12, x2, w13 * x3)));
                    s0_3 = fma(d0, float(a0.x) + float(a0.y) + float(a0.z) + float(a0.w), s0_3);
                    s1_3 = fma(d1, float(a1.x) + float(a1.y) + float(a1.z) + float(a1.w), s1_3);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            s0_0 = reduce_team8(s0_0); s1_0 = reduce_team8(s1_0);
            s0_1 = reduce_team8(s0_1); s1_1 = reduce_team8(s1_1);
            s0_2 = reduce_team8(s0_2); s1_2 = reduce_team8(s1_2);
            s0_3 = reduce_team8(s0_3); s1_3 = reduce_team8(s1_3);
            if (sub == 0) {
                partial[p0 * p.n + row0] = s0_0; partial[p0 * p.n + row0 + 1u] = s1_0;
                partial[p1 * p.n + row0] = s0_1; partial[p1 * p.n + row0 + 1u] = s1_1;
                partial[p2 * p.n + row0] = s0_2; partial[p2 * p.n + row0 + 1u] = s1_2;
                if (batch > 3u) { partial[p3 * p.n + row0] = s0_3; partial[p3 * p.n + row0 + 1u] = s1_3; }
            }
        }
    }
}

kernel void moe_iq4_nl_down_grouped(
    constant MoeBatchParams & p [[buffer(0)]],
    device const uchar * weights_base [[buffer(1)]],
    device const uint * exp_counts [[buffer(2)]],
    device const uint * exp_offsets [[buffer(3)]],
    device const uint * bucket_pairs [[buffer(4)]],
    device const uint * active_exps [[buffer(5)]],
    device const uint * active_count [[buffer(6)]],
    device const float4 * hidden [[buffer(7)]],
    device float * partial [[buffer(8)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    if (tgp.y >= active_count[0]) {
        return;
    }
    const uint exp_id = active_exps[tgp.y];
    const uint cnt = exp_counts[exp_id];

    threadgroup half s_iq4[16];
    threadgroup half4 s_x[4][32];
    if (tid < 16) {
        s_iq4[tid] = half(KVALUES_IQ4NL[tid] * (1.0f / 128.0f));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint team = lane >> 3;
    const uint sub = lane & 7u;
    const uint row0 = (tgp.x * 8u + sg * 4u + team) * 2u;
    if (row0 >= p.n) {
        return;
    }
    const uint nb = p.k >> 5;
    const uint k4 = p.k >> 2;
    const uint base_off = exp_offsets[exp_id];
    device const block_iq4_nl * exp_w = (device const block_iq4_nl *)(weights_base + ulong(exp_id) * ulong(p.expert_stride_bytes));
    device const block_iq4_nl * w0 = exp_w + row0 * nb;
    device const block_iq4_nl * w1 = w0 + nb;
    const uint sub_b = sub >> 1;
    const uint shift = (sub & 1u) << 2;
    const uint l32 = tid & 31u;

    for (uint b0 = 0; b0 < cnt; b0 += 4u) {
        const uint batch = min(4u, cnt - b0);
        const uint p0 = bucket_pairs[base_off + b0];
        const uint p1 = (batch > 1u) ? bucket_pairs[base_off + b0 + 1u] : p0;
        const uint p2 = (batch > 2u) ? bucket_pairs[base_off + b0 + 2u] : p0;
        const uint p3 = (batch > 3u) ? bucket_pairs[base_off + b0 + 3u] : p0;
        device const float4 * h0 = hidden + p0 * k4;
        device const float4 * h1 = hidden + p1 * k4;
        device const float4 * h2 = hidden + p2 * k4;
        device const float4 * h3 = hidden + p3 * k4;

        if (batch == 1u) {
            float s0 = 0.0f, s1 = 0.0f;
            const uint nh = nb << 1;
            for (uint g = sub; g < nh; g += 8u) {
                const uint b = g >> 1;
                const uint g_shift = (g & 1u) << 2;
                device const float4 * xp = h0 + (g << 2);
                const half4 x0 = half4(xp[0]), x1 = half4(xp[1]), x2 = half4(xp[2]), x3 = half4(xp[3]);
                {
                    device const block_iq4_nl * blk = w0 + b;
                    device const ushort * q2 = (device const ushort *)blk->qs;
                    half4 acc = half4(0.0h);
                    #pragma clang loop unroll(full)
                    for (uint i = 0; i < 4; ++i) {
                        const uint word = uint(q2[2 * i]) | (uint(q2[2 * i + 1]) << 16);
                        const uint nib = (word >> g_shift) & 0x0F0F0F0Fu;
                        const half4 wv = half4(s_iq4[nib & 0xFu], s_iq4[(nib >> 8) & 0xFu], s_iq4[(nib >> 16) & 0xFu], s_iq4[(nib >> 24) & 0xFu]);
                        acc = fma(wv, (i == 0u) ? x0 : ((i == 1u) ? x1 : ((i == 2u) ? x2 : x3)), acc);
                    }
                    s0 = fma(float(blk->d) * 128.0f, float(acc.x) + float(acc.y) + float(acc.z) + float(acc.w), s0);
                }
                {
                    device const block_iq4_nl * blk = w1 + b;
                    device const ushort * q2 = (device const ushort *)blk->qs;
                    half4 acc = half4(0.0h);
                    #pragma clang loop unroll(full)
                    for (uint i = 0; i < 4; ++i) {
                        const uint word = uint(q2[2 * i]) | (uint(q2[2 * i + 1]) << 16);
                        const uint nib = (word >> g_shift) & 0x0F0F0F0Fu;
                        const half4 wv = half4(s_iq4[nib & 0xFu], s_iq4[(nib >> 8) & 0xFu], s_iq4[(nib >> 16) & 0xFu], s_iq4[(nib >> 24) & 0xFu]);
                        acc = fma(wv, (i == 0u) ? x0 : ((i == 1u) ? x1 : ((i == 2u) ? x2 : x3)), acc);
                    }
                    s1 = fma(float(blk->d) * 128.0f, float(acc.x) + float(acc.y) + float(acc.z) + float(acc.w), s1);
                }
            }
            s0 = reduce_team8(s0);
            s1 = reduce_team8(s1);
            if (sub == 0) {
                partial[p0 * p.n + row0] = s0;
                partial[p0 * p.n + row0 + 1u] = s1;
            }
        } else {
            float s0_0 = 0.0f, s0_1 = 0.0f, s0_2 = 0.0f, s0_3 = 0.0f;
            float s1_0 = 0.0f, s1_1 = 0.0f, s1_2 = 0.0f, s1_3 = 0.0f;
            for (uint blk4 = 0; blk4 < nb; blk4 += 4u) {
                const uint base4 = blk4 << 3;
                if (tid < 32u) {
                    s_x[0][l32] = half4(h0[base4 + l32]);
                    s_x[2][l32] = half4(h2[base4 + l32]);
                } else {
                    s_x[1][l32] = half4(h1[base4 + l32]);
                    s_x[3][l32] = half4(h3[base4 + l32]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const uint b = blk4 + sub_b;
                const uint sx = sub << 2;
                {
                    device const block_iq4_nl * blk = w0 + b;
                    const float d0 = float(blk->d) * 128.0f;
                    device const ushort * q2 = (device const ushort *)blk->qs;
                    half4 a0 = half4(0.0h), a1 = half4(0.0h), a2 = half4(0.0h), a3 = half4(0.0h);
                    #pragma clang loop unroll(full)
                    for (uint i = 0; i < 4; ++i) {
                        const uint word = uint(q2[2 * i]) | (uint(q2[2 * i + 1]) << 16);
                        const uint nib = (word >> shift) & 0x0F0F0F0Fu;
                        const half4 wv = half4(s_iq4[nib & 0xFu], s_iq4[(nib >> 8) & 0xFu], s_iq4[(nib >> 16) & 0xFu], s_iq4[(nib >> 24) & 0xFu]);
                        a0 = fma(wv, s_x[0][sx + i], a0);
                        a1 = fma(wv, s_x[1][sx + i], a1);
                        a2 = fma(wv, s_x[2][sx + i], a2);
                        a3 = fma(wv, s_x[3][sx + i], a3);
                    }
                    s0_0 = fma(d0, float(a0.x) + float(a0.y) + float(a0.z) + float(a0.w), s0_0);
                    s0_1 = fma(d0, float(a1.x) + float(a1.y) + float(a1.z) + float(a1.w), s0_1);
                    s0_2 = fma(d0, float(a2.x) + float(a2.y) + float(a2.z) + float(a2.w), s0_2);
                    s0_3 = fma(d0, float(a3.x) + float(a3.y) + float(a3.z) + float(a3.w), s0_3);
                }
                {
                    device const block_iq4_nl * blk = w1 + b;
                    const float d1 = float(blk->d) * 128.0f;
                    device const ushort * q2 = (device const ushort *)blk->qs;
                    half4 a0 = half4(0.0h), a1 = half4(0.0h), a2 = half4(0.0h), a3 = half4(0.0h);
                    #pragma clang loop unroll(full)
                    for (uint i = 0; i < 4; ++i) {
                        const uint word = uint(q2[2 * i]) | (uint(q2[2 * i + 1]) << 16);
                        const uint nib = (word >> shift) & 0x0F0F0F0Fu;
                        const half4 wv = half4(s_iq4[nib & 0xFu], s_iq4[(nib >> 8) & 0xFu], s_iq4[(nib >> 16) & 0xFu], s_iq4[(nib >> 24) & 0xFu]);
                        a0 = fma(wv, s_x[0][sx + i], a0);
                        a1 = fma(wv, s_x[1][sx + i], a1);
                        a2 = fma(wv, s_x[2][sx + i], a2);
                        a3 = fma(wv, s_x[3][sx + i], a3);
                    }
                    s1_0 = fma(d1, float(a0.x) + float(a0.y) + float(a0.z) + float(a0.w), s1_0);
                    s1_1 = fma(d1, float(a1.x) + float(a1.y) + float(a1.z) + float(a1.w), s1_1);
                    s1_2 = fma(d1, float(a2.x) + float(a2.y) + float(a2.z) + float(a2.w), s1_2);
                    s1_3 = fma(d1, float(a3.x) + float(a3.y) + float(a3.z) + float(a3.w), s1_3);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            s0_0 = reduce_team8(s0_0); s1_0 = reduce_team8(s1_0);
            s0_1 = reduce_team8(s0_1); s1_1 = reduce_team8(s1_1);
            s0_2 = reduce_team8(s0_2); s1_2 = reduce_team8(s1_2);
            s0_3 = reduce_team8(s0_3); s1_3 = reduce_team8(s1_3);
            if (sub == 0) {
                partial[p0 * p.n + row0] = s0_0; partial[p0 * p.n + row0 + 1u] = s1_0;
                if (batch > 1u) { partial[p1 * p.n + row0] = s0_1; partial[p1 * p.n + row0 + 1u] = s1_1; }
                if (batch > 2u) { partial[p2 * p.n + row0] = s0_2; partial[p2 * p.n + row0 + 1u] = s1_2; }
                if (batch > 3u) { partial[p3 * p.n + row0] = s0_3; partial[p3 * p.n + row0 + 1u] = s1_3; }
            }
        }
    }
}

kernel void moe_iq2_xxs_situ_prefill_mma(
    constant MoeBatchParams & p [[buffer(0)]],
    device const uchar * weights_base [[buffer(1)]],
    device const uint * exp_counts [[buffer(2)]],
    device const uint * exp_offsets [[buffer(3)]],
    device const uint * bucket_pairs [[buffer(4)]],
    device const uint * active_exps [[buffer(5)]],
    device const uint * active_count [[buffer(6)]],
    device const float4 * x [[buffer(7)]],
    device float * out [[buffer(8)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    if (tgp.y >= active_count[0]) {
        return;
    }
    const uint exp_id = active_exps[tgp.y];
    const uint cnt = exp_counts[exp_id];
    const uint row0 = tgp.x * 16u;
    if (row0 >= p.n || cnt == 0u) {
        return;
    }

    threadgroup ushort4 s_grid[512];
    threadgroup half s_x[32][40];
    threadgroup half s_w[2][16][40];
    threadgroup float s_out[2][32][16];
    threadgroup uint s_pair[32];
    threadgroup uint s_tok[32];

    for (uint i = tid; i < 256u; i += 128u) {
        const ulong g64 = IQ2XXS_GRID[i];
        const uint lo = uint(g64);
        const uint hi = uint(g64 >> 32);
        s_grid[2u * i] = as_type<ushort4>(half4(
            half(lo & 0xFFu),
            half((lo >> 8) & 0xFFu),
            half((lo >> 16) & 0xFFu),
            half((lo >> 24) & 0xFFu)
        ) * 0.0625h);
        s_grid[2u * i + 1u] = as_type<ushort4>(half4(
            half(hi & 0xFFu),
            half((hi >> 8) & 0xFFu),
            half((hi >> 16) & 0xFFu),
            half((hi >> 24) & 0xFFu)
        ) * 0.0625h);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint nb = p.k >> 8;
    const uint n_k32 = nb << 3;
    const uint k4 = p.k >> 2;
    const uint base_off = exp_offsets[exp_id];
    device const block_iq2_xxs * exp_w = (device const block_iq2_xxs *)(weights_base + ulong(exp_id) * ulong(p.expert_stride_bytes));

    const uint xr = tid >> 2;
    const uint xq = tid & 3u;
    const uint gu = tid >> 6;
    const uint r_loc = (tid >> 2) & 15u;
    const uint l = tid & 3u;
    const uint w_row = row0 + r_loc;
    const bool w_valid = w_row < p.n;
    device const block_iq2_xxs * w_ptr = w_valid
        ? (exp_w + (w_row + gu * p.n) * nb)
        : exp_w;

    const uint sg_m = (sg >> 1) * 16u;
    const uint sg_gu = sg & 1u;

    for (uint b0 = 0; b0 < cnt; b0 += 32u) {
        const uint batch = min(32u, cnt - b0);
        if (tid < 32u) {
            const uint pr = (tid < batch) ? bucket_pairs[base_off + b0 + tid] : 0u;
            s_pair[tid] = pr;
            s_tok[tid] = (pr >> 3) * k4;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 c00(0.0f);
        simdgroup_float8x8 c01(0.0f);
        simdgroup_float8x8 c10(0.0f);
        simdgroup_float8x8 c11(0.0f);
        const bool sg_active = sg_m < batch;
        const bool sg_has_hi = (sg_m + 8u) < batch;

        for (uint kblk = 0; kblk < n_k32; ++kblk) {
            if (xr < batch) {
                const uint x_off = s_tok[xr] + (kblk << 3) + (xq << 1);
                *(threadgroup half4 *)(&s_x[xr][xq << 3]) = half4(x[x_off]);
                *(threadgroup half4 *)(&s_x[xr][(xq << 3) + 4u]) = half4(x[x_off + 1u]);
            } else {
                *(threadgroup half4 *)(&s_x[xr][xq << 3]) = half4(0.0h);
                *(threadgroup half4 *)(&s_x[xr][(xq << 3) + 4u]) = half4(0.0h);
            }

            if (w_valid) {
                const uint ibl = kblk >> 3;
                const uint sub = kblk & 7u;
                device const block_iq2_xxs * blk = w_ptr + ibl;
                device const ushort * q2 = blk->qs + (sub << 2);
                const uint aux_g = uint(q2[0]) | (uint(q2[1]) << 16);
                const uint aux_s = uint(q2[2]) | (uint(q2[3]) << 16);
                const half dl64 = half(float(blk->d) * (0.5f + float(aux_s >> 28)) * 64.0f);
                const uint gi = ((aux_g >> (8u * l)) & 0xFFu) << 1;
                const uint s7 = (aux_s >> (7u * l)) & 0x7Fu;
                const uint signs = s7 | ((popcount(s7) & 1u) << 7);
                const ushort4 m0 = ushort4(
                    ushort((signs & 1u) << 15),
                    ushort((signs & 2u) << 14),
                    ushort((signs & 4u) << 13),
                    ushort((signs & 8u) << 12)
                );
                const ushort4 m1 = ushort4(
                    ushort((signs & 16u) << 11),
                    ushort((signs & 32u) << 10),
                    ushort((signs & 64u) << 9),
                    ushort((signs & 128u) << 8)
                );
                *(threadgroup half4 *)(&s_w[gu][r_loc][l * 8u]) = as_type<half4>(s_grid[gi] ^ m0) * dl64;
                *(threadgroup half4 *)(&s_w[gu][r_loc][l * 8u + 4u]) = as_type<half4>(s_grid[gi + 1u] ^ m1) * dl64;
            } else {
                *(threadgroup half4 *)(&s_w[gu][r_loc][l * 8u]) = half4(0.0h);
                *(threadgroup half4 *)(&s_w[gu][r_loc][l * 8u + 4u]) = half4(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (sg_active) {
                #pragma clang loop unroll(full)
                for (uint k8 = 0; k8 < 32u; k8 += 8u) {
                    simdgroup_half8x8 a0, b0_mat, b1_mat;
                    simdgroup_load(a0, &s_x[sg_m][k8], 40);
                    simdgroup_load(b0_mat, &s_w[sg_gu][0][k8], 40, 0, true);
                    simdgroup_load(b1_mat, &s_w[sg_gu][8][k8], 40, 0, true);
                    simdgroup_multiply_accumulate(c00, a0, b0_mat, c00);
                    simdgroup_multiply_accumulate(c01, a0, b1_mat, c01);
                    if (sg_has_hi) {
                        simdgroup_half8x8 a1;
                        simdgroup_load(a1, &s_x[sg_m + 8u][k8], 40);
                        simdgroup_multiply_accumulate(c10, a1, b0_mat, c10);
                        simdgroup_multiply_accumulate(c11, a1, b1_mat, c11);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (sg_active) {
            simdgroup_store(c00, &s_out[sg_gu][sg_m][0], 16);
            simdgroup_store(c01, &s_out[sg_gu][sg_m][8], 16);
            if (sg_has_hi) {
                simdgroup_store(c10, &s_out[sg_gu][sg_m + 8u][0], 16);
                simdgroup_store(c11, &s_out[sg_gu][sg_m + 8u][8], 16);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint n_elems = batch * 16u;
        for (uint idx = tid; idx < n_elems; idx += 128u) {
            const uint rr = idx >> 4;
            const uint cc = idx & 15u;
            if (row0 + cc < p.n) {
                const float g = s_out[0][rr][cc] * 0.0625f;
                const float u = s_out[1][rr][cc] * 0.0625f;
                out[s_pair[rr] * p.n + (row0 + cc)] = situ_act(g, u);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void moe_q2_0_down_prefill_mma(
    constant MoeBatchParams & p [[buffer(0)]],
    device const uchar * weights_base [[buffer(1)]],
    device const uint * exp_counts [[buffer(2)]],
    device const uint * exp_offsets [[buffer(3)]],
    device const uint * bucket_pairs [[buffer(4)]],
    device const uint * active_exps [[buffer(5)]],
    device const uint * active_count [[buffer(6)]],
    device const float4 * hidden [[buffer(7)]],
    device float * partial [[buffer(8)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    if (tgp.y >= active_count[0]) {
        return;
    }
    const uint exp_id = active_exps[tgp.y];
    const uint cnt = exp_counts[exp_id];
    const uint row0 = tgp.x * 32u;
    if (row0 >= p.n || cnt == 0u) {
        return;
    }

    threadgroup half4 s_q2[256];
    threadgroup half s_x[32][40];
    threadgroup half s_w[32][40];
    threadgroup float s_out[32][32];
    threadgroup uint s_pair[32];

    for (uint i = tid; i < 256u; i += 128u) {
        s_q2[i] = half4(
            half((i >> 0) & 3u) - 1.0h,
            half((i >> 2) & 3u) - 1.0h,
            half((i >> 4) & 3u) - 1.0h,
            half((i >> 6) & 3u) - 1.0h
        );
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint nb = p.k >> 6;
    const uint n_k32 = nb << 1;
    const uint k4 = p.k >> 2;
    const uint base_off = exp_offsets[exp_id];
    device const block_q2_0 * exp_w = (device const block_q2_0 *)(weights_base + ulong(exp_id) * ulong(p.expert_stride_bytes));

    const uint xr = tid >> 2;
    const uint xq = tid & 3u;
    const uint r_loc = tid >> 2;
    const uint q_idx = tid & 3u;
    const uint w_row = row0 + r_loc;
    const bool w_valid = w_row < p.n;
    device const block_q2_0 * w_ptr = w_valid ? (exp_w + w_row * nb) : exp_w;

    const uint sg_m = (sg >> 1) * 16u;
    const uint sg_n = (sg & 1u) * 16u;

    for (uint b0 = 0; b0 < cnt; b0 += 32u) {
        const uint batch = min(32u, cnt - b0);
        if (tid < 32u) {
            s_pair[tid] = (tid < batch) ? bucket_pairs[base_off + b0 + tid] : 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 c00(0.0f);
        simdgroup_float8x8 c01(0.0f);
        simdgroup_float8x8 c10(0.0f);
        simdgroup_float8x8 c11(0.0f);
        const bool sg_active = sg_m < batch;
        const bool sg_has_hi = (sg_m + 8u) < batch;

        for (uint k32 = 0; k32 < n_k32; ++k32) {
            if (xr < batch) {
                const uint h_off = s_pair[xr] * k4 + (k32 << 3) + (xq << 1);
                *(threadgroup half4 *)(&s_x[xr][xq << 3]) = half4(hidden[h_off]);
                *(threadgroup half4 *)(&s_x[xr][(xq << 3) + 4u]) = half4(hidden[h_off + 1u]);
            } else {
                *(threadgroup half4 *)(&s_x[xr][xq << 3]) = half4(0.0h);
                *(threadgroup half4 *)(&s_x[xr][(xq << 3) + 4u]) = half4(0.0h);
            }

            if (w_valid) {
                const uint b = k32 >> 1;
                const uint hb = k32 & 1u;
                device const block_q2_0 * blk = w_ptr + b;
                const half d16 = half(float(blk->d) * 16.0f);
                device const uchar * qp = blk->qs + (hb << 3) + (q_idx << 1);
                *(threadgroup half4 *)(&s_w[r_loc][q_idx * 8u]) = s_q2[qp[0]] * d16;
                *(threadgroup half4 *)(&s_w[r_loc][q_idx * 8u + 4u]) = s_q2[qp[1]] * d16;
            } else {
                *(threadgroup half4 *)(&s_w[r_loc][q_idx * 8u]) = half4(0.0h);
                *(threadgroup half4 *)(&s_w[r_loc][q_idx * 8u + 4u]) = half4(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (sg_active) {
                #pragma clang loop unroll(full)
                for (uint k8 = 0; k8 < 32u; k8 += 8u) {
                    simdgroup_half8x8 a0, b0_mat, b1_mat;
                    simdgroup_load(a0, &s_x[sg_m][k8], 40);
                    simdgroup_load(b0_mat, &s_w[sg_n][k8], 40, 0, true);
                    simdgroup_load(b1_mat, &s_w[sg_n + 8u][k8], 40, 0, true);
                    simdgroup_multiply_accumulate(c00, a0, b0_mat, c00);
                    simdgroup_multiply_accumulate(c01, a0, b1_mat, c01);
                    if (sg_has_hi) {
                        simdgroup_half8x8 a1;
                        simdgroup_load(a1, &s_x[sg_m + 8u][k8], 40);
                        simdgroup_multiply_accumulate(c10, a1, b0_mat, c10);
                        simdgroup_multiply_accumulate(c11, a1, b1_mat, c11);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (sg_active) {
            simdgroup_store(c00, &s_out[sg_m][sg_n], 32);
            simdgroup_store(c01, &s_out[sg_m][sg_n + 8u], 32);
            if (sg_has_hi) {
                simdgroup_store(c10, &s_out[sg_m + 8u][sg_n], 32);
                simdgroup_store(c11, &s_out[sg_m + 8u][sg_n + 8u], 32);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint n_elems = batch * 32u;
        for (uint idx = tid; idx < n_elems; idx += 128u) {
            const uint rr = idx >> 5;
            const uint cc = idx & 31u;
            if (row0 + cc < p.n) {
                partial[s_pair[rr] * p.n + (row0 + cc)] = s_out[rr][cc] * 0.0625f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void moe_iq4_nl_down_prefill_mma(
    constant MoeBatchParams & p [[buffer(0)]],
    device const uchar * weights_base [[buffer(1)]],
    device const uint * exp_counts [[buffer(2)]],
    device const uint * exp_offsets [[buffer(3)]],
    device const uint * bucket_pairs [[buffer(4)]],
    device const uint * active_exps [[buffer(5)]],
    device const uint * active_count [[buffer(6)]],
    device const float4 * hidden [[buffer(7)]],
    device float * partial [[buffer(8)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    if (tgp.y >= active_count[0]) {
        return;
    }
    const uint exp_id = active_exps[tgp.y];
    const uint cnt = exp_counts[exp_id];
    const uint row0 = tgp.x * 32u;
    if (row0 >= p.n || cnt == 0u) {
        return;
    }

    threadgroup half s_iq4[16];
    threadgroup half s_x[32][40];
    threadgroup half s_w[32][40];
    threadgroup float s_out[32][32];
    threadgroup uint s_pair[32];

    if (tid < 16u) {
        s_iq4[tid] = half(KVALUES_IQ4NL[tid] * (1.0f / 128.0f));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint nb = p.k >> 5;
    const uint k4 = p.k >> 2;
    const uint base_off = exp_offsets[exp_id];
    device const block_iq4_nl * exp_w = (device const block_iq4_nl *)(weights_base + ulong(exp_id) * ulong(p.expert_stride_bytes));

    const uint xr = tid >> 2;
    const uint xq = tid & 3u;
    const uint r_loc = tid >> 2;
    const uint q_idx = tid & 3u;
    const uint shift = (q_idx >> 1) << 2;
    const uint byte_off = (q_idx & 1u) << 3;
    const uint w_row = row0 + r_loc;
    const bool w_valid = w_row < p.n;
    device const block_iq4_nl * w_ptr = w_valid ? (exp_w + w_row * nb) : exp_w;

    const uint sg_m = (sg >> 1) * 16u;
    const uint sg_n = (sg & 1u) * 16u;

    for (uint b0 = 0; b0 < cnt; b0 += 32u) {
        const uint batch = min(32u, cnt - b0);
        if (tid < 32u) {
            s_pair[tid] = (tid < batch) ? bucket_pairs[base_off + b0 + tid] : 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 c00(0.0f);
        simdgroup_float8x8 c01(0.0f);
        simdgroup_float8x8 c10(0.0f);
        simdgroup_float8x8 c11(0.0f);
        const bool sg_active = sg_m < batch;
        const bool sg_has_hi = (sg_m + 8u) < batch;

        for (uint b = 0; b < nb; ++b) {
            if (xr < batch) {
                const uint h_off = s_pair[xr] * k4 + (b << 3) + (xq << 1);
                *(threadgroup half4 *)(&s_x[xr][xq << 3]) = half4(hidden[h_off]);
                *(threadgroup half4 *)(&s_x[xr][(xq << 3) + 4u]) = half4(hidden[h_off + 1u]);
            } else {
                *(threadgroup half4 *)(&s_x[xr][xq << 3]) = half4(0.0h);
                *(threadgroup half4 *)(&s_x[xr][(xq << 3) + 4u]) = half4(0.0h);
            }

            if (w_valid) {
                device const block_iq4_nl * blk = w_ptr + b;
                const half d2048 = half(float(blk->d) * 2048.0f);
                device const uchar * qp = blk->qs + byte_off;
                const half4 w0 = half4(
                    s_iq4[(qp[0] >> shift) & 0xFu],
                    s_iq4[(qp[1] >> shift) & 0xFu],
                    s_iq4[(qp[2] >> shift) & 0xFu],
                    s_iq4[(qp[3] >> shift) & 0xFu]
                ) * d2048;
                const half4 w1 = half4(
                    s_iq4[(qp[4] >> shift) & 0xFu],
                    s_iq4[(qp[5] >> shift) & 0xFu],
                    s_iq4[(qp[6] >> shift) & 0xFu],
                    s_iq4[(qp[7] >> shift) & 0xFu]
                ) * d2048;
                *(threadgroup half4 *)(&s_w[r_loc][q_idx * 8u]) = w0;
                *(threadgroup half4 *)(&s_w[r_loc][q_idx * 8u + 4u]) = w1;
            } else {
                *(threadgroup half4 *)(&s_w[r_loc][q_idx * 8u]) = half4(0.0h);
                *(threadgroup half4 *)(&s_w[r_loc][q_idx * 8u + 4u]) = half4(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (sg_active) {
                #pragma clang loop unroll(full)
                for (uint k8 = 0; k8 < 32u; k8 += 8u) {
                    simdgroup_half8x8 a0, b0_mat, b1_mat;
                    simdgroup_load(a0, &s_x[sg_m][k8], 40);
                    simdgroup_load(b0_mat, &s_w[sg_n][k8], 40, 0, true);
                    simdgroup_load(b1_mat, &s_w[sg_n + 8u][k8], 40, 0, true);
                    simdgroup_multiply_accumulate(c00, a0, b0_mat, c00);
                    simdgroup_multiply_accumulate(c01, a0, b1_mat, c01);
                    if (sg_has_hi) {
                        simdgroup_half8x8 a1;
                        simdgroup_load(a1, &s_x[sg_m + 8u][k8], 40);
                        simdgroup_multiply_accumulate(c10, a1, b0_mat, c10);
                        simdgroup_multiply_accumulate(c11, a1, b1_mat, c11);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (sg_active) {
            simdgroup_store(c00, &s_out[sg_m][sg_n], 32);
            simdgroup_store(c01, &s_out[sg_m][sg_n + 8u], 32);
            if (sg_has_hi) {
                simdgroup_store(c10, &s_out[sg_m + 8u][sg_n], 32);
                simdgroup_store(c11, &s_out[sg_m + 8u][sg_n + 8u], 32);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint n_elems = batch * 32u;
        for (uint idx = tid; idx < n_elems; idx += 128u) {
            const uint rr = idx >> 5;
            const uint cc = idx & 31u;
            if (row0 + cc < p.n) {
                partial[s_pair[rr] * p.n + (row0 + cc)] = s_out[rr][cc] * 0.0625f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void moe_reduce_batch_f32(
    constant uint & n [[buffer(0)]],
    device const float * partial [[buffer(1)]],
    device const float * expert_weights [[buffer(2)]],
    device float * out [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint c = gid.x;
    const uint tok = gid.y;
    if (c >= n) {
        return;
    }
    float acc = 0.0f;
    #pragma clang loop unroll(full)
    for (uint slot = 0; slot < 8; ++slot) {
        acc = fma(expert_weights[tok * 8u + slot], partial[(tok * 8u + slot) * n + c], acc);
    }
    out[tok * n + c] = acc;
}

kernel void vec_add_batch_f32(
    constant uint & n4 [[buffer(0)]],
    device const float4 * a [[buffer(1)]],
    device const float4 * b [[buffer(2)]],
    device float4 * dst [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < n4) {
        dst[gid] = a[gid] + b[gid];
    }
}
