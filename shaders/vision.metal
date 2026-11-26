#include <metal_stdlib>
using namespace metal;

struct block_q8_0 {
    half d;
    int8_t qs[32];
};

struct VisionPatchParams {
    uint n_patches;
    uint grid_w;
    uint grid_h;
    uint pos_side;
};

struct VisionNormParams {
    uint d;
    uint n_rows;
    float eps;
};

struct VisionGemmParams {
    uint m;
    uint n;
    uint k;
    uint has_bias;
    uint act_gelu;
};

struct VisionRope2dParams {
    uint n_pos;
    uint grid_w;
    uint n_head;
    float rope_theta;
};

struct VisionAttnParams {
    uint n_pos;
    uint n_head;
    float scale;
};

struct VisionMergeParams {
    uint grid_w;
    uint grid_h;
    uint d;
};

inline float erf_approx_f32(float x) {
    const float ax = fabs(x);
    const float t = 1.0f / (1.0f + 0.3275911f * ax);
    const float poly = (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t;
    const float y = 1.0f - poly * exp(-ax * ax);
    return (x < 0.0f) ? -y : y;
}

inline float gelu_erf_f32(float x) {
    return 0.5f * x * (1.0f + erf_approx_f32(x * 0.7071067811865475f));
}

kernel void vision_patch_embed_f32(
    constant VisionPatchParams & p [[buffer(0)]],
    device const float4 * patches [[buffer(1)]],
    device const float4 * weight [[buffer(2)]],
    device const float * pos_embd [[buffer(3)]],
    device const float * cls_embd [[buffer(4)]],
    device const float * cls_pos [[buffer(5)]],
    device float * out [[buffer(6)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    const uint row_idx = tgp.y;
    const uint team = lane >> 3;
    const uint sub = lane & 7u;
    const uint oc = tgp.x * 16u + sg * 4u + team;
    if (oc >= 1024u) {
        return;
    }

    if (row_idx == 0u) {
        if (sub == 0u) {
            out[oc] = cls_embd[oc] + cls_pos[oc];
        }
        return;
    }

    const uint patch_idx = row_idx - 1u;
    if (patch_idx >= p.n_patches) {
        return;
    }

    device const float4 * x_row = patches + ulong(patch_idx) * 300ul;
    device const float4 * w_row = weight + ulong(oc) * 300ul;
    float acc = 0.0f;
    for (uint i = sub; i < 300u; i += 8u) {
        acc += dot(x_row[i], w_row[i]);
    }
    acc += simd_shuffle_xor(acc, 4);
    acc += simd_shuffle_xor(acc, 2);
    acc += simd_shuffle_xor(acc, 1);

    if (sub == 0u) {
        const uint tx = patch_idx % p.grid_w;
        const uint ty = patch_idx / p.grid_w;
        float pos_val;
        if (p.grid_w == p.pos_side && p.grid_h == p.pos_side) {
            pos_val = pos_embd[ulong(patch_idx) * 1024ul + oc];
        } else {
            const float sf_x = float(p.grid_w) / float(p.pos_side);
            const float sf_y = float(p.grid_h) / float(p.pos_side);
            const float fx = (float(tx) + 0.5f) / sf_x - 0.5f;
            const float fy = (float(ty) + 0.5f) / sf_y - 0.5f;
            const int x0_i = clamp(int(floor(fx)), 0, int(p.pos_side) - 1);
            const int x1_i = clamp(int(floor(fx)) + 1, 0, int(p.pos_side) - 1);
            const int y0_i = clamp(int(floor(fy)), 0, int(p.pos_side) - 1);
            const int y1_i = clamp(int(floor(fy)) + 1, 0, int(p.pos_side) - 1);
            const float dx = clamp(fx - float(x0_i), 0.0f, 1.0f);
            const float dy = clamp(fy - float(y0_i), 0.0f, 1.0f);
            const uint ps = p.pos_side;
            const float a = pos_embd[(ulong(y0_i) * ps + ulong(x0_i)) * 1024ul + oc];
            const float b = pos_embd[(ulong(y0_i) * ps + ulong(x1_i)) * 1024ul + oc];
            const float c = pos_embd[(ulong(y1_i) * ps + ulong(x0_i)) * 1024ul + oc];
            const float d = pos_embd[(ulong(y1_i) * ps + ulong(x1_i)) * 1024ul + oc];
            pos_val = a * (1.0f - dx) * (1.0f - dy)
                    + b * dx * (1.0f - dy)
                    + c * (1.0f - dx) * dy
                    + d * dx * dy;
        }
        out[ulong(row_idx) * 1024ul + oc] = acc + pos_val;
    }
}

kernel void vision_layernorm_f32(
    constant VisionNormParams & p [[buffer(0)]],
    device const float * src [[buffer(1)]],
    device const float * weight [[buffer(2)]],
    device const float * bias [[buffer(3)]],
    device float * dst [[buffer(4)]],
    uint tgp [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    if (tgp >= p.n_rows) {
        return;
    }
    device const float * x = src + ulong(tgp) * ulong(p.d);
    device float * y = dst + ulong(tgp) * ulong(p.d);

    float sum = 0.0f;
    for (uint i = tid; i < p.d; i += 128u) {
        sum += x[i];
    }
    sum = simd_sum(sum);
    threadgroup float s_mean[4];
    threadgroup float s_var[4];
    if (lane == 0u) {
        s_mean[sg] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float mean = (s_mean[0] + s_mean[1] + s_mean[2] + s_mean[3]) / float(p.d);

    float var_sum = 0.0f;
    for (uint i = tid; i < p.d; i += 128u) {
        const float diff = x[i] - mean;
        var_sum = fma(diff, diff, var_sum);
    }
    var_sum = simd_sum(var_sum);
    if (lane == 0u) {
        s_var[sg] = var_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_std = rsqrt((s_var[0] + s_var[1] + s_var[2] + s_var[3]) / float(p.d) + p.eps);

    for (uint i = tid; i < p.d; i += 128u) {
        y[i] = (x[i] - mean) * inv_std * weight[i] + bias[i];
    }
}

kernel void vision_gemm_q8_0_f32(
    constant VisionGemmParams & p [[buffer(0)]],
    device const block_q8_0 * weights [[buffer(1)]],
    device const float * x [[buffer(2)]],
    device const float * bias [[buffer(3)]],
    device float * out [[buffer(4)]],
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
            device const float4 * xp = (device const float4 *)(x + ulong(xr) * ulong(p.k) + xc0);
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
        const uint row = m0 + rr;
        const uint col = n0 + cc;
        if (row < p.m && col < p.n) {
            float v = s_out[rr][cc];
            if (p.has_bias != 0u) {
                v += bias[col];
            }
            if (p.act_gelu != 0u) {
                v = gelu_erf_f32(v);
            }
            out[ulong(row) * ulong(p.n) + col] = v;
        }
    }
}

kernel void vision_gemm_q8_0_ls_res_f32(
    constant VisionGemmParams & p [[buffer(0)]],
    device const block_q8_0 * weights [[buffer(1)]],
    device const float * x [[buffer(2)]],
    device const float * bias [[buffer(3)]],
    device const float * ls [[buffer(4)]],
    device float * residual [[buffer(5)]],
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
            device const float4 * xp = (device const float4 *)(x + ulong(xr) * ulong(p.k) + xc0);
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
        const uint row = m0 + rr;
        const uint col = n0 + cc;
        if (row < p.m && col < p.n) {
            const float v = s_out[rr][cc] + bias[col];
            const ulong idx = ulong(row) * ulong(p.n) + col;
            residual[idx] = fma(v, ls[col], residual[idx]);
        }
    }
}

kernel void vision_rope_2d_f32(
    constant VisionRope2dParams & p [[buffer(0)]],
    device float * q_buf [[buffer(1)]],
    device float * k_buf [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]]
) {
    const uint pair = gid.x;
    const uint head = gid.y;
    const uint pos = gid.z;
    if (pair >= 16u || head >= p.n_head || pos >= p.n_pos) {
        return;
    }
    if (pos == 0u) {
        return;
    }
    const uint patch = pos - 1u;
    const float pw = float((patch % p.grid_w) + 1u);
    const float ph = float((patch / p.grid_w) + 1u);
    const float inv_freq = pow(p.rope_theta, -float(pair * 2u) / 32.0f);

    const float aw = pw * inv_freq;
    const float cw = cos(aw);
    const float sw = sin(aw);
    const float ah = ph * inv_freq;
    const float ch = cos(ah);
    const float sh = sin(ah);

    const ulong base = (ulong(pos) * ulong(p.n_head) + ulong(head)) * 64ul;
    const ulong off_w = base + ulong(pair * 2u);
    const ulong off_h = base + 32ul + ulong(pair * 2u);

    {
        const float q0 = q_buf[off_w];
        const float q1 = q_buf[off_w + 1ul];
        q_buf[off_w] = q0 * cw - q1 * sw;
        q_buf[off_w + 1ul] = q0 * sw + q1 * cw;
    }
    {
        const float q0 = q_buf[off_h];
        const float q1 = q_buf[off_h + 1ul];
        q_buf[off_h] = q0 * ch - q1 * sh;
        q_buf[off_h + 1ul] = q0 * sh + q1 * ch;
    }
    {
        const float k0 = k_buf[off_w];
        const float k1 = k_buf[off_w + 1ul];
        k_buf[off_w] = k0 * cw - k1 * sw;
        k_buf[off_w + 1ul] = k0 * sw + k1 * cw;
    }
    {
        const float k0 = k_buf[off_h];
        const float k1 = k_buf[off_h + 1ul];
        k_buf[off_h] = k0 * ch - k1 * sh;
        k_buf[off_h + 1ul] = k0 * sh + k1 * ch;
    }
}

kernel void vision_flash_attn_f32(
    constant VisionAttnParams & p [[buffer(0)]],
    device const float * q_buf [[buffer(1)]],
    device const float * k_buf [[buffer(2)]],
    device const float * v_buf [[buffer(3)]],
    device float * out_buf [[buffer(4)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    const uint head = tgp.x;
    const uint q_idx = tgp.y * 4u + sg;
    const bool q_valid = q_idx < p.n_pos;
    const uint stride = p.n_head * 64u;

    float q0 = 0.0f;
    float q1 = 0.0f;
    if (q_valid) {
        const ulong q_off = ulong(q_idx) * ulong(stride) + ulong(head) * 64ul;
        q0 = q_buf[q_off + lane] * p.scale;
        q1 = q_buf[q_off + lane + 32u] * p.scale;
    }

    float m_cur = -INFINITY;
    float l_cur = 0.0f;
    float o0 = 0.0f;
    float o1 = 0.0f;

    threadgroup half s_k[32][64];
    threadgroup half s_v[32][64];

    const uint load_row = tid >> 2;
    const uint load_col4 = (tid & 3u) << 4;

    for (uint k0 = 0u; k0 < p.n_pos; k0 += 32u) {
        const uint k_cnt = min(32u, p.n_pos - k0);
        const uint r = load_row;
        if (r < k_cnt) {
            const ulong kv_off = ulong(k0 + r) * ulong(stride) + ulong(head) * 64ul + load_col4;
            #pragma clang loop unroll(full)
            for (uint c = 0u; c < 16u; ++c) {
                s_k[r][load_col4 + c] = half(k_buf[kv_off + c]);
                s_v[r][load_col4 + c] = half(v_buf[kv_off + c]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (q_valid) {
            for (uint j = 0u; j < k_cnt; ++j) {
                const float prod = fma(q0, float(s_k[j][lane]), q1 * float(s_k[j][lane + 32u]));
                const float score = simd_sum(prod);
                const float m_new = max(m_cur, score);
                const float alpha = exp(m_cur - m_new);
                const float p_w = exp(score - m_new);
                l_cur = fma(l_cur, alpha, p_w);
                o0 = fma(o0, alpha, p_w * float(s_v[j][lane]));
                o1 = fma(o1, alpha, p_w * float(s_v[j][lane + 32u]));
                m_cur = m_new;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (q_valid) {
        const float inv_l = (l_cur > 0.0f) ? (1.0f / l_cur) : 0.0f;
        const ulong out_off = ulong(q_idx) * ulong(stride) + ulong(head) * 64ul;
        out_buf[out_off + lane] = o0 * inv_l;
        out_buf[out_off + lane + 32u] = o1 * inv_l;
    }
}

kernel void vision_patch_merge_2x2_f32(
    constant VisionMergeParams & p [[buffer(0)]],
    device const float4 * src [[buffer(1)]],
    device float4 * dst [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint d4 = p.d >> 2;
    const uint c4 = gid.x;
    const uint tok = gid.y;
    const uint mw = p.grid_w >> 1;
    const uint mh = p.grid_h >> 1;
    if (c4 >= d4 || tok >= mw * mh) {
        return;
    }
    const uint bx = tok % mw;
    const uint by = tok / mw;
    const uint x0 = bx * 2u;
    const uint y0 = by * 2u;

    const ulong tl = ulong(1u + y0 * p.grid_w + x0) * ulong(d4) + c4;
    const ulong tr = ulong(1u + y0 * p.grid_w + (x0 + 1u)) * ulong(d4) + c4;
    const ulong bl = ulong(1u + (y0 + 1u) * p.grid_w + x0) * ulong(d4) + c4;
    const ulong br = ulong(1u + (y0 + 1u) * p.grid_w + (x0 + 1u)) * ulong(d4) + c4;

    const ulong dst_base = ulong(tok) * ulong(d4 * 4u);
    dst[dst_base + c4] = src[tl];
    dst[dst_base + d4 + c4] = src[tr];
    dst[dst_base + 2u * d4 + c4] = src[bl];
    dst[dst_base + 3u * d4 + c4] = src[br];
}
