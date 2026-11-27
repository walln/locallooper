struct RmsNormParams {
    uint d;
    uint n_rows;
    float eps;
    uint has_weight;
};

struct BlockMixNormParams {
    uint d;
    uint n_blocks;
    uint n_queries;
    uint norm_mode;
};

struct AttnPrepParams {
    uint n_dist;
    uint capacity;
    uint slot_pos;
    uint has_dyn;
    float tau;
    float inv_sqrt_scale;
    uint is_swa;
    uint global_idx;
};

struct PostAttnMixParams {
    uint d;
    uint n_blocks_before;
    uint push_block;
    uint apply_ffn_norm;
    float inv_sqrt_scale;
};

struct CtrlPrepParams {
    uint d;
    uint is_swa;
    uint batch;
};

struct CtrlDownParams {
    uint k;
    uint n;
};

struct CtrlApplyParams {
    uint k;
    uint n;
    uint is_swa;
};

struct RmsNormCtrlParams {
    uint d;
    uint m;
    uint n_slices;
    uint single_weight;
    uint n_parts;
};

struct AttnDecodeParams {
    uint pos;
    uint capacity;
    uint is_swa;
    float scale;
    uint global_idx;
};

struct AttnSplitParams {
    uint pos;
    uint capacity;
    uint is_swa;
    uint n_splits;
    float scale;
    uint global_idx;
};

struct AttnMergeParams {
    uint n_splits;
    uint apply_inv_wht;
};

inline ulong paged_kv_row(device const uint * page_table, uint global_idx, uint kh, uint pos) {
    const uint phys_page = page_table[pos >> 5];
    return (((ulong(phys_page) * 8ul + ulong(global_idx)) * 8ul + ulong(kh)) * 32ul) + ulong(pos & 31u);
}

inline float4 turbo_sign4(ushort lane) {
    const uint base = uint(lane) << 2;
    return float4(
        (((base + 0u) * 2654435761u) & 0x80000000u) ? -1.0f : 1.0f,
        (((base + 1u) * 2654435761u) & 0x80000000u) ? -1.0f : 1.0f,
        (((base + 2u) * 2654435761u) & 0x80000000u) ? -1.0f : 1.0f,
        (((base + 3u) * 2654435761u) & 0x80000000u) ? -1.0f : 1.0f
    );
}

inline float4 wht128_simd(float4 v, ushort lane) {
    const float4 a = float4(v.x + v.y, v.x - v.y, v.z + v.w, v.z - v.w);
    v = float4(a.x + a.z, a.y + a.w, a.x - a.z, a.y - a.w);
    #pragma clang loop unroll(full)
    for (uint stride = 1u; stride < 32u; stride <<= 1) {
        const float4 peer = simd_shuffle_xor(v, ushort(stride));
        v = (lane & stride) ? (peer - v) : (v + peer);
    }
    return v * 0.0883883476f;
}

inline uint quant_turbo3(float y) {
    uint idx = 0u;
    idx += uint(y > -1.7479510f);
    idx += uint(y > -1.0499573f);
    idx += uint(y > -0.5005497f);
    idx += uint(y >  0.0f);
    idx += uint(y >  0.5005497f);
    idx += uint(y >  1.0499573f);
    idx += uint(y >  1.7479510f);
    return idx;
}

inline void load_turbo3_centroids(threadgroup float * s_c, ushort tid) {
    if (tid == 0) {
        s_c[0] = -2.1519927f;
        s_c[1] = -1.3439093f;
        s_c[2] = -0.7560053f;
        s_c[3] = -0.2450942f;
        s_c[4] =  0.2450942f;
        s_c[5] =  0.7560053f;
        s_c[6] =  1.3439093f;
        s_c[7] =  2.1519927f;
    }
}

inline float4 decode_k_q8(device const block_q8_0 * k_row, ushort lane) {
    device const block_q8_0 * blk = k_row + (lane >> 3);
    const uint sub = lane & 7u;
    device const int8_t * qs = blk->qs + (sub << 2);
    return float(blk->d) * float4(float(qs[0]), float(qs[1]), float(qs[2]), float(qs[3]));
}

inline float4 decode_v_turbo3(
    device const uchar * v_row,
    float scale,
    threadgroup const float * s_c,
    ushort lane
) {
    const uint off = (lane >> 1) * 3u + (lane & 1u);
    const uint raw16 = uint(v_row[off]) | (uint(v_row[off + 1u]) << 8);
    const uint bits12 = (lane & 1u) ? (raw16 >> 4) : (raw16 & 0xFFFu);
    return float4(
        s_c[bits12 & 7u],
        s_c[(bits12 >> 3) & 7u],
        s_c[(bits12 >> 6) & 7u],
        s_c[(bits12 >> 9) & 7u]
    ) * scale;
}

kernel void rms_norm_f32(
    constant RmsNormParams & p [[buffer(0)]],
    device const float4 * x [[buffer(1)]],
    device const float4 * weight [[buffer(2)]],
    device float4 * out [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    if (row >= p.n_rows) {
        return;
    }
    const uint d4 = p.d >> 2;
    device const float4 * xr = x + row * d4;
    device float4 * orow = out + row * d4;

    float partial = 0.0f;
    for (uint i = tid; i < d4; i += 128) {
        const float4 v = xr[i];
        partial += dot(v, v);
    }
    const float sg_sum = simd_sum(partial);
    threadgroup float s_red[4];
    if (lane == 0) {
        s_red[sg] = sg_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float total = s_red[0] + s_red[1] + s_red[2] + s_red[3];
    const float inv = rsqrt(total / float(p.d) + p.eps);
    for (uint i = tid; i < d4; i += 128) {
        const float4 w = p.has_weight ? weight[i] : float4(1.0f);
        orow[i] = xr[i] * inv * w;
    }
}

kernel void rms_norm_3way_f32(
    constant uint & d [[buffer(0)]],
    device const float4 * x [[buffer(1)]],
    device const float4 * w0 [[buffer(2)]],
    device const float4 * w1 [[buffer(3)]],
    device const float4 * w2 [[buffer(4)]],
    device float4 * out [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    const uint d4 = d >> 2;
    device const float4 * xr = x + row * d4;
    device float4 * orow = out + row * d4;
    device const float4 * w = (row == 0) ? w0 : ((row == 1) ? w1 : w2);

    float partial = 0.0f;
    for (uint i = tid; i < d4; i += 128) {
        const float4 v = xr[i];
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
    for (uint i = tid; i < d4; i += 128) {
        orow[i] = xr[i] * inv * w[i];
    }
}

kernel void block_mix_stage1_f32(
    constant BlockMixNormParams & p [[buffer(0)]],
    device const float4 * blocks [[buffer(1)]],
    device const float4 * cur [[buffer(2)]],
    device const float4 * queries [[buffer(3)]],
    device float * partials [[buffer(4)]],
    uint tgp [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    const uint d4 = p.d >> 2;
    const uint i = tgp * 32u + lane;
    const uint m_states = p.n_blocks + 1;
    const uint nq = p.n_queries;

    float4 qv[4];
    for (uint q = 0; q < nq; ++q) {
        qv[q] = queries[q * d4 + i];
    }
    device float * dst = partials + tgp * 25u;
    for (uint s = 0; s < m_states; ++s) {
        const float4 v = (s < p.n_blocks) ? blocks[s * d4 + i] : cur[i];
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

kernel void block_mix_stage2_f32(
    constant BlockMixNormParams & p [[buffer(0)]],
    device const float4 * blocks [[buffer(1)]],
    device const float4 * cur [[buffer(2)]],
    device const float * partials [[buffer(3)]],
    device float4 * out [[buffer(4)]],
    device float * out_sq_partials [[buffer(5)]],
    uint tgp [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    const uint d4 = p.d >> 2;
    const uint i = tgp * 32u + lane;
    const uint m_states = p.n_blocks + 1;
    const uint nq = p.n_queries;
    const float scale = rsqrt(float(p.d));

    float inv[5];
    for (uint s = 0; s < m_states; ++s) {
        const float v = (lane < 18u) ? partials[lane * 25u + s] : 0.0f;
        inv[s] = rsqrt(simd_sum(v) / float(p.d) + 1.0e-6f);
    }

    float4 vs[5];
    for (uint s = 0; s < m_states; ++s) {
        vs[s] = (s < p.n_blocks) ? blocks[s * d4 + i] : cur[i];
    }

    for (uint q = 0; q < nq; ++q) {
        float logits[5];
        float max_v = -1.0e30f;
        for (uint s = 0; s < m_states; ++s) {
            const float v = (lane < 18u) ? partials[lane * 25u + 5u + q * 5u + s] : 0.0f;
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
        out[q * d4 + i] = acc;
        if (p.norm_mode != 0u) {
            const float sq = simd_sum(dot(acc, acc));
            if (lane == 0) {
                out_sq_partials[q * 18u + tgp] = sq;
            }
        }
    }
}

kernel void rms_norm_finish_f32(
    constant BlockMixNormParams & p [[buffer(0)]],
    device const float * out_sq_partials [[buffer(1)]],
    device const float4 * w0 [[buffer(2)]],
    device const float4 * w1 [[buffer(3)]],
    device const float4 * w2 [[buffer(4)]],
    device float4 * data [[buffer(5)]],
    uint tgp [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    const uint d4 = p.d >> 2;
    const uint i = tgp * 32u + lane;
    for (uint q = 0; q < p.n_queries; ++q) {
        const float v = (lane < 18u) ? out_sq_partials[q * 18u + lane] : 0.0f;
        const float inv = rsqrt(simd_sum(v) / float(p.d) + 1.0e-6f);
        device const float4 * nw = (p.norm_mode == 1u || q == 0u) ? w0 : ((q == 1u) ? w1 : w2);
        data[q * d4 + i] = data[q * d4 + i] * inv * nw[i];
    }
}

kernel void control_concat_rms_batched(
    constant CtrlPrepParams & p [[buffer(0)]],
    device const float4 * cur_base [[buffer(1)]],
    device const float4 * msg_base [[buffer(2)]],
    device float4 * out_base [[buffer(3)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    const uint d4 = p.d >> 2;
    const uint j = tgp.y;
    const uint cur_idx = p.is_swa ? 0u : j;
    device const float4 * src = (tgp.x == 0u) ? (cur_base + cur_idx * d4) : (msg_base + j * d4);
    device float4 * dst = out_base + (j * 2u + tgp.x) * d4;

    float partial = 0.0f;
    for (uint i = tid; i < d4; i += 128) {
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
    for (uint i = tid; i < d4; i += 128) {
        dst[i] = src[i] * inv;
    }
}

kernel void control_down_q8_batched(
    constant CtrlDownParams & p [[buffer(0)]],
    device const block_q8_0 * w0 [[buffer(1)]],
    device const block_q8_0 * w1 [[buffer(2)]],
    device const block_q8_0 * w2 [[buffer(3)]],
    device const float4 * x_base [[buffer(4)]],
    device float * out_base [[buffer(5)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    const uint j = tgp.y;
    const uint row = tgp.x * 2u + sg;
    if (row >= p.n) {
        return;
    }
    const uint nb = p.k >> 5;
    device const block_q8_0 * w_mat = (j == 0u) ? w0 : ((j == 1u) ? w1 : w2);
    device const block_q8_0 * w_row = w_mat + row * nb;
    device const float4 * x = x_base + j * (p.k >> 2);

    float sum = 0.0f;
    for (uint b = lane; b < nb; b += 32u) {
        float4 xv[8];
        device const float4 * xp = x + (b << 3);
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 8; ++i) {
            xv[i] = xp[i];
        }
        sum += dot_q8_0_block(w_row + b, xv);
    }
    sum = simd_sum(sum);
    if (lane == 0) {
        out_base[j * p.n + row] = sum;
    }
}

kernel void rms_norm_ctrl_finish_f32(
    constant RmsNormCtrlParams & p [[buffer(0)]],
    device const float * out_sq_partials [[buffer(1)]],
    device const float4 * w0 [[buffer(2)]],
    device const float4 * w1 [[buffer(3)]],
    device const float4 * w2 [[buffer(4)]],
    device float4 * data [[buffer(5)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    const uint chunk = tgp.x;
    const uint tok = tgp.y;
    const uint slice = tgp.z;
    const uint d4 = p.d >> 2;
    const uint i = chunk * 32u + lane;
    const uint row = slice * p.m + tok;
    device const float * parts = out_sq_partials + row * p.n_parts;
    float sq = parts[lane] + parts[lane + 32u] + parts[lane + 64u] + parts[lane + 96u];
    if (p.n_parts == 144u) {
        if (lane < 16u) {
            sq += parts[lane + 128u];
        }
    } else {
        sq += parts[lane + 128u] + parts[lane + 160u] + parts[lane + 192u] + parts[lane + 224u] + parts[lane + 256u];
    }
    const float inv = rsqrt(simd_sum(sq) / float(p.d) + 1.0e-6f);
    device const float4 * nw = (p.single_weight != 0u || slice == 0u) ? w0 : ((slice == 1u) ? w1 : w2);
    data[row * d4 + i] = data[row * d4 + i] * inv * nw[i];
}

kernel void control_apply_q8_batched(
    constant CtrlApplyParams & p [[buffer(0)]],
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
    ushort lane [[thread_index_in_simdgroup]]
) {
    const uint j = tgp.y;
    threadgroup float4 s_gate[16];
    if (lane < 16u) {
        s_gate[lane] = gate_base[j * 16u + lane];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint row = tgp.x * 8u + (lane >> 2);
    const uint sub = lane & 3u;
    float y_sq = 0.0f;
    if (row < p.n) {
        const uint b = sub >> 1;
        const uint half_b = sub & 1u;
        const uint nb = p.k >> 5;
        device const block_q8_0 * w_gain = (j == 0u) ? wg0 : ((j == 1u) ? wg1 : wg2);
        device const block_q8_0 * w_forget = (j == 0u) ? wf0 : ((j == 1u) ? wf1 : wf2);
        device const block_q8_0 * bg = w_gain + row * nb + b;
        device const block_q8_0 * bf = w_forget + row * nb + b;
        device const char2 * qg = (device const char2 *)bg->qs + (half_b << 3);
        device const char2 * qf = (device const char2 *)bf->qs + (half_b << 3);

        float g_acc = 0.0f;
        float f_acc = 0.0f;
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 4; ++i) {
            const float4 xv = s_gate[(b << 3) + (half_b << 2) + i];
            char2 ga = qg[2 * i];
            char2 gb = qg[2 * i + 1];
            g_acc += dot(float4(float(ga.x), float(ga.y), float(gb.x), float(gb.y)), xv);
            char2 fa = qf[2 * i];
            char2 fb = qf[2 * i + 1];
            f_acc += dot(float4(float(fa.x), float(fa.y), float(fb.x), float(fb.y)), xv);
        }
        float gain = float(bg->d) * g_acc;
        float forget = float(bf->d) * f_acc;
        gain += simd_shuffle_down(gain, 2);
        gain += simd_shuffle_down(gain, 1);
        forget += simd_shuffle_down(forget, 2);
        forget += simd_shuffle_down(forget, 1);

        if (sub == 0u) {
            const uint cur_idx = p.is_swa ? 0u : j;
            const float x = cur_base[cur_idx * p.n + row];
            const float forgotten = precise::tanh(forget) * x;
            const float gained = precise::tanh(gain) * msg_base[j * p.n + row];
            const float y = (x - forgotten) + gained;
            out_base[j * p.n + row] = y;
            y_sq = y * y;
        }
    }
    const float sg_sq = simd_sum(y_sq);
    if (lane == 0u) {
        out_sq_partials[j * 288u + tgp.x] = sg_sq;
    }
}

kernel void attn_prep_f32(
    constant AttnPrepParams & p [[buffer(0)]],
    device float4 * q [[buffer(1)]],
    device const float4 * q_clip [[buffer(2)]],
    device const float * r [[buffer(3)]],
    device const float * r_clip [[buffer(4)]],
    device const float4 * rel_bias [[buffer(5)]],
    device float * rel_table [[buffer(6)]],
    device const float4 * k_raw [[buffer(7)]],
    device const float4 * v_raw [[buffer(8)]],
    device const float4 * k_conv_w [[buffer(9)]],
    device const float4 * v_conv_w [[buffer(10)]],
    device const float4 * k_dyn [[buffer(11)]],
    device const float4 * v_dyn [[buffer(12)]],
    device float * k_state [[buffer(13)]],
    device float * v_state [[buffer(14)]],
    device half4 * k_cache [[buffer(15)]],
    device half4 * v_cache [[buffer(16)]],
    device const uint * page_table [[buffer(17)]],
    uint tgp [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    if (tgp < 24u) {
        const uint h = tgp;
        const uint idx4 = h * 32u + lane;
        float4 qv = q[idx4] * q_clip[idx4];
        const float qn = sqrt(simd_sum(dot(qv, qv))) + 1.0e-6f;
        q[idx4] = qv * (clamp(22.627417f / qn, 0.0f, 1.0f) * p.tau);

        const uint ridx = h * 16u + lane;
        float rv = (lane < 16u) ? (r[ridx] * r_clip[ridx]) : 0.0f;
        const float rn = sqrt(simd_sum(rv * rv)) + 1.0e-6f;
        threadgroup float s_r[16];
        if (lane < 16u) {
            s_r[lane] = rv * (clamp(8.0f / rn, 0.0f, 1.0f) * p.tau);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float4 r0 = float4(s_r[0], s_r[1], s_r[2], s_r[3]);
        const float4 r1 = float4(s_r[4], s_r[5], s_r[6], s_r[7]);
        const float4 r2 = float4(s_r[8], s_r[9], s_r[10], s_r[11]);
        const float4 r3 = float4(s_r[12], s_r[13], s_r[14], s_r[15]);
        device float * table_h = rel_table + h * 1024u;
        for (uint d = lane; d < p.n_dist; d += 32u) {
            device const float4 * bp = rel_bias + d * 4u;
            table_h[d] = dot(r0, bp[0]) + dot(r1, bp[1]) + dot(r2, bp[2]) + dot(r3, bp[3]);
        }
        return;
    }

    const uint kh = tgp - 24u;
    const uint c0 = kh * 128u + lane * 4u;
    const float4 kd = p.has_dyn ? k_dyn[kh] : float4(0.0f);
    const float4 vd = p.has_dyn ? v_dyn[kh] : float4(0.0f);
    const float4 k_cur = k_raw[kh * 32u + lane];
    const float4 v_cur = v_raw[kh * 32u + lane];

    float4 k_out;
    float4 v_out;
    #pragma clang loop unroll(full)
    for (uint j = 0; j < 4; ++j) {
        const uint c = c0 + j;
        device float * kst = k_state + c * 3u;
        const float4 ks = float4(kst[0], kst[1], kst[2], k_cur[j]);
        kst[0] = ks.y;
        kst[1] = ks.z;
        kst[2] = ks.w;
        float ka = dot(ks, k_conv_w[c]);
        if (p.has_dyn) {
            ka += ks.w * kd.x + ks.z * kd.y + ks.y * kd.z + ks.x * kd.w;
        }
        k_out[j] = (ks.w + ka) * p.inv_sqrt_scale;

        device float * vst = v_state + c * 3u;
        const float4 vs = float4(vst[0], vst[1], vst[2], v_cur[j]);
        vst[0] = vs.y;
        vst[1] = vs.z;
        vst[2] = vs.w;
        float va = dot(vs, v_conv_w[c]);
        if (p.has_dyn) {
            va += vs.w * vd.x + vs.z * vd.y + vs.y * vd.z + vs.x * vd.w;
        }
        v_out[j] = (vs.w + va) * p.inv_sqrt_scale;
    }

    const float kn = sqrt(simd_sum(dot(k_out, k_out))) + 1.0e-6f;
    k_out *= clamp(22.627417f / kn, 0.0f, 1.0f);
    const float v_inv = rsqrt(simd_sum(dot(v_out, v_out)) / 128.0f + 1.0e-6f);
    v_out *= v_inv;

    const ulong dst = (p.is_swa != 0u)
        ? (ulong(kh * p.capacity + p.slot_pos) * 32ul + ulong(lane))
        : (paged_kv_row(page_table, p.global_idx, kh, p.slot_pos) * 32ul + ulong(lane));
    k_cache[dst] = half4(k_out);
    v_cache[dst] = half4(v_out);
}

kernel void attn_prep_turbo_f32(
    constant AttnPrepParams & p [[buffer(0)]],
    device float4 * q [[buffer(1)]],
    device const float4 * q_clip [[buffer(2)]],
    device const float * r [[buffer(3)]],
    device const float * r_clip [[buffer(4)]],
    device const float4 * rel_bias [[buffer(5)]],
    device float * rel_table [[buffer(6)]],
    device const float4 * k_raw [[buffer(7)]],
    device const float4 * v_raw [[buffer(8)]],
    device const float4 * k_conv_w [[buffer(9)]],
    device const float4 * v_conv_w [[buffer(10)]],
    device const float4 * k_dyn [[buffer(11)]],
    device const float4 * v_dyn [[buffer(12)]],
    device float * k_state [[buffer(13)]],
    device float * v_state [[buffer(14)]],
    device block_q8_0 * k_cache_q8 [[buffer(15)]],
    device uchar * v_cache_t3 [[buffer(16)]],
    device half * v_scales_t3 [[buffer(17)]],
    device const uint * page_table [[buffer(18)]],
    uint tgp [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    if (tgp < 24u) {
        const uint h = tgp;
        const uint idx4 = h * 32u + lane;
        float4 qv = q[idx4] * q_clip[idx4];
        const float qn = sqrt(simd_sum(dot(qv, qv))) + 1.0e-6f;
        q[idx4] = qv * (clamp(22.627417f / qn, 0.0f, 1.0f) * p.tau);

        const uint ridx = h * 16u + lane;
        float rv = (lane < 16u) ? (r[ridx] * r_clip[ridx]) : 0.0f;
        const float rn = sqrt(simd_sum(rv * rv)) + 1.0e-6f;
        threadgroup float s_r[16];
        if (lane < 16u) {
            s_r[lane] = rv * (clamp(8.0f / rn, 0.0f, 1.0f) * p.tau);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float4 r0 = float4(s_r[0], s_r[1], s_r[2], s_r[3]);
        const float4 r1 = float4(s_r[4], s_r[5], s_r[6], s_r[7]);
        const float4 r2 = float4(s_r[8], s_r[9], s_r[10], s_r[11]);
        const float4 r3 = float4(s_r[12], s_r[13], s_r[14], s_r[15]);
        device float * table_h = rel_table + h * 1024u;
        for (uint d = lane; d < p.n_dist; d += 32u) {
            device const float4 * bp = rel_bias + d * 4u;
            table_h[d] = dot(r0, bp[0]) + dot(r1, bp[1]) + dot(r2, bp[2]) + dot(r3, bp[3]);
        }
        return;
    }

    const uint kh = tgp - 24u;
    const uint c0 = kh * 128u + lane * 4u;
    const float4 kd = p.has_dyn ? k_dyn[kh] : float4(0.0f);
    const float4 vd = p.has_dyn ? v_dyn[kh] : float4(0.0f);
    const float4 k_cur = k_raw[kh * 32u + lane];
    const float4 v_cur = v_raw[kh * 32u + lane];

    float4 k_out;
    float4 v_out;
    #pragma clang loop unroll(full)
    for (uint j = 0; j < 4; ++j) {
        const uint c = c0 + j;
        device float * kst = k_state + c * 3u;
        const float4 ks = float4(kst[0], kst[1], kst[2], k_cur[j]);
        kst[0] = ks.y;
        kst[1] = ks.z;
        kst[2] = ks.w;
        float ka = dot(ks, k_conv_w[c]);
        if (p.has_dyn) {
            ka += ks.w * kd.x + ks.z * kd.y + ks.y * kd.z + ks.x * kd.w;
        }
        k_out[j] = (ks.w + ka) * p.inv_sqrt_scale;

        device float * vst = v_state + c * 3u;
        const float4 vs = float4(vst[0], vst[1], vst[2], v_cur[j]);
        vst[0] = vs.y;
        vst[1] = vs.z;
        vst[2] = vs.w;
        float va = dot(vs, v_conv_w[c]);
        if (p.has_dyn) {
            va += vs.w * vd.x + vs.z * vd.y + vs.y * vd.z + vs.x * vd.w;
        }
        v_out[j] = (vs.w + va) * p.inv_sqrt_scale;
    }

    const float kn = sqrt(simd_sum(dot(k_out, k_out))) + 1.0e-6f;
    k_out *= clamp(22.627417f / kn, 0.0f, 1.0f);

    float amax = max(max(fabs(k_out.x), fabs(k_out.y)), max(fabs(k_out.z), fabs(k_out.w)));
    amax = max(amax, simd_shuffle_xor(amax, 4));
    amax = max(amax, simd_shuffle_xor(amax, 2));
    amax = max(amax, simd_shuffle_xor(amax, 1));
    const float k_d = amax / 127.0f;
    const float k_inv_d = (k_d > 0.0f) ? (1.0f / k_d) : 0.0f;
    const ulong row_idx = paged_kv_row(page_table, p.global_idx, kh, p.slot_pos);
    device block_q8_0 * k_blk = k_cache_q8 + row_idx * 4ul + ulong(lane >> 3);
    const uint sub = lane & 7u;
    if (sub == 0u) {
        k_blk->d = half(k_d);
    }
    const float4 kq = clamp(rint(k_out * k_inv_d), -127.0f, 127.0f);
    k_blk->qs[sub * 4u + 0u] = int8_t(kq.x);
    k_blk->qs[sub * 4u + 1u] = int8_t(kq.y);
    k_blk->qs[sub * 4u + 2u] = int8_t(kq.z);
    k_blk->qs[sub * 4u + 3u] = int8_t(kq.w);

    const float v_inv = rsqrt(simd_sum(dot(v_out, v_out)) / 128.0f + 1.0e-6f);
    v_out *= v_inv;
    const float4 y = wht128_simd(v_out * turbo_sign4(lane), lane);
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

kernel void inkling_attn_decode_f16(
    constant AttnDecodeParams & p [[buffer(0)]],
    device const float4 * q [[buffer(1)]],
    device const half4 * k_cache [[buffer(2)]],
    device const half4 * v_cache [[buffer(3)]],
    device const float * rel_table [[buffer(4)]],
    device const float * sinks [[buffer(5)]],
    device const float4 * gate [[buffer(6)]],
    device float4 * out [[buffer(7)]],
    device const uint * page_table [[buffer(8)]],
    uint head [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    const uint kv_head = head / 3u;
    const float4 q_val = q[head * 32u + lane] * p.scale;
    const float sink_h = sinks[head];
    device const half4 * k_head = k_cache + (kv_head * p.capacity) * 32u;
    device const half4 * v_head = v_cache + (kv_head * p.capacity) * 32u;
    device const float * rel_h = rel_table + head * 1024u;

    const uint t_start = (p.is_swa && p.pos >= 1024u) ? (p.pos - 1023u) : 0u;
    float m_sg = -1.0e30f;
    float l_sg = 0.0f;
    float4 acc_sg = float4(0.0f);

    for (uint t = t_start + sg; t <= p.pos; t += 4u) {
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
        const uint dist = p.pos - t;
        const float bias = (dist < 1024u) ? rel_h[dist] : 0.0f;
        const float logit = qk + bias - sink_h;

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
        const float4 g_val = gate[head * 32u + lane];
        const float4 g_sig = 1.0f / (1.0f + exp(-g_val));
        out[head * 32u + lane] = (total_acc / total_l) * g_sig;
    }
}

kernel void inkling_attn_decode_turbo(
    constant AttnDecodeParams & p [[buffer(0)]],
    device const float4 * q [[buffer(1)]],
    device const block_q8_0 * k_cache_q8 [[buffer(2)]],
    device const uchar * v_cache_t3 [[buffer(3)]],
    device const half * v_scales_t3 [[buffer(4)]],
    device const float * rel_table [[buffer(5)]],
    device const float * sinks [[buffer(6)]],
    device const float4 * gate [[buffer(7)]],
    device float4 * out [[buffer(8)]],
    device const uint * page_table [[buffer(9)]],
    uint head [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    threadgroup float s_c[8];
    load_turbo3_centroids(s_c, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint kv_head = head / 3u;
    const float4 q_val = q[head * 32u + lane] * p.scale;
    const float sink_h = sinks[head];
    device const float * rel_h = rel_table + head * 1024u;

    float m_sg = -1.0e30f;
    float l_sg = 0.0f;
    float4 acc_sg = float4(0.0f);

    for (uint t = sg; t <= p.pos; t += 4u) {
        const ulong row_idx = paged_kv_row(page_table, p.global_idx, kv_head, t);
        const float4 k_val = decode_k_q8(k_cache_q8 + row_idx * 4ul, lane);
        const float qk = simd_sum(dot(q_val, k_val));
        const uint dist = p.pos - t;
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
        const float4 g_val = gate[head * 32u + lane];
        const float4 g_sig = 1.0f / (1.0f + exp(-g_val));
        out[head * 32u + lane] = v_recon * g_sig;
    }
}

kernel void inkling_attn_split_f16(
    constant AttnSplitParams & p [[buffer(0)]],
    device const float4 * q [[buffer(1)]],
    device const half4 * k_cache [[buffer(2)]],
    device const half4 * v_cache [[buffer(3)]],
    device const float * rel_table [[buffer(4)]],
    device const float * sinks [[buffer(5)]],
    device float * split_m [[buffer(6)]],
    device float * split_l [[buffer(7)]],
    device float4 * split_acc [[buffer(8)]],
    device const uint * page_table [[buffer(9)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    const uint head = tgp.x;
    const uint sp = tgp.y;
    const uint t_start = (p.is_swa && p.pos >= 1024u) ? (p.pos - 1023u) : 0u;
    const uint n_tok = (p.pos + 1u) - t_start;
    const uint chunk = (n_tok + p.n_splits - 1u) / p.n_splits;
    const uint t0 = t_start + sp * chunk;
    const uint t1 = min(p.pos + 1u, t0 + chunk);

    const uint kv_head = head / 3u;
    const float4 q_val = q[head * 32u + lane] * p.scale;
    const float sink_h = sinks[head];
    device const half4 * k_head = k_cache + (kv_head * p.capacity) * 32u;
    device const half4 * v_head = v_cache + (kv_head * p.capacity) * 32u;
    device const float * rel_h = rel_table + head * 1024u;

    float m_sg = -1.0e30f;
    float l_sg = 0.0f;
    float4 acc_sg = float4(0.0f);

    for (uint t = t0 + sg; t < t1; t += 4u) {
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
        const uint dist = p.pos - t;
        const float bias = (dist < 1024u) ? rel_h[dist] : 0.0f;
        const float logit = qk + bias - sink_h;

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
        bool any = false;
        for (uint s = 0; s < 4; ++s) {
            if (s_l[s] > 0.0f) {
                m = any ? max(m, s_m[s]) : s_m[s];
                any = true;
            }
        }
        float total_l = 0.0f;
        float4 total_acc = float4(0.0f);
        if (any) {
            for (uint s = 0; s < 4; ++s) {
                if (s_l[s] > 0.0f) {
                    const float c = exp(s_m[s] - m);
                    total_l += s_l[s] * c;
                    total_acc = fma(s_acc[s][lane], float4(c), total_acc);
                }
            }
        }
        const uint slot = head * 16u + sp;
        if (lane == 0) {
            split_m[slot] = m;
            split_l[slot] = total_l;
        }
        split_acc[slot * 32u + lane] = total_acc;
    }
}

kernel void inkling_attn_split_turbo(
    constant AttnSplitParams & p [[buffer(0)]],
    device const float4 * q [[buffer(1)]],
    device const block_q8_0 * k_cache_q8 [[buffer(2)]],
    device const uchar * v_cache_t3 [[buffer(3)]],
    device const half * v_scales_t3 [[buffer(4)]],
    device const float * rel_table [[buffer(5)]],
    device const float * sinks [[buffer(6)]],
    device float * split_m [[buffer(7)]],
    device float * split_l [[buffer(8)]],
    device float4 * split_acc [[buffer(9)]],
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
    const uint sp = tgp.y;
    const uint n_tok = p.pos + 1u;
    const uint chunk = (n_tok + p.n_splits - 1u) / p.n_splits;
    const uint t0 = sp * chunk;
    const uint t1 = min(n_tok, t0 + chunk);

    const uint kv_head = head / 3u;
    const float4 q_val = q[head * 32u + lane] * p.scale;
    const float sink_h = sinks[head];
    device const float * rel_h = rel_table + head * 1024u;

    float m_sg = -1.0e30f;
    float l_sg = 0.0f;
    float4 acc_sg = float4(0.0f);

    for (uint t = t0 + sg; t < t1; t += 4u) {
        const ulong row_idx = paged_kv_row(page_table, p.global_idx, kv_head, t);
        const float4 k_val = decode_k_q8(k_cache_q8 + row_idx * 4ul, lane);
        const float qk = simd_sum(dot(q_val, k_val));
        const uint dist = p.pos - t;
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
        bool any = false;
        for (uint s = 0; s < 4; ++s) {
            if (s_l[s] > 0.0f) {
                m = any ? max(m, s_m[s]) : s_m[s];
                any = true;
            }
        }
        float total_l = 0.0f;
        float4 total_acc = float4(0.0f);
        if (any) {
            for (uint s = 0; s < 4; ++s) {
                if (s_l[s] > 0.0f) {
                    const float c = exp(s_m[s] - m);
                    total_l += s_l[s] * c;
                    total_acc = fma(s_acc[s][lane], float4(c), total_acc);
                }
            }
        }
        const uint slot = head * 16u + sp;
        if (lane == 0) {
            split_m[slot] = m;
            split_l[slot] = total_l;
        }
        split_acc[slot * 32u + lane] = total_acc;
    }
}

kernel void inkling_attn_split_merge(
    constant AttnMergeParams & p [[buffer(0)]],
    device const float * split_m [[buffer(1)]],
    device const float * split_l [[buffer(2)]],
    device const float4 * split_acc [[buffer(3)]],
    device const float4 * gate [[buffer(4)]],
    device float4 * out [[buffer(5)]],
    uint head [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    float m = 0.0f;
    for (uint sp = 0; sp < p.n_splits; ++sp) {
        const uint slot = head * 16u + sp;
        if (split_l[slot] > 0.0f) {
            m = max(m, split_m[slot]);
        }
    }
    float total_l = exp(-m);
    float4 total_acc = float4(0.0f);
    for (uint sp = 0; sp < p.n_splits; ++sp) {
        const uint slot = head * 16u + sp;
        const float ls = split_l[slot];
        if (ls > 0.0f) {
            const float c = exp(split_m[slot] - m);
            total_l += ls * c;
            total_acc = fma(split_acc[slot * 32u + lane], float4(c), total_acc);
        }
    }
    float4 res = total_acc / total_l;
    if (p.apply_inv_wht) {
        res = wht128_simd(res, lane) * turbo_sign4(lane);
    }
    const float4 g_val = gate[head * 32u + lane];
    const float4 g_sig = 1.0f / (1.0f + exp(-g_val));
    out[head * 32u + lane] = res * g_sig;
}

kernel void post_attn_conv_stage1_f32(
    constant PostAttnMixParams & p [[buffer(0)]],
    device const float4 * cur [[buffer(1)]],
    device const float4 * wo_out [[buffer(2)]],
    device const float4 * conv_w [[buffer(3)]],
    device float * conv_state [[buffer(4)]],
    device float4 * blocks [[buffer(5)]],
    device float4 * ffn_inp [[buffer(6)]],
    device const float4 * ffn_res_query [[buffer(7)]],
    device float * partials [[buffer(8)]],
    uint tgp [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    const uint d4 = p.d >> 2;
    const uint i = tgp * 32u + lane;
    const uint n_blocks = p.n_blocks_before + p.push_block;

    const float4 wv = wo_out[i];
    float4 post;
    const uint c0 = i << 2;
    #pragma clang loop unroll(full)
    for (uint j = 0; j < 4; ++j) {
        const uint c = c0 + j;
        device float * st = conv_state + c * 3u;
        const float4 sample = float4(st[0], st[1], st[2], wv[j]);
        st[0] = sample.y;
        st[1] = sample.z;
        st[2] = sample.w;
        post[j] = (wv[j] + dot(sample, conv_w[c])) * p.inv_sqrt_scale;
    }
    const float4 prev = cur[i];
    float4 fi;
    if (p.push_block) {
        blocks[p.n_blocks_before * d4 + i] = prev;
        fi = post;
    } else {
        fi = prev + post;
    }
    ffn_inp[i] = fi;

    const float4 qv = ffn_res_query[i];
    device float * dst = partials + tgp * 25u;
    for (uint s = 0; s < n_blocks; ++s) {
        const float4 bv = (p.push_block && s == p.n_blocks_before) ? prev : blocks[s * d4 + i];
        const float sq = simd_sum(dot(bv, bv));
        const float qd = simd_sum(dot(bv, qv));
        if (lane == 0) {
            dst[s] = sq;
            dst[5u + s] = qd;
        }
    }
    const float fsq = simd_sum(dot(fi, fi));
    const float fqd = simd_sum(dot(fi, qv));
    if (lane == 0) {
        dst[n_blocks] = fsq;
        dst[5u + n_blocks] = fqd;
    }
}

kernel void gemv_f32_router(
    constant GemvParams & p [[buffer(0)]],
    device const float4 * weights [[buffer(1)]],
    device const float4 * x [[buffer(2)]],
    device float * out [[buffer(3)]],
    uint tgp [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    const uint row = tgp * 2u + sg;
    if (row >= p.n) {
        return;
    }
    const uint k4 = p.k >> 2;
    device const float4 * w = weights + row * k4;
    float sum = 0.0f;
    for (uint i = lane; i < k4; i += 32u) {
        sum += dot(w[i], x[i]);
    }
    sum = simd_sum(sum);
    if (lane == 0) {
        out[row] = sum;
    }
}

kernel void moe_topk8_select(
    constant uint & n_experts [[buffer(0)]],
    constant float & weight_scale [[buffer(1)]],
    device const float * logits [[buffer(2)]],
    device const float * bias [[buffer(3)]],
    device uint * out_ids [[buffer(4)]],
    device float * out_weights [[buffer(5)]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    float probs[4];
    float scores[4];
    uint eids[4];
    bool used[4];
    #pragma clang loop unroll(full)
    for (uint j = 0; j < 4; ++j) {
        const uint e = lane + j * 32u;
        eids[j] = e;
        if (e < n_experts) {
            const float pr = 1.0f / (1.0f + exp(-logits[e]));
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
            out_ids[k] = sel_ids[k];
            out_weights[k] = sel_probs[k] * scale;
        }
    }
}

kernel void moe_reduce_conv4_add_f32(
    constant uint & n [[buffer(0)]],
    constant float & inv_sqrt_scale [[buffer(1)]],
    device const float * partial [[buffer(2)]],
    device const float * expert_weights [[buffer(3)]],
    device const float4 * conv_w [[buffer(4)]],
    device float * conv_state [[buffer(5)]],
    device const float * ffn_inp [[buffer(6)]],
    device float * cur_out [[buffer(7)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= n) {
        return;
    }
    float moe_val = 0.0f;
    #pragma clang loop unroll(full)
    for (uint slot = 0; slot < 8; ++slot) {
        moe_val = fma(expert_weights[slot], partial[slot * n + gid], moe_val);
    }
    device float * st = conv_state + gid * 3u;
    const float4 sample = float4(st[0], st[1], st[2], moe_val);
    st[0] = sample.y;
    st[1] = sample.z;
    st[2] = sample.w;
    const float ffn_out = (moe_val + dot(sample, conv_w[gid])) * inv_sqrt_scale;
    cur_out[gid] = ffn_inp[gid] + ffn_out;
}

kernel void vec_copy_f32(
    constant uint & n4 [[buffer(0)]],
    device const float4 * src [[buffer(1)]],
    device float4 * dst [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < n4) {
        dst[gid] = src[gid];
    }
}

kernel void pass_reset_copy_f32(
    constant uint & n4 [[buffer(0)]],
    device const float4 * block2 [[buffer(1)]],
    device float4 * cur [[buffer(2)]],
    device const float4 * prelude [[buffer(3)]],
    device float4 * bank_block [[buffer(4)]],
    device float4 * bank_out [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < n4) {
        bank_block[gid] = block2[gid];
        bank_out[gid] = cur[gid];
        cur[gid] = prelude[gid];
    }
}

kernel void softcap_argmax_stage1(
    constant uint & n [[buffer(0)]],
    constant float & cap [[buffer(1)]],
    device float * logits [[buffer(2)]],
    device float * partial_val [[buffer(3)]],
    device uint * partial_idx [[buffer(4)]],
    uint tgp [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    const uint idx = tgp * 256u + tid;
    float v = -1.0e30f;
    uint best_i = 0xFFFFFFFFu;
    if (idx < n) {
        v = cap * precise::tanh(logits[idx] / cap);
        logits[idx] = v;
        best_i = idx;
    }
    const float sg_max = simd_max(v);
    const uint sg_idx = simd_min((v == sg_max) ? best_i : 0xFFFFFFFFu);

    threadgroup float s_v[8];
    threadgroup uint s_i[8];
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
        partial_val[tgp] = m;
        partial_idx[tgp] = mi;
    }
}

kernel void softcap_argmax_stage2(
    constant uint & n_partials [[buffer(0)]],
    device const float * partial_val [[buffer(1)]],
    device const uint * partial_idx [[buffer(2)]],
    device uint * out_token [[buffer(3)]],
    device float * out_max_logit [[buffer(4)]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    float v = -1.0e30f;
    uint best_i = 0xFFFFFFFFu;
    for (uint i = tid; i < n_partials; i += 256u) {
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
        out_token[0] = mi;
        out_max_logit[0] = m;
    }
}

kernel void softcap_argmax_stage1_batch(
    constant uint & n [[buffer(0)]],
    constant uint & n_partials [[buffer(1)]],
    constant float & cap [[buffer(2)]],
    device float * logits [[buffer(3)]],
    device float * partial_val [[buffer(4)]],
    device uint * partial_idx [[buffer(5)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    const uint tok = tgp.y;
    const uint idx = tgp.x * 256u + tid;
    float v = -1.0e30f;
    uint best_i = 0xFFFFFFFFu;
    if (idx < n) {
        const uint off = tok * n + idx;
        v = cap * precise::tanh(logits[off] / cap);
        logits[off] = v;
        best_i = idx;
    }
    const float sg_max = simd_max(v);
    const uint sg_idx = simd_min((v == sg_max) ? best_i : 0xFFFFFFFFu);

    threadgroup float s_v[8];
    threadgroup uint s_i[8];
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
        const uint dst = tok * n_partials + tgp.x;
        partial_val[dst] = m;
        partial_idx[dst] = mi;
    }
}

kernel void softcap_argmax_stage2_batch(
    constant uint & n_partials [[buffer(0)]],
    device const float * partial_val [[buffer(1)]],
    device const uint * partial_idx [[buffer(2)]],
    device uint * out_tokens [[buffer(3)]],
    device float * out_max_logits [[buffer(4)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    const uint tok = tgp.y;
    const uint base = tok * n_partials;
    float v = -1.0e30f;
    uint best_i = 0xFFFFFFFFu;
    for (uint i = tid; i < n_partials; i += 256u) {
        const float pv = partial_val[base + i];
        const uint pi = partial_idx[base + i];
        if (pv > v || (pv == v && pi < best_i)) {
            v = pv;
            best_i = pi;
        }
    }
    const float sg_max = simd_max(v);
    const uint sg_idx = simd_min((v == sg_max) ? best_i : 0xFFFFFFFFu);

    threadgroup float s_v[8];
    threadgroup uint s_i[8];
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
        out_tokens[tok] = mi;
        out_max_logits[tok] = m;
    }
}
