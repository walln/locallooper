#include <metal_stdlib>
using namespace metal;

constant float KVALUES_IQ4NL[16] = {
    -127.0f, -104.0f, -83.0f, -65.0f, -49.0f, -35.0f, -22.0f, -10.0f,
       1.0f,   13.0f,  25.0f,  38.0f,  53.0f,  69.0f,  89.0f, 113.0f
};

constant ulong IQ2XXS_GRID[256] = {
    0x0808080808080808UL, 0x080808080808082bUL, 0x0808080808081919UL, 0x0808080808082b08UL,
    0x0808080808082b2bUL, 0x0808080808190819UL, 0x0808080808191908UL, 0x08080808082b0808UL,
    0x08080808082b082bUL, 0x08080808082b2b08UL, 0x08080808082b2b2bUL, 0x0808080819080819UL,
    0x0808080819081908UL, 0x0808080819190808UL, 0x0808080819192b08UL, 0x08080808192b0819UL,
    0x08080808192b1908UL, 0x080808082b080808UL, 0x080808082b08082bUL, 0x080808082b082b2bUL,
    0x080808082b2b082bUL, 0x0808081908080819UL, 0x0808081908081908UL, 0x0808081908190808UL,
    0x0808081908191919UL, 0x0808081919080808UL, 0x080808192b081908UL, 0x080808192b192b08UL,
    0x0808082b08080808UL, 0x0808082b0808082bUL, 0x0808082b082b082bUL, 0x0808082b2b08082bUL,
    0x0808190808080819UL, 0x0808190808081908UL, 0x0808190808190808UL, 0x08081908082b0819UL,
    0x08081908082b1908UL, 0x0808190819080808UL, 0x080819081908082bUL, 0x0808190819082b08UL,
    0x08081908192b0808UL, 0x080819082b080819UL, 0x080819082b081908UL, 0x080819082b190808UL,
    0x080819082b2b1908UL, 0x0808191908080808UL, 0x080819190808082bUL, 0x0808191908082b08UL,
    0x08081919082b0808UL, 0x080819191908192bUL, 0x08081919192b2b19UL, 0x080819192b080808UL,
    0x080819192b190819UL, 0x0808192b08082b19UL, 0x0808192b08190808UL, 0x0808192b19080808UL,
    0x0808192b2b081908UL, 0x0808192b2b2b1908UL, 0x08082b0808080808UL, 0x08082b0808081919UL,
    0x08082b0808082b08UL, 0x08082b0808191908UL, 0x08082b08082b2b08UL, 0x08082b0819080819UL,
    0x08082b0819081908UL, 0x08082b0819190808UL, 0x08082b081919082bUL, 0x08082b082b082b08UL,
    0x08082b1908081908UL, 0x08082b1919080808UL, 0x08082b2b0808082bUL, 0x08082b2b08191908UL,
    0x0819080808080819UL, 0x0819080808081908UL, 0x0819080808190808UL, 0x08190808082b0819UL,
    0x0819080819080808UL, 0x08190808192b0808UL, 0x081908082b081908UL, 0x081908082b190808UL,
    0x081908082b191919UL, 0x0819081908080808UL, 0x0819081908082b08UL, 0x08190819082b0808UL,
    0x0819081919190808UL, 0x0819081919192b2bUL, 0x081908192b080808UL, 0x0819082b082b1908UL,
    0x0819082b19081919UL, 0x0819190808080808UL, 0x0819190808082b08UL, 0x08191908082b0808UL,
    0x08191908082b1919UL, 0x0819190819082b19UL, 0x081919082b080808UL, 0x0819191908192b08UL,
    0x08191919192b082bUL, 0x0819192b08080808UL, 0x0819192b0819192bUL, 0x08192b0808080819UL,
    0x08192b0808081908UL, 0x08192b0808190808UL, 0x08192b0819080808UL, 0x08192b082b080819UL,
    0x08192b1908080808UL, 0x08192b1908081919UL, 0x08192b192b2b0808UL, 0x08192b2b19190819UL,
    0x082b080808080808UL, 0x082b08080808082bUL, 0x082b080808082b2bUL, 0x082b080819081908UL,
    0x082b0808192b0819UL, 0x082b08082b080808UL, 0x082b08082b08082bUL, 0x082b0819082b2b19UL,
    0x082b081919082b08UL, 0x082b082b08080808UL, 0x082b082b0808082bUL, 0x082b190808080819UL,
    0x082b190808081908UL, 0x082b190808190808UL, 0x082b190819080808UL, 0x082b19081919192bUL,
    0x082b191908080808UL, 0x082b191919080819UL, 0x082b1919192b1908UL, 0x082b192b2b190808UL,
    0x082b2b0808082b08UL, 0x082b2b08082b0808UL, 0x082b2b082b191908UL, 0x082b2b2b19081908UL,
    0x1908080808080819UL, 0x1908080808081908UL, 0x1908080808190808UL, 0x1908080808192b08UL,
    0x19080808082b0819UL, 0x19080808082b1908UL, 0x1908080819080808UL, 0x1908080819082b08UL,
    0x190808081919192bUL, 0x19080808192b0808UL, 0x190808082b080819UL, 0x190808082b081908UL,
    0x190808082b190808UL, 0x1908081908080808UL, 0x19080819082b0808UL, 0x19080819192b0819UL,
    0x190808192b080808UL, 0x190808192b081919UL, 0x1908082b08080819UL, 0x1908082b08190808UL,
    0x1908082b19082b08UL, 0x1908082b1919192bUL, 0x1908082b192b2b08UL, 0x1908190808080808UL,
    0x1908190808082b08UL, 0x19081908082b0808UL, 0x190819082b080808UL, 0x190819082b192b19UL,
    0x190819190819082bUL, 0x19081919082b1908UL, 0x1908192b08080808UL, 0x19082b0808080819UL,
    0x19082b0808081908UL, 0x19082b0808190808UL, 0x19082b0819080808UL, 0x19082b0819081919UL,
    0x19082b1908080808UL, 0x19082b1919192b08UL, 0x19082b19192b0819UL, 0x19082b192b08082bUL,
    0x19082b2b19081919UL, 0x19082b2b2b190808UL, 0x1919080808080808UL, 0x1919080808082b08UL,
    0x1919080808190819UL, 0x1919080808192b19UL, 0x19190808082b0808UL, 0x191908082b080808UL,
    0x191908082b082b08UL, 0x1919081908081908UL, 0x191908191908082bUL, 0x191908192b2b1908UL,
    0x1919082b2b190819UL, 0x191919082b190808UL, 0x191919082b19082bUL, 0x1919191908082b2bUL,
    0x1919192b08080819UL, 0x1919192b19191908UL, 0x19192b0808080808UL, 0x19192b0808190819UL,
    0x19192b0808192b19UL, 0x19192b08192b1908UL, 0x19192b1919080808UL, 0x19192b2b08082b08UL,
    0x192b080808081908UL, 0x192b080808190808UL, 0x192b080819080808UL, 0x192b0808192b2b08UL,
    0x192b081908080808UL, 0x192b081919191919UL, 0x192b082b08192b08UL, 0x192b082b192b0808UL,
    0x192b190808080808UL, 0x192b190808081919UL, 0x192b191908190808UL, 0x192b19190819082bUL,
    0x192b19192b081908UL, 0x192b2b081908082bUL, 0x2b08080808080808UL, 0x2b0808080808082bUL,
    0x2b08080808082b2bUL, 0x2b08080819080819UL, 0x2b0808082b08082bUL, 0x2b08081908081908UL,
    0x2b08081908192b08UL, 0x2b08081919080808UL, 0x2b08082b08190819UL, 0x2b08190808080819UL,
    0x2b08190808081908UL, 0x2b08190808190808UL, 0x2b08190808191919UL, 0x2b08190819080808UL,
    0x2b081908192b0808UL, 0x2b08191908080808UL, 0x2b0819191908192bUL, 0x2b0819192b191908UL,
    0x2b08192b08082b19UL, 0x2b08192b19080808UL, 0x2b08192b192b0808UL, 0x2b082b080808082bUL,
    0x2b082b1908081908UL, 0x2b082b2b08190819UL, 0x2b19080808081908UL, 0x2b19080808190808UL,
    0x2b190808082b1908UL, 0x2b19080819080808UL, 0x2b1908082b2b0819UL, 0x2b1908190819192bUL,
    0x2b1908192b080808UL, 0x2b19082b19081919UL, 0x2b19190808080808UL, 0x2b191908082b082bUL,
    0x2b19190819081908UL, 0x2b19191919190819UL, 0x2b192b082b080819UL, 0x2b192b19082b0808UL,
    0x2b2b08080808082bUL, 0x2b2b080819190808UL, 0x2b2b08082b081919UL, 0x2b2b081908082b19UL,
    0x2b2b082b08080808UL, 0x2b2b190808192b08UL, 0x2b2b2b0819190808UL, 0x2b2b2b1908081908UL
};

struct block_q8_0 {
    half d;
    int8_t qs[32];
};

struct block_q2_0 {
    half d;
    uchar qs[16];
};

struct block_iq4_nl {
    half d;
    uchar qs[16];
};

struct block_iq2_xxs {
    half d;
    ushort qs[32];
};

struct block_q6_K {
    uchar ql[128];
    uchar qh[64];
    int8_t scales[16];
    half d;
};

struct block_q4_K {
    half d;
    half dmin;
    uchar scales[12];
    uchar qs[128];
};

struct GemvParams {
    uint k;
    uint n;
};

struct QgrsParams {
    uint k;
    uint n_q;
    uint n_g;
    uint n_r;
    uint n_s;
};

struct AttnProjParams {
    uint k;
    uint has_dyn;
    uint in_k_off4;
    uint in_v_off4;
};

struct MoeParams {
    uint k;
    uint n;
    uint expert_stride_bytes;
};

inline float reduce_team8(float v) {
    v += simd_shuffle_down(v, 4);
    v += simd_shuffle_down(v, 2);
    v += simd_shuffle_down(v, 1);
    return v;
}

inline float dot_q8_0_block(device const block_q8_0 * blk, const float4 xv[8]) {
    const float d = float(blk->d);
    device const char2 * q2 = (device const char2 *)blk->qs;
    float acc = 0.0f;
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 8; ++i) {
        char2 a = q2[2 * i];
        char2 b = q2[2 * i + 1];
        float4 w = float4(float(a.x), float(a.y), float(b.x), float(b.y));
        acc += dot(w, xv[i]);
    }
    return d * acc;
}

kernel void gemv_q8_0(
    constant GemvParams & p [[buffer(0)]],
    device const block_q8_0 * weights [[buffer(1)]],
    device const float4 * x [[buffer(2)]],
    device float * out [[buffer(3)]],
    uint tgp [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    const uint team = lane >> 3;
    const uint sub = lane & 7;
    const uint row0 = (tgp * 8 + sg * 4 + team) * 2;
    if (row0 >= p.n) {
        return;
    }
    const uint nb = p.k >> 5;
    const bool has_r1 = (row0 + 1) < p.n;
    device const block_q8_0 * w0 = weights + row0 * nb;
    device const block_q8_0 * w1 = has_r1 ? (w0 + nb) : w0;

    float sum0 = 0.0f;
    float sum1 = 0.0f;
    for (uint b = sub; b < nb; b += 8) {
        float4 xv[8];
        device const float4 * xp = x + (b << 3);
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 8; ++i) {
            xv[i] = xp[i];
        }
        sum0 += dot_q8_0_block(w0 + b, xv);
        if (has_r1) {
            sum1 += dot_q8_0_block(w1 + b, xv);
        }
    }
    sum0 = reduce_team8(sum0);
    sum1 = reduce_team8(sum1);
    if (sub == 0) {
        out[row0] = sum0;
        if (has_r1) {
            out[row0 + 1] = sum1;
        }
    }
}

kernel void gemv_q8_0_qgrs(
    constant QgrsParams & p [[buffer(0)]],
    device const block_q8_0 * wq [[buffer(1)]],
    device const block_q8_0 * wg [[buffer(2)]],
    device const block_q8_0 * wr [[buffer(3)]],
    device const block_q8_0 * ws [[buffer(4)]],
    device const float4 * x [[buffer(5)]],
    device float * out_q [[buffer(6)]],
    device float * out_g [[buffer(7)]],
    device float * out_r [[buffer(8)]],
    device float * out_s [[buffer(9)]],
    uint tgp [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    const uint total = p.n_q + p.n_g + p.n_r + p.n_s;
    const uint team = lane >> 3;
    const uint sub = lane & 7;
    const uint row0 = (tgp * 8 + sg * 4 + team) * 2;
    if (row0 >= total) {
        return;
    }
    const uint nb = p.k >> 5;
    device const block_q8_0 * base;
    device float * dst;
    uint local_row;
    uint limit;
    if (row0 < p.n_q) {
        base = wq; dst = out_q; local_row = row0; limit = p.n_q;
    } else if (row0 < p.n_q + p.n_g) {
        base = wg; dst = out_g; local_row = row0 - p.n_q; limit = p.n_g;
    } else if (row0 < p.n_q + p.n_g + p.n_r) {
        base = wr; dst = out_r; local_row = row0 - p.n_q - p.n_g; limit = p.n_r;
    } else {
        base = ws; dst = out_s; local_row = row0 - p.n_q - p.n_g - p.n_r; limit = p.n_s;
    }

    const bool has_r1 = (local_row + 1) < limit;
    device const block_q8_0 * w0 = base + local_row * nb;
    device const block_q8_0 * w1 = has_r1 ? (w0 + nb) : w0;

    float sum0 = 0.0f;
    float sum1 = 0.0f;
    for (uint b = sub; b < nb; b += 8) {
        float4 xv[8];
        device const float4 * xp = x + (b << 3);
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 8; ++i) {
            xv[i] = xp[i];
        }
        sum0 += dot_q8_0_block(w0 + b, xv);
        if (has_r1) {
            sum1 += dot_q8_0_block(w1 + b, xv);
        }
    }
    sum0 = reduce_team8(sum0);
    sum1 = reduce_team8(sum1);
    if (sub == 0) {
        dst[local_row] = sum0;
        if (has_r1) {
            dst[local_row + 1] = sum1;
        }
    }
}

kernel void gemv_q8_0_attn_proj(
    constant AttnProjParams & p [[buffer(0)]],
    device const block_q8_0 * wq [[buffer(1)]],
    device const block_q8_0 * wg [[buffer(2)]],
    device const block_q8_0 * wr [[buffer(3)]],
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
    const uint total = p.has_dyn ? 8664u : 8600u;
    const uint team = lane >> 3;
    const uint sub = lane & 7;
    const uint row0 = (tgp * 8 + sg * 4 + team) * 2;
    if (row0 >= total) {
        return;
    }
    const uint nb = p.k >> 5;
    device const block_q8_0 * base;
    device const float4 * x;
    device float * dst;
    uint local_row;
    if (row0 < 3072u) {
        base = wq; x = x_base; dst = out_q; local_row = row0;
    } else if (row0 < 6144u) {
        base = wg; x = x_base; dst = out_g; local_row = row0 - 3072u;
    } else if (row0 < 6528u) {
        base = wr; x = x_base; dst = out_r; local_row = row0 - 6144u;
    } else if (row0 < 6552u) {
        base = ws; x = x_base; dst = out_s; local_row = row0 - 6528u;
    } else if (row0 < 7576u) {
        base = wk; x = x_base + p.in_k_off4; dst = out_k; local_row = row0 - 6552u;
    } else if (row0 < 8600u) {
        base = wv; x = x_base + p.in_v_off4; dst = out_v; local_row = row0 - 7576u;
    } else if (row0 < 8632u) {
        base = wk_dyn; x = x_base + p.in_k_off4; dst = out_kdyn; local_row = row0 - 8600u;
    } else {
        base = wv_dyn; x = x_base + p.in_v_off4; dst = out_vdyn; local_row = row0 - 8632u;
    }

    device const block_q8_0 * w0 = base + local_row * nb;
    device const block_q8_0 * w1 = w0 + nb;

    float sum0 = 0.0f;
    float sum1 = 0.0f;
    for (uint b = sub; b < nb; b += 8) {
        float4 xv[8];
        device const float4 * xp = x + (b << 3);
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 8; ++i) {
            xv[i] = xp[i];
        }
        sum0 += dot_q8_0_block(w0 + b, xv);
        sum1 += dot_q8_0_block(w1 + b, xv);
    }
    sum0 = reduce_team8(sum0);
    sum1 = reduce_team8(sum1);
    if (sub == 0) {
        dst[local_row] = sum0;
        dst[local_row + 1] = sum1;
    }
}

inline float dot_iq2_xxs_sub32(
    device const block_iq2_xxs * blk,
    uint sub,
    threadgroup const ulong * s_grid,
    const float4 xv[8]
) {
    const float d = float(blk->d);
    device const ushort * q2 = blk->qs + (sub << 2);
    const uint aux_g = uint(q2[0]) | (uint(q2[1]) << 16);
    const uint aux_s = uint(q2[2]) | (uint(q2[3]) << 16);
    const float dl = d * (0.5f + float(aux_s >> 28));

    float sum = 0.0f;
    #pragma clang loop unroll(full)
    for (uint l = 0; l < 4; ++l) {
        const ulong g64 = s_grid[(aux_g >> (8 * l)) & 0xFFu];
        const uint s7 = (aux_s >> (7 * l)) & 0x7Fu;
        const uint signs = s7 | ((popcount(s7) & 1u) << 7);

        const uint lo = uint(g64);
        const uint hi = uint(g64 >> 32);
        float4 w0 = float4(
            float(lo & 0xFFu),
            float((lo >> 8) & 0xFFu),
            float((lo >> 16) & 0xFFu),
            float((lo >> 24) & 0xFFu)
        );
        float4 w1 = float4(
            float(hi & 0xFFu),
            float((hi >> 8) & 0xFFu),
            float((hi >> 16) & 0xFFu),
            float((hi >> 24) & 0xFFu)
        );
        bool4 neg0 = bool4((signs & 1u) != 0, (signs & 2u) != 0, (signs & 4u) != 0, (signs & 8u) != 0);
        bool4 neg1 = bool4((signs & 16u) != 0, (signs & 32u) != 0, (signs & 64u) != 0, (signs & 128u) != 0);
        sum += dot(select(w0, -w0, neg0), xv[2 * l]);
        sum += dot(select(w1, -w1, neg1), xv[2 * l + 1]);
    }
    return dl * sum;
}

kernel void gemv_iq2_xxs(
    constant GemvParams & p [[buffer(0)]],
    device const block_iq2_xxs * weights [[buffer(1)]],
    device const float4 * x [[buffer(2)]],
    device float * out [[buffer(3)]],
    uint tgp [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    threadgroup ulong s_grid[256];
    for (uint i = tid; i < 256; i += 64) {
        s_grid[i] = IQ2XXS_GRID[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint team = lane >> 3;
    const uint sub = lane & 7;
    const uint row0 = (tgp * 8 + sg * 4 + team) * 2;
    if (row0 >= p.n) {
        return;
    }
    const uint nb = p.k >> 8;
    const bool has_r1 = (row0 + 1) < p.n;
    device const block_iq2_xxs * w0 = weights + row0 * nb;
    device const block_iq2_xxs * w1 = has_r1 ? (w0 + nb) : w0;

    float sum0 = 0.0f;
    float sum1 = 0.0f;
    for (uint ibl = 0; ibl < nb; ++ibl) {
        float4 xv[8];
        device const float4 * xp = x + ((ibl << 6) | (sub << 3));
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 8; ++i) {
            xv[i] = xp[i];
        }
        sum0 += dot_iq2_xxs_sub32(w0 + ibl, sub, s_grid, xv);
        if (has_r1) {
            sum1 += dot_iq2_xxs_sub32(w1 + ibl, sub, s_grid, xv);
        }
    }
    sum0 = reduce_team8(sum0) * 0.25f;
    sum1 = reduce_team8(sum1) * 0.25f;
    if (sub == 0) {
        out[row0] = sum0;
        if (has_r1) {
            out[row0 + 1] = sum1;
        }
    }
}

kernel void gemv_iq2_xxs_situ(
    constant GemvParams & p [[buffer(0)]],
    device const block_iq2_xxs * weights [[buffer(1)]],
    device const float4 * x [[buffer(2)]],
    device float * out [[buffer(3)]],
    uint tgp [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    threadgroup ulong s_grid[256];
    for (uint i = tid; i < 256; i += 64) {
        s_grid[i] = IQ2XXS_GRID[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint team = lane >> 3;
    const uint sub = lane & 7;
    const uint row = tgp * 8 + sg * 4 + team;
    if (row >= p.n) {
        return;
    }
    const uint nb = p.k >> 8;
    device const block_iq2_xxs * w_gate = weights + row * nb;
    device const block_iq2_xxs * w_up = weights + (row + p.n) * nb;

    float g_sum = 0.0f;
    float u_sum = 0.0f;
    for (uint ibl = 0; ibl < nb; ++ibl) {
        float4 xv[8];
        device const float4 * xp = x + ((ibl << 6) | (sub << 3));
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 8; ++i) {
            xv[i] = xp[i];
        }
        g_sum += dot_iq2_xxs_sub32(w_gate + ibl, sub, s_grid, xv);
        u_sum += dot_iq2_xxs_sub32(w_up + ibl, sub, s_grid, xv);
    }
    const float gate = reduce_team8(g_sum) * 0.25f;
    const float up = reduce_team8(u_sum) * 0.25f;
    if (sub == 0) {
        const float curved = 4.0f * precise::tanh(gate * 0.25f);
        const float sig = 1.0f / (1.0f + exp(-gate));
        const float up_c = 25.0f * precise::tanh(up * 0.04f);
        out[row] = (curved * sig) * up_c;
    }
}

inline float dot_q2_0_quarter(device const block_q2_0 * blk, uint part, const float4 xv[4]) {
    const float d = float(blk->d);
    device const uchar * qs = blk->qs + (part << 2);
    float acc = 0.0f;
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 4; ++i) {
        const uchar b = qs[i];
        float4 w = float4(
            float((b >> 0) & 3u) - 1.0f,
            float((b >> 2) & 3u) - 1.0f,
            float((b >> 4) & 3u) - 1.0f,
            float((b >> 6) & 3u) - 1.0f
        );
        acc += dot(w, xv[i]);
    }
    return d * acc;
}

kernel void gemv_q2_0(
    constant GemvParams & p [[buffer(0)]],
    device const block_q2_0 * weights [[buffer(1)]],
    device const float4 * x [[buffer(2)]],
    device float * out [[buffer(3)]],
    uint tgp [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    const uint team = lane >> 3;
    const uint sub = lane & 7;
    const uint row0 = (tgp * 8 + sg * 4 + team) * 2;
    if (row0 >= p.n) {
        return;
    }
    const uint nb = p.k >> 6;
    const uint nq = nb << 2;
    const bool has_r1 = (row0 + 1) < p.n;
    device const block_q2_0 * w0 = weights + row0 * nb;
    device const block_q2_0 * w1 = has_r1 ? (w0 + nb) : w0;

    float sum0 = 0.0f;
    float sum1 = 0.0f;
    for (uint g = sub; g < nq; g += 8) {
        const uint b = g >> 2;
        const uint part = g & 3;
        float4 xv[4];
        device const float4 * xp = x + (g << 2);
        xv[0] = xp[0];
        xv[1] = xp[1];
        xv[2] = xp[2];
        xv[3] = xp[3];
        sum0 += dot_q2_0_quarter(w0 + b, part, xv);
        if (has_r1) {
            sum1 += dot_q2_0_quarter(w1 + b, part, xv);
        }
    }
    sum0 = reduce_team8(sum0);
    sum1 = reduce_team8(sum1);
    if (sub == 0) {
        out[row0] = sum0;
        if (has_r1) {
            out[row0 + 1] = sum1;
        }
    }
}

inline float dot_iq4_nl_half(device const block_iq4_nl * blk, uint hi, const float4 xv[4]) {
    const float d = float(blk->d);
    const uint shift = hi << 2;
    device const ushort * q2 = (device const ushort *)blk->qs;
    float acc = 0.0f;
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 4; ++i) {
        const uint word = uint(q2[2 * i]) | (uint(q2[2 * i + 1]) << 16);
        const uint nib = (word >> shift) & 0x0F0F0F0Fu;
        float4 w = float4(
            KVALUES_IQ4NL[nib & 0xFu],
            KVALUES_IQ4NL[(nib >> 8) & 0xFu],
            KVALUES_IQ4NL[(nib >> 16) & 0xFu],
            KVALUES_IQ4NL[(nib >> 24) & 0xFu]
        );
        acc += dot(w, xv[i]);
    }
    return d * acc;
}

kernel void gemv_iq4_nl(
    constant GemvParams & p [[buffer(0)]],
    device const block_iq4_nl * weights [[buffer(1)]],
    device const float4 * x [[buffer(2)]],
    device float * out [[buffer(3)]],
    uint tgp [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    const uint team = lane >> 3;
    const uint sub = lane & 7;
    const uint row0 = (tgp * 8 + sg * 4 + team) * 2;
    if (row0 >= p.n) {
        return;
    }
    const uint nb = p.k >> 5;
    const uint nh = nb << 1;
    const bool has_r1 = (row0 + 1) < p.n;
    device const block_iq4_nl * w0 = weights + row0 * nb;
    device const block_iq4_nl * w1 = has_r1 ? (w0 + nb) : w0;

    float sum0 = 0.0f;
    float sum1 = 0.0f;
    for (uint g = sub; g < nh; g += 8) {
        const uint b = g >> 1;
        const uint hi = g & 1;
        float4 xv[4];
        device const float4 * xp = x + (g << 2);
        xv[0] = xp[0];
        xv[1] = xp[1];
        xv[2] = xp[2];
        xv[3] = xp[3];
        sum0 += dot_iq4_nl_half(w0 + b, hi, xv);
        if (has_r1) {
            sum1 += dot_iq4_nl_half(w1 + b, hi, xv);
        }
    }
    sum0 = reduce_team8(sum0);
    sum1 = reduce_team8(sum1);
    if (sub == 0) {
        out[row0] = sum0;
        if (has_r1) {
            out[row0 + 1] = sum1;
        }
    }
}

inline float dot_q6_k_half(
    device const block_q6_K * blk,
    uint half_idx,
    uint sub,
    const float4 x0,
    const float4 x1,
    const float4 x2,
    const float4 x3
) {
    const uint l = sub << 2;
    const uint is = l >> 4;
    device const uchar * ql = blk->ql + (half_idx << 6) + l;
    device const uchar * qh = blk->qh + (half_idx << 5) + l;
    device const int8_t * sc = blk->scales + (half_idx << 3) + is;

    const float s0 = float(sc[0]);
    const float s2 = float(sc[2]);
    const float s4 = float(sc[4]);
    const float s6 = float(sc[6]);

    float4 w0, w1, w2, w3;
    #pragma clang loop unroll(full)
    for (uint j = 0; j < 4; ++j) {
        const uchar a = ql[j];
        const uchar b = ql[j + 32];
        const uchar h = qh[j];
        w0[j] = float(int((a & 0xFu) | ((h & 3u) << 4)) - 32);
        w1[j] = float(int((b & 0xFu) | (((h >> 2) & 3u) << 4)) - 32);
        w2[j] = float(int((a >> 4) | (((h >> 4) & 3u) << 4)) - 32);
        w3[j] = float(int((b >> 4) | (((h >> 6) & 3u) << 4)) - 32);
    }
    return float(blk->d) * (s0 * dot(w0, x0) + s2 * dot(w1, x1) + s4 * dot(w2, x2) + s6 * dot(w3, x3));
}

kernel void gemv_q6_k(
    constant GemvParams & p [[buffer(0)]],
    device const block_q6_K * weights [[buffer(1)]],
    device const float4 * x [[buffer(2)]],
    device float * out [[buffer(3)]],
    uint tgp [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    const uint team = lane >> 3;
    const uint sub = lane & 7;
    const uint row0 = (tgp * 8 + sg * 4 + team) * 2;
    if (row0 >= p.n) {
        return;
    }
    const uint nb = p.k >> 8;
    const bool has_r1 = (row0 + 1) < p.n;
    device const block_q6_K * w0 = weights + row0 * nb;
    device const block_q6_K * w1 = has_r1 ? (w0 + nb) : w0;

    float sum0 = 0.0f;
    float sum1 = 0.0f;
    for (uint ibl = 0; ibl < nb; ++ibl) {
        #pragma clang loop unroll(full)
        for (uint half_idx = 0; half_idx < 2; ++half_idx) {
            const uint base4 = (ibl << 6) + (half_idx << 5) + sub;
            const float4 x0 = x[base4];
            const float4 x1 = x[base4 + 8];
            const float4 x2 = x[base4 + 16];
            const float4 x3 = x[base4 + 24];
            sum0 += dot_q6_k_half(w0 + ibl, half_idx, sub, x0, x1, x2, x3);
            if (has_r1) {
                sum1 += dot_q6_k_half(w1 + ibl, half_idx, sub, x0, x1, x2, x3);
            }
        }
    }
    sum0 = reduce_team8(sum0);
    sum1 = reduce_team8(sum1);
    if (sub == 0) {
        out[row0] = sum0;
        if (has_r1) {
            out[row0 + 1] = sum1;
        }
    }
}

inline uchar2 decode_k4_scale_min(uint idx, device const uchar * scales) {
    if (idx < 4) {
        return uchar2(scales[idx] & 63u, scales[idx + 4] & 63u);
    }
    return uchar2(
        (scales[idx + 4] & 0xFu) | ((scales[idx - 4] >> 6) << 4),
        (scales[idx + 4] >> 4) | ((scales[idx] >> 6) << 4)
    );
}

kernel void embed_q4_k(
    constant uint & k [[buffer(0)]],
    constant uint & token_id [[buffer(1)]],
    device const block_q4_K * table [[buffer(2)]],
    device float * out [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= k) {
        return;
    }
    const uint nb = k >> 8;
    const uint blk_idx = gid >> 8;
    const uint local = gid & 255u;
    const uint j = local >> 6;
    const uint in_chunk = local & 63u;
    const uint hi = in_chunk >> 5;
    const uint l = in_chunk & 31u;

    device const block_q4_K * blk = table + token_id * nb + blk_idx;
    const uchar2 sm = decode_k4_scale_min(2 * j + hi, blk->scales);
    const uchar byte = blk->qs[(j << 5) + l];
    const uchar q = hi ? (byte >> 4) : (byte & 0xFu);
    out[gid] = float(blk->d) * float(sm.x) * float(q) - float(blk->dmin) * float(sm.y);
}

inline float dot_iq2_xxs_sub32_xor(
    device const block_iq2_xxs * blk,
    uint sub,
    threadgroup const ushort4 * s_grid,
    const half4 hxv[8]
) {
    const float d = float(blk->d);
    device const ushort * q2 = blk->qs + (sub << 2);
    const uint aux_g = uint(q2[0]) | (uint(q2[1]) << 16);
    const uint aux_s = uint(q2[2]) | (uint(q2[3]) << 16);
    const float dl = d * (0.5f + float(aux_s >> 28));

    half4 acc = half4(0.0h);
    #pragma clang loop unroll(full)
    for (uint l = 0; l < 4; ++l) {
        const uint gi = ((aux_g >> (8 * l)) & 0xFFu) << 1;
        const uint s7 = (aux_s >> (7 * l)) & 0x7Fu;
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
        acc = fma(as_type<half4>(s_grid[gi] ^ m0), hxv[2 * l], acc);
        acc = fma(as_type<half4>(s_grid[gi + 1] ^ m1), hxv[2 * l + 1], acc);
    }
    return dl * (float(acc.x) + float(acc.y) + float(acc.z) + float(acc.w));
}

kernel void moe_iq2_xxs_situ_8exp(
    constant MoeParams & p [[buffer(0)]],
    device const uchar * weights_base [[buffer(1)]],
    device const uint * expert_ids [[buffer(2)]],
    device const float4 * x [[buffer(3)]],
    device float * out [[buffer(4)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    threadgroup ushort4 s_grid[512];
    for (uint i = tid; i < 256; i += 128) {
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

    const uint slot = tgp.y;
    const uint team = lane >> 3;
    const uint sub = lane & 7;
    const uint row0 = (tgp.x * 16 + sg * 4 + team) * 2;
    if (row0 >= p.n) {
        return;
    }
    const uint exp_id = expert_ids[slot];
    const uint nb = p.k >> 8;
    const bool has_r1 = (row0 + 1) < p.n;
    device const block_iq2_xxs * exp_w = (device const block_iq2_xxs *)(weights_base + ulong(exp_id) * ulong(p.expert_stride_bytes));
    device const block_iq2_xxs * wg0 = exp_w + row0 * nb;
    device const block_iq2_xxs * wg1 = has_r1 ? (wg0 + nb) : wg0;
    device const block_iq2_xxs * wu0 = exp_w + (row0 + p.n) * nb;
    device const block_iq2_xxs * wu1 = has_r1 ? (wu0 + nb) : wu0;

    float g0 = 0.0f, g1 = 0.0f, u0 = 0.0f, u1 = 0.0f;
    for (uint ibl = 0; ibl < nb; ++ibl) {
        half4 hxv[8];
        device const float4 * xp = x + ((ibl << 6) | (sub << 3));
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 8; ++i) {
            hxv[i] = half4(xp[i]);
        }
        g0 += dot_iq2_xxs_sub32_xor(wg0 + ibl, sub, s_grid, hxv);
        u0 += dot_iq2_xxs_sub32_xor(wu0 + ibl, sub, s_grid, hxv);
        if (has_r1) {
            g1 += dot_iq2_xxs_sub32_xor(wg1 + ibl, sub, s_grid, hxv);
            u1 += dot_iq2_xxs_sub32_xor(wu1 + ibl, sub, s_grid, hxv);
        }
    }
    g0 = reduce_team8(g0) * 4.0f;
    u0 = reduce_team8(u0) * 4.0f;
    g1 = reduce_team8(g1) * 4.0f;
    u1 = reduce_team8(u1) * 4.0f;
    if (sub == 0) {
        const float c0 = 4.0f * precise::tanh(g0 * 0.25f);
        const float s0 = 1.0f / (1.0f + exp(-g0));
        const float uc0 = 25.0f * precise::tanh(u0 * 0.04f);
        out[slot * p.n + row0] = (c0 * s0) * uc0;
        if (has_r1) {
            const float c1 = 4.0f * precise::tanh(g1 * 0.25f);
            const float s1 = 1.0f / (1.0f + exp(-g1));
            const float uc1 = 25.0f * precise::tanh(u1 * 0.04f);
            out[slot * p.n + row0 + 1] = (c1 * s1) * uc1;
        }
    }
}

kernel void moe_q2_0_down_8exp_split(
    constant MoeParams & p [[buffer(0)]],
    device const uchar * weights_base [[buffer(1)]],
    device const uint * expert_ids [[buffer(2)]],
    device const float4 * hidden [[buffer(3)]],
    device float * partial [[buffer(4)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    threadgroup half4 s_q2[256];
    for (uint i = tid; i < 256; i += 64) {
        s_q2[i] = half4(
            half((i >> 0) & 3u) - 1.0h,
            half((i >> 2) & 3u) - 1.0h,
            half((i >> 4) & 3u) - 1.0h,
            half((i >> 6) & 3u) - 1.0h
        );
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint slot = tgp.y;
    const uint team = lane >> 3;
    const uint sub = lane & 7;
    const uint row0 = (tgp.x * 8 + sg * 4 + team) * 2;
    if (row0 >= p.n) {
        return;
    }
    const uint exp_id = expert_ids[slot];
    const uint nb = p.k >> 6;
    const uint nq = nb << 2;
    const uint k4 = p.k >> 2;
    device const block_q2_0 * exp_w = (device const block_q2_0 *)(weights_base + ulong(exp_id) * ulong(p.expert_stride_bytes));
    device const block_q2_0 * w0 = exp_w + row0 * nb;
    device const block_q2_0 * w1 = w0 + nb;
    device const float4 * x_slot = hidden + slot * k4;

    float sum0 = 0.0f;
    float sum1 = 0.0f;
    for (uint g = sub; g < nq; g += 8) {
        const uint b = g >> 2;
        const uint part = g & 3;
        half4 hxv[4];
        device const float4 * xp = x_slot + (g << 2);
        hxv[0] = half4(xp[0]);
        hxv[1] = half4(xp[1]);
        hxv[2] = half4(xp[2]);
        hxv[3] = half4(xp[3]);

        device const uchar * q0 = (w0 + b)->qs + (part << 2);
        half4 a0 = fma(s_q2[q0[0]], hxv[0], fma(s_q2[q0[1]], hxv[1], fma(s_q2[q0[2]], hxv[2], s_q2[q0[3]] * hxv[3])));
        sum0 += float((w0 + b)->d) * (float(a0.x) + float(a0.y) + float(a0.z) + float(a0.w));

        device const uchar * q1 = (w1 + b)->qs + (part << 2);
        half4 a1 = fma(s_q2[q1[0]], hxv[0], fma(s_q2[q1[1]], hxv[1], fma(s_q2[q1[2]], hxv[2], s_q2[q1[3]] * hxv[3])));
        sum1 += float((w1 + b)->d) * (float(a1.x) + float(a1.y) + float(a1.z) + float(a1.w));
    }
    sum0 = reduce_team8(sum0);
    sum1 = reduce_team8(sum1);
    if (sub == 0) {
        partial[slot * p.n + row0] = sum0;
        partial[slot * p.n + row0 + 1] = sum1;
    }
}

kernel void moe_iq4_nl_down_8exp_split(
    constant MoeParams & p [[buffer(0)]],
    device const uchar * weights_base [[buffer(1)]],
    device const uint * expert_ids [[buffer(2)]],
    device const float4 * hidden [[buffer(3)]],
    device float * partial [[buffer(4)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    threadgroup half s_iq4[16];
    if (tid < 16) {
        s_iq4[tid] = half(KVALUES_IQ4NL[tid] * (1.0f / 128.0f));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint slot = tgp.y;
    const uint team = lane >> 3;
    const uint sub = lane & 7;
    const uint row0 = (tgp.x * 8 + sg * 4 + team) * 2;
    if (row0 >= p.n) {
        return;
    }
    const uint exp_id = expert_ids[slot];
    const uint nb = p.k >> 5;
    const uint nh = nb << 1;
    const uint k4 = p.k >> 2;
    device const block_iq4_nl * exp_w = (device const block_iq4_nl *)(weights_base + ulong(exp_id) * ulong(p.expert_stride_bytes));
    device const block_iq4_nl * w0 = exp_w + row0 * nb;
    device const block_iq4_nl * w1 = w0 + nb;
    device const float4 * x_slot = hidden + slot * k4;

    float sum0 = 0.0f;
    float sum1 = 0.0f;
    for (uint g = sub; g < nh; g += 8) {
        const uint b = g >> 1;
        const uint shift = (g & 1) << 2;
        half4 hxv[4];
        device const float4 * xp = x_slot + (g << 2);
        hxv[0] = half4(xp[0]);
        hxv[1] = half4(xp[1]);
        hxv[2] = half4(xp[2]);
        hxv[3] = half4(xp[3]);

        {
            device const block_iq4_nl * blk = w0 + b;
            device const ushort * q2 = (device const ushort *)blk->qs;
            half4 acc = half4(0.0h);
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 4; ++i) {
                const uint word = uint(q2[2 * i]) | (uint(q2[2 * i + 1]) << 16);
                const uint nib = (word >> shift) & 0x0F0F0F0Fu;
                const half4 w = half4(
                    s_iq4[nib & 0xFu],
                    s_iq4[(nib >> 8) & 0xFu],
                    s_iq4[(nib >> 16) & 0xFu],
                    s_iq4[(nib >> 24) & 0xFu]
                );
                acc = fma(w, hxv[i], acc);
            }
            sum0 += (float(blk->d) * 128.0f) * (float(acc.x) + float(acc.y) + float(acc.z) + float(acc.w));
        }
        {
            device const block_iq4_nl * blk = w1 + b;
            device const ushort * q2 = (device const ushort *)blk->qs;
            half4 acc = half4(0.0h);
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 4; ++i) {
                const uint word = uint(q2[2 * i]) | (uint(q2[2 * i + 1]) << 16);
                const uint nib = (word >> shift) & 0x0F0F0F0Fu;
                const half4 w = half4(
                    s_iq4[nib & 0xFu],
                    s_iq4[(nib >> 8) & 0xFu],
                    s_iq4[(nib >> 16) & 0xFu],
                    s_iq4[(nib >> 24) & 0xFu]
                );
                acc = fma(w, hxv[i], acc);
            }
            sum1 += (float(blk->d) * 128.0f) * (float(acc.x) + float(acc.y) + float(acc.z) + float(acc.w));
        }
    }
    sum0 = reduce_team8(sum0);
    sum1 = reduce_team8(sum1);
    if (sub == 0) {
        partial[slot * p.n + row0] = sum0;
        partial[slot * p.n + row0 + 1] = sum1;
    }
}

kernel void moe_reduce_8exp(
    constant uint & n [[buffer(0)]],
    device const float * partial [[buffer(1)]],
    device const float * expert_weights [[buffer(2)]],
    device float * out [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= n) {
        return;
    }
    float acc = 0.0f;
    #pragma clang loop unroll(full)
    for (uint slot = 0; slot < 8; ++slot) {
        acc = fma(expert_weights[slot], partial[slot * n + gid], acc);
    }
    out[gid] = acc;
}

struct GemmQ6MultiParams {
    uint m;
    uint n;
    uint k;
};

kernel void gemm_q6_k_multi(
    constant GemmQ6MultiParams & p [[buffer(0)]],
    device const block_q6_K * weights [[buffer(1)]],
    device const float4 * x4 [[buffer(2)]],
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
    const uint nb = p.k >> 8;
    const uint k4 = p.k >> 2;
    const uint l = sub << 2;
    const uint is = l >> 4;
    const uint r_tid = tid >> 6;
    const uint c_tid = tid & 63u;
    device const block_q6_K * w_row = valid ? (weights + ulong(row) * ulong(nb)) : weights;

    if (p.m <= 4u) {
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        for (uint ibl = 0; ibl < nb; ++ibl) {
            const uint base4 = ibl << 6;
            if (r_tid < p.m) {
                s_x[r_tid][c_tid] = half4(x4[r_tid * k4 + base4 + c_tid]) * 0.0625h;
            }
            if (r_tid + 2u < p.m) {
                s_x[r_tid + 2u][c_tid] = half4(x4[(r_tid + 2u) * k4 + base4 + c_tid]) * 0.0625h;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (valid) {
                device const block_q6_K * blk = w_row + ibl;
                const float d256 = float(blk->d) * 256.0f;
                #pragma clang loop unroll(full)
                for (uint half_idx = 0; half_idx < 2; ++half_idx) {
                    const uint sx = (half_idx << 5) + sub;
                    device const uchar * ql = blk->ql + (half_idx << 6) + l;
                    device const uchar * qh = blk->qh + (half_idx << 5) + l;
                    device const int8_t * sc = blk->scales + (half_idx << 3) + is;
                    const uchar a0 = ql[0], a1 = ql[1], a2 = ql[2], a3 = ql[3];
                    const uchar b0 = ql[32], b1 = ql[33], b2 = ql[34], b3 = ql[35];
                    const uchar h0 = qh[0], h1 = qh[1], h2 = qh[2], h3 = qh[3];

                    const half4 w0 = (half(sc[0]) * 0.0625h) * half4(
                        half(int((a0 & 0xFu) | ((h0 & 3u) << 4)) - 32),
                        half(int((a1 & 0xFu) | ((h1 & 3u) << 4)) - 32),
                        half(int((a2 & 0xFu) | ((h2 & 3u) << 4)) - 32),
                        half(int((a3 & 0xFu) | ((h3 & 3u) << 4)) - 32)
                    );
                    const half4 w1 = (half(sc[2]) * 0.0625h) * half4(
                        half(int((b0 & 0xFu) | (((h0 >> 2) & 3u) << 4)) - 32),
                        half(int((b1 & 0xFu) | (((h1 >> 2) & 3u) << 4)) - 32),
                        half(int((b2 & 0xFu) | (((h2 >> 2) & 3u) << 4)) - 32),
                        half(int((b3 & 0xFu) | (((h3 >> 2) & 3u) << 4)) - 32)
                    );
                    const half4 w2 = (half(sc[4]) * 0.0625h) * half4(
                        half(int((a0 >> 4) | (((h0 >> 4) & 3u) << 4)) - 32),
                        half(int((a1 >> 4) | (((h1 >> 4) & 3u) << 4)) - 32),
                        half(int((a2 >> 4) | (((h2 >> 4) & 3u) << 4)) - 32),
                        half(int((a3 >> 4) | (((h3 >> 4) & 3u) << 4)) - 32)
                    );
                    const half4 w3 = (half(sc[6]) * 0.0625h) * half4(
                        half(int((b0 >> 4) | (((h0 >> 6) & 3u) << 4)) - 32),
                        half(int((b1 >> 4) | (((h1 >> 6) & 3u) << 4)) - 32),
                        half(int((b2 >> 4) | (((h2 >> 6) & 3u) << 4)) - 32),
                        half(int((b3 >> 4) | (((h3 >> 6) & 3u) << 4)) - 32)
                    );
                    const half4 acc0 = fma(w0, s_x[0][sx], fma(w1, s_x[0][sx + 8u], fma(w2, s_x[0][sx + 16u], w3 * s_x[0][sx + 24u])));
                    const half4 acc1 = fma(w0, s_x[1][sx], fma(w1, s_x[1][sx + 8u], fma(w2, s_x[1][sx + 16u], w3 * s_x[1][sx + 24u])));
                    const half4 acc2 = fma(w0, s_x[2][sx], fma(w1, s_x[2][sx + 8u], fma(w2, s_x[2][sx + 16u], w3 * s_x[2][sx + 24u])));
                    const half4 acc3 = fma(w0, s_x[3][sx], fma(w1, s_x[3][sx + 8u], fma(w2, s_x[3][sx + 16u], w3 * s_x[3][sx + 24u])));
                    s0 = fma(d256, float(acc0.x) + float(acc0.y) + float(acc0.z) + float(acc0.w), s0);
                    s1 = fma(d256, float(acc1.x) + float(acc1.y) + float(acc1.z) + float(acc1.w), s1);
                    s2 = fma(d256, float(acc2.x) + float(acc2.y) + float(acc2.z) + float(acc2.w), s2);
                    s3 = fma(d256, float(acc3.x) + float(acc3.y) + float(acc3.z) + float(acc3.w), s3);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        s0 = reduce_team8(s0);
        s1 = reduce_team8(s1);
        s2 = reduce_team8(s2);
        s3 = reduce_team8(s3);
        if (valid && sub == 0) {
            out[row] = s0;
            if (1u < p.m) { out[p.n + row] = s1; }
            if (2u < p.m) { out[2u * p.n + row] = s2; }
            if (3u < p.m) { out[3u * p.n + row] = s3; }
        }
    } else if (p.m <= 6u) {
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f, s4 = 0.0f, s5 = 0.0f;
        for (uint ibl = 0; ibl < nb; ++ibl) {
            const uint base4 = ibl << 6;
            s_x[r_tid][c_tid] = half4(x4[r_tid * k4 + base4 + c_tid]) * 0.0625h;
            s_x[r_tid + 2u][c_tid] = half4(x4[(r_tid + 2u) * k4 + base4 + c_tid]) * 0.0625h;
            if (r_tid + 4u < p.m) {
                s_x[r_tid + 4u][c_tid] = half4(x4[(r_tid + 4u) * k4 + base4 + c_tid]) * 0.0625h;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (valid) {
                device const block_q6_K * blk = w_row + ibl;
                const float d256 = float(blk->d) * 256.0f;
                #pragma clang loop unroll(full)
                for (uint half_idx = 0; half_idx < 2; ++half_idx) {
                    const uint sx = (half_idx << 5) + sub;
                    device const uchar * ql = blk->ql + (half_idx << 6) + l;
                    device const uchar * qh = blk->qh + (half_idx << 5) + l;
                    device const int8_t * sc = blk->scales + (half_idx << 3) + is;
                    const uchar a0 = ql[0], a1 = ql[1], a2 = ql[2], a3 = ql[3];
                    const uchar b0 = ql[32], b1 = ql[33], b2 = ql[34], b3 = ql[35];
                    const uchar h0 = qh[0], h1 = qh[1], h2 = qh[2], h3 = qh[3];

                    const half4 w0 = (half(sc[0]) * 0.0625h) * half4(
                        half(int((a0 & 0xFu) | ((h0 & 3u) << 4)) - 32),
                        half(int((a1 & 0xFu) | ((h1 & 3u) << 4)) - 32),
                        half(int((a2 & 0xFu) | ((h2 & 3u) << 4)) - 32),
                        half(int((a3 & 0xFu) | ((h3 & 3u) << 4)) - 32)
                    );
                    const half4 w1 = (half(sc[2]) * 0.0625h) * half4(
                        half(int((b0 & 0xFu) | (((h0 >> 2) & 3u) << 4)) - 32),
                        half(int((b1 & 0xFu) | (((h1 >> 2) & 3u) << 4)) - 32),
                        half(int((b2 & 0xFu) | (((h2 >> 2) & 3u) << 4)) - 32),
                        half(int((b3 & 0xFu) | (((h3 >> 2) & 3u) << 4)) - 32)
                    );
                    const half4 w2 = (half(sc[4]) * 0.0625h) * half4(
                        half(int((a0 >> 4) | (((h0 >> 4) & 3u) << 4)) - 32),
                        half(int((a1 >> 4) | (((h1 >> 4) & 3u) << 4)) - 32),
                        half(int((a2 >> 4) | (((h2 >> 4) & 3u) << 4)) - 32),
                        half(int((a3 >> 4) | (((h3 >> 4) & 3u) << 4)) - 32)
                    );
                    const half4 w3 = (half(sc[6]) * 0.0625h) * half4(
                        half(int((b0 >> 4) | (((h0 >> 6) & 3u) << 4)) - 32),
                        half(int((b1 >> 4) | (((h1 >> 6) & 3u) << 4)) - 32),
                        half(int((b2 >> 4) | (((h2 >> 6) & 3u) << 4)) - 32),
                        half(int((b3 >> 4) | (((h3 >> 6) & 3u) << 4)) - 32)
                    );
                    const half4 acc0 = fma(w0, s_x[0][sx], fma(w1, s_x[0][sx + 8u], fma(w2, s_x[0][sx + 16u], w3 * s_x[0][sx + 24u])));
                    const half4 acc1 = fma(w0, s_x[1][sx], fma(w1, s_x[1][sx + 8u], fma(w2, s_x[1][sx + 16u], w3 * s_x[1][sx + 24u])));
                    const half4 acc2 = fma(w0, s_x[2][sx], fma(w1, s_x[2][sx + 8u], fma(w2, s_x[2][sx + 16u], w3 * s_x[2][sx + 24u])));
                    const half4 acc3 = fma(w0, s_x[3][sx], fma(w1, s_x[3][sx + 8u], fma(w2, s_x[3][sx + 16u], w3 * s_x[3][sx + 24u])));
                    const half4 acc4 = fma(w0, s_x[4][sx], fma(w1, s_x[4][sx + 8u], fma(w2, s_x[4][sx + 16u], w3 * s_x[4][sx + 24u])));
                    const half4 acc5 = fma(w0, s_x[5][sx], fma(w1, s_x[5][sx + 8u], fma(w2, s_x[5][sx + 16u], w3 * s_x[5][sx + 24u])));
                    s0 = fma(d256, float(acc0.x) + float(acc0.y) + float(acc0.z) + float(acc0.w), s0);
                    s1 = fma(d256, float(acc1.x) + float(acc1.y) + float(acc1.z) + float(acc1.w), s1);
                    s2 = fma(d256, float(acc2.x) + float(acc2.y) + float(acc2.z) + float(acc2.w), s2);
                    s3 = fma(d256, float(acc3.x) + float(acc3.y) + float(acc3.z) + float(acc3.w), s3);
                    s4 = fma(d256, float(acc4.x) + float(acc4.y) + float(acc4.z) + float(acc4.w), s4);
                    s5 = fma(d256, float(acc5.x) + float(acc5.y) + float(acc5.z) + float(acc5.w), s5);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        s0 = reduce_team8(s0);
        s1 = reduce_team8(s1);
        s2 = reduce_team8(s2);
        s3 = reduce_team8(s3);
        s4 = reduce_team8(s4);
        s5 = reduce_team8(s5);
        if (valid && sub == 0) {
            out[row] = s0;
            out[p.n + row] = s1;
            out[2u * p.n + row] = s2;
            out[3u * p.n + row] = s3;
            out[4u * p.n + row] = s4;
            if (5u < p.m) { out[5u * p.n + row] = s5; }
        }
    } else {
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
        for (uint ibl = 0; ibl < nb; ++ibl) {
            const uint base4 = ibl << 6;
            s_x[r_tid][c_tid] = half4(x4[r_tid * k4 + base4 + c_tid]) * 0.0625h;
            s_x[r_tid + 2u][c_tid] = half4(x4[(r_tid + 2u) * k4 + base4 + c_tid]) * 0.0625h;
            s_x[r_tid + 4u][c_tid] = half4(x4[(r_tid + 4u) * k4 + base4 + c_tid]) * 0.0625h;
            if (r_tid + 6u < p.m) {
                s_x[r_tid + 6u][c_tid] = half4(x4[(r_tid + 6u) * k4 + base4 + c_tid]) * 0.0625h;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (valid) {
                device const block_q6_K * blk = w_row + ibl;
                const float d256 = float(blk->d) * 256.0f;
                #pragma clang loop unroll(full)
                for (uint half_idx = 0; half_idx < 2; ++half_idx) {
                    const uint sx = (half_idx << 5) + sub;
                    device const uchar * ql = blk->ql + (half_idx << 6) + l;
                    device const uchar * qh = blk->qh + (half_idx << 5) + l;
                    device const int8_t * sc = blk->scales + (half_idx << 3) + is;
                    const uchar a0 = ql[0], a1 = ql[1], a2 = ql[2], a3 = ql[3];
                    const uchar b0 = ql[32], b1 = ql[33], b2 = ql[34], b3 = ql[35];
                    const uchar h0 = qh[0], h1 = qh[1], h2 = qh[2], h3 = qh[3];

                    const half4 w0 = (half(sc[0]) * 0.0625h) * half4(
                        half(int((a0 & 0xFu) | ((h0 & 3u) << 4)) - 32),
                        half(int((a1 & 0xFu) | ((h1 & 3u) << 4)) - 32),
                        half(int((a2 & 0xFu) | ((h2 & 3u) << 4)) - 32),
                        half(int((a3 & 0xFu) | ((h3 & 3u) << 4)) - 32)
                    );
                    const half4 w1 = (half(sc[2]) * 0.0625h) * half4(
                        half(int((b0 & 0xFu) | (((h0 >> 2) & 3u) << 4)) - 32),
                        half(int((b1 & 0xFu) | (((h1 >> 2) & 3u) << 4)) - 32),
                        half(int((b2 & 0xFu) | (((h2 >> 2) & 3u) << 4)) - 32),
                        half(int((b3 & 0xFu) | (((h3 >> 2) & 3u) << 4)) - 32)
                    );
                    const half4 w2 = (half(sc[4]) * 0.0625h) * half4(
                        half(int((a0 >> 4) | (((h0 >> 4) & 3u) << 4)) - 32),
                        half(int((a1 >> 4) | (((h1 >> 4) & 3u) << 4)) - 32),
                        half(int((a2 >> 4) | (((h2 >> 4) & 3u) << 4)) - 32),
                        half(int((a3 >> 4) | (((h3 >> 4) & 3u) << 4)) - 32)
                    );
                    const half4 w3 = (half(sc[6]) * 0.0625h) * half4(
                        half(int((b0 >> 4) | (((h0 >> 6) & 3u) << 4)) - 32),
                        half(int((b1 >> 4) | (((h1 >> 6) & 3u) << 4)) - 32),
                        half(int((b2 >> 4) | (((h2 >> 6) & 3u) << 4)) - 32),
                        half(int((b3 >> 4) | (((h3 >> 6) & 3u) << 4)) - 32)
                    );
                    const half4 acc0 = fma(w0, s_x[0][sx], fma(w1, s_x[0][sx + 8u], fma(w2, s_x[0][sx + 16u], w3 * s_x[0][sx + 24u])));
                    const half4 acc1 = fma(w0, s_x[1][sx], fma(w1, s_x[1][sx + 8u], fma(w2, s_x[1][sx + 16u], w3 * s_x[1][sx + 24u])));
                    const half4 acc2 = fma(w0, s_x[2][sx], fma(w1, s_x[2][sx + 8u], fma(w2, s_x[2][sx + 16u], w3 * s_x[2][sx + 24u])));
                    const half4 acc3 = fma(w0, s_x[3][sx], fma(w1, s_x[3][sx + 8u], fma(w2, s_x[3][sx + 16u], w3 * s_x[3][sx + 24u])));
                    const half4 acc4 = fma(w0, s_x[4][sx], fma(w1, s_x[4][sx + 8u], fma(w2, s_x[4][sx + 16u], w3 * s_x[4][sx + 24u])));
                    const half4 acc5 = fma(w0, s_x[5][sx], fma(w1, s_x[5][sx + 8u], fma(w2, s_x[5][sx + 16u], w3 * s_x[5][sx + 24u])));
                    const half4 acc6 = fma(w0, s_x[6][sx], fma(w1, s_x[6][sx + 8u], fma(w2, s_x[6][sx + 16u], w3 * s_x[6][sx + 24u])));
                    const half4 acc7 = fma(w0, s_x[7][sx], fma(w1, s_x[7][sx + 8u], fma(w2, s_x[7][sx + 16u], w3 * s_x[7][sx + 24u])));
                    s0 = fma(d256, float(acc0.x) + float(acc0.y) + float(acc0.z) + float(acc0.w), s0);
                    s1 = fma(d256, float(acc1.x) + float(acc1.y) + float(acc1.z) + float(acc1.w), s1);
                    s2 = fma(d256, float(acc2.x) + float(acc2.y) + float(acc2.z) + float(acc2.w), s2);
                    s3 = fma(d256, float(acc3.x) + float(acc3.y) + float(acc3.z) + float(acc3.w), s3);
                    s4 = fma(d256, float(acc4.x) + float(acc4.y) + float(acc4.z) + float(acc4.w), s4);
                    s5 = fma(d256, float(acc5.x) + float(acc5.y) + float(acc5.z) + float(acc5.w), s5);
                    s6 = fma(d256, float(acc6.x) + float(acc6.y) + float(acc6.z) + float(acc6.w), s6);
                    s7 = fma(d256, float(acc7.x) + float(acc7.y) + float(acc7.z) + float(acc7.w), s7);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        s0 = reduce_team8(s0);
        s1 = reduce_team8(s1);
        s2 = reduce_team8(s2);
        s3 = reduce_team8(s3);
        s4 = reduce_team8(s4);
        s5 = reduce_team8(s5);
        s6 = reduce_team8(s6);
        s7 = reduce_team8(s7);
        if (valid && sub == 0) {
            out[row] = s0;
            out[p.n + row] = s1;
            out[2u * p.n + row] = s2;
            out[3u * p.n + row] = s3;
            out[4u * p.n + row] = s4;
            out[5u * p.n + row] = s5;
            out[6u * p.n + row] = s6;
            if (7u < p.m) { out[7u * p.n + row] = s7; }
        }
    }
}

struct GemmQ6SubsetParams {
    uint m;
    uint n_cols;
    uint k;
    uint leading;
    uint trailing;
};

kernel void gemm_q6_k_multi_subset(
    constant GemmQ6SubsetParams & p [[buffer(0)]],
    device const block_q6_K * weights [[buffer(1)]],
    device const float4 * x4 [[buffer(2)]],
    device float * out [[buffer(3)]],
    uint tgp [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    threadgroup half4 s_x[8][64];

    const uint team = lane >> 3;
    const uint sub = lane & 7u;
    const uint col = tgp * 16u + sg * 4u + team;
    const bool valid = col < p.n_cols;
    const uint nb = p.k >> 8;
    const uint k4 = p.k >> 2;
    const uint l = sub << 2;
    const uint is = l >> 4;
    const uint r_tid = tid >> 6;
    const uint c_tid = tid & 63u;
    const uint weight_row = (col < p.leading) ? col : (col - p.leading + p.trailing);
    device const block_q6_K * w_row = valid ? (weights + ulong(weight_row) * ulong(nb)) : weights;

    if (p.m <= 4u) {
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        for (uint ibl = 0; ibl < nb; ++ibl) {
            const uint base4 = ibl << 6;
            if (r_tid < p.m) {
                s_x[r_tid][c_tid] = half4(x4[r_tid * k4 + base4 + c_tid]) * 0.0625h;
            }
            if (r_tid + 2u < p.m) {
                s_x[r_tid + 2u][c_tid] = half4(x4[(r_tid + 2u) * k4 + base4 + c_tid]) * 0.0625h;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (valid) {
                device const block_q6_K * blk = w_row + ibl;
                const float d256 = float(blk->d) * 256.0f;
                #pragma clang loop unroll(full)
                for (uint half_idx = 0; half_idx < 2; ++half_idx) {
                    const uint sx = (half_idx << 5) + sub;
                    device const uchar * ql = blk->ql + (half_idx << 6) + l;
                    device const uchar * qh = blk->qh + (half_idx << 5) + l;
                    device const int8_t * sc = blk->scales + (half_idx << 3) + is;
                    const uchar a0 = ql[0], a1 = ql[1], a2 = ql[2], a3 = ql[3];
                    const uchar b0 = ql[32], b1 = ql[33], b2 = ql[34], b3 = ql[35];
                    const uchar h0 = qh[0], h1 = qh[1], h2 = qh[2], h3 = qh[3];

                    const half4 w0 = (half(sc[0]) * 0.0625h) * half4(
                        half(int((a0 & 0xFu) | ((h0 & 3u) << 4)) - 32),
                        half(int((a1 & 0xFu) | ((h1 & 3u) << 4)) - 32),
                        half(int((a2 & 0xFu) | ((h2 & 3u) << 4)) - 32),
                        half(int((a3 & 0xFu) | ((h3 & 3u) << 4)) - 32)
                    );
                    const half4 w1 = (half(sc[2]) * 0.0625h) * half4(
                        half(int((b0 & 0xFu) | (((h0 >> 2) & 3u) << 4)) - 32),
                        half(int((b1 & 0xFu) | (((h1 >> 2) & 3u) << 4)) - 32),
                        half(int((b2 & 0xFu) | (((h2 >> 2) & 3u) << 4)) - 32),
                        half(int((b3 & 0xFu) | (((h3 >> 2) & 3u) << 4)) - 32)
                    );
                    const half4 w2 = (half(sc[4]) * 0.0625h) * half4(
                        half(int((a0 >> 4) | (((h0 >> 4) & 3u) << 4)) - 32),
                        half(int((a1 >> 4) | (((h1 >> 4) & 3u) << 4)) - 32),
                        half(int((a2 >> 4) | (((h2 >> 4) & 3u) << 4)) - 32),
                        half(int((a3 >> 4) | (((h3 >> 4) & 3u) << 4)) - 32)
                    );
                    const half4 w3 = (half(sc[6]) * 0.0625h) * half4(
                        half(int((b0 >> 4) | (((h0 >> 6) & 3u) << 4)) - 32),
                        half(int((b1 >> 4) | (((h1 >> 6) & 3u) << 4)) - 32),
                        half(int((b2 >> 4) | (((h2 >> 6) & 3u) << 4)) - 32),
                        half(int((b3 >> 4) | (((h3 >> 6) & 3u) << 4)) - 32)
                    );
                    const half4 acc0 = fma(w0, s_x[0][sx], fma(w1, s_x[0][sx + 8u], fma(w2, s_x[0][sx + 16u], w3 * s_x[0][sx + 24u])));
                    const half4 acc1 = fma(w0, s_x[1][sx], fma(w1, s_x[1][sx + 8u], fma(w2, s_x[1][sx + 16u], w3 * s_x[1][sx + 24u])));
                    const half4 acc2 = fma(w0, s_x[2][sx], fma(w1, s_x[2][sx + 8u], fma(w2, s_x[2][sx + 16u], w3 * s_x[2][sx + 24u])));
                    const half4 acc3 = fma(w0, s_x[3][sx], fma(w1, s_x[3][sx + 8u], fma(w2, s_x[3][sx + 16u], w3 * s_x[3][sx + 24u])));
                    s0 = fma(d256, float(acc0.x + acc0.y) + float(acc0.z + acc0.w), s0);
                    s1 = fma(d256, float(acc1.x + acc1.y) + float(acc1.z + acc1.w), s1);
                    s2 = fma(d256, float(acc2.x + acc2.y) + float(acc2.z + acc2.w), s2);
                    s3 = fma(d256, float(acc3.x + acc3.y) + float(acc3.z + acc3.w), s3);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        s0 = reduce_team8(s0);
        s1 = reduce_team8(s1);
        s2 = reduce_team8(s2);
        s3 = reduce_team8(s3);
        if (valid && sub == 0) {
            out[col] = s0;
            if (1u < p.m) { out[p.n_cols + col] = s1; }
            if (2u < p.m) { out[2u * p.n_cols + col] = s2; }
            if (3u < p.m) { out[3u * p.n_cols + col] = s3; }
        }
    } else if (p.m <= 6u) {
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f, s4 = 0.0f, s5 = 0.0f;
        for (uint ibl = 0; ibl < nb; ++ibl) {
            const uint base4 = ibl << 6;
            s_x[r_tid][c_tid] = half4(x4[r_tid * k4 + base4 + c_tid]) * 0.0625h;
            s_x[r_tid + 2u][c_tid] = half4(x4[(r_tid + 2u) * k4 + base4 + c_tid]) * 0.0625h;
            if (r_tid + 4u < p.m) {
                s_x[r_tid + 4u][c_tid] = half4(x4[(r_tid + 4u) * k4 + base4 + c_tid]) * 0.0625h;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (valid) {
                device const block_q6_K * blk = w_row + ibl;
                const float d256 = float(blk->d) * 256.0f;
                #pragma clang loop unroll(full)
                for (uint half_idx = 0; half_idx < 2; ++half_idx) {
                    const uint sx = (half_idx << 5) + sub;
                    device const uchar * ql = blk->ql + (half_idx << 6) + l;
                    device const uchar * qh = blk->qh + (half_idx << 5) + l;
                    device const int8_t * sc = blk->scales + (half_idx << 3) + is;
                    const uchar a0 = ql[0], a1 = ql[1], a2 = ql[2], a3 = ql[3];
                    const uchar b0 = ql[32], b1 = ql[33], b2 = ql[34], b3 = ql[35];
                    const uchar h0 = qh[0], h1 = qh[1], h2 = qh[2], h3 = qh[3];

                    const half4 w0 = (half(sc[0]) * 0.0625h) * half4(
                        half(int((a0 & 0xFu) | ((h0 & 3u) << 4)) - 32),
                        half(int((a1 & 0xFu) | ((h1 & 3u) << 4)) - 32),
                        half(int((a2 & 0xFu) | ((h2 & 3u) << 4)) - 32),
                        half(int((a3 & 0xFu) | ((h3 & 3u) << 4)) - 32)
                    );
                    const half4 w1 = (half(sc[2]) * 0.0625h) * half4(
                        half(int((b0 & 0xFu) | (((h0 >> 2) & 3u) << 4)) - 32),
                        half(int((b1 & 0xFu) | (((h1 >> 2) & 3u) << 4)) - 32),
                        half(int((b2 & 0xFu) | (((h2 >> 2) & 3u) << 4)) - 32),
                        half(int((b3 & 0xFu) | (((h3 >> 2) & 3u) << 4)) - 32)
                    );
                    const half4 w2 = (half(sc[4]) * 0.0625h) * half4(
                        half(int((a0 >> 4) | (((h0 >> 4) & 3u) << 4)) - 32),
                        half(int((a1 >> 4) | (((h1 >> 4) & 3u) << 4)) - 32),
                        half(int((a2 >> 4) | (((h2 >> 4) & 3u) << 4)) - 32),
                        half(int((a3 >> 4) | (((h3 >> 4) & 3u) << 4)) - 32)
                    );
                    const half4 w3 = (half(sc[6]) * 0.0625h) * half4(
                        half(int((b0 >> 4) | (((h0 >> 6) & 3u) << 4)) - 32),
                        half(int((b1 >> 4) | (((h1 >> 6) & 3u) << 4)) - 32),
                        half(int((b2 >> 4) | (((h2 >> 6) & 3u) << 4)) - 32),
                        half(int((b3 >> 4) | (((h3 >> 6) & 3u) << 4)) - 32)
                    );
                    const half4 acc0 = fma(w0, s_x[0][sx], fma(w1, s_x[0][sx + 8u], fma(w2, s_x[0][sx + 16u], w3 * s_x[0][sx + 24u])));
                    const half4 acc1 = fma(w0, s_x[1][sx], fma(w1, s_x[1][sx + 8u], fma(w2, s_x[1][sx + 16u], w3 * s_x[1][sx + 24u])));
                    const half4 acc2 = fma(w0, s_x[2][sx], fma(w1, s_x[2][sx + 8u], fma(w2, s_x[2][sx + 16u], w3 * s_x[2][sx + 24u])));
                    const half4 acc3 = fma(w0, s_x[3][sx], fma(w1, s_x[3][sx + 8u], fma(w2, s_x[3][sx + 16u], w3 * s_x[3][sx + 24u])));
                    const half4 acc4 = fma(w0, s_x[4][sx], fma(w1, s_x[4][sx + 8u], fma(w2, s_x[4][sx + 16u], w3 * s_x[4][sx + 24u])));
                    const half4 acc5 = fma(w0, s_x[5][sx], fma(w1, s_x[5][sx + 8u], fma(w2, s_x[5][sx + 16u], w3 * s_x[5][sx + 24u])));
                    s0 = fma(d256, float(acc0.x + acc0.y) + float(acc0.z + acc0.w), s0);
                    s1 = fma(d256, float(acc1.x + acc1.y) + float(acc1.z + acc1.w), s1);
                    s2 = fma(d256, float(acc2.x + acc2.y) + float(acc2.z + acc2.w), s2);
                    s3 = fma(d256, float(acc3.x + acc3.y) + float(acc3.z + acc3.w), s3);
                    s4 = fma(d256, float(acc4.x + acc4.y) + float(acc4.z + acc4.w), s4);
                    s5 = fma(d256, float(acc5.x + acc5.y) + float(acc5.z + acc5.w), s5);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        s0 = reduce_team8(s0);
        s1 = reduce_team8(s1);
        s2 = reduce_team8(s2);
        s3 = reduce_team8(s3);
        s4 = reduce_team8(s4);
        s5 = reduce_team8(s5);
        if (valid && sub == 0) {
            out[col] = s0;
            out[p.n_cols + col] = s1;
            out[2u * p.n_cols + col] = s2;
            out[3u * p.n_cols + col] = s3;
            out[4u * p.n_cols + col] = s4;
            if (5u < p.m) { out[5u * p.n_cols + col] = s5; }
        }
    } else if (p.m == 7u) {
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f;
        for (uint ibl = 0; ibl < nb; ++ibl) {
            const uint base4 = ibl << 6;
            s_x[r_tid][c_tid] = half4(x4[r_tid * k4 + base4 + c_tid]) * 0.0625h;
            s_x[r_tid + 2u][c_tid] = half4(x4[(r_tid + 2u) * k4 + base4 + c_tid]) * 0.0625h;
            s_x[r_tid + 4u][c_tid] = half4(x4[(r_tid + 4u) * k4 + base4 + c_tid]) * 0.0625h;
            if (r_tid == 0u) {
                s_x[6u][c_tid] = half4(x4[6u * k4 + base4 + c_tid]) * 0.0625h;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (valid) {
                device const block_q6_K * blk = w_row + ibl;
                const float d256 = float(blk->d) * 256.0f;
                #pragma clang loop unroll(full)
                for (uint half_idx = 0; half_idx < 2; ++half_idx) {
                    const uint sx = (half_idx << 5) + sub;
                    device const uchar * ql = blk->ql + (half_idx << 6) + l;
                    device const uchar * qh = blk->qh + (half_idx << 5) + l;
                    device const int8_t * sc = blk->scales + (half_idx << 3) + is;
                    const uchar a0 = ql[0], a1 = ql[1], a2 = ql[2], a3 = ql[3];
                    const uchar b0 = ql[32], b1 = ql[33], b2 = ql[34], b3 = ql[35];
                    const uchar h0 = qh[0], h1 = qh[1], h2 = qh[2], h3 = qh[3];

                    const half4 w0 = (half(sc[0]) * 0.0625h) * half4(
                        half(int((a0 & 0xFu) | ((h0 & 3u) << 4)) - 32),
                        half(int((a1 & 0xFu) | ((h1 & 3u) << 4)) - 32),
                        half(int((a2 & 0xFu) | ((h2 & 3u) << 4)) - 32),
                        half(int((a3 & 0xFu) | ((h3 & 3u) << 4)) - 32)
                    );
                    const half4 w1 = (half(sc[2]) * 0.0625h) * half4(
                        half(int((b0 & 0xFu) | (((h0 >> 2) & 3u) << 4)) - 32),
                        half(int((b1 & 0xFu) | (((h1 >> 2) & 3u) << 4)) - 32),
                        half(int((b2 & 0xFu) | (((h2 >> 2) & 3u) << 4)) - 32),
                        half(int((b3 & 0xFu) | (((h3 >> 2) & 3u) << 4)) - 32)
                    );
                    const half4 w2 = (half(sc[4]) * 0.0625h) * half4(
                        half(int((a0 >> 4) | (((h0 >> 4) & 3u) << 4)) - 32),
                        half(int((a1 >> 4) | (((h1 >> 4) & 3u) << 4)) - 32),
                        half(int((a2 >> 4) | (((h2 >> 4) & 3u) << 4)) - 32),
                        half(int((a3 >> 4) | (((h3 >> 4) & 3u) << 4)) - 32)
                    );
                    const half4 w3 = (half(sc[6]) * 0.0625h) * half4(
                        half(int((b0 >> 4) | (((h0 >> 6) & 3u) << 4)) - 32),
                        half(int((b1 >> 4) | (((h1 >> 6) & 3u) << 4)) - 32),
                        half(int((b2 >> 4) | (((h2 >> 6) & 3u) << 4)) - 32),
                        half(int((b3 >> 4) | (((h3 >> 6) & 3u) << 4)) - 32)
                    );
                    const half4 acc0 = fma(w0, s_x[0][sx], fma(w1, s_x[0][sx + 8u], fma(w2, s_x[0][sx + 16u], w3 * s_x[0][sx + 24u])));
                    const half4 acc1 = fma(w0, s_x[1][sx], fma(w1, s_x[1][sx + 8u], fma(w2, s_x[1][sx + 16u], w3 * s_x[1][sx + 24u])));
                    const half4 acc2 = fma(w0, s_x[2][sx], fma(w1, s_x[2][sx + 8u], fma(w2, s_x[2][sx + 16u], w3 * s_x[2][sx + 24u])));
                    const half4 acc3 = fma(w0, s_x[3][sx], fma(w1, s_x[3][sx + 8u], fma(w2, s_x[3][sx + 16u], w3 * s_x[3][sx + 24u])));
                    const half4 acc4 = fma(w0, s_x[4][sx], fma(w1, s_x[4][sx + 8u], fma(w2, s_x[4][sx + 16u], w3 * s_x[4][sx + 24u])));
                    const half4 acc5 = fma(w0, s_x[5][sx], fma(w1, s_x[5][sx + 8u], fma(w2, s_x[5][sx + 16u], w3 * s_x[5][sx + 24u])));
                    const half4 acc6 = fma(w0, s_x[6][sx], fma(w1, s_x[6][sx + 8u], fma(w2, s_x[6][sx + 16u], w3 * s_x[6][sx + 24u])));
                    s0 = fma(d256, float(acc0.x + acc0.y) + float(acc0.z + acc0.w), s0);
                    s1 = fma(d256, float(acc1.x + acc1.y) + float(acc1.z + acc1.w), s1);
                    s2 = fma(d256, float(acc2.x + acc2.y) + float(acc2.z + acc2.w), s2);
                    s3 = fma(d256, float(acc3.x + acc3.y) + float(acc3.z + acc3.w), s3);
                    s4 = fma(d256, float(acc4.x + acc4.y) + float(acc4.z + acc4.w), s4);
                    s5 = fma(d256, float(acc5.x + acc5.y) + float(acc5.z + acc5.w), s5);
                    s6 = fma(d256, float(acc6.x + acc6.y) + float(acc6.z + acc6.w), s6);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        s0 = reduce_team8(s0);
        s1 = reduce_team8(s1);
        s2 = reduce_team8(s2);
        s3 = reduce_team8(s3);
        s4 = reduce_team8(s4);
        s5 = reduce_team8(s5);
        s6 = reduce_team8(s6);
        if (valid && sub == 0) {
            out[col] = s0;
            out[p.n_cols + col] = s1;
            out[2u * p.n_cols + col] = s2;
            out[3u * p.n_cols + col] = s3;
            out[4u * p.n_cols + col] = s4;
            out[5u * p.n_cols + col] = s5;
            out[6u * p.n_cols + col] = s6;
        }
    } else {
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
        for (uint ibl = 0; ibl < nb; ++ibl) {
            const uint base4 = ibl << 6;
            s_x[r_tid][c_tid] = half4(x4[r_tid * k4 + base4 + c_tid]) * 0.0625h;
            s_x[r_tid + 2u][c_tid] = half4(x4[(r_tid + 2u) * k4 + base4 + c_tid]) * 0.0625h;
            s_x[r_tid + 4u][c_tid] = half4(x4[(r_tid + 4u) * k4 + base4 + c_tid]) * 0.0625h;
            if (r_tid + 6u < p.m) {
                s_x[r_tid + 6u][c_tid] = half4(x4[(r_tid + 6u) * k4 + base4 + c_tid]) * 0.0625h;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (valid) {
                device const block_q6_K * blk = w_row + ibl;
                const float d256 = float(blk->d) * 256.0f;
                #pragma clang loop unroll(full)
                for (uint half_idx = 0; half_idx < 2; ++half_idx) {
                    const uint sx = (half_idx << 5) + sub;
                    device const uchar * ql = blk->ql + (half_idx << 6) + l;
                    device const uchar * qh = blk->qh + (half_idx << 5) + l;
                    device const int8_t * sc = blk->scales + (half_idx << 3) + is;
                    const uchar a0 = ql[0], a1 = ql[1], a2 = ql[2], a3 = ql[3];
                    const uchar b0 = ql[32], b1 = ql[33], b2 = ql[34], b3 = ql[35];
                    const uchar h0 = qh[0], h1 = qh[1], h2 = qh[2], h3 = qh[3];

                    const half4 w0 = (half(sc[0]) * 0.0625h) * half4(
                        half(int((a0 & 0xFu) | ((h0 & 3u) << 4)) - 32),
                        half(int((a1 & 0xFu) | ((h1 & 3u) << 4)) - 32),
                        half(int((a2 & 0xFu) | ((h2 & 3u) << 4)) - 32),
                        half(int((a3 & 0xFu) | ((h3 & 3u) << 4)) - 32)
                    );
                    const half4 w1 = (half(sc[2]) * 0.0625h) * half4(
                        half(int((b0 & 0xFu) | (((h0 >> 2) & 3u) << 4)) - 32),
                        half(int((b1 & 0xFu) | (((h1 >> 2) & 3u) << 4)) - 32),
                        half(int((b2 & 0xFu) | (((h2 >> 2) & 3u) << 4)) - 32),
                        half(int((b3 & 0xFu) | (((h3 >> 2) & 3u) << 4)) - 32)
                    );
                    const half4 w2 = (half(sc[4]) * 0.0625h) * half4(
                        half(int((a0 >> 4) | (((h0 >> 4) & 3u) << 4)) - 32),
                        half(int((a1 >> 4) | (((h1 >> 4) & 3u) << 4)) - 32),
                        half(int((a2 >> 4) | (((h2 >> 4) & 3u) << 4)) - 32),
                        half(int((a3 >> 4) | (((h3 >> 4) & 3u) << 4)) - 32)
                    );
                    const half4 w3 = (half(sc[6]) * 0.0625h) * half4(
                        half(int((b0 >> 4) | (((h0 >> 6) & 3u) << 4)) - 32),
                        half(int((b1 >> 4) | (((h1 >> 6) & 3u) << 4)) - 32),
                        half(int((b2 >> 4) | (((h2 >> 6) & 3u) << 4)) - 32),
                        half(int((b3 >> 4) | (((h3 >> 6) & 3u) << 4)) - 32)
                    );
                    const half4 acc0 = fma(w0, s_x[0][sx], fma(w1, s_x[0][sx + 8u], fma(w2, s_x[0][sx + 16u], w3 * s_x[0][sx + 24u])));
                    const half4 acc1 = fma(w0, s_x[1][sx], fma(w1, s_x[1][sx + 8u], fma(w2, s_x[1][sx + 16u], w3 * s_x[1][sx + 24u])));
                    const half4 acc2 = fma(w0, s_x[2][sx], fma(w1, s_x[2][sx + 8u], fma(w2, s_x[2][sx + 16u], w3 * s_x[2][sx + 24u])));
                    const half4 acc3 = fma(w0, s_x[3][sx], fma(w1, s_x[3][sx + 8u], fma(w2, s_x[3][sx + 16u], w3 * s_x[3][sx + 24u])));
                    const half4 acc4 = fma(w0, s_x[4][sx], fma(w1, s_x[4][sx + 8u], fma(w2, s_x[4][sx + 16u], w3 * s_x[4][sx + 24u])));
                    const half4 acc5 = fma(w0, s_x[5][sx], fma(w1, s_x[5][sx + 8u], fma(w2, s_x[5][sx + 16u], w3 * s_x[5][sx + 24u])));
                    const half4 acc6 = fma(w0, s_x[6][sx], fma(w1, s_x[6][sx + 8u], fma(w2, s_x[6][sx + 16u], w3 * s_x[6][sx + 24u])));
                    const half4 acc7 = fma(w0, s_x[7][sx], fma(w1, s_x[7][sx + 8u], fma(w2, s_x[7][sx + 16u], w3 * s_x[7][sx + 24u])));
                    s0 = fma(d256, float(acc0.x + acc0.y) + float(acc0.z + acc0.w), s0);
                    s1 = fma(d256, float(acc1.x + acc1.y) + float(acc1.z + acc1.w), s1);
                    s2 = fma(d256, float(acc2.x + acc2.y) + float(acc2.z + acc2.w), s2);
                    s3 = fma(d256, float(acc3.x + acc3.y) + float(acc3.z + acc3.w), s3);
                    s4 = fma(d256, float(acc4.x + acc4.y) + float(acc4.z + acc4.w), s4);
                    s5 = fma(d256, float(acc5.x + acc5.y) + float(acc5.z + acc5.w), s5);
                    s6 = fma(d256, float(acc6.x + acc6.y) + float(acc6.z + acc6.w), s6);
                    s7 = fma(d256, float(acc7.x + acc7.y) + float(acc7.z + acc7.w), s7);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        s0 = reduce_team8(s0);
        s1 = reduce_team8(s1);
        s2 = reduce_team8(s2);
        s3 = reduce_team8(s3);
        s4 = reduce_team8(s4);
        s5 = reduce_team8(s5);
        s6 = reduce_team8(s6);
        s7 = reduce_team8(s7);
        if (valid && sub == 0) {
            out[col] = s0;
            out[p.n_cols + col] = s1;
            out[2u * p.n_cols + col] = s2;
            out[3u * p.n_cols + col] = s3;
            out[4u * p.n_cols + col] = s4;
            out[5u * p.n_cols + col] = s5;
            out[6u * p.n_cols + col] = s6;
            if (7u < p.m) { out[7u * p.n_cols + col] = s7; }
        }
    }
}


