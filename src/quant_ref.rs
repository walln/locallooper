pub const KVALUES_IQ4NL: [f32; 16] = [
    -127.0, -104.0, -83.0, -65.0, -49.0, -35.0, -22.0, -10.0, 1.0, 13.0, 25.0, 38.0, 53.0, 69.0,
    89.0, 113.0,
];

pub const IQ2XXS_GRID: [u64; 256] = [
    0x0808080808080808, 0x080808080808082b, 0x0808080808081919, 0x0808080808082b08,
    0x0808080808082b2b, 0x0808080808190819, 0x0808080808191908, 0x08080808082b0808,
    0x08080808082b082b, 0x08080808082b2b08, 0x08080808082b2b2b, 0x0808080819080819,
    0x0808080819081908, 0x0808080819190808, 0x0808080819192b08, 0x08080808192b0819,
    0x08080808192b1908, 0x080808082b080808, 0x080808082b08082b, 0x080808082b082b2b,
    0x080808082b2b082b, 0x0808081908080819, 0x0808081908081908, 0x0808081908190808,
    0x0808081908191919, 0x0808081919080808, 0x080808192b081908, 0x080808192b192b08,
    0x0808082b08080808, 0x0808082b0808082b, 0x0808082b082b082b, 0x0808082b2b08082b,
    0x0808190808080819, 0x0808190808081908, 0x0808190808190808, 0x08081908082b0819,
    0x08081908082b1908, 0x0808190819080808, 0x080819081908082b, 0x0808190819082b08,
    0x08081908192b0808, 0x080819082b080819, 0x080819082b081908, 0x080819082b190808,
    0x080819082b2b1908, 0x0808191908080808, 0x080819190808082b, 0x0808191908082b08,
    0x08081919082b0808, 0x080819191908192b, 0x08081919192b2b19, 0x080819192b080808,
    0x080819192b190819, 0x0808192b08082b19, 0x0808192b08190808, 0x0808192b19080808,
    0x0808192b2b081908, 0x0808192b2b2b1908, 0x08082b0808080808, 0x08082b0808081919,
    0x08082b0808082b08, 0x08082b0808191908, 0x08082b08082b2b08, 0x08082b0819080819,
    0x08082b0819081908, 0x08082b0819190808, 0x08082b081919082b, 0x08082b082b082b08,
    0x08082b1908081908, 0x08082b1919080808, 0x08082b2b0808082b, 0x08082b2b08191908,
    0x0819080808080819, 0x0819080808081908, 0x0819080808190808, 0x08190808082b0819,
    0x0819080819080808, 0x08190808192b0808, 0x081908082b081908, 0x081908082b190808,
    0x081908082b191919, 0x0819081908080808, 0x0819081908082b08, 0x08190819082b0808,
    0x0819081919190808, 0x0819081919192b2b, 0x081908192b080808, 0x0819082b082b1908,
    0x0819082b19081919, 0x0819190808080808, 0x0819190808082b08, 0x08191908082b0808,
    0x08191908082b1919, 0x0819190819082b19, 0x081919082b080808, 0x0819191908192b08,
    0x08191919192b082b, 0x0819192b08080808, 0x0819192b0819192b, 0x08192b0808080819,
    0x08192b0808081908, 0x08192b0808190808, 0x08192b0819080808, 0x08192b082b080819,
    0x08192b1908080808, 0x08192b1908081919, 0x08192b192b2b0808, 0x08192b2b19190819,
    0x082b080808080808, 0x082b08080808082b, 0x082b080808082b2b, 0x082b080819081908,
    0x082b0808192b0819, 0x082b08082b080808, 0x082b08082b08082b, 0x082b0819082b2b19,
    0x082b081919082b08, 0x082b082b08080808, 0x082b082b0808082b, 0x082b190808080819,
    0x082b190808081908, 0x082b190808190808, 0x082b190819080808, 0x082b19081919192b,
    0x082b191908080808, 0x082b191919080819, 0x082b1919192b1908, 0x082b192b2b190808,
    0x082b2b0808082b08, 0x082b2b08082b0808, 0x082b2b082b191908, 0x082b2b2b19081908,
    0x1908080808080819, 0x1908080808081908, 0x1908080808190808, 0x1908080808192b08,
    0x19080808082b0819, 0x19080808082b1908, 0x1908080819080808, 0x1908080819082b08,
    0x190808081919192b, 0x19080808192b0808, 0x190808082b080819, 0x190808082b081908,
    0x190808082b190808, 0x1908081908080808, 0x19080819082b0808, 0x19080819192b0819,
    0x190808192b080808, 0x190808192b081919, 0x1908082b08080819, 0x1908082b08190808,
    0x1908082b19082b08, 0x1908082b1919192b, 0x1908082b192b2b08, 0x1908190808080808,
    0x1908190808082b08, 0x19081908082b0808, 0x190819082b080808, 0x190819082b192b19,
    0x190819190819082b, 0x19081919082b1908, 0x1908192b08080808, 0x19082b0808080819,
    0x19082b0808081908, 0x19082b0808190808, 0x19082b0819080808, 0x19082b0819081919,
    0x19082b1908080808, 0x19082b1919192b08, 0x19082b19192b0819, 0x19082b192b08082b,
    0x19082b2b19081919, 0x19082b2b2b190808, 0x1919080808080808, 0x1919080808082b08,
    0x1919080808190819, 0x1919080808192b19, 0x19190808082b0808, 0x191908082b080808,
    0x191908082b082b08, 0x1919081908081908, 0x191908191908082b, 0x191908192b2b1908,
    0x1919082b2b190819, 0x191919082b190808, 0x191919082b19082b, 0x1919191908082b2b,
    0x1919192b08080819, 0x1919192b19191908, 0x19192b0808080808, 0x19192b0808190819,
    0x19192b0808192b19, 0x19192b08192b1908, 0x19192b1919080808, 0x19192b2b08082b08,
    0x192b080808081908, 0x192b080808190808, 0x192b080819080808, 0x192b0808192b2b08,
    0x192b081908080808, 0x192b081919191919, 0x192b082b08192b08, 0x192b082b192b0808,
    0x192b190808080808, 0x192b190808081919, 0x192b191908190808, 0x192b19190819082b,
    0x192b19192b081908, 0x192b2b081908082b, 0x2b08080808080808, 0x2b0808080808082b,
    0x2b08080808082b2b, 0x2b08080819080819, 0x2b0808082b08082b, 0x2b08081908081908,
    0x2b08081908192b08, 0x2b08081919080808, 0x2b08082b08190819, 0x2b08190808080819,
    0x2b08190808081908, 0x2b08190808190808, 0x2b08190808191919, 0x2b08190819080808,
    0x2b081908192b0808, 0x2b08191908080808, 0x2b0819191908192b, 0x2b0819192b191908,
    0x2b08192b08082b19, 0x2b08192b19080808, 0x2b08192b192b0808, 0x2b082b080808082b,
    0x2b082b1908081908, 0x2b082b2b08190819, 0x2b19080808081908, 0x2b19080808190808,
    0x2b190808082b1908, 0x2b19080819080808, 0x2b1908082b2b0819, 0x2b1908190819192b,
    0x2b1908192b080808, 0x2b19082b19081919, 0x2b19190808080808, 0x2b191908082b082b,
    0x2b19190819081908, 0x2b19191919190819, 0x2b192b082b080819, 0x2b192b19082b0808,
    0x2b2b08080808082b, 0x2b2b080819190808, 0x2b2b08082b081919, 0x2b2b081908082b19,
    0x2b2b082b08080808, 0x2b2b190808192b08, 0x2b2b2b0819190808, 0x2b2b2b1908081908,
];

/// Convert IEEE-754 binary16 bit pattern to `f32`.
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let frac = (bits & 0x03FF) as u32;
    let out_bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            let mut m = frac;
            let mut e = 127 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            sign | (e << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | 0x7F80_0000 | (frac << 13)
    } else {
        sign | ((exp + 112) << 23) | (frac << 13)
    };
    f32::from_bits(out_bits)
}

#[inline]
fn read_f16(bytes: &[u8]) -> f32 {
    f16_to_f32(u16::from_le_bytes([bytes[0], bytes[1]]))
}

/// Reference CPU GEMV for `Q8_0` weights `[k, n]`.
pub fn gemv_q8_0_ref(weights: &[u8], x: &[f32], n_rows: usize) -> Vec<f32> {
    let k = x.len();
    assert!(k % 32 == 0);
    let nb = k / 32;
    let row_bytes = nb * 34;
    assert_eq!(weights.len(), n_rows * row_bytes);
    let mut out = vec![0.0f32; n_rows];
    for r in 0..n_rows {
        let row = &weights[r * row_bytes..(r + 1) * row_bytes];
        let mut acc = 0.0f32;
        for b in 0..nb {
            let blk = &row[b * 34..(b + 1) * 34];
            let d = read_f16(&blk[0..2]);
            let xb = &x[b * 32..(b + 1) * 32];
            let mut sum = 0.0f32;
            for i in 0..32 {
                sum += (blk[2 + i] as i8 as f32) * xb[i];
            }
            acc += d * sum;
        }
        out[r] = acc;
    }
    out
}

/// Reference CPU GEMV for `Q2_0` weights `[k, n]` (`val = (q - 1) * d`).
pub fn gemv_q2_0_ref(weights: &[u8], x: &[f32], n_rows: usize) -> Vec<f32> {
    let k = x.len();
    assert!(k % 64 == 0);
    let nb = k / 64;
    let row_bytes = nb * 18;
    assert_eq!(weights.len(), n_rows * row_bytes);
    let mut out = vec![0.0f32; n_rows];
    for r in 0..n_rows {
        let row = &weights[r * row_bytes..(r + 1) * row_bytes];
        let mut acc = 0.0f32;
        for b in 0..nb {
            let blk = &row[b * 18..(b + 1) * 18];
            let d = read_f16(&blk[0..2]);
            let xb = &x[b * 64..(b + 1) * 64];
            let mut sum = 0.0f32;
            for i in 0..16 {
                let q = blk[2 + i];
                sum += (((q & 3) as f32) - 1.0) * xb[4 * i];
                sum += ((((q >> 2) & 3) as f32) - 1.0) * xb[4 * i + 1];
                sum += ((((q >> 4) & 3) as f32) - 1.0) * xb[4 * i + 2];
                sum += ((((q >> 6) & 3) as f32) - 1.0) * xb[4 * i + 3];
            }
            acc += d * sum;
        }
        out[r] = acc;
    }
    out
}

/// Reference CPU GEMV for `IQ4_NL` weights `[k, n]`.
pub fn gemv_iq4_nl_ref(weights: &[u8], x: &[f32], n_rows: usize) -> Vec<f32> {
    let k = x.len();
    assert!(k % 32 == 0);
    let nb = k / 32;
    let row_bytes = nb * 18;
    assert_eq!(weights.len(), n_rows * row_bytes);
    let mut out = vec![0.0f32; n_rows];
    for r in 0..n_rows {
        let row = &weights[r * row_bytes..(r + 1) * row_bytes];
        let mut acc = 0.0f32;
        for b in 0..nb {
            let blk = &row[b * 18..(b + 1) * 18];
            let d = read_f16(&blk[0..2]);
            let xb = &x[b * 32..(b + 1) * 32];
            let mut sum = 0.0f32;
            for i in 0..16 {
                let q = blk[2 + i];
                sum += KVALUES_IQ4NL[(q & 0x0F) as usize] * xb[i];
                sum += KVALUES_IQ4NL[(q >> 4) as usize] * xb[16 + i];
            }
            acc += d * sum;
        }
        out[r] = acc;
    }
    out
}

/// Reference CPU GEMV for `IQ2_XXS` weights `[k, n]`.
pub fn gemv_iq2_xxs_ref(weights: &[u8], x: &[f32], n_rows: usize) -> Vec<f32> {
    let k = x.len();
    assert!(k % 256 == 0);
    let nb = k / 256;
    let row_bytes = nb * 66;
    assert_eq!(weights.len(), n_rows * row_bytes);
    let mut out = vec![0.0f32; n_rows];
    for r in 0..n_rows {
        let row = &weights[r * row_bytes..(r + 1) * row_bytes];
        let mut acc = 0.0f32;
        for b in 0..nb {
            let blk = &row[b * 66..(b + 1) * 66];
            let d = read_f16(&blk[0..2]);
            for ib32 in 0..8 {
                let off = 2 + ib32 * 8;
                let aux32_s = u32::from_le_bytes([
                    blk[off + 4],
                    blk[off + 5],
                    blk[off + 6],
                    blk[off + 7],
                ]);
                let db = d * (0.5 + (aux32_s >> 28) as f32) * 0.25;
                let xb = &x[b * 256 + ib32 * 32..b * 256 + (ib32 + 1) * 32];
                let mut sum = 0.0f32;
                for l in 0..4 {
                    let g = IQ2XXS_GRID[blk[off + l] as usize].to_le_bytes();
                    let s7 = ((aux32_s >> (7 * l)) & 0x7F) as u8;
                    let signs = s7 | (((s7.count_ones() as u8) & 1) << 7);
                    for j in 0..8 {
                        let sign = if (signs & (1u8 << j)) != 0 { -1.0 } else { 1.0 };
                        sum += (g[j] as f32) * sign * xb[8 * l + j];
                    }
                }
                acc += db * sum;
            }
        }
        out[r] = acc;
    }
    out
}

/// Apply Inkling-2-Mini SiTU activation (`beta=4.0`, `linear_beta=25.0`) to concatenated `[gate, up]`.
pub fn situ_ref(gate_up: &[f32]) -> Vec<f32> {
    assert!(gate_up.len() % 2 == 0);
    let half = gate_up.len() / 2;
    let mut out = vec![0.0f32; half];
    for i in 0..half {
        let g = gate_up[i];
        let u = gate_up[half + i];
        let curved = 4.0 * (g / 4.0).tanh();
        let sig = 1.0 / (1.0 + (-g).exp());
        let up_c = 25.0 * (u / 25.0).tanh();
        out[i] = (curved * sig) * up_c;
    }
    out
}

/// Reference CPU GEMV for `Q6_K` weights `[k, n]`.
pub fn gemv_q6_k_ref(weights: &[u8], x: &[f32], n_rows: usize) -> Vec<f32> {
    let k = x.len();
    assert!(k % 256 == 0);
    let nb = k / 256;
    let row_bytes = nb * 210;
    assert_eq!(weights.len(), n_rows * row_bytes);
    let mut out = vec![0.0f32; n_rows];
    for r in 0..n_rows {
        let row = &weights[r * row_bytes..(r + 1) * row_bytes];
        let mut acc = 0.0f32;
        for b in 0..nb {
            let blk = &row[b * 210..(b + 1) * 210];
            let ql_base = &blk[0..128];
            let qh_base = &blk[128..192];
            let sc_base = &blk[192..208];
            let d = read_f16(&blk[208..210]);
            let mut block_sum = 0.0f32;
            for half in 0..2 {
                let ql = &ql_base[half * 64..(half + 1) * 64];
                let qh = &qh_base[half * 32..(half + 1) * 32];
                let sc = &sc_base[half * 8..(half + 1) * 8];
                let xh = &x[b * 256 + half * 128..b * 256 + (half + 1) * 128];
                for l in 0..32 {
                    let is = l / 16;
                    let q1 = (((ql[l] & 0x0F) | (((qh[l] >> 0) & 3) << 4)) as i32) - 32;
                    let q2 = (((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) as i32) - 32;
                    let q3 = (((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i32) - 32;
                    let q4 = (((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i32) - 32;
                    block_sum += (sc[is] as i8 as f32) * (q1 as f32) * xh[l];
                    block_sum += (sc[is + 2] as i8 as f32) * (q2 as f32) * xh[l + 32];
                    block_sum += (sc[is + 4] as i8 as f32) * (q3 as f32) * xh[l + 64];
                    block_sum += (sc[is + 6] as i8 as f32) * (q4 as f32) * xh[l + 96];
                }
            }
            acc += d * block_sum;
        }
        out[r] = acc;
    }
    out
}

/// Reference CPU dequantization of one `Q4_K` row (used for `token_embd.weight` lookup).
pub fn dequant_q4_k_row_ref(row_bytes: &[u8], k: usize) -> Vec<f32> {
    assert!(k % 256 == 0);
    let nb = k / 256;
    assert_eq!(row_bytes.len(), nb * 144);
    let mut out = vec![0.0f32; k];
    for b in 0..nb {
        let blk = &row_bytes[b * 144..(b + 1) * 144];
        let d = read_f16(&blk[0..2]);
        let dmin = read_f16(&blk[2..4]);
        let scales = &blk[4..16];
        let qs = &blk[16..144];
        let dst = &mut out[b * 256..(b + 1) * 256];
        for j in 0..4 {
            let (sc0, m0) = decode_k4_scale_min(2 * j, scales);
            let (sc1, m1) = decode_k4_scale_min(2 * j + 1, scales);
            let d0 = d * (sc0 as f32);
            let min0 = dmin * (m0 as f32);
            let d1 = d * (sc1 as f32);
            let min1 = dmin * (m1 as f32);
            let q = &qs[j * 32..(j + 1) * 32];
            for l in 0..32 {
                dst[j * 64 + l] = d0 * ((q[l] & 0x0F) as f32) - min0;
                dst[j * 64 + 32 + l] = d1 * ((q[l] >> 4) as f32) - min1;
            }
        }
    }
    out
}

#[inline]
fn decode_k4_scale_min(idx: usize, scales: &[u8]) -> (u8, u8) {
    if idx < 4 {
        (scales[idx] & 63, scales[idx + 4] & 63)
    } else {
        let sc = (scales[idx + 4] & 0x0F) | ((scales[idx - 4] >> 6) << 4);
        let mn = (scales[idx + 4] >> 4) | ((scales[idx] >> 6) << 4);
        (sc, mn)
    }
}
