use std::collections::HashMap;
use std::path::Path;

use crate::expert_store::{ExpertStore, ExpertStoreStats};
use crate::gguf::{GgmlType, GgufFile};
use crate::metal::{CommandBatch, ComputePipeline, MetalBuffer, MetalContext};

const GEMV_SHADER_SRC: &str = include_str!("../shaders/gemv.metal");
const INKLING_SHADER_SRC: &str = include_str!("../shaders/inkling.metal");
const PREFILL_SHADER_SRC: &str = include_str!("../shaders/prefill.metal");

pub const N_EMBD: usize = 2304;
pub const N_HEAD: usize = 24;
pub const N_HEAD_KV: usize = 8;
pub const HEAD_DIM: usize = 128;
pub const N_REL: usize = 16;
pub const REL_EXTENT: usize = 1024;
pub const SWA_WINDOW: usize = 1024;
pub const N_EXPERT: usize = 128;
pub const N_FF_EXP: usize = 1152;
pub const VOCAB_UNPADDED: usize = 200_058;
pub const N_PHYS_LAYERS: usize = 24;
pub const N_CACHE_SLOTS: usize = 48;
pub const CONV_CHANNELS_PER_SLOT: usize = 2 * (N_HEAD_KV * HEAD_DIM) + 2 * N_EMBD;
pub const CONV_TAPS_STORED: usize = 3;
pub const CONV_SLOT_BYTES: usize = CONV_CHANNELS_PER_SLOT * CONV_TAPS_STORED * 4;
pub const LOG_SCALE_FLOOR: f32 = 8192.0;
pub const LOG_SCALE_ALPHA: f32 = 0.1;
pub const RMS_EPS: f32 = 1.0e-6;
pub const LOGIT_SOFTCAP: f32 = 30.0;
pub const ARGMAX_PARTIALS: usize = (VOCAB_UNPADDED + 255) / 256;
pub const MAX_ATTN_SPLITS: usize = 16;
pub const PREFILL_CHUNK: usize = 512;
pub const MAX_VERIFY_TOKENS: usize = 16;
pub const N_DSPARK_TAPS: usize = 4;
pub const KV_PAGE_TOKENS: usize = 32;
const N_GLOBAL_LAYERS: usize = 8;
const INITIAL_POOL_PAGES: usize = 64;

/// Verify-tree node descriptor matching Metal `TreeRow` layout.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TreeRow {
    pub ancestors: u32,
    pub parent: u16,
    pub depth: u16,
}

impl TreeRow {
    pub const ROOT_PARENT: u16 = 0xFFFF;

    /// Build a linear chain tree of length `m` (`1..=MAX_VERIFY_TOKENS`).
    pub fn chain(m: usize) -> Vec<Self> {
        let mut out = Vec::with_capacity(m);
        for r in 0..m {
            out.push(Self {
                ancestors: (1u32 << (r + 1)) - 1,
                parent: if r == 0 { Self::ROOT_PARENT } else { (r - 1) as u16 },
                depth: r as u16,
            });
        }
        out
    }
}

/// Storage precision policy for the 8 global KV cache slots (40 SWA slots remain FP16).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvMode {
    F16,
    TurboQuant,
}

/// Contiguous prefill segment: either text token IDs or pre-projected `[n_toks * 2304]` vision embeddings.
pub enum PromptSegment<'a> {
    Tokens(&'a [u32]),
    Embeddings(&'a [f32]),
}

impl PromptSegment<'_> {
    /// Number of sequence positions consumed by this segment.
    pub fn token_len(&self) -> usize {
        match self {
            PromptSegment::Tokens(t) => t.len(),
            PromptSegment::Embeddings(e) => e.len() / N_EMBD,
        }
    }
}

enum SingleInput<'a> {
    Token(u32),
    Embedding(&'a [f32]),
}

enum BatchInput<'a> {
    Tokens(&'a [u32]),
    Embeddings(&'a [f32], usize),
}

/// Compact prefix checkpoint holding INT8 short-conv state, SWA rings, and refcounted global KV page IDs.
pub struct TargetSnapshot {
    pub pos: usize,
    conv_state_i8: Vec<u8>,
    swa_slots: Vec<(Vec<u8>, Vec<u8>)>,
    global_pages: Vec<u32>,
}

impl TargetSnapshot {
    /// Return the approximate host RAM footprint of this snapshot (excluding zero-copy shared global KV pages).
    pub fn host_bytes(&self) -> usize {
        let swa_b: usize = self.swa_slots.iter().map(|(k, v)| k.len() + v.len()).sum();
        self.conv_state_i8.len() + swa_b + self.global_pages.len() * 4
    }
}

#[inline]
fn f32_to_f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let frac = bits & 0x007F_FFFF;
    if exp == 255 {
        return sign | 0x7C00 | if frac != 0 { 0x0200 } else { 0 };
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7BFF;
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        let m = frac | 0x0080_0000;
        let shift = (14 - new_exp) as u32;
        let round = (m >> (shift - 1)) & 1;
        return sign | (((m >> shift) + round) as u16);
    }
    let round = (frac + 0x0000_1000) >> 13;
    let h = ((new_exp as u32) << 10) + round;
    sign | (h.min(0x7BFF) as u16)
}

#[inline]
fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let frac = (bits & 0x03FF) as u32;
    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign);
        }
        let mut e = -14i32;
        let mut m = frac;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        return f32::from_bits(sign | (((e + 127) as u32) << 23) | (m << 13));
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7F80_0000 | (frac << 13));
    }
    f32::from_bits(sign | ((exp + 112) << 23) | (frac << 13))
}

fn quantize_conv_state_i8(src: &[f32]) -> Vec<u8> {
    assert_eq!(src.len() % 32, 0);
    let n_blocks = src.len() / 32;
    let mut out = vec![0u8; n_blocks * 34];
    for b in 0..n_blocks {
        let block = &src[b * 32..(b + 1) * 32];
        let mut amax = 0.0f32;
        for &v in block {
            let av = v.abs();
            if av > amax {
                amax = av;
            }
        }
        let scale_h = f32_to_f16_bits(amax / 127.0);
        let scale_f = f16_bits_to_f32(scale_h);
        let inv = if scale_f > 0.0 { 1.0 / scale_f } else { 0.0 };
        let dst = &mut out[b * 34..(b + 1) * 34];
        dst[0..2].copy_from_slice(&scale_h.to_le_bytes());
        for i in 0..32 {
            dst[2 + i] = (block[i] * inv).round().clamp(-127.0, 127.0) as i8 as u8;
        }
    }
    out
}

fn dequantize_conv_state_i8(q8: &[u8], dst: &mut [f32]) {
    assert_eq!(dst.len() % 32, 0);
    let n_blocks = dst.len() / 32;
    assert_eq!(q8.len(), n_blocks * 34);
    for b in 0..n_blocks {
        let src = &q8[b * 34..(b + 1) * 34];
        let scale = f16_bits_to_f32(u16::from_le_bytes([src[0], src[1]]));
        let out = &mut dst[b * 32..(b + 1) * 32];
        for i in 0..32 {
            out[i] = scale * (src[2 + i] as i8 as f32);
        }
    }
}

struct GlobalKvPool {
    is_turbo: bool,
    k_page_bytes: usize,
    v_page_bytes: usize,
    vs_page_bytes: usize,
    capacity_pages: usize,
    k_buf: MetalBuffer,
    v_buf: MetalBuffer,
    v_scale_buf: MetalBuffer,
    refcounts: Vec<u32>,
    free_list: Vec<u32>,
    active_pages: Vec<u32>,
    page_table_buf: MetalBuffer,
}

impl GlobalKvPool {
    fn new(ctx: &MetalContext, max_ctx: usize, is_turbo: bool) -> Result<Self, String> {
        let (k_page_bytes, v_page_bytes, vs_page_bytes) = if is_turbo {
            (
                N_GLOBAL_LAYERS * N_HEAD_KV * KV_PAGE_TOKENS * 4 * 34,
                N_GLOBAL_LAYERS * N_HEAD_KV * KV_PAGE_TOKENS * 48,
                N_GLOBAL_LAYERS * N_HEAD_KV * KV_PAGE_TOKENS * 2,
            )
        } else {
            let f16_b = N_GLOBAL_LAYERS * N_HEAD_KV * KV_PAGE_TOKENS * HEAD_DIM * 2;
            (f16_b, f16_b, 0)
        };
        let max_logical = (max_ctx + KV_PAGE_TOKENS - 1) / KV_PAGE_TOKENS + 2;
        let capacity_pages = INITIAL_POOL_PAGES.min(max_logical).max(16);
        let k_buf = ctx.alloc_shared(capacity_pages * k_page_bytes)?;
        let v_buf = ctx.alloc_shared(capacity_pages * v_page_bytes)?;
        let v_scale_buf = ctx.alloc_shared((capacity_pages * vs_page_bytes).max(16))?;
        let page_table_buf = ctx.alloc_shared(max_logical * 4)?;
        let free_list: Vec<u32> = (0..capacity_pages as u32).rev().collect();
        Ok(Self {
            is_turbo,
            k_page_bytes,
            v_page_bytes,
            vs_page_bytes,
            capacity_pages,
            k_buf,
            v_buf,
            v_scale_buf,
            refcounts: vec![0; capacity_pages],
            free_list,
            active_pages: Vec::new(),
            page_table_buf,
        })
    }

    fn allocated_bytes(&self) -> usize {
        self.k_buf.len()
            + self.v_buf.len()
            + if self.is_turbo { self.v_scale_buf.len() } else { 0 }
    }

    fn stats(&self) -> (usize, usize) {
        let live = self.refcounts.iter().filter(|&&c| c > 0).count();
        (live, self.capacity_pages)
    }

    fn grow(&mut self, ctx: &MetalContext) -> Result<(), String> {
        let old_cap = self.capacity_pages;
        let new_cap = (old_cap * 2).max(old_cap + 64);
        let mut new_k = ctx.alloc_shared(new_cap * self.k_page_bytes)?;
        let mut new_v = ctx.alloc_shared(new_cap * self.v_page_bytes)?;
        new_k.as_mut_slice::<u8>()[..old_cap * self.k_page_bytes]
            .copy_from_slice(&self.k_buf.as_slice::<u8>()[..old_cap * self.k_page_bytes]);
        new_v.as_mut_slice::<u8>()[..old_cap * self.v_page_bytes]
            .copy_from_slice(&self.v_buf.as_slice::<u8>()[..old_cap * self.v_page_bytes]);
        self.k_buf = new_k;
        self.v_buf = new_v;
        if self.is_turbo {
            let mut new_vs = ctx.alloc_shared(new_cap * self.vs_page_bytes)?;
            new_vs.as_mut_slice::<u8>()[..old_cap * self.vs_page_bytes]
                .copy_from_slice(&self.v_scale_buf.as_slice::<u8>()[..old_cap * self.vs_page_bytes]);
            self.v_scale_buf = new_vs;
        }
        self.refcounts.resize(new_cap, 0);
        for p in ((old_cap as u32)..(new_cap as u32)).rev() {
            self.free_list.push(p);
        }
        self.capacity_pages = new_cap;
        Ok(())
    }

    fn alloc_page(&mut self, ctx: &MetalContext) -> Result<u32, String> {
        if self.free_list.is_empty() {
            self.grow(ctx)?;
        }
        let p = self.free_list.pop().unwrap();
        self.refcounts[p as usize] = 1;
        Ok(p)
    }

    fn copy_page(&mut self, src_page: u32, dst_page: u32) {
        let s = src_page as usize;
        let d = dst_page as usize;
        let kb = self.k_page_bytes;
        self.k_buf
            .as_mut_slice::<u8>()
            .copy_within(s * kb..(s + 1) * kb, d * kb);
        let vb = self.v_page_bytes;
        self.v_buf
            .as_mut_slice::<u8>()
            .copy_within(s * vb..(s + 1) * vb, d * vb);
        if self.is_turbo {
            let sb = self.vs_page_bytes;
            self.v_scale_buf
                .as_mut_slice::<u8>()
                .copy_within(s * sb..(s + 1) * sb, d * sb);
        }
    }

    #[inline]
    fn inc_ref(&mut self, page: u32) {
        self.refcounts[page as usize] += 1;
    }

    #[inline]
    fn dec_ref(&mut self, page: u32) {
        let rc = &mut self.refcounts[page as usize];
        debug_assert!(*rc > 0);
        *rc -= 1;
        if *rc == 0 {
            self.free_list.push(page);
        }
    }

    fn ensure_writable_up_to(
        &mut self,
        ctx: &MetalContext,
        start_pos: usize,
        end_pos: usize,
    ) -> Result<(), String> {
        if end_pos == 0 {
            return Ok(());
        }
        let first_write = start_pos / KV_PAGE_TOKENS;
        let needed = (end_pos + KV_PAGE_TOKENS - 1) / KV_PAGE_TOKENS;
        while self.active_pages.len() < first_write {
            let p = self.alloc_page(ctx)?;
            let idx = self.active_pages.len();
            self.active_pages.push(p);
            self.page_table_buf.as_mut_slice::<u32>()[idx] = p;
        }
        for b in first_write..needed {
            if b < self.active_pages.len() {
                let old_p = self.active_pages[b];
                if self.refcounts[old_p as usize] > 1 {
                    let new_p = self.alloc_page(ctx)?;
                    self.copy_page(old_p, new_p);
                    self.dec_ref(old_p);
                    self.active_pages[b] = new_p;
                    self.page_table_buf.as_mut_slice::<u32>()[b] = new_p;
                }
            } else {
                let new_p = self.alloc_page(ctx)?;
                self.active_pages.push(new_p);
                self.page_table_buf.as_mut_slice::<u32>()[b] = new_p;
            }
        }
        Ok(())
    }

    fn trim_to_pos(&mut self, pos: usize) {
        let keep = (pos + KV_PAGE_TOKENS - 1) / KV_PAGE_TOKENS;
        while self.active_pages.len() > keep {
            let p = self.active_pages.pop().unwrap();
            self.dec_ref(p);
        }
    }

    fn clear_active(&mut self) {
        while let Some(p) = self.active_pages.pop() {
            self.dec_ref(p);
        }
    }

    fn snapshot_pages(&mut self, pos: usize) -> Vec<u32> {
        let n_pages = (pos + KV_PAGE_TOKENS - 1) / KV_PAGE_TOKENS;
        let pages: Vec<u32> = self.active_pages[..n_pages.min(self.active_pages.len())].to_vec();
        for &p in &pages {
            self.inc_ref(p);
        }
        pages
    }

    fn restore_pages(&mut self, pages: &[u32]) {
        self.clear_active();
        for &p in pages {
            self.inc_ref(p);
            self.active_pages.push(p);
        }
        let pt = self.page_table_buf.as_mut_slice::<u32>();
        pt[..pages.len()].copy_from_slice(pages);
    }

    fn release_pages(&mut self, pages: &[u32]) {
        for &p in pages {
            self.dec_ref(p);
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GemvParams {
    k: u32,
    n: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct AttnProjParams {
    k: u32,
    has_dyn: u32,
    in_k_off4: u32,
    in_v_off4: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct MoeParams {
    k: u32,
    n: u32,
    expert_stride_bytes: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct RmsNormParams {
    d: u32,
    n_rows: u32,
    eps: f32,
    has_weight: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct BlockMixNormParams {
    d: u32,
    n_blocks: u32,
    n_queries: u32,
    norm_mode: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct AttnPrepParams {
    n_dist: u32,
    capacity: u32,
    slot_pos: u32,
    has_dyn: u32,
    tau: f32,
    inv_sqrt_scale: f32,
    is_swa: u32,
    global_idx: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct PostAttnMixParams {
    d: u32,
    n_blocks_before: u32,
    push_block: u32,
    apply_ffn_norm: u32,
    inv_sqrt_scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct CtrlPrepParams {
    d: u32,
    is_swa: u32,
    batch: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct CtrlDownParams {
    k: u32,
    n: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct CtrlApplyParams {
    k: u32,
    n: u32,
    is_swa: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct RmsNormCtrlParams {
    d: u32,
    m: u32,
    n_slices: u32,
    single_weight: u32,
    n_parts: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct AttnDecodeParams {
    pos: u32,
    capacity: u32,
    is_swa: u32,
    scale: f32,
    global_idx: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct AttnSplitParams {
    pos: u32,
    capacity: u32,
    is_swa: u32,
    n_splits: u32,
    scale: f32,
    global_idx: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct AttnMergeParams {
    n_splits: u32,
    apply_inv_wht: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GemmParams {
    m: u32,
    n: u32,
    k: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct AttnProjBatchParams {
    m: u32,
    k: u32,
    has_dyn: u32,
    in_k_off4: u32,
    in_v_off4: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Conv4BatchParams {
    channels: u32,
    m: u32,
    has_dynamic: u32,
    head_dim: u32,
    inv_sqrt_scale: f32,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum BatchLogitsMode {
    None,
    LastOnly,
    All,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Conv4CommitParams {
    total_channels: u32,
    tape_step_stride: u32,
    n_keep: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct KvPathCommitParams {
    pos0: u32,
    capacity: u32,
    is_swa: u32,
    n_keep: u32,
    global_idx: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct AttnPrepBatchParams {
    pos0: u32,
    m: u32,
    capacity: u32,
    is_swa: u32,
    has_dyn: u32,
    inv_sqrt_scale: f32,
    use_tree: u32,
    global_idx: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct AttnPrefillParams {
    pos0: u32,
    m: u32,
    capacity: u32,
    is_swa: u32,
    scale: f32,
    use_tree: u32,
    global_idx: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct BlockMixBatchParams {
    d: u32,
    m: u32,
    n_blocks: u32,
    n_queries: u32,
    norm_mode: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct CtrlPrepM8Params {
    d: u32,
    m: u32,
    is_swa: u32,
    batch: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct CtrlApplyM8Params {
    m: u32,
    n: u32,
    k: u32,
    is_swa: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Conv4VerifyKvParams {
    m: u32,
    has_dynamic: u32,
    inv_sqrt_scale: f32,
    tape_step_stride: u32,
    tape_chan_offset: u32,
    use_tree: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct WoPostConvVerifyParams {
    d: u32,
    m: u32,
    n_blocks_before: u32,
    push_block: u32,
    inv_sqrt_scale: f32,
    tape_step_stride: u32,
    tape_chan_offset: u32,
    use_tree: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct MoeReduceConvVerifyParams {
    d: u32,
    m: u32,
    inv_sqrt_scale: f32,
    tape_step_stride: u32,
    tape_chan_offset: u32,
    use_tree: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct MoeBatchParams {
    k: u32,
    n: u32,
    expert_stride_bytes: u32,
    m: u32,
}

struct LoopCtrlOffsets {
    down: usize,
    gain: usize,
    forget: usize,
}

struct LoopLayerOffsets {
    msg_query: usize,
    ctrls: [LoopCtrlOffsets; 4],
}

struct PhysLayerOffsets {
    is_swa: bool,
    attn_res_query: Option<usize>,
    attn_norm: Option<usize>,
    attn_q_inp_norm: Option<usize>,
    attn_k_inp_norm: Option<usize>,
    attn_v_inp_norm: Option<usize>,
    wq: usize,
    wk: usize,
    wv: usize,
    wo: usize,
    w_gate: usize,
    w_rel: usize,
    w_sink: usize,
    attn_q_clip: usize,
    attn_rel_clip: usize,
    attn_rel_bias: usize,
    attn_k_conv: usize,
    attn_v_conv: usize,
    attn_k_conv_proj: Option<usize>,
    attn_v_conv_proj: Option<usize>,
    attn_post_conv: usize,
    ffn_res_query: usize,
    ffn_norm: usize,
    ffn_gate_inp: usize,
    exp_probs_b: usize,
    ffn_gate_up_exps: usize,
    ffn_gate_up_stride: usize,
    ffn_down_exps: usize,
    ffn_down_stride: usize,
    ffn_down_is_iq4: bool,
    ffn_post_conv: usize,
}

struct Pipelines {
    embed_q4_k: ComputePipeline,
    gemv_q8_0: ComputePipeline,
    gemv_q8_0_attn_proj: ComputePipeline,
    gemv_f32_router: ComputePipeline,
    gemv_q6_k: ComputePipeline,
    gemm_q6_k_multi: ComputePipeline,
    gemm_q6_k_multi_subset: ComputePipeline,
    moe_iq2_situ: ComputePipeline,
    moe_q2_down: ComputePipeline,
    moe_iq4_down: ComputePipeline,
    moe_reduce_conv4_add: ComputePipeline,
    rms_norm: ComputePipeline,
    rms_norm_ctrl_finish: ComputePipeline,
    rms_norm_finish: ComputePipeline,
    block_mix_stage1: ComputePipeline,
    block_mix_stage2: ComputePipeline,
    ctrl_concat_batched: ComputePipeline,
    ctrl_down_batched: ComputePipeline,
    ctrl_apply_batched: ComputePipeline,
    attn_prep: ComputePipeline,
    attn_prep_turbo: ComputePipeline,
    attn_decode: ComputePipeline,
    attn_decode_turbo: ComputePipeline,
    attn_split_f16: ComputePipeline,
    attn_split_turbo: ComputePipeline,
    attn_split_merge: ComputePipeline,
    post_attn_conv_stage1: ComputePipeline,
    moe_topk8: ComputePipeline,
    vec_copy: ComputePipeline,
    pass_reset_copy: ComputePipeline,
    softcap_stage1: ComputePipeline,
    softcap_stage2: ComputePipeline,
    softcap_stage1_batch: ComputePipeline,
    softcap_stage2_batch: ComputePipeline,
    embed_q4_k_batch: ComputePipeline,
    gemm_q8_0: ComputePipeline,
    gemm_q8_0_m2: ComputePipeline,
    gemm_q8_0_m4: ComputePipeline,
    gemm_q8_0_m8: ComputePipeline,
    gemm_q8_0_m16: ComputePipeline,
    gemm_q8_0_attn_proj_m2: ComputePipeline,
    gemm_q8_0_attn_proj_m4: ComputePipeline,
    gemm_q8_0_attn_proj_m8: ComputePipeline,
    gemm_q8_0_attn_proj_m16: ComputePipeline,
    block_mix_batch: ComputePipeline,
    block_mix_batch_stage1: ComputePipeline,
    block_mix_batch_stage2: ComputePipeline,
    rms_norm_batch_finish: ComputePipeline,
    ctrl_concat_batch: ComputePipeline,
    ctrl_combine_batch: ComputePipeline,
    ctrl_concat_m8_batched: ComputePipeline,
    ctrl_down_m8_batched: ComputePipeline,
    ctrl_apply_m8_batched: ComputePipeline,
    ctrl_down_m16_batched: ComputePipeline,
    ctrl_apply_m16_batched: ComputePipeline,
    conv4_batch: ComputePipeline,
    conv4_verify_kv: ComputePipeline,
    wo_post_conv_verify: ComputePipeline,
    moe_reduce_conv4_verify_add: ComputePipeline,
    conv4_commit_path: ComputePipeline,
    kv_path_commit_f16: ComputePipeline,
    kv_path_commit_turbo: ComputePipeline,
    attn_prep_batch_f16: ComputePipeline,
    attn_prep_batch_turbo: ComputePipeline,
    attn_prefill_f16: ComputePipeline,
    attn_prefill_turbo: ComputePipeline,
    attn_prefill_tiled_f16: ComputePipeline,
    attn_prefill_tiled_turbo: ComputePipeline,
    router_batch: ComputePipeline,
    moe_topk8_batch: ComputePipeline,
    moe_build_buckets: ComputePipeline,
    moe_iq2_grouped: ComputePipeline,
    moe_iq2_prefill_mma: ComputePipeline,
    moe_q2_grouped: ComputePipeline,
    moe_q2_prefill_mma: ComputePipeline,
    moe_iq4_grouped: ComputePipeline,
    moe_iq4_prefill_mma: ComputePipeline,
    moe_reduce_batch: ComputePipeline,
    vec_add_batch: ComputePipeline,
}

struct KvSlotLayout {
    is_swa: bool,
    is_turbo: bool,
    global_idx: usize,
    capacity: usize,
    k_offset: usize,
    v_offset: usize,
}

struct ScratchBuffers {
    cur: MetalBuffer,
    blocks: MetalBuffer,
    prelude: MetalBuffer,
    bank_block: MetalBuffer,
    bank_out: MetalBuffer,
    mixed: MetalBuffer,
    messages: MetalBuffer,
    ctrl_concat: MetalBuffer,
    ctrl_gate: MetalBuffer,
    attn_normed: MetalBuffer,
    q: MetalBuffer,
    g: MetalBuffer,
    r: MetalBuffer,
    s: MetalBuffer,
    k_raw: MetalBuffer,
    v_raw: MetalBuffer,
    k_dyn: MetalBuffer,
    v_dyn: MetalBuffer,
    rel_table: MetalBuffer,
    attn_split_m: MetalBuffer,
    attn_split_l: MetalBuffer,
    attn_split_acc: MetalBuffer,
    attn_out: MetalBuffer,
    wo_out: MetalBuffer,
    ffn_inp: MetalBuffer,
    ffn_normed: MetalBuffer,
    router_logits: MetalBuffer,
    expert_ids: MetalBuffer,
    stream_slot_ids: MetalBuffer,
    expert_weights: MetalBuffer,
    moe_hidden: MetalBuffer,
    moe_partial: MetalBuffer,
    mix_partials: MetalBuffer,
    out_sq_partials: MetalBuffer,
    logits: MetalBuffer,
    argmax_val: MetalBuffer,
    argmax_idx: MetalBuffer,
    out_token: MetalBuffer,
    out_max_logit: MetalBuffer,
}

struct PrefillScratch {
    token_ids: MetalBuffer,
    cur: MetalBuffer,
    blocks: MetalBuffer,
    prelude: MetalBuffer,
    bank_block: MetalBuffer,
    bank_out: MetalBuffer,
    mixed: MetalBuffer,
    messages: MetalBuffer,
    ctrl_concat: MetalBuffer,
    ctrl_gate: MetalBuffer,
    ctrl_gain: MetalBuffer,
    ctrl_forget: MetalBuffer,
    attn_in: MetalBuffer,
    attn_normed: MetalBuffer,
    q: MetalBuffer,
    g: MetalBuffer,
    r: MetalBuffer,
    s: MetalBuffer,
    k_raw: MetalBuffer,
    v_raw: MetalBuffer,
    k_conv: MetalBuffer,
    v_conv: MetalBuffer,
    k_dyn: MetalBuffer,
    v_dyn: MetalBuffer,
    rel_table: MetalBuffer,
    attn_out: MetalBuffer,
    wo_out: MetalBuffer,
    post_conv_out: MetalBuffer,
    ffn_inp: MetalBuffer,
    ffn_normed: MetalBuffer,
    router_logits: MetalBuffer,
    expert_ids: MetalBuffer,
    expert_weights: MetalBuffer,
    exp_counts: MetalBuffer,
    exp_offsets: MetalBuffer,
    bucket_pairs: MetalBuffer,
    active_exps: MetalBuffer,
    active_count: MetalBuffer,
    moe_hidden: MetalBuffer,
    moe_partial: MetalBuffer,
    moe_out: MetalBuffer,
    mix_partials: MetalBuffer,
    out_sq_partials: MetalBuffer,
}

/// Complete single-sequence Inkling-2-Mini 48-visit Metal inference engine.
pub struct InklingModel {
    _gguf_keepalive: Option<GgufFile>,
    ctx: MetalContext,
    weights: MetalBuffer,
    expert_store: Option<ExpertStore>,
    pipes: Pipelines,
    tok_embd_off: usize,
    tok_norm_off: usize,
    output_res_query_off: usize,
    output_norm_off: usize,
    output_weight_off: usize,
    layers: Vec<PhysLayerOffsets>,
    loop_layers: Vec<LoopLayerOffsets>,
    swa_kv_buf: MetalBuffer,
    kv_pool: GlobalKvPool,
    kv_slots: Vec<KvSlotLayout>,
    kv_mode: KvMode,
    conv_state: MetalBuffer,
    conv_tape: MetalBuffer,
    tree_rows: MetalBuffer,
    commit_path_buf: MetalBuffer,
    target_taps: MetalBuffer,
    verify_logits: MetalBuffer,
    verify_argmax_val: MetalBuffer,
    verify_argmax_idx: MetalBuffer,
    verify_out_tokens: MetalBuffer,
    verify_out_max: MetalBuffer,
    swa_backup: Vec<u16>,
    scratch: ScratchBuffers,
    prefill: PrefillScratch,
    max_ctx: usize,
    pos: usize,
}

fn require_tensor(
    gguf: &GgufFile,
    remap: Option<&HashMap<String, usize>>,
    name: &str,
    expected: GgmlType,
) -> Result<usize, String> {
    let t = gguf.tensor(name)?;
    if t.ggml_type != expected {
        return Err(format!(
            "tensor {name} has type {:?}, expected {:?}",
            t.ggml_type, expected
        ));
    }
    if let Some(map) = remap {
        map.get(name)
            .copied()
            .ok_or_else(|| format!("missing remapped tensor {name}"))
    } else {
        Ok(t.abs_offset)
    }
}

fn pack_non_moe_weights(
    ctx: &MetalContext,
    gguf: &GgufFile,
) -> Result<(MetalBuffer, HashMap<String, usize>, usize), String> {
    let mut offsets = HashMap::new();
    let mut total = 0usize;
    for name in &gguf.tensor_order {
        if name.ends_with("_exps.weight") {
            continue;
        }
        let meta = gguf.tensor(name)?;
        total = (total + 63) & !63;
        offsets.insert(name.clone(), total);
        total += meta.nbytes;
    }
    total = (total + 63) & !63;
    let mut buf = ctx.alloc_shared(total)?;
    let dst = buf.as_mut_slice::<u8>();
    for name in &gguf.tensor_order {
        if let Some(&off) = offsets.get(name) {
            let meta = gguf.tensor(name)?;
            dst[off..off + meta.nbytes].copy_from_slice(gguf.tensor_bytes(meta));
        }
    }
    Ok((buf, offsets, total))
}

fn is_swa_phys(ip: usize) -> bool {
    !matches!(ip, 5 | 11 | 17 | 23)
}

fn slot_to_phys(il: usize) -> usize {
    if il < N_PHYS_LAYERS {
        il
    } else {
        6 + (il - N_PHYS_LAYERS) % 12
    }
}

impl InklingModel {
    /// Load `AD-IQ2_M` weights zero-copy onto Metal and pre-allocate KV, conv, and scratch buffers.
    pub fn load(model_path: &Path, max_ctx: usize, kv_mode: KvMode) -> Result<Self, String> {
        Self::load_with_budget(model_path, max_ctx, kv_mode, None, None)
    }

    /// Load `AD-IQ2_M` either full-resident (`budget_mib == None`) or with SSD expert streaming.
    pub fn load_with_budget(
        model_path: &Path,
        max_ctx: usize,
        kv_mode: KvMode,
        budget_mib: Option<usize>,
        pack_path: Option<&Path>,
    ) -> Result<Self, String> {
        if max_ctx < SWA_WINDOW {
            return Err(format!("max_ctx ({max_ctx}) must be at least {SWA_WINDOW}"));
        }
        let gguf = GgufFile::open(model_path)?;
        let combined_src = format!("{GEMV_SHADER_SRC}\n{INKLING_SHADER_SRC}\n{PREFILL_SHADER_SRC}");
        let ctx = MetalContext::new(&combined_src)?;
        let (weights, remap_owned, non_moe_bytes) = if budget_mib.is_some() {
            let (buf, map, bytes) = pack_non_moe_weights(&ctx, &gguf)?;
            (buf, Some(map), bytes)
        } else {
            let buf = ctx.buffer_from_mmap_no_copy(gguf.mmap())?;
            (buf, None, 0usize)
        };
        let remap = remap_owned.as_ref();

        let pipes = Pipelines {
            embed_q4_k: ctx.pipeline("embed_q4_k")?,
            gemv_q8_0: ctx.pipeline("gemv_q8_0")?,
            gemv_q8_0_attn_proj: ctx.pipeline("gemv_q8_0_attn_proj")?,
            gemv_f32_router: ctx.pipeline("gemv_f32_router")?,
            gemv_q6_k: ctx.pipeline("gemv_q6_k")?,
            gemm_q6_k_multi: ctx.pipeline("gemm_q6_k_multi")?,
            gemm_q6_k_multi_subset: ctx.pipeline("gemm_q6_k_multi_subset")?,
            moe_iq2_situ: ctx.pipeline("moe_iq2_xxs_situ_8exp")?,
            moe_q2_down: ctx.pipeline("moe_q2_0_down_8exp_split")?,
            moe_iq4_down: ctx.pipeline("moe_iq4_nl_down_8exp_split")?,
            moe_reduce_conv4_add: ctx.pipeline("moe_reduce_conv4_add_f32")?,
            rms_norm: ctx.pipeline("rms_norm_f32")?,
            rms_norm_ctrl_finish: ctx.pipeline("rms_norm_ctrl_finish_f32")?,
            rms_norm_finish: ctx.pipeline("rms_norm_finish_f32")?,
            block_mix_stage1: ctx.pipeline("block_mix_stage1_f32")?,
            block_mix_stage2: ctx.pipeline("block_mix_stage2_f32")?,
            ctrl_concat_batched: ctx.pipeline("control_concat_rms_batched")?,
            ctrl_down_batched: ctx.pipeline("control_down_q8_batched")?,
            ctrl_apply_batched: ctx.pipeline("control_apply_q8_batched")?,
            attn_prep: ctx.pipeline("attn_prep_f32")?,
            attn_prep_turbo: ctx.pipeline("attn_prep_turbo_f32")?,
            attn_decode: ctx.pipeline("inkling_attn_decode_f16")?,
            attn_decode_turbo: ctx.pipeline("inkling_attn_decode_turbo")?,
            attn_split_f16: ctx.pipeline("inkling_attn_split_f16")?,
            attn_split_turbo: ctx.pipeline("inkling_attn_split_turbo")?,
            attn_split_merge: ctx.pipeline("inkling_attn_split_merge")?,
            post_attn_conv_stage1: ctx.pipeline("post_attn_conv_stage1_f32")?,
            moe_topk8: ctx.pipeline("moe_topk8_select")?,
            vec_copy: ctx.pipeline("vec_copy_f32")?,
            pass_reset_copy: ctx.pipeline("pass_reset_copy_f32")?,
            softcap_stage1: ctx.pipeline("softcap_argmax_stage1")?,
            softcap_stage2: ctx.pipeline("softcap_argmax_stage2")?,
            softcap_stage1_batch: ctx.pipeline("softcap_argmax_stage1_batch")?,
            softcap_stage2_batch: ctx.pipeline("softcap_argmax_stage2_batch")?,
            embed_q4_k_batch: ctx.pipeline("embed_q4_k_batch")?,
            gemm_q8_0: ctx.pipeline("gemm_q8_0_f32")?,
            gemm_q8_0_m2: ctx.pipeline("gemm_q8_0_m2")?,
            gemm_q8_0_m4: ctx.pipeline("gemm_q8_0_m4")?,
            gemm_q8_0_m8: ctx.pipeline("gemm_q8_0_m8")?,
            gemm_q8_0_m16: ctx.pipeline("gemm_q8_0_m16")?,
            gemm_q8_0_attn_proj_m2: ctx.pipeline("gemm_q8_0_attn_proj_m2")?,
            gemm_q8_0_attn_proj_m4: ctx.pipeline("gemm_q8_0_attn_proj_m4")?,
            gemm_q8_0_attn_proj_m8: ctx.pipeline("gemm_q8_0_attn_proj_m8")?,
            gemm_q8_0_attn_proj_m16: ctx.pipeline("gemm_q8_0_attn_proj_m16")?,
            block_mix_batch: ctx.pipeline("block_mix_batch_f32")?,
            block_mix_batch_stage1: ctx.pipeline("block_mix_batch_stage1_f32")?,
            block_mix_batch_stage2: ctx.pipeline("block_mix_batch_stage2_f32")?,
            rms_norm_batch_finish: ctx.pipeline("rms_norm_batch_finish_f32")?,
            ctrl_concat_batch: ctx.pipeline("control_concat_batch_f32")?,
            ctrl_combine_batch: ctx.pipeline("control_combine_batch_f32")?,
            ctrl_concat_m8_batched: ctx.pipeline("control_concat_rms_m8_batched")?,
            ctrl_down_m8_batched: ctx.pipeline("control_down_q8_m8_batched")?,
            ctrl_apply_m8_batched: ctx.pipeline("control_apply_q8_m8_batched")?,
            ctrl_down_m16_batched: ctx.pipeline("control_down_q8_m16_batched")?,
            ctrl_apply_m16_batched: ctx.pipeline("control_apply_q8_m16_batched")?,
            conv4_batch: ctx.pipeline("conv4_batch_f32")?,
            conv4_verify_kv: ctx.pipeline("conv4_verify_kv_f32")?,
            wo_post_conv_verify: ctx.pipeline("wo_post_conv_verify_f32")?,
            moe_reduce_conv4_verify_add: ctx.pipeline("moe_reduce_conv4_verify_add_f32")?,
            conv4_commit_path: ctx.pipeline("conv4_commit_path_f32")?,
            kv_path_commit_f16: ctx.pipeline("kv_path_commit_f16")?,
            kv_path_commit_turbo: ctx.pipeline("kv_path_commit_turbo")?,
            attn_prep_batch_f16: ctx.pipeline("attn_prep_batch_f16")?,
            attn_prep_batch_turbo: ctx.pipeline("attn_prep_batch_turbo")?,
            attn_prefill_f16: ctx.pipeline("inkling_attn_prefill_f16")?,
            attn_prefill_turbo: ctx.pipeline("inkling_attn_prefill_turbo")?,
            attn_prefill_tiled_f16: ctx.pipeline("inkling_attn_prefill_tiled_f16")?,
            attn_prefill_tiled_turbo: ctx.pipeline("inkling_attn_prefill_tiled_turbo")?,
            router_batch: ctx.pipeline("gemm_f32_router_batch")?,
            moe_topk8_batch: ctx.pipeline("moe_topk8_batch")?,
            moe_build_buckets: ctx.pipeline("moe_build_buckets")?,
            moe_iq2_grouped: ctx.pipeline("moe_iq2_xxs_situ_grouped")?,
            moe_iq2_prefill_mma: ctx.pipeline("moe_iq2_xxs_situ_prefill_mma")?,
            moe_q2_grouped: ctx.pipeline("moe_q2_0_down_grouped")?,
            moe_q2_prefill_mma: ctx.pipeline("moe_q2_0_down_prefill_mma")?,
            moe_iq4_grouped: ctx.pipeline("moe_iq4_nl_down_grouped")?,
            moe_iq4_prefill_mma: ctx.pipeline("moe_iq4_nl_down_prefill_mma")?,
            moe_reduce_batch: ctx.pipeline("moe_reduce_batch_f32")?,
            vec_add_batch: ctx.pipeline("vec_add_batch_f32")?,
        };

        let tok_embd_off = require_tensor(&gguf, remap, "token_embd.weight", GgmlType::Q4K)?;
        let tok_norm_off = require_tensor(&gguf, remap, "token_embd_norm.weight", GgmlType::F32)?;
        let output_res_query_off = require_tensor(&gguf, remap, "output_res_query.weight", GgmlType::F32)?;
        let output_norm_off = require_tensor(&gguf, remap, "output_norm.weight", GgmlType::F32)?;
        let output_weight_off = require_tensor(&gguf, remap, "output.weight", GgmlType::Q6K)?;

        let mut layers = Vec::with_capacity(N_PHYS_LAYERS);
        for ip in 0..N_PHYS_LAYERS {
            let is_swa = is_swa_phys(ip);
            let attn_res_query = if ip > 0 {
                Some(require_tensor(
                    &gguf,
                    remap,
                    &format!("blk.{ip}.attn_res_query.weight"),
                    GgmlType::F32,
                )?)
            } else {
                None
            };
            let (attn_norm, attn_q_inp_norm, attn_k_inp_norm, attn_v_inp_norm, attn_k_conv_proj, attn_v_conv_proj) =
                if is_swa {
                    (
                        Some(require_tensor(&gguf, remap, &format!("blk.{ip}.attn_norm.weight"), GgmlType::F32)?),
                        None,
                        None,
                        None,
                        None,
                        None,
                    )
                } else {
                    (
                        None,
                        Some(require_tensor(&gguf, remap, &format!("blk.{ip}.attn_q_inp_norm.weight"), GgmlType::F32)?),
                        Some(require_tensor(&gguf, remap, &format!("blk.{ip}.attn_k_inp_norm.weight"), GgmlType::F32)?),
                        Some(require_tensor(&gguf, remap, &format!("blk.{ip}.attn_v_inp_norm.weight"), GgmlType::F32)?),
                        Some(require_tensor(&gguf, remap, &format!("blk.{ip}.attn_k_conv_proj.weight"), GgmlType::Q8_0)?),
                        Some(require_tensor(&gguf, remap, &format!("blk.{ip}.attn_v_conv_proj.weight"), GgmlType::Q8_0)?),
                    )
                };

            let t_gu = gguf.tensor(&format!("blk.{ip}.ffn_gate_up_exps.weight"))?;
            if t_gu.ggml_type != GgmlType::Iq2Xxs {
                return Err(format!("unexpected gate_up type {:?} at layer {ip}", t_gu.ggml_type));
            }
            let t_dn = gguf.tensor(&format!("blk.{ip}.ffn_down_exps.weight"))?;
            let ffn_down_is_iq4 = match t_dn.ggml_type {
                GgmlType::Iq4Nl => true,
                GgmlType::Q2_0 => false,
                other => return Err(format!("unexpected ffn_down type {other:?} at layer {ip}")),
            };

            layers.push(PhysLayerOffsets {
                is_swa,
                attn_res_query,
                attn_norm,
                attn_q_inp_norm,
                attn_k_inp_norm,
                attn_v_inp_norm,
                wq: require_tensor(&gguf, remap, &format!("blk.{ip}.attn_q.weight"), GgmlType::Q8_0)?,
                wk: require_tensor(&gguf, remap, &format!("blk.{ip}.attn_k.weight"), GgmlType::Q8_0)?,
                wv: require_tensor(&gguf, remap, &format!("blk.{ip}.attn_v.weight"), GgmlType::Q8_0)?,
                wo: require_tensor(&gguf, remap, &format!("blk.{ip}.attn_output.weight"), GgmlType::Q8_0)?,
                w_gate: require_tensor(&gguf, remap, &format!("blk.{ip}.attn_gate.weight"), GgmlType::Q8_0)?,
                w_rel: require_tensor(&gguf, remap, &format!("blk.{ip}.attn_rel.weight"), GgmlType::Q8_0)?,
                w_sink: require_tensor(&gguf, remap, &format!("blk.{ip}.attn_sink_proj.weight"), GgmlType::Q8_0)?,
                attn_q_clip: require_tensor(&gguf, remap, &format!("blk.{ip}.attn_q_clip.weight"), GgmlType::F32)?,
                attn_rel_clip: require_tensor(&gguf, remap, &format!("blk.{ip}.attn_rel_clip.weight"), GgmlType::F32)?,
                attn_rel_bias: require_tensor(&gguf, remap, &format!("blk.{ip}.attn_rel_bias.weight"), GgmlType::F32)?,
                attn_k_conv: require_tensor(&gguf, remap, &format!("blk.{ip}.attn_k_conv.weight"), GgmlType::F32)?,
                attn_v_conv: require_tensor(&gguf, remap, &format!("blk.{ip}.attn_v_conv.weight"), GgmlType::F32)?,
                attn_k_conv_proj,
                attn_v_conv_proj,
                attn_post_conv: require_tensor(&gguf, remap, &format!("blk.{ip}.attn_post_conv.weight"), GgmlType::F32)?,
                ffn_res_query: require_tensor(&gguf, remap, &format!("blk.{ip}.ffn_res_query.weight"), GgmlType::F32)?,
                ffn_norm: require_tensor(&gguf, remap, &format!("blk.{ip}.ffn_norm.weight"), GgmlType::F32)?,
                ffn_gate_inp: require_tensor(&gguf, remap, &format!("blk.{ip}.ffn_gate_inp.weight"), GgmlType::F32)?,
                exp_probs_b: require_tensor(&gguf, remap, &format!("blk.{ip}.exp_probs_b.bias"), GgmlType::F32)?,
                ffn_gate_up_exps: t_gu.abs_offset,
                ffn_gate_up_stride: t_gu.expert_bytes(),
                ffn_down_exps: t_dn.abs_offset,
                ffn_down_stride: t_dn.expert_bytes(),
                ffn_down_is_iq4,
                ffn_post_conv: require_tensor(&gguf, remap, &format!("blk.{ip}.ffn_post_conv.weight"), GgmlType::F32)?,
            });
        }

        let ctrl_names = ["q", "k", "v", "ffn"];
        let mut loop_layers = Vec::with_capacity(12);
        for ip in 6..18 {
            let msg_query = require_tensor(&gguf, remap, &format!("blk.{ip}.loop_msg_query.weight"), GgmlType::F32)?;
            let mut ctrls = Vec::with_capacity(4);
            for name in ctrl_names {
                ctrls.push(LoopCtrlOffsets {
                    down: require_tensor(&gguf, remap, &format!("blk.{ip}.loop_{name}_ctrl_down.weight"), GgmlType::Q8_0)?,
                    gain: require_tensor(&gguf, remap, &format!("blk.{ip}.loop_{name}_ctrl_gain.weight"), GgmlType::Q8_0)?,
                    forget: require_tensor(&gguf, remap, &format!("blk.{ip}.loop_{name}_ctrl_forget.weight"), GgmlType::Q8_0)?,
                });
            }
            let ctrls: [LoopCtrlOffsets; 4] = ctrls.try_into().ok().unwrap();
            loop_layers.push(LoopLayerOffsets { msg_query, ctrls });
        }

        let mut kv_slots = Vec::with_capacity(N_CACHE_SLOTS);
        let mut swa_total_bytes = 0usize;
        let mut next_global = 0usize;
        for il in 0..N_CACHE_SLOTS {
            let ip = slot_to_phys(il);
            let is_swa = is_swa_phys(ip);
            if is_swa {
                let half_bytes = N_HEAD_KV * SWA_WINDOW * HEAD_DIM * 2;
                let k_offset = swa_total_bytes;
                let v_offset = swa_total_bytes + half_bytes;
                swa_total_bytes += 2 * half_bytes;
                kv_slots.push(KvSlotLayout {
                    is_swa: true,
                    is_turbo: false,
                    global_idx: 0,
                    capacity: SWA_WINDOW,
                    k_offset,
                    v_offset,
                });
            } else {
                let gidx = next_global;
                next_global += 1;
                kv_slots.push(KvSlotLayout {
                    is_swa: false,
                    is_turbo: kv_mode == KvMode::TurboQuant,
                    global_idx: gidx,
                    capacity: 0,
                    k_offset: 0,
                    v_offset: 0,
                });
            }
        }
        assert_eq!(next_global, N_GLOBAL_LAYERS);
        let swa_kv_buf = ctx.alloc_shared(swa_total_bytes)?;
        let kv_pool = GlobalKvPool::new(&ctx, max_ctx, kv_mode == KvMode::TurboQuant)?;
        let kv_total_bytes = swa_kv_buf.len() + kv_pool.allocated_bytes();
        let conv_state = ctx.alloc_shared(N_CACHE_SLOTS * CONV_SLOT_BYTES)?;
        let conv_tape = ctx.alloc_shared(MAX_VERIFY_TOKENS * N_CACHE_SLOTS * CONV_CHANNELS_PER_SLOT * 4)?;
        let tree_rows = ctx.alloc_shared(MAX_VERIFY_TOKENS * std::mem::size_of::<TreeRow>())?;
        let commit_path_buf = ctx.alloc_shared(MAX_VERIFY_TOKENS * 4)?;
        let c = if budget_mib.is_some() { MAX_VERIFY_TOKENS } else { PREFILL_CHUNK };
        let target_taps = ctx.alloc_shared(N_DSPARK_TAPS * c * N_EMBD * 4)?;
        let verify_logits = ctx.alloc_shared(MAX_VERIFY_TOKENS * VOCAB_UNPADDED * 4)?;
        let verify_argmax_val = ctx.alloc_shared(MAX_VERIFY_TOKENS * ARGMAX_PARTIALS * 4)?;
        let verify_argmax_idx = ctx.alloc_shared(MAX_VERIFY_TOKENS * ARGMAX_PARTIALS * 4)?;
        let verify_out_tokens = ctx.alloc_shared(MAX_VERIFY_TOKENS * 4)?;
        let verify_out_max = ctx.alloc_shared(MAX_VERIFY_TOKENS * 4)?;

        let scratch = ScratchBuffers {
            cur: ctx.alloc_shared(N_EMBD * 4)?,
            blocks: ctx.alloc_shared(4 * N_EMBD * 4)?,
            prelude: ctx.alloc_shared(N_EMBD * 4)?,
            bank_block: ctx.alloc_shared(N_EMBD * 4)?,
            bank_out: ctx.alloc_shared(N_EMBD * 4)?,
            mixed: ctx.alloc_shared(4 * N_EMBD * 4)?,
            messages: ctx.alloc_shared(4 * N_EMBD * 4)?,
            ctrl_concat: ctx.alloc_shared(3 * 2 * N_EMBD * 4)?,
            ctrl_gate: ctx.alloc_shared(3 * 64 * 4)?,
            attn_normed: ctx.alloc_shared(3 * N_EMBD * 4)?,
            q: ctx.alloc_shared(N_HEAD * HEAD_DIM * 4)?,
            g: ctx.alloc_shared(N_HEAD * HEAD_DIM * 4)?,
            r: ctx.alloc_shared(N_HEAD * N_REL * 4)?,
            s: ctx.alloc_shared(N_HEAD * 4)?,
            k_raw: ctx.alloc_shared(N_HEAD_KV * HEAD_DIM * 4)?,
            v_raw: ctx.alloc_shared(N_HEAD_KV * HEAD_DIM * 4)?,
            k_dyn: ctx.alloc_shared(4 * N_HEAD_KV * 4)?,
            v_dyn: ctx.alloc_shared(4 * N_HEAD_KV * 4)?,
            rel_table: ctx.alloc_shared(N_HEAD * REL_EXTENT * 4)?,
            attn_split_m: ctx.alloc_shared(N_HEAD * MAX_ATTN_SPLITS * 4)?,
            attn_split_l: ctx.alloc_shared(N_HEAD * MAX_ATTN_SPLITS * 4)?,
            attn_split_acc: ctx.alloc_shared(N_HEAD * MAX_ATTN_SPLITS * HEAD_DIM * 4)?,
            attn_out: ctx.alloc_shared(N_HEAD * HEAD_DIM * 4)?,
            wo_out: ctx.alloc_shared(N_EMBD * 4)?,
            ffn_inp: ctx.alloc_shared(N_EMBD * 4)?,
            ffn_normed: ctx.alloc_shared(N_EMBD * 4)?,
            router_logits: ctx.alloc_shared(N_EXPERT * 4)?,
            expert_ids: ctx.alloc_shared(8 * 4)?,
            stream_slot_ids: ctx.alloc_shared(8 * 4)?,
            expert_weights: ctx.alloc_shared(8 * 4)?,
            moe_hidden: ctx.alloc_shared(8 * N_FF_EXP * 4)?,
            moe_partial: ctx.alloc_shared(8 * N_EMBD * 4)?,
            mix_partials: ctx.alloc_shared(18 * 25 * 4)?,
            out_sq_partials: ctx.alloc_shared(4 * 288 * 4)?,
            logits: ctx.alloc_shared(VOCAB_UNPADDED * 4)?,
            argmax_val: ctx.alloc_shared(ARGMAX_PARTIALS * 4)?,
            argmax_idx: ctx.alloc_shared(ARGMAX_PARTIALS * 4)?,
            out_token: ctx.alloc_shared(4)?,
            out_max_logit: ctx.alloc_shared(4)?,
        };

        let prefill = PrefillScratch {
            token_ids: ctx.alloc_shared(c * 4)?,
            cur: ctx.alloc_shared(c * N_EMBD * 4)?,
            blocks: ctx.alloc_shared(4 * c * N_EMBD * 4)?,
            prelude: ctx.alloc_shared(c * N_EMBD * 4)?,
            bank_block: ctx.alloc_shared(c * N_EMBD * 4)?,
            bank_out: ctx.alloc_shared(c * N_EMBD * 4)?,
            mixed: ctx.alloc_shared(4 * c * N_EMBD * 4)?,
            messages: ctx.alloc_shared(4 * c * N_EMBD * 4)?,
            ctrl_concat: ctx.alloc_shared(c * 2 * N_EMBD * 4)?,
            ctrl_gate: ctx.alloc_shared(c * 64 * 4)?,
            ctrl_gain: ctx.alloc_shared(c * N_EMBD * 4)?,
            ctrl_forget: ctx.alloc_shared(c * N_EMBD * 4)?,
            attn_in: ctx.alloc_shared(3 * c * N_EMBD * 4)?,
            attn_normed: ctx.alloc_shared(3 * c * N_EMBD * 4)?,
            q: ctx.alloc_shared(c * N_HEAD * HEAD_DIM * 4)?,
            g: ctx.alloc_shared(c * N_HEAD * HEAD_DIM * 4)?,
            r: ctx.alloc_shared(c * N_HEAD * N_REL * 4)?,
            s: ctx.alloc_shared(c * N_HEAD * 4)?,
            k_raw: ctx.alloc_shared(c * N_HEAD_KV * HEAD_DIM * 4)?,
            v_raw: ctx.alloc_shared(c * N_HEAD_KV * HEAD_DIM * 4)?,
            k_conv: ctx.alloc_shared(c * N_HEAD_KV * HEAD_DIM * 4)?,
            v_conv: ctx.alloc_shared(c * N_HEAD_KV * HEAD_DIM * 4)?,
            k_dyn: ctx.alloc_shared(c * 4 * N_HEAD_KV * 4)?,
            v_dyn: ctx.alloc_shared(c * 4 * N_HEAD_KV * 4)?,
            rel_table: ctx.alloc_shared(c * N_HEAD * REL_EXTENT * 4)?,
            attn_out: ctx.alloc_shared(c * N_HEAD * HEAD_DIM * 4)?,
            wo_out: ctx.alloc_shared(c * N_EMBD * 4)?,
            post_conv_out: ctx.alloc_shared(c * N_EMBD * 4)?,
            ffn_inp: ctx.alloc_shared(c * N_EMBD * 4)?,
            ffn_normed: ctx.alloc_shared(c * N_EMBD * 4)?,
            router_logits: ctx.alloc_shared(c * N_EXPERT * 4)?,
            expert_ids: ctx.alloc_shared(c * 8 * 4)?,
            expert_weights: ctx.alloc_shared(c * 8 * 4)?,
            exp_counts: ctx.alloc_shared(N_EXPERT * 4)?,
            exp_offsets: ctx.alloc_shared(N_EXPERT * 4)?,
            bucket_pairs: ctx.alloc_shared(c * 8 * 4)?,
            active_exps: ctx.alloc_shared(N_EXPERT * 4)?,
            active_count: ctx.alloc_shared(4)?,
            moe_hidden: ctx.alloc_shared(c * 8 * N_FF_EXP * 4)?,
            moe_partial: ctx.alloc_shared(c * 8 * N_EMBD * 4)?,
            moe_out: ctx.alloc_shared(c * N_EMBD * 4)?,
            mix_partials: ctx.alloc_shared(MAX_VERIFY_TOKENS * 18 * 25 * 4)?,
            out_sq_partials: ctx.alloc_shared(MAX_VERIFY_TOKENS * 4 * 144 * 4)?,
        };

        let (expert_store, gguf_keepalive) = if let Some(mib) = budget_mib {
            let budget_bytes = mib.saturating_mul(1024 * 1024);
            let overhead = non_moe_bytes + kv_total_bytes + 128 * 1024 * 1024;
            let expert_budget = budget_bytes.saturating_sub(overhead).max(64 * 1024 * 1024);
            let store = ExpertStore::open(&ctx, &gguf, model_path, pack_path, expert_budget)?;
            drop(gguf);
            (Some(store), None)
        } else {
            (None, Some(gguf))
        };

        let mut model = Self {
            _gguf_keepalive: gguf_keepalive,
            ctx,
            weights,
            expert_store,
            pipes,
            tok_embd_off,
            tok_norm_off,
            output_res_query_off,
            output_norm_off,
            output_weight_off,
            layers,
            loop_layers,
            swa_kv_buf,
            kv_pool,
            kv_slots,
            kv_mode,
            conv_state,
            conv_tape,
            tree_rows,
            commit_path_buf,
            target_taps,
            verify_logits,
            verify_argmax_val,
            verify_argmax_idx,
            verify_out_tokens,
            verify_out_max,
            swa_backup: Vec::new(),
            scratch,
            prefill,
            max_ctx,
            pos: 0,
        };
        model.reset();
        Ok(model)
    }

    /// Return the configured global KV storage precision mode.
    pub fn kv_mode(&self) -> KvMode {
        self.kv_mode
    }

    /// Return true when budgeted SSD expert streaming is active.
    pub fn is_budgeted(&self) -> bool {
        self.expert_store.is_some()
    }

    /// Return live SSD expert-streaming cache statistics if budgeted mode is enabled.
    pub fn expert_store_stats(&self) -> Option<ExpertStoreStats> {
        self.expert_store.as_ref().map(ExpertStore::stats)
    }

    /// Capture a compact prefix checkpoint with INT8 short-conv state, SWA rings, and refcounted global KV pages.
    pub fn snapshot_prefix(&mut self) -> TargetSnapshot {
        let pos = self.pos;
        let conv_state_i8 = quantize_conv_state_i8(self.conv_state.as_slice::<f32>());
        let swa = self.swa_kv_buf.as_slice::<u8>();
        let mut swa_slots = Vec::with_capacity(40);
        for slot in &self.kv_slots {
            if !slot.is_swa {
                continue;
            }
            let n_pos = pos.min(slot.capacity);
            let row_b = HEAD_DIM * 2;
            let head_stride = slot.capacity * row_b;
            let copy_b = n_pos * row_b;
            let mut kb = Vec::with_capacity(N_HEAD_KV * copy_b);
            let mut vb = Vec::with_capacity(N_HEAD_KV * copy_b);
            for h in 0..N_HEAD_KV {
                let ks = slot.k_offset + h * head_stride;
                let vs = slot.v_offset + h * head_stride;
                kb.extend_from_slice(&swa[ks..ks + copy_b]);
                vb.extend_from_slice(&swa[vs..vs + copy_b]);
            }
            swa_slots.push((kb, vb));
        }
        let global_pages = self.kv_pool.snapshot_pages(pos);
        TargetSnapshot {
            pos,
            conv_state_i8,
            swa_slots,
            global_pages,
        }
    }

    /// Restore KV cache, INT8 short-conv state, and zero-copy shared global KV pages from a prior prefix snapshot.
    pub fn restore_prefix(&mut self, snap: &TargetSnapshot) {
        dequantize_conv_state_i8(&snap.conv_state_i8, self.conv_state.as_mut_slice::<f32>());
        let swa = self.swa_kv_buf.as_mut_slice::<u8>();
        let pos = snap.pos;
        let mut swa_idx = 0usize;
        for slot in &self.kv_slots {
            if !slot.is_swa {
                continue;
            }
            let (ref kb, ref vb) = snap.swa_slots[swa_idx];
            swa_idx += 1;
            let n_pos = pos.min(slot.capacity);
            let row_b = HEAD_DIM * 2;
            let head_stride = slot.capacity * row_b;
            let copy_b = n_pos * row_b;
            for h in 0..N_HEAD_KV {
                let ks = slot.k_offset + h * head_stride;
                let vs = slot.v_offset + h * head_stride;
                swa[ks..ks + copy_b].copy_from_slice(&kb[h * copy_b..(h + 1) * copy_b]);
                swa[vs..vs + copy_b].copy_from_slice(&vb[h * copy_b..(h + 1) * copy_b]);
            }
        }
        self.kv_pool.restore_pages(&snap.global_pages);
        self.pos = pos;
    }

    /// Decrement global KV page reference counts held by an evicted `TargetSnapshot`.
    pub fn release_snapshot(&mut self, snap: TargetSnapshot) {
        self.kv_pool.release_pages(&snap.global_pages);
    }

    /// Return `(k_page_bytes, v_page_bytes, vs_page_bytes)` for one 32-token global KV pool page.
    pub fn kv_page_byte_sizes(&self) -> (usize, usize, usize) {
        (
            self.kv_pool.k_page_bytes,
            self.kv_pool.v_page_bytes,
            self.kv_pool.vs_page_bytes,
        )
    }

    /// Return `(conv_bytes, swa_slots_count, swa_bytes_per_half, n_global_pages)` metadata for a snapshot.
    pub fn snapshot_layout_info(&self, snap: &TargetSnapshot) -> (usize, usize, usize, usize) {
        let swa_half = snap.swa_slots.first().map(|(k, _)| k.len()).unwrap_or(0);
        (
            snap.conv_state_i8.len(),
            snap.swa_slots.len(),
            swa_half,
            snap.global_pages.len(),
        )
    }

    /// Append the full serialized bytes of `snap` (INT8 conv, valid SWA rows, and active global KV pages) to `out`.
    pub fn encode_snapshot_payload(&self, snap: &TargetSnapshot, out: &mut Vec<u8>) {
        out.extend_from_slice(&snap.conv_state_i8);
        for (kb, vb) in &snap.swa_slots {
            out.extend_from_slice(kb);
            out.extend_from_slice(vb);
        }
        let kb = self.kv_pool.k_page_bytes;
        let vb = self.kv_pool.v_page_bytes;
        let sb = self.kv_pool.vs_page_bytes;
        let k_src = self.kv_pool.k_buf.as_slice::<u8>();
        let v_src = self.kv_pool.v_buf.as_slice::<u8>();
        let vs_src = self.kv_pool.v_scale_buf.as_slice::<u8>();
        for &p in &snap.global_pages {
            let idx = p as usize;
            out.extend_from_slice(&k_src[idx * kb..(idx + 1) * kb]);
            out.extend_from_slice(&v_src[idx * vb..(idx + 1) * vb]);
            if self.kv_pool.is_turbo {
                out.extend_from_slice(&vs_src[idx * sb..(idx + 1) * sb]);
            }
        }
    }

    /// Reconstruct a `TargetSnapshot` from disk payload bytes, allocating fresh pool pages for global KV.
    #[allow(clippy::too_many_arguments)]
    pub fn decode_snapshot_payload(
        &mut self,
        pos: usize,
        conv_bytes: usize,
        swa_slots_count: usize,
        swa_half_bytes: usize,
        n_global_pages: usize,
        data: &[u8],
    ) -> Result<(TargetSnapshot, usize), String> {
        let expected_conv = (N_CACHE_SLOTS * CONV_CHANNELS_PER_SLOT * CONV_TAPS_STORED / 32) * 34;
        if conv_bytes != expected_conv {
            return Err(format!(
                "conv payload size mismatch ({conv_bytes} != {expected_conv})"
            ));
        }
        let expected_swa_slots = self.kv_slots.iter().filter(|s| s.is_swa).count();
        let expected_swa_half = N_HEAD_KV * pos.min(SWA_WINDOW) * HEAD_DIM * 2;
        if swa_slots_count != expected_swa_slots || swa_half_bytes != expected_swa_half {
            return Err(format!(
                "SWA layout mismatch ({swa_slots_count}x{swa_half_bytes} != {expected_swa_slots}x{expected_swa_half})"
            ));
        }
        let expected_pages = (pos + KV_PAGE_TOKENS - 1) / KV_PAGE_TOKENS;
        if n_global_pages != expected_pages {
            return Err(format!(
                "global page count mismatch ({n_global_pages} != {expected_pages})"
            ));
        }
        let kb = self.kv_pool.k_page_bytes;
        let vb = self.kv_pool.v_page_bytes;
        let sb = if self.kv_pool.is_turbo {
            self.kv_pool.vs_page_bytes
        } else {
            0
        };
        let total_needed = conv_bytes
            + swa_slots_count * 2 * swa_half_bytes
            + n_global_pages * (kb + vb + sb);
        if data.len() < total_needed {
            return Err(format!(
                "truncated snapshot payload ({} < {total_needed} bytes)",
                data.len()
            ));
        }

        let mut cursor = 0usize;
        let conv_state_i8 = data[cursor..cursor + conv_bytes].to_vec();
        cursor += conv_bytes;

        let mut swa_slots = Vec::with_capacity(swa_slots_count);
        for _ in 0..swa_slots_count {
            let k_vec = data[cursor..cursor + swa_half_bytes].to_vec();
            cursor += swa_half_bytes;
            let v_vec = data[cursor..cursor + swa_half_bytes].to_vec();
            cursor += swa_half_bytes;
            swa_slots.push((k_vec, v_vec));
        }

        let mut global_pages = Vec::with_capacity(n_global_pages);
        for _ in 0..n_global_pages {
            let p = match self.kv_pool.alloc_page(&self.ctx) {
                Ok(p) => p,
                Err(e) => {
                    self.kv_pool.release_pages(&global_pages);
                    return Err(e);
                }
            };
            let idx = p as usize;
            self.kv_pool.k_buf.as_mut_slice::<u8>()[idx * kb..(idx + 1) * kb]
                .copy_from_slice(&data[cursor..cursor + kb]);
            cursor += kb;
            self.kv_pool.v_buf.as_mut_slice::<u8>()[idx * vb..(idx + 1) * vb]
                .copy_from_slice(&data[cursor..cursor + vb]);
            cursor += vb;
            if self.kv_pool.is_turbo {
                self.kv_pool.v_scale_buf.as_mut_slice::<u8>()[idx * sb..(idx + 1) * sb]
                    .copy_from_slice(&data[cursor..cursor + sb]);
                cursor += sb;
            }
            global_pages.push(p);
        }

        Ok((
            TargetSnapshot {
                pos,
                conv_state_i8,
                swa_slots,
                global_pages,
            },
            cursor,
        ))
    }

    /// Return the active Metal device name.
    pub fn device_name(&self) -> String {
        self.ctx.device_name()
    }

    /// Return total allocated KV cache bytes (fixed 160 MiB SWA rings + elastic paged global KV pool).
    pub fn kv_cache_bytes(&self) -> usize {
        self.swa_kv_buf.len() + self.kv_pool.allocated_bytes()
    }

    /// Return `(live_pages, capacity_pages)` for the 32-token global KV page pool.
    pub fn kv_pool_stats(&self) -> (usize, usize) {
        self.kv_pool.stats()
    }

    /// Reset sequence position, release active global KV pages, and zero all 48 short-conv recurrent states.
    pub fn reset(&mut self) {
        self.conv_state.as_mut_slice::<u8>().fill(0);
        self.kv_pool.clear_active();
        self.pos = 0;
    }

    /// Return the current softcapped logits buffer (valid after a step with `compute_logits = true`).
    pub fn logits(&self) -> &[f32] {
        self.scratch.logits.as_slice::<f32>()
    }

    /// Return the current committed sequence length (next write position).
    pub fn pos(&self) -> usize {
        self.pos
    }

    /// Return the configured maximum sequence length.
    pub fn max_ctx(&self) -> usize {
        self.max_ctx
    }

    /// Return the shared Metal context owned by this model.
    pub fn metal_ctx(&self) -> &MetalContext {
        &self.ctx
    }

    /// Return the zero-copy mmap weight buffer.
    pub fn weights_buf(&self) -> &MetalBuffer {
        &self.weights
    }

    /// Return the byte offset of `token_embd.weight` inside `weights_buf()`.
    pub fn tok_embd_offset(&self) -> usize {
        self.tok_embd_off
    }

    /// Return the byte offset of `token_embd_norm.weight` inside `weights_buf()`.
    pub fn tok_norm_offset(&self) -> usize {
        self.tok_norm_off
    }

    /// Return the softcapped `[MAX_VERIFY_TOKENS, VOCAB_UNPADDED]` logits populated by `forward_verify_batch`.
    pub fn verify_logits(&self) -> &[f32] {
        self.verify_logits.as_slice::<f32>()
    }

    /// Return the byte offset of `output.weight` inside `weights_buf()`.
    pub fn output_weight_offset(&self) -> usize {
        self.output_weight_off
    }

    /// Return the GPU buffer holding captured `[4, m, 2304]` target taps at visits `[5, 23, 41, 48]`.
    pub fn target_taps_buf(&self) -> &MetalBuffer {
        &self.target_taps
    }

    /// Return the shared `embed_q4_k` pipeline for single-token embedding lookup.
    pub fn embed_q4_k_pipeline(&self) -> &ComputePipeline {
        &self.pipes.embed_q4_k
    }

    /// Return the shared `gemm_q8_0_f32` pipeline.
    pub fn gemm_q8_0_pipeline(&self) -> &ComputePipeline {
        &self.pipes.gemm_q8_0
    }

    /// Return the shared `gemm_q6_k_multi` pipeline for multi-row `lm_head` projections.
    pub fn gemm_q6_k_multi_pipeline(&self) -> &ComputePipeline {
        &self.pipes.gemm_q6_k_multi
    }

    /// Return the shared `gemm_q6_k_multi_subset` pipeline for split-range draft `lm_head` projections.
    pub fn gemm_q6_k_multi_subset_pipeline(&self) -> &ComputePipeline {
        &self.pipes.gemm_q6_k_multi_subset
    }

    /// Return the shared `rms_norm_f32` pipeline.
    pub fn rms_norm_pipeline(&self) -> &ComputePipeline {
        &self.pipes.rms_norm
    }

    /// Run a single text token through all 48 visits in one Metal command buffer and advance `pos`.
    pub fn forward_token(&mut self, token_id: u32, compute_logits: bool) -> Result<(u32, f64), String> {
        self.forward_single_inner(SingleInput::Token(token_id), compute_logits, false)
    }

    /// Run a single text token while also capturing the 4 DSpark target taps `[5, 23, 41, 48]`.
    pub fn forward_token_capture(
        &mut self,
        token_id: u32,
        compute_logits: bool,
    ) -> Result<(u32, f64), String> {
        self.forward_single_inner(SingleInput::Token(token_id), compute_logits, true)
    }

    fn forward_single_inner(
        &mut self,
        input: SingleInput<'_>,
        compute_logits: bool,
        capture_taps: bool,
    ) -> Result<(u32, f64), String> {
        if self.pos >= self.max_ctx {
            return Err(format!("position {} exceeds max_ctx {}", self.pos, self.max_ctx));
        }
        self.kv_pool
            .ensure_writable_up_to(&self.ctx, self.pos, self.pos + 1)?;
        if self.expert_store.is_some() {
            return self.forward_single_streamed(input, compute_logits, capture_taps);
        }
        let pos = self.pos;
        if let SingleInput::Embedding(embd) = input {
            self.scratch.cur.as_mut_slice::<f32>()[..N_EMBD].copy_from_slice(&embd[..N_EMBD]);
        }
        let batch = self.ctx.begin_batch()?;

        if let SingleInput::Token(token_id) = input {
            let k_u32 = N_EMBD as u32;
            batch.set_pipeline(&self.pipes.embed_q4_k);
            batch.set_bytes(0, &k_u32);
            batch.set_bytes(1, &token_id);
            batch.set_buffer(2, &self.weights, self.tok_embd_off);
            batch.set_buffer(3, &self.scratch.cur, 0);
            batch.dispatch(((N_EMBD + 63) / 64, 1, 1), (64, 1, 1));

            self.encode_rms_norm(
                &batch,
                &self.scratch.cur,
                0,
                self.tok_norm_off,
                &self.scratch.cur,
                0,
                N_EMBD,
                1,
            );
        }

        self.encode_forward_from_embedding(&batch, pos, compute_logits, capture_taps);
        let timing = batch.commit_and_wait();
        self.pos += 1;

        let next_tok = if compute_logits {
            self.scratch.out_token.as_slice::<u32>()[0]
        } else {
            0
        };
        Ok((next_tok, timing.gpu_seconds))
    }

    fn forward_single_streamed(
        &mut self,
        input: SingleInput<'_>,
        compute_logits: bool,
        capture_taps: bool,
    ) -> Result<(u32, f64), String> {
        let pos = self.pos;
        let ratio = ((pos as f32) + 1.0) / LOG_SCALE_FLOOR;
        let tau = 1.0 + LOG_SCALE_ALPHA * ratio.max(1.0).ln();
        let mut total_gpu_s = 0.0;
        let mut n_blocks = 0usize;

        if let SingleInput::Embedding(embd) = input {
            self.scratch.cur.as_mut_slice::<f32>()[..N_EMBD].copy_from_slice(&embd[..N_EMBD]);
        }
        let mut batch = self.ctx.begin_batch()?;
        if let SingleInput::Token(token_id) = input {
            let k_u32 = N_EMBD as u32;
            batch.set_pipeline(&self.pipes.embed_q4_k);
            batch.set_bytes(0, &k_u32);
            batch.set_bytes(1, &token_id);
            batch.set_buffer(2, &self.weights, self.tok_embd_off);
            batch.set_buffer(3, &self.scratch.cur, 0);
            batch.dispatch(((N_EMBD + 63) / 64, 1, 1), (64, 1, 1));

            self.encode_rms_norm(
                &batch,
                &self.scratch.cur,
                0,
                self.tok_norm_off,
                &self.scratch.cur,
                0,
                N_EMBD,
                1,
            );
        }

        for ip in 0..6 {
            if capture_taps && ip == 5 {
                self.encode_vec_copy(&batch, &self.scratch.cur, 0, &self.target_taps, 0, N_EMBD);
            }
            self.run_streamed_layer(&mut batch, &mut total_gpu_s, ip, ip, pos, &mut n_blocks, false, tau)?;
        }
        self.encode_vec_copy(&batch, &self.scratch.cur, 0, &self.scratch.prelude, 0, N_EMBD);

        for pass in 0..3 {
            if pass > 0 {
                let n4 = (N_EMBD / 4) as u32;
                batch.set_pipeline(&self.pipes.pass_reset_copy);
                batch.set_bytes(0, &n4);
                batch.set_buffer(1, &self.scratch.blocks, 2 * N_EMBD * 4);
                batch.set_buffer(2, &self.scratch.cur, 0);
                batch.set_buffer(3, &self.scratch.prelude, 0);
                batch.set_buffer(4, &self.scratch.bank_block, 0);
                batch.set_buffer(5, &self.scratch.bank_out, 0);
                batch.dispatch((((N_EMBD / 4) + 63) / 64, 1, 1), (64, 1, 1));
                n_blocks = 1;
            }
            for ip in 6..18 {
                let il = if pass == 0 {
                    ip
                } else {
                    N_PHYS_LAYERS + (pass - 1) * 12 + (ip - 6)
                };
                let visit = ip + pass * 12;
                if capture_taps && visit == 23 {
                    self.encode_vec_copy(&batch, &self.scratch.cur, 0, &self.target_taps, N_EMBD * 4, N_EMBD);
                } else if capture_taps && visit == 41 {
                    self.encode_vec_copy(&batch, &self.scratch.cur, 0, &self.target_taps, 2 * N_EMBD * 4, N_EMBD);
                }
                if pass > 0 {
                    let loop_layer = &self.loop_layers[ip - 6];
                    self.encode_block_mix_norm(
                        &batch,
                        &self.scratch.bank_block,
                        &self.scratch.bank_out,
                        loop_layer.msg_query,
                        &self.scratch.messages,
                        1,
                        4,
                        0,
                        self.tok_norm_off,
                        self.tok_norm_off,
                        self.tok_norm_off,
                    );
                }
                self.run_streamed_layer(&mut batch, &mut total_gpu_s, il, ip, pos, &mut n_blocks, pass > 0, tau)?;
            }
        }

        for ip in 18..N_PHYS_LAYERS {
            self.run_streamed_layer(&mut batch, &mut total_gpu_s, ip, ip, pos, &mut n_blocks, false, tau)?;
        }

        if compute_logits || capture_taps {
            self.encode_block_mix_norm(
                &batch,
                &self.scratch.blocks,
                &self.scratch.cur,
                self.output_res_query_off,
                &self.scratch.cur,
                n_blocks,
                1,
                1,
                self.output_norm_off,
                self.output_norm_off,
                self.output_norm_off,
            );
            if capture_taps {
                self.encode_vec_copy(&batch, &self.scratch.cur, 0, &self.target_taps, 3 * N_EMBD * 4, N_EMBD);
            }
        }
        if compute_logits {
            self.encode_single_lm_head(&batch);
        }

        total_gpu_s += batch.commit_and_wait().gpu_seconds;
        self.pos += 1;
        let next_tok = if compute_logits {
            self.scratch.out_token.as_slice::<u32>()[0]
        } else {
            0
        };
        Ok((next_tok, total_gpu_s))
    }

    #[allow(clippy::too_many_arguments)]
    fn run_streamed_layer(
        &mut self,
        batch: &mut CommandBatch,
        total_gpu_s: &mut f64,
        il: usize,
        ip: usize,
        pos: usize,
        n_blocks: &mut usize,
        has_messages: bool,
        tau: f32,
    ) -> Result<(), String> {
        self.encode_layer_pre_moe(batch, il, ip, pos, n_blocks, has_messages, tau);
        let pinned_off = self.expert_store.as_ref().unwrap().pinned_layer_offset(ip);
        if let Some(base_off) = pinned_off {
            let store = self.expert_store.as_ref().unwrap();
            let stride = store.slot_stride();
            let dn_off = base_off + store.down_offset();
            self.encode_layer_moe(
                batch,
                il,
                ip,
                store.slab_buf(),
                base_off,
                stride,
                dn_off,
                stride,
                &self.scratch.expert_ids,
            );
            return Ok(());
        }

        let prev = std::mem::replace(batch, self.ctx.begin_batch()?);
        *total_gpu_s += prev.commit_and_wait().gpu_seconds;

        let mut eids = [0u32; 8];
        eids.copy_from_slice(&self.scratch.expert_ids.as_slice::<u32>()[..8]);
        let slots = self.expert_store.as_mut().unwrap().ensure_experts(ip, &eids)?;
        self.scratch.stream_slot_ids.as_mut_slice::<u32>()[..8].copy_from_slice(&slots);

        let store = self.expert_store.as_ref().unwrap();
        let stride = store.slot_stride();
        let dn_off = store.down_offset();
        self.encode_layer_moe(
            batch,
            il,
            ip,
            store.slab_buf(),
            0,
            stride,
            dn_off,
            stride,
            &self.scratch.stream_slot_ids,
        );
        Ok(())
    }

    /// Prefill a sequence of prompt tokens using chunked batched GEMM + grouped MoE.
    pub fn prefill_tokens(&mut self, tokens: &[u32]) -> Result<(u32, f64), String> {
        self.prefill_segments_inner(&[PromptSegment::Tokens(tokens)], false, None, &mut |_, _, _| Ok(()))
    }

    /// Prefill a prompt while capturing `[5, 23, 41, 48]` taps and invoking `on_chunk(model, pos0, len)` per chunk.
    pub fn prefill_tokens_with_hook<F>(
        &mut self,
        tokens: &[u32],
        mut on_chunk: F,
    ) -> Result<(u32, f64), String>
    where
        F: FnMut(&Self, usize, usize) -> Result<(), String>,
    {
        self.prefill_segments_inner(&[PromptSegment::Tokens(tokens)], true, None, &mut on_chunk)
    }

    /// Prefill a prompt while capturing target taps only for chunks overlapping the trailing `window_tokens` suffix.
    pub fn prefill_tokens_with_hook_window<F>(
        &mut self,
        tokens: &[u32],
        window_tokens: usize,
        mut on_chunk: F,
    ) -> Result<(u32, f64), String>
    where
        F: FnMut(&Self, usize, usize) -> Result<(), String>,
    {
        self.prefill_segments_inner(&[PromptSegment::Tokens(tokens)], true, Some(window_tokens), &mut on_chunk)
    }

    /// Prefill mixed text token and raw vision embedding segments (vision embeddings bypass `token_embd_norm`).
    pub fn prefill_segments(&mut self, segments: &[PromptSegment<'_>]) -> Result<(u32, f64), String> {
        self.prefill_segments_inner(segments, false, None, &mut |_, _, _| Ok(()))
    }

    /// Prefill mixed text and vision segments while capturing target taps and invoking `on_chunk` per chunk.
    pub fn prefill_segments_with_hook<F>(
        &mut self,
        segments: &[PromptSegment<'_>],
        mut on_chunk: F,
    ) -> Result<(u32, f64), String>
    where
        F: FnMut(&Self, usize, usize) -> Result<(), String>,
    {
        self.prefill_segments_inner(segments, true, None, &mut on_chunk)
    }

    /// Prefill mixed segments while capturing target taps only for chunks overlapping the trailing `window_tokens` suffix.
    pub fn prefill_segments_with_hook_window<F>(
        &mut self,
        segments: &[PromptSegment<'_>],
        window_tokens: usize,
        mut on_chunk: F,
    ) -> Result<(u32, f64), String>
    where
        F: FnMut(&Self, usize, usize) -> Result<(), String>,
    {
        self.prefill_segments_inner(segments, true, Some(window_tokens), &mut on_chunk)
    }

    fn prefill_segments_inner(
        &mut self,
        segments: &[PromptSegment<'_>],
        capture_taps: bool,
        capture_window: Option<usize>,
        on_chunk: &mut dyn FnMut(&Self, usize, usize) -> Result<(), String>,
    ) -> Result<(u32, f64), String> {
        let total_len: usize = segments.iter().map(PromptSegment::token_len).sum();
        if total_len == 0 {
            return Err("cannot prefill empty prompt".to_string());
        }
        for seg in segments {
            if let PromptSegment::Embeddings(embd) = seg {
                if embd.len() % N_EMBD != 0 {
                    return Err(format!(
                        "vision embedding length {} is not divisible by {N_EMBD}",
                        embd.len()
                    ));
                }
            }
        }
        if self.pos + total_len > self.max_ctx {
            return Err(format!(
                "prefill end {} exceeds max_ctx {}",
                self.pos + total_len,
                self.max_ctx
            ));
        }

        let capture_start_pos = capture_window.map_or(0, |w| (self.pos + total_len).saturating_sub(w));
        let mut total_sec = 0.0;
        let mut next_tok = 0u32;
        let mut consumed = 0usize;

        for seg in segments {
            let seg_len = seg.token_len();
            if seg_len == 0 {
                continue;
            }
            if self.expert_store.is_some() {
                for idx in 0..seg_len {
                    consumed += 1;
                    let is_last = consumed == total_len;
                    let pos0 = self.pos;
                    let chunk_capture = capture_taps && (pos0 + 1 > capture_start_pos);
                    let inp = match seg {
                        PromptSegment::Tokens(toks) => SingleInput::Token(toks[idx]),
                        PromptSegment::Embeddings(embd) => {
                            SingleInput::Embedding(&embd[idx * N_EMBD..(idx + 1) * N_EMBD])
                        }
                    };
                    let (pred, sec) = self.forward_single_inner(inp, is_last, chunk_capture)?;
                    total_sec += sec;
                    if chunk_capture {
                        on_chunk(self, pos0, 1)?;
                    }
                    if is_last {
                        next_tok = pred;
                    }
                }
                continue;
            }

            let mut offset = 0usize;
            while offset < seg_len {
                let end = (offset + PREFILL_CHUNK).min(seg_len);
                let chunk_len = end - offset;
                consumed += chunk_len;
                let is_last = consumed == total_len;
                let chunk_pos0 = self.pos;
                let chunk_capture = capture_taps && (chunk_pos0 + chunk_len > capture_start_pos);
                let (pred, sec) = if chunk_len == 1 {
                    let inp = match seg {
                        PromptSegment::Tokens(toks) => SingleInput::Token(toks[offset]),
                        PromptSegment::Embeddings(embd) => {
                            SingleInput::Embedding(&embd[offset * N_EMBD..(offset + 1) * N_EMBD])
                        }
                    };
                    self.forward_single_inner(inp, is_last, chunk_capture)?
                } else {
                    let mode = if is_last {
                        BatchLogitsMode::LastOnly
                    } else {
                        BatchLogitsMode::None
                    };
                    let inp = match seg {
                        PromptSegment::Tokens(toks) => BatchInput::Tokens(&toks[offset..end]),
                        PromptSegment::Embeddings(embd) => BatchInput::Embeddings(
                            &embd[offset * N_EMBD..end * N_EMBD],
                            chunk_len,
                        ),
                    };
                    self.forward_batch_chunk_inner(inp, mode, chunk_capture, false, false)?
                };
                total_sec += sec;
                if chunk_capture {
                    on_chunk(self, chunk_pos0, chunk_len)?;
                }
                if is_last {
                    next_tok = pred;
                }
                offset = end;
            }
        }
        Ok((next_tok, total_sec))
    }

    /// Run a chunk of `2..=PREFILL_CHUNK` tokens through all 48 visits in one Metal command buffer.
    #[allow(dead_code)]
    pub fn forward_batch_chunk(&mut self, tokens: &[u32], compute_last_logits: bool) -> Result<(u32, f64), String> {
        let mode = if compute_last_logits {
            BatchLogitsMode::LastOnly
        } else {
            BatchLogitsMode::None
        };
        self.forward_batch_chunk_inner(BatchInput::Tokens(tokens), mode, false, false, false)
    }

    /// Verify `2..=16` linear speculative tokens in one command buffer without committing `pos`.
    pub fn forward_verify_batch(&mut self, tokens: &[u32]) -> Result<(Vec<u32>, f64), String> {
        let tree = TreeRow::chain(tokens.len());
        self.forward_verify_tree(tokens, &tree)
    }

    /// Verify a `2..=16` node speculative tree in one command buffer without committing `pos`.
    pub fn forward_verify_tree(
        &mut self,
        tokens: &[u32],
        tree: &[TreeRow],
    ) -> Result<(Vec<u32>, f64), String> {
        let m = tokens.len();
        if !(2..=MAX_VERIFY_TOKENS).contains(&m) || tree.len() != m {
            return Err(format!("verify tree len {m} outside 2..={MAX_VERIFY_TOKENS}"));
        }
        if self.pos + m > self.max_ctx {
            return Err(format!(
                "verify batch end {} exceeds max_ctx {}",
                self.pos + m,
                self.max_ctx
            ));
        }
        let pos0 = self.pos;
        if pos0 + m > SWA_WINDOW {
            self.backup_swa_ring_slots(pos0, m);
        }
        self.tree_rows.as_mut_slice::<TreeRow>()[..m].copy_from_slice(tree);
        let use_tree = !tree.iter().enumerate().all(|(i, r)| {
            r.depth == i as u16
                && r.parent == if i == 0 { TreeRow::ROOT_PARENT } else { (i - 1) as u16 }
                && r.ancestors == ((1u32 << (i + 1)) - 1)
        });
        let (_, sec) = self.forward_batch_chunk_inner(
            BatchInput::Tokens(tokens),
            BatchLogitsMode::All,
            true,
            true,
            use_tree,
        )?;
        self.pos = pos0;
        let preds = self.verify_out_tokens.as_slice::<u32>()[..m].to_vec();
        Ok((preds, sec))
    }

    /// Commit `n_keep` (`1..=m`) linear tokens after `forward_verify_batch`, rolling back rejected conv and SWA entries.
    pub fn commit_verify(&mut self, m: usize, n_keep: usize) {
        let mut path = [0usize; MAX_VERIFY_TOKENS];
        for (i, slot) in path.iter_mut().take(n_keep).enumerate() {
            *slot = i;
        }
        self.commit_verify_tree(m, &path[..n_keep]);
    }

    /// Encode conv-state and optional KV-path compaction for an accepted tree path onto an existing `CommandBatch`.
    pub fn encode_commit_verify_tree(
        &mut self,
        batch: &CommandBatch,
        m: usize,
        path_rows: &[usize],
    ) {
        let n_keep = path_rows.len();
        assert!((1..=m).contains(&n_keep) && m <= MAX_VERIFY_TOKENS && path_rows[0] == 0);
        let pos0 = self.pos;
        let path_u32 = self.commit_path_buf.as_mut_slice::<u32>();
        let mut needs_kv_compact = false;
        for (d, &r) in path_rows.iter().enumerate() {
            path_u32[d] = r as u32;
            if r != d {
                needs_kv_compact = true;
            }
        }

        let total_channels = N_CACHE_SLOTS * CONV_CHANNELS_PER_SLOT;
        let conv_p = Conv4CommitParams {
            total_channels: total_channels as u32,
            tape_step_stride: total_channels as u32,
            n_keep: n_keep as u32,
        };
        batch.set_pipeline(&self.pipes.conv4_commit_path);
        batch.set_bytes(0, &conv_p);
        batch.set_buffer(1, &self.conv_tape, 0);
        batch.set_buffer(2, &self.commit_path_buf, 0);
        batch.set_buffer(3, &self.conv_state, 0);
        batch.dispatch(((total_channels + 63) / 64, 1, 1), (64, 1, 1));

        if needs_kv_compact {
            for kv_slot in &self.kv_slots {
                let kp = KvPathCommitParams {
                    pos0: pos0 as u32,
                    capacity: kv_slot.capacity as u32,
                    is_swa: u32::from(kv_slot.is_swa),
                    n_keep: n_keep as u32,
                    global_idx: kv_slot.global_idx as u32,
                };
                if kv_slot.is_turbo {
                    batch.set_pipeline(&self.pipes.kv_path_commit_turbo);
                    batch.set_bytes(0, &kp);
                    batch.set_buffer(1, &self.commit_path_buf, 0);
                    batch.set_buffer(2, &self.kv_pool.k_buf, 0);
                    batch.set_buffer(3, &self.kv_pool.v_buf, 0);
                    batch.set_buffer(4, &self.kv_pool.v_scale_buf, 0);
                    batch.set_buffer(5, &self.kv_pool.page_table_buf, 0);
                } else if kv_slot.is_swa {
                    batch.set_pipeline(&self.pipes.kv_path_commit_f16);
                    batch.set_bytes(0, &kp);
                    batch.set_buffer(1, &self.commit_path_buf, 0);
                    batch.set_buffer(2, &self.swa_kv_buf, kv_slot.k_offset);
                    batch.set_buffer(3, &self.swa_kv_buf, kv_slot.v_offset);
                    batch.set_buffer(4, &self.kv_pool.page_table_buf, 0);
                } else {
                    batch.set_pipeline(&self.pipes.kv_path_commit_f16);
                    batch.set_bytes(0, &kp);
                    batch.set_buffer(1, &self.commit_path_buf, 0);
                    batch.set_buffer(2, &self.kv_pool.k_buf, 0);
                    batch.set_buffer(3, &self.kv_pool.v_buf, 0);
                    batch.set_buffer(4, &self.kv_pool.page_table_buf, 0);
                }
                batch.dispatch((N_HEAD_KV, 1, 1), (32, 1, 1));
            }
        }
    }

    /// Finalize host position, SWA rollback, and global page trimming after an encoded commit batch finishes.
    pub fn finish_commit_verify_tree(&mut self, m: usize, n_keep: usize) {
        let pos0 = self.pos;
        if n_keep < m && pos0 + m > SWA_WINDOW {
            self.restore_swa_ring_slots(pos0, m, n_keep);
        }
        self.pos = pos0 + n_keep;
        self.kv_pool.trim_to_pos(self.pos);
    }

    /// Commit an accepted tree path `path_rows` (`path_rows[0] == 0`, strictly increasing) after `forward_verify_tree`.
    pub fn commit_verify_tree(&mut self, m: usize, path_rows: &[usize]) {
        let batch = self.ctx.begin_batch().expect("commit_verify_tree batch");
        self.encode_commit_verify_tree(&batch, m, path_rows);
        let _ = batch.commit_and_wait();
        self.finish_commit_verify_tree(m, path_rows.len());
    }

    fn backup_swa_ring_slots(&mut self, pos0: usize, m: usize) {
        let kv_u16 = self.swa_kv_buf.as_slice::<u16>();
        let n_slots = self.kv_slots.iter().filter(|s| s.is_swa).count();
        let elems_per_row = N_HEAD_KV * HEAD_DIM * 2;
        self.swa_backup.clear();
        self.swa_backup.reserve(n_slots * (m - 1) * elems_per_row);
        for kv_slot in &self.kv_slots {
            if !kv_slot.is_swa {
                continue;
            }
            let k_base = kv_slot.k_offset / 2;
            let v_base = kv_slot.v_offset / 2;
            for j in 1..m {
                let slot_pos = (pos0 + j) & (SWA_WINDOW - 1);
                for kh in 0..N_HEAD_KV {
                    let row_off = (kh * kv_slot.capacity + slot_pos) * HEAD_DIM;
                    self.swa_backup
                        .extend_from_slice(&kv_u16[k_base + row_off..k_base + row_off + HEAD_DIM]);
                    self.swa_backup
                        .extend_from_slice(&kv_u16[v_base + row_off..v_base + row_off + HEAD_DIM]);
                }
            }
        }
    }

    fn restore_swa_ring_slots(&mut self, pos0: usize, m: usize, n_keep: usize) {
        let kv_u16 = self.swa_kv_buf.as_mut_slice::<u16>();
        let mut cursor = 0usize;
        let elems_per_tok = N_HEAD_KV * HEAD_DIM * 2;
        for kv_slot in &self.kv_slots {
            if !kv_slot.is_swa {
                continue;
            }
            let k_base = kv_slot.k_offset / 2;
            let v_base = kv_slot.v_offset / 2;
            for j in 1..m {
                if j >= n_keep {
                    let slot_pos = (pos0 + j) & (SWA_WINDOW - 1);
                    let mut c = cursor;
                    for kh in 0..N_HEAD_KV {
                        let row_off = (kh * kv_slot.capacity + slot_pos) * HEAD_DIM;
                        kv_u16[k_base + row_off..k_base + row_off + HEAD_DIM]
                            .copy_from_slice(&self.swa_backup[c..c + HEAD_DIM]);
                        c += HEAD_DIM;
                        kv_u16[v_base + row_off..v_base + row_off + HEAD_DIM]
                            .copy_from_slice(&self.swa_backup[c..c + HEAD_DIM]);
                        c += HEAD_DIM;
                    }
                }
                cursor += elems_per_tok;
            }
        }
    }

    fn forward_batch_chunk_inner(
        &mut self,
        input: BatchInput<'_>,
        logits_mode: BatchLogitsMode,
        capture_taps: bool,
        record_conv_tape: bool,
        use_tree: bool,
    ) -> Result<(u32, f64), String> {
        let m = match input {
            BatchInput::Tokens(tokens) => tokens.len(),
            BatchInput::Embeddings(_, count) => count,
        };
        assert!((2..=PREFILL_CHUNK).contains(&m));
        if self.pos + m > self.max_ctx {
            return Err(format!(
                "batch end {} exceeds max_ctx {}",
                self.pos + m,
                self.max_ctx
            ));
        }
        let pos0 = self.pos;
        self.kv_pool.ensure_writable_up_to(&self.ctx, pos0, pos0 + m)?;
        let tap_stride_bytes = m * N_EMBD * 4;
        match input {
            BatchInput::Tokens(tokens) => {
                self.prefill.token_ids.as_mut_slice::<u32>()[..m].copy_from_slice(tokens);
            }
            BatchInput::Embeddings(embd, count) => {
                self.prefill.cur.as_mut_slice::<f32>()[..count * N_EMBD]
                    .copy_from_slice(&embd[..count * N_EMBD]);
            }
        }

        let batch = self.ctx.begin_batch()?;

        if matches!(input, BatchInput::Tokens(_)) {
            let k_u32 = N_EMBD as u32;
            let m_u32 = m as u32;
            batch.set_pipeline(&self.pipes.embed_q4_k_batch);
            batch.set_bytes(0, &k_u32);
            batch.set_bytes(1, &m_u32);
            batch.set_buffer(2, &self.prefill.token_ids, 0);
            batch.set_buffer(3, &self.weights, self.tok_embd_off);
            batch.set_buffer(4, &self.prefill.cur, 0);
            batch.dispatch(((N_EMBD + 63) / 64, m, 1), (64, 1, 1));

            self.encode_rms_norm(
                &batch,
                &self.prefill.cur,
                0,
                self.tok_norm_off,
                &self.prefill.cur,
                0,
                N_EMBD,
                m,
            );
        }

        let mut n_blocks = 0usize;
        for ip in 0..6 {
            if capture_taps && ip == 5 {
                self.encode_vec_copy(&batch, &self.prefill.cur, 0, &self.target_taps, 0, m * N_EMBD);
            }
            self.encode_layer_batch(&batch, ip, ip, pos0, m, &mut n_blocks, false, record_conv_tape, use_tree);
        }
        self.encode_vec_copy(&batch, &self.prefill.cur, 0, &self.prefill.prelude, 0, m * N_EMBD);

        for pass in 0..3 {
            if pass > 0 {
                self.encode_vec_copy(
                    &batch,
                    &self.prefill.blocks,
                    2 * m * N_EMBD * 4,
                    &self.prefill.bank_block,
                    0,
                    m * N_EMBD,
                );
                self.encode_vec_copy(&batch, &self.prefill.cur, 0, &self.prefill.bank_out, 0, m * N_EMBD);
                self.encode_vec_copy(&batch, &self.prefill.prelude, 0, &self.prefill.cur, 0, m * N_EMBD);
                n_blocks = 1;
            }
            for ip in 6..18 {
                let il = if pass == 0 {
                    ip
                } else {
                    N_PHYS_LAYERS + (pass - 1) * 12 + (ip - 6)
                };
                let visit = ip + pass * 12;
                if capture_taps && visit == 23 {
                    self.encode_vec_copy(
                        &batch,
                        &self.prefill.cur,
                        0,
                        &self.target_taps,
                        tap_stride_bytes,
                        m * N_EMBD,
                    );
                } else if capture_taps && visit == 41 {
                    self.encode_vec_copy(
                        &batch,
                        &self.prefill.cur,
                        0,
                        &self.target_taps,
                        2 * tap_stride_bytes,
                        m * N_EMBD,
                    );
                }
                if pass > 0 {
                    let loop_layer = &self.loop_layers[ip - 6];
                    self.encode_block_mix_batch(
                        &batch,
                        &self.prefill.bank_block,
                        &self.prefill.bank_out,
                        loop_layer.msg_query,
                        &self.prefill.messages,
                        m,
                        1,
                        4,
                        0,
                        self.tok_norm_off,
                        self.tok_norm_off,
                        self.tok_norm_off,
                    );
                }
                self.encode_layer_batch(&batch, il, ip, pos0, m, &mut n_blocks, pass > 0, record_conv_tape, use_tree);
            }
        }

        let mut compacted_last = false;
        for ip in 18..N_PHYS_LAYERS {
            if ip == N_PHYS_LAYERS - 1
                && !capture_taps
                && !record_conv_tape
                && logits_mode != BatchLogitsMode::All
                && m > 7
            {
                self.encode_layer_batch_last_compact(&batch, ip, pos0, m, n_blocks);
                compacted_last = true;
            } else {
                self.encode_layer_batch(&batch, ip, ip, pos0, m, &mut n_blocks, false, record_conv_tape, use_tree);
            }
        }

        let m_out = if compacted_last { 4usize } else { m };
        if logits_mode != BatchLogitsMode::None || capture_taps {
            let blocks_buf = if compacted_last {
                &self.prefill.messages
            } else {
                &self.prefill.blocks
            };
            self.encode_block_mix_batch(
                &batch,
                blocks_buf,
                &self.prefill.cur,
                self.output_res_query_off,
                &self.prefill.mixed,
                m_out,
                n_blocks,
                1,
                1,
                self.output_norm_off,
                self.output_norm_off,
                self.output_norm_off,
            );
            if capture_taps {
                self.encode_vec_copy(
                    &batch,
                    &self.prefill.mixed,
                    0,
                    &self.target_taps,
                    3 * tap_stride_bytes,
                    m * N_EMBD,
                );
            }
        }

        match logits_mode {
            BatchLogitsMode::None => {}
            BatchLogitsMode::LastOnly => {
                let head_params = GemvParams {
                    k: N_EMBD as u32,
                    n: VOCAB_UNPADDED as u32,
                };
                batch.set_pipeline(&self.pipes.gemv_q6_k);
                batch.set_bytes(0, &head_params);
                batch.set_buffer(1, &self.weights, self.output_weight_off);
                batch.set_buffer(2, &self.prefill.mixed, (m_out - 1) * N_EMBD * 4);
                batch.set_buffer(3, &self.scratch.logits, 0);
                batch.dispatch(((VOCAB_UNPADDED + 15) / 16, 1, 1), (64, 1, 1));

                let vocab_u32 = VOCAB_UNPADDED as u32;
                let cap = LOGIT_SOFTCAP;
                batch.set_pipeline(&self.pipes.softcap_stage1);
                batch.set_bytes(0, &vocab_u32);
                batch.set_bytes(1, &cap);
                batch.set_buffer(2, &self.scratch.logits, 0);
                batch.set_buffer(3, &self.scratch.argmax_val, 0);
                batch.set_buffer(4, &self.scratch.argmax_idx, 0);
                batch.dispatch((ARGMAX_PARTIALS, 1, 1), (256, 1, 1));

                let n_part = ARGMAX_PARTIALS as u32;
                batch.set_pipeline(&self.pipes.softcap_stage2);
                batch.set_bytes(0, &n_part);
                batch.set_buffer(1, &self.scratch.argmax_val, 0);
                batch.set_buffer(2, &self.scratch.argmax_idx, 0);
                batch.set_buffer(3, &self.scratch.out_token, 0);
                batch.set_buffer(4, &self.scratch.out_max_logit, 0);
                batch.dispatch((1, 1, 1), (256, 1, 1));
            }
            BatchLogitsMode::All => {
                let mut row_off = 0usize;
                while row_off < m {
                    let sub_m = (m - row_off).min(8);
                    let head_params = GemmParams {
                        m: sub_m as u32,
                        n: VOCAB_UNPADDED as u32,
                        k: N_EMBD as u32,
                    };
                    batch.set_pipeline(&self.pipes.gemm_q6_k_multi);
                    batch.set_bytes(0, &head_params);
                    batch.set_buffer(1, &self.weights, self.output_weight_off);
                    batch.set_buffer(2, &self.prefill.mixed, row_off * N_EMBD * 4);
                    batch.set_buffer(3, &self.verify_logits, row_off * VOCAB_UNPADDED * 4);
                    batch.dispatch(((VOCAB_UNPADDED + 15) / 16, 1, 1), (128, 1, 1));
                    row_off += sub_m;
                }

                let vocab_u32 = VOCAB_UNPADDED as u32;
                let n_part = ARGMAX_PARTIALS as u32;
                let cap = LOGIT_SOFTCAP;
                batch.set_pipeline(&self.pipes.softcap_stage1_batch);
                batch.set_bytes(0, &vocab_u32);
                batch.set_bytes(1, &n_part);
                batch.set_bytes(2, &cap);
                batch.set_buffer(3, &self.verify_logits, 0);
                batch.set_buffer(4, &self.verify_argmax_val, 0);
                batch.set_buffer(5, &self.verify_argmax_idx, 0);
                batch.dispatch((ARGMAX_PARTIALS, m, 1), (256, 1, 1));

                batch.set_pipeline(&self.pipes.softcap_stage2_batch);
                batch.set_bytes(0, &n_part);
                batch.set_buffer(1, &self.verify_argmax_val, 0);
                batch.set_buffer(2, &self.verify_argmax_idx, 0);
                batch.set_buffer(3, &self.verify_out_tokens, 0);
                batch.set_buffer(4, &self.verify_out_max, 0);
                batch.dispatch((1, m, 1), (256, 1, 1));
            }
        }

        let timing = batch.commit_and_wait();
        self.pos += m;

        let next_tok = if logits_mode == BatchLogitsMode::LastOnly {
            self.scratch.out_token.as_slice::<u32>()[0]
        } else {
            0
        };
        Ok((next_tok, timing.gpu_seconds))
    }

    fn encode_gemm_q8(
        &self,
        batch: &CommandBatch,
        w_off: usize,
        x: &MetalBuffer,
        x_off: usize,
        dst: &MetalBuffer,
        dst_off: usize,
        m: usize,
        n: usize,
        k: usize,
    ) {
        let params = GemmParams {
            m: m as u32,
            n: n as u32,
            k: k as u32,
        };
        if m <= 2 {
            batch.set_pipeline(&self.pipes.gemm_q8_0_m2);
            batch.set_bytes(0, &params);
            batch.set_buffer(1, &self.weights, w_off);
            batch.set_buffer(2, x, x_off);
            batch.set_buffer(3, dst, dst_off);
            batch.dispatch(((n + 15) / 16, 1, 1), (64, 1, 1));
        } else if m <= 4 {
            batch.set_pipeline(&self.pipes.gemm_q8_0_m4);
            batch.set_bytes(0, &params);
            batch.set_buffer(1, &self.weights, w_off);
            batch.set_buffer(2, x, x_off);
            batch.set_buffer(3, dst, dst_off);
            batch.dispatch(((n + 15) / 16, 1, 1), (128, 1, 1));
        } else if m <= 8 {
            batch.set_pipeline(&self.pipes.gemm_q8_0_m8);
            batch.set_bytes(0, &params);
            batch.set_buffer(1, &self.weights, w_off);
            batch.set_buffer(2, x, x_off);
            batch.set_buffer(3, dst, dst_off);
            batch.dispatch(((n + 15) / 16, 1, 1), (128, 1, 1));
        } else if m <= 16 {
            batch.set_pipeline(&self.pipes.gemm_q8_0_m16);
            batch.set_bytes(0, &params);
            batch.set_buffer(1, &self.weights, w_off);
            batch.set_buffer(2, x, x_off);
            batch.set_buffer(3, dst, dst_off);
            batch.dispatch(((n + 15) / 16, 1, 1), (128, 1, 1));
        } else {
            batch.set_pipeline(&self.pipes.gemm_q8_0);
            batch.set_bytes(0, &params);
            batch.set_buffer(1, &self.weights, w_off);
            batch.set_buffer(2, x, x_off);
            batch.set_buffer(3, dst, dst_off);
            batch.dispatch(((n + 31) / 32, (m + 31) / 32, 1), (128, 1, 1));
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_block_mix_batch(
        &self,
        batch: &CommandBatch,
        blocks: &MetalBuffer,
        cur: &MetalBuffer,
        query_off: usize,
        out: &MetalBuffer,
        m: usize,
        n_blocks: usize,
        n_queries: usize,
        norm_mode: u32,
        w0: usize,
        w1: usize,
        w2: usize,
    ) {
        let params = BlockMixBatchParams {
            d: N_EMBD as u32,
            m: m as u32,
            n_blocks: n_blocks as u32,
            n_queries: n_queries as u32,
            norm_mode,
        };
        if m <= MAX_VERIFY_TOKENS {
            batch.set_pipeline(&self.pipes.block_mix_batch_stage1);
            batch.set_bytes(0, &params);
            batch.set_buffer(1, blocks, 0);
            batch.set_buffer(2, cur, 0);
            batch.set_buffer(3, &self.weights, query_off);
            batch.set_buffer(4, &self.prefill.mix_partials, 0);
            batch.dispatch((18, m, 1), (32, 1, 1));

            batch.set_pipeline(&self.pipes.block_mix_batch_stage2);
            batch.set_bytes(0, &params);
            batch.set_buffer(1, blocks, 0);
            batch.set_buffer(2, cur, 0);
            batch.set_buffer(3, &self.prefill.mix_partials, 0);
            batch.set_buffer(4, out, 0);
            batch.set_buffer(5, &self.prefill.out_sq_partials, 0);
            batch.dispatch((18, m, 1), (32, 1, 1));

            if norm_mode != 0 {
                batch.set_pipeline(&self.pipes.rms_norm_batch_finish);
                batch.set_bytes(0, &params);
                batch.set_buffer(1, &self.prefill.out_sq_partials, 0);
                batch.set_buffer(2, &self.weights, w0);
                batch.set_buffer(3, &self.weights, w1);
                batch.set_buffer(4, &self.weights, w2);
                batch.set_buffer(5, out, 0);
                batch.dispatch((18, m, 1), (32, 1, 1));
            }
        } else {
            batch.set_pipeline(&self.pipes.block_mix_batch);
            batch.set_bytes(0, &params);
            batch.set_buffer(1, blocks, 0);
            batch.set_buffer(2, cur, 0);
            batch.set_buffer(3, &self.weights, query_off);
            batch.set_buffer(4, &self.weights, w0);
            batch.set_buffer(5, &self.weights, w1);
            batch.set_buffer(6, &self.weights, w2);
            batch.set_buffer(7, out, 0);
            batch.dispatch((m, 1, 1), (128, 1, 1));
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_rms_norm_ctrl_finish(
        &self,
        batch: &CommandBatch,
        out_sq_partials: &MetalBuffer,
        w0: usize,
        w1: usize,
        w2: usize,
        data: &MetalBuffer,
        m: usize,
        n_slices: usize,
        single_weight: bool,
    ) {
        let p = RmsNormCtrlParams {
            d: N_EMBD as u32,
            m: m as u32,
            n_slices: n_slices as u32,
            single_weight: u32::from(single_weight),
            n_parts: if m == 1 { 288 } else { 144 },
        };
        batch.set_pipeline(&self.pipes.rms_norm_ctrl_finish);
        batch.set_bytes(0, &p);
        batch.set_buffer(1, out_sq_partials, 0);
        batch.set_buffer(2, &self.weights, w0);
        batch.set_buffer(3, &self.weights, w1);
        batch.set_buffer(4, &self.weights, w2);
        batch.set_buffer(5, data, 0);
        batch.dispatch((18, m, n_slices), (32, 1, 1));
    }

    fn encode_control_qkv_m8(
        &self,
        batch: &CommandBatch,
        is_swa: bool,
        loop_layer: &LoopLayerOffsets,
        m: usize,
    ) {
        let prep = CtrlPrepM8Params {
            d: N_EMBD as u32,
            m: m as u32,
            is_swa: u32::from(is_swa),
            batch: 3,
        };
        batch.set_pipeline(&self.pipes.ctrl_concat_m8_batched);
        batch.set_bytes(0, &prep);
        batch.set_buffer(1, &self.prefill.mixed, 0);
        batch.set_buffer(2, &self.prefill.messages, 0);
        batch.set_buffer(3, &self.prefill.ctrl_concat, 0);
        batch.dispatch((2, m, 3), (128, 1, 1));

        let down = GemmParams {
            m: m as u32,
            n: 64,
            k: (2 * N_EMBD) as u32,
        };
        batch.set_pipeline(if m <= 8 {
            &self.pipes.ctrl_down_m8_batched
        } else {
            &self.pipes.ctrl_down_m16_batched
        });
        batch.set_bytes(0, &down);
        batch.set_buffer(1, &self.weights, loop_layer.ctrls[0].down);
        batch.set_buffer(2, &self.weights, loop_layer.ctrls[1].down);
        batch.set_buffer(3, &self.weights, loop_layer.ctrls[2].down);
        batch.set_buffer(4, &self.prefill.ctrl_concat, 0);
        batch.set_buffer(5, &self.prefill.ctrl_gate, 0);
        batch.dispatch((8, 3, 1), (128, 1, 1));

        let apply = CtrlApplyM8Params {
            m: m as u32,
            n: N_EMBD as u32,
            k: 64,
            is_swa: u32::from(is_swa),
        };
        batch.set_pipeline(if m <= 8 {
            &self.pipes.ctrl_apply_m8_batched
        } else {
            &self.pipes.ctrl_apply_m16_batched
        });
        batch.set_bytes(0, &apply);
        batch.set_buffer(1, &self.weights, loop_layer.ctrls[0].gain);
        batch.set_buffer(2, &self.weights, loop_layer.ctrls[1].gain);
        batch.set_buffer(3, &self.weights, loop_layer.ctrls[2].gain);
        batch.set_buffer(4, &self.weights, loop_layer.ctrls[0].forget);
        batch.set_buffer(5, &self.weights, loop_layer.ctrls[1].forget);
        batch.set_buffer(6, &self.weights, loop_layer.ctrls[2].forget);
        batch.set_buffer(7, &self.prefill.ctrl_gate, 0);
        batch.set_buffer(8, &self.prefill.mixed, 0);
        batch.set_buffer(9, &self.prefill.messages, 0);
        batch.set_buffer(10, &self.prefill.attn_normed, 0);
        batch.set_buffer(11, &self.prefill.out_sq_partials, 0);
        batch.dispatch(((N_EMBD + 15) / 16, 3, 1), (128, 1, 1));
    }

    fn encode_control_ffn_m8(
        &self,
        batch: &CommandBatch,
        ctrl: &LoopCtrlOffsets,
        m: usize,
    ) {
        let slice_bytes = m * N_EMBD * 4;
        let prep = CtrlPrepM8Params {
            d: N_EMBD as u32,
            m: m as u32,
            is_swa: 0,
            batch: 1,
        };
        batch.set_pipeline(&self.pipes.ctrl_concat_m8_batched);
        batch.set_bytes(0, &prep);
        batch.set_buffer(1, &self.prefill.mixed, 0);
        batch.set_buffer(2, &self.prefill.messages, 3 * slice_bytes);
        batch.set_buffer(3, &self.prefill.ctrl_concat, 0);
        batch.dispatch((2, m, 1), (128, 1, 1));

        let down = GemmParams {
            m: m as u32,
            n: 64,
            k: (2 * N_EMBD) as u32,
        };
        batch.set_pipeline(if m <= 8 {
            &self.pipes.ctrl_down_m8_batched
        } else {
            &self.pipes.ctrl_down_m16_batched
        });
        batch.set_bytes(0, &down);
        batch.set_buffer(1, &self.weights, ctrl.down);
        batch.set_buffer(2, &self.weights, ctrl.down);
        batch.set_buffer(3, &self.weights, ctrl.down);
        batch.set_buffer(4, &self.prefill.ctrl_concat, 0);
        batch.set_buffer(5, &self.prefill.ctrl_gate, 0);
        batch.dispatch((8, 1, 1), (128, 1, 1));

        let apply = CtrlApplyM8Params {
            m: m as u32,
            n: N_EMBD as u32,
            k: 64,
            is_swa: 0,
        };
        batch.set_pipeline(if m <= 8 {
            &self.pipes.ctrl_apply_m8_batched
        } else {
            &self.pipes.ctrl_apply_m16_batched
        });
        batch.set_bytes(0, &apply);
        batch.set_buffer(1, &self.weights, ctrl.gain);
        batch.set_buffer(2, &self.weights, ctrl.gain);
        batch.set_buffer(3, &self.weights, ctrl.gain);
        batch.set_buffer(4, &self.weights, ctrl.forget);
        batch.set_buffer(5, &self.weights, ctrl.forget);
        batch.set_buffer(6, &self.weights, ctrl.forget);
        batch.set_buffer(7, &self.prefill.ctrl_gate, 0);
        batch.set_buffer(8, &self.prefill.mixed, 0);
        batch.set_buffer(9, &self.prefill.messages, 3 * slice_bytes);
        batch.set_buffer(10, &self.prefill.ffn_normed, 0);
        batch.set_buffer(11, &self.prefill.out_sq_partials, 0);
        batch.dispatch(((N_EMBD + 15) / 16, 1, 1), (128, 1, 1));
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_control_batch(
        &self,
        batch: &CommandBatch,
        cur: &MetalBuffer,
        cur_off: usize,
        msg: &MetalBuffer,
        msg_off: usize,
        ctrl: &LoopCtrlOffsets,
        dst: &MetalBuffer,
        dst_off: usize,
        m: usize,
    ) {
        let d_u32 = N_EMBD as u32;
        batch.set_pipeline(&self.pipes.ctrl_concat_batch);
        batch.set_bytes(0, &d_u32);
        batch.set_buffer(1, cur, cur_off);
        batch.set_buffer(2, msg, msg_off);
        batch.set_buffer(3, &self.prefill.ctrl_concat, 0);
        batch.dispatch((2, m, 1), (128, 1, 1));

        self.encode_gemm_q8(
            batch,
            ctrl.down,
            &self.prefill.ctrl_concat,
            0,
            &self.prefill.ctrl_gate,
            0,
            m,
            64,
            2 * N_EMBD,
        );
        self.encode_gemm_q8(
            batch,
            ctrl.gain,
            &self.prefill.ctrl_gate,
            0,
            &self.prefill.ctrl_gain,
            0,
            m,
            N_EMBD,
            64,
        );
        self.encode_gemm_q8(
            batch,
            ctrl.forget,
            &self.prefill.ctrl_gate,
            0,
            &self.prefill.ctrl_forget,
            0,
            m,
            N_EMBD,
            64,
        );

        let n4 = (m * N_EMBD / 4) as u32;
        batch.set_pipeline(&self.pipes.ctrl_combine_batch);
        batch.set_bytes(0, &n4);
        batch.set_buffer(1, cur, cur_off);
        batch.set_buffer(2, msg, msg_off);
        batch.set_buffer(3, &self.prefill.ctrl_gain, 0);
        batch.set_buffer(4, &self.prefill.ctrl_forget, 0);
        batch.set_buffer(5, dst, dst_off);
        batch.dispatch((((m * N_EMBD / 4) + 63) / 64, 1, 1), (64, 1, 1));
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_conv4_batch(
        &self,
        batch: &CommandBatch,
        cur: &MetalBuffer,
        weight_off: usize,
        dynamic: &MetalBuffer,
        il: usize,
        chan_off: usize,
        dst: &MetalBuffer,
        channels: usize,
        m: usize,
        has_dynamic: bool,
    ) {
        let state_off = il * CONV_SLOT_BYTES + chan_off * CONV_TAPS_STORED * 4;
        let inv_sqrt_scale = if has_dynamic {
            9.0f32.sqrt().recip()
        } else {
            5.0f32.sqrt().recip()
        };
        let params = Conv4BatchParams {
            channels: channels as u32,
            m: m as u32,
            has_dynamic: u32::from(has_dynamic),
            head_dim: HEAD_DIM as u32,
            inv_sqrt_scale,
        };
        batch.set_pipeline(&self.pipes.conv4_batch);
        batch.set_bytes(0, &params);
        batch.set_buffer(1, cur, 0);
        batch.set_buffer(2, &self.weights, weight_off);
        batch.set_buffer(3, dynamic, 0);
        batch.set_buffer(4, &self.conv_state, state_off);
        batch.set_buffer(5, dst, 0);
        batch.dispatch(((channels + 63) / 64, 1, 1), (64, 1, 1));
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_layer_batch(
        &self,
        batch: &CommandBatch,
        il: usize,
        ip: usize,
        pos0: usize,
        m: usize,
        n_blocks: &mut usize,
        has_messages: bool,
        record_conv_tape: bool,
        use_tree: bool,
    ) {
        let layer = &self.layers[ip];
        let is_swa = layer.is_swa;
        let kv_slot = &self.kv_slots[il];
        let slice_bytes = m * N_EMBD * 4;

        let (in_q_off, in_k_off, in_v_off) = if let Some(res_q_off) = layer.attn_res_query {
            let n_queries = if is_swa { 1 } else { 3 };
            if has_messages {
                self.encode_block_mix_batch(
                    batch,
                    &self.prefill.blocks,
                    &self.prefill.cur,
                    res_q_off,
                    &self.prefill.mixed,
                    m,
                    *n_blocks,
                    n_queries,
                    0,
                    self.tok_norm_off,
                    self.tok_norm_off,
                    self.tok_norm_off,
                );
                let loop_layer = &self.loop_layers[ip - 6];
                if m <= 16 {
                    self.encode_control_qkv_m8(batch, is_swa, loop_layer, m);
                    let (w0, w1, w2) = if is_swa {
                        let wn = layer.attn_norm.unwrap();
                        (wn, wn, wn)
                    } else {
                        (
                            layer.attn_q_inp_norm.unwrap(),
                            layer.attn_k_inp_norm.unwrap(),
                            layer.attn_v_inp_norm.unwrap(),
                        )
                    };
                    self.encode_rms_norm_ctrl_finish(
                        batch,
                        &self.prefill.out_sq_partials,
                        w0,
                        w1,
                        w2,
                        &self.prefill.attn_normed,
                        m,
                        3,
                        is_swa,
                    );
                } else {
                    for j in 0..3 {
                        let src_off = if is_swa { 0 } else { j * slice_bytes };
                        self.encode_control_batch(
                            batch,
                            &self.prefill.mixed,
                            src_off,
                            &self.prefill.messages,
                            j * slice_bytes,
                            &loop_layer.ctrls[j],
                            &self.prefill.attn_in,
                            j * slice_bytes,
                            m,
                        );
                    }
                    if is_swa {
                        self.encode_rms_norm(
                            batch,
                            &self.prefill.attn_in,
                            0,
                            layer.attn_norm.unwrap(),
                            &self.prefill.attn_normed,
                            0,
                            N_EMBD,
                            3 * m,
                        );
                    } else {
                        self.encode_rms_norm(batch, &self.prefill.attn_in, 0, layer.attn_q_inp_norm.unwrap(), &self.prefill.attn_normed, 0, N_EMBD, m);
                        self.encode_rms_norm(batch, &self.prefill.attn_in, slice_bytes, layer.attn_k_inp_norm.unwrap(), &self.prefill.attn_normed, slice_bytes, N_EMBD, m);
                        self.encode_rms_norm(batch, &self.prefill.attn_in, 2 * slice_bytes, layer.attn_v_inp_norm.unwrap(), &self.prefill.attn_normed, 2 * slice_bytes, N_EMBD, m);
                    }
                }
                (0, slice_bytes, 2 * slice_bytes)
            } else if is_swa {
                let wn = layer.attn_norm.unwrap();
                self.encode_block_mix_batch(
                    batch,
                    &self.prefill.blocks,
                    &self.prefill.cur,
                    res_q_off,
                    &self.prefill.attn_normed,
                    m,
                    *n_blocks,
                    1,
                    1,
                    wn,
                    wn,
                    wn,
                );
                (0, 0, 0)
            } else {
                self.encode_block_mix_batch(
                    batch,
                    &self.prefill.blocks,
                    &self.prefill.cur,
                    res_q_off,
                    &self.prefill.attn_normed,
                    m,
                    *n_blocks,
                    3,
                    3,
                    layer.attn_q_inp_norm.unwrap(),
                    layer.attn_k_inp_norm.unwrap(),
                    layer.attn_v_inp_norm.unwrap(),
                );
                (0, slice_bytes, 2 * slice_bytes)
            }
        } else {
            self.encode_rms_norm(
                batch,
                &self.prefill.cur,
                0,
                layer.attn_norm.unwrap(),
                &self.prefill.attn_normed,
                0,
                N_EMBD,
                m,
            );
            (0, 0, 0)
        };

        let has_dyn = !is_swa;
        if m <= 16 {
            let proj_params = AttnProjBatchParams {
                m: m as u32,
                k: N_EMBD as u32,
                has_dyn: u32::from(has_dyn),
                in_k_off4: (in_k_off / 16) as u32,
                in_v_off4: (in_v_off / 16) as u32,
            };
            let proj_tgs = if has_dyn { 542usize } else { 538usize };
            let (proj_pipe, proj_threads) = if m <= 2 {
                (&self.pipes.gemm_q8_0_attn_proj_m2, 64usize)
            } else if m <= 4 {
                (&self.pipes.gemm_q8_0_attn_proj_m4, 128usize)
            } else if m <= 8 {
                (&self.pipes.gemm_q8_0_attn_proj_m8, 128usize)
            } else {
                (&self.pipes.gemm_q8_0_attn_proj_m16, 128usize)
            };
            batch.set_pipeline(proj_pipe);
            batch.set_bytes(0, &proj_params);
            batch.set_buffer(1, &self.weights, layer.wq);
            batch.set_buffer(2, &self.weights, layer.w_gate);
            batch.set_buffer(3, &self.weights, layer.w_rel);
            batch.set_buffer(4, &self.weights, layer.w_sink);
            batch.set_buffer(5, &self.weights, layer.wk);
            batch.set_buffer(6, &self.weights, layer.wv);
            batch.set_buffer(7, &self.weights, layer.attn_k_conv_proj.unwrap_or(layer.wk));
            batch.set_buffer(8, &self.weights, layer.attn_v_conv_proj.unwrap_or(layer.wv));
            batch.set_buffer(9, &self.prefill.attn_normed, 0);
            batch.set_buffer(10, &self.prefill.q, 0);
            batch.set_buffer(11, &self.prefill.g, 0);
            batch.set_buffer(12, &self.prefill.r, 0);
            batch.set_buffer(13, &self.prefill.s, 0);
            batch.set_buffer(14, &self.prefill.k_raw, 0);
            batch.set_buffer(15, &self.prefill.v_raw, 0);
            batch.set_buffer(16, &self.prefill.k_dyn, 0);
            batch.set_buffer(17, &self.prefill.v_dyn, 0);
            batch.dispatch((proj_tgs, 1, 1), (proj_threads, 1, 1));
        } else {
            self.encode_gemm_q8(batch, layer.wq, &self.prefill.attn_normed, in_q_off, &self.prefill.q, 0, m, N_HEAD * HEAD_DIM, N_EMBD);
            self.encode_gemm_q8(batch, layer.w_gate, &self.prefill.attn_normed, in_q_off, &self.prefill.g, 0, m, N_HEAD * HEAD_DIM, N_EMBD);
            self.encode_gemm_q8(batch, layer.w_rel, &self.prefill.attn_normed, in_q_off, &self.prefill.r, 0, m, N_HEAD * N_REL, N_EMBD);
            self.encode_gemm_q8(batch, layer.w_sink, &self.prefill.attn_normed, in_q_off, &self.prefill.s, 0, m, N_HEAD, N_EMBD);
            self.encode_gemm_q8(batch, layer.wk, &self.prefill.attn_normed, in_k_off, &self.prefill.k_raw, 0, m, N_HEAD_KV * HEAD_DIM, N_EMBD);
            self.encode_gemm_q8(batch, layer.wv, &self.prefill.attn_normed, in_v_off, &self.prefill.v_raw, 0, m, N_HEAD_KV * HEAD_DIM, N_EMBD);
            if has_dyn {
                self.encode_gemm_q8(batch, layer.attn_k_conv_proj.unwrap(), &self.prefill.attn_normed, in_k_off, &self.prefill.k_dyn, 0, m, 4 * N_HEAD_KV, N_EMBD);
                self.encode_gemm_q8(batch, layer.attn_v_conv_proj.unwrap(), &self.prefill.attn_normed, in_v_off, &self.prefill.v_dyn, 0, m, 4 * N_HEAD_KV, N_EMBD);
            }
        }

        let kv_channels = N_HEAD_KV * HEAD_DIM;
        let tape_stride = (N_CACHE_SLOTS * CONV_CHANNELS_PER_SLOT) as u32;
        if record_conv_tape {
            let kv_conv_p = Conv4VerifyKvParams {
                m: m as u32,
                has_dynamic: u32::from(has_dyn),
                inv_sqrt_scale: if has_dyn { 9.0f32.sqrt().recip() } else { 5.0f32.sqrt().recip() },
                tape_step_stride: tape_stride,
                tape_chan_offset: (il * CONV_CHANNELS_PER_SLOT) as u32,
                use_tree: u32::from(use_tree),
            };
            batch.set_pipeline(&self.pipes.conv4_verify_kv);
            batch.set_bytes(0, &kv_conv_p);
            batch.set_buffer(1, &self.prefill.k_raw, 0);
            batch.set_buffer(2, &self.prefill.v_raw, 0);
            batch.set_buffer(3, &self.weights, layer.attn_k_conv);
            batch.set_buffer(4, &self.weights, layer.attn_v_conv);
            batch.set_buffer(5, &self.prefill.k_dyn, 0);
            batch.set_buffer(6, &self.prefill.v_dyn, 0);
            batch.set_buffer(7, &self.conv_state, il * CONV_SLOT_BYTES);
            batch.set_buffer(8, &self.prefill.k_conv, 0);
            batch.set_buffer(9, &self.prefill.v_conv, 0);
            batch.set_buffer(10, &self.conv_tape, 0);
            batch.set_buffer(11, &self.tree_rows, 0);
            batch.dispatch(((2 * kv_channels + 63) / 64, 1, 1), (64, 1, 1));
        } else {
            self.encode_conv4_batch(batch, &self.prefill.k_raw, layer.attn_k_conv, &self.prefill.k_dyn, il, 0, &self.prefill.k_conv, kv_channels, m, has_dyn);
            self.encode_conv4_batch(batch, &self.prefill.v_raw, layer.attn_v_conv, &self.prefill.v_dyn, il, kv_channels, &self.prefill.v_conv, kv_channels, m, has_dyn);
        }

        let prep_params = AttnPrepBatchParams {
            pos0: pos0 as u32,
            m: m as u32,
            capacity: kv_slot.capacity as u32,
            is_swa: u32::from(kv_slot.is_swa),
            has_dyn: u32::from(has_dyn),
            inv_sqrt_scale: 1.0,
            use_tree: u32::from(use_tree),
            global_idx: kv_slot.global_idx as u32,
        };
        if kv_slot.is_turbo {
            batch.set_pipeline(&self.pipes.attn_prep_batch_turbo);
            batch.set_bytes(0, &prep_params);
            batch.set_buffer(1, &self.prefill.q, 0);
            batch.set_buffer(2, &self.weights, layer.attn_q_clip);
            batch.set_buffer(3, &self.prefill.r, 0);
            batch.set_buffer(4, &self.weights, layer.attn_rel_clip);
            batch.set_buffer(5, &self.weights, layer.attn_rel_bias);
            batch.set_buffer(6, &self.prefill.rel_table, 0);
            batch.set_buffer(7, &self.prefill.k_conv, 0);
            batch.set_buffer(8, &self.prefill.v_conv, 0);
            batch.set_buffer(9, &self.kv_pool.k_buf, 0);
            batch.set_buffer(10, &self.kv_pool.v_buf, 0);
            batch.set_buffer(11, &self.kv_pool.v_scale_buf, 0);
            batch.set_buffer(12, &self.tree_rows, 0);
            batch.set_buffer(13, &self.kv_pool.page_table_buf, 0);
        } else {
            batch.set_pipeline(&self.pipes.attn_prep_batch_f16);
            batch.set_bytes(0, &prep_params);
            batch.set_buffer(1, &self.prefill.q, 0);
            batch.set_buffer(2, &self.weights, layer.attn_q_clip);
            batch.set_buffer(3, &self.prefill.r, 0);
            batch.set_buffer(4, &self.weights, layer.attn_rel_clip);
            batch.set_buffer(5, &self.weights, layer.attn_rel_bias);
            batch.set_buffer(6, &self.prefill.rel_table, 0);
            batch.set_buffer(7, &self.prefill.k_conv, 0);
            batch.set_buffer(8, &self.prefill.v_conv, 0);
            if kv_slot.is_swa {
                batch.set_buffer(9, &self.swa_kv_buf, kv_slot.k_offset);
                batch.set_buffer(10, &self.swa_kv_buf, kv_slot.v_offset);
            } else {
                batch.set_buffer(9, &self.kv_pool.k_buf, 0);
                batch.set_buffer(10, &self.kv_pool.v_buf, 0);
            }
            batch.set_buffer(11, &self.tree_rows, 0);
            batch.set_buffer(12, &self.kv_pool.page_table_buf, 0);
        }
        batch.dispatch((N_HEAD + N_HEAD_KV, m, 1), (32, 1, 1));

        let attn_params = AttnPrefillParams {
            pos0: pos0 as u32,
            m: m as u32,
            capacity: kv_slot.capacity as u32,
            is_swa: u32::from(kv_slot.is_swa),
            scale: (HEAD_DIM as f32).sqrt().recip(),
            use_tree: u32::from(use_tree),
            global_idx: kv_slot.global_idx as u32,
        };
        let use_tiled_attn = !use_tree && m >= 64;
        if kv_slot.is_turbo {
            batch.set_pipeline(if use_tiled_attn {
                &self.pipes.attn_prefill_tiled_turbo
            } else {
                &self.pipes.attn_prefill_turbo
            });
            batch.set_bytes(0, &attn_params);
            batch.set_buffer(1, &self.prefill.q, 0);
            batch.set_buffer(2, &self.kv_pool.k_buf, 0);
            batch.set_buffer(3, &self.kv_pool.v_buf, 0);
            batch.set_buffer(4, &self.kv_pool.v_scale_buf, 0);
            batch.set_buffer(5, &self.prefill.rel_table, 0);
            batch.set_buffer(6, &self.prefill.s, 0);
            batch.set_buffer(7, &self.prefill.g, 0);
            batch.set_buffer(8, &self.prefill.attn_out, 0);
            batch.set_buffer(9, &self.tree_rows, 0);
            batch.set_buffer(10, &self.kv_pool.page_table_buf, 0);
        } else {
            batch.set_pipeline(if use_tiled_attn {
                &self.pipes.attn_prefill_tiled_f16
            } else {
                &self.pipes.attn_prefill_f16
            });
            batch.set_bytes(0, &attn_params);
            batch.set_buffer(1, &self.prefill.q, 0);
            if kv_slot.is_swa {
                batch.set_buffer(2, &self.swa_kv_buf, kv_slot.k_offset);
                batch.set_buffer(3, &self.swa_kv_buf, kv_slot.v_offset);
            } else {
                batch.set_buffer(2, &self.kv_pool.k_buf, 0);
                batch.set_buffer(3, &self.kv_pool.v_buf, 0);
            }
            batch.set_buffer(4, &self.prefill.rel_table, 0);
            batch.set_buffer(5, &self.prefill.s, 0);
            batch.set_buffer(6, &self.prefill.g, 0);
            batch.set_buffer(7, &self.prefill.attn_out, 0);
            batch.set_buffer(8, &self.tree_rows, 0);
            batch.set_buffer(9, &self.kv_pool.page_table_buf, 0);
        }
        batch.dispatch((N_HEAD, if use_tiled_attn { (m + 15) / 16 } else { m }, 1), (128, 1, 1));

        self.encode_gemm_q8(batch, layer.wo, &self.prefill.attn_out, 0, &self.prefill.wo_out, 0, m, N_EMBD, N_HEAD * HEAD_DIM);
        if record_conv_tape {
            let push_block = ip % 6 == 0;
            let wo_p = WoPostConvVerifyParams {
                d: N_EMBD as u32,
                m: m as u32,
                n_blocks_before: *n_blocks as u32,
                push_block: u32::from(push_block),
                inv_sqrt_scale: 5.0f32.sqrt().recip(),
                tape_step_stride: tape_stride,
                tape_chan_offset: (il * CONV_CHANNELS_PER_SLOT + 2 * kv_channels) as u32,
                use_tree: u32::from(use_tree),
            };
            batch.set_pipeline(&self.pipes.wo_post_conv_verify);
            batch.set_bytes(0, &wo_p);
            batch.set_buffer(1, &self.prefill.wo_out, 0);
            batch.set_buffer(2, &self.weights, layer.attn_post_conv);
            batch.set_buffer(3, &self.conv_state, il * CONV_SLOT_BYTES + 2 * kv_channels * CONV_TAPS_STORED * 4);
            batch.set_buffer(4, &self.prefill.cur, 0);
            batch.set_buffer(5, &self.prefill.blocks, 0);
            batch.set_buffer(6, &self.prefill.ffn_inp, 0);
            batch.set_buffer(7, &self.conv_tape, 0);
            batch.set_buffer(8, &self.tree_rows, 0);
            batch.dispatch(((N_EMBD + 63) / 64, 1, 1), (64, 1, 1));
            if push_block {
                *n_blocks += 1;
            }
        } else {
            self.encode_conv4_batch(batch, &self.prefill.wo_out, layer.attn_post_conv, &self.prefill.k_dyn, il, 2 * kv_channels, &self.prefill.post_conv_out, N_EMBD, m, false);

            if ip % 6 == 0 {
                self.encode_vec_copy(batch, &self.prefill.cur, 0, &self.prefill.blocks, *n_blocks * slice_bytes, m * N_EMBD);
                *n_blocks += 1;
                self.encode_vec_copy(batch, &self.prefill.post_conv_out, 0, &self.prefill.ffn_inp, 0, m * N_EMBD);
            } else {
                let n4 = (m * N_EMBD / 4) as u32;
                batch.set_pipeline(&self.pipes.vec_add_batch);
                batch.set_bytes(0, &n4);
                batch.set_buffer(1, &self.prefill.cur, 0);
                batch.set_buffer(2, &self.prefill.post_conv_out, 0);
                batch.set_buffer(3, &self.prefill.ffn_inp, 0);
                batch.dispatch((((m * N_EMBD / 4) + 63) / 64, 1, 1), (64, 1, 1));
            }
        }

        if has_messages {
            self.encode_block_mix_batch(
                batch,
                &self.prefill.blocks,
                &self.prefill.ffn_inp,
                layer.ffn_res_query,
                &self.prefill.mixed,
                m,
                *n_blocks,
                1,
                0,
                layer.ffn_norm,
                layer.ffn_norm,
                layer.ffn_norm,
            );
            let loop_layer = &self.loop_layers[ip - 6];
            if m <= 16 {
                self.encode_control_ffn_m8(batch, &loop_layer.ctrls[3], m);
                self.encode_rms_norm_ctrl_finish(
                    batch,
                    &self.prefill.out_sq_partials,
                    layer.ffn_norm,
                    layer.ffn_norm,
                    layer.ffn_norm,
                    &self.prefill.ffn_normed,
                    m,
                    1,
                    true,
                );
            } else {
                self.encode_control_batch(
                    batch,
                    &self.prefill.mixed,
                    0,
                    &self.prefill.messages,
                    3 * slice_bytes,
                    &loop_layer.ctrls[3],
                    &self.prefill.attn_in,
                    0,
                    m,
                );
                self.encode_rms_norm(batch, &self.prefill.attn_in, 0, layer.ffn_norm, &self.prefill.ffn_normed, 0, N_EMBD, m);
            }
        } else {
            self.encode_block_mix_batch(
                batch,
                &self.prefill.blocks,
                &self.prefill.ffn_inp,
                layer.ffn_res_query,
                &self.prefill.ffn_normed,
                m,
                *n_blocks,
                1,
                1,
                layer.ffn_norm,
                layer.ffn_norm,
                layer.ffn_norm,
            );
        }

        let rp = GemmParams {
            m: m as u32,
            n: N_EXPERT as u32,
            k: N_EMBD as u32,
        };
        batch.set_pipeline(&self.pipes.router_batch);
        batch.set_bytes(0, &rp);
        batch.set_buffer(1, &self.weights, layer.ffn_gate_inp);
        batch.set_buffer(2, &self.prefill.ffn_normed, 0);
        batch.set_buffer(3, &self.prefill.router_logits, 0);
        batch.dispatch((N_EXPERT / 2, (m + 15) / 16, 1), (64, 1, 1));

        let n_exp_u32 = N_EXPERT as u32;
        let w_scale = 8.0f32;
        batch.set_pipeline(&self.pipes.moe_topk8_batch);
        batch.set_bytes(0, &n_exp_u32);
        batch.set_bytes(1, &w_scale);
        batch.set_buffer(2, &self.prefill.router_logits, 0);
        batch.set_buffer(3, &self.weights, layer.exp_probs_b);
        batch.set_buffer(4, &self.prefill.expert_ids, 0);
        batch.set_buffer(5, &self.prefill.expert_weights, 0);
        batch.dispatch((m, 1, 1), (32, 1, 1));

        let m_u32 = m as u32;
        batch.set_pipeline(&self.pipes.moe_build_buckets);
        batch.set_bytes(0, &m_u32);
        batch.set_buffer(1, &self.prefill.expert_ids, 0);
        batch.set_buffer(2, &self.prefill.exp_counts, 0);
        batch.set_buffer(3, &self.prefill.exp_offsets, 0);
        batch.set_buffer(4, &self.prefill.bucket_pairs, 0);
        batch.set_buffer(5, &self.prefill.active_exps, 0);
        batch.set_buffer(6, &self.prefill.active_count, 0);
        batch.dispatch((1, 1, 1), (128, 1, 1));

        let max_active = (m * 8).min(N_EXPERT);
        let use_moe_mma = m >= 64;
        let gu_params = MoeBatchParams {
            k: N_EMBD as u32,
            n: N_FF_EXP as u32,
            expert_stride_bytes: layer.ffn_gate_up_stride as u32,
            m: m as u32,
        };
        batch.set_pipeline(if use_moe_mma {
            &self.pipes.moe_iq2_prefill_mma
        } else {
            &self.pipes.moe_iq2_grouped
        });
        batch.set_bytes(0, &gu_params);
        batch.set_buffer(1, &self.weights, layer.ffn_gate_up_exps);
        batch.set_buffer(2, &self.prefill.exp_counts, 0);
        batch.set_buffer(3, &self.prefill.exp_offsets, 0);
        batch.set_buffer(4, &self.prefill.bucket_pairs, 0);
        batch.set_buffer(5, &self.prefill.active_exps, 0);
        batch.set_buffer(6, &self.prefill.active_count, 0);
        batch.set_buffer(7, &self.prefill.ffn_normed, 0);
        batch.set_buffer(8, &self.prefill.moe_hidden, 0);
        batch.dispatch((N_FF_EXP / 16, max_active, 1), (128, 1, 1));

        let dn_params = MoeBatchParams {
            k: N_FF_EXP as u32,
            n: N_EMBD as u32,
            expert_stride_bytes: layer.ffn_down_stride as u32,
            m: m as u32,
        };
        if use_moe_mma {
            batch.set_pipeline(if layer.ffn_down_is_iq4 {
                &self.pipes.moe_iq4_prefill_mma
            } else {
                &self.pipes.moe_q2_prefill_mma
            });
            batch.set_bytes(0, &dn_params);
            batch.set_buffer(1, &self.weights, layer.ffn_down_exps);
            batch.set_buffer(2, &self.prefill.exp_counts, 0);
            batch.set_buffer(3, &self.prefill.exp_offsets, 0);
            batch.set_buffer(4, &self.prefill.bucket_pairs, 0);
            batch.set_buffer(5, &self.prefill.active_exps, 0);
            batch.set_buffer(6, &self.prefill.active_count, 0);
            batch.set_buffer(7, &self.prefill.moe_hidden, 0);
            batch.set_buffer(8, &self.prefill.moe_partial, 0);
            batch.dispatch((N_EMBD / 32, max_active, 1), (128, 1, 1));
        } else {
            batch.set_pipeline(if layer.ffn_down_is_iq4 {
                &self.pipes.moe_iq4_grouped
            } else {
                &self.pipes.moe_q2_grouped
            });
            batch.set_bytes(0, &dn_params);
            batch.set_buffer(1, &self.weights, layer.ffn_down_exps);
            batch.set_buffer(2, &self.prefill.exp_counts, 0);
            batch.set_buffer(3, &self.prefill.exp_offsets, 0);
            batch.set_buffer(4, &self.prefill.bucket_pairs, 0);
            batch.set_buffer(5, &self.prefill.active_exps, 0);
            batch.set_buffer(6, &self.prefill.active_count, 0);
            batch.set_buffer(7, &self.prefill.moe_hidden, 0);
            batch.set_buffer(8, &self.prefill.moe_partial, 0);
            batch.dispatch((N_EMBD / 16, max_active, 1), (64, 1, 1));
        }

        if record_conv_tape {
            let red_p = MoeReduceConvVerifyParams {
                d: N_EMBD as u32,
                m: m as u32,
                inv_sqrt_scale: 5.0f32.sqrt().recip(),
                tape_step_stride: tape_stride,
                tape_chan_offset: (il * CONV_CHANNELS_PER_SLOT + 2 * kv_channels + N_EMBD) as u32,
                use_tree: u32::from(use_tree),
            };
            batch.set_pipeline(&self.pipes.moe_reduce_conv4_verify_add);
            batch.set_bytes(0, &red_p);
            batch.set_buffer(1, &self.prefill.moe_partial, 0);
            batch.set_buffer(2, &self.prefill.expert_weights, 0);
            batch.set_buffer(3, &self.weights, layer.ffn_post_conv);
            batch.set_buffer(4, &self.conv_state, il * CONV_SLOT_BYTES + (2 * kv_channels + N_EMBD) * CONV_TAPS_STORED * 4);
            batch.set_buffer(5, &self.prefill.ffn_inp, 0);
            batch.set_buffer(6, &self.prefill.cur, 0);
            batch.set_buffer(7, &self.conv_tape, 0);
            batch.set_buffer(8, &self.tree_rows, 0);
            batch.dispatch(((N_EMBD + 63) / 64, 1, 1), (64, 1, 1));
        } else {
            let n_embd_u32 = N_EMBD as u32;
            batch.set_pipeline(&self.pipes.moe_reduce_batch);
            batch.set_bytes(0, &n_embd_u32);
            batch.set_buffer(1, &self.prefill.moe_partial, 0);
            batch.set_buffer(2, &self.prefill.expert_weights, 0);
            batch.set_buffer(3, &self.prefill.moe_out, 0);
            batch.dispatch(((N_EMBD + 63) / 64, m, 1), (64, 1, 1));

            self.encode_conv4_batch(
                batch,
                &self.prefill.moe_out,
                layer.ffn_post_conv,
                &self.prefill.k_dyn,
                il,
                2 * kv_channels + N_EMBD,
                &self.prefill.post_conv_out,
                N_EMBD,
                m,
                false,
            );

            let n4 = (m * N_EMBD / 4) as u32;
            batch.set_pipeline(&self.pipes.vec_add_batch);
            batch.set_bytes(0, &n4);
            batch.set_buffer(1, &self.prefill.ffn_inp, 0);
            batch.set_buffer(2, &self.prefill.post_conv_out, 0);
            batch.set_buffer(3, &self.prefill.cur, 0);
            batch.dispatch((((m * N_EMBD / 4) + 63) / 64, 1, 1), (64, 1, 1));
        }
    }

    fn encode_layer_batch_last_compact(
        &self,
        batch: &CommandBatch,
        ip: usize,
        pos0: usize,
        m: usize,
        n_blocks: usize,
    ) {
        let il = ip;
        let layer = &self.layers[ip];
        let kv_slot = &self.kv_slots[il];
        let slice_bytes = m * N_EMBD * 4;
        let m_q = 7usize;
        let q_start = m - m_q;
        let m_ffn = 4usize;
        let ffn_start = m - m_ffn;

        self.encode_block_mix_batch(
            batch,
            &self.prefill.blocks,
            &self.prefill.cur,
            layer.attn_res_query.unwrap(),
            &self.prefill.attn_normed,
            m,
            n_blocks,
            3,
            3,
            layer.attn_q_inp_norm.unwrap(),
            layer.attn_k_inp_norm.unwrap(),
            layer.attn_v_inp_norm.unwrap(),
        );

        self.encode_gemm_q8(batch, layer.wk, &self.prefill.attn_normed, slice_bytes, &self.prefill.k_raw, 0, m, N_HEAD_KV * HEAD_DIM, N_EMBD);
        self.encode_gemm_q8(batch, layer.wv, &self.prefill.attn_normed, 2 * slice_bytes, &self.prefill.v_raw, 0, m, N_HEAD_KV * HEAD_DIM, N_EMBD);
        self.encode_gemm_q8(batch, layer.attn_k_conv_proj.unwrap(), &self.prefill.attn_normed, slice_bytes, &self.prefill.k_dyn, 0, m, 4 * N_HEAD_KV, N_EMBD);
        self.encode_gemm_q8(batch, layer.attn_v_conv_proj.unwrap(), &self.prefill.attn_normed, 2 * slice_bytes, &self.prefill.v_dyn, 0, m, 4 * N_HEAD_KV, N_EMBD);

        let q_in_off = q_start * N_EMBD * 4;
        self.encode_gemm_q8(batch, layer.wq, &self.prefill.attn_normed, q_in_off, &self.prefill.q, q_start * N_HEAD * HEAD_DIM * 4, m_q, N_HEAD * HEAD_DIM, N_EMBD);
        self.encode_gemm_q8(batch, layer.w_gate, &self.prefill.attn_normed, q_in_off, &self.prefill.g, q_start * N_HEAD * HEAD_DIM * 4, m_q, N_HEAD * HEAD_DIM, N_EMBD);
        self.encode_gemm_q8(batch, layer.w_rel, &self.prefill.attn_normed, q_in_off, &self.prefill.r, q_start * N_HEAD * N_REL * 4, m_q, N_HEAD * N_REL, N_EMBD);
        self.encode_gemm_q8(batch, layer.w_sink, &self.prefill.attn_normed, q_in_off, &self.prefill.s, q_start * N_HEAD * 4, m_q, N_HEAD, N_EMBD);

        let kv_channels = N_HEAD_KV * HEAD_DIM;
        self.encode_conv4_batch(batch, &self.prefill.k_raw, layer.attn_k_conv, &self.prefill.k_dyn, il, 0, &self.prefill.k_conv, kv_channels, m, true);
        self.encode_conv4_batch(batch, &self.prefill.v_raw, layer.attn_v_conv, &self.prefill.v_dyn, il, kv_channels, &self.prefill.v_conv, kv_channels, m, true);

        let prep_params = AttnPrepBatchParams {
            pos0: pos0 as u32,
            m: m as u32,
            capacity: kv_slot.capacity as u32,
            is_swa: 0,
            has_dyn: 1,
            inv_sqrt_scale: 1.0,
            use_tree: 0,
            global_idx: kv_slot.global_idx as u32,
        };
        if kv_slot.is_turbo {
            batch.set_pipeline(&self.pipes.attn_prep_batch_turbo);
            batch.set_bytes(0, &prep_params);
            batch.set_buffer(1, &self.prefill.q, 0);
            batch.set_buffer(2, &self.weights, layer.attn_q_clip);
            batch.set_buffer(3, &self.prefill.r, 0);
            batch.set_buffer(4, &self.weights, layer.attn_rel_clip);
            batch.set_buffer(5, &self.weights, layer.attn_rel_bias);
            batch.set_buffer(6, &self.prefill.rel_table, 0);
            batch.set_buffer(7, &self.prefill.k_conv, 0);
            batch.set_buffer(8, &self.prefill.v_conv, 0);
            batch.set_buffer(9, &self.kv_pool.k_buf, 0);
            batch.set_buffer(10, &self.kv_pool.v_buf, 0);
            batch.set_buffer(11, &self.kv_pool.v_scale_buf, 0);
            batch.set_buffer(12, &self.tree_rows, 0);
            batch.set_buffer(13, &self.kv_pool.page_table_buf, 0);
        } else {
            batch.set_pipeline(&self.pipes.attn_prep_batch_f16);
            batch.set_bytes(0, &prep_params);
            batch.set_buffer(1, &self.prefill.q, 0);
            batch.set_buffer(2, &self.weights, layer.attn_q_clip);
            batch.set_buffer(3, &self.prefill.r, 0);
            batch.set_buffer(4, &self.weights, layer.attn_rel_clip);
            batch.set_buffer(5, &self.weights, layer.attn_rel_bias);
            batch.set_buffer(6, &self.prefill.rel_table, 0);
            batch.set_buffer(7, &self.prefill.k_conv, 0);
            batch.set_buffer(8, &self.prefill.v_conv, 0);
            batch.set_buffer(9, &self.kv_pool.k_buf, 0);
            batch.set_buffer(10, &self.kv_pool.v_buf, 0);
            batch.set_buffer(11, &self.tree_rows, 0);
            batch.set_buffer(12, &self.kv_pool.page_table_buf, 0);
        }
        batch.dispatch((N_HEAD + N_HEAD_KV, m, 1), (32, 1, 1));

        let attn_params = AttnPrefillParams {
            pos0: (pos0 + q_start) as u32,
            m: m_q as u32,
            capacity: kv_slot.capacity as u32,
            is_swa: 0,
            scale: (HEAD_DIM as f32).sqrt().recip(),
            use_tree: 0,
            global_idx: kv_slot.global_idx as u32,
        };
        if kv_slot.is_turbo {
            batch.set_pipeline(&self.pipes.attn_prefill_turbo);
            batch.set_bytes(0, &attn_params);
            batch.set_buffer(1, &self.prefill.q, q_start * N_HEAD * HEAD_DIM * 4);
            batch.set_buffer(2, &self.kv_pool.k_buf, 0);
            batch.set_buffer(3, &self.kv_pool.v_buf, 0);
            batch.set_buffer(4, &self.kv_pool.v_scale_buf, 0);
            batch.set_buffer(5, &self.prefill.rel_table, q_start * N_HEAD * REL_EXTENT * 4);
            batch.set_buffer(6, &self.prefill.s, q_start * N_HEAD * 4);
            batch.set_buffer(7, &self.prefill.g, q_start * N_HEAD * HEAD_DIM * 4);
            batch.set_buffer(8, &self.prefill.attn_out, 0);
            batch.set_buffer(9, &self.tree_rows, 0);
            batch.set_buffer(10, &self.kv_pool.page_table_buf, 0);
        } else {
            batch.set_pipeline(&self.pipes.attn_prefill_f16);
            batch.set_bytes(0, &attn_params);
            batch.set_buffer(1, &self.prefill.q, q_start * N_HEAD * HEAD_DIM * 4);
            batch.set_buffer(2, &self.kv_pool.k_buf, 0);
            batch.set_buffer(3, &self.kv_pool.v_buf, 0);
            batch.set_buffer(4, &self.prefill.rel_table, q_start * N_HEAD * REL_EXTENT * 4);
            batch.set_buffer(5, &self.prefill.s, q_start * N_HEAD * 4);
            batch.set_buffer(6, &self.prefill.g, q_start * N_HEAD * HEAD_DIM * 4);
            batch.set_buffer(7, &self.prefill.attn_out, 0);
            batch.set_buffer(8, &self.tree_rows, 0);
            batch.set_buffer(9, &self.kv_pool.page_table_buf, 0);
        }
        batch.dispatch((N_HEAD, m_q, 1), (128, 1, 1));

        self.encode_gemm_q8(batch, layer.wo, &self.prefill.attn_out, 0, &self.prefill.wo_out, 0, m_q, N_EMBD, N_HEAD * HEAD_DIM);
        self.encode_conv4_batch(batch, &self.prefill.wo_out, layer.attn_post_conv, &self.prefill.k_dyn, il, 2 * kv_channels, &self.prefill.post_conv_out, N_EMBD, m_q, false);

        let n4_ffn = (m_ffn * N_EMBD / 4) as u32;
        batch.set_pipeline(&self.pipes.vec_add_batch);
        batch.set_bytes(0, &n4_ffn);
        batch.set_buffer(1, &self.prefill.cur, ffn_start * N_EMBD * 4);
        batch.set_buffer(2, &self.prefill.post_conv_out, (m_q - m_ffn) * N_EMBD * 4);
        batch.set_buffer(3, &self.prefill.ffn_inp, 0);
        batch.dispatch((((m_ffn * N_EMBD / 4) + 63) / 64, 1, 1), (64, 1, 1));

        for s in 0..n_blocks {
            self.encode_vec_copy(
                batch,
                &self.prefill.blocks,
                (s * m + ffn_start) * N_EMBD * 4,
                &self.prefill.messages,
                s * m_ffn * N_EMBD * 4,
                m_ffn * N_EMBD,
            );
        }
        self.encode_block_mix_batch(
            batch,
            &self.prefill.messages,
            &self.prefill.ffn_inp,
            layer.ffn_res_query,
            &self.prefill.ffn_normed,
            m_ffn,
            n_blocks,
            1,
            1,
            layer.ffn_norm,
            layer.ffn_norm,
            layer.ffn_norm,
        );

        let rp = GemmParams {
            m: m_ffn as u32,
            n: N_EXPERT as u32,
            k: N_EMBD as u32,
        };
        batch.set_pipeline(&self.pipes.router_batch);
        batch.set_bytes(0, &rp);
        batch.set_buffer(1, &self.weights, layer.ffn_gate_inp);
        batch.set_buffer(2, &self.prefill.ffn_normed, 0);
        batch.set_buffer(3, &self.prefill.router_logits, 0);
        batch.dispatch((N_EXPERT / 2, 1, 1), (64, 1, 1));

        let n_exp_u32 = N_EXPERT as u32;
        let w_scale = 8.0f32;
        batch.set_pipeline(&self.pipes.moe_topk8_batch);
        batch.set_bytes(0, &n_exp_u32);
        batch.set_bytes(1, &w_scale);
        batch.set_buffer(2, &self.prefill.router_logits, 0);
        batch.set_buffer(3, &self.weights, layer.exp_probs_b);
        batch.set_buffer(4, &self.prefill.expert_ids, 0);
        batch.set_buffer(5, &self.prefill.expert_weights, 0);
        batch.dispatch((m_ffn, 1, 1), (32, 1, 1));

        let m_u32 = m_ffn as u32;
        batch.set_pipeline(&self.pipes.moe_build_buckets);
        batch.set_bytes(0, &m_u32);
        batch.set_buffer(1, &self.prefill.expert_ids, 0);
        batch.set_buffer(2, &self.prefill.exp_counts, 0);
        batch.set_buffer(3, &self.prefill.exp_offsets, 0);
        batch.set_buffer(4, &self.prefill.bucket_pairs, 0);
        batch.set_buffer(5, &self.prefill.active_exps, 0);
        batch.set_buffer(6, &self.prefill.active_count, 0);
        batch.dispatch((1, 1, 1), (128, 1, 1));

        let max_active = (m_ffn * 8).min(N_EXPERT);
        let gu_params = MoeBatchParams {
            k: N_EMBD as u32,
            n: N_FF_EXP as u32,
            expert_stride_bytes: layer.ffn_gate_up_stride as u32,
            m: m_ffn as u32,
        };
        batch.set_pipeline(&self.pipes.moe_iq2_grouped);
        batch.set_bytes(0, &gu_params);
        batch.set_buffer(1, &self.weights, layer.ffn_gate_up_exps);
        batch.set_buffer(2, &self.prefill.exp_counts, 0);
        batch.set_buffer(3, &self.prefill.exp_offsets, 0);
        batch.set_buffer(4, &self.prefill.bucket_pairs, 0);
        batch.set_buffer(5, &self.prefill.active_exps, 0);
        batch.set_buffer(6, &self.prefill.active_count, 0);
        batch.set_buffer(7, &self.prefill.ffn_normed, 0);
        batch.set_buffer(8, &self.prefill.moe_hidden, 0);
        batch.dispatch((N_FF_EXP / 16, max_active, 1), (128, 1, 1));

        let dn_params = MoeBatchParams {
            k: N_FF_EXP as u32,
            n: N_EMBD as u32,
            expert_stride_bytes: layer.ffn_down_stride as u32,
            m: m_ffn as u32,
        };
        batch.set_pipeline(if layer.ffn_down_is_iq4 {
            &self.pipes.moe_iq4_grouped
        } else {
            &self.pipes.moe_q2_grouped
        });
        batch.set_bytes(0, &dn_params);
        batch.set_buffer(1, &self.weights, layer.ffn_down_exps);
        batch.set_buffer(2, &self.prefill.exp_counts, 0);
        batch.set_buffer(3, &self.prefill.exp_offsets, 0);
        batch.set_buffer(4, &self.prefill.bucket_pairs, 0);
        batch.set_buffer(5, &self.prefill.active_exps, 0);
        batch.set_buffer(6, &self.prefill.active_count, 0);
        batch.set_buffer(7, &self.prefill.moe_hidden, 0);
        batch.set_buffer(8, &self.prefill.moe_partial, 0);
        batch.dispatch((N_EMBD / 16, max_active, 1), (64, 1, 1));

        let n_embd_u32 = N_EMBD as u32;
        batch.set_pipeline(&self.pipes.moe_reduce_batch);
        batch.set_bytes(0, &n_embd_u32);
        batch.set_buffer(1, &self.prefill.moe_partial, 0);
        batch.set_buffer(2, &self.prefill.expert_weights, 0);
        batch.set_buffer(3, &self.prefill.moe_out, 0);
        batch.dispatch(((N_EMBD + 63) / 64, m_ffn, 1), (64, 1, 1));

        self.encode_conv4_batch(
            batch,
            &self.prefill.moe_out,
            layer.ffn_post_conv,
            &self.prefill.k_dyn,
            il,
            2 * kv_channels + N_EMBD,
            &self.prefill.post_conv_out,
            N_EMBD,
            m_ffn,
            false,
        );

        batch.set_pipeline(&self.pipes.vec_add_batch);
        batch.set_bytes(0, &n4_ffn);
        batch.set_buffer(1, &self.prefill.ffn_inp, 0);
        batch.set_buffer(2, &self.prefill.post_conv_out, 0);
        batch.set_buffer(3, &self.prefill.cur, 0);
        batch.dispatch((((m_ffn * N_EMBD / 4) + 63) / 64, 1, 1), (64, 1, 1));
    }

    /// Profile per-stage GPU execution times across a real 48-visit decode step.
    pub fn profile_decode(&mut self, prompt: &[u32]) -> Result<(), String> {
        self.reset();
        let (tok, _) = self.prefill_tokens(prompt)?;
        let _ = self.forward_token(tok, true)?;
        let pos = self.pos;

        let mut total_ms = 0.0;
        for _ in 0..8 {
            let (_, s) = self.forward_token(tok, true)?;
            total_ms += s * 1e3;
        }
        total_ms /= 8.0;

        let visits: Vec<(usize, usize, bool)> = (0..6)
            .map(|ip| (ip, ip, false))
            .chain((6..18).map(|ip| (ip, ip, false)))
            .chain((6..18).map(|ip| (24 + (ip - 6), ip, true)))
            .chain((6..18).map(|ip| (36 + (ip - 6), ip, true)))
            .chain((18..24).map(|ip| (ip, ip, false)))
            .collect();

        let time_group = |f: &dyn Fn(&CommandBatch)| -> f64 {
            let b0 = self.ctx.begin_batch().unwrap();
            f(&b0);
            let _ = b0.commit_and_wait();
            let mut sum = 0.0;
            for _ in 0..6 {
                let b = self.ctx.begin_batch().unwrap();
                f(&b);
                sum += b.commit_and_wait().gpu_seconds * 1e3;
            }
            sum / 6.0
        };

        let t_attn_proj = time_group(&|batch| {
            for &(_, ip, has_msg) in &visits {
                let layer = &self.layers[ip];
                let has_dyn = !layer.is_swa;
                let sep = has_msg || !layer.is_swa;
                let proj_params = AttnProjParams {
                    k: N_EMBD as u32,
                    has_dyn: u32::from(has_dyn),
                    in_k_off4: if sep { (N_EMBD / 4) as u32 } else { 0 },
                    in_v_off4: if sep { (2 * N_EMBD / 4) as u32 } else { 0 },
                };
                let proj_total = if has_dyn { 8664usize } else { 8600usize };
                batch.set_pipeline(&self.pipes.gemv_q8_0_attn_proj);
                batch.set_bytes(0, &proj_params);
                batch.set_buffer(1, &self.weights, layer.wq);
                batch.set_buffer(2, &self.weights, layer.w_gate);
                batch.set_buffer(3, &self.weights, layer.w_rel);
                batch.set_buffer(4, &self.weights, layer.w_sink);
                batch.set_buffer(5, &self.weights, layer.wk);
                batch.set_buffer(6, &self.weights, layer.wv);
                batch.set_buffer(7, &self.weights, layer.attn_k_conv_proj.unwrap_or(layer.wk));
                batch.set_buffer(8, &self.weights, layer.attn_v_conv_proj.unwrap_or(layer.wv));
                batch.set_buffer(9, &self.scratch.attn_normed, 0);
                batch.set_buffer(10, &self.scratch.q, 0);
                batch.set_buffer(11, &self.scratch.g, 0);
                batch.set_buffer(12, &self.scratch.r, 0);
                batch.set_buffer(13, &self.scratch.s, 0);
                batch.set_buffer(14, &self.scratch.k_raw, 0);
                batch.set_buffer(15, &self.scratch.v_raw, 0);
                batch.set_buffer(16, &self.scratch.k_dyn, 0);
                batch.set_buffer(17, &self.scratch.v_dyn, 0);
                batch.dispatch(((proj_total + 15) / 16, 1, 1), (64, 1, 1));
            }
        });

        let t_wo = time_group(&|batch| {
            let wo_params = GemvParams { k: (N_HEAD * HEAD_DIM) as u32, n: N_EMBD as u32 };
            for &(_, ip, _) in &visits {
                batch.set_pipeline(&self.pipes.gemv_q8_0);
                batch.set_bytes(0, &wo_params);
                batch.set_buffer(1, &self.weights, self.layers[ip].wo);
                batch.set_buffer(2, &self.scratch.attn_out, 0);
                batch.set_buffer(3, &self.scratch.wo_out, 0);
                batch.dispatch(((N_EMBD + 15) / 16, 1, 1), (64, 1, 1));
            }
        });

        let t_attn_prep_dec = time_group(&|batch| {
            let kv_channels = N_HEAD_KV * HEAD_DIM;
            for &(il, ip, _) in &visits {
                let layer = &self.layers[ip];
                let kv_slot = &self.kv_slots[il];
                let has_dyn = !layer.is_swa;
                let slot_pos = if kv_slot.is_swa { pos & (SWA_WINDOW - 1) } else { pos };
                let conv_base = il * CONV_SLOT_BYTES;
                let prep_params = AttnPrepParams {
                    n_dist: (pos + 1).min(REL_EXTENT) as u32,
                    capacity: kv_slot.capacity as u32,
                    slot_pos: slot_pos as u32,
                    has_dyn: u32::from(has_dyn),
                    tau: 1.0,
                    inv_sqrt_scale: if has_dyn { 9.0f32.sqrt().recip() } else { 5.0f32.sqrt().recip() },
                    is_swa: u32::from(kv_slot.is_swa),
                    global_idx: kv_slot.global_idx as u32,
                };
                batch.set_pipeline(&self.pipes.attn_prep);
                batch.set_bytes(0, &prep_params);
                batch.set_buffer(1, &self.scratch.q, 0);
                batch.set_buffer(2, &self.weights, layer.attn_q_clip);
                batch.set_buffer(3, &self.scratch.r, 0);
                batch.set_buffer(4, &self.weights, layer.attn_rel_clip);
                batch.set_buffer(5, &self.weights, layer.attn_rel_bias);
                batch.set_buffer(6, &self.scratch.rel_table, 0);
                batch.set_buffer(7, &self.scratch.k_raw, 0);
                batch.set_buffer(8, &self.scratch.v_raw, 0);
                batch.set_buffer(9, &self.weights, layer.attn_k_conv);
                batch.set_buffer(10, &self.weights, layer.attn_v_conv);
                batch.set_buffer(11, &self.scratch.k_dyn, 0);
                batch.set_buffer(12, &self.scratch.v_dyn, 0);
                batch.set_buffer(13, &self.conv_state, conv_base);
                batch.set_buffer(14, &self.conv_state, conv_base + kv_channels * CONV_TAPS_STORED * 4);
                if kv_slot.is_swa {
                    batch.set_buffer(15, &self.swa_kv_buf, kv_slot.k_offset);
                    batch.set_buffer(16, &self.swa_kv_buf, kv_slot.v_offset);
                } else {
                    batch.set_buffer(15, &self.kv_pool.k_buf, 0);
                    batch.set_buffer(16, &self.kv_pool.v_buf, 0);
                }
                batch.set_buffer(17, &self.kv_pool.page_table_buf, 0);
                batch.dispatch((N_HEAD + N_HEAD_KV, 1, 1), (32, 1, 1));

                let attn_params = AttnDecodeParams {
                    pos: pos as u32,
                    capacity: kv_slot.capacity as u32,
                    is_swa: u32::from(kv_slot.is_swa),
                    scale: (HEAD_DIM as f32).sqrt().recip(),
                    global_idx: kv_slot.global_idx as u32,
                };
                batch.set_pipeline(&self.pipes.attn_decode);
                batch.set_bytes(0, &attn_params);
                batch.set_buffer(1, &self.scratch.q, 0);
                if kv_slot.is_swa {
                    batch.set_buffer(2, &self.swa_kv_buf, kv_slot.k_offset);
                    batch.set_buffer(3, &self.swa_kv_buf, kv_slot.v_offset);
                } else {
                    batch.set_buffer(2, &self.kv_pool.k_buf, 0);
                    batch.set_buffer(3, &self.kv_pool.v_buf, 0);
                }
                batch.set_buffer(4, &self.scratch.rel_table, 0);
                batch.set_buffer(5, &self.scratch.s, 0);
                batch.set_buffer(6, &self.scratch.g, 0);
                batch.set_buffer(7, &self.scratch.attn_out, 0);
                batch.set_buffer(8, &self.kv_pool.page_table_buf, 0);
                batch.dispatch((N_HEAD, 1, 1), (128, 1, 1));
            }
        });

        let t_mix_post = time_group(&|batch| {
            let kv_channels = N_HEAD_KV * HEAD_DIM;
            for &(il, ip, has_msg) in &visits {
                let layer = &self.layers[ip];
                if let Some(rq) = layer.attn_res_query {
                    self.encode_block_mix_norm(
                        batch, &self.scratch.blocks, &self.scratch.cur, rq, &self.scratch.mixed,
                        2, if layer.is_swa { 1 } else { 3 }, 0,
                        self.tok_norm_off, self.tok_norm_off, self.tok_norm_off,
                    );
                }
                let post_params = PostAttnMixParams {
                    d: N_EMBD as u32,
                    n_blocks_before: 2,
                    push_block: 0,
                    apply_ffn_norm: u32::from(!has_msg),
                    inv_sqrt_scale: 5.0f32.sqrt().recip(),
                };
                batch.set_pipeline(&self.pipes.post_attn_conv_stage1);
                batch.set_bytes(0, &post_params);
                batch.set_buffer(1, &self.scratch.cur, 0);
                batch.set_buffer(2, &self.scratch.wo_out, 0);
                batch.set_buffer(3, &self.weights, layer.attn_post_conv);
                batch.set_buffer(4, &self.conv_state, il * CONV_SLOT_BYTES + 2 * kv_channels * CONV_TAPS_STORED * 4);
                batch.set_buffer(5, &self.scratch.blocks, 0);
                batch.set_buffer(6, &self.scratch.ffn_inp, 0);
                batch.set_buffer(7, &self.weights, layer.ffn_res_query);
                batch.set_buffer(8, &self.scratch.mix_partials, 0);
                batch.dispatch((18, 1, 1), (32, 1, 1));

                let mix_p = BlockMixNormParams {
                    d: N_EMBD as u32,
                    n_blocks: 2,
                    n_queries: 1,
                    norm_mode: u32::from(!has_msg),
                };
                batch.set_pipeline(&self.pipes.block_mix_stage2);
                batch.set_bytes(0, &mix_p);
                batch.set_buffer(1, &self.scratch.blocks, 0);
                batch.set_buffer(2, &self.scratch.ffn_inp, 0);
                batch.set_buffer(3, &self.scratch.mix_partials, 0);
                batch.set_buffer(4, &self.scratch.ffn_normed, 0);
                batch.set_buffer(5, &self.scratch.out_sq_partials, 0);
                batch.dispatch((18, 1, 1), (32, 1, 1));
                if !has_msg {
                    batch.set_pipeline(&self.pipes.rms_norm_finish);
                    batch.set_bytes(0, &mix_p);
                    batch.set_buffer(1, &self.scratch.out_sq_partials, 0);
                    batch.set_buffer(2, &self.weights, layer.ffn_norm);
                    batch.set_buffer(3, &self.weights, layer.ffn_norm);
                    batch.set_buffer(4, &self.weights, layer.ffn_norm);
                    batch.set_buffer(5, &self.scratch.ffn_normed, 0);
                    batch.dispatch((18, 1, 1), (32, 1, 1));
                }
            }
        });

        let t_ctrl = time_group(&|batch| {
            for &(_, ip, has_msg) in &visits {
                if !has_msg {
                    continue;
                }
                let layer = &self.layers[ip];
                let loop_layer = &self.loop_layers[ip - 6];
                self.encode_block_mix_norm(
                    batch, &self.scratch.bank_block, &self.scratch.bank_out, loop_layer.msg_query,
                    &self.scratch.messages, 1, 4, 0, self.tok_norm_off, self.tok_norm_off, self.tok_norm_off,
                );
                self.encode_control_qkv(batch, layer.is_swa, loop_layer);
                self.encode_control_ffn(batch, &loop_layer.ctrls[3]);
            }
        });

        let t_router = time_group(&|batch| {
            let rp = GemvParams { k: N_EMBD as u32, n: N_EXPERT as u32 };
            let ne = N_EXPERT as u32;
            let ws = 8.0f32;
            for &(_, ip, _) in &visits {
                let layer = &self.layers[ip];
                batch.set_pipeline(&self.pipes.gemv_f32_router);
                batch.set_bytes(0, &rp);
                batch.set_buffer(1, &self.weights, layer.ffn_gate_inp);
                batch.set_buffer(2, &self.scratch.ffn_normed, 0);
                batch.set_buffer(3, &self.scratch.router_logits, 0);
                batch.dispatch((N_EXPERT / 2, 1, 1), (64, 1, 1));

                batch.set_pipeline(&self.pipes.moe_topk8);
                batch.set_bytes(0, &ne);
                batch.set_bytes(1, &ws);
                batch.set_buffer(2, &self.scratch.router_logits, 0);
                batch.set_buffer(3, &self.weights, layer.exp_probs_b);
                batch.set_buffer(4, &self.scratch.expert_ids, 0);
                batch.set_buffer(5, &self.scratch.expert_weights, 0);
                batch.dispatch((1, 1, 1), (32, 1, 1));
            }
        });

        let t_moe_gu = time_group(&|batch| {
            for &(_, ip, _) in &visits {
                let layer = &self.layers[ip];
                let gu_params = MoeParams {
                    k: N_EMBD as u32,
                    n: N_FF_EXP as u32,
                    expert_stride_bytes: layer.ffn_gate_up_stride as u32,
                };
                batch.set_pipeline(&self.pipes.moe_iq2_situ);
                batch.set_bytes(0, &gu_params);
                batch.set_buffer(1, &self.weights, layer.ffn_gate_up_exps);
                batch.set_buffer(2, &self.scratch.expert_ids, 0);
                batch.set_buffer(3, &self.scratch.ffn_normed, 0);
                batch.set_buffer(4, &self.scratch.moe_hidden, 0);
                batch.dispatch((N_FF_EXP / 32, 8, 1), (128, 1, 1));
            }
        });

        let t_moe_dn = time_group(&|batch| {
            let kv_channels = N_HEAD_KV * HEAD_DIM;
            let n_embd_u32 = N_EMBD as u32;
            let inv_sqrt5 = 5.0f32.sqrt().recip();
            for &(il, ip, _) in &visits {
                let layer = &self.layers[ip];
                let dn_params = MoeParams {
                    k: N_FF_EXP as u32,
                    n: N_EMBD as u32,
                    expert_stride_bytes: layer.ffn_down_stride as u32,
                };
                batch.set_pipeline(if layer.ffn_down_is_iq4 { &self.pipes.moe_iq4_down } else { &self.pipes.moe_q2_down });
                batch.set_bytes(0, &dn_params);
                batch.set_buffer(1, &self.weights, layer.ffn_down_exps);
                batch.set_buffer(2, &self.scratch.expert_ids, 0);
                batch.set_buffer(3, &self.scratch.moe_hidden, 0);
                batch.set_buffer(4, &self.scratch.moe_partial, 0);
                batch.dispatch((N_EMBD / 16, 8, 1), (64, 1, 1));

                batch.set_pipeline(&self.pipes.moe_reduce_conv4_add);
                batch.set_bytes(0, &n_embd_u32);
                batch.set_bytes(1, &inv_sqrt5);
                batch.set_buffer(2, &self.scratch.moe_partial, 0);
                batch.set_buffer(3, &self.scratch.expert_weights, 0);
                batch.set_buffer(4, &self.weights, layer.ffn_post_conv);
                batch.set_buffer(5, &self.conv_state, il * CONV_SLOT_BYTES + (2 * kv_channels + N_EMBD) * CONV_TAPS_STORED * 4);
                batch.set_buffer(6, &self.scratch.ffn_inp, 0);
                batch.set_buffer(7, &self.scratch.cur, 0);
                batch.dispatch(((N_EMBD + 63) / 64, 1, 1), (64, 1, 1));
            }
        });

        let t_head = time_group(&|batch| {
            let head_params = GemvParams { k: N_EMBD as u32, n: VOCAB_UNPADDED as u32 };
            batch.set_pipeline(&self.pipes.gemv_q6_k);
            batch.set_bytes(0, &head_params);
            batch.set_buffer(1, &self.weights, self.output_weight_off);
            batch.set_buffer(2, &self.scratch.cur, 0);
            batch.set_buffer(3, &self.scratch.logits, 0);
            batch.dispatch(((VOCAB_UNPADDED + 15) / 16, 1, 1), (64, 1, 1));
            let vocab_u32 = VOCAB_UNPADDED as u32;
            let cap = LOGIT_SOFTCAP;
            batch.set_pipeline(&self.pipes.softcap_stage1);
            batch.set_bytes(0, &vocab_u32);
            batch.set_bytes(1, &cap);
            batch.set_buffer(2, &self.scratch.logits, 0);
            batch.set_buffer(3, &self.scratch.argmax_val, 0);
            batch.set_buffer(4, &self.scratch.argmax_idx, 0);
            batch.dispatch((ARGMAX_PARTIALS, 1, 1), (256, 1, 1));
            let n_part = ARGMAX_PARTIALS as u32;
            batch.set_pipeline(&self.pipes.softcap_stage2);
            batch.set_bytes(0, &n_part);
            batch.set_buffer(1, &self.scratch.argmax_val, 0);
            batch.set_buffer(2, &self.scratch.argmax_idx, 0);
            batch.set_buffer(3, &self.scratch.out_token, 0);
            batch.set_buffer(4, &self.scratch.out_max_logit, 0);
            batch.dispatch((1, 1, 1), (256, 1, 1));
        });

        let sum_parts = t_attn_proj + t_wo + t_attn_prep_dec + t_mix_post + t_ctrl + t_router + t_moe_gu + t_moe_dn + t_head;
        println!("\n=== M1 Max 48-Visit Decode Breakdown (pos={pos}) ===");
        println!("  Full 1-CB decode step:        {:6.2} ms ({:5.2} tok/s)", total_ms, 1000.0 / total_ms);
        println!("  Sum of isolated stage groups: {:6.2} ms", sum_parts);
        println!("  1. Attn QGRSKV+dyn (48x):     {:6.2} ms ({:4.1}%)", t_attn_proj, 100.0 * t_attn_proj / total_ms);
        println!("  2. Attn wo         (48x):     {:6.2} ms ({:4.1}%)", t_wo, 100.0 * t_wo / total_ms);
        println!("  3. Attn prep+dec   (48x):     {:6.2} ms ({:4.1}%)", t_attn_prep_dec, 100.0 * t_attn_prep_dec / total_ms);
        println!("  4. Block mix+post  (48x):     {:6.2} ms ({:4.1}%)", t_mix_post, 100.0 * t_mix_post / total_ms);
        println!("  5. Loop control    (24x):     {:6.2} ms ({:4.1}%)", t_ctrl, 100.0 * t_ctrl / total_ms);
        println!("  6. Router+topk8    (48x):     {:6.2} ms ({:4.1}%)", t_router, 100.0 * t_router / total_ms);
        println!("  7. MoE IQ2+SiTU    (48x8):    {:6.2} ms ({:4.1}%)", t_moe_gu, 100.0 * t_moe_gu / total_ms);
        println!("  8. MoE down+conv   (48x8):    {:6.2} ms ({:4.1}%)", t_moe_dn, 100.0 * t_moe_dn / total_ms);
        println!("  9. LM head+argmax  (1x):      {:6.2} ms ({:4.1}%)", t_head, 100.0 * t_head / total_ms);
        Ok(())
    }

    /// Profile per-stage GPU execution times for a speculative verification batch of `m` (`2..=8`) tokens.
    pub fn profile_verify(&mut self, m: usize) -> Result<(), String> {
        let prompt = [200002u32, 200004, 34182, 279, 154554, 150628, 25, 220, 15, 200010, 200000, 200004, 3711, 200010, 200001];
        self.reset();
        let (first, _) = self.prefill_tokens(&prompt)?;
        let mut verify_toks = vec![first; m];
        for i in 1..m {
            verify_toks[i] = 149862 + (i as u32);
        }
        let (_, _) = self.forward_verify_batch(&verify_toks)?;
        let mut full_ms = 0.0;
        for _ in 0..4 {
            let (_, s) = self.forward_verify_batch(&verify_toks)?;
            full_ms += s * 1e3;
        }
        full_ms /= 4.0;

        let visits: Vec<(usize, usize, bool)> = (0..6)
            .map(|ip| (ip, ip, false))
            .chain((6..18).map(|ip| (ip, ip, false)))
            .chain((6..18).map(|ip| (24 + (ip - 6), ip, true)))
            .chain((6..18).map(|ip| (36 + (ip - 6), ip, true)))
            .chain((18..24).map(|ip| (ip, ip, false)))
            .collect();

        let time_group = |f: &dyn Fn(&CommandBatch)| -> f64 {
            let b0 = self.ctx.begin_batch().unwrap();
            f(&b0);
            let _ = b0.commit_and_wait();
            let mut sum = 0.0;
            for _ in 0..4 {
                let b = self.ctx.begin_batch().unwrap();
                f(&b);
                sum += b.commit_and_wait().gpu_seconds * 1e3;
            }
            sum / 4.0
        };

        let pos0 = self.pos;
        self.kv_pool.ensure_writable_up_to(&self.ctx, pos0, pos0 + m)?;
        let max_active = (m * 8).min(N_EXPERT);
        let t_attn_gemm = time_group(&|batch| {
            for &(_, ip, _) in &visits {
                let l = &self.layers[ip];
                let has_dyn = !l.is_swa;
                if m <= 16 {
                    let proj_params = AttnProjBatchParams {
                        m: m as u32,
                        k: N_EMBD as u32,
                        has_dyn: u32::from(has_dyn),
                        in_k_off4: 0,
                        in_v_off4: 0,
                    };
                    let (proj_pipe, proj_threads) = if m <= 2 {
                        (&self.pipes.gemm_q8_0_attn_proj_m2, 64usize)
                    } else if m <= 4 {
                        (&self.pipes.gemm_q8_0_attn_proj_m4, 128usize)
                    } else if m <= 8 {
                        (&self.pipes.gemm_q8_0_attn_proj_m8, 128usize)
                    } else {
                        (&self.pipes.gemm_q8_0_attn_proj_m16, 128usize)
                    };
                    batch.set_pipeline(proj_pipe);
                    batch.set_bytes(0, &proj_params);
                    batch.set_buffer(1, &self.weights, l.wq);
                    batch.set_buffer(2, &self.weights, l.w_gate);
                    batch.set_buffer(3, &self.weights, l.w_rel);
                    batch.set_buffer(4, &self.weights, l.w_sink);
                    batch.set_buffer(5, &self.weights, l.wk);
                    batch.set_buffer(6, &self.weights, l.wv);
                    batch.set_buffer(7, &self.weights, l.attn_k_conv_proj.unwrap_or(l.wk));
                    batch.set_buffer(8, &self.weights, l.attn_v_conv_proj.unwrap_or(l.wv));
                    batch.set_buffer(9, &self.prefill.attn_normed, 0);
                    batch.set_buffer(10, &self.prefill.q, 0);
                    batch.set_buffer(11, &self.prefill.g, 0);
                    batch.set_buffer(12, &self.prefill.r, 0);
                    batch.set_buffer(13, &self.prefill.s, 0);
                    batch.set_buffer(14, &self.prefill.k_raw, 0);
                    batch.set_buffer(15, &self.prefill.v_raw, 0);
                    batch.set_buffer(16, &self.prefill.k_dyn, 0);
                    batch.set_buffer(17, &self.prefill.v_dyn, 0);
                    batch.dispatch((if has_dyn { 542 } else { 538 }, 1, 1), (proj_threads, 1, 1));
                } else {
                    self.encode_gemm_q8(batch, l.wq, &self.prefill.attn_normed, 0, &self.prefill.q, 0, m, N_HEAD * HEAD_DIM, N_EMBD);
                    self.encode_gemm_q8(batch, l.w_gate, &self.prefill.attn_normed, 0, &self.prefill.g, 0, m, N_HEAD * HEAD_DIM, N_EMBD);
                    self.encode_gemm_q8(batch, l.w_rel, &self.prefill.attn_normed, 0, &self.prefill.r, 0, m, N_HEAD * N_REL, N_EMBD);
                    self.encode_gemm_q8(batch, l.w_sink, &self.prefill.attn_normed, 0, &self.prefill.s, 0, m, N_HEAD, N_EMBD);
                    self.encode_gemm_q8(batch, l.wk, &self.prefill.attn_normed, 0, &self.prefill.k_raw, 0, m, N_HEAD_KV * HEAD_DIM, N_EMBD);
                    self.encode_gemm_q8(batch, l.wv, &self.prefill.attn_normed, 0, &self.prefill.v_raw, 0, m, N_HEAD_KV * HEAD_DIM, N_EMBD);
                    if has_dyn {
                        self.encode_gemm_q8(batch, l.attn_k_conv_proj.unwrap(), &self.prefill.attn_normed, 0, &self.prefill.k_dyn, 0, m, 4 * N_HEAD_KV, N_EMBD);
                        self.encode_gemm_q8(batch, l.attn_v_conv_proj.unwrap(), &self.prefill.attn_normed, 0, &self.prefill.v_dyn, 0, m, 4 * N_HEAD_KV, N_EMBD);
                    }
                }
                self.encode_gemm_q8(batch, l.wo, &self.prefill.attn_out, 0, &self.prefill.wo_out, 0, m, N_EMBD, N_HEAD * HEAD_DIM);
            }
        });
        let t_ctrl_gemm = time_group(&|batch| {
            let slice_bytes = m * N_EMBD * 4;
            for &(_, ip, has_msg) in &visits {
                if !has_msg { continue; }
                let ll = &self.loop_layers[ip - 6];
                if m <= 16 {
                    self.encode_control_qkv_m8(batch, self.layers[ip].is_swa, ll, m);
                    self.encode_control_ffn_m8(batch, &ll.ctrls[3], m);
                } else {
                    for j in 0..3 {
                        self.encode_control_batch(batch, &self.prefill.mixed, 0, &self.prefill.messages, j * slice_bytes, &ll.ctrls[j], &self.prefill.attn_in, j * slice_bytes, m);
                    }
                    self.encode_control_batch(batch, &self.prefill.mixed, 0, &self.prefill.messages, 3 * slice_bytes, &ll.ctrls[3], &self.prefill.attn_in, 0, m);
                }
            }
        });
        let t_attn_core = time_group(&|batch| {
            for &(il, ip, _) in &visits {
                let l = &self.layers[ip];
                let kv = &self.kv_slots[il];
                let pp = AttnPrepBatchParams { pos0: pos0 as u32, m: m as u32, capacity: kv.capacity as u32, is_swa: u32::from(kv.is_swa), has_dyn: u32::from(!l.is_swa), inv_sqrt_scale: 1.0, use_tree: 0, global_idx: kv.global_idx as u32 };
                batch.set_pipeline(&self.pipes.attn_prep_batch_f16);
                batch.set_bytes(0, &pp);
                batch.set_buffer(1, &self.prefill.q, 0);
                batch.set_buffer(2, &self.weights, l.attn_q_clip);
                batch.set_buffer(3, &self.prefill.r, 0);
                batch.set_buffer(4, &self.weights, l.attn_rel_clip);
                batch.set_buffer(5, &self.weights, l.attn_rel_bias);
                batch.set_buffer(6, &self.prefill.rel_table, 0);
                batch.set_buffer(7, &self.prefill.k_conv, 0);
                batch.set_buffer(8, &self.prefill.v_conv, 0);
                if kv.is_swa {
                    batch.set_buffer(9, &self.swa_kv_buf, kv.k_offset);
                    batch.set_buffer(10, &self.swa_kv_buf, kv.v_offset);
                } else {
                    batch.set_buffer(9, &self.kv_pool.k_buf, 0);
                    batch.set_buffer(10, &self.kv_pool.v_buf, 0);
                }
                batch.set_buffer(11, &self.tree_rows, 0);
                batch.set_buffer(12, &self.kv_pool.page_table_buf, 0);
                batch.dispatch((N_HEAD + N_HEAD_KV, m, 1), (32, 1, 1));

                let ap = AttnPrefillParams { pos0: pos0 as u32, m: m as u32, capacity: kv.capacity as u32, is_swa: u32::from(kv.is_swa), scale: (HEAD_DIM as f32).sqrt().recip(), use_tree: 0, global_idx: kv.global_idx as u32 };
                batch.set_pipeline(&self.pipes.attn_prefill_f16);
                batch.set_bytes(0, &ap);
                batch.set_buffer(1, &self.prefill.q, 0);
                if kv.is_swa {
                    batch.set_buffer(2, &self.swa_kv_buf, kv.k_offset);
                    batch.set_buffer(3, &self.swa_kv_buf, kv.v_offset);
                } else {
                    batch.set_buffer(2, &self.kv_pool.k_buf, 0);
                    batch.set_buffer(3, &self.kv_pool.v_buf, 0);
                }
                batch.set_buffer(4, &self.prefill.rel_table, 0);
                batch.set_buffer(5, &self.prefill.s, 0);
                batch.set_buffer(6, &self.prefill.g, 0);
                batch.set_buffer(7, &self.prefill.attn_out, 0);
                batch.set_buffer(8, &self.tree_rows, 0);
                batch.set_buffer(9, &self.kv_pool.page_table_buf, 0);
                batch.dispatch((N_HEAD, m, 1), (128, 1, 1));
            }
        });
        let t_moe_gu = time_group(&|batch| {
            for &(_, ip, _) in &visits {
                let l = &self.layers[ip];
                let gu_p = MoeBatchParams { k: N_EMBD as u32, n: N_FF_EXP as u32, expert_stride_bytes: l.ffn_gate_up_stride as u32, m: m as u32 };
                batch.set_pipeline(&self.pipes.moe_iq2_grouped);
                batch.set_bytes(0, &gu_p);
                batch.set_buffer(1, &self.weights, l.ffn_gate_up_exps);
                batch.set_buffer(2, &self.prefill.exp_counts, 0);
                batch.set_buffer(3, &self.prefill.exp_offsets, 0);
                batch.set_buffer(4, &self.prefill.bucket_pairs, 0);
                batch.set_buffer(5, &self.prefill.active_exps, 0);
                batch.set_buffer(6, &self.prefill.active_count, 0);
                batch.set_buffer(7, &self.prefill.ffn_normed, 0);
                batch.set_buffer(8, &self.prefill.moe_hidden, 0);
                batch.dispatch((N_FF_EXP / 16, max_active, 1), (128, 1, 1));
            }
        });
        let t_moe_dn = time_group(&|batch| {
            for &(_, ip, _) in &visits {
                let l = &self.layers[ip];
                let dn_p = MoeBatchParams { k: N_FF_EXP as u32, n: N_EMBD as u32, expert_stride_bytes: l.ffn_down_stride as u32, m: m as u32 };
                batch.set_pipeline(if l.ffn_down_is_iq4 { &self.pipes.moe_iq4_grouped } else { &self.pipes.moe_q2_grouped });
                batch.set_bytes(0, &dn_p);
                batch.set_buffer(1, &self.weights, l.ffn_down_exps);
                batch.set_buffer(2, &self.prefill.exp_counts, 0);
                batch.set_buffer(3, &self.prefill.exp_offsets, 0);
                batch.set_buffer(4, &self.prefill.bucket_pairs, 0);
                batch.set_buffer(5, &self.prefill.active_exps, 0);
                batch.set_buffer(6, &self.prefill.active_count, 0);
                batch.set_buffer(7, &self.prefill.moe_hidden, 0);
                batch.set_buffer(8, &self.prefill.moe_partial, 0);
                batch.dispatch((N_EMBD / 16, max_active, 1), (64, 1, 1));
            }
        });
        let unique_exp: usize = self.prefill.exp_counts.as_slice::<u32>().iter().filter(|&&c| c > 0).count();
        let t_head = time_group(&|batch| {
            let mut row_off = 0usize;
            while row_off < m {
                let sub_m = (m - row_off).min(8);
                let hp = GemmParams { m: sub_m as u32, n: VOCAB_UNPADDED as u32, k: N_EMBD as u32 };
                batch.set_pipeline(&self.pipes.gemm_q6_k_multi);
                batch.set_bytes(0, &hp);
                batch.set_buffer(1, &self.weights, self.output_weight_off);
                batch.set_buffer(2, &self.prefill.mixed, row_off * N_EMBD * 4);
                batch.set_buffer(3, &self.verify_logits, row_off * VOCAB_UNPADDED * 4);
                batch.dispatch(((VOCAB_UNPADDED + 15) / 16, 1, 1), (128, 1, 1));
                row_off += sub_m;
            }
        });
        let t_mix = time_group(&|batch| {
            for &(_, ip, has_msg) in &visits {
                let l = &self.layers[ip];
                if has_msg {
                    self.encode_block_mix_batch(batch, &self.prefill.bank_block, &self.prefill.bank_out, self.loop_layers[ip - 6].msg_query, &self.prefill.messages, m, 1, 4, 0, self.tok_norm_off, self.tok_norm_off, self.tok_norm_off);
                }
                if let Some(rq) = l.attn_res_query {
                    self.encode_block_mix_batch(batch, &self.prefill.blocks, &self.prefill.cur, rq, &self.prefill.mixed, m, 2, if l.is_swa { 1 } else { 3 }, 0, self.tok_norm_off, self.tok_norm_off, self.tok_norm_off);
                }
                self.encode_block_mix_batch(batch, &self.prefill.blocks, &self.prefill.ffn_inp, l.ffn_res_query, &self.prefill.ffn_normed, m, 2, 1, 1, l.ffn_norm, l.ffn_norm, l.ffn_norm);
            }
        });
        let t_router_bkt = time_group(&|batch| {
            let rp = GemmParams { m: m as u32, n: N_EXPERT as u32, k: N_EMBD as u32 };
            let ne = N_EXPERT as u32;
            let ws = 8.0f32;
            let m_u32 = m as u32;
            for &(_, ip, _) in &visits {
                let l = &self.layers[ip];
                batch.set_pipeline(&self.pipes.router_batch);
                batch.set_bytes(0, &rp);
                batch.set_buffer(1, &self.weights, l.ffn_gate_inp);
                batch.set_buffer(2, &self.prefill.ffn_normed, 0);
                batch.set_buffer(3, &self.prefill.router_logits, 0);
                batch.dispatch((N_EXPERT / 2, (m + 15) / 16, 1), (64, 1, 1));
                batch.set_pipeline(&self.pipes.moe_topk8_batch);
                batch.set_bytes(0, &ne);
                batch.set_bytes(1, &ws);
                batch.set_buffer(2, &self.prefill.router_logits, 0);
                batch.set_buffer(3, &self.weights, l.exp_probs_b);
                batch.set_buffer(4, &self.prefill.expert_ids, 0);
                batch.set_buffer(5, &self.prefill.expert_weights, 0);
                batch.dispatch((m, 1, 1), (32, 1, 1));
                batch.set_pipeline(&self.pipes.moe_build_buckets);
                batch.set_bytes(0, &m_u32);
                batch.set_buffer(1, &self.prefill.expert_ids, 0);
                batch.set_buffer(2, &self.prefill.exp_counts, 0);
                batch.set_buffer(3, &self.prefill.exp_offsets, 0);
                batch.set_buffer(4, &self.prefill.bucket_pairs, 0);
                batch.set_buffer(5, &self.prefill.active_exps, 0);
                batch.set_buffer(6, &self.prefill.active_count, 0);
                batch.dispatch((1, 1, 1), (128, 1, 1));
            }
        });
        let sum_parts = t_attn_gemm + t_ctrl_gemm + t_attn_core + t_moe_gu + t_moe_dn + t_head + t_mix + t_router_bkt;
        println!("\n=== Verify Batch Breakdown (m={m}, last-layer unique experts={unique_exp}/128) ===");
        println!("  Full verify batch:  {:6.2} ms", full_ms);
        println!("  Attn QGRSKVO GEMM:  {:6.2} ms", t_attn_gemm);
        println!("  Loop Ctrl GEMM:     {:6.2} ms", t_ctrl_gemm);
        println!("  Attn prep+prefill:  {:6.2} ms", t_attn_core);
        println!("  MoE IQ2 grouped:    {:6.2} ms", t_moe_gu);
        println!("  MoE down grouped:   {:6.2} ms", t_moe_dn);
        println!("  LM head Q6K multi:  {:6.2} ms", t_head);
        println!("  Block mix (120x):   {:6.2} ms", t_mix);
        println!("  Router+topk+bkt:    {:6.2} ms", t_router_bkt);
        println!("  Conv+norm+delta:    {:6.2} ms", full_ms - sum_parts);
        Ok(())
    }

    fn encode_forward_from_embedding(
        &self,
        batch: &CommandBatch,
        pos: usize,
        compute_logits: bool,
        capture_taps: bool,
    ) {
        let ratio = ((pos as f32) + 1.0) / LOG_SCALE_FLOOR;
        let tau = 1.0 + LOG_SCALE_ALPHA * ratio.max(1.0).ln();
        let mut n_blocks = 0usize;

        for ip in 0..6 {
            if capture_taps && ip == 5 {
                self.encode_vec_copy(batch, &self.scratch.cur, 0, &self.target_taps, 0, N_EMBD);
            }
            self.encode_layer(batch, ip, ip, pos, &mut n_blocks, false, tau);
        }
        self.encode_vec_copy(batch, &self.scratch.cur, 0, &self.scratch.prelude, 0, N_EMBD);

        for pass in 0..3 {
            if pass > 0 {
                let n4 = (N_EMBD / 4) as u32;
                batch.set_pipeline(&self.pipes.pass_reset_copy);
                batch.set_bytes(0, &n4);
                batch.set_buffer(1, &self.scratch.blocks, 2 * N_EMBD * 4);
                batch.set_buffer(2, &self.scratch.cur, 0);
                batch.set_buffer(3, &self.scratch.prelude, 0);
                batch.set_buffer(4, &self.scratch.bank_block, 0);
                batch.set_buffer(5, &self.scratch.bank_out, 0);
                batch.dispatch((((N_EMBD / 4) + 63) / 64, 1, 1), (64, 1, 1));
                n_blocks = 1;
            }
            for ip in 6..18 {
                let il = if pass == 0 {
                    ip
                } else {
                    N_PHYS_LAYERS + (pass - 1) * 12 + (ip - 6)
                };
                let visit = ip + pass * 12;
                if capture_taps && visit == 23 {
                    self.encode_vec_copy(batch, &self.scratch.cur, 0, &self.target_taps, N_EMBD * 4, N_EMBD);
                } else if capture_taps && visit == 41 {
                    self.encode_vec_copy(batch, &self.scratch.cur, 0, &self.target_taps, 2 * N_EMBD * 4, N_EMBD);
                }
                if pass > 0 {
                    let loop_layer = &self.loop_layers[ip - 6];
                    self.encode_block_mix_norm(
                        batch,
                        &self.scratch.bank_block,
                        &self.scratch.bank_out,
                        loop_layer.msg_query,
                        &self.scratch.messages,
                        1,
                        4,
                        0,
                        self.tok_norm_off,
                        self.tok_norm_off,
                        self.tok_norm_off,
                    );
                }
                self.encode_layer(batch, il, ip, pos, &mut n_blocks, pass > 0, tau);
            }
        }

        for ip in 18..N_PHYS_LAYERS {
            self.encode_layer(batch, ip, ip, pos, &mut n_blocks, false, tau);
        }

        if compute_logits || capture_taps {
            self.encode_block_mix_norm(
                batch,
                &self.scratch.blocks,
                &self.scratch.cur,
                self.output_res_query_off,
                &self.scratch.cur,
                n_blocks,
                1,
                1,
                self.output_norm_off,
                self.output_norm_off,
                self.output_norm_off,
            );
            if capture_taps {
                self.encode_vec_copy(batch, &self.scratch.cur, 0, &self.target_taps, 3 * N_EMBD * 4, N_EMBD);
            }
        }
        if compute_logits {
            self.encode_single_lm_head(batch);
        }
    }

    fn encode_single_lm_head(&self, batch: &CommandBatch) {
        let head_params = GemvParams {
            k: N_EMBD as u32,
            n: VOCAB_UNPADDED as u32,
        };
        batch.set_pipeline(&self.pipes.gemv_q6_k);
        batch.set_bytes(0, &head_params);
        batch.set_buffer(1, &self.weights, self.output_weight_off);
        batch.set_buffer(2, &self.scratch.cur, 0);
        batch.set_buffer(3, &self.scratch.logits, 0);
        batch.dispatch(((VOCAB_UNPADDED + 15) / 16, 1, 1), (64, 1, 1));

        let vocab_u32 = VOCAB_UNPADDED as u32;
        let cap = LOGIT_SOFTCAP;
        batch.set_pipeline(&self.pipes.softcap_stage1);
        batch.set_bytes(0, &vocab_u32);
        batch.set_bytes(1, &cap);
        batch.set_buffer(2, &self.scratch.logits, 0);
        batch.set_buffer(3, &self.scratch.argmax_val, 0);
        batch.set_buffer(4, &self.scratch.argmax_idx, 0);
        batch.dispatch((ARGMAX_PARTIALS, 1, 1), (256, 1, 1));

        let n_part = ARGMAX_PARTIALS as u32;
        batch.set_pipeline(&self.pipes.softcap_stage2);
        batch.set_bytes(0, &n_part);
        batch.set_buffer(1, &self.scratch.argmax_val, 0);
        batch.set_buffer(2, &self.scratch.argmax_idx, 0);
        batch.set_buffer(3, &self.scratch.out_token, 0);
        batch.set_buffer(4, &self.scratch.out_max_logit, 0);
        batch.dispatch((1, 1, 1), (256, 1, 1));
    }

    fn encode_layer(
        &self,
        batch: &CommandBatch,
        il: usize,
        ip: usize,
        pos: usize,
        n_blocks: &mut usize,
        has_messages: bool,
        tau: f32,
    ) {
        self.encode_layer_pre_moe(batch, il, ip, pos, n_blocks, has_messages, tau);
        let layer = &self.layers[ip];
        self.encode_layer_moe(
            batch,
            il,
            ip,
            &self.weights,
            layer.ffn_gate_up_exps,
            layer.ffn_gate_up_stride,
            layer.ffn_down_exps,
            layer.ffn_down_stride,
            &self.scratch.expert_ids,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_layer_pre_moe(
        &self,
        batch: &CommandBatch,
        il: usize,
        ip: usize,
        pos: usize,
        n_blocks: &mut usize,
        has_messages: bool,
        tau: f32,
    ) {
        let layer = &self.layers[ip];
        let is_swa = layer.is_swa;
        let conv_base = il * CONV_SLOT_BYTES;
        let kv_slot = &self.kv_slots[il];

        let separate_kv_in = if let Some(res_q_off) = layer.attn_res_query {
            let n_queries = if is_swa { 1 } else { 3 };
            if has_messages {
                self.encode_block_mix_norm(
                    batch,
                    &self.scratch.blocks,
                    &self.scratch.cur,
                    res_q_off,
                    &self.scratch.mixed,
                    *n_blocks,
                    n_queries,
                    0,
                    self.tok_norm_off,
                    self.tok_norm_off,
                    self.tok_norm_off,
                );
                let loop_layer = &self.loop_layers[ip - 6];
                self.encode_control_qkv(batch, is_swa, loop_layer);
                let (w0, w1, w2) = if is_swa {
                    let wn = layer.attn_norm.unwrap();
                    (wn, wn, wn)
                } else {
                    (
                        layer.attn_q_inp_norm.unwrap(),
                        layer.attn_k_inp_norm.unwrap(),
                        layer.attn_v_inp_norm.unwrap(),
                    )
                };
                self.encode_rms_norm_ctrl_finish(
                    batch,
                    &self.scratch.out_sq_partials,
                    w0,
                    w1,
                    w2,
                    &self.scratch.attn_normed,
                    1,
                    3,
                    is_swa,
                );
                true
            } else if is_swa {
                let wn = layer.attn_norm.unwrap();
                self.encode_block_mix_norm(
                    batch,
                    &self.scratch.blocks,
                    &self.scratch.cur,
                    res_q_off,
                    &self.scratch.attn_normed,
                    *n_blocks,
                    1,
                    1,
                    wn,
                    wn,
                    wn,
                );
                false
            } else {
                self.encode_block_mix_norm(
                    batch,
                    &self.scratch.blocks,
                    &self.scratch.cur,
                    res_q_off,
                    &self.scratch.attn_normed,
                    *n_blocks,
                    3,
                    3,
                    layer.attn_q_inp_norm.unwrap(),
                    layer.attn_k_inp_norm.unwrap(),
                    layer.attn_v_inp_norm.unwrap(),
                );
                true
            }
        } else {
            self.encode_rms_norm(
                batch,
                &self.scratch.cur,
                0,
                layer.attn_norm.unwrap(),
                &self.scratch.attn_normed,
                0,
                N_EMBD,
                1,
            );
            false
        };

        let has_dyn = !is_swa;
        let proj_params = AttnProjParams {
            k: N_EMBD as u32,
            has_dyn: u32::from(has_dyn),
            in_k_off4: if separate_kv_in { (N_EMBD / 4) as u32 } else { 0 },
            in_v_off4: if separate_kv_in { (2 * N_EMBD / 4) as u32 } else { 0 },
        };
        let proj_total = if has_dyn { 8664usize } else { 8600usize };
        batch.set_pipeline(&self.pipes.gemv_q8_0_attn_proj);
        batch.set_bytes(0, &proj_params);
        batch.set_buffer(1, &self.weights, layer.wq);
        batch.set_buffer(2, &self.weights, layer.w_gate);
        batch.set_buffer(3, &self.weights, layer.w_rel);
        batch.set_buffer(4, &self.weights, layer.w_sink);
        batch.set_buffer(5, &self.weights, layer.wk);
        batch.set_buffer(6, &self.weights, layer.wv);
        batch.set_buffer(7, &self.weights, layer.attn_k_conv_proj.unwrap_or(layer.wk));
        batch.set_buffer(8, &self.weights, layer.attn_v_conv_proj.unwrap_or(layer.wv));
        batch.set_buffer(9, &self.scratch.attn_normed, 0);
        batch.set_buffer(10, &self.scratch.q, 0);
        batch.set_buffer(11, &self.scratch.g, 0);
        batch.set_buffer(12, &self.scratch.r, 0);
        batch.set_buffer(13, &self.scratch.s, 0);
        batch.set_buffer(14, &self.scratch.k_raw, 0);
        batch.set_buffer(15, &self.scratch.v_raw, 0);
        batch.set_buffer(16, &self.scratch.k_dyn, 0);
        batch.set_buffer(17, &self.scratch.v_dyn, 0);
        batch.dispatch(((proj_total + 15) / 16, 1, 1), (64, 1, 1));

        let kv_channels = N_HEAD_KV * HEAD_DIM;
        let slot_pos = if kv_slot.is_swa { pos & (SWA_WINDOW - 1) } else { pos };
        let prep_params = AttnPrepParams {
            n_dist: (pos + 1).min(REL_EXTENT) as u32,
            capacity: kv_slot.capacity as u32,
            slot_pos: slot_pos as u32,
            has_dyn: u32::from(has_dyn),
            tau: if is_swa { 1.0 } else { tau },
            inv_sqrt_scale: if has_dyn {
                9.0f32.sqrt().recip()
            } else {
                5.0f32.sqrt().recip()
            },
            is_swa: u32::from(kv_slot.is_swa),
            global_idx: kv_slot.global_idx as u32,
        };
        if kv_slot.is_turbo {
            batch.set_pipeline(&self.pipes.attn_prep_turbo);
        } else {
            batch.set_pipeline(&self.pipes.attn_prep);
        }
        batch.set_bytes(0, &prep_params);
        batch.set_buffer(1, &self.scratch.q, 0);
        batch.set_buffer(2, &self.weights, layer.attn_q_clip);
        batch.set_buffer(3, &self.scratch.r, 0);
        batch.set_buffer(4, &self.weights, layer.attn_rel_clip);
        batch.set_buffer(5, &self.weights, layer.attn_rel_bias);
        batch.set_buffer(6, &self.scratch.rel_table, 0);
        batch.set_buffer(7, &self.scratch.k_raw, 0);
        batch.set_buffer(8, &self.scratch.v_raw, 0);
        batch.set_buffer(9, &self.weights, layer.attn_k_conv);
        batch.set_buffer(10, &self.weights, layer.attn_v_conv);
        batch.set_buffer(11, &self.scratch.k_dyn, 0);
        batch.set_buffer(12, &self.scratch.v_dyn, 0);
        batch.set_buffer(13, &self.conv_state, conv_base);
        batch.set_buffer(14, &self.conv_state, conv_base + kv_channels * CONV_TAPS_STORED * 4);
        if kv_slot.is_turbo {
            batch.set_buffer(15, &self.kv_pool.k_buf, 0);
            batch.set_buffer(16, &self.kv_pool.v_buf, 0);
            batch.set_buffer(17, &self.kv_pool.v_scale_buf, 0);
            batch.set_buffer(18, &self.kv_pool.page_table_buf, 0);
        } else if kv_slot.is_swa {
            batch.set_buffer(15, &self.swa_kv_buf, kv_slot.k_offset);
            batch.set_buffer(16, &self.swa_kv_buf, kv_slot.v_offset);
            batch.set_buffer(17, &self.kv_pool.page_table_buf, 0);
        } else {
            batch.set_buffer(15, &self.kv_pool.k_buf, 0);
            batch.set_buffer(16, &self.kv_pool.v_buf, 0);
            batch.set_buffer(17, &self.kv_pool.page_table_buf, 0);
        }
        batch.dispatch((N_HEAD + N_HEAD_KV, 1, 1), (32, 1, 1));

        let active_kv = if kv_slot.is_swa {
            (pos + 1).min(SWA_WINDOW)
        } else {
            pos + 1
        };
        let n_splits = if active_kv < 256 {
            1usize
        } else if kv_slot.is_swa {
            ((active_kv + 255) / 256).min(4)
        } else {
            ((active_kv + 255) / 256).min(MAX_ATTN_SPLITS)
        };
        let scale = (HEAD_DIM as f32).sqrt().recip();
        if n_splits == 1 {
            let attn_params = AttnDecodeParams {
                pos: pos as u32,
                capacity: kv_slot.capacity as u32,
                is_swa: u32::from(kv_slot.is_swa),
                scale,
                global_idx: kv_slot.global_idx as u32,
            };
            if kv_slot.is_turbo {
                batch.set_pipeline(&self.pipes.attn_decode_turbo);
                batch.set_bytes(0, &attn_params);
                batch.set_buffer(1, &self.scratch.q, 0);
                batch.set_buffer(2, &self.kv_pool.k_buf, 0);
                batch.set_buffer(3, &self.kv_pool.v_buf, 0);
                batch.set_buffer(4, &self.kv_pool.v_scale_buf, 0);
                batch.set_buffer(5, &self.scratch.rel_table, 0);
                batch.set_buffer(6, &self.scratch.s, 0);
                batch.set_buffer(7, &self.scratch.g, 0);
                batch.set_buffer(8, &self.scratch.attn_out, 0);
                batch.set_buffer(9, &self.kv_pool.page_table_buf, 0);
            } else {
                batch.set_pipeline(&self.pipes.attn_decode);
                batch.set_bytes(0, &attn_params);
                batch.set_buffer(1, &self.scratch.q, 0);
                if kv_slot.is_swa {
                    batch.set_buffer(2, &self.swa_kv_buf, kv_slot.k_offset);
                    batch.set_buffer(3, &self.swa_kv_buf, kv_slot.v_offset);
                } else {
                    batch.set_buffer(2, &self.kv_pool.k_buf, 0);
                    batch.set_buffer(3, &self.kv_pool.v_buf, 0);
                }
                batch.set_buffer(4, &self.scratch.rel_table, 0);
                batch.set_buffer(5, &self.scratch.s, 0);
                batch.set_buffer(6, &self.scratch.g, 0);
                batch.set_buffer(7, &self.scratch.attn_out, 0);
                batch.set_buffer(8, &self.kv_pool.page_table_buf, 0);
            }
            batch.dispatch((N_HEAD, 1, 1), (128, 1, 1));
        } else {
            let sp_params = AttnSplitParams {
                pos: pos as u32,
                capacity: kv_slot.capacity as u32,
                is_swa: u32::from(kv_slot.is_swa),
                n_splits: n_splits as u32,
                scale,
                global_idx: kv_slot.global_idx as u32,
            };
            if kv_slot.is_turbo {
                batch.set_pipeline(&self.pipes.attn_split_turbo);
                batch.set_bytes(0, &sp_params);
                batch.set_buffer(1, &self.scratch.q, 0);
                batch.set_buffer(2, &self.kv_pool.k_buf, 0);
                batch.set_buffer(3, &self.kv_pool.v_buf, 0);
                batch.set_buffer(4, &self.kv_pool.v_scale_buf, 0);
                batch.set_buffer(5, &self.scratch.rel_table, 0);
                batch.set_buffer(6, &self.scratch.s, 0);
                batch.set_buffer(7, &self.scratch.attn_split_m, 0);
                batch.set_buffer(8, &self.scratch.attn_split_l, 0);
                batch.set_buffer(9, &self.scratch.attn_split_acc, 0);
                batch.set_buffer(10, &self.kv_pool.page_table_buf, 0);
            } else {
                batch.set_pipeline(&self.pipes.attn_split_f16);
                batch.set_bytes(0, &sp_params);
                batch.set_buffer(1, &self.scratch.q, 0);
                if kv_slot.is_swa {
                    batch.set_buffer(2, &self.swa_kv_buf, kv_slot.k_offset);
                    batch.set_buffer(3, &self.swa_kv_buf, kv_slot.v_offset);
                } else {
                    batch.set_buffer(2, &self.kv_pool.k_buf, 0);
                    batch.set_buffer(3, &self.kv_pool.v_buf, 0);
                }
                batch.set_buffer(4, &self.scratch.rel_table, 0);
                batch.set_buffer(5, &self.scratch.s, 0);
                batch.set_buffer(6, &self.scratch.attn_split_m, 0);
                batch.set_buffer(7, &self.scratch.attn_split_l, 0);
                batch.set_buffer(8, &self.scratch.attn_split_acc, 0);
                batch.set_buffer(9, &self.kv_pool.page_table_buf, 0);
            }
            batch.dispatch((N_HEAD, n_splits, 1), (128, 1, 1));

            let merge_params = AttnMergeParams {
                n_splits: n_splits as u32,
                apply_inv_wht: u32::from(kv_slot.is_turbo),
            };
            batch.set_pipeline(&self.pipes.attn_split_merge);
            batch.set_bytes(0, &merge_params);
            batch.set_buffer(1, &self.scratch.attn_split_m, 0);
            batch.set_buffer(2, &self.scratch.attn_split_l, 0);
            batch.set_buffer(3, &self.scratch.attn_split_acc, 0);
            batch.set_buffer(4, &self.scratch.g, 0);
            batch.set_buffer(5, &self.scratch.attn_out, 0);
            batch.dispatch((N_HEAD, 1, 1), (32, 1, 1));
        }

        let wo_params = GemvParams {
            k: (N_HEAD * HEAD_DIM) as u32,
            n: N_EMBD as u32,
        };
        batch.set_pipeline(&self.pipes.gemv_q8_0);
        batch.set_bytes(0, &wo_params);
        batch.set_buffer(1, &self.weights, layer.wo);
        batch.set_buffer(2, &self.scratch.attn_out, 0);
        batch.set_buffer(3, &self.scratch.wo_out, 0);
        batch.dispatch(((N_EMBD + 15) / 16, 1, 1), (64, 1, 1));

        let push_block = ip % 6 == 0;
        let post_params = PostAttnMixParams {
            d: N_EMBD as u32,
            n_blocks_before: *n_blocks as u32,
            push_block: u32::from(push_block),
            apply_ffn_norm: u32::from(!has_messages),
            inv_sqrt_scale: 5.0f32.sqrt().recip(),
        };
        batch.set_pipeline(&self.pipes.post_attn_conv_stage1);
        batch.set_bytes(0, &post_params);
        batch.set_buffer(1, &self.scratch.cur, 0);
        batch.set_buffer(2, &self.scratch.wo_out, 0);
        batch.set_buffer(3, &self.weights, layer.attn_post_conv);
        batch.set_buffer(4, &self.conv_state, conv_base + 2 * kv_channels * CONV_TAPS_STORED * 4);
        batch.set_buffer(5, &self.scratch.blocks, 0);
        batch.set_buffer(6, &self.scratch.ffn_inp, 0);
        batch.set_buffer(7, &self.weights, layer.ffn_res_query);
        batch.set_buffer(8, &self.scratch.mix_partials, 0);
        batch.dispatch((18, 1, 1), (32, 1, 1));

        if push_block {
            *n_blocks += 1;
        }

        let ffn_out_buf = if has_messages {
            &self.scratch.mixed
        } else {
            &self.scratch.ffn_normed
        };
        let ffn_mix_params = BlockMixNormParams {
            d: N_EMBD as u32,
            n_blocks: *n_blocks as u32,
            n_queries: 1,
            norm_mode: u32::from(!has_messages),
        };
        batch.set_pipeline(&self.pipes.block_mix_stage2);
        batch.set_bytes(0, &ffn_mix_params);
        batch.set_buffer(1, &self.scratch.blocks, 0);
        batch.set_buffer(2, &self.scratch.ffn_inp, 0);
        batch.set_buffer(3, &self.scratch.mix_partials, 0);
        batch.set_buffer(4, ffn_out_buf, 0);
        batch.set_buffer(5, &self.scratch.out_sq_partials, 0);
        batch.dispatch((18, 1, 1), (32, 1, 1));
        if !has_messages {
            batch.set_pipeline(&self.pipes.rms_norm_finish);
            batch.set_bytes(0, &ffn_mix_params);
            batch.set_buffer(1, &self.scratch.out_sq_partials, 0);
            batch.set_buffer(2, &self.weights, layer.ffn_norm);
            batch.set_buffer(3, &self.weights, layer.ffn_norm);
            batch.set_buffer(4, &self.weights, layer.ffn_norm);
            batch.set_buffer(5, ffn_out_buf, 0);
            batch.dispatch((18, 1, 1), (32, 1, 1));
        }

        if has_messages {
            let loop_layer = &self.loop_layers[ip - 6];
            self.encode_control_ffn(batch, &loop_layer.ctrls[3]);
            self.encode_rms_norm_ctrl_finish(
                batch,
                &self.scratch.out_sq_partials,
                layer.ffn_norm,
                layer.ffn_norm,
                layer.ffn_norm,
                &self.scratch.ffn_normed,
                1,
                1,
                true,
            );
        }

        let router_params = GemvParams {
            k: N_EMBD as u32,
            n: N_EXPERT as u32,
        };
        batch.set_pipeline(&self.pipes.gemv_f32_router);
        batch.set_bytes(0, &router_params);
        batch.set_buffer(1, &self.weights, layer.ffn_gate_inp);
        batch.set_buffer(2, &self.scratch.ffn_normed, 0);
        batch.set_buffer(3, &self.scratch.router_logits, 0);
        batch.dispatch((N_EXPERT / 2, 1, 1), (64, 1, 1));

        let n_exp_u32 = N_EXPERT as u32;
        let w_scale = 8.0f32;
        batch.set_pipeline(&self.pipes.moe_topk8);
        batch.set_bytes(0, &n_exp_u32);
        batch.set_bytes(1, &w_scale);
        batch.set_buffer(2, &self.scratch.router_logits, 0);
        batch.set_buffer(3, &self.weights, layer.exp_probs_b);
        batch.set_buffer(4, &self.scratch.expert_ids, 0);
        batch.set_buffer(5, &self.scratch.expert_weights, 0);
        batch.dispatch((1, 1, 1), (32, 1, 1));
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_layer_moe(
        &self,
        batch: &CommandBatch,
        il: usize,
        ip: usize,
        moe_weights: &MetalBuffer,
        gu_off: usize,
        gu_stride: usize,
        dn_off: usize,
        dn_stride: usize,
        ids_buf: &MetalBuffer,
    ) {
        let layer = &self.layers[ip];
        let conv_base = il * CONV_SLOT_BYTES;
        let kv_channels = N_HEAD_KV * HEAD_DIM;

        let gu_params = MoeParams {
            k: N_EMBD as u32,
            n: N_FF_EXP as u32,
            expert_stride_bytes: gu_stride as u32,
        };
        batch.set_pipeline(&self.pipes.moe_iq2_situ);
        batch.set_bytes(0, &gu_params);
        batch.set_buffer(1, moe_weights, gu_off);
        batch.set_buffer(2, ids_buf, 0);
        batch.set_buffer(3, &self.scratch.ffn_normed, 0);
        batch.set_buffer(4, &self.scratch.moe_hidden, 0);
        batch.dispatch((N_FF_EXP / 32, 8, 1), (128, 1, 1));

        let dn_params = MoeParams {
            k: N_FF_EXP as u32,
            n: N_EMBD as u32,
            expert_stride_bytes: dn_stride as u32,
        };
        batch.set_pipeline(if layer.ffn_down_is_iq4 {
            &self.pipes.moe_iq4_down
        } else {
            &self.pipes.moe_q2_down
        });
        batch.set_bytes(0, &dn_params);
        batch.set_buffer(1, moe_weights, dn_off);
        batch.set_buffer(2, ids_buf, 0);
        batch.set_buffer(3, &self.scratch.moe_hidden, 0);
        batch.set_buffer(4, &self.scratch.moe_partial, 0);
        batch.dispatch((N_EMBD / 16, 8, 1), (64, 1, 1));

        let n_embd_u32 = N_EMBD as u32;
        let inv_sqrt5 = 5.0f32.sqrt().recip();
        batch.set_pipeline(&self.pipes.moe_reduce_conv4_add);
        batch.set_bytes(0, &n_embd_u32);
        batch.set_bytes(1, &inv_sqrt5);
        batch.set_buffer(2, &self.scratch.moe_partial, 0);
        batch.set_buffer(3, &self.scratch.expert_weights, 0);
        batch.set_buffer(4, &self.weights, layer.ffn_post_conv);
        batch.set_buffer(
            5,
            &self.conv_state,
            conv_base + (2 * kv_channels + N_EMBD) * CONV_TAPS_STORED * 4,
        );
        batch.set_buffer(6, &self.scratch.ffn_inp, 0);
        batch.set_buffer(7, &self.scratch.cur, 0);
        batch.dispatch(((N_EMBD + 63) / 64, 1, 1), (64, 1, 1));
    }

    fn encode_rms_norm(
        &self,
        batch: &CommandBatch,
        src: &MetalBuffer,
        src_off: usize,
        weight_off: usize,
        dst: &MetalBuffer,
        dst_off: usize,
        d: usize,
        n_rows: usize,
    ) {
        let params = RmsNormParams {
            d: d as u32,
            n_rows: n_rows as u32,
            eps: RMS_EPS,
            has_weight: 1,
        };
        batch.set_pipeline(&self.pipes.rms_norm);
        batch.set_bytes(0, &params);
        batch.set_buffer(1, src, src_off);
        batch.set_buffer(2, &self.weights, weight_off);
        batch.set_buffer(3, dst, dst_off);
        batch.dispatch((n_rows, 1, 1), (128, 1, 1));
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_block_mix_norm(
        &self,
        batch: &CommandBatch,
        blocks: &MetalBuffer,
        cur: &MetalBuffer,
        query_off: usize,
        out: &MetalBuffer,
        n_blocks: usize,
        n_queries: usize,
        norm_mode: u32,
        w0: usize,
        w1: usize,
        w2: usize,
    ) {
        let params = BlockMixNormParams {
            d: N_EMBD as u32,
            n_blocks: n_blocks as u32,
            n_queries: n_queries as u32,
            norm_mode,
        };
        batch.set_pipeline(&self.pipes.block_mix_stage1);
        batch.set_bytes(0, &params);
        batch.set_buffer(1, blocks, 0);
        batch.set_buffer(2, cur, 0);
        batch.set_buffer(3, &self.weights, query_off);
        batch.set_buffer(4, &self.scratch.mix_partials, 0);
        batch.dispatch((18, 1, 1), (32, 1, 1));

        batch.set_pipeline(&self.pipes.block_mix_stage2);
        batch.set_bytes(0, &params);
        batch.set_buffer(1, blocks, 0);
        batch.set_buffer(2, cur, 0);
        batch.set_buffer(3, &self.scratch.mix_partials, 0);
        batch.set_buffer(4, out, 0);
        batch.set_buffer(5, &self.scratch.out_sq_partials, 0);
        batch.dispatch((18, 1, 1), (32, 1, 1));

        if norm_mode != 0 {
            batch.set_pipeline(&self.pipes.rms_norm_finish);
            batch.set_bytes(0, &params);
            batch.set_buffer(1, &self.scratch.out_sq_partials, 0);
            batch.set_buffer(2, &self.weights, w0);
            batch.set_buffer(3, &self.weights, w1);
            batch.set_buffer(4, &self.weights, w2);
            batch.set_buffer(5, out, 0);
            batch.dispatch((18, 1, 1), (32, 1, 1));
        }
    }

    fn encode_control_qkv(&self, batch: &CommandBatch, is_swa: bool, loop_layer: &LoopLayerOffsets) {
        let prep = CtrlPrepParams {
            d: N_EMBD as u32,
            is_swa: u32::from(is_swa),
            batch: 3,
        };
        batch.set_pipeline(&self.pipes.ctrl_concat_batched);
        batch.set_bytes(0, &prep);
        batch.set_buffer(1, &self.scratch.mixed, 0);
        batch.set_buffer(2, &self.scratch.messages, 0);
        batch.set_buffer(3, &self.scratch.ctrl_concat, 0);
        batch.dispatch((2, 3, 1), (128, 1, 1));

        let down = CtrlDownParams {
            k: (2 * N_EMBD) as u32,
            n: 64,
        };
        batch.set_pipeline(&self.pipes.ctrl_down_batched);
        batch.set_bytes(0, &down);
        batch.set_buffer(1, &self.weights, loop_layer.ctrls[0].down);
        batch.set_buffer(2, &self.weights, loop_layer.ctrls[1].down);
        batch.set_buffer(3, &self.weights, loop_layer.ctrls[2].down);
        batch.set_buffer(4, &self.scratch.ctrl_concat, 0);
        batch.set_buffer(5, &self.scratch.ctrl_gate, 0);
        batch.dispatch((32, 3, 1), (64, 1, 1));

        let apply = CtrlApplyParams {
            k: 64,
            n: N_EMBD as u32,
            is_swa: u32::from(is_swa),
        };
        batch.set_pipeline(&self.pipes.ctrl_apply_batched);
        batch.set_bytes(0, &apply);
        batch.set_buffer(1, &self.weights, loop_layer.ctrls[0].gain);
        batch.set_buffer(2, &self.weights, loop_layer.ctrls[1].gain);
        batch.set_buffer(3, &self.weights, loop_layer.ctrls[2].gain);
        batch.set_buffer(4, &self.weights, loop_layer.ctrls[0].forget);
        batch.set_buffer(5, &self.weights, loop_layer.ctrls[1].forget);
        batch.set_buffer(6, &self.weights, loop_layer.ctrls[2].forget);
        batch.set_buffer(7, &self.scratch.ctrl_gate, 0);
        batch.set_buffer(8, &self.scratch.mixed, 0);
        batch.set_buffer(9, &self.scratch.messages, 0);
        batch.set_buffer(10, &self.scratch.attn_normed, 0);
        batch.set_buffer(11, &self.scratch.out_sq_partials, 0);
        batch.dispatch(((N_EMBD + 7) / 8, 3, 1), (32, 1, 1));
    }

    fn encode_control_ffn(&self, batch: &CommandBatch, ctrl: &LoopCtrlOffsets) {
        let prep = CtrlPrepParams {
            d: N_EMBD as u32,
            is_swa: 0,
            batch: 1,
        };
        batch.set_pipeline(&self.pipes.ctrl_concat_batched);
        batch.set_bytes(0, &prep);
        batch.set_buffer(1, &self.scratch.mixed, 0);
        batch.set_buffer(2, &self.scratch.messages, 3 * N_EMBD * 4);
        batch.set_buffer(3, &self.scratch.ctrl_concat, 0);
        batch.dispatch((2, 1, 1), (128, 1, 1));

        let down = CtrlDownParams {
            k: (2 * N_EMBD) as u32,
            n: 64,
        };
        batch.set_pipeline(&self.pipes.ctrl_down_batched);
        batch.set_bytes(0, &down);
        batch.set_buffer(1, &self.weights, ctrl.down);
        batch.set_buffer(2, &self.weights, ctrl.down);
        batch.set_buffer(3, &self.weights, ctrl.down);
        batch.set_buffer(4, &self.scratch.ctrl_concat, 0);
        batch.set_buffer(5, &self.scratch.ctrl_gate, 0);
        batch.dispatch((32, 1, 1), (64, 1, 1));

        let apply = CtrlApplyParams {
            k: 64,
            n: N_EMBD as u32,
            is_swa: 0,
        };
        batch.set_pipeline(&self.pipes.ctrl_apply_batched);
        batch.set_bytes(0, &apply);
        batch.set_buffer(1, &self.weights, ctrl.gain);
        batch.set_buffer(2, &self.weights, ctrl.gain);
        batch.set_buffer(3, &self.weights, ctrl.gain);
        batch.set_buffer(4, &self.weights, ctrl.forget);
        batch.set_buffer(5, &self.weights, ctrl.forget);
        batch.set_buffer(6, &self.weights, ctrl.forget);
        batch.set_buffer(7, &self.scratch.ctrl_gate, 0);
        batch.set_buffer(8, &self.scratch.mixed, 0);
        batch.set_buffer(9, &self.scratch.messages, 3 * N_EMBD * 4);
        batch.set_buffer(10, &self.scratch.ffn_normed, 0);
        batch.set_buffer(11, &self.scratch.out_sq_partials, 0);
        batch.dispatch(((N_EMBD + 7) / 8, 1, 1), (32, 1, 1));
    }

    fn encode_vec_copy(
        &self,
        batch: &CommandBatch,
        src: &MetalBuffer,
        src_off: usize,
        dst: &MetalBuffer,
        dst_off: usize,
        n: usize,
    ) {
        let n4 = (n / 4) as u32;
        batch.set_pipeline(&self.pipes.vec_copy);
        batch.set_bytes(0, &n4);
        batch.set_buffer(1, src, src_off);
        batch.set_buffer(2, dst, dst_off);
        batch.dispatch((((n / 4) + 63) / 64, 1, 1), (64, 1, 1));
    }
}
