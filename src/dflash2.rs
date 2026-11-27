use std::collections::{BTreeMap, BinaryHeap, HashMap};
use std::cmp::Ordering;
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::thread;

use memmap2::Mmap;

use crate::dspark::SpecDecodeStats;
use crate::grammar::ToolCallGrammar;
use crate::json::JsonValue;
use crate::metal::{CommandBatch, ComputePipeline, MetalBuffer};
use crate::model::{
    HEAD_DIM, InklingModel, LOGIT_SOFTCAP, MAX_VERIFY_TOKENS, N_EMBD, N_HEAD_KV, PREFILL_CHUNK,
    RMS_EPS, TreeRow, VOCAB_UNPADDED,
};
use crate::pld::{LookupAcceptance, LookupAgreement, LookupIndex};
use crate::sampler::Sampler;
use crate::vocab::Vocab;

const DFLASH2_SHADER_SRC: &str = include_str!("../shaders/dflash2.metal");

const DFLASH2_LAYERS: usize = 5;
const DFLASH2_BLOCK: usize = 8;
const DFLASH2_MAX_DRAFT: usize = 7;
const DFLASH2_INTER: usize = 6912;
const DFLASH2_N_HEAD: usize = 32;
const DFLASH2_SWA_WINDOW: usize = 2048;
const DFLASH2_ROPE_THETA: f32 = 10_000.0;
const DFLASH2_MASK_TOKEN_ID: u32 = 200_056;
const DFLASH2_CONV_PROJ_DIM: usize = 576;
const DFLASH2_SEL_TOP_K: usize = 16;
const DFLASH2_SEL_RANK: usize = 256;
const DFLASH2_TREE_CHILDREN: usize = 4;
const DFLASH2_TOPK_CHUNKS: usize = (VOCAB_UNPADDED + 511) / 512;
const VERIFY_BUDGET_PARAMS: usize = 1 + DFLASH2_MAX_DRAFT;
const VERIFY_BUDGET_MAX_LABELS: usize = 4096;
const VERIFY_BUDGET_REFIT_CYCLES: u64 = 24;
const VERIFY_BUDGET_SLOPE_PREC: f64 = 20.0;
const VERIFY_BUDGET_INTERCEPT_PREC: f64 = 2.0;
const TREE_BRANCH_OVERHEAD_MS: f64 = 1.8;
const DFLASH2_VOCAB_LEADING: usize = 163_840;
const DFLASH2_VOCAB_TRAILING: usize = 199_984;
const DFLASH2_VOCAB_RECENT_WINDOW: usize = 64;
const DFLASH2_CACHE_MAGIC: &[u8; 8] = b"LLDF2A4\0";
const DFLASH2_CACHE_VERSION: u32 = 1;

#[derive(Clone, Copy)]
struct DraftVocabRange {
    leading: usize,
    trailing: usize,
}

impl DraftVocabRange {
    const FULL: Self = Self {
        leading: VOCAB_UNPADDED,
        trailing: VOCAB_UNPADDED,
    };

    const SUBSET: Self = Self {
        leading: DFLASH2_VOCAB_LEADING,
        trailing: DFLASH2_VOCAB_TRAILING,
    };

    #[inline]
    fn n_cols(self) -> usize {
        self.leading + (VOCAB_UNPADDED - self.trailing)
    }

    #[inline]
    fn contains(self, tok: u32) -> bool {
        let t = tok as usize;
        t < self.leading || t >= self.trailing
    }

    fn select(recent: &[u32], anchor_tok: u32) -> Self {
        if !Self::SUBSET.contains(anchor_tok) {
            return Self::FULL;
        }
        let start = recent.len().saturating_sub(DFLASH2_VOCAB_RECENT_WINDOW);
        if recent[start..].iter().all(|&tok| Self::SUBSET.contains(tok)) {
            Self::SUBSET
        } else {
            Self::FULL
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GemmQ6SubsetParams {
    m: u32,
    n_cols: u32,
    k: u32,
    leading: u32,
    trailing: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Dflash2ConcatParams {
    d4: u32,
    m: u32,
    tap_stride: u32,
    use_path: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Dflash2CtxKvParams {
    pos0: u32,
    m: u32,
    capacity: u32,
    eps: f32,
    rope_theta: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Dflash2GemmParams {
    m: u32,
    n: u32,
    k: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Dflash2ConvParams {
    d: u32,
    block_size: u32,
    side: u32,
    add_res: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Dflash2QkRopeParams {
    pos0: u32,
    eps: f32,
    rope_theta: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Dflash2AttnParams {
    pos0: u32,
    capacity: u32,
    scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Dflash2TopkStage1Params {
    n_cols: u32,
    n_chunks: u32,
    leading: u32,
    trailing: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Dflash2TopkStage2Params {
    n_cand: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Dflash2SelectorParams {
    k_draft: u32,
    anchor_tok: u32,
    cap: f32,
    temperature: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Dflash2LatticeParams {
    k_draft: u32,
    anchor_tok: u32,
    cap: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct RmsNormParams {
    d: u32,
    n_rows: u32,
    eps: f32,
    has_weight: u32,
}

struct Dflash2LayerOffsets {
    input_norm: usize,
    post_attn_norm: usize,
    attn_conv_base: usize,
    attn_conv_proj: usize,
    wq: usize,
    wk: usize,
    wv: usize,
    wo: usize,
    q_norm: usize,
    k_norm: usize,
    mlp_conv_base: usize,
    mlp_conv_proj: usize,
    gate_proj: usize,
    up_proj: usize,
    down_proj: usize,
}

struct Dflash2KvSlot {
    capacity: usize,
    k_offset: usize,
    v_offset: usize,
}

struct Dflash2Pipelines {
    concat_taps: ComputePipeline,
    ctx_kv_store: ComputePipeline,
    build_block_input: ComputePipeline,
    gemm_af4_small: ComputePipeline,
    gemm_af4_tiled: ComputePipeline,
    qkv_af4_m8: ComputePipeline,
    swiglu_af4_m8: ComputePipeline,
    grouped_conv: ComputePipeline,
    qk_norm_rope: ComputePipeline,
    block_attn: ComputePipeline,
    topk16_stage1: ComputePipeline,
    topk16_stage2: ComputePipeline,
    selector_walk: ComputePipeline,
    selector_lattice: ComputePipeline,
}

#[derive(Clone, Copy)]
struct BudgetLabel {
    position: usize,
    feature: f32,
    accepted: bool,
    cap: f32,
}

struct VerifyBudget {
    slope: f32,
    intercepts: [f32; DFLASH2_MAX_DRAFT],
    labels: Vec<BudgetLabel>,
    next: usize,
    cycles: u64,
}

impl VerifyBudget {
    const PRIOR_SLOPE: f32 = 0.90;
    const PRIOR_INTERCEPTS: [f32; DFLASH2_MAX_DRAFT] = [-0.05, -0.20, -0.35, -0.45, -0.50, -0.55, -0.60];

    fn new() -> Self {
        Self {
            slope: Self::PRIOR_SLOPE,
            intercepts: Self::PRIOR_INTERCEPTS,
            labels: Vec::new(),
            next: 0,
            cycles: 0,
        }
    }

    #[inline]
    fn logit(p: f64) -> f64 {
        let c = p.clamp(1.0e-6, 1.0 - 1.0e-6);
        (c / (1.0 - c)).ln()
    }

    #[inline]
    fn estimate(&self, q: f32, pos: usize) -> f32 {
        let z = (self.slope as f64) * Self::logit(q as f64) + (self.intercepts[pos] as f64);
        (1.0 / (1.0 + (-z).exp())) as f32
    }

    fn observe_tree(&mut self, tree: &BuiltTree, selections: &[u32]) {
        let mut place = vec![usize::MAX; tree.rows.len()];
        place[0] = 0;
        for row in 1..tree.rows.len() {
            let parent = tree.rows[row].parent as usize;
            let at = place[parent];
            if at == usize::MAX || at >= selections.len() {
                continue;
            }
            let accepted = tree.tokens[row] == selections[at];
            if accepted {
                place[row] = at + 1;
            }
            let q = tree.q[row];
            let cap = tree.cap[row];
            if at < DFLASH2_MAX_DRAFT && (0.0..=1.0).contains(&q) && (0.0..=1.0).contains(&cap) {
                let lbl = BudgetLabel {
                    position: at,
                    feature: Self::logit(q as f64) as f32,
                    accepted,
                    cap,
                };
                if self.labels.len() < VERIFY_BUDGET_MAX_LABELS {
                    self.labels.push(lbl);
                } else {
                    self.labels[self.next] = lbl;
                    self.next = (self.next + 1) % VERIFY_BUDGET_MAX_LABELS;
                }
            }
        }
        self.cycles += 1;
        if (self.cycles == 6
            || self.cycles == 14
            || self.cycles % VERIFY_BUDGET_REFIT_CYCLES == 0)
            && !self.labels.is_empty()
        {
            self.refit();
        }
    }

    fn prior_prec(idx: usize) -> f64 {
        if idx == 0 {
            VERIFY_BUDGET_SLOPE_PREC
        } else {
            VERIFY_BUDGET_INTERCEPT_PREC
        }
    }

    fn objective(labels: &[BudgetLabel], theta: &[f64; VERIFY_BUDGET_PARAMS], prior: &[f64; VERIFY_BUDGET_PARAMS]) -> f64 {
        let mut val = 0.0;
        for lbl in labels {
            let z = theta[0] * (lbl.feature as f64) + theta[1 + lbl.position];
            if lbl.cap < 1.0 && z > Self::logit(lbl.cap as f64) {
                let c = (lbl.cap as f64).clamp(1.0e-6, 1.0 - 1.0e-6);
                val -= if lbl.accepted { c.ln() } else { (-c).ln_1p() };
                continue;
            }
            let margin = if lbl.accepted { z } else { -z };
            val += if margin > 0.0 {
                (-margin).exp().ln_1p()
            } else {
                -margin + margin.exp().ln_1p()
            };
        }
        for i in 0..VERIFY_BUDGET_PARAMS {
            let d = theta[i] - prior[i];
            val += 0.5 * Self::prior_prec(i) * d * d;
        }
        val
    }

    fn solve_linear(
        mut h: [[f64; VERIFY_BUDGET_PARAMS]; VERIFY_BUDGET_PARAMS],
        mut g: [f64; VERIFY_BUDGET_PARAMS],
    ) -> [f64; VERIFY_BUDGET_PARAMS] {
        for col in 0..VERIFY_BUDGET_PARAMS {
            let mut piv = col;
            for r in (col + 1)..VERIFY_BUDGET_PARAMS {
                if h[r][col].abs() > h[piv][col].abs() {
                    piv = r;
                }
            }
            h.swap(col, piv);
            g.swap(col, piv);
            let diag = h[col][col];
            if diag.abs() < 1.0e-15 {
                continue;
            }
            for r in (col + 1)..VERIFY_BUDGET_PARAMS {
                let f = h[r][col] / diag;
                for k in col..VERIFY_BUDGET_PARAMS {
                    h[r][k] -= f * h[col][k];
                }
                g[r] -= f * g[col];
            }
        }
        let mut x = [0.0f64; VERIFY_BUDGET_PARAMS];
        for r in (0..VERIFY_BUDGET_PARAMS).rev() {
            let mut sum = g[r];
            for k in (r + 1)..VERIFY_BUDGET_PARAMS {
                sum -= h[r][k] * x[k];
            }
            x[r] = if h[r][r].abs() > 1.0e-15 { sum / h[r][r] } else { 0.0 };
        }
        x
    }

    fn refit(&mut self) {
        let mut prior = [0.0f64; VERIFY_BUDGET_PARAMS];
        prior[0] = Self::PRIOR_SLOPE as f64;
        for i in 0..DFLASH2_MAX_DRAFT {
            prior[1 + i] = Self::PRIOR_INTERCEPTS[i] as f64;
        }
        let mut theta = [0.0f64; VERIFY_BUDGET_PARAMS];
        theta[0] = self.slope as f64;
        for i in 0..DFLASH2_MAX_DRAFT {
            theta[1 + i] = self.intercepts[i] as f64;
        }
        let mut cur = Self::objective(&self.labels, &theta, &prior);
        for _ in 0..16 {
            let mut grad = [0.0f64; VERIFY_BUDGET_PARAMS];
            let mut hess = [[0.0f64; VERIFY_BUDGET_PARAMS]; VERIFY_BUDGET_PARAMS];
            for lbl in &self.labels {
                let b = 1 + lbl.position;
                let f = lbl.feature as f64;
                let z = theta[0] * f + theta[b];
                if lbl.cap < 1.0 && z > Self::logit(lbl.cap as f64) {
                    continue;
                }
                let p = 1.0 / (1.0 + (-z).exp());
                let res = p - if lbl.accepted { 1.0 } else { 0.0 };
                let w = p * (1.0 - p);
                grad[0] += res * f;
                grad[b] += res;
                hess[0][0] += w * f * f;
                hess[0][b] += w * f;
                hess[b][0] += w * f;
                hess[b][b] += w;
            }
            for i in 0..VERIFY_BUDGET_PARAMS {
                grad[i] += Self::prior_prec(i) * (theta[i] - prior[i]);
                hess[i][i] += Self::prior_prec(i);
            }
            let step = Self::solve_linear(hess, grad);
            let mut scale = 1.0;
            let mut next = theta;
            let mut next_val = cur;
            let mut moved = false;
            for _ in 0..30 {
                for i in 0..VERIFY_BUDGET_PARAMS {
                    next[i] = theta[i] - scale * step[i];
                }
                next_val = Self::objective(&self.labels, &next, &prior);
                if next_val <= cur {
                    moved = true;
                    break;
                }
                scale *= 0.5;
            }
            if !moved {
                break;
            }
            let mut max_delta = 0.0f64;
            for i in 0..VERIFY_BUDGET_PARAMS {
                max_delta = max_delta.max((next[i] - theta[i]).abs());
            }
            theta = next;
            cur = next_val;
            if max_delta < 1.0e-9 {
                break;
            }
        }
        self.slope = theta[0] as f32;
        for i in 0..DFLASH2_MAX_DRAFT {
            self.intercepts[i] = theta[1 + i] as f32;
        }
    }
}

struct StepCosts {
    draft_ms: f64,
    verify_base_ms: [f64; MAX_VERIFY_TOKENS + 1],
    ctx_ms_per_1k: f64,
    passes_times_excess: f64,
    passes_sq: f64,
}

impl StepCosts {
    const INITIAL_VERIFY_MS: [f64; MAX_VERIFY_TOKENS + 1] = [
        0.0, 18.8, 32.0, 36.7, 41.4, 49.5, 56.5, 60.5, 64.4, 72.2, 78.0, 83.7, 89.4, 94.7, 100.0,
        105.2, 110.5,
    ];

    fn new() -> Self {
        Self {
            draft_ms: 8.2,
            verify_base_ms: Self::INITIAL_VERIFY_MS,
            ctx_ms_per_1k: 0.15,
            passes_times_excess: 0.0,
            passes_sq: 0.0,
        }
    }

    #[inline]
    fn passes(m: usize) -> f64 {
        ((m + 7) / 8) as f64
    }

    #[inline]
    fn verify_ms(&self, m: usize, pos: usize) -> f64 {
        let base = self.verify_base_ms[m.clamp(1, MAX_VERIFY_TOKENS)];
        base + self.ctx_ms_per_1k * Self::passes(m) * ((pos as f64) / 1000.0)
    }

    fn observe_draft(&mut self, gpu_s: f64) {
        let ms = gpu_s * 1e3;
        if ms.is_finite() && ms > 0.5 && ms < 100.0 {
            let clamped = ms.clamp(0.5 * self.draft_ms, 2.0 * self.draft_ms);
            self.draft_ms = 0.75 * self.draft_ms + 0.25 * clamped;
        }
    }

    fn observe_verify(&mut self, m: usize, pos: usize, gpu_s: f64) {
        let ms = gpu_s * 1e3;
        if !ms.is_finite() || ms <= 1.0 || m == 0 || m > MAX_VERIFY_TOKENS {
            return;
        }
        let passes = Self::passes(m) * ((pos as f64) / 1000.0);
        if pos >= 512 {
            let base = self.verify_base_ms[m];
            let capped = ms.min(2.0 * (base + self.ctx_ms_per_1k * passes));
            self.passes_times_excess = 0.95 * self.passes_times_excess + passes * (capped - base);
            self.passes_sq = 0.95 * self.passes_sq + passes * passes;
            if self.passes_sq > 0.0 {
                self.ctx_ms_per_1k = (self.passes_times_excess / self.passes_sq).max(0.0);
            }
        } else {
            let cur = self.verify_base_ms[m];
            let adj = (ms - self.ctx_ms_per_1k * passes).clamp(0.5 * cur, 2.0 * cur);
            self.verify_base_ms[m] = 0.75 * cur + 0.25 * adj;
        }
    }

    fn choose_tree_rows(&self, tree: &BuiltTree, step_overhead_ms: f64, pos: usize) -> usize {
        let max_m = tree.estimate.len().min(MAX_VERIFY_TOKENS);
        if max_m <= 1 {
            return 1;
        }
        let overhead = step_overhead_ms.max(self.draft_ms * 0.5);
        let mut best_m = 1usize;
        let mut expected = 1.0f64;
        let mut best_rate = expected / (overhead + self.verify_ms(1, pos));
        let mut has_branch = false;
        for m in 2..=max_m {
            let row = &tree.rows[m - 1];
            if row.parent as usize != m - 2 {
                has_branch = true;
            }
            expected += (tree.estimate[m - 1] as f64).clamp(0.0, 1.0);
            let tree_pen = if has_branch { TREE_BRANCH_OVERHEAD_MS } else { 0.0 };
            let cost = overhead + self.verify_ms(m, pos) + tree_pen;
            let rate = expected / cost;
            if rate > best_rate {
                best_rate = rate;
                best_m = m;
            }
        }
        best_m
    }
}

struct BuiltTree {
    tokens: Vec<u32>,
    rows: Vec<TreeRow>,
    on_chain: Vec<bool>,
    q: Vec<f32>,
    estimate: Vec<f32>,
    cap: Vec<f32>,
}

#[derive(Clone, Copy)]
struct HeapEntry {
    score: f32,
    order: u32,
    from_chain: bool,
    parent: usize,
    position: usize,
    index: usize,
    q: f32,
    cap: f32,
}

impl PartialEq for HeapEntry {
    fn eq(&self, other: &Self) -> bool {
        self.score.to_bits() == other.score.to_bits() && self.order == other.order
    }
}

impl Eq for HeapEntry {}

impl PartialOrd for HeapEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for HeapEntry {
    fn cmp(&self, other: &Self) -> Ordering {
        self.score
            .total_cmp(&other.score)
            .then_with(|| other.order.cmp(&self.order))
    }
}

#[inline]
fn chain_token_agreement(cand_ids: &[u32], k_draft: usize, depth: usize, token: u32) -> LookupAgreement {
    if depth >= k_draft {
        return LookupAgreement::Unknown;
    }
    let row = &cand_ids[depth * DFLASH2_SEL_TOP_K..(depth + 1) * DFLASH2_SEL_TOP_K];
    if token == row[0] {
        LookupAgreement::Top
    } else if row[1..].contains(&token) {
        LookupAgreement::Candidate
    } else {
        LookupAgreement::Absent
    }
}

#[allow(clippy::too_many_arguments)]
fn build_verify_tree(
    anchor_tok: u32,
    cand_ids: &[u32],
    lattice_probs: &[f32],
    k_draft: usize,
    chain: &[u32],
    match_len: u32,
    lookup_acc: &LookupAcceptance,
    budget: &VerifyBudget,
    max_depth: usize,
    max_rows: usize,
) -> BuiltTree {
    let most = max_rows.min(MAX_VERIFY_TOKENS).min(max_depth + 1).max(1);
    let mut likeliest = [[[0u8; DFLASH2_TREE_CHILDREN]; DFLASH2_SEL_TOP_K]; DFLASH2_MAX_DRAFT];
    for step in 0..k_draft {
        let n_prev = if step == 0 { 1 } else { DFLASH2_SEL_TOP_K };
        for prev in 0..n_prev {
            let q = &lattice_probs[(step * DFLASH2_SEL_TOP_K + prev) * DFLASH2_SEL_TOP_K
                ..(step * DFLASH2_SEL_TOP_K + prev + 1) * DFLASH2_SEL_TOP_K];
            let mut taken = 0u16;
            for child in 0..DFLASH2_TREE_CHILDREN {
                let mut best = DFLASH2_SEL_TOP_K;
                for i in 0..DFLASH2_SEL_TOP_K {
                    if (taken & (1u16 << i)) == 0 && (best == DFLASH2_SEL_TOP_K || q[i] > q[best]) {
                        best = i;
                    }
                }
                taken |= 1u16 << best;
                likeliest[step][prev][child] = best as u8;
            }
        }
    }

    let mut tree = BuiltTree {
        tokens: Vec::with_capacity(most),
        rows: Vec::with_capacity(most),
        on_chain: Vec::with_capacity(most),
        q: Vec::with_capacity(most),
        estimate: Vec::with_capacity(most),
        cap: Vec::with_capacity(most),
    };
    tree.tokens.push(anchor_tok);
    tree.rows.push(TreeRow {
        ancestors: 1,
        parent: u16::MAX,
        depth: 0,
    });
    tree.on_chain.push(true);
    tree.q.push(1.0);
    tree.estimate.push(1.0);
    tree.cap.push(1.0);

    let mut heap: BinaryHeap<HeapEntry> = BinaryHeap::new();
    let mut pushed = 0u32;

    let chain_rate = |depth: usize| -> f32 {
        let agr = chain_token_agreement(cand_ids, k_draft, depth, chain[depth]);
        lookup_acc.rate(false, match_len, depth as u32, agr)
    };

    let expand_draft = |heap: &mut BinaryHeap<HeapEntry>,
                        pushed: &mut u32,
                        parent: usize,
                        position: usize,
                        predecessor: usize,
                        score: f32,
                        chain_tok: Option<u32>,
                        c_rate: f32| {
        let q = &lattice_probs[(position * DFLASH2_SEL_TOP_K + predecessor) * DFLASH2_SEL_TOP_K
            ..(position * DFLASH2_SEL_TOP_K + predecessor + 1) * DFLASH2_SEL_TOP_K];
        let mut bound = score;
        let mut left = (1.0 - c_rate).max(0.0);
        let mut reserved = c_rate;
        for child in 0..DFLASH2_TREE_CHILDREN {
            let drawn = likeliest[position][predecessor][child] as usize;
            let qv = q[drawn];
            if qv <= 0.0 {
                break;
            }
            let joins_chain = chain_tok == Some(cand_ids[position * DFLASH2_SEL_TOP_K + drawn]);
            let cap = if joins_chain { left + reserved } else { left };
            let own = budget.estimate(qv, position).min(cap).max(0.0);
            if joins_chain {
                left = (cap - own.max(reserved)).max(0.0);
                reserved = 0.0;
            } else {
                left = (left - own).max(0.0);
            }
            bound = bound.min(score * own);
            heap.push(HeapEntry {
                score: bound,
                order: *pushed,
                from_chain: false,
                parent,
                position,
                index: drawn,
                q: qv,
                cap,
            });
            *pushed += 1;
        }
    };

    if max_depth > 0 {
        let has_chain = !chain.is_empty();
        let rate0 = if has_chain { chain_rate(0) } else { 0.0 };
        if k_draft > 0 {
            expand_draft(
                &mut heap,
                &mut pushed,
                0,
                0,
                0,
                1.0,
                if has_chain { Some(chain[0]) } else { None },
                rate0,
            );
        }
        if has_chain {
            heap.push(HeapEntry {
                score: rate0,
                order: pushed,
                from_chain: true,
                parent: 0,
                position: 0,
                index: 0,
                q: -1.0,
                cap: 1.0,
            });
            pushed += 1;
        }
    }

    while let Some(entry) = heap.pop() {
        if tree.rows.len() >= most {
            break;
        }
        let token = if entry.from_chain {
            chain[entry.position]
        } else {
            cand_ids[entry.position * DFLASH2_SEL_TOP_K + entry.index]
        };
        let existing = (1..tree.rows.len())
            .find(|&other| tree.rows[other].parent as usize == entry.parent && tree.tokens[other] == token);
        let row = if let Some(r) = existing {
            if !entry.from_chain && tree.q[r] < 0.0 {
                tree.q[r] = entry.q;
                tree.cap[r] = entry.cap;
            }
            r
        } else {
            let r = tree.rows.len();
            tree.tokens.push(token);
            tree.rows.push(TreeRow {
                ancestors: tree.rows[entry.parent].ancestors | (1u32 << r),
                parent: entry.parent as u16,
                depth: (entry.position + 1) as u16,
            });
            tree.on_chain.push(
                tree.on_chain[entry.parent]
                    && entry.position < chain.len()
                    && token == chain[entry.position],
            );
            tree.q.push(if entry.from_chain { -1.0 } else { entry.q });
            tree.estimate.push(entry.score);
            tree.cap.push(if entry.from_chain { 1.0 } else { entry.cap });
            r
        };

        let next_pos = entry.position + 1;
        if next_pos >= max_depth {
            continue;
        }
        let chain_child = tree.on_chain[row] && next_pos < chain.len();
        if !entry.from_chain && next_pos < k_draft {
            expand_draft(
                &mut heap,
                &mut pushed,
                row,
                next_pos,
                entry.index,
                entry.score,
                if chain_child { Some(chain[next_pos]) } else { None },
                if chain_child { chain_rate(next_pos) } else { 0.0 },
            );
        } else if entry.from_chain && next_pos < chain.len() {
            heap.push(HeapEntry {
                score: entry.score * chain_rate(next_pos),
                order: pushed,
                from_chain: true,
                parent: row,
                position: next_pos,
                index: 0,
                q: -1.0,
                cap: 1.0,
            });
            pushed += 1;
        }
    }

    tree
}

struct SafetensorsEntry {
    dtype: String,
    shape: Vec<usize>,
    abs_start: usize,
    abs_end: usize,
}

/// Compact prefix checkpoint of DFlash2's post-`fc` hidden window (`<= 2048` FP16 rows, `<= 9 MiB`).
pub struct Dflash2Snapshot {
    pub pos: usize,
    hidden_f16: Vec<u16>,
}

impl Dflash2Snapshot {
    /// Return host RAM footprint of this compact hidden-window snapshot in bytes.
    pub fn host_bytes(&self) -> usize {
        self.hidden_f16.len() * 2
    }

    /// Serialize this compact FP16 hidden-window snapshot into `out`.
    pub fn encode_bytes(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&(self.pos as u32).to_le_bytes());
        out.extend_from_slice(&(self.hidden_f16.len() as u32).to_le_bytes());
        for &h in &self.hidden_f16 {
            out.extend_from_slice(&h.to_le_bytes());
        }
    }

    /// Deserialize a compact FP16 hidden-window snapshot from `data`.
    pub fn decode_bytes(data: &[u8]) -> Result<Self, String> {
        if data.len() < 8 {
            return Err("truncated DFlash2 snapshot header".to_string());
        }
        let pos = u32::from_le_bytes(data[0..4].try_into().unwrap()) as usize;
        let n_u16 = u32::from_le_bytes(data[4..8].try_into().unwrap()) as usize;
        let expected_u16 = pos.min(DFLASH2_SWA_WINDOW) * N_EMBD;
        if n_u16 != expected_u16 || data.len() != 8 + n_u16 * 2 {
            return Err(format!(
                "corrupt DFlash2 snapshot size (n_u16={n_u16}, expected={expected_u16}, bytes={})",
                data.len()
            ));
        }
        let mut hidden_f16 = Vec::with_capacity(n_u16);
        for i in 0..n_u16 {
            let off = 8 + i * 2;
            hidden_f16.push(u16::from_le_bytes([data[off], data[off + 1]]));
        }
        Ok(Self { pos, hidden_f16 })
    }
}

/// Native Metal DFlash 2 block-diffusion drafter with grouped dynamic convs and candidate path selector.
pub struct Dflash2Model {
    _st_mmap: Arc<Mmap>,
    _af4_mmap: Arc<Mmap>,
    st_buf: MetalBuffer,
    af4_buf: MetalBuffer,
    pipes: Dflash2Pipelines,
    fc: usize,
    hidden_norm: usize,
    final_norm: usize,
    sel_hidden_proj: usize,
    pred_codebook: usize,
    succ_codebook: usize,
    layers: [Dflash2LayerOffsets; DFLASH2_LAYERS],
    kv_buf: MetalBuffer,
    kv_slots: [Dflash2KvSlot; DFLASH2_LAYERS],
    ctx_ring_f16: Vec<u16>,
    mask_embd: MetalBuffer,
    anchor_embd: MetalBuffer,
    ctx_concat: MetalBuffer,
    ctx_hidden: MetalBuffer,
    ctx_k_raw: MetalBuffer,
    ctx_v_raw: MetalBuffer,
    block_cur: MetalBuffer,
    block_normed: MetalBuffer,
    block_conv_in: MetalBuffer,
    block_conv_delta: MetalBuffer,
    block_q: MetalBuffer,
    block_k: MetalBuffer,
    block_v: MetalBuffer,
    block_attn_out: MetalBuffer,
    block_delta: MetalBuffer,
    block_ffn_hid: MetalBuffer,
    base_logits: MetalBuffer,
    topk_part_val: MetalBuffer,
    topk_part_idx: MetalBuffer,
    cand_ids: MetalBuffer,
    unary_logits: MetalBuffer,
    sel_h_proj: MetalBuffer,
    sel_uniforms: MetalBuffer,
    draft_tokens: MetalBuffer,
    draft_probs: MetalBuffer,
    q_rows: MetalBuffer,
    lattice_probs: MetalBuffer,
    inject_path_buf: MetalBuffer,
    verify_budget: VerifyBudget,
    lookup_acc: LookupAcceptance,
    step_costs: StepCosts,
}

fn parse_safetensors_header(data: &[u8]) -> Result<HashMap<String, SafetensorsEntry>, String> {
    if data.len() < 8 {
        return Err("safetensors file too short".to_string());
    }
    let hdr_len = u64::from_le_bytes(data[0..8].try_into().unwrap()) as usize;
    let data_start = 8 + hdr_len;
    if data_start > data.len() {
        return Err("safetensors header exceeds file length".to_string());
    }
    let hdr_str = std::str::from_utf8(&data[8..data_start])
        .map_err(|e| format!("invalid safetensors header UTF-8: {e}"))?;
    let root = JsonValue::parse(hdr_str)?;
    let obj = root.as_obj()?;
    let mut entries = HashMap::with_capacity(obj.len());
    for (name, val) in obj {
        if name == "__metadata__" {
            continue;
        }
        let m = val.as_obj()?;
        let dtype = m
            .get("dtype")
            .ok_or_else(|| format!("missing dtype for {name}"))?
            .as_str()?
            .to_string();
        let shape: Vec<usize> = m
            .get("shape")
            .ok_or_else(|| format!("missing shape for {name}"))?
            .as_arr()?
            .iter()
            .map(|v| Ok(v.as_f64()? as usize))
            .collect::<Result<_, String>>()?;
        let offs = m
            .get("data_offsets")
            .ok_or_else(|| format!("missing data_offsets for {name}"))?
            .as_arr()?;
        if offs.len() != 2 {
            return Err(format!("invalid data_offsets for {name}"));
        }
        let s = data_start + (offs[0].as_f64()? as usize);
        let e = data_start + (offs[1].as_f64()? as usize);
        if e > data.len() || s > e {
            return Err(format!("tensor {name} offsets out of range"));
        }
        entries.insert(
            name.clone(),
            SafetensorsEntry {
                dtype,
                shape,
                abs_start: s,
                abs_end: e,
            },
        );
    }
    Ok(entries)
}

#[inline]
fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

#[inline]
fn f32_to_f16(v: f32) -> u16 {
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
fn f16_to_f32(bits: u16) -> f32 {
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

fn quantize_bf16_to_af4_g64(src: &[u8]) -> Vec<u8> {
    let n_elems = src.len() / 2;
    assert_eq!(n_elems % 64, 0);
    let n_blocks = n_elems / 64;
    let mut out = vec![0u8; n_blocks * 36];
    for b in 0..n_blocks {
        let mut vals = [0.0f32; 64];
        let mut vmin = f32::INFINITY;
        let mut vmax = f32::NEG_INFINITY;
        let in_off = b * 128;
        for i in 0..64 {
            let u = u16::from_le_bytes([src[in_off + 2 * i], src[in_off + 2 * i + 1]]);
            let v = bf16_to_f32(u);
            vals[i] = v;
            if v < vmin {
                vmin = v;
            }
            if v > vmax {
                vmax = v;
            }
        }
        let bias_h = f32_to_f16(vmin);
        let bias_f = f16_to_f32(bias_h);
        let span = (vmax - bias_f).max(0.0);
        let scale_h = f32_to_f16(span / 15.0);
        let scale_f = f16_to_f32(scale_h);
        let inv_scale = if scale_f > 0.0 { 1.0 / scale_f } else { 0.0 };

        let dst_off = b * 36;
        out[dst_off..dst_off + 2].copy_from_slice(&scale_h.to_le_bytes());
        out[dst_off + 2..dst_off + 4].copy_from_slice(&bias_h.to_le_bytes());
        for j in 0..32 {
            let q_lo = ((vals[j] - bias_f) * inv_scale).round().clamp(0.0, 15.0) as u8;
            let q_hi = ((vals[j + 32] - bias_f) * inv_scale).round().clamp(0.0, 15.0) as u8;
            out[dst_off + 4 + j] = q_lo | (q_hi << 4);
        }
    }
    out
}

fn convert_bf16_to_f32_bytes(src: &[u8]) -> Vec<u8> {
    let n_elems = src.len() / 2;
    let mut out = vec![0u8; n_elems * 4];
    for i in 0..n_elems {
        let u = u16::from_le_bytes([src[2 * i], src[2 * i + 1]]);
        let fb = bf16_to_f32(u).to_le_bytes();
        out[4 * i..4 * i + 4].copy_from_slice(&fb);
    }
    out
}

fn af4_tensor_names() -> Vec<String> {
    let mut names = vec![
        "fc.weight".to_string(),
        "candidate_selector.hidden_projection.weight".to_string(),
    ];
    for il in 0..DFLASH2_LAYERS {
        for suffix in [
            "attention_conv.kernel_projection.weight",
            "self_attn.q_proj.weight",
            "self_attn.k_proj.weight",
            "self_attn.v_proj.weight",
            "self_attn.o_proj.weight",
            "mlp_conv.kernel_projection.weight",
            "mlp.gate_proj.weight",
            "mlp.up_proj.weight",
            "mlp.down_proj.weight",
        ] {
            names.push(format!("layers.{il}.{suffix}"));
        }
    }
    names
}

fn f32_tensor_names() -> Vec<String> {
    let mut names = vec![
        "hidden_norm.weight".to_string(),
        "norm.weight".to_string(),
    ];
    for il in 0..DFLASH2_LAYERS {
        for suffix in [
            "input_layernorm.weight",
            "post_attention_layernorm.weight",
            "self_attn.q_norm.weight",
            "self_attn.k_norm.weight",
            "attention_conv.base_kernel",
            "mlp_conv.base_kernel",
        ] {
            names.push(format!("layers.{il}.{suffix}"));
        }
    }
    names
}

fn try_load_af4_cache(
    cache_path: &Path,
    src_len: u64,
) -> Result<Option<(Arc<Mmap>, HashMap<String, usize>)>, String> {
    if !cache_path.exists() {
        return Ok(None);
    }
    let f = File::open(cache_path)
        .map_err(|e| format!("failed to open {}: {e}", cache_path.display()))?;
    let mmap = Arc::new(
        unsafe { Mmap::map(&f) }
            .map_err(|e| format!("failed to mmap {}: {e}", cache_path.display()))?,
    );
    if mmap.len() < 28 || &mmap[0..8] != DFLASH2_CACHE_MAGIC {
        return Ok(None);
    }
    let ver = u32::from_le_bytes(mmap[8..12].try_into().unwrap());
    let recorded_src_len = u64::from_le_bytes(mmap[12..20].try_into().unwrap());
    let hdr_len = u64::from_le_bytes(mmap[20..28].try_into().unwrap()) as usize;
    if ver != DFLASH2_CACHE_VERSION || recorded_src_len != src_len || 28 + hdr_len > mmap.len() {
        return Ok(None);
    }
    let hdr_str = std::str::from_utf8(&mmap[28..28 + hdr_len])
        .map_err(|e| format!("invalid cache header UTF-8: {e}"))?;
    let root = JsonValue::parse(hdr_str)?;
    let obj = root.as_obj()?;
    let mut map = HashMap::with_capacity(obj.len());
    for (k, v) in obj {
        map.insert(k.clone(), v.as_f64()? as usize);
    }
    Ok(Some((mmap, map)))
}

fn build_af4_cache(
    cache_path: &Path,
    st_bytes: &[u8],
    entries: &HashMap<String, SafetensorsEntry>,
) -> Result<(Arc<Mmap>, HashMap<String, usize>), String> {
    let af4_names = af4_tensor_names();
    let f32_names = f32_tensor_names();
    let mut jobs: Vec<(String, bool, usize, usize)> = Vec::with_capacity(af4_names.len() + f32_names.len());
    for name in &af4_names {
        let e = entries
            .get(name)
            .ok_or_else(|| format!("missing DFlash2 tensor {name}"))?;
        if e.dtype != "BF16" {
            return Err(format!("DFlash2 tensor {name} has dtype {}, expected BF16", e.dtype));
        }
        jobs.push((name.clone(), true, e.abs_start, e.abs_end));
    }
    for name in &f32_names {
        let e = entries
            .get(name)
            .ok_or_else(|| format!("missing DFlash2 tensor {name}"))?;
        if e.dtype != "BF16" {
            return Err(format!("DFlash2 tensor {name} has dtype {}, expected BF16", e.dtype));
        }
        jobs.push((name.clone(), false, e.abs_start, e.abs_end));
    }

    let n_threads = thread::available_parallelism().map(|n| n.get()).unwrap_or(8).min(8);
    let chunk_size = (jobs.len() + n_threads - 1) / n_threads;
    let mut converted: Vec<(String, Vec<u8>)> = Vec::with_capacity(jobs.len());
    thread::scope(|scope| {
        let mut handles = Vec::new();
        for chunk in jobs.chunks(chunk_size) {
            handles.push(scope.spawn(move || {
                let mut local = Vec::with_capacity(chunk.len());
                for (name, is_af4, s, e) in chunk {
                    let raw = &st_bytes[*s..*e];
                    let bytes = if *is_af4 {
                        quantize_bf16_to_af4_g64(raw)
                    } else {
                        convert_bf16_to_f32_bytes(raw)
                    };
                    local.push((name.clone(), bytes));
                }
                local
            }));
        }
        for h in handles {
            converted.extend(h.join().unwrap());
        }
    });

    let mut base_data = 64usize;
    let mut final_map = HashMap::with_capacity(converted.len());
    let mut hdr_bytes = Vec::new();
    for _ in 0..8 {
        let mut hdr_obj = BTreeMap::new();
        final_map.clear();
        let mut cur_abs = base_data;
        for (name, bytes) in &converted {
            cur_abs = (cur_abs + 63) & !63;
            hdr_obj.insert(name.clone(), JsonValue::Number(cur_abs as f64));
            final_map.insert(name.clone(), cur_abs);
            cur_abs += bytes.len();
        }
        hdr_bytes = JsonValue::Object(hdr_obj).to_json_string().into_bytes();
        let needed = ((28 + hdr_bytes.len()) + 63) & !63;
        if needed == base_data {
            break;
        }
        base_data = needed;
    }
    let first_off = final_map[&converted[0].0];
    let min_off = ((28 + hdr_bytes.len()) + 63) & !63;
    if first_off < min_off {
        return Err(format!("Q8 cache header convergence failed ({first_off} < {min_off})"));
    }
    let total_size = ((final_map[&converted.last().unwrap().0] + converted.last().unwrap().1.len()) + 63) & !63;

    let tmp_path = cache_path.with_extension("bin.tmp");
    {
        let mut out_f = File::create(&tmp_path)
            .map_err(|e| format!("failed to create {}: {e}", tmp_path.display()))?;
        out_f.write_all(DFLASH2_CACHE_MAGIC).map_err(|e| e.to_string())?;
        out_f.write_all(&DFLASH2_CACHE_VERSION.to_le_bytes()).map_err(|e| e.to_string())?;
        out_f.write_all(&(st_bytes.len() as u64).to_le_bytes()).map_err(|e| e.to_string())?;
        out_f.write_all(&(hdr_bytes.len() as u64).to_le_bytes()).map_err(|e| e.to_string())?;
        out_f.write_all(&hdr_bytes).map_err(|e| e.to_string())?;
        let mut written = 28 + hdr_bytes.len();
        let zeros = [0u8; 64];
        for (name, bytes) in &converted {
            let target_off = final_map[name];
            while written < target_off {
                let pad = (target_off - written).min(zeros.len());
                out_f.write_all(&zeros[..pad]).map_err(|e| e.to_string())?;
                written += pad;
            }
            out_f.write_all(bytes).map_err(|e| e.to_string())?;
            written += bytes.len();
        }
        while written < total_size {
            let pad = (total_size - written).min(zeros.len());
            out_f.write_all(&zeros[..pad]).map_err(|e| e.to_string())?;
            written += pad;
        }
        out_f.flush().map_err(|e| e.to_string())?;
    }
    fs::rename(&tmp_path, cache_path)
        .map_err(|e| format!("failed to finalize {}: {e}", cache_path.display()))?;

    let f = File::open(cache_path)
        .map_err(|e| format!("failed to reopen {}: {e}", cache_path.display()))?;
    let mmap = Arc::new(
        unsafe { Mmap::map(&f) }
            .map_err(|e| format!("failed to mmap {}: {e}", cache_path.display()))?,
    );
    Ok((mmap, final_map))
}

fn resolve_safetensors_path(path: &Path) -> PathBuf {
    if path.is_dir() {
        path.join("model.safetensors")
    } else {
        path.to_path_buf()
    }
}

impl Dflash2Model {
    /// Load `incoai/Inkling-2-Mini-DFlash2` from a safetensors file or directory, caching an AF4G64 sidecar.
    pub fn load(path: &Path, target: &InklingModel) -> Result<Self, String> {
        let st_path = resolve_safetensors_path(path);
        let st_file = File::open(&st_path)
            .map_err(|e| format!("failed to open {}: {e}", st_path.display()))?;
        let st_mmap = Arc::new(
            unsafe { Mmap::map(&st_file) }
                .map_err(|e| format!("failed to mmap {}: {e}", st_path.display()))?,
        );
        let entries = parse_safetensors_header(&st_mmap)?;

        let pred_e = entries
            .get("candidate_selector.predecessor_codebook")
            .ok_or("missing candidate_selector.predecessor_codebook")?;
        let succ_e = entries
            .get("candidate_selector.successor_codebook")
            .ok_or("missing candidate_selector.successor_codebook")?;
        if pred_e.shape != [201_024, DFLASH2_SEL_RANK] || succ_e.shape != [201_024, DFLASH2_SEL_RANK] {
            return Err(format!(
                "unexpected selector codebook shapes {:?} / {:?}",
                pred_e.shape, succ_e.shape
            ));
        }

        let cache_path = st_path.with_file_name("dflash2_af4_g64.bin");
        let (af4_mmap, af4_map) = match try_load_af4_cache(&cache_path, st_mmap.len() as u64)? {
            Some(cached) => cached,
            None => build_af4_cache(&cache_path, &st_mmap, &entries)?,
        };

        let ctx = target.metal_ctx();
        let lib = ctx.compile_library(DFLASH2_SHADER_SRC)?;
        let st_buf = ctx.buffer_from_mmap_no_copy(Arc::clone(&st_mmap))?;
        let af4_buf = ctx.buffer_from_mmap_no_copy(Arc::clone(&af4_mmap))?;

        let pipes = Dflash2Pipelines {
            concat_taps: ctx.pipeline_from(&lib, "dflash2_concat_taps_f32")?,
            ctx_kv_store: ctx.pipeline_from(&lib, "dflash2_ctx_kv_store_f16")?,
            build_block_input: ctx.pipeline_from(&lib, "dflash2_build_block_input")?,
            gemm_af4_small: ctx.pipeline_from(&lib, "dflash2_gemm_af4_small")?,
            gemm_af4_tiled: ctx.pipeline_from(&lib, "dflash2_gemm_af4_tiled")?,
            qkv_af4_m8: ctx.pipeline_from(&lib, "dflash2_qkv_af4_m8")?,
            swiglu_af4_m8: ctx.pipeline_from(&lib, "dflash2_swiglu_af4_m8")?,
            grouped_conv: ctx.pipeline_from(&lib, "dflash2_grouped_conv_f32")?,
            qk_norm_rope: ctx.pipeline_from(&lib, "dflash2_qk_norm_rope_f32")?,
            block_attn: ctx.pipeline_from(&lib, "dflash2_block_attn_f16")?,
            topk16_stage1: ctx.pipeline_from(&lib, "dflash2_topk16_stage1")?,
            topk16_stage2: ctx.pipeline_from(&lib, "dflash2_topk16_stage2")?,
            selector_walk: ctx.pipeline_from(&lib, "dflash2_selector_walk")?,
            selector_lattice: ctx.pipeline_from(&lib, "dflash2_selector_lattice")?,
        };

        let req = |name: &str| -> Result<usize, String> {
            af4_map
                .get(name)
                .copied()
                .ok_or_else(|| format!("missing AF4 cache tensor {name}"))
        };

        let fc = req("fc.weight")?;
        let hidden_norm = req("hidden_norm.weight")?;
        let final_norm = req("norm.weight")?;
        let sel_hidden_proj = req("candidate_selector.hidden_projection.weight")?;

        let mut layers_vec = Vec::with_capacity(DFLASH2_LAYERS);
        for il in 0..DFLASH2_LAYERS {
            layers_vec.push(Dflash2LayerOffsets {
                input_norm: req(&format!("layers.{il}.input_layernorm.weight"))?,
                post_attn_norm: req(&format!("layers.{il}.post_attention_layernorm.weight"))?,
                attn_conv_base: req(&format!("layers.{il}.attention_conv.base_kernel"))?,
                attn_conv_proj: req(&format!("layers.{il}.attention_conv.kernel_projection.weight"))?,
                wq: req(&format!("layers.{il}.self_attn.q_proj.weight"))?,
                wk: req(&format!("layers.{il}.self_attn.k_proj.weight"))?,
                wv: req(&format!("layers.{il}.self_attn.v_proj.weight"))?,
                wo: req(&format!("layers.{il}.self_attn.o_proj.weight"))?,
                q_norm: req(&format!("layers.{il}.self_attn.q_norm.weight"))?,
                k_norm: req(&format!("layers.{il}.self_attn.k_norm.weight"))?,
                mlp_conv_base: req(&format!("layers.{il}.mlp_conv.base_kernel"))?,
                mlp_conv_proj: req(&format!("layers.{il}.mlp_conv.kernel_projection.weight"))?,
                gate_proj: req(&format!("layers.{il}.mlp.gate_proj.weight"))?,
                up_proj: req(&format!("layers.{il}.mlp.up_proj.weight"))?,
                down_proj: req(&format!("layers.{il}.mlp.down_proj.weight"))?,
            });
        }
        let layers: [Dflash2LayerOffsets; DFLASH2_LAYERS] = layers_vec.try_into().ok().unwrap();

        let mut kv_slots_vec = Vec::with_capacity(DFLASH2_LAYERS);
        let mut kv_total = 0usize;
        let half_bytes = N_HEAD_KV * DFLASH2_SWA_WINDOW * HEAD_DIM * 2;
        for _ in 0..DFLASH2_LAYERS {
            let k_offset = kv_total;
            let v_offset = kv_total + half_bytes;
            kv_total += 2 * half_bytes;
            kv_slots_vec.push(Dflash2KvSlot {
                capacity: DFLASH2_SWA_WINDOW,
                k_offset,
                v_offset,
            });
        }
        let kv_slots: [Dflash2KvSlot; DFLASH2_LAYERS] = kv_slots_vec.try_into().ok().unwrap();
        let kv_buf = ctx.alloc_shared(kv_total)?;

        let mask_embd = ctx.alloc_shared(N_EMBD * 4)?;
        {
            let batch = ctx.begin_batch()?;
            let d_u32 = N_EMBD as u32;
            let mask_id = DFLASH2_MASK_TOKEN_ID;
            batch.set_pipeline(target.embed_q4_k_pipeline());
            batch.set_bytes(0, &d_u32);
            batch.set_bytes(1, &mask_id);
            batch.set_buffer(2, target.weights_buf(), target.tok_embd_offset());
            batch.set_buffer(3, &mask_embd, 0);
            batch.dispatch(((N_EMBD + 63) / 64, 1, 1), (64, 1, 1));

            let norm_p = RmsNormParams {
                d: N_EMBD as u32,
                n_rows: 1,
                eps: RMS_EPS,
                has_weight: 1,
            };
            batch.set_pipeline(target.rms_norm_pipeline());
            batch.set_bytes(0, &norm_p);
            batch.set_buffer(1, &mask_embd, 0);
            batch.set_buffer(2, target.weights_buf(), target.tok_norm_offset());
            batch.set_buffer(3, &mask_embd, 0);
            batch.dispatch((1, 1, 1), (128, 1, 1));
            batch.commit_and_wait();
        }

        let topk_cand_total = DFLASH2_MAX_DRAFT * DFLASH2_TOPK_CHUNKS * DFLASH2_SEL_TOP_K;

        Ok(Self {
            _st_mmap: st_mmap,
            _af4_mmap: af4_mmap,
            st_buf,
            af4_buf,
            pipes,
            fc,
            hidden_norm,
            final_norm,
            sel_hidden_proj,
            pred_codebook: pred_e.abs_start,
            succ_codebook: succ_e.abs_start,
            layers,
            kv_buf,
            kv_slots,
            ctx_ring_f16: vec![0u16; DFLASH2_SWA_WINDOW * N_EMBD],
            mask_embd,
            anchor_embd: ctx.alloc_shared(N_EMBD * 4)?,
            ctx_concat: ctx.alloc_shared(PREFILL_CHUNK * 4 * N_EMBD * 4)?,
            ctx_hidden: ctx.alloc_shared(PREFILL_CHUNK * N_EMBD * 4)?,
            ctx_k_raw: ctx.alloc_shared(PREFILL_CHUNK * N_HEAD_KV * HEAD_DIM * 4)?,
            ctx_v_raw: ctx.alloc_shared(PREFILL_CHUNK * N_HEAD_KV * HEAD_DIM * 4)?,
            block_cur: ctx.alloc_shared(DFLASH2_BLOCK * N_EMBD * 4)?,
            block_normed: ctx.alloc_shared(DFLASH2_BLOCK * N_EMBD * 4)?,
            block_conv_in: ctx.alloc_shared(DFLASH2_BLOCK * N_EMBD * 4)?,
            block_conv_delta: ctx.alloc_shared(DFLASH2_BLOCK * DFLASH2_CONV_PROJ_DIM * 4)?,
            block_q: ctx.alloc_shared(DFLASH2_BLOCK * DFLASH2_N_HEAD * HEAD_DIM * 4)?,
            block_k: ctx.alloc_shared(DFLASH2_BLOCK * N_HEAD_KV * HEAD_DIM * 4)?,
            block_v: ctx.alloc_shared(DFLASH2_BLOCK * N_HEAD_KV * HEAD_DIM * 4)?,
            block_attn_out: ctx.alloc_shared(DFLASH2_BLOCK * DFLASH2_N_HEAD * HEAD_DIM * 4)?,
            block_delta: ctx.alloc_shared(DFLASH2_BLOCK * N_EMBD * 4)?,
            block_ffn_hid: ctx.alloc_shared(DFLASH2_BLOCK * DFLASH2_INTER * 4)?,
            base_logits: ctx.alloc_shared(DFLASH2_MAX_DRAFT * VOCAB_UNPADDED * 4)?,
            topk_part_val: ctx.alloc_shared(topk_cand_total * 4)?,
            topk_part_idx: ctx.alloc_shared(topk_cand_total * 4)?,
            cand_ids: ctx.alloc_shared(DFLASH2_MAX_DRAFT * DFLASH2_SEL_TOP_K * 4)?,
            unary_logits: ctx.alloc_shared(DFLASH2_MAX_DRAFT * DFLASH2_SEL_TOP_K * 4)?,
            sel_h_proj: ctx.alloc_shared(DFLASH2_MAX_DRAFT * DFLASH2_SEL_RANK * 4)?,
            sel_uniforms: ctx.alloc_shared(DFLASH2_MAX_DRAFT * 4)?,
            draft_tokens: ctx.alloc_shared(DFLASH2_MAX_DRAFT * 4)?,
            draft_probs: ctx.alloc_shared(DFLASH2_MAX_DRAFT * 4)?,
            q_rows: ctx.alloc_shared(DFLASH2_MAX_DRAFT * DFLASH2_SEL_TOP_K * 4)?,
            lattice_probs: ctx.alloc_shared(DFLASH2_MAX_DRAFT * DFLASH2_SEL_TOP_K * DFLASH2_SEL_TOP_K * 4)?,
            inject_path_buf: ctx.alloc_shared(MAX_VERIFY_TOKENS * 4)?,
            verify_budget: VerifyBudget::new(),
            lookup_acc: LookupAcceptance::new(),
            step_costs: StepCosts::new(),
        })
    }

    /// Reset online acceptance calibration, lookup priors, and step-cost measurements to initial defaults.
    pub fn reset_adaptive_state(&mut self) {
        self.verify_budget = VerifyBudget::new();
        self.lookup_acc = LookupAcceptance::new();
        self.step_costs = StepCosts::new();
    }

    /// Return total DFlash2 KV cache allocation in bytes (fixed 40 MiB for 5 SWA-2048 layers).
    pub fn kv_cache_bytes(&self) -> usize {
        self.kv_buf.len()
    }

    /// Capture a compact `<= 9 MiB` FP16 snapshot of DFlash2's post-`fc` hidden window at `pos`.
    pub fn snapshot_prefix(&self, pos: usize) -> Dflash2Snapshot {
        let n_pos = pos.min(DFLASH2_SWA_WINDOW);
        let hidden_f16 = self.ctx_ring_f16[..n_pos * N_EMBD].to_vec();
        Dflash2Snapshot { pos, hidden_f16 }
    }

    /// Restore DFlash2's 5-layer context KV cache by rebuilding K/V on GPU from the compact FP16 hidden window.
    pub fn restore_prefix(
        &mut self,
        target: &InklingModel,
        snap: &Dflash2Snapshot,
    ) -> Result<(), String> {
        let n_elems = snap.hidden_f16.len();
        self.ctx_ring_f16[..n_elems].copy_from_slice(&snap.hidden_f16);
        if snap.pos == 0 {
            return Ok(());
        }
        let start_pos = snap.pos.saturating_sub(DFLASH2_SWA_WINDOW);
        let kv_dim = N_HEAD_KV * HEAD_DIM;
        let mut cursor = start_pos;
        while cursor < snap.pos {
            let chunk = (snap.pos - cursor).min(PREFILL_CHUNK);
            {
                let dst = self.ctx_hidden.as_mut_slice::<f32>();
                for t in 0..chunk {
                    let ring_slot = (cursor + t) & (DFLASH2_SWA_WINDOW - 1);
                    let src_row = &self.ctx_ring_f16[ring_slot * N_EMBD..(ring_slot + 1) * N_EMBD];
                    let dst_row = &mut dst[t * N_EMBD..(t + 1) * N_EMBD];
                    for (o, &h) in dst_row.iter_mut().zip(src_row.iter()) {
                        *o = f16_to_f32(h);
                    }
                }
            }
            let batch = target.metal_ctx().begin_batch()?;
            for il in 0..DFLASH2_LAYERS {
                let layer = &self.layers[il];
                let slot = &self.kv_slots[il];
                self.encode_af4_matmul(&batch, layer.wk, &self.ctx_hidden, 0, &self.ctx_k_raw, chunk, kv_dim, N_EMBD);
                self.encode_af4_matmul(&batch, layer.wv, &self.ctx_hidden, 0, &self.ctx_v_raw, chunk, kv_dim, N_EMBD);
                let kv_p = Dflash2CtxKvParams {
                    pos0: cursor as u32,
                    m: chunk as u32,
                    capacity: slot.capacity as u32,
                    eps: RMS_EPS,
                    rope_theta: DFLASH2_ROPE_THETA,
                };
                batch.set_pipeline(&self.pipes.ctx_kv_store);
                batch.set_bytes(0, &kv_p);
                batch.set_buffer(1, &self.ctx_k_raw, 0);
                batch.set_buffer(2, &self.ctx_v_raw, 0);
                batch.set_buffer(3, &self.af4_buf, layer.k_norm);
                batch.set_buffer(4, &self.kv_buf, slot.k_offset);
                batch.set_buffer(5, &self.kv_buf, slot.v_offset);
                batch.dispatch((N_HEAD_KV, chunk, 1), (64, 1, 1));
            }
            let _ = batch.commit_and_wait();
            cursor += chunk;
        }
        Ok(())
    }

    /// Project and store `n_keep` linear target taps (`pos0..pos0+n_keep`) into DFlash2 KV cache.
    pub fn inject_context(
        &mut self,
        target: &InklingModel,
        pos0: usize,
        n_keep: usize,
        tap_stride: usize,
    ) -> Result<f64, String> {
        let batch = target.metal_ctx().begin_batch()?;
        self.encode_inject_context_inner(&batch, target, pos0, n_keep, tap_stride, false);
        let timing = batch.commit_and_wait();
        self.finish_inject_context(pos0, n_keep);
        Ok(timing.gpu_seconds)
    }

    /// Encode target-tap injection along `path_rows` onto an existing `CommandBatch` (pair with `finish_inject_context`).
    fn encode_inject_context_path(
        &mut self,
        batch: &CommandBatch,
        target: &InklingModel,
        pos0: usize,
        path_rows: &[usize],
        tap_stride: usize,
    ) {
        let n_keep = path_rows.len();
        assert!((1..=MAX_VERIFY_TOKENS).contains(&n_keep) && n_keep <= tap_stride);
        let is_linear = path_rows.iter().enumerate().all(|(i, &r)| i == r);
        if !is_linear {
            let dst = self.inject_path_buf.as_mut_slice::<u32>();
            for (i, &r) in path_rows.iter().enumerate() {
                dst[i] = r as u32;
            }
        }
        self.encode_inject_context_inner(batch, target, pos0, n_keep, tap_stride, !is_linear);
    }

    fn encode_inject_context_inner(
        &self,
        batch: &CommandBatch,
        target: &InklingModel,
        pos0: usize,
        n_keep: usize,
        tap_stride: usize,
        use_path: bool,
    ) {
        assert!((1..=PREFILL_CHUNK).contains(&n_keep) && n_keep <= tap_stride);
        let kv_dim = N_HEAD_KV * HEAD_DIM;

        let concat_p = Dflash2ConcatParams {
            d4: (N_EMBD / 4) as u32,
            m: n_keep as u32,
            tap_stride: tap_stride as u32,
            use_path: u32::from(use_path),
        };
        batch.set_pipeline(&self.pipes.concat_taps);
        batch.set_bytes(0, &concat_p);
        batch.set_buffer(1, target.target_taps_buf(), 0);
        batch.set_buffer(2, &self.ctx_concat, 0);
        batch.set_buffer(3, &self.inject_path_buf, 0);
        batch.dispatch((((4 * N_EMBD / 4) + 63) / 64, n_keep, 1), (64, 1, 1));

        self.encode_af4_matmul(
            batch,
            self.fc,
            &self.ctx_concat,
            0,
            &self.ctx_hidden,
            n_keep,
            N_EMBD,
            4 * N_EMBD,
        );
        self.encode_rms_norm(batch, target, &self.ctx_hidden, 0, self.hidden_norm, &self.ctx_hidden, n_keep);

        for il in 0..DFLASH2_LAYERS {
            let layer = &self.layers[il];
            let slot = &self.kv_slots[il];
            self.encode_af4_matmul(batch, layer.wk, &self.ctx_hidden, 0, &self.ctx_k_raw, n_keep, kv_dim, N_EMBD);
            self.encode_af4_matmul(batch, layer.wv, &self.ctx_hidden, 0, &self.ctx_v_raw, n_keep, kv_dim, N_EMBD);

            let kv_p = Dflash2CtxKvParams {
                pos0: pos0 as u32,
                m: n_keep as u32,
                capacity: slot.capacity as u32,
                eps: RMS_EPS,
                rope_theta: DFLASH2_ROPE_THETA,
            };
            batch.set_pipeline(&self.pipes.ctx_kv_store);
            batch.set_bytes(0, &kv_p);
            batch.set_buffer(1, &self.ctx_k_raw, 0);
            batch.set_buffer(2, &self.ctx_v_raw, 0);
            batch.set_buffer(3, &self.af4_buf, layer.k_norm);
            batch.set_buffer(4, &self.kv_buf, slot.k_offset);
            batch.set_buffer(5, &self.kv_buf, slot.v_offset);
            batch.dispatch((N_HEAD_KV, n_keep, 1), (64, 1, 1));
        }
    }

    fn finish_inject_context(&mut self, pos0: usize, n_keep: usize) {
        let hid = self.ctx_hidden.as_slice::<f32>();
        for t in 0..n_keep {
            let ring_slot = (pos0 + t) & (DFLASH2_SWA_WINDOW - 1);
            let src_row = &hid[t * N_EMBD..(t + 1) * N_EMBD];
            let dst_row = &mut self.ctx_ring_f16[ring_slot * N_EMBD..(ring_slot + 1) * N_EMBD];
            for (o, &v) in dst_row.iter_mut().zip(src_row.iter()) {
                *o = f32_to_f16(v);
            }
        }
    }

    /// Draft `k_draft` (`1..=7`) continuation tokens (greedy when `temperature <= 0.0`, else stochastic).
    pub fn draft_block_sampled(
        &mut self,
        target: &InklingModel,
        pos0: usize,
        anchor_tok: u32,
        k_draft: usize,
        temperature: f32,
        uniforms: &[f32],
    ) -> Result<(Vec<u32>, Vec<f32>, f64), String> {
        let vocab = DraftVocabRange::select(&[], anchor_tok);
        self.draft_block_sampled_vocab(target, pos0, anchor_tok, k_draft, temperature, uniforms, vocab)
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_draft_candidates(
        &self,
        batch: &CommandBatch,
        target: &InklingModel,
        pos0: usize,
        anchor_tok: u32,
        k_draft: usize,
        vocab: DraftVocabRange,
    ) {
        let d_u32 = N_EMBD as u32;

        batch.set_pipeline(target.embed_q4_k_pipeline());
        batch.set_bytes(0, &d_u32);
        batch.set_bytes(1, &anchor_tok);
        batch.set_buffer(2, target.weights_buf(), target.tok_embd_offset());
        batch.set_buffer(3, &self.anchor_embd, 0);
        batch.dispatch(((N_EMBD + 63) / 64, 1, 1), (64, 1, 1));

        let tok_norm_p = RmsNormParams {
            d: N_EMBD as u32,
            n_rows: 1,
            eps: RMS_EPS,
            has_weight: 1,
        };
        batch.set_pipeline(target.rms_norm_pipeline());
        batch.set_bytes(0, &tok_norm_p);
        batch.set_buffer(1, &self.anchor_embd, 0);
        batch.set_buffer(2, target.weights_buf(), target.tok_norm_offset());
        batch.set_buffer(3, &self.anchor_embd, 0);
        batch.dispatch((1, 1, 1), (128, 1, 1));

        batch.set_pipeline(&self.pipes.build_block_input);
        batch.set_bytes(0, &d_u32);
        batch.set_buffer(1, &self.anchor_embd, 0);
        batch.set_buffer(2, &self.mask_embd, 0);
        batch.set_buffer(3, &self.block_cur, 0);
        batch.dispatch(((N_EMBD + 63) / 64, DFLASH2_BLOCK, 1), (64, 1, 1));

        let q_dim = DFLASH2_N_HEAD * HEAD_DIM;
        for il in 0..DFLASH2_LAYERS {
            let layer = &self.layers[il];
            let slot = &self.kv_slots[il];

            self.encode_rms_norm(batch, target, &self.block_cur, 0, layer.input_norm, &self.block_normed, DFLASH2_BLOCK);
            self.encode_af4_small(
                batch,
                layer.attn_conv_proj,
                &self.block_normed,
                0,
                &self.block_conv_delta,
                DFLASH2_BLOCK,
                DFLASH2_CONV_PROJ_DIM,
                N_EMBD,
            );
            self.encode_grouped_conv(
                batch,
                &self.block_normed,
                &self.block_conv_delta,
                layer.attn_conv_base,
                &self.block_conv_in,
                0,
                false,
            );

            batch.set_pipeline(&self.pipes.qkv_af4_m8);
            batch.set_bytes(0, &d_u32);
            batch.set_buffer(1, &self.af4_buf, layer.wq);
            batch.set_buffer(2, &self.af4_buf, layer.wk);
            batch.set_buffer(3, &self.af4_buf, layer.wv);
            batch.set_buffer(4, &self.block_conv_in, 0);
            batch.set_buffer(5, &self.block_q, 0);
            batch.set_buffer(6, &self.block_k, 0);
            batch.set_buffer(7, &self.block_v, 0);
            batch.dispatch((384, 1, 1), (128, 1, 1));

            let qk_p = Dflash2QkRopeParams {
                pos0: pos0 as u32,
                eps: RMS_EPS,
                rope_theta: DFLASH2_ROPE_THETA,
            };
            batch.set_pipeline(&self.pipes.qk_norm_rope);
            batch.set_bytes(0, &qk_p);
            batch.set_buffer(1, &self.block_q, 0);
            batch.set_buffer(2, &self.block_k, 0);
            batch.set_buffer(3, &self.af4_buf, layer.q_norm);
            batch.set_buffer(4, &self.af4_buf, layer.k_norm);
            batch.dispatch((DFLASH2_N_HEAD + N_HEAD_KV, DFLASH2_BLOCK, 1), (64, 1, 1));

            let attn_p = Dflash2AttnParams {
                pos0: pos0 as u32,
                capacity: slot.capacity as u32,
                scale: (HEAD_DIM as f32).sqrt().recip(),
            };
            batch.set_pipeline(&self.pipes.block_attn);
            batch.set_bytes(0, &attn_p);
            batch.set_buffer(1, &self.block_q, 0);
            batch.set_buffer(2, &self.block_k, 0);
            batch.set_buffer(3, &self.block_v, 0);
            batch.set_buffer(4, &self.kv_buf, slot.k_offset);
            batch.set_buffer(5, &self.kv_buf, slot.v_offset);
            batch.set_buffer(6, &self.block_attn_out, 0);
            batch.dispatch((DFLASH2_N_HEAD, DFLASH2_BLOCK, 1), (128, 1, 1));

            self.encode_af4_small(batch, layer.wo, &self.block_attn_out, 0, &self.block_delta, DFLASH2_BLOCK, N_EMBD, q_dim);
            self.encode_grouped_conv(
                batch,
                &self.block_delta,
                &self.block_conv_delta,
                layer.attn_conv_base,
                &self.block_cur,
                1,
                true,
            );

            self.encode_rms_norm(batch, target, &self.block_cur, 0, layer.post_attn_norm, &self.block_normed, DFLASH2_BLOCK);
            self.encode_af4_small(
                batch,
                layer.mlp_conv_proj,
                &self.block_normed,
                0,
                &self.block_conv_delta,
                DFLASH2_BLOCK,
                DFLASH2_CONV_PROJ_DIM,
                N_EMBD,
            );
            self.encode_grouped_conv(
                batch,
                &self.block_normed,
                &self.block_conv_delta,
                layer.mlp_conv_base,
                &self.block_conv_in,
                0,
                false,
            );

            let swiglu_p = Dflash2GemmParams {
                m: DFLASH2_BLOCK as u32,
                n: DFLASH2_INTER as u32,
                k: N_EMBD as u32,
            };
            batch.set_pipeline(&self.pipes.swiglu_af4_m8);
            batch.set_bytes(0, &swiglu_p);
            batch.set_buffer(1, &self.af4_buf, layer.gate_proj);
            batch.set_buffer(2, &self.af4_buf, layer.up_proj);
            batch.set_buffer(3, &self.block_conv_in, 0);
            batch.set_buffer(4, &self.block_ffn_hid, 0);
            batch.dispatch(((DFLASH2_INTER + 15) / 16, 1, 1), (128, 1, 1));

            self.encode_af4_small(batch, layer.down_proj, &self.block_ffn_hid, 0, &self.block_delta, DFLASH2_BLOCK, N_EMBD, DFLASH2_INTER);
            self.encode_grouped_conv(
                batch,
                &self.block_delta,
                &self.block_conv_delta,
                layer.mlp_conv_base,
                &self.block_cur,
                1,
                true,
            );
        }

        self.encode_rms_norm(batch, target, &self.block_cur, N_EMBD * 4, self.final_norm, &self.block_normed, k_draft);

        let n_cols = vocab.n_cols();
        let n_chunks = (n_cols + 511) / 512;
        let head_p = GemmQ6SubsetParams {
            m: k_draft as u32,
            n_cols: n_cols as u32,
            k: N_EMBD as u32,
            leading: vocab.leading as u32,
            trailing: vocab.trailing as u32,
        };
        batch.set_pipeline(target.gemm_q6_k_multi_subset_pipeline());
        batch.set_bytes(0, &head_p);
        batch.set_buffer(1, target.weights_buf(), target.output_weight_offset());
        batch.set_buffer(2, &self.block_normed, 0);
        batch.set_buffer(3, &self.base_logits, 0);
        batch.dispatch(((n_cols + 15) / 16, 1, 1), (128, 1, 1));

        self.encode_af4_small(
            batch,
            self.sel_hidden_proj,
            &self.block_normed,
            0,
            &self.sel_h_proj,
            k_draft,
            DFLASH2_SEL_RANK,
            N_EMBD,
        );

        let s1_p = Dflash2TopkStage1Params {
            n_cols: n_cols as u32,
            n_chunks: n_chunks as u32,
            leading: vocab.leading as u32,
            trailing: vocab.trailing as u32,
        };
        batch.set_pipeline(&self.pipes.topk16_stage1);
        batch.set_bytes(0, &s1_p);
        batch.set_buffer(1, &self.base_logits, 0);
        batch.set_buffer(2, &self.topk_part_val, 0);
        batch.set_buffer(3, &self.topk_part_idx, 0);
        batch.dispatch((n_chunks, k_draft, 1), (256, 1, 1));

        let s2_p = Dflash2TopkStage2Params {
            n_cand: (n_chunks * DFLASH2_SEL_TOP_K) as u32,
        };
        batch.set_pipeline(&self.pipes.topk16_stage2);
        batch.set_bytes(0, &s2_p);
        batch.set_buffer(1, &self.topk_part_val, 0);
        batch.set_buffer(2, &self.topk_part_idx, 0);
        batch.set_buffer(3, &self.cand_ids, 0);
        batch.set_buffer(4, &self.unary_logits, 0);
        batch.dispatch((1, k_draft, 1), (256, 1, 1));
    }

    fn encode_draft_block_lattice_vocab(
        &self,
        batch: &CommandBatch,
        target: &InklingModel,
        pos0: usize,
        anchor_tok: u32,
        k_draft: usize,
        vocab: DraftVocabRange,
    ) {
        assert!((1..=DFLASH2_MAX_DRAFT).contains(&k_draft));
        self.encode_draft_candidates(batch, target, pos0, anchor_tok, k_draft, vocab);

        let lat_p = Dflash2LatticeParams {
            k_draft: k_draft as u32,
            anchor_tok,
            cap: LOGIT_SOFTCAP,
        };
        batch.set_pipeline(&self.pipes.selector_lattice);
        batch.set_bytes(0, &lat_p);
        batch.set_buffer(1, &self.sel_h_proj, 0);
        batch.set_buffer(2, &self.cand_ids, 0);
        batch.set_buffer(3, &self.unary_logits, 0);
        batch.set_buffer(4, &self.st_buf, self.pred_codebook);
        batch.set_buffer(5, &self.st_buf, self.succ_codebook);
        batch.set_buffer(6, &self.lattice_probs, 0);
        batch.dispatch((DFLASH2_SEL_TOP_K, k_draft, 1), (128, 1, 1));
    }

    fn draft_block_lattice_vocab(
        &mut self,
        target: &InklingModel,
        pos0: usize,
        anchor_tok: u32,
        k_draft: usize,
        vocab: DraftVocabRange,
    ) -> Result<f64, String> {
        let batch = target.metal_ctx().begin_batch()?;
        self.encode_draft_block_lattice_vocab(&batch, target, pos0, anchor_tok, k_draft, vocab);
        let timing = batch.commit_and_wait();
        Ok(timing.gpu_seconds)
    }

    #[allow(clippy::too_many_arguments)]
    fn draft_block_sampled_vocab(
        &mut self,
        target: &InklingModel,
        pos0: usize,
        anchor_tok: u32,
        k_draft: usize,
        temperature: f32,
        uniforms: &[f32],
        vocab: DraftVocabRange,
    ) -> Result<(Vec<u32>, Vec<f32>, f64), String> {
        assert!((1..=DFLASH2_MAX_DRAFT).contains(&k_draft));
        if temperature > 0.0 {
            self.sel_uniforms.as_mut_slice::<f32>()[..k_draft].copy_from_slice(&uniforms[..k_draft]);
        }

        let batch = target.metal_ctx().begin_batch()?;
        self.encode_draft_candidates(&batch, target, pos0, anchor_tok, k_draft, vocab);

        let sel_p = Dflash2SelectorParams {
            k_draft: k_draft as u32,
            anchor_tok,
            cap: LOGIT_SOFTCAP,
            temperature,
        };
        batch.set_pipeline(&self.pipes.selector_walk);
        batch.set_bytes(0, &sel_p);
        batch.set_buffer(1, &self.sel_h_proj, 0);
        batch.set_buffer(2, &self.cand_ids, 0);
        batch.set_buffer(3, &self.unary_logits, 0);
        batch.set_buffer(4, &self.st_buf, self.pred_codebook);
        batch.set_buffer(5, &self.st_buf, self.succ_codebook);
        batch.set_buffer(6, &self.sel_uniforms, 0);
        batch.set_buffer(7, &self.draft_tokens, 0);
        batch.set_buffer(8, &self.draft_probs, 0);
        batch.set_buffer(9, &self.q_rows, 0);
        batch.dispatch((1, 1, 1), (256, 1, 1));

        let timing = batch.commit_and_wait();
        let toks = self.draft_tokens.as_slice::<u32>()[..k_draft].to_vec();
        let probs = self.draft_probs.as_slice::<f32>()[..k_draft].to_vec();
        Ok((toks, probs, timing.gpu_seconds))
    }

    /// Draft `k_draft` (`1..=7`) greedy continuation tokens and top-1 selector probabilities in one command buffer.
    pub fn draft_block(
        &mut self,
        target: &InklingModel,
        pos0: usize,
        anchor_tok: u32,
        k_draft: usize,
    ) -> Result<(Vec<u32>, Vec<f32>, f64), String> {
        self.draft_block_sampled(target, pos0, anchor_tok, k_draft, 0.0, &[])
    }

    /// Return the `[k_draft * 16]` candidate token IDs and draft probabilities from the most recent `draft_block_sampled`.
    pub fn last_candidates(&self, k_draft: usize) -> (&[u32], &[f32]) {
        let n = k_draft * DFLASH2_SEL_TOP_K;
        (
            &self.cand_ids.as_slice::<u32>()[..n],
            &self.q_rows.as_slice::<f32>()[..n],
        )
    }

    /// Profile per-stage GPU execution times for one DFlash2 draft block of `k_draft` tokens.
    pub fn profile_draft(&mut self, target: &InklingModel, k_draft: usize) -> Result<(), String> {
        let pos0 = target.pos();
        let (_, _, _) = self.draft_block(target, pos0, 149862, k_draft)?;
        let mut full_ms = 0.0;
        for _ in 0..8 {
            let (_, _, s) = self.draft_block(target, pos0, 149862, k_draft)?;
            full_ms += s * 1e3;
        }
        full_ms /= 8.0;

        let time_group = |f: &dyn Fn(&CommandBatch)| -> f64 {
            let b0 = target.metal_ctx().begin_batch().unwrap();
            f(&b0);
            let _ = b0.commit_and_wait();
            let mut sum = 0.0;
            for _ in 0..8 {
                let b = target.metal_ctx().begin_batch().unwrap();
                f(&b);
                sum += b.commit_and_wait().gpu_seconds * 1e3;
            }
            sum / 8.0
        };

        let d_u32 = N_EMBD as u32;
        let q_dim = DFLASH2_N_HEAD * HEAD_DIM;
        let t_backbone = time_group(&|batch| {
            for il in 0..DFLASH2_LAYERS {
                let l = &self.layers[il];
                self.encode_af4_small(batch, l.attn_conv_proj, &self.block_normed, 0, &self.block_conv_delta, DFLASH2_BLOCK, DFLASH2_CONV_PROJ_DIM, N_EMBD);
                batch.set_pipeline(&self.pipes.qkv_af4_m8);
                batch.set_bytes(0, &d_u32);
                batch.set_buffer(1, &self.af4_buf, l.wq);
                batch.set_buffer(2, &self.af4_buf, l.wk);
                batch.set_buffer(3, &self.af4_buf, l.wv);
                batch.set_buffer(4, &self.block_conv_in, 0);
                batch.set_buffer(5, &self.block_q, 0);
                batch.set_buffer(6, &self.block_k, 0);
                batch.set_buffer(7, &self.block_v, 0);
                batch.dispatch((384, 1, 1), (128, 1, 1));
                self.encode_af4_small(batch, l.wo, &self.block_attn_out, 0, &self.block_delta, DFLASH2_BLOCK, N_EMBD, q_dim);
                self.encode_af4_small(batch, l.mlp_conv_proj, &self.block_normed, 0, &self.block_conv_delta, DFLASH2_BLOCK, DFLASH2_CONV_PROJ_DIM, N_EMBD);
                let sp = Dflash2GemmParams { m: DFLASH2_BLOCK as u32, n: DFLASH2_INTER as u32, k: N_EMBD as u32 };
                batch.set_pipeline(&self.pipes.swiglu_af4_m8);
                batch.set_bytes(0, &sp);
                batch.set_buffer(1, &self.af4_buf, l.gate_proj);
                batch.set_buffer(2, &self.af4_buf, l.up_proj);
                batch.set_buffer(3, &self.block_conv_in, 0);
                batch.set_buffer(4, &self.block_ffn_hid, 0);
                batch.dispatch(((DFLASH2_INTER + 15) / 16, 1, 1), (128, 1, 1));
                self.encode_af4_small(batch, l.down_proj, &self.block_ffn_hid, 0, &self.block_delta, DFLASH2_BLOCK, N_EMBD, DFLASH2_INTER);
            }
        });
        let sub = DraftVocabRange::SUBSET;
        let sub_cols = sub.n_cols();
        let sub_chunks = (sub_cols + 511) / 512;
        let t_head_full = time_group(&|batch| {
            let hp = GemmQ6SubsetParams {
                m: k_draft as u32,
                n_cols: VOCAB_UNPADDED as u32,
                k: N_EMBD as u32,
                leading: VOCAB_UNPADDED as u32,
                trailing: VOCAB_UNPADDED as u32,
            };
            batch.set_pipeline(target.gemm_q6_k_multi_subset_pipeline());
            batch.set_bytes(0, &hp);
            batch.set_buffer(1, target.weights_buf(), target.output_weight_offset());
            batch.set_buffer(2, &self.block_normed, 0);
            batch.set_buffer(3, &self.base_logits, 0);
            batch.dispatch(((VOCAB_UNPADDED + 15) / 16, 1, 1), (128, 1, 1));
        });
        let t_head_sub = time_group(&|batch| {
            let hp = GemmQ6SubsetParams {
                m: k_draft as u32,
                n_cols: sub_cols as u32,
                k: N_EMBD as u32,
                leading: sub.leading as u32,
                trailing: sub.trailing as u32,
            };
            batch.set_pipeline(target.gemm_q6_k_multi_subset_pipeline());
            batch.set_bytes(0, &hp);
            batch.set_buffer(1, target.weights_buf(), target.output_weight_offset());
            batch.set_buffer(2, &self.block_normed, 0);
            batch.set_buffer(3, &self.base_logits, 0);
            batch.dispatch(((sub_cols + 15) / 16, 1, 1), (128, 1, 1));
        });
        let t_selector = time_group(&|batch| {
            self.encode_af4_small(batch, self.sel_hidden_proj, &self.block_normed, 0, &self.sel_h_proj, k_draft, DFLASH2_SEL_RANK, N_EMBD);
            let s1_p = Dflash2TopkStage1Params {
                n_cols: sub_cols as u32,
                n_chunks: sub_chunks as u32,
                leading: sub.leading as u32,
                trailing: sub.trailing as u32,
            };
            batch.set_pipeline(&self.pipes.topk16_stage1);
            batch.set_bytes(0, &s1_p);
            batch.set_buffer(1, &self.base_logits, 0);
            batch.set_buffer(2, &self.topk_part_val, 0);
            batch.set_buffer(3, &self.topk_part_idx, 0);
            batch.dispatch((sub_chunks, k_draft, 1), (256, 1, 1));
            let s2_p = Dflash2TopkStage2Params { n_cand: (sub_chunks * DFLASH2_SEL_TOP_K) as u32 };
            batch.set_pipeline(&self.pipes.topk16_stage2);
            batch.set_bytes(0, &s2_p);
            batch.set_buffer(1, &self.topk_part_val, 0);
            batch.set_buffer(2, &self.topk_part_idx, 0);
            batch.set_buffer(3, &self.cand_ids, 0);
            batch.set_buffer(4, &self.unary_logits, 0);
            batch.dispatch((1, k_draft, 1), (256, 1, 1));
            let sel_p = Dflash2SelectorParams { k_draft: k_draft as u32, anchor_tok: 149862, cap: LOGIT_SOFTCAP, temperature: 0.0 };
            batch.set_pipeline(&self.pipes.selector_walk);
            batch.set_bytes(0, &sel_p);
            batch.set_buffer(1, &self.sel_h_proj, 0);
            batch.set_buffer(2, &self.cand_ids, 0);
            batch.set_buffer(3, &self.unary_logits, 0);
            batch.set_buffer(4, &self.st_buf, self.pred_codebook);
            batch.set_buffer(5, &self.st_buf, self.succ_codebook);
            batch.set_buffer(6, &self.sel_uniforms, 0);
            batch.set_buffer(7, &self.draft_tokens, 0);
            batch.set_buffer(8, &self.draft_probs, 0);
            batch.set_buffer(9, &self.q_rows, 0);
            batch.dispatch((1, 1, 1), (256, 1, 1));
        });

        println!("\n=== DFlash2 Draft Breakdown (k_draft={k_draft}, AF4G64) ===");
        println!("  Full draft_block:    {:6.2} ms (AF4 weights {:.1} MiB)", full_ms, (self.af4_buf.len() as f64) / (1024.0 * 1024.0));
        println!("  5-layer AF4 matmuls: {:6.2} ms", t_backbone);
        println!("  lm_head Q6K (sub):   {:6.2} ms (full: {:5.2} ms)", t_head_sub, t_head_full);
        println!("  Top16 + Selector:    {:6.2} ms", t_selector);
        Ok(())
    }

    /// Prefill `prompt` on the target model and seed DFlash2's 5-layer context KV cache.
    pub fn prefill_pair(
        &mut self,
        target: &mut InklingModel,
        prompt: &[u32],
    ) -> Result<(u32, f64, f64), String> {
        let mut inject_s = 0.0;
        let (first_tok, target_s) =
            target.prefill_tokens_with_hook_window(prompt, DFLASH2_SWA_WINDOW, |tgt, pos0, len| {
                inject_s += self.inject_context(tgt, pos0, len, len)?;
                Ok(())
            })?;
        Ok((first_tok, target_s, inject_s))
    }

    /// Prefill mixed text and vision embedding segments on `target` while seeding DFlash2's context KV cache.
    pub fn prefill_pair_segments(
        &mut self,
        target: &mut InklingModel,
        segments: &[crate::model::PromptSegment<'_>],
    ) -> Result<(u32, f64, f64), String> {
        let mut inject_s = 0.0;
        let (first_tok, target_s) = target.prefill_segments_with_hook_window(
            segments,
            DFLASH2_SWA_WINDOW,
            |tgt, pos0, len| {
                inject_s += self.inject_context(tgt, pos0, len, len)?;
                Ok(())
            },
        )?;
        Ok((first_tok, target_s, inject_s))
    }

    /// Generate `n_gen` greedy tokens using DFlash2 (with optional Prompt Lookup Decoding cascade).
    #[allow(clippy::too_many_arguments)]
    pub fn generate_greedy(
        &mut self,
        target: &mut InklingModel,
        prompt_history: &[u32],
        first_tok: u32,
        n_gen: usize,
        k_max: usize,
        p_stop: f32,
        use_pld: bool,
    ) -> Result<(Vec<u32>, SpecDecodeStats), String> {
        let mut out = Vec::with_capacity(n_gen);
        let stats = self.generate_greedy_stream(
            target,
            prompt_history,
            first_tok,
            n_gen,
            k_max,
            p_stop,
            use_pld,
            |tok| {
                out.push(tok);
                Ok(true)
            },
        )?;
        Ok((out, stats))
    }

    /// Stream greedy tokens via unified DFlash2 + suffix-automaton verification trees, calling `on_token(tok)` after each commit.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_greedy_stream<F>(
        &mut self,
        target: &mut InklingModel,
        prompt_history: &[u32],
        first_tok: u32,
        n_gen: usize,
        k_max: usize,
        p_stop: f32,
        use_pld: bool,
        on_token: F,
    ) -> Result<SpecDecodeStats, String>
    where
        F: FnMut(u32) -> Result<bool, String>,
    {
        self.generate_greedy_stream_constrained(
            target,
            prompt_history,
            first_tok,
            n_gen,
            k_max,
            p_stop,
            use_pld,
            None,
            None,
            on_token,
        )
    }

    /// Stream greedy tokens with optional JSON-Schema tool-call grammar enforcement inside tool payloads.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_greedy_stream_constrained<F>(
        &mut self,
        target: &mut InklingModel,
        prompt_history: &[u32],
        first_tok: u32,
        n_gen: usize,
        k_max: usize,
        p_stop: f32,
        use_pld: bool,
        vocab: Option<&Vocab>,
        mut grammar: Option<&mut ToolCallGrammar>,
        mut on_token: F,
    ) -> Result<SpecDecodeStats, String>
    where
        F: FnMut(u32) -> Result<bool, String>,
    {
        let mut stats = SpecDecodeStats::default();
        if n_gen == 0 {
            return Ok(stats);
        }
        let mut history = Vec::with_capacity(prompt_history.len() + n_gen);
        history.extend_from_slice(prompt_history);
        history.push(first_tok);

        let mut lookup = LookupIndex::new();
        if use_pld {
            lookup.append(&history);
        }

        if let (Some(v), Some(g)) = (vocab, grammar.as_deref_mut()) {
            g.observe_token(v, first_tok);
        }
        let mut produced = 1usize;
        if !on_token(first_tok)? {
            stats.tokens_generated = produced;
            return Ok(stats);
        }
        let mut cur_tok = first_tok;
        let dynamic_budget = p_stop > 0.0;
        let mut prefetched: Option<(usize, f64)> = None;

        while produced < n_gen {
            let remaining = n_gen - produced;
            let pos0 = target.pos();
            let max_rows = target.max_ctx().saturating_sub(pos0).min(MAX_VERIFY_TOKENS);
            let max_depth = remaining.saturating_sub(1).min(max_rows.saturating_sub(1));
            let k_run = k_max.min(DFLASH2_MAX_DRAFT).min(max_depth);

            if max_depth == 0 || k_run == 0 {
                prefetched = None;
                let (mut next_tok, tgt_s) = target.forward_token_capture(cur_tok, true)?;
                if let (Some(v), Some(g)) = (vocab, grammar.as_deref_mut()) {
                    if g.is_active() && !g.accepts_token(v, next_tok) {
                        next_tok = g.select_valid_greedy(v, target.logits());
                    }
                    g.observe_token(v, next_tok);
                }
                stats.target_gpu_s += tgt_s;
                stats.single_calls += 1;
                self.step_costs.observe_verify(1, pos0, tgt_s);
                stats.inject_gpu_s += self.inject_context(target, pos0, 1, 1)?;
                history.push(next_tok);
                if use_pld {
                    lookup.push(next_tok);
                }
                produced += 1;
                if !on_token(next_tok)? {
                    break;
                }
                cur_tok = next_tok;
                continue;
            }

            let match_len = if use_pld { lookup.last_match().length } else { 0 };
            let chain_owned: Vec<u32> = if use_pld && match_len >= LookupIndex::MIN_MATCH {
                lookup.proposals(max_depth).to_vec()
            } else {
                Vec::new()
            };

            let pure_pld_m = if use_pld
                && dynamic_budget
                && match_len >= 6
                && chain_owned.len() >= 4
                && self
                    .lookup_acc
                    .rate(false, match_len, 0, LookupAgreement::Unknown)
                    >= 0.80
            {
                let mut best_m = 0usize;
                let mut best_rate = 0.0f64;
                let mut surv = 1.0f64;
                let mut exp_toks = 1.0f64;
                for (d, _) in chain_owned.iter().enumerate() {
                    let r = self
                        .lookup_acc
                        .rate(false, match_len, d as u32, LookupAgreement::Unknown)
                        as f64;
                    surv *= r;
                    exp_toks += surv;
                    let m = d + 2;
                    let rate = exp_toks / self.step_costs.verify_ms(m, pos0);
                    if rate > best_rate {
                        best_rate = rate;
                        best_m = m;
                    }
                }
                if best_m >= 5 { Some(best_m) } else { None }
            } else {
                None
            };

            if let Some(m_pld) = pure_pld_m {
                prefetched = None;
                let k_pld = m_pld - 1;
                let mut tokens = Vec::with_capacity(m_pld);
                tokens.push(cur_tok);
                tokens.extend_from_slice(&chain_owned[..k_pld]);
                let rows = TreeRow::chain(m_pld);
                let (preds, tgt_s) = target.forward_verify_tree(&tokens, &rows)?;
                stats.target_gpu_s += tgt_s;
                stats.verify_calls += 1;
                stats.total_drafted += k_pld;

                let v_logits = target.verify_logits();
                let mut n_accepted = 0usize;
                let bonus_tok = loop {
                    let mut pred = preds[n_accepted];
                    if let (Some(v), Some(g)) = (vocab, grammar.as_deref_mut()) {
                        if g.is_active() && !g.accepts_token(v, pred) {
                            let row = &v_logits[n_accepted * VOCAB_UNPADDED..(n_accepted + 1) * VOCAB_UNPADDED];
                            pred = g.select_valid_greedy(v, row);
                        }
                        g.observe_token(v, pred);
                    }
                    if n_accepted < k_pld && pred == chain_owned[n_accepted] {
                        n_accepted += 1;
                    } else {
                        break pred;
                    }
                };
                stats.total_accepted += n_accepted;
                stats.pld_calls += 1;
                stats.pld_accepted += n_accepted;

                let mut path_rows: Vec<usize> = (0..=n_accepted).collect();
                let mut stopped = false;
                let mut actual_keep = 0usize;
                for &tok in &chain_owned[..n_accepted] {
                    actual_keep += 1;
                    history.push(tok);
                    lookup.push(tok);
                    produced += 1;
                    if !on_token(tok)? {
                        stopped = true;
                        break;
                    }
                }
                if !stopped {
                    actual_keep = path_rows.len();
                    history.push(bonus_tok);
                    lookup.push(bonus_tok);
                    produced += 1;
                    if !on_token(bonus_tok)? {
                        stopped = true;
                    }
                }
                path_rows.truncate(actual_keep);
                if actual_keep > 0 {
                    let batch = target.metal_ctx().begin_batch()?;
                    target.encode_commit_verify_tree(&batch, m_pld, &path_rows);
                    self.encode_inject_context_path(&batch, target, pos0, &path_rows, m_pld);
                    let pending = batch.commit_async();
                    let agreements = vec![LookupAgreement::Unknown; k_pld];
                    self.lookup_acc
                        .observe(false, match_len, &agreements, n_accepted);
                    self.step_costs.observe_verify(m_pld, pos0, tgt_s);
                    stats.inject_gpu_s += pending.wait().gpu_seconds;
                    target.finish_commit_verify_tree(m_pld, actual_keep);
                    self.finish_inject_context(pos0, actual_keep);
                }
                if stopped {
                    break;
                }
                cur_tok = bonus_tok;
                continue;
            }

            let dft_s = if let Some((_, pf_s)) = prefetched.take().filter(|&(pf_k, _)| pf_k == k_run) {
                pf_s
            } else {
                let vocab_r = DraftVocabRange::select(&history, cur_tok);
                let s = self.draft_block_lattice_vocab(target, pos0, cur_tok, k_run, vocab_r)?;
                stats.draft_gpu_s += s;
                self.step_costs.observe_draft(s);
                s
            };

            let cand_copy = self.cand_ids.as_slice::<u32>()[..k_run * DFLASH2_SEL_TOP_K].to_vec();
            let lat_copy = self.lattice_probs.as_slice::<f32>()
                [..k_run * DFLASH2_SEL_TOP_K * DFLASH2_SEL_TOP_K]
                .to_vec();
            let tree_cap = if !dynamic_budget && !use_pld {
                (1 + k_run).min(max_rows)
            } else {
                max_rows
            };
            let tree = build_verify_tree(
                cur_tok,
                &cand_copy,
                &lat_copy,
                k_run,
                &chain_owned,
                match_len,
                &self.lookup_acc,
                &self.verify_budget,
                max_depth,
                tree_cap,
            );
            let m = if dynamic_budget {
                self.step_costs
                    .choose_tree_rows(&tree, dft_s * 1e3, pos0)
            } else {
                tree.rows.len()
            };

            if m <= 1 {
                let (mut next_tok, tgt_s) = target.forward_token_capture(cur_tok, true)?;
                if let (Some(v), Some(g)) = (vocab, grammar.as_deref_mut()) {
                    if g.is_active() && !g.accepts_token(v, next_tok) {
                        next_tok = g.select_valid_greedy(v, target.logits());
                    }
                    g.observe_token(v, next_tok);
                }
                stats.target_gpu_s += tgt_s;
                stats.single_calls += 1;
                self.step_costs.observe_verify(1, pos0, tgt_s);
                self.verify_budget.observe_tree(&tree, &[next_tok]);
                stats.inject_gpu_s += self.inject_context(target, pos0, 1, 1)?;
                history.push(next_tok);
                if use_pld {
                    lookup.push(next_tok);
                }
                produced += 1;
                if !on_token(next_tok)? {
                    break;
                }
                cur_tok = next_tok;
                continue;
            }

            let (preds, tgt_s) = target.forward_verify_tree(&tree.tokens[..m], &tree.rows[..m])?;
            stats.target_gpu_s += tgt_s;
            stats.verify_calls += 1;
            stats.total_drafted += m - 1;

            let v_logits = target.verify_logits();
            let mut path_rows = Vec::with_capacity(m);
            let mut accepted_tokens = Vec::with_capacity(m);
            let mut selections = Vec::with_capacity(m);
            let mut cur_row = 0usize;
            loop {
                path_rows.push(cur_row);
                let mut pred = preds[cur_row];
                if let (Some(v), Some(g)) = (vocab, grammar.as_deref_mut()) {
                    if g.is_active() && !g.accepts_token(v, pred) {
                        let row = &v_logits[cur_row * VOCAB_UNPADDED..(cur_row + 1) * VOCAB_UNPADDED];
                        pred = g.select_valid_greedy(v, row);
                    }
                    g.observe_token(v, pred);
                }
                selections.push(pred);
                if let Some(child_row) = ((cur_row + 1)..m).find(|&r| {
                    tree.rows[r].parent as usize == cur_row && tree.tokens[r] == pred
                }) {
                    accepted_tokens.push(pred);
                    cur_row = child_row;
                } else {
                    break;
                }
            }
            let bonus_tok = *selections.last().unwrap();
            let n_accepted = accepted_tokens.len();
            stats.total_accepted += n_accepted;

            let mut stopped = false;
            let mut actual_keep = 0usize;
            for &tok in &accepted_tokens {
                actual_keep += 1;
                history.push(tok);
                if use_pld {
                    lookup.push(tok);
                }
                if produced < n_gen {
                    produced += 1;
                    if !on_token(tok)? {
                        stopped = true;
                        break;
                    }
                }
            }
            if !stopped {
                actual_keep = path_rows.len();
                history.push(bonus_tok);
                if use_pld {
                    lookup.push(bonus_tok);
                }
                if produced < n_gen {
                    produced += 1;
                    if !on_token(bonus_tok)? {
                        stopped = true;
                    }
                }
            }
            path_rows.truncate(actual_keep);

            let next_pos0 = pos0 + actual_keep;
            let next_remaining = n_gen.saturating_sub(produced);
            let next_max_rows = target.max_ctx().saturating_sub(next_pos0).min(MAX_VERIFY_TOKENS);
            let next_max_depth = next_remaining
                .saturating_sub(1)
                .min(next_max_rows.saturating_sub(1));
            let next_k_run = k_max.min(DFLASH2_MAX_DRAFT).min(next_max_depth);
            let next_maybe_pld = use_pld
                && dynamic_budget
                && lookup.last_match().length >= 6
                && lookup.proposals(next_max_depth).len() >= 4;
            let do_prefetch = !stopped
                && produced < n_gen
                && actual_keep > 0
                && next_k_run > 0
                && !next_maybe_pld;

            if actual_keep > 0 {
                let batch = target.metal_ctx().begin_batch()?;
                target.encode_commit_verify_tree(&batch, m, &path_rows);
                self.encode_inject_context_path(&batch, target, pos0, &path_rows, m);
                if do_prefetch {
                    let next_vocab = DraftVocabRange::select(&history, bonus_tok);
                    self.encode_draft_block_lattice_vocab(
                        &batch,
                        target,
                        next_pos0,
                        bonus_tok,
                        next_k_run,
                        next_vocab,
                    );
                }
                let pending = batch.commit_async();

                self.verify_budget.observe_tree(&tree, &selections);
                self.step_costs.observe_verify(m, pos0, tgt_s);
                if !chain_owned.is_empty() {
                    let mut verified_agreements = Vec::new();
                    let mut chain_accepted = 0usize;
                    let mut crow = 0usize;
                    for (d, &ctok) in chain_owned.iter().enumerate() {
                        if let Some(next_r) = ((crow + 1)..m).find(|&r| {
                            tree.rows[r].parent as usize == crow && tree.tokens[r] == ctok
                        }) {
                            verified_agreements
                                .push(chain_token_agreement(&cand_copy, k_run, d, ctok));
                            if d < selections.len() && selections[d] == ctok {
                                chain_accepted += 1;
                                crow = next_r;
                            } else {
                                break;
                            }
                        } else {
                            break;
                        }
                    }
                    if !verified_agreements.is_empty() {
                        stats.pld_calls += 1;
                        stats.pld_accepted += chain_accepted;
                        self.lookup_acc
                            .observe(false, match_len, &verified_agreements, chain_accepted);
                    }
                }

                let fused_s = pending.wait().gpu_seconds;
                target.finish_commit_verify_tree(m, actual_keep);
                self.finish_inject_context(pos0, actual_keep);
                if do_prefetch {
                    stats.draft_gpu_s += fused_s;
                    self.step_costs.observe_draft(fused_s);
                    prefetched = Some((next_k_run, fused_s));
                } else {
                    stats.inject_gpu_s += fused_s;
                }
            }
            if stopped {
                break;
            }
            cur_tok = bonus_tok;
        }

        stats.tokens_generated = produced;
        Ok(stats)
    }

    /// Stream exact lossless stochastic speculative decoding (`temperature > 0`) using DFlash2 selector probabilities.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_sampled_stream<F>(
        &mut self,
        target: &mut InklingModel,
        sampler: &mut Sampler,
        first_tok: u32,
        n_gen: usize,
        k_max: usize,
        on_token: F,
    ) -> Result<SpecDecodeStats, String>
    where
        F: FnMut(u32) -> Result<bool, String>,
    {
        self.generate_sampled_stream_constrained(
            target,
            sampler,
            first_tok,
            n_gen,
            k_max,
            None,
            None,
            on_token,
        )
    }

    /// Stream stochastic speculative decoding with optional JSON-Schema tool-call grammar enforcement.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_sampled_stream_constrained<F>(
        &mut self,
        target: &mut InklingModel,
        sampler: &mut Sampler,
        first_tok: u32,
        n_gen: usize,
        k_max: usize,
        vocab: Option<&Vocab>,
        mut grammar: Option<&mut ToolCallGrammar>,
        mut on_token: F,
    ) -> Result<SpecDecodeStats, String>
    where
        F: FnMut(u32) -> Result<bool, String>,
    {
        let mut stats = SpecDecodeStats::default();
        if n_gen == 0 {
            return Ok(stats);
        }
        if let (Some(v), Some(g)) = (vocab, grammar.as_deref_mut()) {
            g.observe_token(v, first_tok);
        }
        let mut produced = 1usize;
        if !on_token(first_tok)? {
            stats.tokens_generated = produced;
            return Ok(stats);
        }
        let mut cur_tok = first_tok;
        let mut recent = vec![first_tok];
        let temp = sampler.temperature().max(1.0e-5);
        let mut target_probs = vec![0.0f32; VOCAB_UNPADDED];

        while produced < n_gen {
            let remaining = n_gen - produced;
            let max_room = target.max_ctx().saturating_sub(target.pos() + 1);
            let k_run = k_max.min(DFLASH2_MAX_DRAFT).min(remaining).min(max_room);
            if k_run == 0 {
                let pos0 = target.pos();
                let (_, tgt_s) = target.forward_token_capture(cur_tok, true)?;
                stats.target_gpu_s += tgt_s;
                stats.single_calls += 1;
                stats.inject_gpu_s += self.inject_context(target, pos0, 1, 1)?;
                let next_tok = match (vocab, grammar.as_deref_mut()) {
                    (Some(v), Some(g)) if g.is_active() => {
                        let t = g.select_valid_sampled(v, target.logits(), sampler);
                        g.observe_token(v, t);
                        t
                    }
                    (Some(v), Some(g)) => {
                        let t = sampler.sample(target.logits());
                        g.observe_token(v, t);
                        t
                    }
                    _ => sampler.sample(target.logits()),
                };
                recent.push(next_tok);
                produced += 1;
                if !on_token(next_tok)? {
                    break;
                }
                cur_tok = next_tok;
                continue;
            }

            let pos0 = target.pos();
            let mut draft_u = [0.0f32; DFLASH2_MAX_DRAFT];
            for u in &mut draft_u[..k_run] {
                *u = sampler.next_uniform();
            }
            let vocab_r = DraftVocabRange::select(&recent, cur_tok);
            let (cand_toks, _, dft_s) =
                self.draft_block_sampled_vocab(target, pos0, cur_tok, k_run, temp, &draft_u, vocab_r)?;
            stats.draft_gpu_s += dft_s;

            let (cids_all, q_all) = self.last_candidates(k_run);
            let cids_copy = cids_all.to_vec();
            let q_copy = q_all.to_vec();

            let mut verify_batch = Vec::with_capacity(1 + k_run);
            verify_batch.push(cur_tok);
            verify_batch.extend_from_slice(&cand_toks);
            let m = verify_batch.len();

            let (_, tgt_s) = target.forward_verify_batch(&verify_batch)?;
            stats.target_gpu_s += tgt_s;
            stats.verify_calls += 1;
            stats.total_drafted += k_run;

            let v_logits = target.verify_logits();
            let mut n_accepted = 0usize;
            let mut bonus_tok = 0u32;
            let mut rejected = false;

            for step in 0..k_run {
                let row = &v_logits[step * VOCAB_UNPADDED..(step + 1) * VOCAB_UNPADDED];
                let dt = cand_toks[step];
                if let (Some(v), Some(g)) = (vocab, grammar.as_deref_mut()) {
                    if g.is_active() && !g.accepts_token(v, dt) {
                        bonus_tok = g.select_valid_sampled(v, row, sampler);
                        g.observe_token(v, bonus_tok);
                        rejected = true;
                        break;
                    }
                }
                sampler.filtered_probs_into(row, &mut target_probs);
                let p_x = target_probs[dt as usize];
                let row_cids = &cids_copy[step * DFLASH2_SEL_TOP_K..(step + 1) * DFLASH2_SEL_TOP_K];
                let row_q = &q_copy[step * DFLASH2_SEL_TOP_K..(step + 1) * DFLASH2_SEL_TOP_K];
                let q_x = row_cids
                    .iter()
                    .position(|&c| c == dt)
                    .map(|idx| row_q[idx])
                    .unwrap_or(0.0);

                let accept_p = if q_x <= 0.0 {
                    if p_x > 0.0 { 1.0 } else { 0.0 }
                } else {
                    (p_x / q_x).min(1.0)
                };
                if sampler.next_uniform() < accept_p {
                    if let (Some(v), Some(g)) = (vocab, grammar.as_deref_mut()) {
                        g.observe_token(v, dt);
                    }
                    n_accepted += 1;
                } else {
                    if let (Some(v), Some(g)) = (vocab, grammar.as_deref_mut()) {
                        if g.is_active() {
                            bonus_tok = g.select_valid_sampled(v, row, sampler);
                            g.observe_token(v, bonus_tok);
                            rejected = true;
                            break;
                        }
                    }
                    for (&cid, &qv) in row_cids.iter().zip(row_q.iter()) {
                        let idx = cid as usize;
                        if idx < VOCAB_UNPADDED {
                            target_probs[idx] = (target_probs[idx] - qv).max(0.0);
                        }
                    }
                    bonus_tok = sampler.sample_from_weights(&target_probs);
                    if let (Some(v), Some(g)) = (vocab, grammar.as_deref_mut()) {
                        g.observe_token(v, bonus_tok);
                    }
                    rejected = true;
                    break;
                }
            }
            if !rejected {
                let bonus_row = &v_logits[k_run * VOCAB_UNPADDED..(k_run + 1) * VOCAB_UNPADDED];
                bonus_tok = match (vocab, grammar.as_deref_mut()) {
                    (Some(v), Some(g)) if g.is_active() => {
                        let t = g.select_valid_sampled(v, bonus_row, sampler);
                        g.observe_token(v, t);
                        t
                    }
                    (Some(v), Some(g)) => {
                        let t = sampler.sample(bonus_row);
                        g.observe_token(v, t);
                        t
                    }
                    _ => sampler.sample(bonus_row),
                };
            }
            stats.total_accepted += n_accepted;

            let n_keep = n_accepted + 1;
            let mut stopped = false;
            let mut actual_keep = 0usize;
            for &tok in &cand_toks[..n_accepted] {
                actual_keep += 1;
                recent.push(tok);
                if produced < n_gen {
                    produced += 1;
                    if !on_token(tok)? {
                        stopped = true;
                        break;
                    }
                }
            }
            if !stopped {
                actual_keep = n_keep;
                recent.push(bonus_tok);
                if produced < n_gen {
                    produced += 1;
                    if !on_token(bonus_tok)? {
                        stopped = true;
                    }
                }
            }
            if actual_keep > 0 {
                let mut lin_path = [0usize; MAX_VERIFY_TOKENS];
                for (i, slot) in lin_path.iter_mut().take(actual_keep).enumerate() {
                    *slot = i;
                }
                let batch = target.metal_ctx().begin_batch()?;
                target.encode_commit_verify_tree(&batch, m, &lin_path[..actual_keep]);
                self.encode_inject_context_inner(&batch, target, pos0, actual_keep, m, false);
                stats.inject_gpu_s += batch.commit_and_wait().gpu_seconds;
                target.finish_commit_verify_tree(m, actual_keep);
                self.finish_inject_context(pos0, actual_keep);
            }
            if stopped {
                break;
            }
            cur_tok = bonus_tok;
        }

        stats.tokens_generated = produced;
        Ok(stats)
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_rms_norm(
        &self,
        batch: &CommandBatch,
        target: &InklingModel,
        src: &MetalBuffer,
        src_off: usize,
        weight_off: usize,
        dst: &MetalBuffer,
        n_rows: usize,
    ) {
        let params = RmsNormParams {
            d: N_EMBD as u32,
            n_rows: n_rows as u32,
            eps: RMS_EPS,
            has_weight: 1,
        };
        batch.set_pipeline(target.rms_norm_pipeline());
        batch.set_bytes(0, &params);
        batch.set_buffer(1, src, src_off);
        batch.set_buffer(2, &self.af4_buf, weight_off);
        batch.set_buffer(3, dst, 0);
        batch.dispatch((n_rows, 1, 1), (128, 1, 1));
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_grouped_conv(
        &self,
        batch: &CommandBatch,
        x: &MetalBuffer,
        delta: &MetalBuffer,
        base_off: usize,
        out: &MetalBuffer,
        side: u32,
        add_res: bool,
    ) {
        let params = Dflash2ConvParams {
            d: N_EMBD as u32,
            block_size: DFLASH2_BLOCK as u32,
            side,
            add_res: u32::from(add_res),
        };
        batch.set_pipeline(&self.pipes.grouped_conv);
        batch.set_bytes(0, &params);
        batch.set_buffer(1, x, 0);
        batch.set_buffer(2, delta, 0);
        batch.set_buffer(3, &self.af4_buf, base_off);
        batch.set_buffer(4, out, 0);
        batch.dispatch(((N_EMBD + 63) / 64, DFLASH2_BLOCK, 1), (64, 1, 1));
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_af4_small(
        &self,
        batch: &CommandBatch,
        w_off: usize,
        x: &MetalBuffer,
        x_off: usize,
        dst: &MetalBuffer,
        m: usize,
        n: usize,
        k: usize,
    ) {
        let params = Dflash2GemmParams {
            m: m as u32,
            n: n as u32,
            k: k as u32,
        };
        batch.set_pipeline(&self.pipes.gemm_af4_small);
        batch.set_bytes(0, &params);
        batch.set_buffer(1, &self.af4_buf, w_off);
        batch.set_buffer(2, x, x_off);
        batch.set_buffer(3, dst, 0);
        batch.dispatch(((n + 15) / 16, 1, 1), (128, 1, 1));
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_af4_matmul(
        &self,
        batch: &CommandBatch,
        w_off: usize,
        x: &MetalBuffer,
        x_off: usize,
        dst: &MetalBuffer,
        m: usize,
        n: usize,
        k: usize,
    ) {
        if m <= 8 {
            self.encode_af4_small(batch, w_off, x, x_off, dst, m, n, k);
        } else {
            let params = Dflash2GemmParams {
                m: m as u32,
                n: n as u32,
                k: k as u32,
            };
            batch.set_pipeline(&self.pipes.gemm_af4_tiled);
            batch.set_bytes(0, &params);
            batch.set_buffer(1, &self.af4_buf, w_off);
            batch.set_buffer(2, x, x_off);
            batch.set_buffer(3, dst, 0);
            batch.dispatch(((n + 31) / 32, (m + 31) / 32, 1), (128, 1, 1));
        }
    }
}
