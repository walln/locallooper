use std::path::Path;

use crate::gguf::{GgmlType, GgufFile};
use crate::grammar::ToolCallGrammar;
use crate::metal::{CommandBatch, ComputePipeline, MetalBuffer};
use crate::model::{
    HEAD_DIM, InklingModel, LOGIT_SOFTCAP, N_EMBD, N_HEAD, N_HEAD_KV, PREFILL_CHUNK, RMS_EPS,
    SWA_WINDOW, VOCAB_UNPADDED,
};
use crate::vocab::Vocab;

const DSPARK_SHADER_SRC: &str = include_str!("../shaders/dspark.metal");

const DSPARK_LAYERS: usize = 3;
const DSPARK_BLOCK: usize = 8;
const DSPARK_MAX_DRAFT: usize = 7;
const DSPARK_FFN_DIM: usize = 9216;
const DSPARK_MARKOV_RANK: usize = 256;
const DSPARK_ROPE_THETA: f32 = 1_000_000.0;
const DSPARK_W2_PARTIALS: usize = (VOCAB_UNPADDED + 31) / 32;

#[repr(C)]
#[derive(Clone, Copy)]
struct DsparkCtxMixParams {
    d: u32,
    m: u32,
    tap_stride: u32,
    tok_offset: u32,
    eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DsparkCtxKvParams {
    pos0: u32,
    m: u32,
    capacity: u32,
    is_swa: u32,
    eps: f32,
    rope_theta: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DsparkGemmParams {
    m: u32,
    n: u32,
    k: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DsparkQkRopeParams {
    pos0: u32,
    eps: f32,
    rope_theta: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DsparkAttnParams {
    pos0: u32,
    capacity: u32,
    is_swa: u32,
    scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DsparkMarkovJointParams {
    rank: u32,
    d: u32,
    step_row: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DsparkW2Params {
    vocab: u32,
    rank: u32,
    cap: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DsparkStage2Params {
    n_partials: u32,
    step_idx: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct RmsNormParams {
    d: u32,
    n_rows: u32,
    eps: f32,
    has_weight: u32,
}

struct DsparkLayerOffsets {
    ctx_mix: usize,
    ctx_norm: usize,
    attn_k_ctx: usize,
    attn_v_ctx: usize,
    attn_k_ctx_norm: usize,
    attn_norm: usize,
    wq: usize,
    wk: usize,
    wv: usize,
    wo: usize,
    attn_q_norm: usize,
    attn_k_norm: usize,
    ffn_norm: usize,
    ffn_gate: usize,
    ffn_up: usize,
    ffn_down: usize,
}

struct DsparkKvSlot {
    is_swa: bool,
    capacity: usize,
    k_offset: usize,
    v_offset: usize,
}

struct DsparkPipelines {
    ctx_mix_norm: ComputePipeline,
    ctx_kv_store: ComputePipeline,
    build_block_input: ComputePipeline,
    gemm_q8_small: ComputePipeline,
    swiglu_q8_m8: ComputePipeline,
    qk_norm_rope: ComputePipeline,
    block_attn: ComputePipeline,
    res_add: ComputePipeline,
    zero_f32: ComputePipeline,
    markov_joint_step: ComputePipeline,
    markov_gru_update: ComputePipeline,
    markov_w2_stage1: ComputePipeline,
    markov_stage2: ComputePipeline,
}

/// Compact prefix checkpoint of DSpark context KV cache and `f_rnn` state.
pub struct DsparkSnapshot {
    pub pos: usize,
    f_rnn: Vec<u8>,
    slots: Vec<(Vec<u8>, Vec<u8>)>,
}

impl DsparkSnapshot {
    /// Return host RAM footprint of this DSpark snapshot in bytes.
    pub fn host_bytes(&self) -> usize {
        let sb: usize = self.slots.iter().map(|(k, v)| k.len() + v.len()).sum();
        self.f_rnn.len() + sb
    }

    /// Serialize this DSpark snapshot into `out`.
    pub fn encode_bytes(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&(self.pos as u32).to_le_bytes());
        out.extend_from_slice(&(self.f_rnn.len() as u32).to_le_bytes());
        out.extend_from_slice(&self.f_rnn);
        out.extend_from_slice(&(self.slots.len() as u32).to_le_bytes());
        for (kb, vb) in &self.slots {
            out.extend_from_slice(&(kb.len() as u32).to_le_bytes());
            out.extend_from_slice(kb);
            out.extend_from_slice(&(vb.len() as u32).to_le_bytes());
            out.extend_from_slice(vb);
        }
    }

    /// Deserialize a DSpark snapshot from `data`.
    pub fn decode_bytes(data: &[u8]) -> Result<Self, String> {
        let mut c = 0usize;
        let read_u32 = |c: &mut usize| -> Result<usize, String> {
            if *c + 4 > data.len() {
                return Err("truncated DSpark snapshot".to_string());
            }
            let v = u32::from_le_bytes(data[*c..*c + 4].try_into().unwrap()) as usize;
            *c += 4;
            Ok(v)
        };
        let pos = read_u32(&mut c)?;
        let fr_len = read_u32(&mut c)?;
        if c + fr_len > data.len() {
            return Err("truncated DSpark f_rnn".to_string());
        }
        let f_rnn = data[c..c + fr_len].to_vec();
        c += fr_len;
        let n_slots = read_u32(&mut c)?;
        let mut slots = Vec::with_capacity(n_slots);
        for _ in 0..n_slots {
            let kl = read_u32(&mut c)?;
            if c + kl > data.len() {
                return Err("truncated DSpark slot K".to_string());
            }
            let kb = data[c..c + kl].to_vec();
            c += kl;
            let vl = read_u32(&mut c)?;
            if c + vl > data.len() {
                return Err("truncated DSpark slot V".to_string());
            }
            let vb = data[c..c + vl].to_vec();
            c += vl;
            slots.push((kb, vb));
        }
        if c != data.len() {
            return Err("trailing bytes in DSpark snapshot".to_string());
        }
        Ok(Self { pos, f_rnn, slots })
    }
}

/// Statistics collected across a speculative decoding run.
#[derive(Debug, Clone, Copy, Default)]
pub struct SpecDecodeStats {
    pub tokens_generated: usize,
    pub verify_calls: usize,
    pub single_calls: usize,
    pub total_drafted: usize,
    pub total_accepted: usize,
    pub pld_calls: usize,
    pub pld_accepted: usize,
    pub inject_gpu_s: f64,
    pub draft_gpu_s: f64,
    pub target_gpu_s: f64,
}

/// Native Metal DSpark speculative drafter sharing the target model's device and embeddings.
pub struct DsparkModel {
    _gguf: GgufFile,
    weights: MetalBuffer,
    pipes: DsparkPipelines,
    tok_norm: usize,
    mask_embd: usize,
    output_norm: usize,
    markov_ctx_mix: usize,
    markov_ctx_norm: usize,
    markov_w1: usize,
    markov_w2: usize,
    markov_w2_b: usize,
    joint_proj: usize,
    joint_proj_b: usize,
    layers: [DsparkLayerOffsets; DSPARK_LAYERS],
    kv_buf: MetalBuffer,
    kv_slots: [DsparkKvSlot; DSPARK_LAYERS],
    f_rnn: MetalBuffer,
    ctx_mixed: MetalBuffer,
    ctx_k_raw: MetalBuffer,
    ctx_v_raw: MetalBuffer,
    anchor_embd: MetalBuffer,
    block_cur: MetalBuffer,
    block_normed: MetalBuffer,
    block_q: MetalBuffer,
    block_k: MetalBuffer,
    block_v: MetalBuffer,
    block_attn_out: MetalBuffer,
    block_delta: MetalBuffer,
    block_ffn_hid: MetalBuffer,
    base_logits: MetalBuffer,
    markov_state: MetalBuffer,
    markov_joint: MetalBuffer,
    markov_latent: MetalBuffer,
    markov_prev_tok: MetalBuffer,
    markov_part_val: MetalBuffer,
    markov_part_idx: MetalBuffer,
    markov_part_se: MetalBuffer,
    draft_tokens: MetalBuffer,
    draft_probs: MetalBuffer,
}

fn require_dspark_tensor(gguf: &GgufFile, name: &str, expected: GgmlType) -> Result<usize, String> {
    let t = gguf.tensor(name)?;
    if t.ggml_type != expected {
        return Err(format!(
            "dspark tensor {name} has type {:?}, expected {:?}",
            t.ggml_type, expected
        ));
    }
    Ok(t.abs_offset)
}

impl DsparkModel {
    /// Load `dspark-Inkling-2-Mini-Q8_0.gguf` zero-copy onto the target model's Metal device.
    pub fn load(dspark_path: &Path, target: &InklingModel) -> Result<Self, String> {
        let gguf = GgufFile::open(dspark_path)?;
        let ctx = target.metal_ctx();
        let lib = ctx.compile_library(DSPARK_SHADER_SRC)?;
        let weights = ctx.buffer_from_mmap_no_copy(gguf.mmap())?;

        let pipes = DsparkPipelines {
            ctx_mix_norm: ctx.pipeline_from(&lib, "dspark_ctx_mix_norm_f32")?,
            ctx_kv_store: ctx.pipeline_from(&lib, "dspark_ctx_kv_store_f16")?,
            build_block_input: ctx.pipeline_from(&lib, "dspark_build_block_input")?,
            gemm_q8_small: ctx.pipeline_from(&lib, "dspark_gemm_q8_small")?,
            swiglu_q8_m8: ctx.pipeline_from(&lib, "dspark_swiglu_q8_m8")?,
            qk_norm_rope: ctx.pipeline_from(&lib, "dspark_qk_norm_rope_f32")?,
            block_attn: ctx.pipeline_from(&lib, "dspark_block_attn_f16")?,
            res_add: ctx.pipeline_from(&lib, "dspark_res_add_f32")?,
            zero_f32: ctx.pipeline_from(&lib, "dspark_zero_f32")?,
            markov_joint_step: ctx.pipeline_from(&lib, "dspark_markov_joint_step")?,
            markov_gru_update: ctx.pipeline_from(&lib, "dspark_markov_gru_update")?,
            markov_w2_stage1: ctx.pipeline_from(&lib, "dspark_markov_w2_stage1")?,
            markov_stage2: ctx.pipeline_from(&lib, "dspark_markov_stage2")?,
        };

        let tok_norm = require_dspark_tensor(&gguf, "token_embd_norm.weight", GgmlType::F32)?;
        let mask_embd = require_dspark_tensor(&gguf, "mask_embd.weight", GgmlType::Bf16)?;
        let output_norm = require_dspark_tensor(&gguf, "output_norm.weight", GgmlType::F32)?;
        let markov_ctx_mix = require_dspark_tensor(&gguf, "markov_ctx_mix.weight", GgmlType::F32)?;
        let markov_ctx_norm = require_dspark_tensor(&gguf, "markov_ctx_norm.weight", GgmlType::F32)?;
        let markov_w1 = require_dspark_tensor(&gguf, "markov_w1.weight", GgmlType::Bf16)?;
        let markov_w2 = require_dspark_tensor(&gguf, "markov_w2.weight", GgmlType::Bf16)?;
        let markov_w2_b = require_dspark_tensor(&gguf, "markov_w2.bias", GgmlType::F32)?;
        let joint_proj = require_dspark_tensor(&gguf, "joint_proj.weight", GgmlType::Bf16)?;
        let joint_proj_b = require_dspark_tensor(&gguf, "joint_proj.bias", GgmlType::F32)?;

        let swa_pattern = [true, false, true];
        let mut layers_vec = Vec::with_capacity(DSPARK_LAYERS);
        for il in 0..DSPARK_LAYERS {
            layers_vec.push(DsparkLayerOffsets {
                ctx_mix: require_dspark_tensor(&gguf, &format!("blk.{il}.ctx_mix.weight"), GgmlType::F32)?,
                ctx_norm: require_dspark_tensor(&gguf, &format!("blk.{il}.ctx_norm.weight"), GgmlType::F32)?,
                attn_k_ctx: require_dspark_tensor(&gguf, &format!("blk.{il}.attn_k_ctx.weight"), GgmlType::Q8_0)?,
                attn_v_ctx: require_dspark_tensor(&gguf, &format!("blk.{il}.attn_v_ctx.weight"), GgmlType::Q8_0)?,
                attn_k_ctx_norm: require_dspark_tensor(&gguf, &format!("blk.{il}.attn_k_ctx_norm.weight"), GgmlType::F32)?,
                attn_norm: require_dspark_tensor(&gguf, &format!("blk.{il}.attn_norm.weight"), GgmlType::F32)?,
                wq: require_dspark_tensor(&gguf, &format!("blk.{il}.attn_q.weight"), GgmlType::Q8_0)?,
                wk: require_dspark_tensor(&gguf, &format!("blk.{il}.attn_k.weight"), GgmlType::Q8_0)?,
                wv: require_dspark_tensor(&gguf, &format!("blk.{il}.attn_v.weight"), GgmlType::Q8_0)?,
                wo: require_dspark_tensor(&gguf, &format!("blk.{il}.attn_output.weight"), GgmlType::Q8_0)?,
                attn_q_norm: require_dspark_tensor(&gguf, &format!("blk.{il}.attn_q_norm.weight"), GgmlType::F32)?,
                attn_k_norm: require_dspark_tensor(&gguf, &format!("blk.{il}.attn_k_norm.weight"), GgmlType::F32)?,
                ffn_norm: require_dspark_tensor(&gguf, &format!("blk.{il}.ffn_norm.weight"), GgmlType::F32)?,
                ffn_gate: require_dspark_tensor(&gguf, &format!("blk.{il}.ffn_gate.weight"), GgmlType::Q8_0)?,
                ffn_up: require_dspark_tensor(&gguf, &format!("blk.{il}.ffn_up.weight"), GgmlType::Q8_0)?,
                ffn_down: require_dspark_tensor(&gguf, &format!("blk.{il}.ffn_down.weight"), GgmlType::Q8_0)?,
            });
        }
        let layers: [DsparkLayerOffsets; DSPARK_LAYERS] = layers_vec.try_into().ok().unwrap();

        let max_ctx = target.max_ctx();
        let mut kv_slots_vec = Vec::with_capacity(DSPARK_LAYERS);
        let mut kv_total = 0usize;
        for &is_swa in &swa_pattern {
            let capacity = if is_swa { SWA_WINDOW } else { max_ctx };
            let half_bytes = N_HEAD_KV * capacity * HEAD_DIM * 2;
            let k_offset = kv_total;
            let v_offset = kv_total + half_bytes;
            kv_total += 2 * half_bytes;
            kv_slots_vec.push(DsparkKvSlot {
                is_swa,
                capacity,
                k_offset,
                v_offset,
            });
        }
        let kv_slots: [DsparkKvSlot; DSPARK_LAYERS] = kv_slots_vec.try_into().ok().unwrap();
        let kv_buf = ctx.alloc_shared(kv_total)?;

        Ok(Self {
            _gguf: gguf,
            weights,
            pipes,
            tok_norm,
            mask_embd,
            output_norm,
            markov_ctx_mix,
            markov_ctx_norm,
            markov_w1,
            markov_w2,
            markov_w2_b,
            joint_proj,
            joint_proj_b,
            layers,
            kv_buf,
            kv_slots,
            f_rnn: ctx.alloc_shared(N_EMBD * 4)?,
            ctx_mixed: ctx.alloc_shared(PREFILL_CHUNK * N_EMBD * 4)?,
            ctx_k_raw: ctx.alloc_shared(PREFILL_CHUNK * N_HEAD_KV * HEAD_DIM * 4)?,
            ctx_v_raw: ctx.alloc_shared(PREFILL_CHUNK * N_HEAD_KV * HEAD_DIM * 4)?,
            anchor_embd: ctx.alloc_shared(N_EMBD * 4)?,
            block_cur: ctx.alloc_shared(DSPARK_BLOCK * N_EMBD * 4)?,
            block_normed: ctx.alloc_shared(DSPARK_BLOCK * N_EMBD * 4)?,
            block_q: ctx.alloc_shared(DSPARK_BLOCK * N_HEAD * HEAD_DIM * 4)?,
            block_k: ctx.alloc_shared(DSPARK_BLOCK * N_HEAD_KV * HEAD_DIM * 4)?,
            block_v: ctx.alloc_shared(DSPARK_BLOCK * N_HEAD_KV * HEAD_DIM * 4)?,
            block_attn_out: ctx.alloc_shared(DSPARK_BLOCK * N_HEAD * HEAD_DIM * 4)?,
            block_delta: ctx.alloc_shared(DSPARK_BLOCK * N_EMBD * 4)?,
            block_ffn_hid: ctx.alloc_shared(DSPARK_BLOCK * DSPARK_FFN_DIM * 4)?,
            base_logits: ctx.alloc_shared(DSPARK_MAX_DRAFT * VOCAB_UNPADDED * 4)?,
            markov_state: ctx.alloc_shared(DSPARK_MARKOV_RANK * 4)?,
            markov_joint: ctx.alloc_shared(3 * DSPARK_MARKOV_RANK * 4)?,
            markov_latent: ctx.alloc_shared(DSPARK_MARKOV_RANK * 4)?,
            markov_prev_tok: ctx.alloc_shared(4)?,
            markov_part_val: ctx.alloc_shared(DSPARK_W2_PARTIALS * 4)?,
            markov_part_idx: ctx.alloc_shared(DSPARK_W2_PARTIALS * 4)?,
            markov_part_se: ctx.alloc_shared(DSPARK_W2_PARTIALS * 4)?,
            draft_tokens: ctx.alloc_shared(DSPARK_MAX_DRAFT * 4)?,
            draft_probs: ctx.alloc_shared(DSPARK_MAX_DRAFT * 4)?,
        })
    }

    /// Return total DSpark KV cache allocation in bytes.
    pub fn kv_cache_bytes(&self) -> usize {
        self.kv_buf.len()
    }

    /// Capture a compact prefix checkpoint of DSpark context KV and `f_rnn` at `pos`.
    pub fn snapshot_prefix(&self, pos: usize) -> DsparkSnapshot {
        let kv = self.kv_buf.as_slice::<u8>();
        let f_rnn = self.f_rnn.as_slice::<u8>().to_vec();
        let row_b = HEAD_DIM * 2;
        let mut slots = Vec::with_capacity(DSPARK_LAYERS);
        for slot in &self.kv_slots {
            let n_pos = if slot.is_swa {
                pos.min(slot.capacity)
            } else {
                pos
            };
            let head_stride = slot.capacity * row_b;
            let copy_b = n_pos * row_b;
            let mut kb = Vec::with_capacity(N_HEAD_KV * copy_b);
            let mut vb = Vec::with_capacity(N_HEAD_KV * copy_b);
            for h in 0..N_HEAD_KV {
                let ks = slot.k_offset + h * head_stride;
                let vs = slot.v_offset + h * head_stride;
                kb.extend_from_slice(&kv[ks..ks + copy_b]);
                vb.extend_from_slice(&kv[vs..vs + copy_b]);
            }
            slots.push((kb, vb));
        }
        DsparkSnapshot { pos, f_rnn, slots }
    }

    /// Restore DSpark context KV and `f_rnn` from a prior prefix snapshot.
    pub fn restore_prefix(&mut self, snap: &DsparkSnapshot) {
        self.f_rnn
            .as_mut_slice::<u8>()
            .copy_from_slice(&snap.f_rnn);
        let kv = self.kv_buf.as_mut_slice::<u8>();
        let row_b = HEAD_DIM * 2;
        for (slot, (kb, vb)) in self.kv_slots.iter().zip(snap.slots.iter()) {
            let n_pos = if slot.is_swa {
                snap.pos.min(slot.capacity)
            } else {
                snap.pos
            };
            let head_stride = slot.capacity * row_b;
            let copy_b = n_pos * row_b;
            for h in 0..N_HEAD_KV {
                let ks = slot.k_offset + h * head_stride;
                let vs = slot.v_offset + h * head_stride;
                kv[ks..ks + copy_b].copy_from_slice(&kb[h * copy_b..(h + 1) * copy_b]);
                kv[vs..vs + copy_b].copy_from_slice(&vb[h * copy_b..(h + 1) * copy_b]);
            }
        }
    }

    /// Profile per-stage GPU times for one DSpark draft block of `k_draft` tokens.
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

        let q_dim = N_HEAD * HEAD_DIM;
        let kv_dim = N_HEAD_KV * HEAD_DIM;
        let t_layers_q8 = time_group(&|batch| {
            for il in 0..DSPARK_LAYERS {
                let layer = &self.layers[il];
                self.encode_q8_small(batch, layer.wq, &self.block_normed, &self.block_q, DSPARK_BLOCK, q_dim, N_EMBD);
                self.encode_q8_small(batch, layer.wk, &self.block_normed, &self.block_k, DSPARK_BLOCK, kv_dim, N_EMBD);
                self.encode_q8_small(batch, layer.wv, &self.block_normed, &self.block_v, DSPARK_BLOCK, kv_dim, N_EMBD);
                self.encode_q8_small(batch, layer.wo, &self.block_attn_out, &self.block_delta, DSPARK_BLOCK, N_EMBD, q_dim);
                let sp = DsparkGemmParams { m: DSPARK_BLOCK as u32, n: DSPARK_FFN_DIM as u32, k: N_EMBD as u32 };
                batch.set_pipeline(&self.pipes.swiglu_q8_m8);
                batch.set_bytes(0, &sp);
                batch.set_buffer(1, &self.weights, layer.ffn_gate);
                batch.set_buffer(2, &self.weights, layer.ffn_up);
                batch.set_buffer(3, &self.block_normed, 0);
                batch.set_buffer(4, &self.block_ffn_hid, 0);
                batch.dispatch(((DSPARK_FFN_DIM + 15) / 16, 1, 1), (128, 1, 1));
                self.encode_q8_small(batch, layer.ffn_down, &self.block_ffn_hid, &self.block_delta, DSPARK_BLOCK, N_EMBD, DSPARK_FFN_DIM);
            }
        });
        let t_base_head = time_group(&|batch| {
            let hp = DsparkGemmParams { m: k_draft as u32, n: VOCAB_UNPADDED as u32, k: N_EMBD as u32 };
            batch.set_pipeline(target.gemm_q6_k_multi_pipeline());
            batch.set_bytes(0, &hp);
            batch.set_buffer(1, target.weights_buf(), target.output_weight_offset());
            batch.set_buffer(2, &self.block_cur, N_EMBD * 4);
            batch.set_buffer(3, &self.base_logits, 0);
            batch.dispatch(((VOCAB_UNPADDED + 15) / 16, 1, 1), (128, 1, 1));
        });
        let t_markov = time_group(&|batch| {
            let rank_u32 = DSPARK_MARKOV_RANK as u32;
            let d_u32 = N_EMBD as u32;
            let w2p = DsparkW2Params { vocab: VOCAB_UNPADDED as u32, rank: rank_u32, cap: LOGIT_SOFTCAP };
            for step in 0..k_draft {
                let jp = DsparkMarkovJointParams { rank: rank_u32, d: d_u32, step_row: (step + 1) as u32 };
                batch.set_pipeline(&self.pipes.markov_joint_step);
                batch.set_bytes(0, &jp);
                batch.set_buffer(1, &self.weights, self.joint_proj);
                batch.set_buffer(2, &self.weights, self.joint_proj_b);
                batch.set_buffer(3, &self.weights, self.markov_w1);
                batch.set_buffer(4, &self.markov_prev_tok, 0);
                batch.set_buffer(5, &self.markov_state, 0);
                batch.set_buffer(6, &self.block_cur, 0);
                batch.set_buffer(7, &self.f_rnn, 0);
                batch.set_buffer(8, &self.markov_joint, 0);
                batch.dispatch(((3 * DSPARK_MARKOV_RANK + 7) / 8, 1, 1), (64, 1, 1));
                batch.set_pipeline(&self.pipes.markov_gru_update);
                batch.set_bytes(0, &rank_u32);
                batch.set_buffer(1, &self.markov_joint, 0);
                batch.set_buffer(2, &self.markov_state, 0);
                batch.set_buffer(3, &self.markov_latent, 0);
                batch.dispatch((1, 1, 1), (256, 1, 1));
                batch.set_pipeline(&self.pipes.markov_w2_stage1);
                batch.set_bytes(0, &w2p);
                batch.set_buffer(1, &self.weights, self.markov_w2);
                batch.set_buffer(2, &self.weights, self.markov_w2_b);
                batch.set_buffer(3, &self.base_logits, step * VOCAB_UNPADDED * 4);
                batch.set_buffer(4, &self.markov_latent, 0);
                batch.set_buffer(5, &self.markov_part_val, 0);
                batch.set_buffer(6, &self.markov_part_idx, 0);
                batch.set_buffer(7, &self.markov_part_se, 0);
                batch.dispatch((DSPARK_W2_PARTIALS, 1, 1), (256, 1, 1));
                let s2 = DsparkStage2Params { n_partials: DSPARK_W2_PARTIALS as u32, step_idx: step as u32 };
                batch.set_pipeline(&self.pipes.markov_stage2);
                batch.set_bytes(0, &s2);
                batch.set_buffer(1, &self.markov_part_val, 0);
                batch.set_buffer(2, &self.markov_part_idx, 0);
                batch.set_buffer(3, &self.markov_part_se, 0);
                batch.set_buffer(4, &self.markov_prev_tok, 0);
                batch.set_buffer(5, &self.draft_tokens, 0);
                batch.set_buffer(6, &self.draft_probs, 0);
                batch.dispatch((1, 1, 1), (256, 1, 1));
            }
        });
        println!("\n=== DSpark Draft Breakdown (k_draft={k_draft}) ===");
        println!("  Full draft_block:   {:6.2} ms", full_ms);
        println!("  3-layer Q8 matmuls: {:6.2} ms", t_layers_q8);
        println!("  Base lm_head Q6K:   {:6.2} ms", t_base_head);
        println!("  Markov RNN ({k_draft}x):   {:6.2} ms", t_markov);
        Ok(())
    }

    /// Project and store `n_keep` committed target hidden taps (`pos0..pos0+n_keep`) into DSpark KV and `f_rnn`.
    pub fn inject_context(
        &self,
        target: &InklingModel,
        pos0: usize,
        n_keep: usize,
        tap_stride: usize,
    ) -> Result<f64, String> {
        assert!((1..=PREFILL_CHUNK).contains(&n_keep) && n_keep <= tap_stride);
        let batch = target.metal_ctx().begin_batch()?;
        let kv_dim = N_HEAD_KV * HEAD_DIM;

        for il in 0..DSPARK_LAYERS {
            let layer = &self.layers[il];
            let slot = &self.kv_slots[il];
            let mix_params = DsparkCtxMixParams {
                d: N_EMBD as u32,
                m: n_keep as u32,
                tap_stride: tap_stride as u32,
                tok_offset: 0,
                eps: RMS_EPS,
            };
            batch.set_pipeline(&self.pipes.ctx_mix_norm);
            batch.set_bytes(0, &mix_params);
            batch.set_buffer(1, target.target_taps_buf(), 0);
            batch.set_buffer(2, &self.weights, layer.ctx_mix);
            batch.set_buffer(3, &self.weights, layer.ctx_norm);
            batch.set_buffer(4, &self.ctx_mixed, 0);
            batch.dispatch((n_keep, 1, 1), (128, 1, 1));

            self.encode_q8_matmul(&batch, target, layer.attn_k_ctx, &self.ctx_mixed, &self.ctx_k_raw, n_keep, kv_dim, N_EMBD);
            self.encode_q8_matmul(&batch, target, layer.attn_v_ctx, &self.ctx_mixed, &self.ctx_v_raw, n_keep, kv_dim, N_EMBD);

            let kv_params = DsparkCtxKvParams {
                pos0: pos0 as u32,
                m: n_keep as u32,
                capacity: slot.capacity as u32,
                is_swa: u32::from(slot.is_swa),
                eps: RMS_EPS,
                rope_theta: DSPARK_ROPE_THETA,
            };
            batch.set_pipeline(&self.pipes.ctx_kv_store);
            batch.set_bytes(0, &kv_params);
            batch.set_buffer(1, &self.ctx_k_raw, 0);
            batch.set_buffer(2, &self.ctx_v_raw, 0);
            batch.set_buffer(3, &self.weights, layer.attn_k_ctx_norm);
            batch.set_buffer(4, &self.kv_buf, slot.k_offset);
            batch.set_buffer(5, &self.kv_buf, slot.v_offset);
            batch.dispatch((N_HEAD_KV, n_keep, 1), (64, 1, 1));
        }

        let frnn_params = DsparkCtxMixParams {
            d: N_EMBD as u32,
            m: 1,
            tap_stride: tap_stride as u32,
            tok_offset: (n_keep - 1) as u32,
            eps: RMS_EPS,
        };
        batch.set_pipeline(&self.pipes.ctx_mix_norm);
        batch.set_bytes(0, &frnn_params);
        batch.set_buffer(1, target.target_taps_buf(), 0);
        batch.set_buffer(2, &self.weights, self.markov_ctx_mix);
        batch.set_buffer(3, &self.weights, self.markov_ctx_norm);
        batch.set_buffer(4, &self.f_rnn, 0);
        batch.dispatch((1, 1, 1), (128, 1, 1));

        let timing = batch.commit_and_wait();
        Ok(timing.gpu_seconds)
    }

    /// Draft `k_draft` (`1..=7`) greedy continuation tokens and their top-1 probabilities in one command buffer.
    pub fn draft_block(
        &mut self,
        target: &InklingModel,
        pos0: usize,
        anchor_tok: u32,
        k_draft: usize,
    ) -> Result<(Vec<u32>, Vec<f32>, f64), String> {
        assert!((1..=DSPARK_MAX_DRAFT).contains(&k_draft));
        self.markov_prev_tok.as_mut_slice::<u32>()[0] = anchor_tok;

        let batch = target.metal_ctx().begin_batch()?;
        let d_u32 = N_EMBD as u32;

        batch.set_pipeline(target.embed_q4_k_pipeline());
        batch.set_bytes(0, &d_u32);
        batch.set_bytes(1, &anchor_tok);
        batch.set_buffer(2, target.weights_buf(), target.tok_embd_offset());
        batch.set_buffer(3, &self.anchor_embd, 0);
        batch.dispatch(((N_EMBD + 63) / 64, 1, 1), (64, 1, 1));

        self.encode_rms_norm(&batch, target, &self.anchor_embd, self.tok_norm, &self.anchor_embd, 1);

        batch.set_pipeline(&self.pipes.build_block_input);
        batch.set_bytes(0, &d_u32);
        batch.set_buffer(1, &self.anchor_embd, 0);
        batch.set_buffer(2, &self.weights, self.mask_embd);
        batch.set_buffer(3, &self.block_cur, 0);
        batch.dispatch(((N_EMBD + 63) / 64, DSPARK_BLOCK, 1), (64, 1, 1));

        let q_dim = N_HEAD * HEAD_DIM;
        let kv_dim = N_HEAD_KV * HEAD_DIM;
        let block_n4 = (DSPARK_BLOCK * N_EMBD / 4) as u32;

        for il in 0..DSPARK_LAYERS {
            let layer = &self.layers[il];
            let slot = &self.kv_slots[il];

            self.encode_rms_norm(&batch, target, &self.block_cur, layer.attn_norm, &self.block_normed, DSPARK_BLOCK);
            self.encode_q8_small(&batch, layer.wq, &self.block_normed, &self.block_q, DSPARK_BLOCK, q_dim, N_EMBD);
            self.encode_q8_small(&batch, layer.wk, &self.block_normed, &self.block_k, DSPARK_BLOCK, kv_dim, N_EMBD);
            self.encode_q8_small(&batch, layer.wv, &self.block_normed, &self.block_v, DSPARK_BLOCK, kv_dim, N_EMBD);

            let qk_params = DsparkQkRopeParams {
                pos0: pos0 as u32,
                eps: RMS_EPS,
                rope_theta: DSPARK_ROPE_THETA,
            };
            batch.set_pipeline(&self.pipes.qk_norm_rope);
            batch.set_bytes(0, &qk_params);
            batch.set_buffer(1, &self.block_q, 0);
            batch.set_buffer(2, &self.block_k, 0);
            batch.set_buffer(3, &self.weights, layer.attn_q_norm);
            batch.set_buffer(4, &self.weights, layer.attn_k_norm);
            batch.dispatch((N_HEAD + N_HEAD_KV, DSPARK_BLOCK, 1), (64, 1, 1));

            let attn_params = DsparkAttnParams {
                pos0: pos0 as u32,
                capacity: slot.capacity as u32,
                is_swa: u32::from(slot.is_swa),
                scale: (HEAD_DIM as f32).sqrt().recip(),
            };
            batch.set_pipeline(&self.pipes.block_attn);
            batch.set_bytes(0, &attn_params);
            batch.set_buffer(1, &self.block_q, 0);
            batch.set_buffer(2, &self.block_k, 0);
            batch.set_buffer(3, &self.block_v, 0);
            batch.set_buffer(4, &self.kv_buf, slot.k_offset);
            batch.set_buffer(5, &self.kv_buf, slot.v_offset);
            batch.set_buffer(6, &self.block_attn_out, 0);
            batch.dispatch((N_HEAD, DSPARK_BLOCK, 1), (128, 1, 1));

            self.encode_q8_small(&batch, layer.wo, &self.block_attn_out, &self.block_delta, DSPARK_BLOCK, N_EMBD, q_dim);

            batch.set_pipeline(&self.pipes.res_add);
            batch.set_bytes(0, &block_n4);
            batch.set_buffer(1, &self.block_cur, 0);
            batch.set_buffer(2, &self.block_delta, 0);
            batch.dispatch((((block_n4 as usize) + 63) / 64, 1, 1), (64, 1, 1));

            self.encode_rms_norm(&batch, target, &self.block_cur, layer.ffn_norm, &self.block_normed, DSPARK_BLOCK);

            let swiglu_params = DsparkGemmParams {
                m: DSPARK_BLOCK as u32,
                n: DSPARK_FFN_DIM as u32,
                k: N_EMBD as u32,
            };
            batch.set_pipeline(&self.pipes.swiglu_q8_m8);
            batch.set_bytes(0, &swiglu_params);
            batch.set_buffer(1, &self.weights, layer.ffn_gate);
            batch.set_buffer(2, &self.weights, layer.ffn_up);
            batch.set_buffer(3, &self.block_normed, 0);
            batch.set_buffer(4, &self.block_ffn_hid, 0);
            batch.dispatch(((DSPARK_FFN_DIM + 15) / 16, 1, 1), (128, 1, 1));

            self.encode_q8_small(&batch, layer.ffn_down, &self.block_ffn_hid, &self.block_delta, DSPARK_BLOCK, N_EMBD, DSPARK_FFN_DIM);

            batch.set_pipeline(&self.pipes.res_add);
            batch.set_bytes(0, &block_n4);
            batch.set_buffer(1, &self.block_cur, 0);
            batch.set_buffer(2, &self.block_delta, 0);
            batch.dispatch((((block_n4 as usize) + 63) / 64, 1, 1), (64, 1, 1));
        }

        self.encode_rms_norm(&batch, target, &self.block_cur, self.output_norm, &self.block_cur, DSPARK_BLOCK);

        let head_params = DsparkGemmParams {
            m: k_draft as u32,
            n: VOCAB_UNPADDED as u32,
            k: N_EMBD as u32,
        };
        batch.set_pipeline(target.gemm_q6_k_multi_pipeline());
        batch.set_bytes(0, &head_params);
        batch.set_buffer(1, target.weights_buf(), target.output_weight_offset());
        batch.set_buffer(2, &self.block_cur, N_EMBD * 4);
        batch.set_buffer(3, &self.base_logits, 0);
        batch.dispatch(((VOCAB_UNPADDED + 15) / 16, 1, 1), (128, 1, 1));

        let rank_u32 = DSPARK_MARKOV_RANK as u32;
        batch.set_pipeline(&self.pipes.zero_f32);
        batch.set_bytes(0, &rank_u32);
        batch.set_buffer(1, &self.markov_state, 0);
        batch.dispatch(((DSPARK_MARKOV_RANK + 63) / 64, 1, 1), (64, 1, 1));

        let w2_params = DsparkW2Params {
            vocab: VOCAB_UNPADDED as u32,
            rank: rank_u32,
            cap: LOGIT_SOFTCAP,
        };
        for step in 0..k_draft {
            let jp = DsparkMarkovJointParams {
                rank: rank_u32,
                d: d_u32,
                step_row: (step + 1) as u32,
            };
            batch.set_pipeline(&self.pipes.markov_joint_step);
            batch.set_bytes(0, &jp);
            batch.set_buffer(1, &self.weights, self.joint_proj);
            batch.set_buffer(2, &self.weights, self.joint_proj_b);
            batch.set_buffer(3, &self.weights, self.markov_w1);
            batch.set_buffer(4, &self.markov_prev_tok, 0);
            batch.set_buffer(5, &self.markov_state, 0);
            batch.set_buffer(6, &self.block_cur, 0);
            batch.set_buffer(7, &self.f_rnn, 0);
            batch.set_buffer(8, &self.markov_joint, 0);
            batch.dispatch(((3 * DSPARK_MARKOV_RANK + 7) / 8, 1, 1), (64, 1, 1));

            batch.set_pipeline(&self.pipes.markov_gru_update);
            batch.set_bytes(0, &rank_u32);
            batch.set_buffer(1, &self.markov_joint, 0);
            batch.set_buffer(2, &self.markov_state, 0);
            batch.set_buffer(3, &self.markov_latent, 0);
            batch.dispatch((1, 1, 1), (256, 1, 1));

            batch.set_pipeline(&self.pipes.markov_w2_stage1);
            batch.set_bytes(0, &w2_params);
            batch.set_buffer(1, &self.weights, self.markov_w2);
            batch.set_buffer(2, &self.weights, self.markov_w2_b);
            batch.set_buffer(3, &self.base_logits, step * VOCAB_UNPADDED * 4);
            batch.set_buffer(4, &self.markov_latent, 0);
            batch.set_buffer(5, &self.markov_part_val, 0);
            batch.set_buffer(6, &self.markov_part_idx, 0);
            batch.set_buffer(7, &self.markov_part_se, 0);
            batch.dispatch((DSPARK_W2_PARTIALS, 1, 1), (256, 1, 1));

            let s2 = DsparkStage2Params {
                n_partials: DSPARK_W2_PARTIALS as u32,
                step_idx: step as u32,
            };
            batch.set_pipeline(&self.pipes.markov_stage2);
            batch.set_bytes(0, &s2);
            batch.set_buffer(1, &self.markov_part_val, 0);
            batch.set_buffer(2, &self.markov_part_idx, 0);
            batch.set_buffer(3, &self.markov_part_se, 0);
            batch.set_buffer(4, &self.markov_prev_tok, 0);
            batch.set_buffer(5, &self.draft_tokens, 0);
            batch.set_buffer(6, &self.draft_probs, 0);
            batch.dispatch((1, 1, 1), (256, 1, 1));
        }

        let timing = batch.commit_and_wait();
        let toks = self.draft_tokens.as_slice::<u32>()[..k_draft].to_vec();
        let probs = self.draft_probs.as_slice::<f32>()[..k_draft].to_vec();
        Ok((toks, probs, timing.gpu_seconds))
    }

    /// Prefill `prompt` on the target model and seed DSpark's context KV cache and `f_rnn`.
    pub fn prefill_pair(
        &self,
        target: &mut InklingModel,
        prompt: &[u32],
    ) -> Result<(u32, f64, f64), String> {
        let mut inject_s = 0.0;
        let (first_tok, target_s) = target.prefill_tokens_with_hook(prompt, |tgt, pos0, len| {
            inject_s += self.inject_context(tgt, pos0, len, len)?;
            Ok(())
        })?;
        Ok((first_tok, target_s, inject_s))
    }

    /// Prefill mixed text and vision embedding segments on `target` while populating DSpark's context KV cache.
    pub fn prefill_pair_segments(
        &self,
        target: &mut InklingModel,
        segments: &[crate::model::PromptSegment<'_>],
    ) -> Result<(u32, f64, f64), String> {
        let mut inject_s = 0.0;
        let (first_tok, target_s) = target.prefill_segments_with_hook(segments, |tgt, pos0, len| {
            inject_s += self.inject_context(tgt, pos0, len, len)?;
            Ok(())
        })?;
        Ok((first_tok, target_s, inject_s))
    }

    /// Generate `n_gen` greedy tokens using confidence-gated DSpark speculative decoding.
    pub fn generate_greedy(
        &mut self,
        target: &mut InklingModel,
        first_tok: u32,
        n_gen: usize,
        k_max: usize,
        p_stop: f32,
    ) -> Result<(Vec<u32>, SpecDecodeStats), String> {
        let mut out = Vec::with_capacity(n_gen);
        let stats = self.generate_greedy_stream(
            target,
            first_tok,
            n_gen,
            k_max,
            p_stop,
            |tok| {
                out.push(tok);
                Ok(true)
            },
        )?;
        Ok((out, stats))
    }

    /// Stream greedy tokens via adaptive DSpark, calling `on_token(tok)` after each commit; return `Ok(false)` to stop early.
    pub fn generate_greedy_stream<F>(
        &mut self,
        target: &mut InklingModel,
        first_tok: u32,
        n_gen: usize,
        k_max: usize,
        p_stop: f32,
        on_token: F,
    ) -> Result<SpecDecodeStats, String>
    where
        F: FnMut(u32) -> Result<bool, String>,
    {
        self.generate_greedy_stream_constrained(
            target, first_tok, n_gen, k_max, p_stop, None, None, on_token,
        )
    }

    /// Stream greedy tokens via adaptive DSpark with optional JSON-Schema tool-call grammar enforcement.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_greedy_stream_constrained<F>(
        &mut self,
        target: &mut InklingModel,
        first_tok: u32,
        n_gen: usize,
        k_max: usize,
        p_stop: f32,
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
        let mut miss_streak = 0usize;
        let mut skip_left = 0usize;

        while produced < n_gen {
            let remaining = n_gen - produced;
            let max_room = target.max_ctx().saturating_sub(target.pos() + 1);
            let k_run = k_max.min(DSPARK_MAX_DRAFT).min(remaining).min(max_room);
            if k_run == 0 || skip_left > 0 {
                if skip_left > 0 {
                    skip_left -= 1;
                }
                let pos0 = target.pos();
                let (mut next_tok, tgt_s) = target.forward_token_capture(cur_tok, true)?;
                if let (Some(v), Some(g)) = (vocab, grammar.as_deref_mut()) {
                    if g.is_active() && !g.accepts_token(v, next_tok) {
                        next_tok = g.select_valid_greedy(v, target.logits());
                    }
                    g.observe_token(v, next_tok);
                }
                stats.target_gpu_s += tgt_s;
                stats.single_calls += 1;
                stats.inject_gpu_s += self.inject_context(target, pos0, 1, 1)?;
                produced += 1;
                if !on_token(next_tok)? {
                    break;
                }
                cur_tok = next_tok;
                continue;
            }

            let pos0 = target.pos();
            let (cand_toks, cand_probs, dft_s) = self.draft_block(target, pos0, cur_tok, k_run)?;
            stats.draft_gpu_s += dft_s;

            let k_keep = select_optimal_draft_depth(&cand_probs, p_stop);
            if k_keep == 0 {
                miss_streak = (miss_streak + 1).min(4);
                skip_left = (1usize << (miss_streak - 1)).min(4);
                let (mut next_tok, tgt_s) = target.forward_token_capture(cur_tok, true)?;
                if let (Some(v), Some(g)) = (vocab, grammar.as_deref_mut()) {
                    if g.is_active() && !g.accepts_token(v, next_tok) {
                        next_tok = g.select_valid_greedy(v, target.logits());
                    }
                    g.observe_token(v, next_tok);
                }
                stats.target_gpu_s += tgt_s;
                stats.single_calls += 1;
                stats.inject_gpu_s += self.inject_context(target, pos0, 1, 1)?;
                produced += 1;
                if !on_token(next_tok)? {
                    break;
                }
                cur_tok = next_tok;
                continue;
            }

            let mut verify_batch = Vec::with_capacity(1 + k_keep);
            verify_batch.push(cur_tok);
            verify_batch.extend_from_slice(&cand_toks[..k_keep]);
            let m = verify_batch.len();

            let (preds, tgt_s) = target.forward_verify_batch(&verify_batch)?;
            stats.target_gpu_s += tgt_s;
            stats.verify_calls += 1;
            stats.total_drafted += k_keep;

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
                if n_accepted < k_keep && pred == cand_toks[n_accepted] {
                    n_accepted += 1;
                } else {
                    break pred;
                }
            };
            stats.total_accepted += n_accepted;
            if n_accepted >= 2 {
                miss_streak = 0;
            } else {
                miss_streak = (miss_streak + 1).min(4);
                skip_left = (1usize << (miss_streak - 1)).min(4);
            }

            let n_keep = n_accepted + 1;
            let mut stopped = false;
            let mut actual_keep = 0usize;
            for &tok in &cand_toks[..n_accepted] {
                actual_keep += 1;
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
                if produced < n_gen {
                    produced += 1;
                    if !on_token(bonus_tok)? {
                        stopped = true;
                    }
                }
            }
            target.commit_verify(m, actual_keep);
            if actual_keep > 0 {
                stats.inject_gpu_s += self.inject_context(target, pos0, actual_keep, m)?;
            }
            if stopped {
                break;
            }
            cur_tok = bonus_tok;
        }

        stats.tokens_generated = produced;
        Ok(stats)
    }

    fn encode_rms_norm(
        &self,
        batch: &CommandBatch,
        target: &InklingModel,
        src: &MetalBuffer,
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
        batch.set_buffer(1, src, 0);
        batch.set_buffer(2, &self.weights, weight_off);
        batch.set_buffer(3, dst, 0);
        batch.dispatch((n_rows, 1, 1), (128, 1, 1));
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_q8_small(
        &self,
        batch: &CommandBatch,
        w_off: usize,
        x: &MetalBuffer,
        dst: &MetalBuffer,
        m: usize,
        n: usize,
        k: usize,
    ) {
        let params = DsparkGemmParams {
            m: m as u32,
            n: n as u32,
            k: k as u32,
        };
        batch.set_pipeline(&self.pipes.gemm_q8_small);
        batch.set_bytes(0, &params);
        batch.set_buffer(1, &self.weights, w_off);
        batch.set_buffer(2, x, 0);
        batch.set_buffer(3, dst, 0);
        batch.dispatch(((n + 15) / 16, 1, 1), (128, 1, 1));
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_q8_matmul(
        &self,
        batch: &CommandBatch,
        target: &InklingModel,
        w_off: usize,
        x: &MetalBuffer,
        dst: &MetalBuffer,
        m: usize,
        n: usize,
        k: usize,
    ) {
        if m <= 8 {
            self.encode_q8_small(batch, w_off, x, dst, m, n, k);
        } else {
            let params = DsparkGemmParams {
                m: m as u32,
                n: n as u32,
                k: k as u32,
            };
            batch.set_pipeline(target.gemm_q8_0_pipeline());
            batch.set_bytes(0, &params);
            batch.set_buffer(1, &self.weights, w_off);
            batch.set_buffer(2, x, 0);
            batch.set_buffer(3, dst, 0);
            batch.dispatch(((n + 31) / 32, (m + 31) / 32, 1), (128, 1, 1));
        }
    }
}

/// Choose the speculative verification depth minimizing expected milliseconds per token on M1 Max.
pub fn select_optimal_draft_depth(cand_probs: &[f32], p_stop: f32) -> usize {
    const SINGLE_TOKEN_MS: f32 = 19.6;
    const VERIFY_BASE_MS: f32 = 19.5;
    const VERIFY_PER_TOK_MS: f32 = 5.75;

    let mut best_k = 0usize;
    let mut best_ms_per_tok = SINGLE_TOKEN_MS;
    let mut survival = 1.0f32;
    let mut expected_toks = 1.0f32;
    for (idx, &pr) in cand_probs.iter().enumerate() {
        if p_stop > 0.0 && pr < p_stop {
            break;
        }
        survival *= pr.clamp(0.0, 1.0);
        expected_toks += survival;
        let k = idx + 1;
        if k >= 2 {
            let m = (k + 1) as f32;
            let ms_per_tok = (VERIFY_BASE_MS + VERIFY_PER_TOK_MS * m) / expected_toks;
            if ms_per_tok < best_ms_per_tok {
                best_ms_per_tok = ms_per_tok;
                best_k = k;
            }
        }
    }
    best_k
}
