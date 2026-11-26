use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::thread;

use memmap2::Mmap;

use crate::dspark::SpecDecodeStats;
use crate::json::JsonValue;
use crate::metal::{CommandBatch, ComputePipeline, MetalBuffer};
use crate::model::{
    HEAD_DIM, InklingModel, LOGIT_SOFTCAP, N_EMBD, N_HEAD_KV, PREFILL_CHUNK, RMS_EPS,
    VOCAB_UNPADDED,
};
use crate::pld::propose_prompt_lookup;
use crate::sampler::Sampler;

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
const DFLASH2_TOPK_CHUNKS: usize = (VOCAB_UNPADDED + 511) / 512;
const DFLASH2_CACHE_MAGIC: &[u8; 8] = b"LLDF2Q8\0";
const DFLASH2_CACHE_VERSION: u32 = 1;

#[repr(C)]
#[derive(Clone, Copy)]
struct Dflash2ConcatParams {
    d4: u32,
    m: u32,
    tap_stride: u32,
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
    vocab: u32,
    n_chunks: u32,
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
    gemm_q8_small: ComputePipeline,
    qkv_q8_m8: ComputePipeline,
    swiglu_q8_m8: ComputePipeline,
    grouped_conv: ComputePipeline,
    qk_norm_rope: ComputePipeline,
    block_attn: ComputePipeline,
    topk16_stage1: ComputePipeline,
    topk16_stage2: ComputePipeline,
    selector_walk: ComputePipeline,
}

struct SafetensorsEntry {
    dtype: String,
    shape: Vec<usize>,
    abs_start: usize,
    abs_end: usize,
}

/// Compact prefix checkpoint of DFlash2's 5-layer sliding-window context KV cache.
pub struct Dflash2Snapshot {
    pub pos: usize,
    slots: Vec<(Vec<u8>, Vec<u8>)>,
}

/// Native Metal DFlash 2 block-diffusion drafter with grouped dynamic convs and candidate path selector.
pub struct Dflash2Model {
    _st_mmap: Arc<Mmap>,
    _q8_mmap: Arc<Mmap>,
    st_buf: MetalBuffer,
    q8_buf: MetalBuffer,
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

fn quantize_bf16_to_q8_0(src: &[u8]) -> Vec<u8> {
    let n_elems = src.len() / 2;
    assert_eq!(n_elems % 32, 0);
    let n_blocks = n_elems / 32;
    let mut out = vec![0u8; n_blocks * 34];
    for b in 0..n_blocks {
        let mut vals = [0.0f32; 32];
        let mut amax = 0.0f32;
        let in_off = b * 64;
        for i in 0..32 {
            let u = u16::from_le_bytes([src[in_off + 2 * i], src[in_off + 2 * i + 1]]);
            let v = bf16_to_f32(u);
            vals[i] = v;
            let a = v.abs();
            if a > amax {
                amax = a;
            }
        }
        let d = amax / 127.0;
        let inv_d = if d > 0.0 { 1.0 / d } else { 0.0 };
        let dst_off = b * 34;
        let d_h = f32_to_f16(d).to_le_bytes();
        out[dst_off] = d_h[0];
        out[dst_off + 1] = d_h[1];
        for i in 0..32 {
            let q = (vals[i] * inv_d).round().clamp(-127.0, 127.0) as i8;
            out[dst_off + 2 + i] = q as u8;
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

fn q8_tensor_names() -> Vec<String> {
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

fn try_load_q8_cache(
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

fn build_q8_cache(
    cache_path: &Path,
    st_bytes: &[u8],
    entries: &HashMap<String, SafetensorsEntry>,
) -> Result<(Arc<Mmap>, HashMap<String, usize>), String> {
    let q8_names = q8_tensor_names();
    let f32_names = f32_tensor_names();
    let mut jobs: Vec<(String, bool, usize, usize)> = Vec::with_capacity(q8_names.len() + f32_names.len());
    for name in &q8_names {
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
                for (name, is_q8, s, e) in chunk {
                    let raw = &st_bytes[*s..*e];
                    let bytes = if *is_q8 {
                        quantize_bf16_to_q8_0(raw)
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
    /// Load `incoai/Inkling-2-Mini-DFlash2` from a safetensors file or directory, caching a Q8_0 sidecar.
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

        let cache_path = st_path.with_file_name("dflash2_q8_0.bin");
        let (q8_mmap, q8_map) = match try_load_q8_cache(&cache_path, st_mmap.len() as u64)? {
            Some(cached) => cached,
            None => build_q8_cache(&cache_path, &st_mmap, &entries)?,
        };

        let ctx = target.metal_ctx();
        let lib = ctx.compile_library(DFLASH2_SHADER_SRC)?;
        let st_buf = ctx.buffer_from_mmap_no_copy(Arc::clone(&st_mmap))?;
        let q8_buf = ctx.buffer_from_mmap_no_copy(Arc::clone(&q8_mmap))?;

        let pipes = Dflash2Pipelines {
            concat_taps: ctx.pipeline_from(&lib, "dflash2_concat_taps_f32")?,
            ctx_kv_store: ctx.pipeline_from(&lib, "dflash2_ctx_kv_store_f16")?,
            build_block_input: ctx.pipeline_from(&lib, "dflash2_build_block_input")?,
            gemm_q8_small: ctx.pipeline_from(&lib, "dflash2_gemm_q8_small")?,
            qkv_q8_m8: ctx.pipeline_from(&lib, "dflash2_qkv_q8_m8")?,
            swiglu_q8_m8: ctx.pipeline_from(&lib, "dflash2_swiglu_q8_m8")?,
            grouped_conv: ctx.pipeline_from(&lib, "dflash2_grouped_conv_f32")?,
            qk_norm_rope: ctx.pipeline_from(&lib, "dflash2_qk_norm_rope_f32")?,
            block_attn: ctx.pipeline_from(&lib, "dflash2_block_attn_f16")?,
            topk16_stage1: ctx.pipeline_from(&lib, "dflash2_topk16_stage1")?,
            topk16_stage2: ctx.pipeline_from(&lib, "dflash2_topk16_stage2")?,
            selector_walk: ctx.pipeline_from(&lib, "dflash2_selector_walk")?,
        };

        let req = |name: &str| -> Result<usize, String> {
            q8_map
                .get(name)
                .copied()
                .ok_or_else(|| format!("missing Q8 cache tensor {name}"))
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
            _q8_mmap: q8_mmap,
            st_buf,
            q8_buf,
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
        })
    }

    /// Return total DFlash2 KV cache allocation in bytes (fixed 40 MiB for 5 SWA-2048 layers).
    pub fn kv_cache_bytes(&self) -> usize {
        self.kv_buf.len()
    }

    /// Capture a compact prefix checkpoint of DFlash2's 5-layer context KV cache at `pos`.
    pub fn snapshot_prefix(&self, pos: usize) -> Dflash2Snapshot {
        let kv = self.kv_buf.as_slice::<u8>();
        let row_b = HEAD_DIM * 2;
        let mut slots = Vec::with_capacity(DFLASH2_LAYERS);
        for slot in &self.kv_slots {
            let n_pos = pos.min(slot.capacity);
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
        Dflash2Snapshot { pos, slots }
    }

    /// Restore DFlash2's 5-layer context KV cache from a prior prefix snapshot.
    pub fn restore_prefix(&mut self, snap: &Dflash2Snapshot) {
        let kv = self.kv_buf.as_mut_slice::<u8>();
        let row_b = HEAD_DIM * 2;
        for (slot, (kb, vb)) in self.kv_slots.iter().zip(snap.slots.iter()) {
            let n_pos = snap.pos.min(slot.capacity);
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

    /// Project and store `n_keep` committed target taps (`pos0..pos0+n_keep`) into DFlash2 KV cache.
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

        let concat_p = Dflash2ConcatParams {
            d4: (N_EMBD / 4) as u32,
            m: n_keep as u32,
            tap_stride: tap_stride as u32,
        };
        batch.set_pipeline(&self.pipes.concat_taps);
        batch.set_bytes(0, &concat_p);
        batch.set_buffer(1, target.target_taps_buf(), 0);
        batch.set_buffer(2, &self.ctx_concat, 0);
        batch.dispatch((((4 * N_EMBD / 4) + 63) / 64, n_keep, 1), (64, 1, 1));

        self.encode_q8_matmul(
            &batch,
            target,
            self.fc,
            &self.ctx_concat,
            0,
            &self.ctx_hidden,
            n_keep,
            N_EMBD,
            4 * N_EMBD,
        );
        self.encode_rms_norm(&batch, target, &self.ctx_hidden, 0, self.hidden_norm, &self.ctx_hidden, n_keep);

        for il in 0..DFLASH2_LAYERS {
            let layer = &self.layers[il];
            let slot = &self.kv_slots[il];
            self.encode_q8_matmul(&batch, target, layer.wk, &self.ctx_hidden, 0, &self.ctx_k_raw, n_keep, kv_dim, N_EMBD);
            self.encode_q8_matmul(&batch, target, layer.wv, &self.ctx_hidden, 0, &self.ctx_v_raw, n_keep, kv_dim, N_EMBD);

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
            batch.set_buffer(3, &self.q8_buf, layer.k_norm);
            batch.set_buffer(4, &self.kv_buf, slot.k_offset);
            batch.set_buffer(5, &self.kv_buf, slot.v_offset);
            batch.dispatch((N_HEAD_KV, n_keep, 1), (64, 1, 1));
        }

        let timing = batch.commit_and_wait();
        Ok(timing.gpu_seconds)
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
        assert!((1..=DFLASH2_MAX_DRAFT).contains(&k_draft));
        if temperature > 0.0 {
            self.sel_uniforms.as_mut_slice::<f32>()[..k_draft].copy_from_slice(&uniforms[..k_draft]);
        }

        let batch = target.metal_ctx().begin_batch()?;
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

            self.encode_rms_norm(&batch, target, &self.block_cur, 0, layer.input_norm, &self.block_normed, DFLASH2_BLOCK);
            self.encode_q8_small(
                &batch,
                layer.attn_conv_proj,
                &self.block_normed,
                0,
                &self.block_conv_delta,
                DFLASH2_BLOCK,
                DFLASH2_CONV_PROJ_DIM,
                N_EMBD,
            );
            self.encode_grouped_conv(
                &batch,
                &self.block_normed,
                &self.block_conv_delta,
                layer.attn_conv_base,
                &self.block_conv_in,
                0,
                false,
            );

            batch.set_pipeline(&self.pipes.qkv_q8_m8);
            batch.set_bytes(0, &d_u32);
            batch.set_buffer(1, &self.q8_buf, layer.wq);
            batch.set_buffer(2, &self.q8_buf, layer.wk);
            batch.set_buffer(3, &self.q8_buf, layer.wv);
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
            batch.set_buffer(3, &self.q8_buf, layer.q_norm);
            batch.set_buffer(4, &self.q8_buf, layer.k_norm);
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

            self.encode_q8_small(&batch, layer.wo, &self.block_attn_out, 0, &self.block_delta, DFLASH2_BLOCK, N_EMBD, q_dim);
            self.encode_grouped_conv(
                &batch,
                &self.block_delta,
                &self.block_conv_delta,
                layer.attn_conv_base,
                &self.block_cur,
                1,
                true,
            );

            self.encode_rms_norm(&batch, target, &self.block_cur, 0, layer.post_attn_norm, &self.block_normed, DFLASH2_BLOCK);
            self.encode_q8_small(
                &batch,
                layer.mlp_conv_proj,
                &self.block_normed,
                0,
                &self.block_conv_delta,
                DFLASH2_BLOCK,
                DFLASH2_CONV_PROJ_DIM,
                N_EMBD,
            );
            self.encode_grouped_conv(
                &batch,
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
            batch.set_pipeline(&self.pipes.swiglu_q8_m8);
            batch.set_bytes(0, &swiglu_p);
            batch.set_buffer(1, &self.q8_buf, layer.gate_proj);
            batch.set_buffer(2, &self.q8_buf, layer.up_proj);
            batch.set_buffer(3, &self.block_conv_in, 0);
            batch.set_buffer(4, &self.block_ffn_hid, 0);
            batch.dispatch(((DFLASH2_INTER + 15) / 16, 1, 1), (128, 1, 1));

            self.encode_q8_small(&batch, layer.down_proj, &self.block_ffn_hid, 0, &self.block_delta, DFLASH2_BLOCK, N_EMBD, DFLASH2_INTER);
            self.encode_grouped_conv(
                &batch,
                &self.block_delta,
                &self.block_conv_delta,
                layer.mlp_conv_base,
                &self.block_cur,
                1,
                true,
            );
        }

        self.encode_rms_norm(&batch, target, &self.block_cur, N_EMBD * 4, self.final_norm, &self.block_normed, k_draft);

        let head_p = Dflash2GemmParams {
            m: k_draft as u32,
            n: VOCAB_UNPADDED as u32,
            k: N_EMBD as u32,
        };
        batch.set_pipeline(target.gemm_q6_k_multi_pipeline());
        batch.set_bytes(0, &head_p);
        batch.set_buffer(1, target.weights_buf(), target.output_weight_offset());
        batch.set_buffer(2, &self.block_normed, 0);
        batch.set_buffer(3, &self.base_logits, 0);
        batch.dispatch(((VOCAB_UNPADDED + 15) / 16, 1, 1), (128, 1, 1));

        self.encode_q8_small(
            &batch,
            self.sel_hidden_proj,
            &self.block_normed,
            0,
            &self.sel_h_proj,
            k_draft,
            DFLASH2_SEL_RANK,
            N_EMBD,
        );

        let s1_p = Dflash2TopkStage1Params {
            vocab: VOCAB_UNPADDED as u32,
            n_chunks: DFLASH2_TOPK_CHUNKS as u32,
        };
        batch.set_pipeline(&self.pipes.topk16_stage1);
        batch.set_bytes(0, &s1_p);
        batch.set_buffer(1, &self.base_logits, 0);
        batch.set_buffer(2, &self.topk_part_val, 0);
        batch.set_buffer(3, &self.topk_part_idx, 0);
        batch.dispatch((DFLASH2_TOPK_CHUNKS, k_draft, 1), (256, 1, 1));

        let s2_p = Dflash2TopkStage2Params {
            n_cand: (DFLASH2_TOPK_CHUNKS * DFLASH2_SEL_TOP_K) as u32,
        };
        batch.set_pipeline(&self.pipes.topk16_stage2);
        batch.set_bytes(0, &s2_p);
        batch.set_buffer(1, &self.topk_part_val, 0);
        batch.set_buffer(2, &self.topk_part_idx, 0);
        batch.set_buffer(3, &self.cand_ids, 0);
        batch.set_buffer(4, &self.unary_logits, 0);
        batch.dispatch((1, k_draft, 1), (256, 1, 1));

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
                self.encode_q8_small(batch, l.attn_conv_proj, &self.block_normed, 0, &self.block_conv_delta, DFLASH2_BLOCK, DFLASH2_CONV_PROJ_DIM, N_EMBD);
                batch.set_pipeline(&self.pipes.qkv_q8_m8);
                batch.set_bytes(0, &d_u32);
                batch.set_buffer(1, &self.q8_buf, l.wq);
                batch.set_buffer(2, &self.q8_buf, l.wk);
                batch.set_buffer(3, &self.q8_buf, l.wv);
                batch.set_buffer(4, &self.block_conv_in, 0);
                batch.set_buffer(5, &self.block_q, 0);
                batch.set_buffer(6, &self.block_k, 0);
                batch.set_buffer(7, &self.block_v, 0);
                batch.dispatch((384, 1, 1), (128, 1, 1));
                self.encode_q8_small(batch, l.wo, &self.block_attn_out, 0, &self.block_delta, DFLASH2_BLOCK, N_EMBD, q_dim);
                self.encode_q8_small(batch, l.mlp_conv_proj, &self.block_normed, 0, &self.block_conv_delta, DFLASH2_BLOCK, DFLASH2_CONV_PROJ_DIM, N_EMBD);
                let sp = Dflash2GemmParams { m: DFLASH2_BLOCK as u32, n: DFLASH2_INTER as u32, k: N_EMBD as u32 };
                batch.set_pipeline(&self.pipes.swiglu_q8_m8);
                batch.set_bytes(0, &sp);
                batch.set_buffer(1, &self.q8_buf, l.gate_proj);
                batch.set_buffer(2, &self.q8_buf, l.up_proj);
                batch.set_buffer(3, &self.block_conv_in, 0);
                batch.set_buffer(4, &self.block_ffn_hid, 0);
                batch.dispatch(((DFLASH2_INTER + 15) / 16, 1, 1), (128, 1, 1));
                self.encode_q8_small(batch, l.down_proj, &self.block_ffn_hid, 0, &self.block_delta, DFLASH2_BLOCK, N_EMBD, DFLASH2_INTER);
            }
        });
        let t_head = time_group(&|batch| {
            let hp = Dflash2GemmParams { m: k_draft as u32, n: VOCAB_UNPADDED as u32, k: N_EMBD as u32 };
            batch.set_pipeline(target.gemm_q6_k_multi_pipeline());
            batch.set_bytes(0, &hp);
            batch.set_buffer(1, target.weights_buf(), target.output_weight_offset());
            batch.set_buffer(2, &self.block_normed, 0);
            batch.set_buffer(3, &self.base_logits, 0);
            batch.dispatch(((VOCAB_UNPADDED + 15) / 16, 1, 1), (128, 1, 1));
        });
        let t_selector = time_group(&|batch| {
            self.encode_q8_small(batch, self.sel_hidden_proj, &self.block_normed, 0, &self.sel_h_proj, k_draft, DFLASH2_SEL_RANK, N_EMBD);
            let s1_p = Dflash2TopkStage1Params { vocab: VOCAB_UNPADDED as u32, n_chunks: DFLASH2_TOPK_CHUNKS as u32 };
            batch.set_pipeline(&self.pipes.topk16_stage1);
            batch.set_bytes(0, &s1_p);
            batch.set_buffer(1, &self.base_logits, 0);
            batch.set_buffer(2, &self.topk_part_val, 0);
            batch.set_buffer(3, &self.topk_part_idx, 0);
            batch.dispatch((DFLASH2_TOPK_CHUNKS, k_draft, 1), (256, 1, 1));
            let s2_p = Dflash2TopkStage2Params { n_cand: (DFLASH2_TOPK_CHUNKS * DFLASH2_SEL_TOP_K) as u32 };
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

        println!("\n=== DFlash2 Draft Breakdown (k_draft={k_draft}) ===");
        println!("  Full draft_block:   {:6.2} ms", full_ms);
        println!("  5-layer Q8 matmuls: {:6.2} ms", t_backbone);
        println!("  Shared lm_head Q6K: {:6.2} ms", t_head);
        println!("  Top16 + Selector:   {:6.2} ms", t_selector);
        Ok(())
    }

    /// Prefill `prompt` on the target model and seed DFlash2's 5-layer context KV cache.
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

    /// Prefill mixed text and vision embedding segments on `target` while seeding DFlash2's context KV cache.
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

    /// Stream greedy tokens via DFlash2 + optional PLD cascade, calling `on_token(tok)` after each commit.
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

        let mut produced = 1usize;
        if !on_token(first_tok)? {
            stats.tokens_generated = produced;
            return Ok(stats);
        }
        let mut cur_tok = first_tok;
        let mut miss_streak = 0usize;
        let mut skip_left = 0usize;
        let mut pld_cooldown = 0usize;

        while produced < n_gen {
            let remaining = n_gen - produced;
            let max_room = target.max_ctx().saturating_sub(target.pos() + 1);
            let k_run = k_max.min(DFLASH2_MAX_DRAFT).min(remaining).min(max_room);
            if k_run == 0 || skip_left > 0 {
                if skip_left > 0 {
                    skip_left -= 1;
                }
                let pos0 = target.pos();
                let (next_tok, tgt_s) = target.forward_token_capture(cur_tok, true)?;
                stats.target_gpu_s += tgt_s;
                stats.single_calls += 1;
                stats.inject_gpu_s += self.inject_context(target, pos0, 1, 1)?;
                history.push(next_tok);
                produced += 1;
                if !on_token(next_tok)? {
                    break;
                }
                cur_tok = next_tok;
                continue;
            }

            let pos0 = target.pos();
            let pld_hit = if use_pld && pld_cooldown == 0 {
                propose_prompt_lookup(&history, k_run)
            } else {
                if pld_cooldown > 0 {
                    pld_cooldown -= 1;
                }
                None
            };

            let (cand_toks, k_keep, from_pld) = if let Some(pld_toks) = pld_hit {
                let len = pld_toks.len();
                (pld_toks, len, true)
            } else {
                let (toks, probs, dft_s) = self.draft_block(target, pos0, cur_tok, k_run)?;
                stats.draft_gpu_s += dft_s;
                let keep = if p_stop <= 0.0 {
                    k_run
                } else {
                    select_dflash2_depth(&probs, p_stop)
                };
                (toks, keep, false)
            };

            if k_keep == 0 {
                miss_streak = (miss_streak + 1).min(3);
                skip_left = (1usize << (miss_streak - 1)).min(3);
                let (next_tok, tgt_s) = target.forward_token_capture(cur_tok, true)?;
                stats.target_gpu_s += tgt_s;
                stats.single_calls += 1;
                stats.inject_gpu_s += self.inject_context(target, pos0, 1, 1)?;
                history.push(next_tok);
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

            let mut n_accepted = 0usize;
            while n_accepted < k_keep && preds[n_accepted] == cand_toks[n_accepted] {
                n_accepted += 1;
            }
            stats.total_accepted += n_accepted;
            if from_pld {
                stats.pld_calls += 1;
                stats.pld_accepted += n_accepted;
                if n_accepted < 2 {
                    pld_cooldown = 3;
                }
            } else if p_stop > 0.0 {
                if n_accepted >= 1 {
                    miss_streak = 0;
                } else {
                    miss_streak = (miss_streak + 1).min(3);
                    skip_left = (1usize << (miss_streak - 1)).min(3);
                }
            }

            let n_keep = n_accepted + 1;
            let mut stopped = false;
            let mut actual_keep = 0usize;
            for &tok in &cand_toks[..n_accepted] {
                actual_keep += 1;
                history.push(tok);
                if produced < n_gen {
                    produced += 1;
                    if !on_token(tok)? {
                        stopped = true;
                        break;
                    }
                }
            }
            let bonus_tok = preds[n_accepted];
            if !stopped {
                actual_keep = n_keep;
                history.push(bonus_tok);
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

    /// Stream exact lossless stochastic speculative decoding (`temperature > 0`) using DFlash2 selector probabilities.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_sampled_stream<F>(
        &mut self,
        target: &mut InklingModel,
        sampler: &mut Sampler,
        first_tok: u32,
        n_gen: usize,
        k_max: usize,
        mut on_token: F,
    ) -> Result<SpecDecodeStats, String>
    where
        F: FnMut(u32) -> Result<bool, String>,
    {
        let mut stats = SpecDecodeStats::default();
        if n_gen == 0 {
            return Ok(stats);
        }
        let mut produced = 1usize;
        if !on_token(first_tok)? {
            stats.tokens_generated = produced;
            return Ok(stats);
        }
        let mut cur_tok = first_tok;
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
                let next_tok = sampler.sample(target.logits());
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
            let (cand_toks, _, dft_s) =
                self.draft_block_sampled(target, pos0, cur_tok, k_run, temp, &draft_u)?;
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
                sampler.filtered_probs_into(row, &mut target_probs);
                let dt = cand_toks[step];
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
                    n_accepted += 1;
                } else {
                    for (&cid, &qv) in row_cids.iter().zip(row_q.iter()) {
                        let idx = cid as usize;
                        if idx < VOCAB_UNPADDED {
                            target_probs[idx] = (target_probs[idx] - qv).max(0.0);
                        }
                    }
                    bonus_tok = sampler.sample_from_weights(&target_probs);
                    rejected = true;
                    break;
                }
            }
            if !rejected {
                let bonus_row = &v_logits[k_run * VOCAB_UNPADDED..(k_run + 1) * VOCAB_UNPADDED];
                bonus_tok = sampler.sample(bonus_row);
            }
            stats.total_accepted += n_accepted;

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
        batch.set_buffer(2, &self.q8_buf, weight_off);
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
        batch.set_buffer(3, &self.q8_buf, base_off);
        batch.set_buffer(4, out, 0);
        batch.dispatch(((N_EMBD + 63) / 64, DFLASH2_BLOCK, 1), (64, 1, 1));
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_q8_small(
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
        batch.set_pipeline(&self.pipes.gemm_q8_small);
        batch.set_bytes(0, &params);
        batch.set_buffer(1, &self.q8_buf, w_off);
        batch.set_buffer(2, x, x_off);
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
        x_off: usize,
        dst: &MetalBuffer,
        m: usize,
        n: usize,
        k: usize,
    ) {
        if m <= 8 {
            self.encode_q8_small(batch, w_off, x, x_off, dst, m, n, k);
        } else {
            let params = Dflash2GemmParams {
                m: m as u32,
                n: n as u32,
                k: k as u32,
            };
            batch.set_pipeline(target.gemm_q8_0_pipeline());
            batch.set_bytes(0, &params);
            batch.set_buffer(1, &self.q8_buf, w_off);
            batch.set_buffer(2, x, x_off);
            batch.set_buffer(3, dst, 0);
            batch.dispatch(((n + 31) / 32, (m + 31) / 32, 1), (128, 1, 1));
        }
    }
}

/// Choose the DFlash2 verification depth minimizing expected milliseconds per committed token on M1 Max.
pub fn select_dflash2_depth(cand_probs: &[f32], p_stop: f32) -> usize {
    const DRAFT_MS: f32 = 8.15;
    const VERIFY_MS: [f32; 8] = [19.5, 32.05, 37.2, 42.45, 49.0, 55.46, 60.3, 65.19];

    let mut best_k = 0usize;
    let mut best_ms_per_tok = DRAFT_MS + VERIFY_MS[0];
    let mut survival = 1.0f32;
    let mut expected_toks = 1.0f32;
    for (idx, &pr) in cand_probs.iter().enumerate() {
        if p_stop > 0.0 && pr < p_stop {
            break;
        }
        survival *= (pr * 0.94).clamp(0.0, 1.0);
        expected_toks += survival;
        let k = idx + 1;
        let ms_per_tok = (DRAFT_MS + VERIFY_MS[k]) / expected_toks;
        if ms_per_tok < best_ms_per_tok {
            best_ms_per_tok = ms_per_tok;
            best_k = k;
        }
    }
    best_k
}
