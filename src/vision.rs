use std::path::Path;

use crate::gguf::{GgmlType, GgufFile, GgufValue};
use crate::image::{
    decode_image_rgb, fnv1a_hash64, preprocess_inkling2_image, PreprocessedImage, VISION_MERGE_SIZE,
    VISION_PATCH_SIZE,
};
use crate::metal::{ComputePipeline, MetalBuffer, MetalContext};
use crate::model::{InklingModel, N_EMBD};

const VISION_SHADER_SRC: &str = include_str!("../shaders/vision.metal");

const VIT_LAYERS: usize = 23;
const VIT_HIDDEN: usize = 1024;
const VIT_HEADS: usize = 16;
const VIT_FFN: usize = 4096;
const VIT_POS_SIDE: usize = 32;
const VIT_ROPE_THETA: f32 = 10_000.0;
const VIT_LN_EPS: f32 = 1.0e-5;
const VIT_PATCH_ELEMS: usize = 3 * VISION_PATCH_SIZE * VISION_PATCH_SIZE;
const VIT_MERGED_DIM: usize = VIT_HIDDEN * VISION_MERGE_SIZE * VISION_MERGE_SIZE;

#[repr(C)]
#[derive(Clone, Copy)]
struct VisionPatchParams {
    n_patches: u32,
    grid_w: u32,
    grid_h: u32,
    pos_side: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct VisionNormParams {
    d: u32,
    n_rows: u32,
    eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct VisionGemmParams {
    m: u32,
    n: u32,
    k: u32,
    has_bias: u32,
    act_gelu: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct VisionRope2dParams {
    n_pos: u32,
    grid_w: u32,
    n_head: u32,
    rope_theta: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct VisionAttnParams {
    n_pos: u32,
    n_head: u32,
    scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct VisionMergeParams {
    grid_w: u32,
    grid_h: u32,
    d: u32,
}

struct VisionPipelines {
    patch_embed: ComputePipeline,
    layernorm: ComputePipeline,
    gemm_q8: ComputePipeline,
    gemm_q8_ls_res: ComputePipeline,
    rope_2d: ComputePipeline,
    flash_attn: ComputePipeline,
    patch_merge: ComputePipeline,
}

struct VisionLayerOffsets {
    ln1_w: usize,
    ln1_b: usize,
    q_w: usize,
    q_b: usize,
    k_w: usize,
    k_b: usize,
    v_w: usize,
    v_b: usize,
    o_w: usize,
    o_b: usize,
    ls1_w: usize,
    ln2_w: usize,
    ln2_b: usize,
    ffn_up_w: usize,
    ffn_up_b: usize,
    ffn_down_w: usize,
    ffn_down_b: usize,
    ls2_w: usize,
}

struct VisionScratch {
    cap_pos: usize,
    patches: MetalBuffer,
    cur: MetalBuffer,
    normed: MetalBuffer,
    q: MetalBuffer,
    k: MetalBuffer,
    v: MetalBuffer,
    attn_out: MetalBuffer,
    ffn_hid: MetalBuffer,
    merged: MetalBuffer,
    proj_hid: MetalBuffer,
    proj_out: MetalBuffer,
}

/// Encoded image ready for direct injection into `InklingModel` (bypassing `token_embd_norm`).
pub struct EncodedImage {
    pub embeddings: Vec<f32>,
    pub n_tokens: usize,
    pub n_tokens_x: usize,
    pub n_tokens_y: usize,
    pub orig_w: usize,
    pub orig_h: usize,
    pub gpu_seconds: f64,
    pub content_hash: u64,
}

/// Native Metal 23-layer Inkling-2-Mini ViT + 2x2 patch-merge MLP projector (`mmproj`).
pub struct VisionEncoder {
    weights: MetalBuffer,
    pipes: VisionPipelines,
    image_mean: [f32; 3],
    image_std: [f32; 3],
    patch_embd_w: usize,
    pos_embd_w: usize,
    cls_embd: usize,
    cls_pos_w: usize,
    pre_ln_w: usize,
    pre_ln_b: usize,
    layers: Vec<VisionLayerOffsets>,
    mm1_w: usize,
    mm2_w: usize,
    scratch: VisionScratch,
}

fn require_tensor(gguf: &GgufFile, name: &str, expected_type: GgmlType) -> Result<usize, String> {
    let info = gguf.tensor(name)?;
    if info.ggml_type != expected_type {
        return Err(format!(
            "mmproj tensor '{name}' has type {:?}, expected {:?}",
            info.ggml_type, expected_type
        ));
    }
    Ok(info.abs_offset)
}

fn read_rgb_triple(gguf: &GgufFile, key: &str, default: [f32; 3]) -> [f32; 3] {
    let Some(GgufValue::Array(arr)) = gguf.metadata.get(key) else {
        return default;
    };
    if arr.len() < 3 {
        return default;
    }
    let mut out = default;
    for (idx, val) in arr.iter().take(3).enumerate() {
        match val {
            GgufValue::F32(f) => out[idx] = *f,
            GgufValue::F64(f) => out[idx] = *f as f32,
            _ => {}
        }
    }
    out
}

impl VisionScratch {
    fn allocate(ctx: &MetalContext, cap_pos: usize) -> Result<Self, String> {
        let cap_patches = cap_pos.saturating_sub(1).max(4);
        let cap_merged = (cap_patches / 4).max(1);
        Ok(Self {
            cap_pos,
            patches: ctx.alloc_shared(cap_patches * VIT_PATCH_ELEMS * 4)?,
            cur: ctx.alloc_shared(cap_pos * VIT_HIDDEN * 4)?,
            normed: ctx.alloc_shared(cap_pos * VIT_HIDDEN * 4)?,
            q: ctx.alloc_shared(cap_pos * VIT_HIDDEN * 4)?,
            k: ctx.alloc_shared(cap_pos * VIT_HIDDEN * 4)?,
            v: ctx.alloc_shared(cap_pos * VIT_HIDDEN * 4)?,
            attn_out: ctx.alloc_shared(cap_pos * VIT_HIDDEN * 4)?,
            ffn_hid: ctx.alloc_shared(cap_pos * VIT_FFN * 4)?,
            merged: ctx.alloc_shared(cap_merged * VIT_MERGED_DIM * 4)?,
            proj_hid: ctx.alloc_shared(cap_merged * VIT_FFN * 4)?,
            proj_out: ctx.alloc_shared(cap_merged * N_EMBD * 4)?,
        })
    }
}

impl VisionEncoder {
    /// Load `mmproj-Inkling-2-Mini-Q8_0.gguf` zero-copy onto Metal and compile vision kernels.
    pub fn load(path: &Path, target: &InklingModel) -> Result<Self, String> {
        let gguf = GgufFile::open(path)?;
        let ctx = target.metal_ctx();
        if let Some(GgufValue::String(ptype)) = gguf.metadata.get("clip.vision.projector_type") {
            if ptype != "inkling2v" {
                return Err(format!(
                    "unsupported mmproj projector_type '{ptype}', expected 'inkling2v'"
                ));
            }
        }
        let n_layers = match gguf.metadata.get("clip.vision.block_count") {
            Some(GgufValue::U32(v)) => *v as usize,
            Some(GgufValue::U64(v)) => *v as usize,
            Some(GgufValue::I32(v)) => *v as usize,
            _ => VIT_LAYERS,
        };
        if n_layers != VIT_LAYERS {
            return Err(format!(
                "unsupported vision block_count {n_layers}, expected {VIT_LAYERS}"
            ));
        }

        let image_mean = read_rgb_triple(&gguf, "clip.vision.image_mean", [0.5, 0.5, 0.5]);
        let image_std = read_rgb_triple(&gguf, "clip.vision.image_std", [0.5, 0.5, 0.5]);

        let patch_embd_w = require_tensor(&gguf, "v.patch_embd.weight", GgmlType::F32)?;
        let pos_embd_w = require_tensor(&gguf, "v.position_embd.weight", GgmlType::F32)?;
        let cls_embd = require_tensor(&gguf, "v.class_embd", GgmlType::F32)?;
        let cls_pos_w = require_tensor(&gguf, "v.class_position_embd.weight", GgmlType::F32)?;
        let pre_ln_w = require_tensor(&gguf, "v.pre_ln.weight", GgmlType::F32)?;
        let pre_ln_b = require_tensor(&gguf, "v.pre_ln.bias", GgmlType::F32)?;
        let mm1_w = require_tensor(&gguf, "mm.1.weight", GgmlType::Q8_0)?;
        let mm2_w = require_tensor(&gguf, "mm.2.weight", GgmlType::Q8_0)?;

        let mut layers = Vec::with_capacity(VIT_LAYERS);
        for l in 0..VIT_LAYERS {
            layers.push(VisionLayerOffsets {
                ln1_w: require_tensor(&gguf, &format!("v.blk.{l}.ln1.weight"), GgmlType::F32)?,
                ln1_b: require_tensor(&gguf, &format!("v.blk.{l}.ln1.bias"), GgmlType::F32)?,
                q_w: require_tensor(&gguf, &format!("v.blk.{l}.attn_q.weight"), GgmlType::Q8_0)?,
                q_b: require_tensor(&gguf, &format!("v.blk.{l}.attn_q.bias"), GgmlType::F32)?,
                k_w: require_tensor(&gguf, &format!("v.blk.{l}.attn_k.weight"), GgmlType::Q8_0)?,
                k_b: require_tensor(&gguf, &format!("v.blk.{l}.attn_k.bias"), GgmlType::F32)?,
                v_w: require_tensor(&gguf, &format!("v.blk.{l}.attn_v.weight"), GgmlType::Q8_0)?,
                v_b: require_tensor(&gguf, &format!("v.blk.{l}.attn_v.bias"), GgmlType::F32)?,
                o_w: require_tensor(&gguf, &format!("v.blk.{l}.attn_out.weight"), GgmlType::Q8_0)?,
                o_b: require_tensor(&gguf, &format!("v.blk.{l}.attn_out.bias"), GgmlType::F32)?,
                ls1_w: require_tensor(&gguf, &format!("v.blk.{l}.ls1.weight"), GgmlType::F32)?,
                ln2_w: require_tensor(&gguf, &format!("v.blk.{l}.ln2.weight"), GgmlType::F32)?,
                ln2_b: require_tensor(&gguf, &format!("v.blk.{l}.ln2.bias"), GgmlType::F32)?,
                ffn_up_w: require_tensor(&gguf, &format!("v.blk.{l}.ffn_up.weight"), GgmlType::Q8_0)?,
                ffn_up_b: require_tensor(&gguf, &format!("v.blk.{l}.ffn_up.bias"), GgmlType::F32)?,
                ffn_down_w: require_tensor(
                    &gguf,
                    &format!("v.blk.{l}.ffn_down.weight"),
                    GgmlType::Q8_0,
                )?,
                ffn_down_b: require_tensor(
                    &gguf,
                    &format!("v.blk.{l}.ffn_down.bias"),
                    GgmlType::F32,
                )?,
                ls2_w: require_tensor(&gguf, &format!("v.blk.{l}.ls2.weight"), GgmlType::F32)?,
            });
        }

        let weights = ctx.buffer_from_mmap_no_copy(gguf.mmap())?;

        let lib = ctx.compile_library(VISION_SHADER_SRC)?;
        let pipes = VisionPipelines {
            patch_embed: ctx.pipeline_from(&lib, "vision_patch_embed_f32")?,
            layernorm: ctx.pipeline_from(&lib, "vision_layernorm_f32")?,
            gemm_q8: ctx.pipeline_from(&lib, "vision_gemm_q8_0_f32")?,
            gemm_q8_ls_res: ctx.pipeline_from(&lib, "vision_gemm_q8_0_ls_res_f32")?,
            rope_2d: ctx.pipeline_from(&lib, "vision_rope_2d_f32")?,
            flash_attn: ctx.pipeline_from(&lib, "vision_flash_attn_f32")?,
            patch_merge: ctx.pipeline_from(&lib, "vision_patch_merge_2x2_f32")?,
        };

        let scratch = VisionScratch::allocate(ctx, 1025)?;
        Ok(Self {
            weights,
            pipes,
            image_mean,
            image_std,
            patch_embd_w,
            pos_embd_w,
            cls_embd,
            cls_pos_w,
            pre_ln_w,
            pre_ln_b,
            layers,
            mm1_w,
            mm2_w,
            scratch,
        })
    }

    /// Return total memory-mapped mmproj weight size in bytes.
    pub fn weight_bytes(&self) -> usize {
        self.weights.len()
    }

    /// Decode, preprocess, and encode raw image bytes (PNG/JPEG/WebP/HEIC/etc.) into `[n_tokens, 2304]` embeddings.
    pub fn encode_image_bytes(
        &mut self,
        target: &InklingModel,
        bytes: &[u8],
    ) -> Result<EncodedImage, String> {
        let content_hash = fnv1a_hash64(bytes);
        let rgb = decode_image_rgb(bytes)?;
        let pre = preprocess_inkling2_image(&rgb, self.image_mean, self.image_std);
        let (embeddings, gpu_seconds) = self.encode_preprocessed(target, &pre)?;
        Ok(EncodedImage {
            embeddings,
            n_tokens: pre.n_output_tokens(),
            n_tokens_x: pre.n_tokens_x,
            n_tokens_y: pre.n_tokens_y,
            orig_w: pre.orig_w,
            orig_h: pre.orig_h,
            gpu_seconds,
            content_hash,
        })
    }

    /// Encode a preprocessed patch grid through the 23-layer ViT and 2x2 MLP projector in one Metal command buffer.
    pub fn encode_preprocessed(
        &mut self,
        target: &InklingModel,
        img: &PreprocessedImage,
    ) -> Result<(Vec<f32>, f64), String> {
        let ctx = target.metal_ctx();
        let n_patches = img.n_patches();
        let n_pos = n_patches + 1;
        let n_out = img.n_output_tokens();
        if n_pos > self.scratch.cap_pos {
            let new_cap = n_pos.next_power_of_two().max(n_pos);
            self.scratch = VisionScratch::allocate(ctx, new_cap)?;
        }

        let patch_floats = img.patches.len();
        self.scratch.patches.as_mut_slice::<f32>()[..patch_floats].copy_from_slice(&img.patches);

        let batch = ctx.begin_batch()?;

        let patch_p = VisionPatchParams {
            n_patches: n_patches as u32,
            grid_w: img.grid_w as u32,
            grid_h: img.grid_h as u32,
            pos_side: VIT_POS_SIDE as u32,
        };
        batch.set_pipeline(&self.pipes.patch_embed);
        batch.set_bytes(0, &patch_p);
        batch.set_buffer(1, &self.scratch.patches, 0);
        batch.set_buffer(2, &self.weights, self.patch_embd_w);
        batch.set_buffer(3, &self.weights, self.pos_embd_w);
        batch.set_buffer(4, &self.weights, self.cls_embd);
        batch.set_buffer(5, &self.weights, self.cls_pos_w);
        batch.set_buffer(6, &self.scratch.cur, 0);
        batch.dispatch((VIT_HIDDEN / 16, n_pos, 1), (128, 1, 1));

        let pre_norm_p = VisionNormParams {
            d: VIT_HIDDEN as u32,
            n_rows: n_pos as u32,
            eps: VIT_LN_EPS,
        };
        batch.set_pipeline(&self.pipes.layernorm);
        batch.set_bytes(0, &pre_norm_p);
        batch.set_buffer(1, &self.scratch.cur, 0);
        batch.set_buffer(2, &self.weights, self.pre_ln_w);
        batch.set_buffer(3, &self.weights, self.pre_ln_b);
        batch.set_buffer(4, &self.scratch.cur, 0);
        batch.dispatch((n_pos, 1, 1), (128, 1, 1));

        let rope_p = VisionRope2dParams {
            n_pos: n_pos as u32,
            grid_w: img.grid_w as u32,
            n_head: VIT_HEADS as u32,
            rope_theta: VIT_ROPE_THETA,
        };
        let attn_p = VisionAttnParams {
            n_pos: n_pos as u32,
            n_head: VIT_HEADS as u32,
            scale: (64.0f32).sqrt().recip(),
        };
        let qkv_p = VisionGemmParams {
            m: n_pos as u32,
            n: VIT_HIDDEN as u32,
            k: VIT_HIDDEN as u32,
            has_bias: 1,
            act_gelu: 0,
        };
        let ffn_up_p = VisionGemmParams {
            m: n_pos as u32,
            n: VIT_FFN as u32,
            k: VIT_HIDDEN as u32,
            has_bias: 1,
            act_gelu: 1,
        };
        let ffn_dn_p = VisionGemmParams {
            m: n_pos as u32,
            n: VIT_HIDDEN as u32,
            k: VIT_FFN as u32,
            has_bias: 1,
            act_gelu: 0,
        };
        let tg_m = n_pos.div_ceil(32);

        for layer in &self.layers {
            batch.set_pipeline(&self.pipes.layernorm);
            batch.set_bytes(0, &pre_norm_p);
            batch.set_buffer(1, &self.scratch.cur, 0);
            batch.set_buffer(2, &self.weights, layer.ln1_w);
            batch.set_buffer(3, &self.weights, layer.ln1_b);
            batch.set_buffer(4, &self.scratch.normed, 0);
            batch.dispatch((n_pos, 1, 1), (128, 1, 1));

            batch.set_pipeline(&self.pipes.gemm_q8);
            batch.set_bytes(0, &qkv_p);
            batch.set_buffer(1, &self.weights, layer.q_w);
            batch.set_buffer(2, &self.scratch.normed, 0);
            batch.set_buffer(3, &self.weights, layer.q_b);
            batch.set_buffer(4, &self.scratch.q, 0);
            batch.dispatch((VIT_HIDDEN / 32, tg_m, 1), (128, 1, 1));

            batch.set_buffer(1, &self.weights, layer.k_w);
            batch.set_buffer(3, &self.weights, layer.k_b);
            batch.set_buffer(4, &self.scratch.k, 0);
            batch.dispatch((VIT_HIDDEN / 32, tg_m, 1), (128, 1, 1));

            batch.set_buffer(1, &self.weights, layer.v_w);
            batch.set_buffer(3, &self.weights, layer.v_b);
            batch.set_buffer(4, &self.scratch.v, 0);
            batch.dispatch((VIT_HIDDEN / 32, tg_m, 1), (128, 1, 1));

            batch.set_pipeline(&self.pipes.rope_2d);
            batch.set_bytes(0, &rope_p);
            batch.set_buffer(1, &self.scratch.q, 0);
            batch.set_buffer(2, &self.scratch.k, 0);
            batch.dispatch((1, VIT_HEADS, n_pos), (16, 1, 1));

            batch.set_pipeline(&self.pipes.flash_attn);
            batch.set_bytes(0, &attn_p);
            batch.set_buffer(1, &self.scratch.q, 0);
            batch.set_buffer(2, &self.scratch.k, 0);
            batch.set_buffer(3, &self.scratch.v, 0);
            batch.set_buffer(4, &self.scratch.attn_out, 0);
            batch.dispatch((VIT_HEADS, n_pos.div_ceil(4), 1), (128, 1, 1));

            batch.set_pipeline(&self.pipes.gemm_q8_ls_res);
            batch.set_bytes(0, &qkv_p);
            batch.set_buffer(1, &self.weights, layer.o_w);
            batch.set_buffer(2, &self.scratch.attn_out, 0);
            batch.set_buffer(3, &self.weights, layer.o_b);
            batch.set_buffer(4, &self.weights, layer.ls1_w);
            batch.set_buffer(5, &self.scratch.cur, 0);
            batch.dispatch((VIT_HIDDEN / 32, tg_m, 1), (128, 1, 1));

            batch.set_pipeline(&self.pipes.layernorm);
            batch.set_bytes(0, &pre_norm_p);
            batch.set_buffer(1, &self.scratch.cur, 0);
            batch.set_buffer(2, &self.weights, layer.ln2_w);
            batch.set_buffer(3, &self.weights, layer.ln2_b);
            batch.set_buffer(4, &self.scratch.normed, 0);
            batch.dispatch((n_pos, 1, 1), (128, 1, 1));

            batch.set_pipeline(&self.pipes.gemm_q8);
            batch.set_bytes(0, &ffn_up_p);
            batch.set_buffer(1, &self.weights, layer.ffn_up_w);
            batch.set_buffer(2, &self.scratch.normed, 0);
            batch.set_buffer(3, &self.weights, layer.ffn_up_b);
            batch.set_buffer(4, &self.scratch.ffn_hid, 0);
            batch.dispatch((VIT_FFN / 32, tg_m, 1), (128, 1, 1));

            batch.set_pipeline(&self.pipes.gemm_q8_ls_res);
            batch.set_bytes(0, &ffn_dn_p);
            batch.set_buffer(1, &self.weights, layer.ffn_down_w);
            batch.set_buffer(2, &self.scratch.ffn_hid, 0);
            batch.set_buffer(3, &self.weights, layer.ffn_down_b);
            batch.set_buffer(4, &self.weights, layer.ls2_w);
            batch.set_buffer(5, &self.scratch.cur, 0);
            batch.dispatch((VIT_HIDDEN / 32, tg_m, 1), (128, 1, 1));
        }

        let merge_p = VisionMergeParams {
            grid_w: img.grid_w as u32,
            grid_h: img.grid_h as u32,
            d: VIT_HIDDEN as u32,
        };
        batch.set_pipeline(&self.pipes.patch_merge);
        batch.set_bytes(0, &merge_p);
        batch.set_buffer(1, &self.scratch.cur, 0);
        batch.set_buffer(2, &self.scratch.merged, 0);
        batch.dispatch(((VIT_HIDDEN / 4).div_ceil(64), n_out, 1), (64, 1, 1));

        let tg_out_m = n_out.div_ceil(32);
        let mm1_p = VisionGemmParams {
            m: n_out as u32,
            n: VIT_FFN as u32,
            k: VIT_MERGED_DIM as u32,
            has_bias: 0,
            act_gelu: 1,
        };
        batch.set_pipeline(&self.pipes.gemm_q8);
        batch.set_bytes(0, &mm1_p);
        batch.set_buffer(1, &self.weights, self.mm1_w);
        batch.set_buffer(2, &self.scratch.merged, 0);
        batch.set_buffer(3, &self.weights, self.pre_ln_b);
        batch.set_buffer(4, &self.scratch.proj_hid, 0);
        batch.dispatch((VIT_FFN / 32, tg_out_m, 1), (128, 1, 1));

        let mm2_p = VisionGemmParams {
            m: n_out as u32,
            n: N_EMBD as u32,
            k: VIT_FFN as u32,
            has_bias: 0,
            act_gelu: 0,
        };
        batch.set_bytes(0, &mm2_p);
        batch.set_buffer(1, &self.weights, self.mm2_w);
        batch.set_buffer(2, &self.scratch.proj_hid, 0);
        batch.set_buffer(3, &self.weights, self.pre_ln_b);
        batch.set_buffer(4, &self.scratch.proj_out, 0);
        batch.dispatch((N_EMBD.div_ceil(32), tg_out_m, 1), (128, 1, 1));

        let timing = batch.commit_and_wait();
        let out_floats = n_out * N_EMBD;
        let out = self.scratch.proj_out.as_slice::<f32>()[..out_floats].to_vec();
        Ok((out, timing.gpu_seconds))
    }
}
