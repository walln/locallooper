mod chat;
mod dflash2;
mod dspark;
mod expert_store;
mod gguf;
mod grammar;
mod image;
mod json;
mod metal;
mod model;
mod pld;
mod prefix_cache;
mod quant_ref;
mod sampler;
mod server;
mod vision;
mod vocab;

use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::time::Instant;

use crate::chat::{render_chat_prompt, InklingStreamParser, StreamEvent};
use crate::dflash2::Dflash2Model;
use crate::dspark::DsparkModel;
use crate::expert_store::pack_experts;
use crate::gguf::GgufFile;
use crate::image::decode_image_rgb;
use crate::json::JsonValue;
use crate::metal::{MetalBuffer, MetalContext};
use crate::model::{InklingModel, KvMode, PromptSegment};
use crate::sampler::{Sampler, SamplingParams};
use crate::server::{run_server, ServerConfig};
use crate::vision::VisionEncoder;
use crate::vocab::Vocab;

const GEMV_SHADER_SRC: &str = include_str!("../shaders/gemv.metal");

#[repr(C)]
#[derive(Clone, Copy)]
struct GemvParams {
    k: u32,
    n: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct QgrsParams {
    k: u32,
    n_q: u32,
    n_g: u32,
    n_r: u32,
    n_s: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct MoeParams {
    k: u32,
    n: u32,
    expert_stride_bytes: u32,
}

fn top_k_logprobs(logits: &[f32], k: usize) -> Vec<(u32, f32)> {
    let mut max_v = f32::NEG_INFINITY;
    for &x in logits {
        if x > max_v {
            max_v = x;
        }
    }
    let mut sum_e = 0.0f64;
    for &x in logits {
        sum_e += ((x - max_v) as f64).exp();
    }
    let log_z = (max_v as f64) + sum_e.ln();

    let mut top: Vec<(u32, f32)> = Vec::with_capacity(k + 1);
    for (idx, &x) in logits.iter().enumerate() {
        let lp = (x as f64 - log_z) as f32;
        if top.len() < k || lp > top[top.len() - 1].1 {
            top.push((idx as u32, lp));
            top.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            if top.len() > k {
                top.pop();
            }
        }
    }
    top
}

fn logprob_of(logits: &[f32], token_id: u32) -> f32 {
    let mut max_v = f32::NEG_INFINITY;
    for &x in logits {
        if x > max_v {
            max_v = x;
        }
    }
    let mut sum_e = 0.0f64;
    for &x in logits {
        sum_e += ((x - max_v) as f64).exp();
    }
    let log_z = (max_v as f64) + sum_e.ln();
    (logits[token_id as usize] as f64 - log_z) as f32
}

fn run_verify_oracle(model_path: &PathBuf, oracle_path: &PathBuf, kv_mode: KvMode) -> Result<(), String> {
    let raw = fs::read_to_string(oracle_path)
        .map_err(|e| format!("failed to read {}: {e}", oracle_path.display()))?;
    let root = JsonValue::parse(&raw)?;
    let profiles = root
        .as_obj()?
        .get("profiles")
        .ok_or("missing profiles")?
        .as_obj()?;
    let bat_cases = profiles
        .get("f16_kv_resident_no_dspark")
        .ok_or("missing f16_kv_resident_no_dspark")?
        .as_arr()?;
    let ub1_cases = profiles.get("f16_kv_resident_ub1_no_dspark").and_then(|v| v.as_arr().ok());

    let t_load = Instant::now();
    let mut model = InklingModel::load(model_path, 4096, kv_mode)?;
    let vocab = Vocab::from_gguf_path(model_path)?;
    println!(
        "Loaded {} on {} in {:.2}s (kv_mode={kv_mode:?}, KV cache: {:.1} MiB)",
        model_path.display(),
        model.device_name(),
        t_load.elapsed().as_secs_f64(),
        (model.kv_cache_bytes() as f64) / (1024.0 * 1024.0)
    );

    let mut total_tf_steps = 0usize;
    let mut total_tf_top1_match = 0usize;
    let mut sum_lp_err = 0.0f64;
    let mut max_lp_err = 0.0f64;

    for (case_idx, case_val) in bat_cases.iter().enumerate() {
        let obj = case_val.as_obj()?;
        let name = obj.get("name").ok_or("missing name")?.as_str()?;
        let prompt_tokens: Vec<u32> = obj
            .get("prompt_tokens")
            .ok_or("missing prompt_tokens")?
            .as_arr()?
            .iter()
            .map(|v| Ok(v.as_f64()? as u32))
            .collect::<Result<_, String>>()?;
        let bat_tokens: Vec<u32> = obj
            .get("generated_tokens")
            .ok_or("missing generated_tokens")?
            .as_arr()?
            .iter()
            .map(|v| Ok(v.as_f64()? as u32))
            .collect::<Result<_, String>>()?;
        let bat_top_lps = obj
            .get("top_logprobs")
            .ok_or("missing top_logprobs")?
            .as_arr()?;
        let ub1_tokens: Option<Vec<u32>> = ub1_cases
            .and_then(|arr| arr.get(case_idx))
            .and_then(|v| v.as_obj().ok())
            .and_then(|m| m.get("generated_tokens"))
            .and_then(|v| v.as_arr().ok())
            .map(|arr| {
                arr.iter()
                    .map(|v| v.as_f64().unwrap_or(0.0) as u32)
                    .collect()
            });

        model.reset();
        let t_prefill_wall = Instant::now();
        let (first_tok, prefill_gpu_s) = model.prefill_tokens(&prompt_tokens)?;
        let prefill_wall_s = t_prefill_wall.elapsed().as_secs_f64();

        let our_top0 = top_k_logprobs(model.logits(), 5);

        let mut generated = Vec::with_capacity(bat_tokens.len());
        generated.push(first_tok);

        let mut cur_tok = first_tok;
        let mut decode_gpu_s = 0.0;
        let t_decode_wall = Instant::now();
        for _ in 1..bat_tokens.len() {
            let (next_tok, step_gpu_s) = model.forward_token(cur_tok, true)?;
            decode_gpu_s += step_gpu_s;
            generated.push(next_tok);
            cur_tok = next_tok;
        }
        let decode_wall_s = t_decode_wall.elapsed().as_secs_f64();
        let decode_steps = (bat_tokens.len() - 1) as f64;

        let bat_prefix = generated
            .iter()
            .zip(bat_tokens.iter())
            .take_while(|(a, b)| a == b)
            .count();
        let ub1_prefix = ub1_tokens.as_ref().map(|u| {
            generated
                .iter()
                .zip(u.iter())
                .take_while(|(a, b)| a == b)
                .count()
        });

        model.reset();
        let (tf_first, _) = model.prefill_tokens(&prompt_tokens)?;
        let mut case_tf_match = 0usize;
        let mut case_lp_sum = 0.0f64;
        let mut case_lp_max = 0.0f64;
        for step in 0..bat_tokens.len() {
            let pred = if step == 0 {
                tf_first
            } else {
                model.forward_token(bat_tokens[step - 1], true)?.0
            };
            let exp_tok = bat_tokens[step];
            let exp_lp = bat_top_lps[step].as_arr()?[0]
                .as_obj()?
                .get("logprob")
                .ok_or("lp")?
                .as_f64()? as f32;
            let our_lp = logprob_of(model.logits(), exp_tok);
            let err = (our_lp - exp_lp).abs() as f64;
            case_lp_sum += err;
            if err > case_lp_max {
                case_lp_max = err;
            }
            if pred == exp_tok {
                case_tf_match += 1;
            }
        }
        total_tf_steps += bat_tokens.len();
        total_tf_top1_match += case_tf_match;
        sum_lp_err += case_lp_sum;
        if case_lp_max > max_lp_err {
            max_lp_err = case_lp_max;
        }

        println!("\n=== Case: {name} ({} prompt, {} gen) ===", prompt_tokens.len(), bat_tokens.len());
        println!(
            "  Prefill: wall {:.1} ms ({:.1} tok/s) | gpu {:.1} ms ({:.1} tok/s)",
            prefill_wall_s * 1e3,
            (prompt_tokens.len() as f64) / prefill_wall_s,
            prefill_gpu_s * 1e3,
            (prompt_tokens.len() as f64) / prefill_gpu_s,
        );
        println!(
            "  Decode:  wall {:.1} ms ({:.2} tok/s) | gpu {:.1} ms ({:.2} tok/s)  [atomic-engine baseline: ~21.5 tok/s]",
            decode_wall_s * 1e3,
            decode_steps / decode_wall_s,
            decode_gpu_s * 1e3,
            decode_steps / decode_gpu_s,
        );
        println!(
            "  Greedy prefix match: vs batched={bat_prefix}/{} | vs ub=1={:?}/{}",
            bat_tokens.len(),
            ub1_prefix,
            bat_tokens.len()
        );
        println!(
            "  Teacher-forced: top-1={case_tf_match}/{} | logprob MAE={:.4} | max_err={:.4}",
            bat_tokens.len(),
            case_lp_sum / (bat_tokens.len() as f64),
            case_lp_max
        );
        println!("  Step-0 top-5 ours:   {our_top0:?}");
        println!("  Decoded text: {:?}", vocab.decode(&generated, true));
    }

    let mae = sum_lp_err / (total_tf_steps as f64);
    println!(
        "\nSummary: teacher-forced top-1 = {total_tf_top1_match}/{total_tf_steps} ({:.2}%), logprob MAE = {mae:.4}, max = {max_lp_err:.4}",
        100.0 * (total_tf_top1_match as f64) / (total_tf_steps as f64)
    );
    if mae > 0.05 || total_tf_top1_match + 2 < total_tf_steps {
        return Err(format!(
            "oracle parity below threshold (top1={total_tf_top1_match}/{total_tf_steps}, mae={mae:.4})"
        ));
    }
    Ok(())
}

fn make_test_vec(len: usize, seed: u64) -> Vec<f32> {
    let mut state = seed;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u = ((state >> 40) as f32) / ((1u32 << 24) as f32);
        out.push((u - 0.5) * 2.0);
    }
    out
}

fn check_close(label: &str, gpu: &[f32], cpu: &[f32], tol: f32) {
    assert_eq!(gpu.len(), cpu.len(), "{label}: length mismatch");
    let mut max_abs = 0.0f32;
    let mut dot = 0.0f64;
    let mut norm_g = 0.0f64;
    let mut norm_c = 0.0f64;
    for (&g, &c) in gpu.iter().zip(cpu.iter()) {
        assert!(g.is_finite() && c.is_finite(), "{label}: non-finite value");
        let diff = (g - c).abs();
        if diff > max_abs {
            max_abs = diff;
        }
        dot += (g as f64) * (c as f64);
        norm_g += (g as f64) * (g as f64);
        norm_c += (c as f64) * (c as f64);
    }
    let cosine = dot / (norm_g.sqrt() * norm_c.sqrt()).max(1e-30);
    println!("  [OK] {label:22} max_abs={max_abs:.2e}  cosine={cosine:.7}");
    assert!(
        max_abs <= tol && cosine > 0.99999,
        "{label}: accuracy check failed (max_abs={max_abs}, cosine={cosine})"
    );
}

fn bench_kernel<F>(label: &str, bytes_per_call: usize, iters: usize, mut run: F) -> f64
where
    F: FnMut() -> f64,
{
    let _ = run();
    let _ = run();
    let mut best_sec = f64::INFINITY;
    let mut sum_sec = 0.0;
    for _ in 0..iters {
        let s = run();
        if s < best_sec {
            best_sec = s;
        }
        sum_sec += s;
    }
    let avg_sec = sum_sec / (iters as f64);
    let gbps_best = (bytes_per_call as f64) / best_sec / 1e9;
    let gbps_avg = (bytes_per_call as f64) / avg_sec / 1e9;
    println!(
        "  {label:24} | {:7.2} MiB | best {:7.1} us ({:6.1} GB/s) | avg {:7.1} us ({:6.1} GB/s)",
        (bytes_per_call as f64) / (1024.0 * 1024.0),
        best_sec * 1e6,
        gbps_best,
        avg_sec * 1e6,
        gbps_avg
    );
    avg_sec
}

fn dispatch_single_gemv(
    ctx: &MetalContext,
    pipe: &metal::ComputePipeline,
    weights_buf: &MetalBuffer,
    weight_offset: usize,
    x_buf: &MetalBuffer,
    out_buf: &MetalBuffer,
    k: usize,
    n: usize,
    rows_per_tg: usize,
    repeats: usize,
) -> f64 {
    let params = GemvParams {
        k: k as u32,
        n: n as u32,
    };
    let tgs = (n + rows_per_tg - 1) / rows_per_tg;
    let batch = ctx.begin_batch().expect("begin_batch");
    batch.set_pipeline(pipe);
    batch.set_bytes(0, &params);
    batch.set_buffer(1, weights_buf, weight_offset);
    batch.set_buffer(2, x_buf, 0);
    batch.set_buffer(3, out_buf, 0);
    for _ in 0..repeats {
        batch.dispatch((tgs, 1, 1), (64, 1, 1));
    }
    batch.commit_and_wait().gpu_seconds / (repeats as f64)
}

fn run_phase1_suite(model_path: &PathBuf) -> Result<(), String> {
    let gguf = GgufFile::open(model_path)?;
    let ctx = MetalContext::new(GEMV_SHADER_SRC)?;
    println!(
        "Device: {} | working_set={:.2} GiB | max_buf={:.2} GiB",
        ctx.device_name(),
        (ctx.recommended_working_set_bytes() as f64) / (1024.0 * 1024.0 * 1024.0),
        (ctx.max_buffer_bytes() as f64) / (1024.0 * 1024.0 * 1024.0)
    );
    let weights_buf = ctx.buffer_from_mmap_no_copy(gguf.mmap())?;
    let p_q8 = ctx.pipeline("gemv_q8_0")?;
    let p_qgrs = ctx.pipeline("gemv_q8_0_qgrs")?;
    let p_iq2 = ctx.pipeline("gemv_iq2_xxs")?;
    let p_iq2_situ = ctx.pipeline("gemv_iq2_xxs_situ")?;
    let p_q2 = ctx.pipeline("gemv_q2_0")?;
    let p_iq4 = ctx.pipeline("gemv_iq4_nl")?;
    let p_q6 = ctx.pipeline("gemv_q6_k")?;
    let p_emb = ctx.pipeline("embed_q4_k")?;
    let p_moe_gu = ctx.pipeline("moe_iq2_xxs_situ_8exp")?;
    let p_moe_q2 = ctx.pipeline("moe_q2_0_down_8exp_split")?;
    let p_moe_iq4 = ctx.pipeline("moe_iq4_nl_down_8exp_split")?;
    let p_moe_red = ctx.pipeline("moe_reduce_8exp")?;

    let x_2304 = make_test_vec(2304, 101);
    let x_1152 = make_test_vec(1152, 202);
    let x_2304_buf = ctx.buffer_from_slice(&x_2304)?;
    let x_1152_buf = ctx.buffer_from_slice(&x_1152)?;

    println!("\n=== Accuracy Verification vs Exact CPU Reference ===");
    let t_q = gguf.tensor("blk.0.attn_q.weight")?;
    let out_q = ctx.alloc_shared(3072 * 4)?;
    dispatch_single_gemv(&ctx, &p_q8, &weights_buf, t_q.abs_offset, &x_2304_buf, &out_q, 2304, 3072, 16, 1);
    check_close("Q8_0 attn_q", out_q.as_slice(), &quant_ref::gemv_q8_0_ref(gguf.tensor_bytes(t_q), &x_2304, 3072), 5e-4);

    let t_g = gguf.tensor("blk.0.attn_gate.weight")?;
    let t_r = gguf.tensor("blk.0.attn_rel.weight")?;
    let t_s = gguf.tensor("blk.0.attn_sink_proj.weight")?;
    let out_g = ctx.alloc_shared(3072 * 4)?;
    let out_r = ctx.alloc_shared(384 * 4)?;
    let out_s = ctx.alloc_shared(24 * 4)?;
    {
        let params = QgrsParams { k: 2304, n_q: 3072, n_g: 3072, n_r: 384, n_s: 24 };
        let batch = ctx.begin_batch()?;
        batch.set_pipeline(&p_qgrs);
        batch.set_bytes(0, &params);
        batch.set_buffer(1, &weights_buf, t_q.abs_offset);
        batch.set_buffer(2, &weights_buf, t_g.abs_offset);
        batch.set_buffer(3, &weights_buf, t_r.abs_offset);
        batch.set_buffer(4, &weights_buf, t_s.abs_offset);
        batch.set_buffer(5, &x_2304_buf, 0);
        batch.set_buffer(6, &out_q, 0);
        batch.set_buffer(7, &out_g, 0);
        batch.set_buffer(8, &out_r, 0);
        batch.set_buffer(9, &out_s, 0);
        batch.dispatch(((3072 + 3072 + 384 + 24 + 15) / 16, 1, 1), (64, 1, 1));
        batch.commit_and_wait();
    }
    check_close("Q8_0 fused QGRS (g)", out_g.as_slice(), &quant_ref::gemv_q8_0_ref(gguf.tensor_bytes(t_g), &x_2304, 3072), 5e-4);
    check_close("Q8_0 fused QGRS (r)", out_r.as_slice(), &quant_ref::gemv_q8_0_ref(gguf.tensor_bytes(t_r), &x_2304, 384), 5e-4);
    check_close("Q8_0 fused QGRS (s)", out_s.as_slice(), &quant_ref::gemv_q8_0_ref(gguf.tensor_bytes(t_s), &x_2304, 24), 5e-4);

    let t_gu = gguf.tensor("blk.6.ffn_gate_up_exps.weight")?;
    let exp_id = 17usize;
    let exp_bytes_gu = t_gu.expert_bytes();
    let out_gu = ctx.alloc_shared(2304 * 4)?;
    dispatch_single_gemv(&ctx, &p_iq2, &weights_buf, t_gu.abs_offset + exp_id * exp_bytes_gu, &x_2304_buf, &out_gu, 2304, 2304, 16, 1);
    let exp_slice_gu = &gguf.tensor_bytes(t_gu)[exp_id * exp_bytes_gu..(exp_id + 1) * exp_bytes_gu];
    let ref_gu = quant_ref::gemv_iq2_xxs_ref(exp_slice_gu, &x_2304, 2304);
    check_close("IQ2_XXS gate_up", out_gu.as_slice(), &ref_gu, 5e-4);

    let out_situ = ctx.alloc_shared(1152 * 4)?;
    dispatch_single_gemv(&ctx, &p_iq2_situ, &weights_buf, t_gu.abs_offset + exp_id * exp_bytes_gu, &x_2304_buf, &out_situ, 2304, 1152, 8, 1);
    check_close("IQ2_XXS fused SiTU", out_situ.as_slice(), &quant_ref::situ_ref(&ref_gu), 5e-4);

    let t_d_q2 = gguf.tensor("blk.6.ffn_down_exps.weight")?;
    let exp_bytes_q2 = t_d_q2.expert_bytes();
    let out_2304 = ctx.alloc_shared(2304 * 4)?;
    dispatch_single_gemv(&ctx, &p_q2, &weights_buf, t_d_q2.abs_offset + exp_id * exp_bytes_q2, &x_1152_buf, &out_2304, 1152, 2304, 16, 1);
    let ref_q2 = quant_ref::gemv_q2_0_ref(&gguf.tensor_bytes(t_d_q2)[exp_id * exp_bytes_q2..(exp_id + 1) * exp_bytes_q2], &x_1152, 2304);
    check_close("Q2_0 ffn_down", out_2304.as_slice(), &ref_q2, 5e-4);

    let t_d_iq4 = gguf.tensor("blk.15.ffn_down_exps.weight")?;
    let exp_bytes_iq4 = t_d_iq4.expert_bytes();
    dispatch_single_gemv(&ctx, &p_iq4, &weights_buf, t_d_iq4.abs_offset + exp_id * exp_bytes_iq4, &x_1152_buf, &out_2304, 1152, 2304, 16, 1);
    let ref_iq4 = quant_ref::gemv_iq4_nl_ref(&gguf.tensor_bytes(t_d_iq4)[exp_id * exp_bytes_iq4..(exp_id + 1) * exp_bytes_iq4], &x_1152, 2304);
    check_close("IQ4_NL ffn_down", out_2304.as_slice(), &ref_iq4, 5e-4);

    let t_head = gguf.tensor("output.weight")?;
    let out_head_sub = ctx.alloc_shared(4096 * 4)?;
    dispatch_single_gemv(&ctx, &p_q6, &weights_buf, t_head.abs_offset, &x_2304_buf, &out_head_sub, 2304, 4096, 16, 1);
    check_close("Q6_K lm_head (4096r)", out_head_sub.as_slice(), &quant_ref::gemv_q6_k_ref(&gguf.tensor_bytes(t_head)[..4096 * t_head.row_bytes()], &x_2304, 4096), 5e-4);

    let t_emb = gguf.tensor("token_embd.weight")?;
    let tok_id = 149862u32;
    {
        let k_u32 = 2304u32;
        let batch = ctx.begin_batch()?;
        batch.set_pipeline(&p_emb);
        batch.set_bytes(0, &k_u32);
        batch.set_bytes(1, &tok_id);
        batch.set_buffer(2, &weights_buf, t_emb.abs_offset);
        batch.set_buffer(3, &out_2304, 0);
        batch.dispatch(((2304 + 63) / 64, 1, 1), (64, 1, 1));
        batch.commit_and_wait();
    }
    let emb_row_bytes = &gguf.tensor_bytes(t_emb)[(tok_id as usize) * t_emb.row_bytes()..(tok_id as usize + 1) * t_emb.row_bytes()];
    check_close("Q4_K token_embd", out_2304.as_slice(), &quant_ref::dequant_q4_k_row_ref(emb_row_bytes, 2304), 1e-5);

    let test_exp_ids: [u32; 8] = [3, 17, 29, 44, 61, 88, 102, 125];
    let test_exp_wts: [f32; 8] = [1.4, 1.2, 1.1, 1.0, 0.9, 0.85, 0.8, 0.75];
    let exp_ids_buf = ctx.buffer_from_slice(&test_exp_ids)?;
    let exp_wts_buf = ctx.buffer_from_slice(&test_exp_wts)?;
    let moe_hidden_buf = ctx.alloc_shared(8 * 1152 * 4)?;
    let moe_partial_buf = ctx.alloc_shared(8 * 2304 * 4)?;
    let n_2304_u32 = 2304u32;
    {
        let params = MoeParams { k: 2304, n: 1152, expert_stride_bytes: exp_bytes_gu as u32 };
        let batch = ctx.begin_batch()?;
        batch.set_pipeline(&p_moe_gu);
        batch.set_bytes(0, &params);
        batch.set_buffer(1, &weights_buf, t_gu.abs_offset);
        batch.set_buffer(2, &exp_ids_buf, 0);
        batch.set_buffer(3, &x_2304_buf, 0);
        batch.set_buffer(4, &moe_hidden_buf, 0);
        batch.dispatch((1152 / 32, 8, 1), (128, 1, 1));
        batch.commit_and_wait();
    }
    let gpu_hid: Vec<f32> = moe_hidden_buf.as_slice::<f32>().to_vec();
    let mut ref_moe_hidden = Vec::with_capacity(8 * 1152);
    for &eid in &test_exp_ids {
        let sl = &gguf.tensor_bytes(t_gu)[(eid as usize) * exp_bytes_gu..(eid as usize + 1) * exp_bytes_gu];
        ref_moe_hidden.extend_from_slice(&quant_ref::situ_ref(&quant_ref::gemv_iq2_xxs_ref(sl, &x_2304, 2304)));
    }
    check_close("MoE 8-exp IQ2+SiTU", &gpu_hid, &ref_moe_hidden, 5e-3);

    {
        let params = MoeParams { k: 1152, n: 2304, expert_stride_bytes: exp_bytes_q2 as u32 };
        let batch = ctx.begin_batch()?;
        batch.set_pipeline(&p_moe_q2);
        batch.set_bytes(0, &params);
        batch.set_buffer(1, &weights_buf, t_d_q2.abs_offset);
        batch.set_buffer(2, &exp_ids_buf, 0);
        batch.set_buffer(3, &moe_hidden_buf, 0);
        batch.set_buffer(4, &moe_partial_buf, 0);
        batch.dispatch((2304 / 16, 8, 1), (64, 1, 1));
        batch.set_pipeline(&p_moe_red);
        batch.set_bytes(0, &n_2304_u32);
        batch.set_buffer(1, &moe_partial_buf, 0);
        batch.set_buffer(2, &exp_wts_buf, 0);
        batch.set_buffer(3, &out_2304, 0);
        batch.dispatch(((2304 + 63) / 64, 1, 1), (64, 1, 1));
        batch.commit_and_wait();
    }
    let mut ref_moe_q2 = vec![0.0f32; 2304];
    for (slot, &eid) in test_exp_ids.iter().enumerate() {
        let sl = &gguf.tensor_bytes(t_d_q2)[(eid as usize) * exp_bytes_q2..(eid as usize + 1) * exp_bytes_q2];
        let y = quant_ref::gemv_q2_0_ref(sl, &gpu_hid[slot * 1152..(slot + 1) * 1152], 2304);
        for i in 0..2304 {
            ref_moe_q2[i] += test_exp_wts[slot] * y[i];
        }
    }
    check_close("MoE 8-exp Q2_0 down", out_2304.as_slice(), &ref_moe_q2, 5e-3);

    {
        let params = MoeParams { k: 1152, n: 2304, expert_stride_bytes: exp_bytes_iq4 as u32 };
        let batch = ctx.begin_batch()?;
        batch.set_pipeline(&p_moe_iq4);
        batch.set_bytes(0, &params);
        batch.set_buffer(1, &weights_buf, t_d_iq4.abs_offset);
        batch.set_buffer(2, &exp_ids_buf, 0);
        batch.set_buffer(3, &moe_hidden_buf, 0);
        batch.set_buffer(4, &moe_partial_buf, 0);
        batch.dispatch((2304 / 16, 8, 1), (64, 1, 1));
        batch.set_pipeline(&p_moe_red);
        batch.set_bytes(0, &n_2304_u32);
        batch.set_buffer(1, &moe_partial_buf, 0);
        batch.set_buffer(2, &exp_wts_buf, 0);
        batch.set_buffer(3, &out_2304, 0);
        batch.dispatch(((2304 + 63) / 64, 1, 1), (64, 1, 1));
        batch.commit_and_wait();
    }
    let mut ref_moe_iq4 = vec![0.0f32; 2304];
    for (slot, &eid) in test_exp_ids.iter().enumerate() {
        let sl = &gguf.tensor_bytes(t_d_iq4)[(eid as usize) * exp_bytes_iq4..(eid as usize + 1) * exp_bytes_iq4];
        let y = quant_ref::gemv_iq4_nl_ref(sl, &gpu_hid[slot * 1152..(slot + 1) * 1152], 2304);
        for i in 0..2304 {
            ref_moe_iq4[i] += test_exp_wts[slot] * y[i];
        }
    }
    check_close("MoE 8-exp IQ4_NL down", out_2304.as_slice(), &ref_moe_iq4, 5e-3);

    let out_vocab = ctx.alloc_shared(200058 * 4)?;
    let head_bytes = 200058 * t_head.row_bytes();
    bench_kernel("Q6_K lm_head (200058r)", head_bytes, 10, || {
        dispatch_single_gemv(&ctx, &p_q6, &weights_buf, t_head.abs_offset, &x_2304_buf, &out_vocab, 2304, 200058, 16, 1)
    });
    Ok(())
}

fn run_bench_long_ctx(model_path: &PathBuf) -> Result<(), String> {
    let base_prompt = [
        200002u32, 200004, 34182, 279, 154554, 150628, 25, 220, 15, 200010, 200000, 200004,
        3711, 149878, 149911, 4123, 152743, 150131, 196997, 37777, 7, 77, 25, 150167, 8,
        197005, 150167, 63, 150151, 153135, 34086, 154302, 157191, 13, 200010, 200001,
    ];
    for kv_mode in [KvMode::F16, KvMode::TurboQuant] {
        let mut model = InklingModel::load(model_path, 8192, kv_mode)?;
        println!(
            "\n=== Long-Context Benchmark ({kv_mode:?}, max_ctx=8192, KV={:.1} MiB) ===",
            (model.kv_cache_bytes() as f64) / (1024.0 * 1024.0)
        );
        for &prompt_len in &[512usize, 2048usize] {
            let prompt: Vec<u32> = (0..prompt_len)
                .map(|i| base_prompt[i % base_prompt.len()])
                .collect();
            model.reset();
            let t0 = Instant::now();
            let (mut tok, pf_gpu_s) = model.prefill_tokens(&prompt)?;
            let pf_wall_s = t0.elapsed().as_secs_f64();

            let mut dec_gpu_s = 0.0;
            let t1 = Instant::now();
            for _ in 0..32 {
                let (nt, gs) = model.forward_token(tok, true)?;
                dec_gpu_s += gs;
                tok = nt;
            }
            let dec_wall_s = t1.elapsed().as_secs_f64();
            println!(
                "  len={prompt_len:4} | prefill: {:6.1} tok/s wall ({:6.1} tok/s gpu, {:.2}s) | decode@pos={prompt_len}: {:5.2} tok/s wall ({:5.2} tok/s gpu)",
                (prompt_len as f64) / pf_wall_s,
                (prompt_len as f64) / pf_gpu_s,
                pf_wall_s,
                32.0 / dec_wall_s,
                32.0 / dec_gpu_s,
            );
        }
    }
    Ok(())
}

fn run_verify_dspark(
    model_path: &PathBuf,
    dspark_path: &PathBuf,
    oracle_path: &PathBuf,
) -> Result<(), String> {
    let raw = fs::read_to_string(oracle_path)
        .map_err(|e| format!("failed to read {}: {e}", oracle_path.display()))?;
    let root = JsonValue::parse(&raw)?;
    let bat_cases = root
        .as_obj()?
        .get("profiles")
        .ok_or("missing profiles")?
        .as_obj()?
        .get("f16_kv_resident_no_dspark")
        .ok_or("missing f16_kv_resident_no_dspark")?
        .as_arr()?;

    let t_load = Instant::now();
    let mut target = InklingModel::load(model_path, 4096, KvMode::F16)?;
    let mut dspark = DsparkModel::load(dspark_path, &target)?;
    let vocab = Vocab::from_gguf_path(model_path)?;
    println!(
        "Loaded target + DSpark on {} in {:.2}s (target KV={:.1} MiB, DSpark KV={:.1} MiB)",
        target.device_name(),
        t_load.elapsed().as_secs_f64(),
        (target.kv_cache_bytes() as f64) / (1024.0 * 1024.0),
        (dspark.kv_cache_bytes() as f64) / (1024.0 * 1024.0),
    );

    let configs: &[(usize, f32)] = &[(5, 0.0), (7, 0.0), (7, 0.35), (7, 0.50)];
    for &(k_max, p_stop) in configs {
        println!("\n================ DSpark Config: k_max={k_max}, p_stop={p_stop:.2} ================");
        let mut total_toks = 0usize;
        let mut total_wall_s = 0.0;
        let mut total_gpu_s = 0.0;
        let mut total_drafted = 0usize;
        let mut total_accepted = 0usize;
        let mut total_verifies = 0usize;

        for case_val in bat_cases {
            let obj = case_val.as_obj()?;
            let name = obj.get("name").ok_or("missing name")?.as_str()?;
            let prompt_tokens: Vec<u32> = obj
                .get("prompt_tokens")
                .ok_or("missing prompt_tokens")?
                .as_arr()?
                .iter()
                .map(|v| Ok(v.as_f64()? as u32))
                .collect::<Result<_, String>>()?;
            let n_gen = 96usize;

            target.reset();
            let (base_first, _) = target.prefill_tokens(&prompt_tokens)?;
            let mut base_gen = Vec::with_capacity(n_gen);
            base_gen.push(base_first);
            let mut ctok = base_first;
            let t_base = Instant::now();
            for _ in 1..n_gen {
                let (nt, _) = target.forward_token(ctok, true)?;
                base_gen.push(nt);
                ctok = nt;
            }
            let base_tps = ((n_gen - 1) as f64) / t_base.elapsed().as_secs_f64();

            target.reset();
            let (spec_first, _, _) = dspark.prefill_pair(&mut target, &prompt_tokens)?;
            let t_spec = Instant::now();
            let (spec_gen, stats) = dspark.generate_greedy(&mut target, spec_first, n_gen, k_max, p_stop)?;
            let spec_wall_s = t_spec.elapsed().as_secs_f64();
            let spec_gpu_s = stats.draft_gpu_s + stats.target_gpu_s + stats.inject_gpu_s;

            let exact_match = base_gen
                .iter()
                .zip(spec_gen.iter())
                .take_while(|(a, b)| a == b)
                .count();
            let gen_after_first = n_gen - 1;
            let accept_pct = if stats.total_drafted > 0 {
                100.0 * (stats.total_accepted as f64) / (stats.total_drafted as f64)
            } else {
                0.0
            };
            let mean_per_step = if stats.verify_calls > 0 {
                (gen_after_first as f64) / ((stats.verify_calls + stats.single_calls) as f64)
            } else {
                1.0
            };
            let spec_wall_tps = (gen_after_first as f64) / spec_wall_s;
            let spec_gpu_tps = (gen_after_first as f64) / spec_gpu_s;

            println!(
                "  {name:14} | match={exact_match:2}/{n_gen} | base={base_tps:5.1} -> spec={spec_wall_tps:5.1} wall ({spec_gpu_tps:5.1} gpu) tok/s | acc={accept_pct:4.1}% ({mean_per_step:.2} tok/step) | dft={:.1}ms tgt={:.1}ms inj={:.1}ms",
                stats.draft_gpu_s * 1e3,
                stats.target_gpu_s * 1e3,
                stats.inject_gpu_s * 1e3,
            );
            if exact_match < n_gen {
                println!(
                    "    first diff at step {exact_match}: base={} ({:?}) vs spec={} ({:?})",
                    base_gen[exact_match],
                    vocab.decode(&[base_gen[exact_match]], false),
                    spec_gen[exact_match],
                    vocab.decode(&[spec_gen[exact_match]], false),
                );
            }
            total_toks += gen_after_first;
            total_wall_s += spec_wall_s;
            total_gpu_s += spec_gpu_s;
            total_drafted += stats.total_drafted;
            total_accepted += stats.total_accepted;
            total_verifies += stats.verify_calls + stats.single_calls;
        }
        println!(
            "  OVERALL        | wall={:.1} tok/s | gpu={:.1} tok/s | acc={:.1}% | {:.2} tok/step",
            (total_toks as f64) / total_wall_s,
            (total_toks as f64) / total_gpu_s,
            100.0 * (total_accepted as f64) / (total_drafted.max(1) as f64),
            (total_toks as f64) / (total_verifies.max(1) as f64),
        );
    }
    Ok(())
}

fn run_verify_tokenizer(model_path: &PathBuf, oracle_path: &PathBuf) -> Result<(), String> {
    let t0 = Instant::now();
    let vocab = Vocab::from_gguf_path(model_path)?;
    println!(
        "Loaded Inkling-2 BPE tokenizer in {:.2}s",
        t0.elapsed().as_secs_f64()
    );

    let raw = fs::read_to_string(oracle_path)
        .map_err(|e| format!("failed to read {}: {e}", oracle_path.display()))?;
    let root = JsonValue::parse(&raw)?;
    let bat_cases = root
        .as_obj()?
        .get("profiles")
        .ok_or("missing profiles")?
        .as_obj()?
        .get("f16_kv_resident_no_dspark")
        .ok_or("missing f16_kv_resident_no_dspark")?
        .as_arr()?;

    for case_val in bat_cases {
        let obj = case_val.as_obj()?;
        let name = obj.get("name").ok_or("missing name")?.as_str()?;
        let prompt_text = obj.get("prompt_text").ok_or("missing prompt_text")?.as_str()?;
        let expected: Vec<u32> = obj
            .get("prompt_tokens")
            .ok_or("missing prompt_tokens")?
            .as_arr()?
            .iter()
            .map(|v| Ok(v.as_f64()? as u32))
            .collect::<Result<_, String>>()?;
        let actual = vocab.encode(prompt_text, true);
        if actual != expected {
            return Err(format!(
                "tokenizer mismatch on {name}:\n  expected ({}): {expected:?}\n  actual   ({}): {actual:?}",
                expected.len(),
                actual.len()
            ));
        }
        println!("  [OK] oracle exact token match: {name:14} ({} tokens)", actual.len());
    }

    let mut msg = BTreeMap::new();
    msg.insert("role".to_string(), JsonValue::String("user".to_string()));
    msg.insert(
        "content".to_string(),
        JsonValue::String(
            "Write a concise Python function `fib(n: int) -> int` using iterative dynamic programming.".to_string(),
        ),
    );
    let rendered = render_chat_prompt(
        &[JsonValue::Object(msg)],
        None,
        Some(&JsonValue::String("none".to_string())),
        true,
    )?;
    let expected_fib_text = bat_cases[0]
        .as_obj()?
        .get("prompt_text")
        .ok_or("missing prompt_text")?
        .as_str()?;
    if rendered != expected_fib_text {
        return Err(format!(
            "chat template mismatch:\n  expected: {expected_fib_text:?}\n  actual:   {rendered:?}"
        ));
    }
    println!("  [OK] chat template byte-exact match on python_fib");

    let roundtrip_samples = [
        "don't I've We'll HELLO camelCase parseHTTPResponse 1234567890",
        "fn bsearch(xs: &[i32], t: i32) -> Option<usize> {\n    let (mut lo, mut hi) = (0, xs.len());\n}\n",
        "Unicode: café — naïve — 日本語 — 🚀🦀",
    ];
    for sample in roundtrip_samples {
        let ids = vocab.encode(sample, false);
        let dec = vocab.decode(&ids, false);
        if dec != sample {
            return Err(format!(
                "round-trip mismatch:\n  in:  {sample:?}\n  out: {dec:?}"
            ));
        }
    }
    println!("  [OK] UTF-8/code/Unicode round-trip passed");

    let sample_stream = "<|content_thinking|>Let me check.<|end_message|><|message_model|>read_file<|content_invoke_tool_json|>{\"name\":\"read_file\",\"args\":{\"path\":\"Cargo.toml\"}}<|end_message|><|content_model_end_sampling|>";
    let stream_ids = vocab.encode(sample_stream, true);
    let mut parser = InklingStreamParser::new("test".to_string());
    let mut got_reason = String::new();
    let mut got_tool = None;
    let mut got_stop = false;
    for &id in &stream_ids {
        for ev in parser.push_token(&vocab, id) {
            match ev {
                StreamEvent::ReasoningDelta(s) => got_reason.push_str(&s),
                StreamEvent::ToolCall(tc) => got_tool = Some(tc),
                StreamEvent::Stop => got_stop = true,
                StreamEvent::ContentDelta(_) => {}
            }
        }
    }
    let tc = got_tool.ok_or("stream parser failed to emit tool call")?;
    if got_reason != "Let me check." || tc.name != "read_file" || tc.arguments != "{\"path\":\"Cargo.toml\"}" || !got_stop {
        return Err(format!("stream parser mismatch: reason={got_reason:?} tc={tc:?} stop={got_stop}"));
    }
    println!("  [OK] stream parser thinking + tool_call + stop passed");
    crate::grammar::ToolCallGrammar::verify_self_test(&vocab)?;
    println!("  [OK] JSON-Schema tool-call grammar self-test passed");
    Ok(())
}

fn run_verify_budget(
    model_path: &PathBuf,
    budget_mib: usize,
    pack_path: Option<PathBuf>,
    oracle_path: &PathBuf,
) -> Result<(), String> {
    let raw = fs::read_to_string(oracle_path)
        .map_err(|e| format!("failed to read {}: {e}", oracle_path.display()))?;
    let root = JsonValue::parse(&raw)?;
    let case = &root
        .as_obj()?
        .get("profiles")
        .ok_or("missing profiles")?
        .as_obj()?
        .get("f16_kv_resident_ub1_no_dspark")
        .ok_or("missing f16_kv_resident_ub1_no_dspark")?
        .as_arr()?[0];
    let obj = case.as_obj()?;
    let prompt_tokens: Vec<u32> = obj
        .get("prompt_tokens")
        .ok_or("missing prompt_tokens")?
        .as_arr()?
        .iter()
        .map(|v| Ok(v.as_f64()? as u32))
        .collect::<Result<_, String>>()?;
    let expected: Vec<u32> = obj
        .get("generated_tokens")
        .ok_or("missing generated_tokens")?
        .as_arr()?
        .iter()
        .map(|v| Ok(v.as_f64()? as u32))
        .collect::<Result<_, String>>()?;

    let t_load = Instant::now();
    let mut model = InklingModel::load_with_budget(
        model_path,
        4096,
        KvMode::TurboQuant,
        Some(budget_mib),
        pack_path.as_deref(),
    )?;
    let st0 = model.expert_store_stats().unwrap();
    println!(
        "Loaded budgeted model ({budget_mib} MiB cap) in {:.2}s | pinned_layers={}/24, dyn_slots={}, slab={:.1} MiB, packed={}",
        t_load.elapsed().as_secs_f64(),
        st0.pinned_layers,
        st0.dynamic_slots,
        (st0.slab_bytes as f64) / (1024.0 * 1024.0),
        st0.packed,
    );

    let (first_tok, _) = model.prefill_tokens(&prompt_tokens)?;
    let mut gen = vec![first_tok];
    let mut cur = first_tok;
    let n_test = 24usize.min(expected.len());
    let t_dec = Instant::now();
    for _ in 1..n_test {
        let (nt, _) = model.forward_token(cur, true)?;
        gen.push(nt);
        cur = nt;
    }
    let dec_s = t_dec.elapsed().as_secs_f64();
    let st = model.expert_store_stats().unwrap();
    let hit_pct = if st.hits + st.misses > 0 {
        100.0 * (st.hits as f64) / ((st.hits + st.misses) as f64)
    } else {
        100.0
    };
    let matches = gen.iter().zip(expected.iter()).take_while(|(a, b)| a == b).count();
    let vocab = Vocab::from_gguf_path(model_path)?;
    println!(
        "  Budgeted decode: {:.2} tok/s wall | cache hit={hit_pct:.1}% (hits={}, misses={}, read={:.1} MiB)",
        ((n_test - 1) as f64) / dec_s,
        st.hits,
        st.misses,
        (st.bytes_read as f64) / (1024.0 * 1024.0),
    );
    println!("  Oracle prefix match: {matches}/{n_test} | text: {:?}", vocab.decode(&gen, true));
    if matches < 2 {
        return Err(format!("budgeted decode diverged immediately ({matches}/{n_test})"));
    }
    Ok(())
}

fn build_code_edit_prompt(vocab: &Vocab) -> Result<Vec<u32>, String> {
    let user_content = concat!(
        "Update the Rust function below to return `Err(\"empty slice\".to_string())` when `xs` is empty, ",
        "keeping all other logic, variable names, and comments identical. Output only the updated Rust code block.\n\n",
        "```rust\n",
        "pub fn moving_average(xs: &[f64], window: usize) -> Result<Vec<f64>, String> {\n",
        "    if window == 0 {\n",
        "        return Err(\"window must be positive\".to_string());\n",
        "    }\n",
        "    if window > xs.len() {\n",
        "        return Err(\"window exceeds input length\".to_string());\n",
        "    }\n",
        "    let mut out = Vec::with_capacity(xs.len() - window + 1);\n",
        "    let mut sum: f64 = xs[..window].iter().sum();\n",
        "    out.push(sum / (window as f64));\n",
        "    for idx in window..xs.len() {\n",
        "        sum += xs[idx] - xs[idx - window];\n",
        "        out.push(sum / (window as f64));\n",
        "    }\n",
        "    Ok(out)\n",
        "}\n",
        "```"
    );
    let mut msg = BTreeMap::new();
    msg.insert("role".to_string(), JsonValue::String("user".to_string()));
    msg.insert("content".to_string(), JsonValue::String(user_content.to_string()));
    let rendered = render_chat_prompt(
        &[JsonValue::Object(msg)],
        None,
        Some(&JsonValue::String("none".to_string())),
        true,
    )?;
    Ok(vocab.encode(&rendered, true))
}

fn run_verify_dflash2(
    model_path: &PathBuf,
    dflash2_path: &PathBuf,
    oracle_path: &PathBuf,
) -> Result<(), String> {
    let raw = fs::read_to_string(oracle_path)
        .map_err(|e| format!("failed to read {}: {e}", oracle_path.display()))?;
    let root = JsonValue::parse(&raw)?;
    let bat_cases = root
        .as_obj()?
        .get("profiles")
        .ok_or("missing profiles")?
        .as_obj()?
        .get("f16_kv_resident_no_dspark")
        .ok_or("missing f16_kv_resident_no_dspark")?
        .as_arr()?;

    let t_load = Instant::now();
    let mut target = InklingModel::load(model_path, 4096, KvMode::F16)?;
    let mut dflash2 = Dflash2Model::load(dflash2_path, &target)?;
    let vocab = Vocab::from_gguf_path(model_path)?;
    println!(
        "Loaded target + DFlash2 on {} in {:.2}s (target KV={:.1} MiB, DFlash2 KV={:.1} MiB)",
        target.device_name(),
        t_load.elapsed().as_secs_f64(),
        (target.kv_cache_bytes() as f64) / (1024.0 * 1024.0),
        (dflash2.kv_cache_bytes() as f64) / (1024.0 * 1024.0),
    );

    let mut cases: Vec<(String, Vec<u32>, usize)> = Vec::new();
    for case_val in bat_cases {
        let obj = case_val.as_obj()?;
        let name = obj.get("name").ok_or("missing name")?.as_str()?.to_string();
        let prompt_tokens: Vec<u32> = obj
            .get("prompt_tokens")
            .ok_or("missing prompt_tokens")?
            .as_arr()?
            .iter()
            .map(|v| Ok(v.as_f64()? as u32))
            .collect::<Result<_, String>>()?;
        cases.push((name, prompt_tokens, 96));
    }
    cases.push(("rust_edit_pld".to_string(), build_code_edit_prompt(&vocab)?, 128));

    let mut baselines: Vec<(Vec<u32>, f64)> = Vec::with_capacity(cases.len());
    for (_, prompt_tokens, n_gen) in &cases {
        target.reset();
        let (base_first, _) = target.prefill_tokens(prompt_tokens)?;
        let mut base_gen = Vec::with_capacity(*n_gen);
        base_gen.push(base_first);
        let mut ctok = base_first;
        let t_base = Instant::now();
        for _ in 1..*n_gen {
            let (nt, _) = target.forward_token(ctok, true)?;
            base_gen.push(nt);
            ctok = nt;
        }
        let base_tps = ((*n_gen - 1) as f64) / t_base.elapsed().as_secs_f64();
        baselines.push((base_gen, base_tps));
    }

    target.reset();
    let _ = dflash2.prefill_pair(&mut target, &cases[0].1)?;
    dflash2.profile_draft(&target, 5)?;
    dflash2.profile_draft(&target, 7)?;

    let configs: &[(usize, f32, bool)] = &[
        (7, 0.0, false),
        (7, 0.0, true),
        (7, 0.40, false),
        (7, 0.40, true),
    ];
    for &(k_max, p_stop, use_pld) in configs {
        dflash2.reset_adaptive_state();
        println!(
            "\n================ DFlash2 Tree Config: k_max={k_max}, dynamic={}, pld={use_pld} ================",
            p_stop > 0.0,
        );
        let mut total_toks = 0usize;
        let mut total_wall_s = 0.0;
        let mut total_gpu_s = 0.0;
        let mut total_drafted = 0usize;
        let mut total_accepted = 0usize;
        let mut total_verifies = 0usize;
        let mut total_pld_calls = 0usize;
        let mut total_pld_acc = 0usize;

        for (case_idx, (name, prompt_tokens, n_gen)) in cases.iter().enumerate() {
            let (ref base_gen, base_tps) = baselines[case_idx];
            target.reset();
            let (spec_first, _, _) = dflash2.prefill_pair(&mut target, prompt_tokens)?;
            let t_spec = Instant::now();
            let (spec_gen, stats) = dflash2.generate_greedy(
                &mut target,
                prompt_tokens,
                spec_first,
                *n_gen,
                k_max,
                p_stop,
                use_pld,
            )?;
            let spec_wall_s = t_spec.elapsed().as_secs_f64();
            let spec_gpu_s = stats.draft_gpu_s + stats.target_gpu_s + stats.inject_gpu_s;

            let exact_match = base_gen
                .iter()
                .zip(spec_gen.iter())
                .take_while(|(a, b)| a == b)
                .count();
            let gen_after_first = *n_gen - 1;
            let accept_pct = if stats.total_drafted > 0 {
                100.0 * (stats.total_accepted as f64) / (stats.total_drafted as f64)
            } else {
                0.0
            };
            let mean_per_step = if stats.verify_calls + stats.single_calls > 0 {
                (gen_after_first as f64) / ((stats.verify_calls + stats.single_calls) as f64)
            } else {
                1.0
            };
            let spec_wall_tps = (gen_after_first as f64) / spec_wall_s;
            let spec_gpu_tps = (gen_after_first as f64) / spec_gpu_s;

            println!(
                "  {name:14} | match={exact_match:3}/{n_gen:3} | base={base_tps:5.1} -> spec={spec_wall_tps:5.1} wall ({spec_gpu_tps:5.1} gpu) tok/s | acc={accept_pct:4.1}% ({mean_per_step:.2} tok/step) | dft={:.1}ms tgt={:.1}ms inj={:.1}ms | pld={}/{}",
                stats.draft_gpu_s * 1e3,
                stats.target_gpu_s * 1e3,
                stats.inject_gpu_s * 1e3,
                stats.pld_accepted,
                stats.pld_calls,
            );
            if exact_match < *n_gen {
                println!(
                    "    first diff at step {exact_match}: base={} ({:?}) vs spec={} ({:?})",
                    base_gen[exact_match],
                    vocab.decode(&[base_gen[exact_match]], false),
                    spec_gen[exact_match],
                    vocab.decode(&[spec_gen[exact_match]], false),
                );
            }
            if case_idx < 3 {
                total_toks += gen_after_first;
                total_wall_s += spec_wall_s;
                total_gpu_s += spec_gpu_s;
                total_drafted += stats.total_drafted;
                total_accepted += stats.total_accepted;
                total_verifies += stats.verify_calls + stats.single_calls;
                total_pld_calls += stats.pld_calls;
                total_pld_acc += stats.pld_accepted;
            }
        }
        println!(
            "  ORACLE 3-CASE  | wall={:.1} tok/s | gpu={:.1} tok/s | acc={:.1}% | {:.2} tok/step | pld={}/{}",
            (total_toks as f64) / total_wall_s,
            (total_toks as f64) / total_gpu_s,
            100.0 * (total_accepted as f64) / (total_drafted.max(1) as f64),
            (total_toks as f64) / (total_verifies.max(1) as f64),
            total_pld_acc,
            total_pld_calls,
        );
    }

    println!("\n================ DFlash2 Stochastic Sampling (temp=0.7, top_p=0.95) ================");
    target.reset();
    let _ = dflash2.prefill_pair(&mut target, &cases[0].1)?;
    let mut sampler = Sampler::new(SamplingParams {
        temperature: 0.7,
        top_p: 0.95,
        top_k: 0,
        min_p: 0.0,
        seed: 777,
    });
    let first_sampled = sampler.sample(target.logits());
    let mut sampled_toks = Vec::with_capacity(96);
    let t_samp = Instant::now();
    let s_stats = dflash2.generate_sampled_stream(
        &mut target,
        &mut sampler,
        first_sampled,
        96,
        7,
        |tok| {
            sampled_toks.push(tok);
            Ok(true)
        },
    )?;
    let samp_s = t_samp.elapsed().as_secs_f64();
    println!(
        "  python_fib     | gen={} | wall={:.1} tok/s | acc={:.1}% ({:.2} tok/step) | sample={:?}",
        sampled_toks.len(),
        ((sampled_toks.len().saturating_sub(1)) as f64) / samp_s,
        100.0 * (s_stats.total_accepted as f64) / (s_stats.total_drafted.max(1) as f64),
        ((sampled_toks.len().saturating_sub(1)) as f64) / ((s_stats.verify_calls + s_stats.single_calls).max(1) as f64),
        vocab.decode(&sampled_toks[..sampled_toks.len().min(40)], true),
    );
    Ok(())
}

fn build_quadrant_test_bmp(width: usize, height: usize) -> Vec<u8> {
    let row_bytes = width * 3;
    let stride = (row_bytes + 3) & !3;
    let pixel_bytes = stride * height;
    let file_size = 54 + pixel_bytes;
    let mut out = vec![0u8; file_size];
    out[0] = b'B';
    out[1] = b'M';
    out[2..6].copy_from_slice(&(file_size as u32).to_le_bytes());
    out[10..14].copy_from_slice(&54u32.to_le_bytes());
    out[14..18].copy_from_slice(&40u32.to_le_bytes());
    out[18..22].copy_from_slice(&(width as i32).to_le_bytes());
    out[22..26].copy_from_slice(&(height as i32).to_le_bytes());
    out[26..28].copy_from_slice(&1u16.to_le_bytes());
    out[28..30].copy_from_slice(&24u16.to_le_bytes());
    out[34..38].copy_from_slice(&(pixel_bytes as u32).to_le_bytes());

    for y in 0..height {
        let bmp_y = height - 1 - y;
        let row_off = 54 + bmp_y * stride;
        for x in 0..width {
            let (r, g, b) = match (x < width / 2, y < height / 2) {
                (true, true) => (235u8, 30u8, 30u8),
                (false, true) => (30u8, 200u8, 40u8),
                (true, false) => (245u8, 225u8, 30u8),
                (false, false) => (30u8, 80u8, 235u8),
            };
            let px = row_off + x * 3;
            out[px] = b;
            out[px + 1] = g;
            out[px + 2] = r;
        }
    }
    out
}

fn run_verify_vision(
    model_path: &PathBuf,
    mmproj_path: &PathBuf,
    image_path: Option<PathBuf>,
) -> Result<(), String> {
    let bmp = build_quadrant_test_bmp(320, 240);
    let dec = decode_image_rgb(&bmp)?;
    if dec.width != 320 || dec.height != 240 {
        return Err(format!("unexpected decoded dims {}x{}", dec.width, dec.height));
    }
    let tl = &dec.rgb[0..3];
    let tr = &dec.rgb[(319) * 3..(320) * 3];
    let bl = &dec.rgb[(239 * 320) * 3..(239 * 320 + 1) * 3];
    let br = &dec.rgb[(239 * 320 + 319) * 3..(239 * 320 + 320) * 3];
    if tl != [235, 30, 30] || tr != [30, 200, 40] || bl != [245, 225, 30] || br != [30, 80, 235] {
        return Err(format!(
            "ImageIO orientation/RGB mismatch: TL={tl:?} TR={tr:?} BL={bl:?} BR={br:?}"
        ));
    }
    println!("  [OK] ImageIO BMP decode & top-down orientation verified (TL=red TR=green BL=yellow BR=blue)");

    let t_load = Instant::now();
    let mut target = InklingModel::load(model_path, 4096, KvMode::TurboQuant)?;
    let mut vision = VisionEncoder::load(mmproj_path, &target)?;
    let vocab = Vocab::from_gguf_path(model_path)?;
    let dflash2_path = PathBuf::from("models/Inkling-2-Mini-DFlash2/model.safetensors");
    let mut dflash2 = if dflash2_path.exists() {
        Some(Dflash2Model::load(&dflash2_path, &target)?)
    } else {
        None
    };
    println!(
        "Loaded target + mmproj ({:.1} MiB) + DFlash2={} on {} in {:.2}s",
        (vision.weight_bytes() as f64) / (1024.0 * 1024.0),
        dflash2.is_some(),
        target.device_name(),
        t_load.elapsed().as_secs_f64(),
    );

    let mut test_cases: Vec<(String, Vec<u8>, String)> = vec![(
        "synthetic_quadrants_320x240".to_string(),
        bmp,
        "Name the exact color of each of the four quadrants (top-left, top-right, bottom-left, bottom-right) in one concise sentence.".to_string(),
    )];
    if let Some(path) = image_path {
        let bytes = fs::read(&path)
            .map_err(|e| format!("failed to read test image {}: {e}", path.display()))?;
        test_cases.push((
            path.file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("custom_image")
                .to_string(),
            bytes,
            "Describe what you see in this image concisely, transcribing any visible text accurately.".to_string(),
        ));
    }

    for (name, bytes, question) in test_cases {
        let t_enc = Instant::now();
        let enc = vision.encode_image_bytes(&target, &bytes)?;
        let enc_wall_ms = t_enc.elapsed().as_secs_f64() * 1e3;
        let mut sq_sum = 0.0f64;
        for &v in &enc.embeddings {
            if !v.is_finite() {
                return Err(format!("non-finite vision embedding in {name}"));
            }
            sq_sum += (v as f64) * (v as f64);
        }
        let rms = (sq_sum / (enc.embeddings.len().max(1) as f64)).sqrt();
        println!(
            "\n=== Vision Case: {name} ({}x{} -> {}x{} = {} vision tokens) ===",
            enc.orig_w,
            enc.orig_h,
            enc.n_tokens_x,
            enc.n_tokens_y,
            enc.n_tokens,
        );
        println!(
            "  ViT encode: wall={:.1}ms gpu={:.1}ms | embd_rms={:.4}",
            enc_wall_ms,
            enc.gpu_seconds * 1e3,
            rms,
        );

        let prefix_str = "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|><|message_user|><|content_image|>";
        let suffix_str = format!(
            "<|end_message|><|message_user|><|content_text|>{question}<|end_message|><|message_model|>"
        );
        let pre_toks = vocab.encode(prefix_str, true);
        let suf_toks = vocab.encode(&suffix_str, true);
        let segs = [
            PromptSegment::Tokens(&pre_toks),
            PromptSegment::Embeddings(&enc.embeddings),
            PromptSegment::Tokens(&suf_toks),
        ];

        target.reset();
        let t_pf = Instant::now();
        let first_tok = if let Some(ref mut df) = dflash2 {
            let (ft, _, _) = df.prefill_pair_segments(&mut target, &segs)?;
            ft
        } else {
            let (ft, _) = target.prefill_segments(&segs)?;
            ft
        };
        let pf_ms = t_pf.elapsed().as_secs_f64() * 1e3;

        let mut parser = InklingStreamParser::new("vision".to_string());
        let mut reasoning = String::new();
        let mut content = String::new();
        let mut gen_count = 0usize;
        let t_dec = Instant::now();
        let mut handle_tok = |tok: u32| -> Result<bool, String> {
            gen_count += 1;
            for ev in parser.push_token(&vocab, tok) {
                match ev {
                    StreamEvent::ReasoningDelta(d) => reasoning.push_str(&d),
                    StreamEvent::ContentDelta(d) => content.push_str(&d),
                    StreamEvent::ToolCall(_) => {}
                    StreamEvent::Stop => return Ok(false),
                }
            }
            Ok(true)
        };

        if let Some(ref mut df) = dflash2 {
            let mut text_hist = pre_toks.clone();
            text_hist.push(u32::MAX);
            text_hist.extend_from_slice(&suf_toks);
            let _ = df.generate_greedy_stream(
                &mut target,
                &text_hist,
                first_tok,
                512,
                7,
                0.40,
                true,
                &mut handle_tok,
            )?;
        } else {
            let mut cur = first_tok;
            if handle_tok(cur)? {
                for _ in 1..512 {
                    let (nt, _) = target.forward_token(cur, true)?;
                    cur = nt;
                    if !handle_tok(cur)? {
                        break;
                    }
                }
            }
        }
        for ev in parser.finish() {
            match ev {
                StreamEvent::ReasoningDelta(d) => reasoning.push_str(&d),
                StreamEvent::ContentDelta(d) => content.push_str(&d),
                _ => {}
            }
        }
        let dec_s = t_dec.elapsed().as_secs_f64();
        println!(
            "  Prefill: {:.1}ms ({} total tok) | Decode: {} tok in {:.2}s ({:.1} tok/s)",
            pf_ms,
            pre_toks.len() + enc.n_tokens + suf_toks.len(),
            gen_count,
            dec_s,
            (gen_count as f64) / dec_s.max(1e-6),
        );
        if !reasoning.is_empty() {
            println!("  Reasoning: {:?}", &reasoning[..reasoning.len().min(180)]);
        }
        println!("  Answer:    {content:?}");
    }
    Ok(())
}

fn run_verify_paged(model_path: &PathBuf, dflash2_path: &PathBuf) -> Result<(), String> {
    use crate::prefix_cache::{
        compute_cache_fingerprint, text_cache_key, DiskCacheConfig, Drafter, PrefixCache,
    };

    let t_load = Instant::now();
    let mut target = InklingModel::load(model_path, 65536, KvMode::TurboQuant)?;
    let mut drafter = Drafter::Dflash2(Dflash2Model::load(dflash2_path, &target)?);
    let vocab = Vocab::from_gguf_path(model_path)?;
    let (live0, cap0) = target.kv_pool_stats();
    println!(
        "Loaded 64K paged TurboQuant + DFlash2 on {} in {:.2}s (startup KV={:.1} MiB, pool={live0}/{cap0} pages)",
        target.device_name(),
        t_load.elapsed().as_secs_f64(),
        (target.kv_cache_bytes() as f64) / (1024.0 * 1024.0),
    );

    let base_prompt = concat!(
        "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>",
        "<|message_user|><|content_text|>Remember the following project specification carefully:\n",
        "Project codename: Aurora-7. Primary port: 9443. Storage page size: 32 tokens.\n",
        "Cache retention window: 60 minutes. Maximum disk footprint: 2048 MiB. Protocol: HTTP/1.1.\n",
        "Answer in one concise sentence without extra commentary.<|end_message|>",
    );
    let q_a = "<|message_user|><|content_text|>What is the project codename and primary port?<|end_message|><|message_model|>";
    let q_b = "<|message_user|><|content_text|>What is the storage page size in tokens?<|end_message|><|message_model|>";

    let base_toks = vocab.encode(base_prompt, true);
    let qa_toks = vocab.encode(q_a, true);
    let qb_toks = vocab.encode(q_b, true);
    let mut prompt_a = base_toks.clone();
    prompt_a.extend_from_slice(&qa_toks);
    let mut prompt_b = base_toks.clone();
    prompt_b.extend_from_slice(&qb_toks);

    let keys_base: Vec<u64> = base_toks.iter().map(|&t| text_cache_key(t)).collect();
    let keys_a: Vec<u64> = prompt_a.iter().map(|&t| text_cache_key(t)).collect();
    let keys_b: Vec<u64> = prompt_b.iter().map(|&t| text_cache_key(t)).collect();

    target.reset();
    let (fresh_b_first, _) = target.prefill_tokens(&prompt_b)?;
    let mut fresh_b = vec![fresh_b_first];
    let mut cur = fresh_b_first;
    for _ in 1..48 {
        let (nt, _) = target.forward_token(cur, true)?;
        fresh_b.push(nt);
        cur = nt;
    }

    let mut cache = PrefixCache::new(2);
    target.reset();
    let _ = drafter.prefill_pair_segments(&mut target, &[PromptSegment::Tokens(&base_toks)])?;
    cache.save_checkpoint(&keys_base, &mut target, Some(&drafter));
    let (live_after_base, _) = target.kv_pool_stats();
    let (pc_n, pc_bytes) = cache.stats();
    println!(
        "  [1] Saved mid-page checkpoint at pos={} (pos%32={}): entries={pc_n}, host={:.2} MiB, pool_live={live_after_base}",
        base_toks.len(),
        base_toks.len() % 32,
        (pc_bytes as f64) / (1024.0 * 1024.0),
    );

    let (fa, _, _) = drafter.prefill_pair_segments(&mut target, &[PromptSegment::Tokens(&qa_toks)])?;
    cache.save_checkpoint(&keys_a, &mut target, Some(&drafter));
    let gen_a = match &mut drafter {
        Drafter::Dflash2(df) => df.generate_greedy(&mut target, &prompt_a, fa, 48, 7, 0.40, true)?.0,
        _ => unreachable!(),
    };
    let (live_after_a, _) = target.kv_pool_stats();
    println!(
        "  [2] Branch A (CoW tail + DFlash2 tree): pool_live={live_after_a}, text={:?}",
        vocab.decode(&gen_a, true),
    );

    let t_restore = Instant::now();
    let reused = cache.restore_longest_prefix(&mut target, Some(&mut drafter), &keys_b);
    let restore_ms = t_restore.elapsed().as_secs_f64() * 1e3;
    if reused != base_toks.len() {
        return Err(format!("expected prefix reuse {}, got {reused}", base_toks.len()));
    }
    let t_rb = Instant::now();
    let (fb, _, _) = drafter.prefill_pair_segments(&mut target, &[PromptSegment::Tokens(&qb_toks)])?;
    let (gen_b, st_b) = match &mut drafter {
        Drafter::Dflash2(df) => df.generate_greedy(&mut target, &prompt_b, fb, 48, 7, 0.40, true)?,
        _ => unreachable!(),
    };
    let match_b = fresh_b.iter().zip(gen_b.iter()).take_while(|(x, y)| x == y).count();
    println!(
        "  [3] Branch B (reused {reused} tok, INT8 conv + <=9MiB DFlash2 rebuild in {:.2}ms, suffix+48tok in {:.1}ms): match={match_b}/48 ({:.2} tok/step), text={:?}",
        restore_ms,
        t_rb.elapsed().as_secs_f64() * 1e3,
        47.0 / ((st_b.verify_calls + st_b.single_calls).max(1) as f64),
        vocab.decode(&gen_b, true),
    );
    if match_b < 24 {
        return Err(format!("Branch B diverged early after paged prefix restore: {match_b}/48"));
    }

    cache.clear(&mut target);
    target.reset();
    let (live_after_clear, _) = target.kv_pool_stats();
    if live_after_clear != 0 {
        return Err(format!("KV page leak after cache clear + reset: {live_after_clear} pages still live"));
    }
    println!("  [4] Page refcount leak check passed: live_pages=0 after cache.clear() + target.reset()");

    let mut long_prompt = Vec::with_capacity(2400);
    while long_prompt.len() < 2360 {
        long_prompt.extend_from_slice(&base_toks);
    }
    long_prompt.truncate(2360);
    long_prompt.extend_from_slice(&qa_toks);
    let t_long = Instant::now();
    let (fl, _, _) = drafter.prefill_pair_segments(&mut target, &[PromptSegment::Tokens(&long_prompt)])?;
    let (gen_long, st_long) = match &mut drafter {
        Drafter::Dflash2(df) => df.generate_greedy(&mut target, &long_prompt, fl, 48, 7, 0.40, true)?,
        _ => unreachable!(),
    };
    let (live_long, cap_long) = target.kv_pool_stats();
    println!(
        "  [5] Elastic pool growth ({} tok > 2048 initial): pool={live_long}/{cap_long} pages, KV={:.1} MiB, {:.2}s, acc={:.1}% ({:.2} tok/step), text={:?}",
        long_prompt.len(),
        (target.kv_cache_bytes() as f64) / (1024.0 * 1024.0),
        t_long.elapsed().as_secs_f64(),
        100.0 * (st_long.total_accepted as f64) / (st_long.total_drafted.max(1) as f64),
        47.0 / ((st_long.verify_calls + st_long.single_calls).max(1) as f64),
        vocab.decode(&gen_long, true),
    );
    target.reset();
    let (live_end, _) = target.kv_pool_stats();
    if live_end != 0 {
        return Err(format!("KV page leak after long run: {live_end} pages still live"));
    }

    let tmp_dir = std::env::temp_dir().join(format!("locallooper_disk_cache_test_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp_dir);
    let fp = compute_cache_fingerprint(model_path, target.kv_mode(), drafter.name(), Some(dflash2_path));
    let dcfg = DiskCacheConfig {
        dir: tmp_dir.clone(),
        ttl_secs: 3600,
        max_bytes: 512 * 1024 * 1024,
        fingerprint: fp,
        kv_mode: target.kv_mode(),
        drafter_kind: drafter.kind_id(),
    };
    {
        let mut disk_cache = PrefixCache::with_disk(4, dcfg.clone())?;
        target.reset();
        let _ = drafter.prefill_pair_segments(&mut target, &[PromptSegment::Tokens(&base_toks)])?;
        disk_cache.save_checkpoint(&keys_base, &mut target, Some(&drafter));
        let st = disk_cache.disk_stats();
        if st.entries != 1 || st.bytes == 0 {
            let _ = fs::remove_dir_all(&tmp_dir);
            return Err(format!("expected 1 persisted disk entry, got {st:?}"));
        }
        disk_cache.clear(&mut target);
        target.reset();
    }

    {
        let mut reloaded = PrefixCache::with_disk(4, dcfg.clone())?;
        let st = reloaded.disk_stats();
        if st.entries != 1 {
            let _ = fs::remove_dir_all(&tmp_dir);
            return Err(format!("reloaded disk cache expected 1 entry, got {}", st.entries));
        }
        let t_disk = Instant::now();
        let disk_reused = reloaded.restore_longest_prefix(&mut target, Some(&mut drafter), &keys_b);
        let disk_ms = t_disk.elapsed().as_secs_f64() * 1e3;
        if disk_reused != base_toks.len() {
            let _ = fs::remove_dir_all(&tmp_dir);
            return Err(format!("disk reload reused {disk_reused} != {}", base_toks.len()));
        }
        let (fb2, _, _) = drafter.prefill_pair_segments(&mut target, &[PromptSegment::Tokens(&qb_toks)])?;
        let (gen_disk, _) = match &mut drafter {
            Drafter::Dflash2(df) => df.generate_greedy(&mut target, &prompt_b, fb2, 48, 7, 0.40, true)?,
            _ => unreachable!(),
        };
        let match_disk = fresh_b.iter().zip(gen_disk.iter()).take_while(|(x, y)| x == y).count();
        println!(
            "  [6] Disk prefix cache cold-restart reload: reused {disk_reused} tok ({:.2} MiB on disk) in {:.1}ms, match={match_disk}/48",
            (st.bytes as f64) / (1024.0 * 1024.0),
            disk_ms,
        );
        if match_disk < 24 {
            let _ = fs::remove_dir_all(&tmp_dir);
            return Err(format!("disk reload output diverged: {match_disk}/48"));
        }
        reloaded.clear(&mut target);
        target.reset();
    }

    {
        let mut wrong_fp_cfg = dcfg.clone();
        wrong_fp_cfg.fingerprint ^= 0x1234_5678_9abc_def0;
        let wrong_cache = PrefixCache::with_disk(4, wrong_fp_cfg)?;
        if wrong_cache.disk_stats().entries != 0 {
            let _ = fs::remove_dir_all(&tmp_dir);
            return Err("mismatched model fingerprint should not index incompatible disk entry".to_string());
        }
    }

    {
        std::thread::sleep(std::time::Duration::from_secs(2));
        let mut short_ttl_cfg = dcfg.clone();
        short_ttl_cfg.ttl_secs = 1;
        let ttl_cache = PrefixCache::with_disk(4, short_ttl_cfg)?;
        let remaining_files = fs::read_dir(&tmp_dir)
            .map(|rd| rd.flatten().count())
            .unwrap_or(0);
        if ttl_cache.disk_stats().entries != 0 || remaining_files != 0 {
            let _ = fs::remove_dir_all(&tmp_dir);
            return Err(format!(
                "TTL expiry failed: entries={}, remaining_files={remaining_files}",
                ttl_cache.disk_stats().entries
            ));
        }
        println!("  [7] Disk prefix cache fingerprint isolation + TTL expiry deletion passed (0 stale files remaining)");
    }

    let _ = fs::remove_dir_all(&tmp_dir);
    let (live_final, _) = target.kv_pool_stats();
    if live_final != 0 {
        return Err(format!("KV page leak after disk cache verification: {live_final} pages still live"));
    }
    println!("  [OK] Paged TurboQuant KV + block prefix cache + TTL-bounded disk persistence verified!");
    Ok(())
}

fn parse_serve_args(args: &[String]) -> Result<ServerConfig, String> {
    use crate::prefix_cache::{
        default_disk_cache_dir, DEFAULT_PREFIX_CACHE_MAX_MIB, DEFAULT_PREFIX_CACHE_TTL_SECS,
    };

    let default_mmproj = PathBuf::from("models/mmproj-Inkling-2-Mini-Q8_0.gguf");
    let default_dflash2 = PathBuf::from("models/Inkling-2-Mini-DFlash2/model.safetensors");
    let default_dspark = PathBuf::from("models/dspark-Inkling-2-Mini-Q8_0.gguf");
    let mut cfg = ServerConfig {
        host: "127.0.0.1".to_string(),
        port: 8080,
        model_path: PathBuf::from("models/Inkling-2-Mini-AD-IQ2_M.gguf"),
        mmproj_path: None,
        dflash2_path: None,
        dspark_path: None,
        kv_mode: KvMode::TurboQuant,
        max_ctx: 65536,
        budget_mib: None,
        pack_path: None,
        draft_k_max: 7,
        draft_p_stop: 0.40,
        use_pld: true,
        prefix_cache_dir: Some(default_disk_cache_dir()),
        prefix_cache_ttl_secs: DEFAULT_PREFIX_CACHE_TTL_SECS,
        prefix_cache_max_mib: DEFAULT_PREFIX_CACHE_MAX_MIB,
    };
    let mut no_mmproj = false;
    let mut explicit_mmproj = false;
    let mut no_draft = false;
    let mut explicit_dflash2 = false;
    let mut explicit_dspark = false;
    let mut explicit_p_stop = false;
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--host" => {
                i += 1;
                cfg.host = args.get(i).ok_or("--host requires value")?.clone();
            }
            "--port" => {
                i += 1;
                cfg.port = args
                    .get(i)
                    .ok_or("--port requires value")?
                    .parse()
                    .map_err(|e| format!("invalid --port: {e}"))?;
            }
            "--model" => {
                i += 1;
                cfg.model_path = PathBuf::from(args.get(i).ok_or("--model requires value")?);
            }
            "--mmproj" => {
                i += 1;
                cfg.mmproj_path = Some(PathBuf::from(args.get(i).ok_or("--mmproj requires value")?));
                explicit_mmproj = true;
            }
            "--no-mmproj" => {
                no_mmproj = true;
            }
            "--dflash2" => {
                i += 1;
                cfg.dflash2_path = Some(PathBuf::from(args.get(i).ok_or("--dflash2 requires value")?));
                explicit_dflash2 = true;
            }
            "--dspark" => {
                i += 1;
                cfg.dspark_path = Some(PathBuf::from(args.get(i).ok_or("--dspark requires value")?));
                explicit_dspark = true;
            }
            "--no-dspark" | "--no-draft" => {
                no_draft = true;
            }
            "--no-pld" => {
                cfg.use_pld = false;
            }
            "--kv" => {
                i += 1;
                cfg.kv_mode = match args.get(i).ok_or("--kv requires value")?.as_str() {
                    "turbo" | "turboquant" => KvMode::TurboQuant,
                    "f16" | "fp16" => KvMode::F16,
                    other => return Err(format!("invalid --kv '{other}', expected 'turbo' or 'f16'")),
                };
            }
            "--ctx" => {
                i += 1;
                cfg.max_ctx = args
                    .get(i)
                    .ok_or("--ctx requires value")?
                    .parse()
                    .map_err(|e| format!("invalid --ctx: {e}"))?;
            }
            "--budget-mib" => {
                i += 1;
                cfg.budget_mib = Some(
                    args.get(i)
                        .ok_or("--budget-mib requires value")?
                        .parse()
                        .map_err(|e| format!("invalid --budget-mib: {e}"))?,
                );
            }
            "--pack" => {
                i += 1;
                cfg.pack_path = Some(PathBuf::from(args.get(i).ok_or("--pack requires value")?));
            }
            "--k-max" => {
                i += 1;
                cfg.draft_k_max = args
                    .get(i)
                    .ok_or("--k-max requires value")?
                    .parse()
                    .map_err(|e| format!("invalid --k-max: {e}"))?;
            }
            "--p-stop" => {
                i += 1;
                cfg.draft_p_stop = args
                    .get(i)
                    .ok_or("--p-stop requires value")?
                    .parse()
                    .map_err(|e| format!("invalid --p-stop: {e}"))?;
                explicit_p_stop = true;
            }
            "--prefix-cache-dir" => {
                i += 1;
                cfg.prefix_cache_dir =
                    Some(PathBuf::from(args.get(i).ok_or("--prefix-cache-dir requires value")?));
            }
            "--no-prefix-cache-disk" => {
                cfg.prefix_cache_dir = None;
            }
            "--prefix-cache-ttl-secs" => {
                i += 1;
                cfg.prefix_cache_ttl_secs = args
                    .get(i)
                    .ok_or("--prefix-cache-ttl-secs requires value")?
                    .parse()
                    .map_err(|e| format!("invalid --prefix-cache-ttl-secs: {e}"))?;
            }
            "--prefix-cache-max-mib" => {
                i += 1;
                cfg.prefix_cache_max_mib = args
                    .get(i)
                    .ok_or("--prefix-cache-max-mib requires value")?
                    .parse()
                    .map_err(|e| format!("invalid --prefix-cache-max-mib: {e}"))?;
            }
            other => return Err(format!("unknown serve flag '{other}'")),
        }
        i += 1;
    }
    if no_mmproj {
        cfg.mmproj_path = None;
    } else if !explicit_mmproj && default_mmproj.exists() {
        cfg.mmproj_path = Some(default_mmproj);
    }
    if no_draft {
        cfg.dflash2_path = None;
        cfg.dspark_path = None;
    } else if explicit_dflash2 {
        cfg.dspark_path = None;
    } else if explicit_dspark {
        cfg.dflash2_path = None;
        if !explicit_p_stop {
            cfg.draft_p_stop = 0.35;
        }
    } else if default_dflash2.exists() {
        cfg.dflash2_path = Some(default_dflash2);
    } else if default_dspark.exists() {
        cfg.dspark_path = Some(default_dspark);
        if !explicit_p_stop {
            cfg.draft_p_stop = 0.35;
        }
    }
    Ok(cfg)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let cmd = args.get(1).map(String::as_str).unwrap_or("serve");
    let model_path = args
        .get(2)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("models/Inkling-2-Mini-AD-IQ2_M.gguf"));

    let res = match cmd {
        "serve" => parse_serve_args(&args[2..]).and_then(run_server),
        "pack" => {
            let out_path = args
                .get(3)
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from("models/Inkling-2-Mini-AD-IQ2_M.llxp"));
            pack_experts(&model_path, &out_path).map(|st| {
                println!(
                    "Packed {} experts into {} ({:.2} GiB) in {:.2}s ({:.1} MiB/s)",
                    st.experts_written,
                    out_path.display(),
                    (st.total_bytes as f64) / (1024.0 * 1024.0 * 1024.0),
                    st.elapsed_seconds,
                    (st.total_bytes as f64) / (1024.0 * 1024.0) / st.elapsed_seconds.max(1e-6),
                );
            })
        }
        "verify-tokenizer" => {
            let oracle_path = args
                .get(3)
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from("tests/golden/m1max_oracle.json"));
            run_verify_tokenizer(&model_path, &oracle_path)
        }
        "verify-budget" => {
            let budget_mib: usize = args
                .get(3)
                .and_then(|s| s.parse().ok())
                .unwrap_or(5500);
            let pack_path = args.get(4).map(PathBuf::from).filter(|p| p.exists());
            let oracle_path = PathBuf::from("tests/golden/m1max_oracle.json");
            run_verify_budget(&model_path, budget_mib, pack_path, &oracle_path)
        }
        "bench-phase1" => run_phase1_suite(&model_path),
        "bench-long" => run_bench_long_ctx(&model_path),
        "profile-decode" => {
            let mut m = InklingModel::load(&model_path, 4096, KvMode::F16)
                .unwrap_or_else(|e| { eprintln!("error: {e}"); std::process::exit(1); });
            let prompt = [200002u32, 200004, 34182, 279, 154554, 150628, 25, 220, 15, 200010, 200000, 200004, 3711, 200010, 200001];
            m.profile_decode(&prompt)
        }
        "profile-verify" => (|| -> Result<(), String> {
            let mut m = InklingModel::load(&model_path, 4096, KvMode::F16)?;
            let dspark_path = args
                .get(3)
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from("models/dspark-Inkling-2-Mini-Q8_0.gguf"));
            let mut d = DsparkModel::load(&dspark_path, &m)?;
            m.profile_verify(2)?;
            m.profile_verify(4)?;
            m.profile_verify(6)?;
            m.profile_verify(8)?;
            m.profile_verify(12)?;
            m.profile_verify(16)?;
            d.profile_draft(&m, 5)?;
            d.profile_draft(&m, 7)?;
            let dflash2_path = PathBuf::from("models/Inkling-2-Mini-DFlash2/model.safetensors");
            if dflash2_path.exists() {
                let mut df = Dflash2Model::load(&dflash2_path, &m)?;
                df.profile_draft(&m, 5)?;
                df.profile_draft(&m, 7)?;
            }
            Ok(())
        })(),
        "verify-oracle" => {
            let oracle_path = args
                .get(3)
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from("tests/golden/m1max_oracle.json"));
            run_verify_oracle(&model_path, &oracle_path, KvMode::F16)
        }
        "verify-turbo" => {
            let oracle_path = args
                .get(3)
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from("tests/golden/m1max_oracle.json"));
            run_verify_oracle(&model_path, &oracle_path, KvMode::TurboQuant)
        }
        "verify-dspark" => {
            let dspark_path = args
                .get(3)
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from("models/dspark-Inkling-2-Mini-Q8_0.gguf"));
            let oracle_path = args
                .get(4)
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from("tests/golden/m1max_oracle.json"));
            run_verify_dspark(&model_path, &dspark_path, &oracle_path)
        }
        "verify-dflash2" => {
            let dflash2_path = args
                .get(3)
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from("models/Inkling-2-Mini-DFlash2/model.safetensors"));
            let oracle_path = args
                .get(4)
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from("tests/golden/m1max_oracle.json"));
            run_verify_dflash2(&model_path, &dflash2_path, &oracle_path)
        }
        "verify-paged" => {
            let dflash2_path = args
                .get(3)
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from("models/Inkling-2-Mini-DFlash2/model.safetensors"));
            run_verify_paged(&model_path, &dflash2_path)
        }
        "verify-vision" => {
            let mmproj_path = args
                .get(3)
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from("models/mmproj-Inkling-2-Mini-Q8_0.gguf"));
            let image_path = args.get(4).map(PathBuf::from);
            run_verify_vision(&model_path, &mmproj_path, image_path)
        }
        other => Err(format!(
            "unknown subcommand '{other}'; expected 'serve', 'pack', 'verify-tokenizer', 'verify-budget', 'verify-oracle', 'verify-turbo', 'verify-dspark', 'verify-dflash2', 'verify-vision', 'profile-decode', 'profile-verify', 'bench-long', or 'bench-phase1'"
        )),
    };
    if let Err(err) = res {
        eprintln!("error: {err}");
        std::process::exit(1);
    }
}
