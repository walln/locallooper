use std::collections::{BTreeMap, HashMap};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use crate::chat::{render_chat_segments, ChatSegment, InklingStreamParser, ParsedToolCall, StreamEvent};
use crate::dflash2::Dflash2Model;
use crate::dspark::DsparkModel;
use crate::image::{fnv1a_hash64, load_image_url_bytes};
use crate::json::JsonValue;
use crate::model::{InklingModel, KvMode, PromptSegment, N_EMBD};
use crate::prefix_cache::{text_cache_key, vision_cache_key, Drafter, PrefixCache};
use crate::sampler::{Sampler, SamplingParams};
use crate::vision::{EncodedImage, VisionEncoder};
use crate::vocab::{Vocab, TOK_MESSAGE_USER};

/// Runtime configuration for the OpenAI-compatible local inference HTTP server.
pub struct ServerConfig {
    pub host: String,
    pub port: u16,
    pub model_path: PathBuf,
    pub mmproj_path: Option<PathBuf>,
    pub dflash2_path: Option<PathBuf>,
    pub dspark_path: Option<PathBuf>,
    pub kv_mode: KvMode,
    pub max_ctx: usize,
    pub budget_mib: Option<usize>,
    pub pack_path: Option<PathBuf>,
    pub draft_k_max: usize,
    pub draft_p_stop: f32,
    pub use_pld: bool,
}

struct EngineState {
    target: InklingModel,
    vision: Option<VisionEncoder>,
    drafter: Option<Drafter>,
    vocab: Vocab,
    prefix_cache: PrefixCache,
    image_cache: Vec<Arc<EncodedImage>>,
    draft_k_max: usize,
    draft_p_stop: f32,
    use_pld: bool,
    request_counter: u64,
}

enum OwnedSegment {
    Tokens(Vec<u32>),
    Image(usize),
}

fn slice_prompt_segments<'a>(
    segments: &'a [OwnedSegment],
    images: &'a [Arc<EncodedImage>],
    start: usize,
    end: usize,
) -> Vec<PromptSegment<'a>> {
    let mut out = Vec::new();
    let mut cursor = 0usize;
    for seg in segments {
        let len = match seg {
            OwnedSegment::Tokens(toks) => toks.len(),
            OwnedSegment::Image(idx) => images[*idx].n_tokens,
        };
        let seg_start = cursor;
        let seg_end = cursor + len;
        cursor = seg_end;
        if seg_end <= start || seg_start >= end {
            continue;
        }
        let lo = start.saturating_sub(seg_start);
        let hi = end.min(seg_end) - seg_start;
        if lo < hi {
            match seg {
                OwnedSegment::Tokens(toks) => out.push(PromptSegment::Tokens(&toks[lo..hi])),
                OwnedSegment::Image(idx) => {
                    let embd = &images[*idx].embeddings;
                    out.push(PromptSegment::Embeddings(&embd[lo * N_EMBD..hi * N_EMBD]));
                }
            }
        }
    }
    out
}

struct HttpRequest {
    method: String,
    path: String,
    body: Vec<u8>,
}

/// Start the OpenAI-compatible HTTP server (`GET /health`, `GET /v1/models`, `POST /v1/chat/completions`).
pub fn run_server(cfg: ServerConfig) -> Result<(), String> {
    let t0 = Instant::now();
    let vocab = Vocab::from_gguf_path(&cfg.model_path)?;
    let target = InklingModel::load_with_budget(
        &cfg.model_path,
        cfg.max_ctx,
        cfg.kv_mode,
        cfg.budget_mib,
        cfg.pack_path.as_deref(),
    )?;
    let drafter = if target.is_budgeted() {
        if cfg.dflash2_path.is_some() || cfg.dspark_path.is_some() {
            println!("Budgeted SSD streaming active; disabling speculative drafter for strict RAM bound.");
        }
        None
    } else if let Some(ref dfp) = cfg.dflash2_path {
        Some(Drafter::Dflash2(Dflash2Model::load(dfp, &target)?))
    } else if let Some(ref dp) = cfg.dspark_path {
        Some(Drafter::Dspark(DsparkModel::load(dp, &target)?))
    } else {
        None
    };

    let vision = if let Some(ref mp) = cfg.mmproj_path {
        Some(VisionEncoder::load(mp, &target)?)
    } else {
        None
    };

    let load_s = t0.elapsed().as_secs_f64();
    let addr = format!("{}:{}", cfg.host, cfg.port);
    let listener = TcpListener::bind(&addr)
        .map_err(|e| format!("failed to bind {addr}: {e}"))?;

    let drafter_name = drafter.as_ref().map(Drafter::name).unwrap_or("none");
    let drafter_kv_mib = drafter
        .as_ref()
        .map(|d| (d.kv_cache_bytes() as f64) / (1024.0 * 1024.0))
        .unwrap_or(0.0);
    let vision_mib = vision
        .as_ref()
        .map(|v| (v.weight_bytes() as f64) / (1024.0 * 1024.0))
        .unwrap_or(0.0);
    println!(
        "locallooper serving http://{addr} on {} in {:.2}s (kv={:?} {:.1} MiB, max_ctx={}, drafter={} ({:.1} MiB KV), vision={} ({:.0} MiB), pld={}, budgeted={})",
        target.device_name(),
        load_s,
        target.kv_mode(),
        (target.kv_cache_bytes() as f64) / (1024.0 * 1024.0),
        target.max_ctx(),
        drafter_name,
        drafter_kv_mib,
        vision.is_some(),
        vision_mib,
        cfg.use_pld,
        target.is_budgeted(),
    );
    if let Some(st) = target.expert_store_stats() {
        println!(
            "  ExpertStore: pinned_layers={}/24, dynamic_slots={}, slab={:.1} MiB, packed={}",
            st.pinned_layers,
            st.dynamic_slots,
            (st.slab_bytes as f64) / (1024.0 * 1024.0),
            st.packed,
        );
    }

    let mut state = EngineState {
        target,
        vision,
        drafter,
        vocab,
        prefix_cache: PrefixCache::new(6),
        image_cache: Vec::new(),
        draft_k_max: cfg.draft_k_max,
        draft_p_stop: cfg.draft_p_stop,
        use_pld: cfg.use_pld,
        request_counter: 0,
    };

    for conn in listener.incoming() {
        match conn {
            Ok(mut stream) => {
                if let Err(err) = handle_connection(&mut stream, &mut state) {
                    eprintln!("request error: {err}");
                }
            }
            Err(err) => {
                eprintln!("accept error: {err}");
            }
        }
    }
    Ok(())
}

fn handle_connection(stream: &mut TcpStream, state: &mut EngineState) -> Result<(), String> {
    let _ = stream.set_nodelay(true);
    let Some(req) = read_http_request(stream)? else {
        return Ok(());
    };
    let path = req.path.split('?').next().unwrap_or(req.path.as_str());

    if req.method == "OPTIONS" {
        return write_cors_preflight(stream);
    }

    match (req.method.as_str(), path) {
        ("GET", "/health") => {
            let mut obj = BTreeMap::new();
            obj.insert("status".to_string(), JsonValue::String("ok".to_string()));
            obj.insert(
                "model".to_string(),
                JsonValue::String("inkling-2-mini".to_string()),
            );
            obj.insert(
                "device".to_string(),
                JsonValue::String(state.target.device_name()),
            );
            obj.insert(
                "kv_mode".to_string(),
                JsonValue::String(format!("{:?}", state.target.kv_mode())),
            );
            let (live_pages, cap_pages) = state.target.kv_pool_stats();
            let (pc_entries, pc_bytes) = state.prefix_cache.stats();
            obj.insert(
                "kv_cache_mib".to_string(),
                JsonValue::Number((state.target.kv_cache_bytes() as f64) / (1024.0 * 1024.0)),
            );
            obj.insert(
                "kv_pool_live_pages".to_string(),
                JsonValue::Number(live_pages as f64),
            );
            obj.insert(
                "kv_pool_capacity_pages".to_string(),
                JsonValue::Number(cap_pages as f64),
            );
            obj.insert(
                "prefix_cache_entries".to_string(),
                JsonValue::Number(pc_entries as f64),
            );
            obj.insert(
                "prefix_cache_mib".to_string(),
                JsonValue::Number((pc_bytes as f64) / (1024.0 * 1024.0)),
            );
            obj.insert(
                "max_ctx".to_string(),
                JsonValue::Number(state.target.max_ctx() as f64),
            );
            obj.insert(
                "drafter".to_string(),
                JsonValue::String(
                    state
                        .drafter
                        .as_ref()
                        .map(Drafter::name)
                        .unwrap_or("none")
                        .to_string(),
                ),
            );
            obj.insert("dspark".to_string(), JsonValue::Bool(state.drafter.is_some()));
            obj.insert("vision".to_string(), JsonValue::Bool(state.vision.is_some()));
            obj.insert("pld".to_string(), JsonValue::Bool(state.use_pld));
            obj.insert(
                "budgeted".to_string(),
                JsonValue::Bool(state.target.is_budgeted()),
            );
            write_json_response(stream, 200, "OK", &JsonValue::Object(obj))
        }
        ("GET", "/v1/models") => {
            let now = unix_ts() as f64;
            let mut m = BTreeMap::new();
            m.insert(
                "id".to_string(),
                JsonValue::String("inkling-2-mini".to_string()),
            );
            m.insert("object".to_string(), JsonValue::String("model".to_string()));
            m.insert("created".to_string(), JsonValue::Number(now));
            m.insert(
                "owned_by".to_string(),
                JsonValue::String("thinkingmachines".to_string()),
            );
            let mut root = BTreeMap::new();
            root.insert("object".to_string(), JsonValue::String("list".to_string()));
            root.insert(
                "data".to_string(),
                JsonValue::Array(vec![JsonValue::Object(m)]),
            );
            write_json_response(stream, 200, "OK", &JsonValue::Object(root))
        }
        ("POST", "/v1/chat/completions") => handle_chat_completions(stream, state, &req.body),
        _ => write_error_json(stream, 404, "Not Found", &format!("unknown endpoint {} {}", req.method, path)),
    }
}

fn handle_chat_completions(
    stream: &mut TcpStream,
    state: &mut EngineState,
    body: &[u8],
) -> Result<(), String> {
    let body_str = match std::str::from_utf8(body) {
        Ok(s) => s,
        Err(_) => return write_error_json(stream, 400, "Bad Request", "request body is not UTF-8"),
    };
    let req_json = match JsonValue::parse(body_str) {
        Ok(v) => v,
        Err(e) => return write_error_json(stream, 400, "Bad Request", &format!("invalid JSON: {e}")),
    };

    let messages = match req_json.get("messages").and_then(|v| v.as_arr().ok()) {
        Some(m) if !m.is_empty() => m,
        _ => return write_error_json(stream, 400, "Bad Request", "missing non-empty messages array"),
    };
    let tools = req_json.get("tools").and_then(|v| v.as_arr().ok());
    let reasoning_effort = req_json.get("reasoning_effort").or_else(|| {
        req_json
            .get("extra_body")
            .and_then(|eb| eb.get("reasoning_effort"))
    });
    let model_name = req_json
        .get("model")
        .and_then(|v| v.as_str().ok())
        .unwrap_or("inkling-2-mini")
        .to_string();
    let is_stream = req_json
        .get("stream")
        .and_then(|v| v.as_bool().ok())
        .unwrap_or(false);
    let include_usage = req_json
        .get("stream_options")
        .and_then(|so| so.get("include_usage"))
        .and_then(|v| v.as_bool().ok())
        .unwrap_or(true);

    let temperature = req_json
        .get("temperature")
        .and_then(|v| v.as_f64().ok())
        .unwrap_or(0.0) as f32;
    let top_p = req_json
        .get("top_p")
        .and_then(|v| v.as_f64().ok())
        .unwrap_or(1.0) as f32;
    let top_k = req_json
        .get("top_k")
        .and_then(|v| v.as_f64().ok())
        .map(|v| v.max(0.0) as usize)
        .unwrap_or(0);
    let min_p = req_json
        .get("min_p")
        .and_then(|v| v.as_f64().ok())
        .unwrap_or(0.0) as f32;
    let seed = req_json
        .get("seed")
        .and_then(|v| v.as_f64().ok())
        .map(|v| v.max(0.0) as u64)
        .unwrap_or(42);
    let stop_seqs = parse_stop_sequences(req_json.get("stop"));

    let chat_segments = match render_chat_segments(messages, tools, reasoning_effort, true) {
        Ok(s) => s,
        Err(e) => return write_error_json(stream, 400, "Bad Request", &e),
    };
    let has_images = chat_segments
        .iter()
        .any(|s| matches!(s, ChatSegment::ImageUrl(_)));
    if has_images && state.vision.is_none() {
        return write_error_json(
            stream,
            400,
            "Bad Request",
            "image input requires --mmproj (mmproj-Inkling-2-Mini-Q8_0.gguf)",
        );
    }

    let t_prefill = Instant::now();
    let mut encoded_images: Vec<Arc<EncodedImage>> = Vec::new();
    let mut owned_segments: Vec<OwnedSegment> = Vec::new();
    let mut prompt_keys: Vec<u64> = Vec::new();
    let mut text_history: Vec<u32> = Vec::new();
    let mut vision_ms = 0.0f64;

    for seg in chat_segments {
        match seg {
            ChatSegment::Text(text) => {
                let toks = state.vocab.encode(&text, true);
                if !toks.is_empty() {
                    for &t in &toks {
                        prompt_keys.push(text_cache_key(t));
                    }
                    text_history.extend_from_slice(&toks);
                    owned_segments.push(OwnedSegment::Tokens(toks));
                }
            }
            ChatSegment::ImageUrl(url) => {
                let raw = match load_image_url_bytes(&url) {
                    Ok(b) => b,
                    Err(e) => return write_error_json(stream, 400, "Bad Request", &e),
                };
                let hash = fnv1a_hash64(&raw);
                let enc = if let Some(pos) = state
                    .image_cache
                    .iter()
                    .position(|img| img.content_hash == hash)
                {
                    let hit = state.image_cache.remove(pos);
                    state.image_cache.push(hit.clone());
                    hit
                } else {
                    let vis = state.vision.as_mut().expect("vision checked");
                    let t_vis = Instant::now();
                    let fresh = match vis.encode_image_bytes(&state.target, &raw) {
                        Ok(img) => Arc::new(img),
                        Err(e) => return write_error_json(stream, 400, "Bad Request", &e),
                    };
                    vision_ms += t_vis.elapsed().as_secs_f64() * 1e3;
                    if state.image_cache.len() >= 4 {
                        state.image_cache.remove(0);
                    }
                    state.image_cache.push(fresh.clone());
                    fresh
                };
                for idx in 0..enc.n_tokens {
                    prompt_keys.push(vision_cache_key(enc.content_hash, idx));
                }
                text_history.push(u32::MAX);
                let img_idx = encoded_images.len();
                encoded_images.push(enc);
                owned_segments.push(OwnedSegment::Image(img_idx));
            }
        }
    }

    let prompt_len = prompt_keys.len();
    if prompt_len == 0 {
        return write_error_json(stream, 400, "Bad Request", "prompt tokenized to 0 tokens");
    }
    if prompt_len >= state.target.max_ctx() {
        return write_error_json(
            stream,
            400,
            "Bad Request",
            &format!(
                "prompt length {prompt_len} exceeds max_ctx {}",
                state.target.max_ctx()
            ),
        );
    }

    let req_max_tokens = req_json
        .get("max_completion_tokens")
        .or_else(|| req_json.get("max_tokens"))
        .and_then(|v| v.as_f64().ok())
        .map(|v| v.max(1.0) as usize)
        .unwrap_or(2048);
    let room = state.target.max_ctx().saturating_sub(prompt_len + 1);
    let max_tokens = req_max_tokens.min(room).max(1);

    state.request_counter += 1;
    let req_id = format!("chatcmpl-ll-{}-{}", unix_ts(), state.request_counter);
    let created = unix_ts();

    let cached_tokens = state.prefix_cache.restore_longest_prefix(
        &mut state.target,
        state.drafter.as_mut(),
        &prompt_keys,
    );

    let user_key = text_cache_key(TOK_MESSAGE_USER);
    let sys_boundary = prompt_keys
        .iter()
        .position(|&k| k == user_key)
        .filter(|&idx| idx > cached_tokens && idx > 16 && idx + 1 < prompt_len);

    let mut cur_off = cached_tokens;
    if let Some(sys_end) = sys_boundary {
        let sys_segs = slice_prompt_segments(&owned_segments, &encoded_images, cur_off, sys_end);
        if let Some(ref mut dr) = state.drafter {
            let _ = dr.prefill_pair_segments(&mut state.target, &sys_segs)?;
        } else {
            let _ = state.target.prefill_segments(&sys_segs)?;
        }
        state.prefix_cache.save_checkpoint(
            &prompt_keys[..sys_end],
            &mut state.target,
            state.drafter.as_ref(),
        );
        cur_off = sys_end;
    }

    let suffix_segs = slice_prompt_segments(&owned_segments, &encoded_images, cur_off, prompt_len);
    let greedy_first = if let Some(ref mut dr) = state.drafter {
        let (ft, _, _) = dr.prefill_pair_segments(&mut state.target, &suffix_segs)?;
        ft
    } else {
        let (ft, _) = state.target.prefill_segments(&suffix_segs)?;
        ft
    };
    if prompt_len >= 64 && prompt_len > cached_tokens + 32 {
        state.prefix_cache.save_checkpoint(
            &prompt_keys,
            &mut state.target,
            state.drafter.as_ref(),
        );
    }
    let prefill_ms = t_prefill.elapsed().as_secs_f64() * 1e3;

    let mut sampler = Sampler::new(SamplingParams {
        temperature,
        top_p,
        top_k,
        min_p,
        seed,
    });
    let first_tok = if sampler.is_greedy() {
        greedy_first
    } else {
        sampler.sample(state.target.logits())
    };

    if is_stream {
        write_sse_headers(stream)?;
        let init_chunk = build_sse_chunk(
            &req_id,
            created,
            &model_name,
            Some("assistant"),
            None,
            Some(""),
            None,
            None,
            None,
            None,
        );
        write_sse_data(stream, &init_chunk)?;
    }

    let mut parser = InklingStreamParser::new(state.request_counter.to_string());
    let mut reasoning_acc = String::new();
    let mut content_acc = String::new();
    let mut tool_calls_acc: Vec<ParsedToolCall> = Vec::new();
    let mut emitted_tokens: Vec<u32> = Vec::with_capacity(max_tokens.min(512));
    let mut finish_reason = "length";
    let mut saw_stop_token = false;

    let t_decode = Instant::now();
    let can_spec = !state.target.is_budgeted();

    let mut process_token = |tok: u32, vocab: &Vocab| -> Result<bool, String> {
        emitted_tokens.push(tok);
        let events = parser.push_token(vocab, tok);
        for ev in events {
            match ev {
                StreamEvent::ReasoningDelta(delta) => {
                    reasoning_acc.push_str(&delta);
                    if is_stream {
                        let chunk = build_sse_chunk(
                            &req_id,
                            created,
                            &model_name,
                            None,
                            Some(&delta),
                            None,
                            None,
                            None,
                            None,
                            None,
                        );
                        write_sse_data(stream, &chunk)?;
                    }
                }
                StreamEvent::ContentDelta(delta) => {
                    content_acc.push_str(&delta);
                    if is_stream {
                        let chunk = build_sse_chunk(
                            &req_id,
                            created,
                            &model_name,
                            None,
                            None,
                            Some(&delta),
                            None,
                            None,
                            None,
                            None,
                        );
                        write_sse_data(stream, &chunk)?;
                    }
                    if !stop_seqs.is_empty()
                        && stop_seqs.iter().any(|s| content_acc.ends_with(s.as_str()))
                    {
                        finish_reason = "stop";
                        saw_stop_token = true;
                        return Ok(false);
                    }
                }
                StreamEvent::ToolCall(tc) => {
                    if is_stream {
                        let chunk = build_sse_chunk(
                            &req_id,
                            created,
                            &model_name,
                            None,
                            None,
                            None,
                            Some(&tc),
                            None,
                            None,
                            None,
                        );
                        write_sse_data(stream, &chunk)?;
                    }
                    tool_calls_acc.push(tc);
                }
                StreamEvent::Stop => {
                    finish_reason = if tool_calls_acc.is_empty() {
                        "stop"
                    } else {
                        "tool_calls"
                    };
                    saw_stop_token = true;
                    return Ok(false);
                }
            }
        }
        Ok(true)
    };

    match (&mut state.drafter, can_spec, sampler.is_greedy()) {
        (Some(Drafter::Dflash2(df)), true, true) => {
            let vocab = &state.vocab;
            let _ = df.generate_greedy_stream(
                &mut state.target,
                &text_history,
                first_tok,
                max_tokens,
                state.draft_k_max,
                state.draft_p_stop,
                state.use_pld,
                |tok| process_token(tok, vocab),
            )?;
        }
        (Some(Drafter::Dflash2(df)), true, false) => {
            let vocab = &state.vocab;
            let _ = df.generate_sampled_stream(
                &mut state.target,
                &mut sampler,
                first_tok,
                max_tokens,
                state.draft_k_max,
                |tok| process_token(tok, vocab),
            )?;
        }
        (Some(Drafter::Dspark(ds)), true, true) => {
            let vocab = &state.vocab;
            let _ = ds.generate_greedy_stream(
                &mut state.target,
                first_tok,
                max_tokens,
                state.draft_k_max,
                state.draft_p_stop,
                |tok| process_token(tok, vocab),
            )?;
        }
        (drafter_opt, _, _) => {
            let vocab = &state.vocab;
            let mut cur_tok = first_tok;
            if process_token(cur_tok, vocab)? {
                for _ in 1..max_tokens {
                    let pos0 = state.target.pos();
                    let next_tok = if let Some(dr) = drafter_opt.as_mut() {
                        let (greedy_next, _) = state.target.forward_token_capture(cur_tok, true)?;
                        let _ = dr.inject_context(&state.target, pos0, 1, 1)?;
                        if sampler.is_greedy() {
                            greedy_next
                        } else {
                            sampler.sample(state.target.logits())
                        }
                    } else {
                        let (greedy_next, _) = state.target.forward_token(cur_tok, true)?;
                        if sampler.is_greedy() {
                            greedy_next
                        } else {
                            sampler.sample(state.target.logits())
                        }
                    };
                    cur_tok = next_tok;
                    if !process_token(cur_tok, vocab)? {
                        break;
                    }
                }
            }
        }
    }

    for ev in parser.finish() {
        match ev {
            StreamEvent::ReasoningDelta(delta) => {
                reasoning_acc.push_str(&delta);
                if is_stream {
                    let chunk = build_sse_chunk(
                        &req_id,
                        created,
                        &model_name,
                        None,
                        Some(&delta),
                        None,
                        None,
                        None,
                        None,
                        None,
                    );
                    write_sse_data(stream, &chunk)?;
                }
            }
            StreamEvent::ContentDelta(delta) => {
                content_acc.push_str(&delta);
                if is_stream {
                    let chunk = build_sse_chunk(
                        &req_id,
                        created,
                        &model_name,
                        None,
                        None,
                        Some(&delta),
                        None,
                        None,
                        None,
                        None,
                    );
                    write_sse_data(stream, &chunk)?;
                }
            }
            StreamEvent::ToolCall(tc) => {
                if is_stream {
                    let chunk = build_sse_chunk(
                        &req_id,
                        created,
                        &model_name,
                        None,
                        None,
                        None,
                        Some(&tc),
                        None,
                        None,
                        None,
                    );
                    write_sse_data(stream, &chunk)?;
                }
                tool_calls_acc.push(tc);
            }
            StreamEvent::Stop => {}
        }
    }
    if !tool_calls_acc.is_empty() && saw_stop_token {
        finish_reason = "tool_calls";
    }
    let decode_ms = t_decode.elapsed().as_secs_f64() * 1e3;

    let mut live_keys = prompt_keys;
    live_keys.extend(emitted_tokens.iter().map(|&t| text_cache_key(t)));
    if let Some(&last_tok) = emitted_tokens.last() {
        if state.target.pos() + 1 == live_keys.len() && state.target.pos() < state.target.max_ctx() {
            let pos0 = state.target.pos();
            if let Some(ref mut dr) = state.drafter {
                let _ = state.target.forward_token_capture(last_tok, false)?;
                let _ = dr.inject_context(&state.target, pos0, 1, 1)?;
            } else {
                let _ = state.target.forward_token(last_tok, false)?;
            }
        }
    }
    if state.target.pos() == live_keys.len() {
        state.prefix_cache.set_live_keys(live_keys);
    } else {
        state.prefix_cache.set_live_keys(Vec::new());
    }

    let completion_tokens = emitted_tokens.len();
    let decode_tps = if decode_ms > 0.0 {
        (completion_tokens as f64) / (decode_ms * 1e-3)
    } else {
        0.0
    };
    let usage = build_usage_json(prompt_len, completion_tokens, cached_tokens);
    let timings = build_timings_json(prefill_ms, decode_ms, decode_tps, cached_tokens);

    println!(
        "  [{}] prompt={} (cached={}, imgs={}) gen={} | vis={:.1}ms prefill={:.1}ms decode={:.1}ms ({:.1} tok/s) finish={}",
        req_id,
        prompt_len,
        cached_tokens,
        encoded_images.len(),
        completion_tokens,
        vision_ms,
        prefill_ms,
        decode_ms,
        decode_tps,
        finish_reason,
    );

    if is_stream {
        let final_chunk = build_sse_chunk(
            &req_id,
            created,
            &model_name,
            None,
            None,
            None,
            None,
            Some(finish_reason),
            if include_usage { Some(usage) } else { None },
            Some(timings),
        );
        write_sse_data(stream, &final_chunk)?;
        stream
            .write_all(b"data: [DONE]\n\n")
            .map_err(|e| format!("failed to write SSE [DONE]: {e}"))?;
        let _ = stream.flush();
        Ok(())
    } else {
        let resp = build_completion_json(
            &req_id,
            created,
            &model_name,
            &reasoning_acc,
            &content_acc,
            &tool_calls_acc,
            finish_reason,
            usage,
            timings,
        );
        write_json_response(stream, 200, "OK", &resp)
    }
}

fn parse_stop_sequences(val: Option<&JsonValue>) -> Vec<String> {
    match val {
        Some(JsonValue::String(s)) if !s.is_empty() => vec![s.clone()],
        Some(JsonValue::Array(arr)) => arr
            .iter()
            .filter_map(|v| v.as_str().ok())
            .filter(|s| !s.is_empty())
            .map(ToString::to_string)
            .collect(),
        _ => Vec::new(),
    }
}

fn build_usage_json(prompt_tokens: usize, completion_tokens: usize, cached_tokens: usize) -> JsonValue {
    let mut details = BTreeMap::new();
    details.insert(
        "cached_tokens".to_string(),
        JsonValue::Number(cached_tokens as f64),
    );
    let mut usage = BTreeMap::new();
    usage.insert(
        "prompt_tokens".to_string(),
        JsonValue::Number(prompt_tokens as f64),
    );
    usage.insert(
        "completion_tokens".to_string(),
        JsonValue::Number(completion_tokens as f64),
    );
    usage.insert(
        "total_tokens".to_string(),
        JsonValue::Number((prompt_tokens + completion_tokens) as f64),
    );
    usage.insert(
        "prompt_tokens_details".to_string(),
        JsonValue::Object(details),
    );
    JsonValue::Object(usage)
}

fn build_timings_json(
    prefill_ms: f64,
    decode_ms: f64,
    tokens_per_second: f64,
    cached_tokens: usize,
) -> JsonValue {
    let mut t = BTreeMap::new();
    t.insert("prefill_ms".to_string(), JsonValue::Number(prefill_ms));
    t.insert("decode_ms".to_string(), JsonValue::Number(decode_ms));
    t.insert(
        "tokens_per_second".to_string(),
        JsonValue::Number(tokens_per_second),
    );
    t.insert(
        "cached_tokens".to_string(),
        JsonValue::Number(cached_tokens as f64),
    );
    JsonValue::Object(t)
}

fn tool_call_to_json(tc: &ParsedToolCall, include_index: bool) -> JsonValue {
    let mut func = BTreeMap::new();
    func.insert("name".to_string(), JsonValue::String(tc.name.clone()));
    func.insert(
        "arguments".to_string(),
        JsonValue::String(tc.arguments.clone()),
    );
    let mut obj = BTreeMap::new();
    if include_index {
        obj.insert("index".to_string(), JsonValue::Number(tc.index as f64));
    }
    obj.insert("id".to_string(), JsonValue::String(tc.id.clone()));
    obj.insert("type".to_string(), JsonValue::String("function".to_string()));
    obj.insert("function".to_string(), JsonValue::Object(func));
    JsonValue::Object(obj)
}

#[allow(clippy::too_many_arguments)]
fn build_completion_json(
    id: &str,
    created: u64,
    model: &str,
    reasoning: &str,
    content: &str,
    tool_calls: &[ParsedToolCall],
    finish_reason: &str,
    usage: JsonValue,
    timings: JsonValue,
) -> JsonValue {
    let mut msg = BTreeMap::new();
    msg.insert("role".to_string(), JsonValue::String("assistant".to_string()));
    if content.is_empty() && !tool_calls.is_empty() {
        msg.insert("content".to_string(), JsonValue::Null);
    } else {
        msg.insert("content".to_string(), JsonValue::String(content.to_string()));
    }
    if !reasoning.is_empty() {
        msg.insert(
            "reasoning_content".to_string(),
            JsonValue::String(reasoning.to_string()),
        );
    }
    if !tool_calls.is_empty() {
        msg.insert(
            "tool_calls".to_string(),
            JsonValue::Array(
                tool_calls
                    .iter()
                    .map(|tc| tool_call_to_json(tc, false))
                    .collect(),
            ),
        );
    }

    let mut choice = BTreeMap::new();
    choice.insert("index".to_string(), JsonValue::Number(0.0));
    choice.insert("message".to_string(), JsonValue::Object(msg));
    choice.insert(
        "finish_reason".to_string(),
        JsonValue::String(finish_reason.to_string()),
    );

    let mut root = BTreeMap::new();
    root.insert("id".to_string(), JsonValue::String(id.to_string()));
    root.insert(
        "object".to_string(),
        JsonValue::String("chat.completion".to_string()),
    );
    root.insert("created".to_string(), JsonValue::Number(created as f64));
    root.insert("model".to_string(), JsonValue::String(model.to_string()));
    root.insert(
        "choices".to_string(),
        JsonValue::Array(vec![JsonValue::Object(choice)]),
    );
    root.insert("usage".to_string(), usage);
    root.insert("timings".to_string(), timings);
    JsonValue::Object(root)
}

#[allow(clippy::too_many_arguments)]
fn build_sse_chunk(
    id: &str,
    created: u64,
    model: &str,
    role: Option<&str>,
    reasoning_delta: Option<&str>,
    content_delta: Option<&str>,
    tool_call: Option<&ParsedToolCall>,
    finish_reason: Option<&str>,
    usage: Option<JsonValue>,
    timings: Option<JsonValue>,
) -> JsonValue {
    let mut delta = BTreeMap::new();
    if let Some(r) = role {
        delta.insert("role".to_string(), JsonValue::String(r.to_string()));
    }
    if let Some(rc) = reasoning_delta {
        delta.insert(
            "reasoning_content".to_string(),
            JsonValue::String(rc.to_string()),
        );
    }
    if let Some(c) = content_delta {
        delta.insert("content".to_string(), JsonValue::String(c.to_string()));
    }
    if let Some(tc) = tool_call {
        delta.insert(
            "tool_calls".to_string(),
            JsonValue::Array(vec![tool_call_to_json(tc, true)]),
        );
    }

    let mut choice = BTreeMap::new();
    choice.insert("index".to_string(), JsonValue::Number(0.0));
    choice.insert("delta".to_string(), JsonValue::Object(delta));
    choice.insert(
        "finish_reason".to_string(),
        match finish_reason {
            Some(r) => JsonValue::String(r.to_string()),
            None => JsonValue::Null,
        },
    );

    let mut root = BTreeMap::new();
    root.insert("id".to_string(), JsonValue::String(id.to_string()));
    root.insert(
        "object".to_string(),
        JsonValue::String("chat.completion.chunk".to_string()),
    );
    root.insert("created".to_string(), JsonValue::Number(created as f64));
    root.insert("model".to_string(), JsonValue::String(model.to_string()));
    root.insert(
        "choices".to_string(),
        JsonValue::Array(vec![JsonValue::Object(choice)]),
    );
    if let Some(u) = usage {
        root.insert("usage".to_string(), u);
    }
    if let Some(t) = timings {
        root.insert("timings".to_string(), t);
    }
    JsonValue::Object(root)
}

fn read_http_request(stream: &mut TcpStream) -> Result<Option<HttpRequest>, String> {
    let mut reader = BufReader::new(stream.try_clone().map_err(|e| e.to_string())?);
    let mut req_line = String::new();
    let n = reader
        .read_line(&mut req_line)
        .map_err(|e| format!("failed to read request line: {e}"))?;
    if n == 0 {
        return Ok(None);
    }
    let parts: Vec<&str> = req_line.split_whitespace().collect();
    if parts.len() < 2 {
        return Err(format!("malformed HTTP request line: {}", req_line.trim()));
    }
    let method = parts[0].to_string();
    let path = parts[1].to_string();

    let mut headers = HashMap::new();
    loop {
        let mut line = String::new();
        let read = reader
            .read_line(&mut line)
            .map_err(|e| format!("failed to read HTTP header: {e}"))?;
        if read == 0 || line == "\r\n" || line == "\n" {
            break;
        }
        if let Some((k, v)) = line.split_once(':') {
            headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
        }
    }

    let is_chunked = headers
        .get("transfer-encoding")
        .map(|v| v.to_ascii_lowercase().contains("chunked"))
        .unwrap_or(false);
    let mut body = Vec::new();
    if is_chunked {
        loop {
            let mut size_line = String::new();
            reader
                .read_line(&mut size_line)
                .map_err(|e| format!("failed to read chunk size: {e}"))?;
            let hex = size_line.split(';').next().unwrap_or("").trim();
            let chunk_len = usize::from_str_radix(hex, 16)
                .map_err(|e| format!("invalid chunk size '{hex}': {e}"))?;
            if chunk_len == 0 {
                let mut trailer = String::new();
                let _ = reader.read_line(&mut trailer);
                break;
            }
            let start = body.len();
            body.resize(start + chunk_len, 0);
            reader
                .read_exact(&mut body[start..])
                .map_err(|e| format!("failed to read chunk body: {e}"))?;
            let mut crlf = [0u8; 2];
            let _ = reader.read_exact(&mut crlf);
        }
    } else if let Some(cl) = headers.get("content-length") {
        let len: usize = cl
            .parse()
            .map_err(|e| format!("invalid Content-Length '{cl}': {e}"))?;
        if len > 64 * 1024 * 1024 {
            return Err(format!("request body too large ({len} bytes)"));
        }
        body.resize(len, 0);
        reader
            .read_exact(&mut body)
            .map_err(|e| format!("failed to read request body: {e}"))?;
    }

    Ok(Some(HttpRequest { method, path, body }))
}

fn write_cors_preflight(stream: &mut TcpStream) -> Result<(), String> {
    let resp = concat!(
        "HTTP/1.1 204 No Content\r\n",
        "Access-Control-Allow-Origin: *\r\n",
        "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n",
        "Access-Control-Allow-Headers: Content-Type, Authorization\r\n",
        "Connection: close\r\n\r\n"
    );
    stream
        .write_all(resp.as_bytes())
        .map_err(|e| format!("failed to write CORS response: {e}"))?;
    let _ = stream.flush();
    Ok(())
}

fn write_json_response(
    stream: &mut TcpStream,
    status: u16,
    reason: &str,
    payload: &JsonValue,
) -> Result<(), String> {
    let body = payload.to_json_string();
    let header = format!(
        "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n",
        body.len()
    );
    stream
        .write_all(header.as_bytes())
        .and_then(|_| stream.write_all(body.as_bytes()))
        .map_err(|e| format!("failed to write HTTP response: {e}"))?;
    let _ = stream.flush();
    Ok(())
}

fn write_error_json(stream: &mut TcpStream, status: u16, reason: &str, msg: &str) -> Result<(), String> {
    let mut err_obj = BTreeMap::new();
    err_obj.insert("message".to_string(), JsonValue::String(msg.to_string()));
    err_obj.insert("type".to_string(), JsonValue::String("invalid_request_error".to_string()));
    let mut root = BTreeMap::new();
    root.insert("error".to_string(), JsonValue::Object(err_obj));
    write_json_response(stream, status, reason, &JsonValue::Object(root))
}

fn write_sse_headers(stream: &mut TcpStream) -> Result<(), String> {
    let header = concat!(
        "HTTP/1.1 200 OK\r\n",
        "Content-Type: text/event-stream\r\n",
        "Cache-Control: no-cache\r\n",
        "Access-Control-Allow-Origin: *\r\n",
        "Connection: close\r\n\r\n"
    );
    stream
        .write_all(header.as_bytes())
        .map_err(|e| format!("failed to write SSE headers: {e}"))?;
    let _ = stream.flush();
    Ok(())
}

fn write_sse_data(stream: &mut TcpStream, payload: &JsonValue) -> Result<(), String> {
    let line = format!("data: {}\n\n", payload.to_json_string());
    stream
        .write_all(line.as_bytes())
        .map_err(|e| format!("failed to write SSE chunk: {e}"))?;
    let _ = stream.flush();
    Ok(())
}

fn unix_ts() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}
