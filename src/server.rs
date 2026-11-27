use std::collections::{BTreeMap, HashMap};
use std::io::{BufRead, BufReader, ErrorKind, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use crate::chat::{
    render_anthropic_segments, render_chat_segments, ChatSegment, InklingStreamParser,
    ParsedToolCall, StreamEvent,
};
use crate::dflash2::Dflash2Model;
use crate::dspark::DsparkModel;
use crate::grammar::ToolCallGrammar;
use crate::image::{fnv1a_hash64, load_image_url_bytes};
use crate::json::JsonValue;
use crate::model::{InklingModel, KvMode, PromptSegment, N_EMBD};
use crate::prefix_cache::{
    compute_cache_fingerprint, text_cache_key, vision_cache_key, DiskCacheConfig, Drafter,
    PrefixCache,
};
use crate::sampler::{Sampler, SamplingParams};
use crate::vision::{EncodedImage, VisionEncoder};
use crate::vocab::{Vocab, TOK_MESSAGE_USER};

/// Runtime configuration for the OpenAI- and Anthropic-compatible local inference HTTP server.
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
    pub prefix_cache_dir: Option<PathBuf>,
    pub prefix_cache_ttl_secs: u64,
    pub prefix_cache_max_mib: usize,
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

struct GenerationRequest {
    req_id: String,
    model_name: String,
    segments: Vec<ChatSegment>,
    tools: Option<Vec<JsonValue>>,
    max_tokens: usize,
    sampling: SamplingParams,
    stop_seqs: Vec<String>,
    is_stream: bool,
}

#[derive(Clone, Copy)]
enum ApiFormat {
    OpenAi { created: u64, include_usage: bool },
    Anthropic,
}

struct AnthropicSseState {
    next_index: usize,
    open_block: Option<(usize, &'static str)>,
}

impl AnthropicSseState {
    fn new() -> Self {
        Self {
            next_index: 0,
            open_block: None,
        }
    }

    fn close_open_block(&mut self, stream: &mut TcpStream) -> Result<bool, String> {
        if let Some((idx, _)) = self.open_block.take() {
            let mut ev = BTreeMap::new();
            ev.insert(
                "type".to_string(),
                JsonValue::String("content_block_stop".to_string()),
            );
            ev.insert("index".to_string(), JsonValue::Number(idx as f64));
            return write_named_sse(stream, "content_block_stop", &JsonValue::Object(ev));
        }
        Ok(true)
    }

    fn push_thinking(&mut self, stream: &mut TcpStream, delta: &str) -> Result<bool, String> {
        let idx = match self.open_block {
            Some((idx, "thinking")) => idx,
            _ => {
                if !self.close_open_block(stream)? {
                    return Ok(false);
                }
                let idx = self.next_index;
                self.next_index += 1;
                self.open_block = Some((idx, "thinking"));
                let mut blk = BTreeMap::new();
                blk.insert("type".to_string(), JsonValue::String("thinking".to_string()));
                blk.insert("thinking".to_string(), JsonValue::String(String::new()));
                let mut ev = BTreeMap::new();
                ev.insert(
                    "type".to_string(),
                    JsonValue::String("content_block_start".to_string()),
                );
                ev.insert("index".to_string(), JsonValue::Number(idx as f64));
                ev.insert("content_block".to_string(), JsonValue::Object(blk));
                if !write_named_sse(stream, "content_block_start", &JsonValue::Object(ev))? {
                    return Ok(false);
                }
                idx
            }
        };
        let mut d = BTreeMap::new();
        d.insert(
            "type".to_string(),
            JsonValue::String("thinking_delta".to_string()),
        );
        d.insert("thinking".to_string(), JsonValue::String(delta.to_string()));
        let mut ev = BTreeMap::new();
        ev.insert(
            "type".to_string(),
            JsonValue::String("content_block_delta".to_string()),
        );
        ev.insert("index".to_string(), JsonValue::Number(idx as f64));
        ev.insert("delta".to_string(), JsonValue::Object(d));
        write_named_sse(stream, "content_block_delta", &JsonValue::Object(ev))
    }

    fn push_text(&mut self, stream: &mut TcpStream, delta: &str) -> Result<bool, String> {
        let idx = match self.open_block {
            Some((idx, "text")) => idx,
            _ => {
                if !self.close_open_block(stream)? {
                    return Ok(false);
                }
                let idx = self.next_index;
                self.next_index += 1;
                self.open_block = Some((idx, "text"));
                let mut blk = BTreeMap::new();
                blk.insert("type".to_string(), JsonValue::String("text".to_string()));
                blk.insert("text".to_string(), JsonValue::String(String::new()));
                let mut ev = BTreeMap::new();
                ev.insert(
                    "type".to_string(),
                    JsonValue::String("content_block_start".to_string()),
                );
                ev.insert("index".to_string(), JsonValue::Number(idx as f64));
                ev.insert("content_block".to_string(), JsonValue::Object(blk));
                if !write_named_sse(stream, "content_block_start", &JsonValue::Object(ev))? {
                    return Ok(false);
                }
                idx
            }
        };
        let mut d = BTreeMap::new();
        d.insert(
            "type".to_string(),
            JsonValue::String("text_delta".to_string()),
        );
        d.insert("text".to_string(), JsonValue::String(delta.to_string()));
        let mut ev = BTreeMap::new();
        ev.insert(
            "type".to_string(),
            JsonValue::String("content_block_delta".to_string()),
        );
        ev.insert("index".to_string(), JsonValue::Number(idx as f64));
        ev.insert("delta".to_string(), JsonValue::Object(d));
        write_named_sse(stream, "content_block_delta", &JsonValue::Object(ev))
    }

    fn push_tool_call(&mut self, stream: &mut TcpStream, tc: &ParsedToolCall) -> Result<bool, String> {
        if !self.close_open_block(stream)? {
            return Ok(false);
        }
        let idx = self.next_index;
        self.next_index += 1;
        let tool_id = format!("toolu_{}", tc.id);
        let mut blk = BTreeMap::new();
        blk.insert("type".to_string(), JsonValue::String("tool_use".to_string()));
        blk.insert("id".to_string(), JsonValue::String(tool_id));
        blk.insert("name".to_string(), JsonValue::String(tc.name.clone()));
        blk.insert("input".to_string(), JsonValue::Object(BTreeMap::new()));
        let mut start_ev = BTreeMap::new();
        start_ev.insert(
            "type".to_string(),
            JsonValue::String("content_block_start".to_string()),
        );
        start_ev.insert("index".to_string(), JsonValue::Number(idx as f64));
        start_ev.insert("content_block".to_string(), JsonValue::Object(blk));
        if !write_named_sse(stream, "content_block_start", &JsonValue::Object(start_ev))? {
            return Ok(false);
        }

        let mut d = BTreeMap::new();
        d.insert(
            "type".to_string(),
            JsonValue::String("input_json_delta".to_string()),
        );
        d.insert(
            "partial_json".to_string(),
            JsonValue::String(tc.arguments.clone()),
        );
        let mut delta_ev = BTreeMap::new();
        delta_ev.insert(
            "type".to_string(),
            JsonValue::String("content_block_delta".to_string()),
        );
        delta_ev.insert("index".to_string(), JsonValue::Number(idx as f64));
        delta_ev.insert("delta".to_string(), JsonValue::Object(d));
        if !write_named_sse(stream, "content_block_delta", &JsonValue::Object(delta_ev))? {
            return Ok(false);
        }

        let mut stop_ev = BTreeMap::new();
        stop_ev.insert(
            "type".to_string(),
            JsonValue::String("content_block_stop".to_string()),
        );
        stop_ev.insert("index".to_string(), JsonValue::Number(idx as f64));
        write_named_sse(stream, "content_block_stop", &JsonValue::Object(stop_ev))
    }

    fn finish(
        &mut self,
        stream: &mut TcpStream,
        stop_reason: &str,
        stop_seq: Option<&str>,
        output_tokens: usize,
    ) -> Result<bool, String> {
        if !self.close_open_block(stream)? {
            return Ok(false);
        }
        let mut delta = BTreeMap::new();
        delta.insert(
            "stop_reason".to_string(),
            JsonValue::String(stop_reason.to_string()),
        );
        delta.insert(
            "stop_sequence".to_string(),
            match stop_seq {
                Some(s) => JsonValue::String(s.to_string()),
                None => JsonValue::Null,
            },
        );
        let mut usage = BTreeMap::new();
        usage.insert(
            "output_tokens".to_string(),
            JsonValue::Number(output_tokens as f64),
        );
        let mut md = BTreeMap::new();
        md.insert(
            "type".to_string(),
            JsonValue::String("message_delta".to_string()),
        );
        md.insert("delta".to_string(), JsonValue::Object(delta));
        md.insert("usage".to_string(), JsonValue::Object(usage));
        if !write_named_sse(stream, "message_delta", &JsonValue::Object(md))? {
            return Ok(false);
        }
        let mut ms = BTreeMap::new();
        ms.insert(
            "type".to_string(),
            JsonValue::String("message_stop".to_string()),
        );
        write_named_sse(stream, "message_stop", &JsonValue::Object(ms))
    }
}

/// Start the HTTP server (`GET /health`, `GET /v1/models`, `POST /v1/chat/completions`, `POST /v1/messages`).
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
    let listener = TcpListener::bind(&addr).map_err(|e| format!("failed to bind {addr}: {e}"))?;

    let drafter_name = drafter.as_ref().map(Drafter::name).unwrap_or("none");
    let drafter_kind = drafter.as_ref().map(Drafter::kind_id).unwrap_or(0);
    let drafter_path = cfg.dflash2_path.as_deref().or(cfg.dspark_path.as_deref());
    let prefix_cache = if let Some(ref cache_dir) = cfg.prefix_cache_dir {
        if cfg.prefix_cache_ttl_secs > 0 && cfg.prefix_cache_max_mib > 0 {
            let fp = compute_cache_fingerprint(
                &cfg.model_path,
                target.kv_mode(),
                drafter_name,
                drafter_path,
            );
            let dcfg = DiskCacheConfig {
                dir: cache_dir.clone(),
                ttl_secs: cfg.prefix_cache_ttl_secs,
                max_bytes: (cfg.prefix_cache_max_mib as u64) * 1024 * 1024,
                fingerprint: fp,
                kv_mode: target.kv_mode(),
                drafter_kind,
            };
            PrefixCache::with_disk(12, dcfg)?
        } else {
            PrefixCache::new(12)
        }
    } else {
        PrefixCache::new(12)
    };
    let dstats = prefix_cache.disk_stats();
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
    if dstats.enabled {
        println!(
            "  DiskPrefixCache: dir={} | entries={} ({:.1} / {:.0} MiB) | ttl={}s",
            cfg.prefix_cache_dir
                .as_ref()
                .map(|p| p.display().to_string())
                .unwrap_or_default(),
            dstats.entries,
            (dstats.bytes as f64) / (1024.0 * 1024.0),
            (dstats.max_bytes as f64) / (1024.0 * 1024.0),
            dstats.ttl_secs,
        );
    }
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
        prefix_cache,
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
            state.prefix_cache.sweep_disk();
            let (live_pages, cap_pages) = state.target.kv_pool_stats();
            let (pc_entries, pc_bytes) = state.prefix_cache.stats();
            let dc = state.prefix_cache.disk_stats();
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
            obj.insert("disk_cache_enabled".to_string(), JsonValue::Bool(dc.enabled));
            obj.insert(
                "disk_cache_entries".to_string(),
                JsonValue::Number(dc.entries as f64),
            );
            obj.insert(
                "disk_cache_mib".to_string(),
                JsonValue::Number((dc.bytes as f64) / (1024.0 * 1024.0)),
            );
            obj.insert(
                "disk_cache_ttl_secs".to_string(),
                JsonValue::Number(dc.ttl_secs as f64),
            );
            obj.insert(
                "disk_cache_max_mib".to_string(),
                JsonValue::Number((dc.max_bytes as f64) / (1024.0 * 1024.0)),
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
        ("POST", "/v1/messages") => handle_anthropic_messages(stream, state, &req.body),
        _ => write_error_json(
            stream,
            404,
            "Not Found",
            &format!("unknown endpoint {} {}", req.method, path),
            false,
        ),
    }
}

fn handle_chat_completions(
    stream: &mut TcpStream,
    state: &mut EngineState,
    body: &[u8],
) -> Result<(), String> {
    let body_str = match std::str::from_utf8(body) {
        Ok(s) => s,
        Err(_) => {
            return write_error_json(stream, 400, "Bad Request", "request body is not UTF-8", false);
        }
    };
    let req_json = match JsonValue::parse(body_str) {
        Ok(v) => v,
        Err(e) => {
            return write_error_json(stream, 400, "Bad Request", &format!("invalid JSON: {e}"), false);
        }
    };

    let messages = match req_json.get("messages").and_then(|v| v.as_arr().ok()) {
        Some(m) if !m.is_empty() => m,
        _ => {
            return write_error_json(
                stream,
                400,
                "Bad Request",
                "missing non-empty messages array",
                false,
            );
        }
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
    let max_tokens = req_json
        .get("max_completion_tokens")
        .or_else(|| req_json.get("max_tokens"))
        .and_then(|v| v.as_f64().ok())
        .map(|v| v.max(1.0) as usize)
        .unwrap_or(2048);

    let sampling = SamplingParams {
        temperature: req_json
            .get("temperature")
            .and_then(|v| v.as_f64().ok())
            .unwrap_or(0.0) as f32,
        top_p: req_json
            .get("top_p")
            .and_then(|v| v.as_f64().ok())
            .unwrap_or(1.0) as f32,
        top_k: req_json
            .get("top_k")
            .and_then(|v| v.as_f64().ok())
            .map(|v| v.max(0.0) as usize)
            .unwrap_or(0),
        min_p: req_json
            .get("min_p")
            .and_then(|v| v.as_f64().ok())
            .unwrap_or(0.0) as f32,
        seed: req_json
            .get("seed")
            .and_then(|v| v.as_f64().ok())
            .map(|v| v.max(0.0) as u64)
            .unwrap_or(42),
    };
    let stop_seqs = parse_stop_sequences(req_json.get("stop"));

    let segments = match render_chat_segments(messages, tools, reasoning_effort, true) {
        Ok(s) => s,
        Err(e) => return write_error_json(stream, 400, "Bad Request", &e, false),
    };

    state.request_counter += 1;
    let created = unix_ts();
    let req = GenerationRequest {
        req_id: format!("chatcmpl-ll-{created}-{}", state.request_counter),
        model_name,
        segments,
        tools: tools.map(|t| t.to_vec()),
        max_tokens,
        sampling,
        stop_seqs,
        is_stream,
    };
    execute_generation(
        stream,
        state,
        req,
        ApiFormat::OpenAi {
            created,
            include_usage,
        },
    )
}

fn handle_anthropic_messages(
    stream: &mut TcpStream,
    state: &mut EngineState,
    body: &[u8],
) -> Result<(), String> {
    let body_str = match std::str::from_utf8(body) {
        Ok(s) => s,
        Err(_) => {
            return write_error_json(stream, 400, "Bad Request", "request body is not UTF-8", true);
        }
    };
    let req_json = match JsonValue::parse(body_str) {
        Ok(v) => v,
        Err(e) => {
            return write_error_json(stream, 400, "Bad Request", &format!("invalid JSON: {e}"), true);
        }
    };

    let messages = match req_json.get("messages").and_then(|v| v.as_arr().ok()) {
        Some(m) if !m.is_empty() => m,
        _ => {
            return write_error_json(
                stream,
                400,
                "Bad Request",
                "missing non-empty messages array",
                true,
            );
        }
    };
    let system = req_json.get("system");
    let tools = req_json.get("tools").and_then(|v| v.as_arr().ok());
    let thinking = req_json.get("thinking");
    let model_name = req_json
        .get("model")
        .and_then(|v| v.as_str().ok())
        .unwrap_or("inkling-2-mini")
        .to_string();
    let is_stream = req_json
        .get("stream")
        .and_then(|v| v.as_bool().ok())
        .unwrap_or(false);
    let max_tokens = req_json
        .get("max_tokens")
        .and_then(|v| v.as_f64().ok())
        .map(|v| v.max(1.0) as usize)
        .unwrap_or(2048);

    let sampling = SamplingParams {
        temperature: req_json
            .get("temperature")
            .and_then(|v| v.as_f64().ok())
            .unwrap_or(0.0) as f32,
        top_p: req_json
            .get("top_p")
            .and_then(|v| v.as_f64().ok())
            .unwrap_or(1.0) as f32,
        top_k: req_json
            .get("top_k")
            .and_then(|v| v.as_f64().ok())
            .map(|v| v.max(0.0) as usize)
            .unwrap_or(0),
        min_p: 0.0,
        seed: 42,
    };
    let stop_seqs = parse_stop_sequences(req_json.get("stop_sequences"));

    let segments = match render_anthropic_segments(system, messages, tools, thinking) {
        Ok(s) => s,
        Err(e) => return write_error_json(stream, 400, "Bad Request", &e, true),
    };

    state.request_counter += 1;
    let req = GenerationRequest {
        req_id: format!("msg_ll_{}_{}", unix_ts(), state.request_counter),
        model_name,
        segments,
        tools: tools.map(|t| t.to_vec()),
        max_tokens,
        sampling,
        stop_seqs,
        is_stream,
    };
    execute_generation(stream, state, req, ApiFormat::Anthropic)
}

fn execute_generation(
    stream: &mut TcpStream,
    state: &mut EngineState,
    req: GenerationRequest,
    api_format: ApiFormat,
) -> Result<(), String> {
    let is_anthropic = matches!(api_format, ApiFormat::Anthropic);
    let has_images = req
        .segments
        .iter()
        .any(|s| matches!(s, ChatSegment::ImageUrl(_)));
    if has_images && state.vision.is_none() {
        return write_error_json(
            stream,
            400,
            "Bad Request",
            "image input requires --mmproj (mmproj-Inkling-2-Mini-Q8_0.gguf)",
            is_anthropic,
        );
    }

    let t_prefill = Instant::now();
    let mut encoded_images: Vec<Arc<EncodedImage>> = Vec::new();
    let mut owned_segments: Vec<OwnedSegment> = Vec::new();
    let mut prompt_keys: Vec<u64> = Vec::new();
    let mut text_history: Vec<u32> = Vec::new();
    let mut vision_ms = 0.0f64;

    for seg in req.segments {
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
                    Err(e) => return write_error_json(stream, 400, "Bad Request", &e, is_anthropic),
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
                        Err(e) => {
                            return write_error_json(stream, 400, "Bad Request", &e, is_anthropic);
                        }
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
        return write_error_json(
            stream,
            400,
            "Bad Request",
            "prompt tokenized to 0 tokens",
            is_anthropic,
        );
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
            is_anthropic,
        );
    }

    let room = state.target.max_ctx().saturating_sub(prompt_len + 1);
    let max_tokens = req.max_tokens.min(room).max(1);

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
        if is_stream_disconnected(stream) {
            state.prefix_cache.set_live_keys(prompt_keys[..sys_end].to_vec());
            println!("  [{}] cancelled during prefill (after system checkpoint)", req.req_id);
            return Ok(());
        }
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

    if is_stream_disconnected(stream) {
        state.prefix_cache.set_live_keys(prompt_keys);
        println!(
            "  [{}] prompt={} (cached={}) cancelled before decode",
            req.req_id, prompt_len, cached_tokens
        );
        return Ok(());
    }

    let mut sampler = Sampler::new(req.sampling);
    let mut grammar = req.tools.as_deref().and_then(ToolCallGrammar::from_tools);
    let first_tok = if sampler.is_greedy() {
        greedy_first
    } else {
        sampler.sample(state.target.logits())
    };

    let mut client_disconnected = false;
    let mut anth_sse = AnthropicSseState::new();
    if req.is_stream {
        if !write_sse_headers(stream)? {
            client_disconnected = true;
        } else {
            match api_format {
                ApiFormat::OpenAi { created, .. } => {
                    let init_chunk = build_sse_chunk(
                        &req.req_id,
                        created,
                        &req.model_name,
                        Some("assistant"),
                        None,
                        Some(""),
                        None,
                        None,
                        None,
                        None,
                    );
                    if !write_sse_data(stream, &init_chunk)? {
                        client_disconnected = true;
                    }
                }
                ApiFormat::Anthropic => {
                    let start_ev = build_anthropic_message_start(
                        &req.req_id,
                        &req.model_name,
                        prompt_len,
                        cached_tokens,
                    );
                    if !write_named_sse(stream, "message_start", &start_ev)? {
                        client_disconnected = true;
                    }
                }
            }
        }
    }

    let mut parser = InklingStreamParser::new(state.request_counter.to_string());
    let mut reasoning_acc = String::new();
    let mut content_acc = String::new();
    let mut tool_calls_acc: Vec<ParsedToolCall> = Vec::new();
    let mut emitted_tokens: Vec<u32> = Vec::with_capacity(max_tokens.min(512));
    let mut finish_reason = "length";
    let mut matched_stop_seq: Option<String> = None;
    let mut saw_stop_token = false;

    let t_decode = Instant::now();
    let can_spec = !state.target.is_budgeted();

    if !client_disconnected {
        let req_id = &req.req_id;
        let model_name = &req.model_name;
        let stop_seqs = &req.stop_seqs;
        let is_stream = req.is_stream;

        let emit_event = |ev: StreamEvent,
                              stream: &mut TcpStream,
                              anth_sse: &mut AnthropicSseState,
                              reasoning_acc: &mut String,
                              content_acc: &mut String,
                              tool_calls_acc: &mut Vec<ParsedToolCall>,
                              finish_reason: &mut &str,
                              matched_stop_seq: &mut Option<String>,
                              saw_stop_token: &mut bool,
                              client_disconnected: &mut bool|
         -> Result<bool, String> {
            match ev {
                StreamEvent::ReasoningDelta(delta) => {
                    reasoning_acc.push_str(&delta);
                    if is_stream {
                        let ok = match api_format {
                            ApiFormat::OpenAi { created, .. } => {
                                let chunk = build_sse_chunk(
                                    req_id,
                                    created,
                                    model_name,
                                    None,
                                    Some(&delta),
                                    None,
                                    None,
                                    None,
                                    None,
                                    None,
                                );
                                write_sse_data(stream, &chunk)?
                            }
                            ApiFormat::Anthropic => anth_sse.push_thinking(stream, &delta)?,
                        };
                        if !ok {
                            *client_disconnected = true;
                            return Ok(false);
                        }
                    }
                }
                StreamEvent::ContentDelta(delta) => {
                    content_acc.push_str(&delta);
                    if is_stream {
                        let ok = match api_format {
                            ApiFormat::OpenAi { created, .. } => {
                                let chunk = build_sse_chunk(
                                    req_id,
                                    created,
                                    model_name,
                                    None,
                                    None,
                                    Some(&delta),
                                    None,
                                    None,
                                    None,
                                    None,
                                );
                                write_sse_data(stream, &chunk)?
                            }
                            ApiFormat::Anthropic => anth_sse.push_text(stream, &delta)?,
                        };
                        if !ok {
                            *client_disconnected = true;
                            return Ok(false);
                        }
                    }
                    if let Some(hit) = stop_seqs.iter().find(|s| content_acc.ends_with(s.as_str())) {
                        *finish_reason = "stop";
                        *matched_stop_seq = Some(hit.clone());
                        *saw_stop_token = true;
                        return Ok(false);
                    }
                }
                StreamEvent::ToolCall(tc) => {
                    if is_stream {
                        let ok = match api_format {
                            ApiFormat::OpenAi { created, .. } => {
                                let chunk = build_sse_chunk(
                                    req_id,
                                    created,
                                    model_name,
                                    None,
                                    None,
                                    None,
                                    Some(&tc),
                                    None,
                                    None,
                                    None,
                                );
                                write_sse_data(stream, &chunk)?
                            }
                            ApiFormat::Anthropic => anth_sse.push_tool_call(stream, &tc)?,
                        };
                        if !ok {
                            *client_disconnected = true;
                            return Ok(false);
                        }
                    }
                    tool_calls_acc.push(tc);
                }
                StreamEvent::Stop => {
                    *finish_reason = if tool_calls_acc.is_empty() {
                        "stop"
                    } else {
                        "tool_calls"
                    };
                    *saw_stop_token = true;
                    return Ok(false);
                }
            }
            Ok(true)
        };

        let mut process_token = |tok: u32, vocab: &Vocab| -> Result<bool, String> {
            emitted_tokens.push(tok);
            let events = parser.push_token(vocab, tok);
            for ev in events {
                if !emit_event(
                    ev,
                    stream,
                    &mut anth_sse,
                    &mut reasoning_acc,
                    &mut content_acc,
                    &mut tool_calls_acc,
                    &mut finish_reason,
                    &mut matched_stop_seq,
                    &mut saw_stop_token,
                    &mut client_disconnected,
                )? {
                    return Ok(false);
                }
            }
            if emitted_tokens.len() % 8 == 0 && is_stream_disconnected(stream) {
                client_disconnected = true;
                return Ok(false);
            }
            Ok(true)
        };

        match (&mut state.drafter, can_spec, sampler.is_greedy()) {
            (Some(Drafter::Dflash2(df)), true, true) => {
                let vocab = &state.vocab;
                let _ = df.generate_greedy_stream_constrained(
                    &mut state.target,
                    &text_history,
                    first_tok,
                    max_tokens,
                    state.draft_k_max,
                    state.draft_p_stop,
                    state.use_pld,
                    Some(vocab),
                    grammar.as_mut(),
                    |tok| process_token(tok, vocab),
                )?;
            }
            (Some(Drafter::Dflash2(df)), true, false) => {
                let vocab = &state.vocab;
                let _ = df.generate_sampled_stream_constrained(
                    &mut state.target,
                    &mut sampler,
                    first_tok,
                    max_tokens,
                    state.draft_k_max,
                    Some(vocab),
                    grammar.as_mut(),
                    |tok| process_token(tok, vocab),
                )?;
            }
            (Some(Drafter::Dspark(ds)), true, true) => {
                let vocab = &state.vocab;
                let _ = ds.generate_greedy_stream_constrained(
                    &mut state.target,
                    first_tok,
                    max_tokens,
                    state.draft_k_max,
                    state.draft_p_stop,
                    Some(vocab),
                    grammar.as_mut(),
                    |tok| process_token(tok, vocab),
                )?;
            }
            (drafter_opt, _, _) => {
                let vocab = &state.vocab;
                if let Some(g) = grammar.as_mut() {
                    g.observe_token(vocab, first_tok);
                }
                let mut cur_tok = first_tok;
                if process_token(cur_tok, vocab)? {
                    for _ in 1..max_tokens {
                        let pos0 = state.target.pos();
                        let greedy_next = if let Some(dr) = drafter_opt.as_mut() {
                            let (gn, _) = state.target.forward_token_capture(cur_tok, true)?;
                            let _ = dr.inject_context(&state.target, pos0, 1, 1)?;
                            gn
                        } else {
                            let (gn, _) = state.target.forward_token(cur_tok, true)?;
                            gn
                        };
                        let next_tok = match grammar.as_mut() {
                            Some(g) if g.is_active() => {
                                let picked = if sampler.is_greedy() {
                                    if g.accepts_token(vocab, greedy_next) {
                                        greedy_next
                                    } else {
                                        g.select_valid_greedy(vocab, state.target.logits())
                                    }
                                } else {
                                    g.select_valid_sampled(vocab, state.target.logits(), &mut sampler)
                                };
                                g.observe_token(vocab, picked);
                                picked
                            }
                            Some(g) => {
                                let picked = if sampler.is_greedy() {
                                    greedy_next
                                } else {
                                    sampler.sample(state.target.logits())
                                };
                                g.observe_token(vocab, picked);
                                picked
                            }
                            None => {
                                if sampler.is_greedy() {
                                    greedy_next
                                } else {
                                    sampler.sample(state.target.logits())
                                }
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

        if !client_disconnected {
            for ev in parser.finish() {
                if !emit_event(
                    ev,
                    stream,
                    &mut anth_sse,
                    &mut reasoning_acc,
                    &mut content_acc,
                    &mut tool_calls_acc,
                    &mut finish_reason,
                    &mut matched_stop_seq,
                    &mut saw_stop_token,
                    &mut client_disconnected,
                )? {
                    break;
                }
            }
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
        if !client_disconnected && emitted_tokens.len() >= 16 && live_keys.len() >= 64 {
            state.prefix_cache.save_checkpoint(
                &live_keys,
                &mut state.target,
                state.drafter.as_ref(),
            );
        }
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

    println!(
        "  [{}] prompt={} (cached={}, imgs={}) gen={} | vis={:.1}ms prefill={:.1}ms decode={:.1}ms ({:.1} tok/s) finish={}{}",
        req.req_id,
        prompt_len,
        cached_tokens,
        encoded_images.len(),
        completion_tokens,
        vision_ms,
        prefill_ms,
        decode_ms,
        decode_tps,
        if client_disconnected { "cancelled" } else { finish_reason },
        if client_disconnected { " (client disconnected)" } else { "" },
    );

    if client_disconnected {
        return Ok(());
    }

    let timings = build_timings_json(prefill_ms, decode_ms, decode_tps, cached_tokens);
    match api_format {
        ApiFormat::OpenAi {
            created,
            include_usage,
        } => {
            let usage = build_usage_json(prompt_len, completion_tokens, cached_tokens);
            if req.is_stream {
                let final_chunk = build_sse_chunk(
                    &req.req_id,
                    created,
                    &req.model_name,
                    None,
                    None,
                    None,
                    None,
                    Some(finish_reason),
                    if include_usage { Some(usage) } else { None },
                    Some(timings),
                );
                if write_sse_data(stream, &final_chunk)? {
                    let _ = write_sse_raw(stream, b"data: [DONE]\n\n");
                }
                Ok(())
            } else {
                let resp = build_completion_json(
                    &req.req_id,
                    created,
                    &req.model_name,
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
        ApiFormat::Anthropic => {
            let anth_stop = match finish_reason {
                "tool_calls" => "tool_use",
                "length" => "max_tokens",
                _ if matched_stop_seq.is_some() => "stop_sequence",
                _ => "end_turn",
            };
            if req.is_stream {
                let _ = anth_sse.finish(
                    stream,
                    anth_stop,
                    matched_stop_seq.as_deref(),
                    completion_tokens,
                )?;
                Ok(())
            } else {
                let resp = build_anthropic_response_json(
                    &req.req_id,
                    &req.model_name,
                    &reasoning_acc,
                    &content_acc,
                    &tool_calls_acc,
                    anth_stop,
                    matched_stop_seq.as_deref(),
                    prompt_len,
                    completion_tokens,
                    cached_tokens,
                    timings,
                );
                write_json_response(stream, 200, "OK", &resp)
            }
        }
    }
}

fn is_stream_disconnected(stream: &TcpStream) -> bool {
    if stream.set_nonblocking(true).is_err() {
        return false;
    }
    let mut buf = [0u8; 1];
    let disconnected = match stream.peek(&mut buf) {
        Ok(0) => true,
        Ok(_) => false,
        Err(e) if e.kind() == ErrorKind::WouldBlock => false,
        Err(_) => true,
    };
    let _ = stream.set_nonblocking(false);
    disconnected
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

fn build_anthropic_usage_json(
    input_tokens: usize,
    output_tokens: usize,
    cached_tokens: usize,
) -> JsonValue {
    let mut usage = BTreeMap::new();
    usage.insert(
        "input_tokens".to_string(),
        JsonValue::Number(input_tokens as f64),
    );
    usage.insert(
        "output_tokens".to_string(),
        JsonValue::Number(output_tokens as f64),
    );
    usage.insert(
        "cache_read_input_tokens".to_string(),
        JsonValue::Number(cached_tokens as f64),
    );
    JsonValue::Object(usage)
}

fn build_anthropic_message_start(
    id: &str,
    model: &str,
    input_tokens: usize,
    cached_tokens: usize,
) -> JsonValue {
    let mut msg = BTreeMap::new();
    msg.insert("id".to_string(), JsonValue::String(id.to_string()));
    msg.insert("type".to_string(), JsonValue::String("message".to_string()));
    msg.insert("role".to_string(), JsonValue::String("assistant".to_string()));
    msg.insert("model".to_string(), JsonValue::String(model.to_string()));
    msg.insert("content".to_string(), JsonValue::Array(Vec::new()));
    msg.insert("stop_reason".to_string(), JsonValue::Null);
    msg.insert("stop_sequence".to_string(), JsonValue::Null);
    msg.insert(
        "usage".to_string(),
        build_anthropic_usage_json(input_tokens, 0, cached_tokens),
    );

    let mut ev = BTreeMap::new();
    ev.insert(
        "type".to_string(),
        JsonValue::String("message_start".to_string()),
    );
    ev.insert("message".to_string(), JsonValue::Object(msg));
    JsonValue::Object(ev)
}

#[allow(clippy::too_many_arguments)]
fn build_anthropic_response_json(
    id: &str,
    model: &str,
    reasoning: &str,
    content: &str,
    tool_calls: &[ParsedToolCall],
    stop_reason: &str,
    stop_sequence: Option<&str>,
    input_tokens: usize,
    output_tokens: usize,
    cached_tokens: usize,
    timings: JsonValue,
) -> JsonValue {
    let mut blocks: Vec<JsonValue> = Vec::new();
    if !reasoning.is_empty() {
        let mut blk = BTreeMap::new();
        blk.insert("type".to_string(), JsonValue::String("thinking".to_string()));
        blk.insert(
            "thinking".to_string(),
            JsonValue::String(reasoning.to_string()),
        );
        blocks.push(JsonValue::Object(blk));
    }
    if !content.is_empty() || (reasoning.is_empty() && tool_calls.is_empty()) {
        let mut blk = BTreeMap::new();
        blk.insert("type".to_string(), JsonValue::String("text".to_string()));
        blk.insert("text".to_string(), JsonValue::String(content.to_string()));
        blocks.push(JsonValue::Object(blk));
    }
    for tc in tool_calls {
        let input_val = JsonValue::parse(&tc.arguments)
            .ok()
            .filter(|v| matches!(v, JsonValue::Object(_)))
            .unwrap_or_else(|| JsonValue::Object(BTreeMap::new()));
        let mut blk = BTreeMap::new();
        blk.insert("type".to_string(), JsonValue::String("tool_use".to_string()));
        blk.insert("id".to_string(), JsonValue::String(format!("toolu_{}", tc.id)));
        blk.insert("name".to_string(), JsonValue::String(tc.name.clone()));
        blk.insert("input".to_string(), input_val);
        blocks.push(JsonValue::Object(blk));
    }

    let mut root = BTreeMap::new();
    root.insert("id".to_string(), JsonValue::String(id.to_string()));
    root.insert("type".to_string(), JsonValue::String("message".to_string()));
    root.insert("role".to_string(), JsonValue::String("assistant".to_string()));
    root.insert("model".to_string(), JsonValue::String(model.to_string()));
    root.insert("content".to_string(), JsonValue::Array(blocks));
    root.insert(
        "stop_reason".to_string(),
        JsonValue::String(stop_reason.to_string()),
    );
    root.insert(
        "stop_sequence".to_string(),
        match stop_sequence {
            Some(s) => JsonValue::String(s.to_string()),
            None => JsonValue::Null,
        },
    );
    root.insert(
        "usage".to_string(),
        build_anthropic_usage_json(input_tokens, output_tokens, cached_tokens),
    );
    root.insert("timings".to_string(), timings);
    JsonValue::Object(root)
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
        "Access-Control-Allow-Headers: Content-Type, Authorization, x-api-key, anthropic-version\r\n",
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

fn write_error_json(
    stream: &mut TcpStream,
    status: u16,
    reason: &str,
    msg: &str,
    is_anthropic: bool,
) -> Result<(), String> {
    let mut err_obj = BTreeMap::new();
    err_obj.insert("message".to_string(), JsonValue::String(msg.to_string()));
    err_obj.insert(
        "type".to_string(),
        JsonValue::String("invalid_request_error".to_string()),
    );
    let mut root = BTreeMap::new();
    if is_anthropic {
        root.insert("type".to_string(), JsonValue::String("error".to_string()));
    }
    root.insert("error".to_string(), JsonValue::Object(err_obj));
    write_json_response(stream, status, reason, &JsonValue::Object(root))
}

fn write_sse_raw(stream: &mut TcpStream, bytes: &[u8]) -> Result<bool, String> {
    match stream.write_all(bytes).and_then(|_| stream.flush()) {
        Ok(()) => Ok(true),
        Err(e)
            if matches!(
                e.kind(),
                ErrorKind::BrokenPipe
                    | ErrorKind::ConnectionReset
                    | ErrorKind::ConnectionAborted
                    | ErrorKind::UnexpectedEof
            ) =>
        {
            Ok(false)
        }
        Err(e) => Err(format!("failed to write SSE stream: {e}")),
    }
}

fn write_sse_headers(stream: &mut TcpStream) -> Result<bool, String> {
    let header = concat!(
        "HTTP/1.1 200 OK\r\n",
        "Content-Type: text/event-stream\r\n",
        "Cache-Control: no-cache\r\n",
        "Access-Control-Allow-Origin: *\r\n",
        "Connection: close\r\n\r\n"
    );
    write_sse_raw(stream, header.as_bytes())
}

fn write_sse_data(stream: &mut TcpStream, payload: &JsonValue) -> Result<bool, String> {
    let line = format!("data: {}\n\n", payload.to_json_string());
    write_sse_raw(stream, line.as_bytes())
}

fn write_named_sse(
    stream: &mut TcpStream,
    event_name: &str,
    payload: &JsonValue,
) -> Result<bool, String> {
    let chunk = format!("event: {event_name}\ndata: {}\n\n", payload.to_json_string());
    write_sse_raw(stream, chunk.as_bytes())
}

fn unix_ts() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}
