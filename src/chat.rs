use std::collections::BTreeMap;

use crate::json::{write_json_str, JsonValue};
use crate::vocab::{
    Vocab, TOK_CONTENT_INVOKE_TOOL_JSON, TOK_CONTENT_MODEL_END_SAMPLING, TOK_CONTENT_TEXT,
    TOK_CONTENT_THINKING, TOK_ENDOFTEXT, TOK_END_MESSAGE, TOK_MESSAGE_MODEL,
};

/// Parsed OpenAI-compatible tool call emitted by Inkling-2-Mini.
#[derive(Debug, Clone)]
pub struct ParsedToolCall {
    pub index: usize,
    pub id: String,
    pub name: String,
    pub arguments: String,
}

/// Incremental event emitted while streaming Inkling-2-Mini output tokens.
#[derive(Debug, Clone)]
pub enum StreamEvent {
    ReasoningDelta(String),
    ContentDelta(String),
    ToolCall(ParsedToolCall),
    Stop,
}

fn parse_reasoning_effort(val: Option<&JsonValue>) -> Result<f64, String> {
    match val {
        None | Some(JsonValue::Null) => Ok(0.9),
        Some(JsonValue::Number(v)) => {
            if *v < 0.0 || *v > 0.99 {
                return Err(format!("reasoning_effort {v} must be in [0.0, 0.99]"));
            }
            Ok(*v)
        }
        Some(JsonValue::String(s)) => match s.trim() {
            "none" => Ok(0.0),
            "minimal" => Ok(0.1),
            "low" => Ok(0.2),
            "medium" => Ok(0.7),
            "high" => Ok(0.9),
            "xhigh" | "max" => Ok(0.99),
            other => other
                .parse::<f64>()
                .map_err(|_| format!("unknown reasoning_effort: {other}"))
                .and_then(|v| {
                    if (0.0..=0.99).contains(&v) {
                        Ok(v)
                    } else {
                        Err(format!("reasoning_effort {v} must be in [0.0, 0.99]"))
                    }
                }),
        },
        _ => Err("invalid reasoning_effort type".to_string()),
    }
}

fn push_thinking_effort(out: &mut String, effort: f64) {
    out.push_str("<|message_system|><|content_text|>Thinking effort level: ");
    if effort == 0.0 {
        out.push('0');
    } else {
        out.push_str(&format!("{effort}"));
    }
    out.push_str("<|end_message|>");
}

fn find_tool_name_for_call_id(messages: &[JsonValue], call_id: &str) -> Option<String> {
    for prev in messages {
        if prev.get("role").and_then(|v| v.as_str().ok()) != Some("assistant") {
            continue;
        }
        let Some(tcs) = prev.get("tool_calls").and_then(|v| v.as_arr().ok()) else {
            continue;
        };
        for tc in tcs {
            if tc.get("id").and_then(|v| v.as_str().ok()) == Some(call_id) {
                if let Some(name) = tc
                    .get("function")
                    .and_then(|f| f.get("name"))
                    .and_then(|n| n.as_str().ok())
                {
                    return Some(name.to_string());
                }
            }
        }
    }
    None
}

/// Rendered prompt segment, interleaving text wire-format chunks and image references.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ChatSegment {
    Text(String),
    ImageUrl(String),
}

fn push_text_segment(segments: &mut Vec<ChatSegment>, text: &str) {
    if text.is_empty() {
        return;
    }
    if let Some(ChatSegment::Text(prev)) = segments.last_mut() {
        prev.push_str(text);
    } else {
        segments.push(ChatSegment::Text(text.to_string()));
    }
}

fn extract_image_url(part: &JsonValue) -> Result<String, String> {
    if let Some(iu) = part.get("image_url") {
        if let Ok(s) = iu.as_str() {
            if !s.trim().is_empty() {
                return Ok(s.to_string());
            }
        }
        if let Some(u) = iu.get("url").and_then(|v| v.as_str().ok()) {
            if !u.trim().is_empty() {
                return Ok(u.to_string());
            }
        }
    }
    for key in ["url", "image"] {
        if let Some(u) = part.get(key).and_then(|v| v.as_str().ok()) {
            if !u.trim().is_empty() {
                return Ok(u.to_string());
            }
        }
    }
    Err("image content part missing image_url.url".to_string())
}

/// Render OpenAI `messages`, optional `tools`, and `reasoning_effort` into text-only Inkling-2 wire format.
pub fn render_chat_prompt(
    messages: &[JsonValue],
    tools: Option<&[JsonValue]>,
    reasoning_effort: Option<&JsonValue>,
    add_generation_prompt: bool,
) -> Result<String, String> {
    let segments = render_chat_segments(messages, tools, reasoning_effort, add_generation_prompt)?;
    let mut out = String::new();
    for seg in segments {
        match seg {
            ChatSegment::Text(t) => out.push_str(&t),
            ChatSegment::ImageUrl(_) => {
                return Err("vision input is not supported in text-only render_chat_prompt".to_string());
            }
        }
    }
    Ok(out)
}

/// Render OpenAI `messages` (including `image_url` parts), optional `tools`, and `reasoning_effort` into segments.
pub fn render_chat_segments(
    messages: &[JsonValue],
    tools: Option<&[JsonValue]>,
    reasoning_effort: Option<&JsonValue>,
    add_generation_prompt: bool,
) -> Result<Vec<ChatSegment>, String> {
    let effort = parse_reasoning_effort(reasoning_effort)?;
    let mut segments: Vec<ChatSegment> = Vec::new();
    let mut out = String::new();

    if let Some(tool_list) = tools {
        if !tool_list.is_empty() {
            let mut specs = Vec::with_capacity(tool_list.len());
            for tool in tool_list {
                let fn_obj = tool.get("function").unwrap_or(tool);
                let name = fn_obj
                    .get("name")
                    .and_then(|v| v.as_str().ok())
                    .ok_or_else(|| "tool definition missing function.name".to_string())?;
                let description = fn_obj
                    .get("description")
                    .and_then(|v| v.as_str().ok())
                    .unwrap_or("");
                let parameters = fn_obj
                    .get("parameters")
                    .or_else(|| fn_obj.get("input_schema"))
                    .cloned()
                    .unwrap_or_else(|| JsonValue::Object(BTreeMap::new()));
                let tool_type = tool
                    .get("type")
                    .and_then(|v| v.as_str().ok())
                    .unwrap_or("function");
                let mut spec = BTreeMap::new();
                spec.insert("description".to_string(), JsonValue::String(description.to_string()));
                spec.insert("name".to_string(), JsonValue::String(name.to_string()));
                spec.insert("parameters".to_string(), parameters);
                spec.insert("type".to_string(), JsonValue::String(tool_type.to_string()));
                specs.push(JsonValue::Object(spec));
            }
            out.push_str("<|message_system|>tool_declare<|content_xml|>");
            out.push_str(&JsonValue::Array(specs).to_json_string());
            out.push_str("<|end_message|>");
        }
    }

    let mut effort_emitted = false;
    for msg in messages {
        let role = msg
            .get("role")
            .and_then(|v| v.as_str().ok())
            .ok_or_else(|| "message missing role".to_string())?;
        let role_tok = match role {
            "user" => "<|message_user|>",
            "assistant" => "<|message_model|>",
            "system" | "developer" => "<|message_system|>",
            "tool" => "<|message_tool|>",
            other => return Err(format!("unknown message role: {other}")),
        };
        let is_system = matches!(role, "system" | "developer");
        if !effort_emitted && !is_system {
            push_thinking_effort(&mut out, effort);
            effort_emitted = true;
        }

        let mut header = String::from(role_tok);
        if role == "tool" {
            if let Some(name) = msg.get("name").and_then(|v| v.as_str().ok()) {
                if !name.is_empty() {
                    header.push_str(name);
                }
            } else if let Some(cid) = msg.get("tool_call_id").and_then(|v| v.as_str().ok()) {
                if let Some(found) = find_tool_name_for_call_id(messages, cid) {
                    header.push_str(&found);
                }
            }
        } else if role == "assistant" {
            if let Some(name) = msg.get("name").and_then(|v| v.as_str().ok()) {
                if !name.is_empty() {
                    header.push_str(name);
                }
            }
        }

        let reasoning = msg
            .get("reasoning_content")
            .and_then(|v| v.as_str().ok())
            .unwrap_or("");
        if role == "assistant" && !reasoning.is_empty() {
            out.push_str(&header);
            out.push_str("<|content_thinking|>");
            out.push_str(reasoning);
            out.push_str("<|end_message|>");
        }

        let tool_calls = msg.get("tool_calls").and_then(|v| v.as_arr().ok());
        let has_tool_calls = tool_calls.map(|a| !a.is_empty()).unwrap_or(false);
        let has_reasoning = !reasoning.is_empty();

        match msg.get("content") {
            Some(JsonValue::String(text)) => {
                if !text.is_empty() || !(role == "assistant" && (has_tool_calls || has_reasoning)) {
                    out.push_str(&header);
                    out.push_str("<|content_text|>");
                    out.push_str(text);
                    out.push_str("<|end_message|>");
                }
            }
            Some(JsonValue::Array(parts)) => {
                for part in parts {
                    match part {
                        JsonValue::String(s) => {
                            out.push_str(&header);
                            out.push_str("<|content_text|>");
                            out.push_str(s);
                            out.push_str("<|end_message|>");
                        }
                        JsonValue::Object(_) => {
                            let ptype = part
                                .get("type")
                                .and_then(|v| v.as_str().ok())
                                .unwrap_or("text");
                            match ptype {
                                "text" | "input_text" => {
                                    let t = part
                                        .get("text")
                                        .and_then(|v| v.as_str().ok())
                                        .unwrap_or("");
                                    out.push_str(&header);
                                    out.push_str("<|content_text|>");
                                    out.push_str(t);
                                    out.push_str("<|end_message|>");
                                }
                                "image" | "input_image" | "image_url" => {
                                    if role != "user" && role != "tool" {
                                        return Err(
                                            "image content is only supported for user and tool messages".to_string(),
                                        );
                                    }
                                    let url = extract_image_url(part)?;
                                    out.push_str(&header);
                                    out.push_str("<|content_image|>");
                                    push_text_segment(&mut segments, &out);
                                    out.clear();
                                    segments.push(ChatSegment::ImageUrl(url));
                                    out.push_str("<|end_message|>");
                                }
                                other => {
                                    return Err(format!("unsupported content part type: {other}"));
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
            _ => {
                if !(role == "assistant" && (has_tool_calls || has_reasoning)) {
                    out.push_str(&header);
                    out.push_str("<|content_text|><|end_message|>");
                }
            }
        }

        if role == "assistant" {
            if let Some(tcs) = tool_calls {
                for tc in tcs {
                    let fn_obj = tc
                        .get("function")
                        .ok_or_else(|| "tool_call missing function".to_string())?;
                    let fn_name = fn_obj
                        .get("name")
                        .and_then(|v| v.as_str().ok())
                        .ok_or_else(|| "tool_call function missing name".to_string())?;
                    let args_val = match fn_obj.get("arguments") {
                        None | Some(JsonValue::Null) => JsonValue::Object(BTreeMap::new()),
                        Some(JsonValue::String(s)) => {
                            if s.trim().is_empty() {
                                JsonValue::Object(BTreeMap::new())
                            } else {
                                JsonValue::parse(s)?
                            }
                        }
                        Some(other) => other.clone(),
                    };
                    if !matches!(args_val, JsonValue::Object(_)) {
                        return Err("tool_call arguments must decode to a JSON object".to_string());
                    }
                    out.push_str("<|message_model|>");
                    out.push_str(fn_name);
                    out.push_str("<|content_invoke_tool_json|>{\"name\":");
                    write_json_str(fn_name, &mut out);
                    out.push_str(",\"args\":");
                    out.push_str(&args_val.to_json_string());
                    out.push_str("}<|end_message|>");
                }
            }
            out.push_str("<|content_model_end_sampling|>");
        }
    }

    if !effort_emitted {
        push_thinking_effort(&mut out, effort);
    }
    if add_generation_prompt {
        out.push_str("<|message_model|>");
    }
    push_text_segment(&mut segments, &out);
    Ok(segments)
}

fn anthropic_image_part_to_openai(part: &JsonValue) -> Result<JsonValue, String> {
    let source = part
        .get("source")
        .ok_or_else(|| "Anthropic image block missing source".to_string())?;
    let stype = source
        .get("type")
        .and_then(|v| v.as_str().ok())
        .unwrap_or("");
    let url = match stype {
        "base64" => {
            let media = source
                .get("media_type")
                .and_then(|v| v.as_str().ok())
                .unwrap_or("image/png");
            let data = source
                .get("data")
                .and_then(|v| v.as_str().ok())
                .ok_or_else(|| "Anthropic base64 image source missing data".to_string())?;
            format!("data:{media};base64,{data}")
        }
        "url" => source
            .get("url")
            .and_then(|v| v.as_str().ok())
            .ok_or_else(|| "Anthropic url image source missing url".to_string())?
            .to_string(),
        other => return Err(format!("unsupported Anthropic image source type: {other}")),
    };
    let mut iu = BTreeMap::new();
    iu.insert("url".to_string(), JsonValue::String(url));
    let mut obj = BTreeMap::new();
    obj.insert("type".to_string(), JsonValue::String("image_url".to_string()));
    obj.insert("image_url".to_string(), JsonValue::Object(iu));
    Ok(JsonValue::Object(obj))
}

fn anthropic_thinking_to_effort(thinking: Option<&JsonValue>) -> Result<JsonValue, String> {
    let Some(val) = thinking else {
        return Ok(JsonValue::String("none".to_string()));
    };
    if matches!(val, JsonValue::Null) {
        return Ok(JsonValue::String("none".to_string()));
    }
    let ttype = val
        .get("type")
        .and_then(|v| v.as_str().ok())
        .unwrap_or("disabled");
    match ttype {
        "disabled" => Ok(JsonValue::String("none".to_string())),
        "enabled" | "adaptive" => {
            let budget = val
                .get("budget_tokens")
                .and_then(|v| v.as_f64().ok())
                .unwrap_or(4096.0);
            let effort = if budget <= 1024.0 {
                0.2
            } else if budget <= 4096.0 {
                0.7
            } else {
                0.9
            };
            Ok(JsonValue::Number(effort))
        }
        other => Err(format!("unsupported Anthropic thinking.type: {other}")),
    }
}

/// Render an Anthropic `/v1/messages` request into Inkling-2 prompt segments via the shared chat template.
pub fn render_anthropic_segments(
    system: Option<&JsonValue>,
    messages: &[JsonValue],
    tools: Option<&[JsonValue]>,
    thinking: Option<&JsonValue>,
) -> Result<Vec<ChatSegment>, String> {
    let mut oai_messages: Vec<JsonValue> = Vec::with_capacity(messages.len() + 2);

    match system {
        Some(JsonValue::String(s)) if !s.is_empty() => {
            let mut sys_msg = BTreeMap::new();
            sys_msg.insert("role".to_string(), JsonValue::String("system".to_string()));
            sys_msg.insert("content".to_string(), JsonValue::String(s.clone()));
            oai_messages.push(JsonValue::Object(sys_msg));
        }
        Some(JsonValue::Array(blocks)) => {
            let mut sys_text = String::new();
            for blk in blocks {
                if let Some(t) = blk.get("text").and_then(|v| v.as_str().ok()) {
                    if !sys_text.is_empty() {
                        sys_text.push('\n');
                    }
                    sys_text.push_str(t);
                }
            }
            if !sys_text.is_empty() {
                let mut sys_msg = BTreeMap::new();
                sys_msg.insert("role".to_string(), JsonValue::String("system".to_string()));
                sys_msg.insert("content".to_string(), JsonValue::String(sys_text));
                oai_messages.push(JsonValue::Object(sys_msg));
            }
        }
        _ => {}
    }

    for msg in messages {
        let role = msg
            .get("role")
            .and_then(|v| v.as_str().ok())
            .ok_or_else(|| "Anthropic message missing role".to_string())?;
        if role != "user" && role != "assistant" {
            return Err(format!("invalid Anthropic message role: {role}"));
        }
        match msg.get("content") {
            Some(JsonValue::String(text)) => {
                let mut m = BTreeMap::new();
                m.insert("role".to_string(), JsonValue::String(role.to_string()));
                m.insert("content".to_string(), JsonValue::String(text.clone()));
                oai_messages.push(JsonValue::Object(m));
            }
            Some(JsonValue::Array(blocks)) => {
                if role == "user" {
                    let mut tool_msgs: Vec<JsonValue> = Vec::new();
                    let mut user_parts: Vec<JsonValue> = Vec::new();
                    for blk in blocks {
                        let btype = blk
                            .get("type")
                            .and_then(|v| v.as_str().ok())
                            .unwrap_or("text");
                        match btype {
                            "text" => {
                                let t = blk
                                    .get("text")
                                    .and_then(|v| v.as_str().ok())
                                    .unwrap_or("");
                                let mut p = BTreeMap::new();
                                p.insert("type".to_string(), JsonValue::String("text".to_string()));
                                p.insert("text".to_string(), JsonValue::String(t.to_string()));
                                user_parts.push(JsonValue::Object(p));
                            }
                            "image" => {
                                user_parts.push(anthropic_image_part_to_openai(blk)?);
                            }
                            "tool_result" => {
                                let cid = blk
                                    .get("tool_use_id")
                                    .and_then(|v| v.as_str().ok())
                                    .unwrap_or("");
                                let mut tm = BTreeMap::new();
                                tm.insert("role".to_string(), JsonValue::String("tool".to_string()));
                                tm.insert(
                                    "tool_call_id".to_string(),
                                    JsonValue::String(cid.to_string()),
                                );
                                match blk.get("content") {
                                    Some(JsonValue::String(s)) => {
                                        tm.insert("content".to_string(), JsonValue::String(s.clone()));
                                    }
                                    Some(JsonValue::Array(parts)) => {
                                        let mut tparts = Vec::new();
                                        for tp in parts {
                                            let tt = tp
                                                .get("type")
                                                .and_then(|v| v.as_str().ok())
                                                .unwrap_or("text");
                                            if tt == "image" {
                                                tparts.push(anthropic_image_part_to_openai(tp)?);
                                            } else {
                                                let txt = tp
                                                    .get("text")
                                                    .and_then(|v| v.as_str().ok())
                                                    .unwrap_or("");
                                                let mut p = BTreeMap::new();
                                                p.insert(
                                                    "type".to_string(),
                                                    JsonValue::String("text".to_string()),
                                                );
                                                p.insert(
                                                    "text".to_string(),
                                                    JsonValue::String(txt.to_string()),
                                                );
                                                tparts.push(JsonValue::Object(p));
                                            }
                                        }
                                        tm.insert("content".to_string(), JsonValue::Array(tparts));
                                    }
                                    _ => {
                                        tm.insert(
                                            "content".to_string(),
                                            JsonValue::String(String::new()),
                                        );
                                    }
                                }
                                tool_msgs.push(JsonValue::Object(tm));
                            }
                            other => {
                                return Err(format!("unsupported Anthropic user block type: {other}"));
                            }
                        }
                    }
                    oai_messages.extend(tool_msgs);
                    if !user_parts.is_empty() {
                        let mut um = BTreeMap::new();
                        um.insert("role".to_string(), JsonValue::String("user".to_string()));
                        um.insert("content".to_string(), JsonValue::Array(user_parts));
                        oai_messages.push(JsonValue::Object(um));
                    }
                } else {
                    let mut reasoning = String::new();
                    let mut text = String::new();
                    let mut tool_calls: Vec<JsonValue> = Vec::new();
                    for blk in blocks {
                        let btype = blk
                            .get("type")
                            .and_then(|v| v.as_str().ok())
                            .unwrap_or("text");
                        match btype {
                            "thinking" => {
                                if let Some(t) = blk.get("thinking").and_then(|v| v.as_str().ok()) {
                                    reasoning.push_str(t);
                                }
                            }
                            "text" => {
                                if let Some(t) = blk.get("text").and_then(|v| v.as_str().ok()) {
                                    text.push_str(t);
                                }
                            }
                            "tool_use" => {
                                let id = blk
                                    .get("id")
                                    .and_then(|v| v.as_str().ok())
                                    .unwrap_or("");
                                let name = blk
                                    .get("name")
                                    .and_then(|v| v.as_str().ok())
                                    .ok_or_else(|| "Anthropic tool_use missing name".to_string())?;
                                let input = blk
                                    .get("input")
                                    .cloned()
                                    .unwrap_or_else(|| JsonValue::Object(BTreeMap::new()));
                                let mut fn_obj = BTreeMap::new();
                                fn_obj.insert("name".to_string(), JsonValue::String(name.to_string()));
                                fn_obj.insert("arguments".to_string(), input);
                                let mut tc = BTreeMap::new();
                                tc.insert("id".to_string(), JsonValue::String(id.to_string()));
                                tc.insert("type".to_string(), JsonValue::String("function".to_string()));
                                tc.insert("function".to_string(), JsonValue::Object(fn_obj));
                                tool_calls.push(JsonValue::Object(tc));
                            }
                            _ => {}
                        }
                    }
                    let mut am = BTreeMap::new();
                    am.insert("role".to_string(), JsonValue::String("assistant".to_string()));
                    am.insert("content".to_string(), JsonValue::String(text));
                    if !reasoning.is_empty() {
                        am.insert("reasoning_content".to_string(), JsonValue::String(reasoning));
                    }
                    if !tool_calls.is_empty() {
                        am.insert("tool_calls".to_string(), JsonValue::Array(tool_calls));
                    }
                    oai_messages.push(JsonValue::Object(am));
                }
            }
            _ => {
                let mut m = BTreeMap::new();
                m.insert("role".to_string(), JsonValue::String(role.to_string()));
                m.insert("content".to_string(), JsonValue::String(String::new()));
                oai_messages.push(JsonValue::Object(m));
            }
        }
    }

    let effort_val = anthropic_thinking_to_effort(thinking)?;
    render_chat_segments(&oai_messages, tools, Some(&effort_val), true)
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum ParserMode {
    Header,
    Thinking,
    Text,
    ToolJson { header_name: String },
}

/// Stateful token-by-token parser separating Inkling-2 reasoning, text, and JSON tool calls.
pub struct InklingStreamParser {
    mode: ParserMode,
    pending_bytes: Vec<u8>,
    header_bytes: Vec<u8>,
    tool_bytes: Vec<u8>,
    next_tool_index: usize,
    call_id_prefix: String,
}

impl InklingStreamParser {
    /// Create a fresh stream parser with a unique prefix for generated tool-call IDs.
    pub fn new(call_id_prefix: String) -> Self {
        Self {
            mode: ParserMode::Header,
            pending_bytes: Vec::new(),
            header_bytes: Vec::new(),
            tool_bytes: Vec::new(),
            next_tool_index: 0,
            call_id_prefix,
        }
    }

    /// Consume one generated token ID and return any emitted stream events.
    pub fn push_token(&mut self, vocab: &Vocab, token_id: u32) -> Vec<StreamEvent> {
        let mut events = Vec::new();
        match token_id {
            TOK_CONTENT_MODEL_END_SAMPLING | TOK_ENDOFTEXT => {
                self.flush_current(&mut events);
                events.push(StreamEvent::Stop);
                return events;
            }
            TOK_MESSAGE_MODEL => {
                self.flush_current(&mut events);
                self.header_bytes.clear();
                self.mode = ParserMode::Header;
                return events;
            }
            TOK_END_MESSAGE => {
                self.flush_current(&mut events);
                self.header_bytes.clear();
                self.mode = ParserMode::Header;
                return events;
            }
            TOK_CONTENT_THINKING => {
                self.flush_current(&mut events);
                self.header_bytes.clear();
                self.mode = ParserMode::Thinking;
                return events;
            }
            TOK_CONTENT_TEXT => {
                self.flush_current(&mut events);
                self.header_bytes.clear();
                self.mode = ParserMode::Text;
                return events;
            }
            TOK_CONTENT_INVOKE_TOOL_JSON => {
                let header_name = String::from_utf8_lossy(&self.header_bytes)
                    .trim()
                    .to_string();
                self.header_bytes.clear();
                self.tool_bytes.clear();
                self.mode = ParserMode::ToolJson { header_name };
                return events;
            }
            id if vocab.is_special(id) => {
                return events;
            }
            _ => {}
        }

        match self.mode {
            ParserMode::Header => {
                vocab.decode_token_bytes(token_id, true, &mut self.header_bytes);
            }
            ParserMode::Thinking => {
                vocab.decode_token_bytes(token_id, true, &mut self.pending_bytes);
                let delta = drain_valid_utf8(&mut self.pending_bytes);
                if !delta.is_empty() {
                    events.push(StreamEvent::ReasoningDelta(delta));
                }
            }
            ParserMode::Text => {
                vocab.decode_token_bytes(token_id, true, &mut self.pending_bytes);
                let delta = drain_valid_utf8(&mut self.pending_bytes);
                if !delta.is_empty() {
                    events.push(StreamEvent::ContentDelta(delta));
                }
            }
            ParserMode::ToolJson { .. } => {
                vocab.decode_token_bytes(token_id, true, &mut self.tool_bytes);
            }
        }
        events
    }

    /// Flush any buffered trailing UTF-8 bytes or partial tool call at end-of-generation.
    pub fn finish(&mut self) -> Vec<StreamEvent> {
        let mut events = Vec::new();
        self.flush_current(&mut events);
        events
    }

    fn flush_current(&mut self, events: &mut Vec<StreamEvent>) {
        match &self.mode {
            ParserMode::Thinking => {
                if !self.pending_bytes.is_empty() {
                    let s = String::from_utf8_lossy(&self.pending_bytes).into_owned();
                    self.pending_bytes.clear();
                    if !s.is_empty() {
                        events.push(StreamEvent::ReasoningDelta(s));
                    }
                }
            }
            ParserMode::Text => {
                if !self.pending_bytes.is_empty() {
                    let s = String::from_utf8_lossy(&self.pending_bytes).into_owned();
                    self.pending_bytes.clear();
                    if !s.is_empty() {
                        events.push(StreamEvent::ContentDelta(s));
                    }
                }
            }
            ParserMode::ToolJson { header_name } => {
                if !self.tool_bytes.is_empty() {
                    let raw = String::from_utf8_lossy(&self.tool_bytes).trim().to_string();
                    self.tool_bytes.clear();
                    let (name, arguments) = parse_tool_payload(&raw, header_name);
                    let idx = self.next_tool_index;
                    self.next_tool_index += 1;
                    events.push(StreamEvent::ToolCall(ParsedToolCall {
                        index: idx,
                        id: format!("call_{}_{}", self.call_id_prefix, idx),
                        name,
                        arguments,
                    }));
                }
            }
            ParserMode::Header => {}
        }
    }
}

fn parse_tool_payload(raw: &str, fallback_name: &str) -> (String, String) {
    if let Ok(val) = JsonValue::parse(raw) {
        let name = val
            .get("name")
            .and_then(|v| v.as_str().ok())
            .filter(|s| !s.is_empty())
            .unwrap_or(fallback_name)
            .to_string();
        let args = val
            .get("args")
            .or_else(|| val.get("arguments"))
            .map(|v| match v {
                JsonValue::String(s) => s.clone(),
                other => other.to_json_string(),
            })
            .unwrap_or_else(|| "{}".to_string());
        return (name, args);
    }
    (fallback_name.to_string(), raw.to_string())
}

fn drain_valid_utf8(buf: &mut Vec<u8>) -> String {
    if buf.is_empty() {
        return String::new();
    }
    match std::str::from_utf8(buf) {
        Ok(valid) => {
            let out = valid.to_string();
            buf.clear();
            out
        }
        Err(err) => {
            let valid_up_to = err.valid_up_to();
            if err.error_len().is_none() {
                if valid_up_to == 0 {
                    return String::new();
                }
                let out = std::str::from_utf8(&buf[..valid_up_to])
                    .unwrap()
                    .to_string();
                buf.drain(..valid_up_to);
                out
            } else {
                let s = String::from_utf8_lossy(buf).into_owned();
                buf.clear();
                s
            }
        }
    }
}
