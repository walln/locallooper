use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use crate::json::JsonValue;
use crate::sampler::Sampler;
use crate::vocab::{
    Vocab, TOK_CONTENT_INVOKE_TOOL_JSON, TOK_CONTENT_MODEL_END_SAMPLING, TOK_CONTENT_TEXT,
    TOK_CONTENT_THINKING, TOK_ENDOFTEXT, TOK_END_MESSAGE, TOK_MESSAGE_MODEL,
};

const MAX_JSON_DEPTH: usize = 16;
const MAX_CONSECUTIVE_WS: u8 = 8;

#[derive(Debug, Clone)]
enum SchemaNode {
    Any,
    Null,
    Boolean,
    Integer,
    Number,
    String {
        enum_vals: Option<Vec<String>>,
    },
    Array {
        items: Option<Box<SchemaNode>>,
    },
    Object {
        properties: BTreeMap<String, SchemaNode>,
        required: Vec<String>,
        additional_properties: bool,
    },
    Union(Vec<SchemaNode>),
}

impl SchemaNode {
    fn from_json(val: &JsonValue) -> Self {
        let Some(obj) = val.as_obj().ok() else {
            return SchemaNode::Any;
        };

        if let Some(any_of) = obj
            .get("anyOf")
            .or_else(|| obj.get("oneOf"))
            .and_then(|v| v.as_arr().ok())
        {
            let alts: Vec<SchemaNode> = any_of.iter().map(Self::from_json).collect();
            if !alts.is_empty() {
                return SchemaNode::Union(alts);
            }
        }

        if let Some(enum_arr) = obj.get("enum").and_then(|v| v.as_arr().ok()) {
            let mut strs = Vec::new();
            let mut all_str = !enum_arr.is_empty();
            for item in enum_arr {
                if let Ok(s) = item.as_str() {
                    strs.push(s.to_string());
                } else {
                    all_str = false;
                }
            }
            if all_str {
                return SchemaNode::String {
                    enum_vals: Some(strs),
                };
            }
        }

        if let Some(type_val) = obj.get("type") {
            match type_val {
                JsonValue::String(s) => return Self::from_type_str(s, obj),
                JsonValue::Array(arr) => {
                    let mut alts = Vec::new();
                    for item in arr {
                        if let Ok(s) = item.as_str() {
                            alts.push(Self::from_type_str(s, obj));
                        }
                    }
                    if alts.len() == 1 {
                        return alts.pop().unwrap();
                    }
                    if !alts.is_empty() {
                        return SchemaNode::Union(alts);
                    }
                }
                _ => {}
            }
        }

        if obj.contains_key("properties") {
            return Self::from_type_str("object", obj);
        }
        if obj.contains_key("items") {
            return Self::from_type_str("array", obj);
        }
        SchemaNode::Any
    }

    fn from_type_str(t: &str, obj: &BTreeMap<String, JsonValue>) -> Self {
        match t {
            "null" => SchemaNode::Null,
            "boolean" => SchemaNode::Boolean,
            "integer" => SchemaNode::Integer,
            "number" => SchemaNode::Number,
            "string" => {
                let enum_vals = obj.get("enum").and_then(|v| v.as_arr().ok()).and_then(|arr| {
                    let strs: Vec<String> = arr
                        .iter()
                        .filter_map(|v| v.as_str().ok().map(ToString::to_string))
                        .collect();
                    if strs.is_empty() { None } else { Some(strs) }
                });
                SchemaNode::String { enum_vals }
            }
            "array" => {
                let items = obj.get("items").map(|v| Box::new(Self::from_json(v)));
                SchemaNode::Array { items }
            }
            "object" => {
                let mut properties = BTreeMap::new();
                if let Some(props) = obj.get("properties").and_then(|v| v.as_obj().ok()) {
                    for (k, v) in props {
                        properties.insert(k.clone(), Self::from_json(v));
                    }
                }
                let required: Vec<String> = obj
                    .get("required")
                    .and_then(|v| v.as_arr().ok())
                    .map(|arr| {
                        arr.iter()
                            .filter_map(|v| v.as_str().ok().map(ToString::to_string))
                            .collect()
                    })
                    .unwrap_or_default();
                let additional_properties = match obj.get("additionalProperties") {
                    Some(JsonValue::Bool(b)) => *b,
                    Some(JsonValue::Object(_)) => true,
                    _ => properties.is_empty(),
                };
                SchemaNode::Object {
                    properties,
                    required,
                    additional_properties,
                }
            }
            _ => SchemaNode::Any,
        }
    }

    fn resolve_for_byte(&self, first_byte: u8) -> Option<SchemaNode> {
        match self {
            SchemaNode::Any => Some(SchemaNode::Any),
            SchemaNode::Union(alts) => {
                for alt in alts {
                    if matches!(alt, SchemaNode::Number)
                        && matches!(first_byte, b'-' | b'0'..=b'9')
                    {
                        return Some(SchemaNode::Number);
                    }
                }
                for alt in alts {
                    if let Some(chosen) = alt.resolve_for_byte(first_byte) {
                        return Some(chosen);
                    }
                }
                None
            }
            SchemaNode::Object { .. } if first_byte == b'{' => Some(self.clone()),
            SchemaNode::Array { .. } if first_byte == b'[' => Some(self.clone()),
            SchemaNode::String { .. } if first_byte == b'"' => Some(self.clone()),
            SchemaNode::Boolean if matches!(first_byte, b't' | b'f') => Some(self.clone()),
            SchemaNode::Null if first_byte == b'n' => Some(self.clone()),
            SchemaNode::Number | SchemaNode::Integer
                if matches!(first_byte, b'-' | b'0'..=b'9') =>
            {
                Some(self.clone())
            }
            _ => None,
        }
    }
}

#[derive(Clone)]
struct ToolRegistry {
    names: Vec<String>,
    schemas: BTreeMap<String, SchemaNode>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ObjectStage {
    KeyOrEnd,
    Key,
    Colon,
    Value,
    CommaOrEnd,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ArrayStage {
    ElemOrEnd,
    Elem,
    CommaOrEnd,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum StringEsc {
    None,
    Backslash,
    Hex(u8),
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum NumberStage {
    AfterMinus,
    LeadingZero,
    IntDigits,
    AfterDot,
    FracDigits,
    AfterExp,
    AfterExpSign,
    ExpDigits,
}

impl NumberStage {
    fn can_finish(self) -> bool {
        matches!(
            self,
            NumberStage::LeadingZero
                | NumberStage::IntDigits
                | NumberStage::FracDigits
                | NumberStage::ExpDigits
        )
    }
}

#[derive(Clone)]
enum StringRole {
    FreeValue,
    EnumValue(Vec<String>),
    ToolNameValue,
    ObjectKey {
        allowed: Option<Vec<String>>,
    },
}

#[derive(Clone)]
enum Frame {
    Object {
        is_root: bool,
        properties: BTreeMap<String, SchemaNode>,
        required: Vec<String>,
        additional_properties: bool,
        seen_keys: BTreeSet<String>,
        cur_key: String,
        stage: ObjectStage,
    },
    Array {
        items: Option<Box<SchemaNode>>,
        stage: ArrayStage,
    },
    String {
        role: StringRole,
        esc: StringEsc,
        buf: String,
        hex_acc: u16,
    },
    Number {
        integer_only: bool,
        stage: NumberStage,
    },
    Literal {
        expected: &'static [u8],
        pos: usize,
    },
}

#[derive(Clone)]
struct JsonState {
    registry: Arc<ToolRegistry>,
    stack: Vec<Frame>,
    started: bool,
    done: bool,
    selected_tool: Option<String>,
    ws_run: u8,
}

impl JsonState {
    fn new(registry: Arc<ToolRegistry>, header_hint: Option<String>) -> Self {
        let selected_tool = header_hint.filter(|h| registry.schemas.contains_key(h));
        Self {
            registry,
            stack: Vec::with_capacity(8),
            started: false,
            done: false,
            selected_tool,
            ws_run: 0,
        }
    }

    fn is_complete(&self) -> bool {
        if self.done {
            return true;
        }
        false
    }

    fn root_schema(&self) -> SchemaNode {
        let mut props = BTreeMap::new();
        props.insert(
            "name".to_string(),
            SchemaNode::String {
                enum_vals: Some(self.registry.names.clone()),
            },
        );
        props.insert("args".to_string(), SchemaNode::Any);
        SchemaNode::Object {
            properties: props,
            required: vec!["name".to_string(), "args".to_string()],
            additional_properties: false,
        }
    }

    fn step_byte(&mut self, b: u8) -> bool {
        if self.done {
            if is_ws(b) && self.ws_run < MAX_CONSECUTIVE_WS {
                self.ws_run += 1;
                return true;
            }
            return false;
        }

        if let Some(Frame::Number { .. }) = self.stack.last() {
            if self.try_advance_number_byte(b) {
                self.ws_run = 0;
                return true;
            }
            if !self.finish_number() {
                return false;
            }
            return self.step_byte(b);
        }

        if let Some(Frame::String { .. }) = self.stack.last() {
            self.ws_run = 0;
            return self.advance_string_byte(b);
        }

        if let Some(Frame::Literal { .. }) = self.stack.last() {
            self.ws_run = 0;
            return self.advance_literal_byte(b);
        }

        if is_ws(b) {
            if self.ws_run >= MAX_CONSECUTIVE_WS {
                return false;
            }
            self.ws_run += 1;
            return true;
        }
        self.ws_run = 0;

        if !self.started {
            if b != b'{' {
                return false;
            }
            self.started = true;
            let root = self.root_schema();
            return self.open_value(root, true, b);
        }

        let Some(top) = self.stack.last_mut() else {
            return false;
        };
        match top {
            Frame::Object {
                required,
                seen_keys,
                properties,
                additional_properties,
                stage,
                ..
            } => match *stage {
                ObjectStage::KeyOrEnd => {
                    if b == b'}' {
                        if !required.iter().all(|req| seen_keys.contains(req)) {
                            return false;
                        }
                        self.stack.pop();
                        self.on_value_finished();
                        true
                    } else if b == b'"' {
                        let allowed = if *additional_properties {
                            None
                        } else {
                            let rem: Vec<String> = properties
                                .keys()
                                .filter(|k| !seen_keys.contains(*k))
                                .cloned()
                                .collect();
                            if rem.is_empty() {
                                return false;
                            }
                            Some(rem)
                        };
                        *stage = ObjectStage::Key;
                        self.stack.push(Frame::String {
                            role: StringRole::ObjectKey { allowed },
                            esc: StringEsc::None,
                            buf: String::new(),
                            hex_acc: 0,
                        });
                        true
                    } else {
                        false
                    }
                }
                ObjectStage::Colon => {
                    if b == b':' {
                        *stage = ObjectStage::Value;
                        true
                    } else {
                        false
                    }
                }
                ObjectStage::Value => {
                    let schema = self.current_object_value_schema();
                    self.open_value(schema, false, b)
                }
                ObjectStage::CommaOrEnd => {
                    if b == b',' {
                        let has_more = *additional_properties
                            || properties.keys().any(|k| !seen_keys.contains(k));
                        if !has_more {
                            return false;
                        }
                        *stage = ObjectStage::Key;
                        true
                    } else if b == b'}' {
                        if !required.iter().all(|req| seen_keys.contains(req)) {
                            return false;
                        }
                        self.stack.pop();
                        self.on_value_finished();
                        true
                    } else {
                        false
                    }
                }
                ObjectStage::Key => {
                    if b != b'"' {
                        return false;
                    }
                    let allowed = if *additional_properties {
                        None
                    } else {
                        let rem: Vec<String> = properties
                            .keys()
                            .filter(|k| !seen_keys.contains(*k))
                            .cloned()
                            .collect();
                        if rem.is_empty() {
                            return false;
                        }
                        Some(rem)
                    };
                    self.stack.push(Frame::String {
                        role: StringRole::ObjectKey { allowed },
                        esc: StringEsc::None,
                        buf: String::new(),
                        hex_acc: 0,
                    });
                    true
                }
            },
            Frame::Array { items, stage } => match *stage {
                ArrayStage::ElemOrEnd => {
                    if b == b']' {
                        self.stack.pop();
                        self.on_value_finished();
                        true
                    } else {
                        let elem_schema = items
                            .as_deref()
                            .cloned()
                            .unwrap_or(SchemaNode::Any);
                        *stage = ArrayStage::Elem;
                        self.open_value(elem_schema, false, b)
                    }
                }
                ArrayStage::Elem => {
                    let elem_schema = items
                        .as_deref()
                        .cloned()
                        .unwrap_or(SchemaNode::Any);
                    self.open_value(elem_schema, false, b)
                }
                ArrayStage::CommaOrEnd => {
                    if b == b',' {
                        *stage = ArrayStage::Elem;
                        true
                    } else if b == b']' {
                        self.stack.pop();
                        self.on_value_finished();
                        true
                    } else {
                        false
                    }
                }
            },
            _ => false,
        }
    }

    fn current_object_value_schema(&self) -> SchemaNode {
        let Some(Frame::Object {
            is_root,
            properties,
            cur_key,
            ..
        }) = self.stack.last()
        else {
            return SchemaNode::Any;
        };
        if *is_root && cur_key == "args" {
            if let Some(ref tool_name) = self.selected_tool {
                if let Some(schema) = self.registry.schemas.get(tool_name) {
                    return schema.clone();
                }
            }
            return SchemaNode::Object {
                properties: BTreeMap::new(),
                required: Vec::new(),
                additional_properties: true,
            };
        }
        properties
            .get(cur_key)
            .cloned()
            .unwrap_or(SchemaNode::Any)
    }

    fn is_root_name_value(&self) -> bool {
        matches!(
            self.stack.last(),
            Some(Frame::Object {
                is_root: true,
                cur_key,
                ..
            }) if cur_key == "name"
        )
    }

    fn open_value(&mut self, schema: SchemaNode, is_root: bool, b: u8) -> bool {
        if self.stack.len() >= MAX_JSON_DEPTH {
            return false;
        }
        let Some(resolved) = schema.resolve_for_byte(b) else {
            return false;
        };
        match b {
            b'{' => {
                let (properties, required, additional_properties) = match resolved {
                    SchemaNode::Object {
                        properties,
                        required,
                        additional_properties,
                    } => (properties, required, additional_properties),
                    _ => (BTreeMap::new(), Vec::new(), true),
                };
                self.stack.push(Frame::Object {
                    is_root,
                    properties,
                    required,
                    additional_properties,
                    seen_keys: BTreeSet::new(),
                    cur_key: String::new(),
                    stage: ObjectStage::KeyOrEnd,
                });
                true
            }
            b'[' => {
                let items = match resolved {
                    SchemaNode::Array { items } => items,
                    _ => None,
                };
                self.stack.push(Frame::Array {
                    items,
                    stage: ArrayStage::ElemOrEnd,
                });
                true
            }
            b'"' => {
                let role = if self.is_root_name_value() {
                    StringRole::ToolNameValue
                } else {
                    match resolved {
                        SchemaNode::String {
                            enum_vals: Some(vals),
                        } => StringRole::EnumValue(vals),
                        _ => StringRole::FreeValue,
                    }
                };
                self.stack.push(Frame::String {
                    role,
                    esc: StringEsc::None,
                    buf: String::new(),
                    hex_acc: 0,
                });
                true
            }
            b't' => {
                self.stack.push(Frame::Literal {
                    expected: b"true",
                    pos: 1,
                });
                true
            }
            b'f' => {
                self.stack.push(Frame::Literal {
                    expected: b"false",
                    pos: 1,
                });
                true
            }
            b'n' => {
                self.stack.push(Frame::Literal {
                    expected: b"null",
                    pos: 1,
                });
                true
            }
            b'-' => {
                self.stack.push(Frame::Number {
                    integer_only: matches!(resolved, SchemaNode::Integer),
                    stage: NumberStage::AfterMinus,
                });
                true
            }
            b'0' => {
                self.stack.push(Frame::Number {
                    integer_only: matches!(resolved, SchemaNode::Integer),
                    stage: NumberStage::LeadingZero,
                });
                true
            }
            b'1'..=b'9' => {
                self.stack.push(Frame::Number {
                    integer_only: matches!(resolved, SchemaNode::Integer),
                    stage: NumberStage::IntDigits,
                });
                true
            }
            _ => false,
        }
    }

    fn advance_literal_byte(&mut self, b: u8) -> bool {
        let finished = match self.stack.last_mut() {
            Some(Frame::Literal { expected, pos }) => {
                if *pos >= expected.len() || expected[*pos] != b {
                    return false;
                }
                *pos += 1;
                *pos == expected.len()
            }
            _ => return false,
        };
        if finished {
            self.stack.pop();
            self.on_value_finished();
        }
        true
    }

    fn try_advance_number_byte(&mut self, b: u8) -> bool {
        let Some(Frame::Number {
            integer_only,
            stage,
        }) = self.stack.last_mut()
        else {
            return false;
        };
        match (*stage, b) {
            (NumberStage::AfterMinus, b'0') => {
                *stage = NumberStage::LeadingZero;
                true
            }
            (NumberStage::AfterMinus, b'1'..=b'9') => {
                *stage = NumberStage::IntDigits;
                true
            }
            (NumberStage::IntDigits, b'0'..=b'9') => true,
            (NumberStage::LeadingZero | NumberStage::IntDigits, b'.') if !*integer_only => {
                *stage = NumberStage::AfterDot;
                true
            }
            (NumberStage::AfterDot | NumberStage::FracDigits, b'0'..=b'9') => {
                *stage = NumberStage::FracDigits;
                true
            }
            (
                NumberStage::LeadingZero | NumberStage::IntDigits | NumberStage::FracDigits,
                b'e' | b'E',
            ) if !*integer_only => {
                *stage = NumberStage::AfterExp;
                true
            }
            (NumberStage::AfterExp, b'+' | b'-') => {
                *stage = NumberStage::AfterExpSign;
                true
            }
            (NumberStage::AfterExp | NumberStage::AfterExpSign | NumberStage::ExpDigits, b'0'..=b'9') => {
                *stage = NumberStage::ExpDigits;
                true
            }
            _ => false,
        }
    }

    fn finish_number(&mut self) -> bool {
        let ok = matches!(
            self.stack.last(),
            Some(Frame::Number { stage, .. }) if stage.can_finish()
        );
        if !ok {
            return false;
        }
        self.stack.pop();
        self.on_value_finished();
        true
    }

    fn advance_string_byte(&mut self, b: u8) -> bool {
        let mut closed_str: Option<(StringRole, String)> = None;
        let names_ref = &self.registry.names;
        {
            let Some(Frame::String {
                role,
                esc,
                buf,
                hex_acc,
            }) = self.stack.last_mut()
            else {
                return false;
            };

            let constrained = matches!(
                role,
                StringRole::EnumValue(_)
                    | StringRole::ToolNameValue
                    | StringRole::ObjectKey { allowed: Some(_) }
            );

            match *esc {
                StringEsc::None => {
                    if b == b'"' {
                        let valid = match role {
                            StringRole::FreeValue => true,
                            StringRole::ToolNameValue => names_ref.iter().any(|n| n == buf),
                            StringRole::EnumValue(vals) => vals.iter().any(|v| v == buf),
                            StringRole::ObjectKey { allowed: None } => true,
                            StringRole::ObjectKey {
                                allowed: Some(keys),
                            } => keys.iter().any(|k| k == buf),
                        };
                        if !valid {
                            return false;
                        }
                        closed_str = Some((role.clone(), std::mem::take(buf)));
                    } else if b == b'\\' {
                        if constrained {
                            return false;
                        }
                        *esc = StringEsc::Backslash;
                    } else if b < 0x20 {
                        return false;
                    } else if constrained {
                        if !b.is_ascii() {
                            return false;
                        }
                        buf.push(b as char);
                        let prefix_ok = match role {
                            StringRole::ToolNameValue => {
                                names_ref.iter().any(|n| n.starts_with(buf.as_str()))
                            }
                            StringRole::EnumValue(vals) => {
                                vals.iter().any(|v| v.starts_with(buf.as_str()))
                            }
                            StringRole::ObjectKey {
                                allowed: Some(keys),
                            } => keys.iter().any(|k| k.starts_with(buf.as_str())),
                            _ => true,
                        };
                        if !prefix_ok {
                            return false;
                        }
                    } else if matches!(role, StringRole::ObjectKey { .. }) {
                        buf.push(b as char);
                    }
                }
                StringEsc::Backslash => match b {
                    b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => {
                        if matches!(role, StringRole::ObjectKey { .. }) {
                            buf.push(b as char);
                        }
                        *esc = StringEsc::None;
                    }
                    b'u' => {
                        *esc = StringEsc::Hex(0);
                        *hex_acc = 0;
                    }
                    _ => return false,
                },
                StringEsc::Hex(n) => {
                    let Some(dig) = hex_val(b) else {
                        return false;
                    };
                    *hex_acc = (*hex_acc << 4) | (dig as u16);
                    if n + 1 == 4 {
                        if matches!(role, StringRole::ObjectKey { .. }) {
                            if let Some(ch) = char::from_u32(*hex_acc as u32) {
                                buf.push(ch);
                            }
                        }
                        *esc = StringEsc::None;
                    } else {
                        *esc = StringEsc::Hex(n + 1);
                    }
                }
            }
        }

        if let Some((role, finished)) = closed_str {
            self.stack.pop();
            match role {
                StringRole::ObjectKey { .. } => {
                    if let Some(Frame::Object {
                        seen_keys,
                        cur_key,
                        stage,
                        ..
                    }) = self.stack.last_mut()
                    {
                        seen_keys.insert(finished.clone());
                        *cur_key = finished;
                        *stage = ObjectStage::Colon;
                    } else {
                        return false;
                    }
                }
                StringRole::ToolNameValue => {
                    self.selected_tool = Some(finished);
                    self.on_value_finished();
                }
                StringRole::FreeValue | StringRole::EnumValue(_) => {
                    self.on_value_finished();
                }
            }
        }
        true
    }

    fn on_value_finished(&mut self) {
        match self.stack.last_mut() {
            None => {
                self.done = true;
            }
            Some(Frame::Object { stage, .. }) => {
                *stage = ObjectStage::CommaOrEnd;
            }
            Some(Frame::Array { stage, .. }) => {
                *stage = ArrayStage::CommaOrEnd;
            }
            _ => {}
        }
    }
}

#[inline]
fn is_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\n' | b'\r' | b'\t')
}

#[inline]
fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(10 + (b - b'a')),
        b'A'..=b'F' => Some(10 + (b - b'A')),
        _ => None,
    }
}

/// Incremental JSON-Schema constraint tracker for Inkling-2 `<|content_invoke_tool_json|>` payloads.
pub struct ToolCallGrammar {
    registry: Arc<ToolRegistry>,
    in_header: bool,
    header_bytes: Vec<u8>,
    active: Option<JsonState>,
}

impl ToolCallGrammar {
    /// Build a tool-call JSON-Schema grammar from OpenAI or Anthropic `tools` definitions.
    pub fn from_tools(tools: &[JsonValue]) -> Option<Self> {
        let mut names = Vec::new();
        let mut schemas = BTreeMap::new();
        for tool in tools {
            let fn_obj = tool.get("function").unwrap_or(tool);
            let Some(name) = fn_obj.get("name").and_then(|v| v.as_str().ok()) else {
                continue;
            };
            if name.is_empty() {
                continue;
            }
            let param_val = fn_obj
                .get("parameters")
                .or_else(|| fn_obj.get("input_schema"));
            let schema = match param_val {
                Some(v) => match SchemaNode::from_json(v) {
                    SchemaNode::Any => SchemaNode::Object {
                        properties: BTreeMap::new(),
                        required: Vec::new(),
                        additional_properties: true,
                    },
                    other => other,
                },
                None => SchemaNode::Object {
                    properties: BTreeMap::new(),
                    required: Vec::new(),
                    additional_properties: true,
                },
            };
            if !schemas.contains_key(name) {
                names.push(name.to_string());
                schemas.insert(name.to_string(), schema);
            }
        }
        if names.is_empty() {
            return None;
        }
        Some(Self {
            registry: Arc::new(ToolRegistry { names, schemas }),
            in_header: true,
            header_bytes: Vec::new(),
            active: None,
        })
    }

    /// Return true when generation is currently inside a `<|content_invoke_tool_json|>` payload.
    pub fn is_active(&self) -> bool {
        self.active.is_some()
    }

    /// Check whether `token_id` is grammar-valid from the current state (always true outside tool JSON).
    pub fn accepts_token(&self, vocab: &Vocab, token_id: u32) -> bool {
        let Some(ref state) = self.active else {
            return true;
        };
        if token_id == TOK_END_MESSAGE {
            return state.is_complete();
        }
        if vocab.is_special(token_id) {
            return false;
        }
        let mut bytes = Vec::with_capacity(16);
        vocab.decode_token_bytes(token_id, true, &mut bytes);
        if bytes.is_empty() {
            return false;
        }
        let mut probe = state.clone();
        for &b in &bytes {
            if !probe.step_byte(b) {
                return false;
            }
        }
        true
    }

    /// Advance the grammar state after `token_id` has been committed to the output stream.
    pub fn observe_token(&mut self, vocab: &Vocab, token_id: u32) {
        match token_id {
            TOK_MESSAGE_MODEL => {
                self.in_header = true;
                self.header_bytes.clear();
                self.active = None;
            }
            TOK_CONTENT_THINKING | TOK_CONTENT_TEXT | TOK_CONTENT_MODEL_END_SAMPLING | TOK_ENDOFTEXT => {
                self.in_header = false;
                self.header_bytes.clear();
                self.active = None;
            }
            TOK_END_MESSAGE => {
                self.in_header = true;
                self.header_bytes.clear();
                self.active = None;
            }
            TOK_CONTENT_INVOKE_TOOL_JSON => {
                let hint = String::from_utf8_lossy(&self.header_bytes)
                    .trim()
                    .to_string();
                self.in_header = false;
                self.header_bytes.clear();
                let hint_opt = if hint.is_empty() { None } else { Some(hint) };
                self.active = Some(JsonState::new(self.registry.clone(), hint_opt));
            }
            _ => {
                if let Some(ref mut state) = self.active {
                    let mut bytes = Vec::with_capacity(16);
                    vocab.decode_token_bytes(token_id, true, &mut bytes);
                    for &b in &bytes {
                        if !state.step_byte(b) {
                            self.active = None;
                            break;
                        }
                    }
                } else if self.in_header && !vocab.is_special(token_id) {
                    vocab.decode_token_bytes(token_id, true, &mut self.header_bytes);
                }
            }
        }
    }

    /// Return the highest-logit token permitted by the active tool-call JSON-Schema grammar.
    pub fn select_valid_greedy(&self, vocab: &Vocab, logits: &[f32]) -> u32 {
        let mut top: Vec<(u32, f32)> = Vec::with_capacity(256);
        let mut min_top = f32::NEG_INFINITY;
        for (idx, &v) in logits.iter().enumerate() {
            if top.len() < 256 {
                top.push((idx as u32, v));
                if top.len() == 256 {
                    top.sort_by(|a, b| b.1.total_cmp(&a.1));
                    min_top = top.last().unwrap().1;
                }
            } else if v > min_top {
                top.pop();
                top.push((idx as u32, v));
                top.sort_by(|a, b| b.1.total_cmp(&a.1));
                min_top = top.last().unwrap().1;
            }
        }
        top.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        for &(id, _) in &top {
            if self.accepts_token(vocab, id) {
                return id;
            }
        }

        let mut best_id = TOK_END_MESSAGE;
        let mut best_val = f32::NEG_INFINITY;
        for (idx, &v) in logits.iter().enumerate() {
            let id = idx as u32;
            if v > best_val && self.accepts_token(vocab, id) {
                best_val = v;
                best_id = id;
            }
        }
        best_id
    }

    /// Sample a grammar-valid token from `logits` using `sampler`, masking out invalid tokens.
    pub fn select_valid_sampled(
        &self,
        vocab: &Vocab,
        logits: &[f32],
        sampler: &mut Sampler,
    ) -> u32 {
        if !self.is_active() {
            return sampler.sample(logits);
        }
        if sampler.is_greedy() {
            return self.select_valid_greedy(vocab, logits);
        }
        let mut max_l = f32::NEG_INFINITY;
        for &v in logits {
            if v > max_l {
                max_l = v;
            }
        }
        let cutoff = max_l - 20.0 * sampler.temperature().max(1.0e-5);
        let mut masked = vec![f32::NEG_INFINITY; logits.len()];
        let mut valid_count = 0usize;
        for (idx, &v) in logits.iter().enumerate() {
            if v >= cutoff && self.accepts_token(vocab, idx as u32) {
                masked[idx] = v;
                valid_count += 1;
            }
        }
        if valid_count > 0 {
            return sampler.sample(&masked);
        }
        self.select_valid_greedy(vocab, logits)
    }

    /// Run built-in self-tests verifying schema enforcement, syntax rejection, and end-of-tool gating.
    pub fn verify_self_test(vocab: &Vocab) -> Result<(), String> {
        let tools_json = JsonValue::parse(
            r#"[{"type":"function","function":{"name":"read_file","description":"Read file","parameters":{"type":"object","properties":{"path":{"type":"string"},"limit":{"type":"integer"},"mode":{"type":"string","enum":["full","head"]}},"required":["path"],"additionalProperties":false}}}]"#,
        )?;
        let tools = tools_json.as_arr()?;
        let mut grammar = Self::from_tools(tools).ok_or("failed to build ToolCallGrammar")?;

        let valid_seq = vocab.encode(
            "<|message_model|>read_file<|content_invoke_tool_json|>{\"name\":\"read_file\",\"args\":{\"path\":\"Cargo.toml\",\"limit\":42,\"mode\":\"head\"}}<|end_message|>",
            true,
        );
        for &tok in &valid_seq {
            if !grammar.accepts_token(vocab, tok) {
                return Err(format!(
                    "ToolCallGrammar rejected valid token {tok} ({:?})",
                    vocab.decode(&[tok], false)
                ));
            }
            grammar.observe_token(vocab, tok);
        }
        if grammar.is_active() {
            return Err("ToolCallGrammar stayed active after <|end_message|>".to_string());
        }

        let prefix = vocab.encode(
            "<|message_model|>read_file<|content_invoke_tool_json|>{\"name\":\"read_file\",\"args\":{",
            true,
        );
        for &tok in &prefix {
            grammar.observe_token(vocab, tok);
        }
        if !grammar.is_active() {
            return Err("ToolCallGrammar should be active inside args object".to_string());
        }
        let close_tok = vocab.encode("}", false)[0];
        if grammar.accepts_token(vocab, close_tok) {
            return Err("ToolCallGrammar allowed closing args without required key 'path'".to_string());
        }
        let bad_key_seq = vocab.encode("\"unknown\"", false);
        let mut probe_g = Self::from_tools(tools).ok_or("rebuild grammar")?;
        for &tok in &prefix {
            probe_g.observe_token(vocab, tok);
        }
        let mut bad_rejected = false;
        for &tok in &bad_key_seq {
            if !probe_g.accepts_token(vocab, tok) {
                bad_rejected = true;
                break;
            }
            probe_g.observe_token(vocab, tok);
        }
        if !bad_rejected {
            return Err("ToolCallGrammar allowed undeclared property 'unknown'".to_string());
        }
        if grammar.accepts_token(vocab, TOK_END_MESSAGE) {
            return Err("ToolCallGrammar allowed <|end_message|> before JSON completed".to_string());
        }

        let after_limit = vocab.encode("\"path\":\"a\",\"limit\":12", false);
        for &tok in &after_limit {
            if !grammar.accepts_token(vocab, tok) {
                return Err(format!("ToolCallGrammar rejected valid integer token {tok}"));
            }
            grammar.observe_token(vocab, tok);
        }
        let dot_tok = vocab.encode(".", false)[0];
        if grammar.accepts_token(vocab, dot_tok) {
            return Err("ToolCallGrammar allowed decimal point in integer property".to_string());
        }
        Ok(())
    }
}
