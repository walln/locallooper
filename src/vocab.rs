use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};
use std::path::Path;

use crate::gguf::GgufFile;

/// Special token IDs for the Inkling-2-Mini chat and tool-calling wire format.
pub const TOK_ENDOFTEXT: u32 = 199_999;
pub const TOK_MESSAGE_USER: u32 = 200_000;
pub const TOK_MESSAGE_MODEL: u32 = 200_001;
pub const TOK_CONTENT_TEXT: u32 = 200_004;
pub const TOK_CONTENT_MODEL_END_SAMPLING: u32 = 200_006;
pub const TOK_CONTENT_THINKING: u32 = 200_008;
pub const TOK_END_MESSAGE: u32 = 200_010;
pub const TOK_CONTENT_INVOKE_TOOL_JSON: u32 = 200_049;

const FIRST_SPECIAL_TOKEN_ID: u32 = 199_998;

/// Full GPT-4o / Inkling-2 byte-level BPE tokenizer (encoder + decoder) backed by GGUF tables.
pub struct Vocab {
    tokens: Vec<String>,
    token_to_id: HashMap<String, u32>,
    merges: HashMap<(String, String), usize>,
    special_tokens: Vec<(String, u32)>,
    byte_to_unicode: [char; 256],
    unicode_to_byte: HashMap<char, u8>,
}

#[derive(Clone, Eq, PartialEq)]
struct MergeCandidate {
    rank: usize,
    left: usize,
    right: usize,
    left_len: usize,
    right_len: usize,
}

impl Ord for MergeCandidate {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .rank
            .cmp(&self.rank)
            .then_with(|| other.left.cmp(&self.left))
    }
}

impl PartialOrd for MergeCandidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

struct Symbol {
    start: usize,
    len: usize,
    prev: i32,
    next: i32,
}

impl Vocab {
    /// Load vocabulary tokens and BPE merge ranks from an open `GgufFile`.
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self, String> {
        let tokens = gguf.load_string_array("tokenizer.ggml.tokens")?;
        let raw_merges = gguf.load_string_array("tokenizer.ggml.merges")?;

        let mut token_to_id = HashMap::with_capacity(tokens.len());
        let mut special_tokens = Vec::new();
        for (idx, tok) in tokens.iter().enumerate() {
            let id = idx as u32;
            token_to_id.entry(tok.clone()).or_insert(id);
            if id >= FIRST_SPECIAL_TOKEN_ID && !tok.is_empty() {
                special_tokens.push((tok.clone(), id));
            }
        }
        special_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.1.cmp(&b.1)));

        let mut merges = HashMap::with_capacity(raw_merges.len());
        for (rank, line) in raw_merges.into_iter().enumerate() {
            if let Some((a, b)) = line.split_once(' ') {
                merges.insert((a.to_string(), b.to_string()), rank);
            }
        }

        let (byte_to_unicode, unicode_to_byte) = build_gpt2_byte_tables();
        Ok(Self {
            tokens,
            token_to_id,
            merges,
            special_tokens,
            byte_to_unicode,
            unicode_to_byte,
        })
    }

    /// Open a GGUF file temporarily, load its vocabulary tables, and immediately drop the mmap.
    pub fn from_gguf_path(path: &Path) -> Result<Self, String> {
        let gguf = GgufFile::open(path)?;
        Self::from_gguf(&gguf)
    }

    /// Return the raw stored token string for `token_id`.
    pub fn raw_token(&self, token_id: u32) -> &str {
        self.tokens
            .get(token_id as usize)
            .map(String::as_str)
            .unwrap_or("")
    }

    /// Return true when `token_id` is a control or special token.
    pub fn is_special(&self, token_id: u32) -> bool {
        token_id >= FIRST_SPECIAL_TOKEN_ID
    }

    /// Encode UTF-8 text into Inkling-2 token IDs, optionally recognizing literal special tokens.
    pub fn encode(&self, text: &str, parse_special: bool) -> Vec<u32> {
        if text.is_empty() {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(text.len() / 3 + 8);
        if !parse_special {
            self.encode_normal_segment(text, &mut out);
            return out;
        }
        let mut rest = text;
        while !rest.is_empty() {
            let mut best: Option<(usize, usize, u32)> = None;
            for (pat, id) in &self.special_tokens {
                if let Some(pos) = rest.find(pat.as_str()) {
                    let take = match best {
                        None => true,
                        Some((best_pos, best_len, _)) => {
                            pos < best_pos || (pos == best_pos && pat.len() > best_len)
                        }
                    };
                    if take {
                        best = Some((pos, pat.len(), *id));
                    }
                }
            }
            match best {
                Some((pos, len, id)) => {
                    if pos > 0 {
                        self.encode_normal_segment(&rest[..pos], &mut out);
                    }
                    out.push(id);
                    rest = &rest[pos + len..];
                }
                None => {
                    self.encode_normal_segment(rest, &mut out);
                    break;
                }
            }
        }
        out
    }

    fn encode_normal_segment(&self, text: &str, out: &mut Vec<u32>) {
        let chars: Vec<char> = text.chars().collect();
        let ranges = gpt4o_pretokenize(&chars);
        let mut piece_utf8 = String::new();
        let mut encoded = String::new();
        for (start, end) in ranges {
            piece_utf8.clear();
            for &ch in &chars[start..end] {
                piece_utf8.push(ch);
            }
            encoded.clear();
            for &b in piece_utf8.as_bytes() {
                encoded.push(self.byte_to_unicode[b as usize]);
            }
            self.bpe_encode_word(&encoded, out);
        }
    }

    fn bpe_encode_word(&self, word: &str, out: &mut Vec<u32>) {
        if word.is_empty() {
            return;
        }
        let mut symbols: Vec<Symbol> = Vec::new();
        let mut offset = 0usize;
        let mut idx = 0i32;
        for ch in word.chars() {
            let len = ch.len_utf8();
            let next_off = offset + len;
            symbols.push(Symbol {
                start: offset,
                len,
                prev: idx - 1,
                next: if next_off == word.len() { -1 } else { idx + 1 },
            });
            offset = next_off;
            idx += 1;
        }

        if symbols.len() > 1 {
            let mut heap = BinaryHeap::new();
            for i in 1..symbols.len() {
                self.push_bigram(word, &symbols, i - 1, i, &mut heap);
            }
            while let Some(cand) = heap.pop() {
                if symbols[cand.left].len != cand.left_len
                    || symbols[cand.right].len != cand.right_len
                    || symbols[cand.left].next != cand.right as i32
                {
                    continue;
                }
                let right_next = symbols[cand.right].next;
                symbols[cand.left].len += symbols[cand.right].len;
                symbols[cand.right].len = 0;
                symbols[cand.left].next = right_next;
                if right_next >= 0 {
                    symbols[right_next as usize].prev = cand.left as i32;
                }
                let prev = symbols[cand.left].prev;
                if prev >= 0 {
                    self.push_bigram(word, &symbols, prev as usize, cand.left, &mut heap);
                }
                if right_next >= 0 {
                    self.push_bigram(word, &symbols, cand.left, right_next as usize, &mut heap);
                }
            }
        }

        let mut cur = 0i32;
        while cur >= 0 {
            let sym = &symbols[cur as usize];
            if sym.len > 0 {
                let piece = &word[sym.start..sym.start + sym.len];
                if let Some(&id) = self.token_to_id.get(piece) {
                    out.push(id);
                } else {
                    for ch in piece.chars() {
                        let mut buf = [0u8; 4];
                        let s = ch.encode_utf8(&mut buf);
                        if let Some(&id) = self.token_to_id.get(s) {
                            out.push(id);
                        }
                    }
                }
            }
            cur = sym.next;
        }
    }

    fn push_bigram(
        &self,
        word: &str,
        symbols: &[Symbol],
        left: usize,
        right: usize,
        heap: &mut BinaryHeap<MergeCandidate>,
    ) {
        let l = &symbols[left];
        let r = &symbols[right];
        if l.len == 0 || r.len == 0 {
            return;
        }
        let ls = &word[l.start..l.start + l.len];
        let rs = &word[r.start..r.start + r.len];
        if let Some(&rank) = self.merges.get(&(ls.to_string(), rs.to_string())) {
            heap.push(MergeCandidate {
                rank,
                left,
                right,
                left_len: l.len,
                right_len: r.len,
            });
        }
    }

    /// Decode a single normal token ID into raw UTF-8 bytes (empty for special tokens if `skip_special`).
    pub fn decode_token_bytes(&self, id: u32, skip_special: bool, out: &mut Vec<u8>) {
        if self.is_special(id) {
            if !skip_special {
                out.extend_from_slice(self.raw_token(id).as_bytes());
            }
            return;
        }
        for ch in self.raw_token(id).chars() {
            if let Some(&b) = self.unicode_to_byte.get(&ch) {
                out.push(b);
            } else {
                let mut buf = [0u8; 4];
                out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
            }
        }
    }

    /// Decode a slice of token IDs into UTF-8 text, optionally skipping special tokens.
    pub fn decode(&self, ids: &[u32], skip_special: bool) -> String {
        let mut bytes: Vec<u8> = Vec::with_capacity(ids.len() * 4);
        for &id in ids {
            self.decode_token_bytes(id, skip_special, &mut bytes);
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

fn build_gpt2_byte_tables() -> ([char; 256], HashMap<char, u8>) {
    let mut bs: Vec<u32> = Vec::with_capacity(256);
    bs.extend(33u32..=126);
    bs.extend(161u32..=172);
    bs.extend(174u32..=255);
    let mut cs = bs.clone();
    let mut n = 0u32;
    for b in 0u32..=255 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut byte_to_unicode = ['\0'; 256];
    let mut unicode_to_byte = HashMap::with_capacity(256);
    for (b, c) in bs.into_iter().zip(cs.into_iter()) {
        let ch = char::from_u32(c).unwrap();
        byte_to_unicode[b as usize] = ch;
        unicode_to_byte.insert(ch, b as u8);
    }
    (byte_to_unicode, unicode_to_byte)
}

fn is_combining_mark(ch: char) -> bool {
    let cp = ch as u32;
    matches!(
        cp,
        0x0300..=0x036F
            | 0x0483..=0x0489
            | 0x0591..=0x05BD
            | 0x05BF
            | 0x05C1..=0x05C2
            | 0x05C4..=0x05C5
            | 0x05C7
            | 0x0610..=0x061A
            | 0x064B..=0x065F
            | 0x0670
            | 0x06D6..=0x06DC
            | 0x06DF..=0x06E4
            | 0x06E7..=0x06E8
            | 0x06EA..=0x06ED
            | 0x0900..=0x0903
            | 0x093A..=0x094F
            | 0x0951..=0x0957
            | 0x0962..=0x0963
            | 0x1AB0..=0x1AFF
            | 0x1DC0..=0x1DFF
            | 0x20D0..=0x20FF
            | 0xFE00..=0xFE0F
            | 0xFE20..=0xFE2F
    )
}

fn is_letter(ch: char) -> bool {
    ch.is_alphabetic()
}

fn is_number(ch: char) -> bool {
    ch.is_numeric()
}

fn is_upper_or_other_letter_or_mark(ch: char) -> bool {
    (is_letter(ch) || is_combining_mark(ch)) && !ch.is_ascii_lowercase() && !ch.is_lowercase()
}

fn is_lower_or_other_letter_or_mark(ch: char) -> bool {
    (is_letter(ch) || is_combining_mark(ch)) && !ch.is_ascii_uppercase() && !ch.is_uppercase()
}

fn is_opt_word_prefix(ch: char) -> bool {
    ch != '\r' && ch != '\n' && !is_letter(ch) && !is_number(ch)
}

fn is_punct_or_symbol(ch: char) -> bool {
    !ch.is_whitespace() && !is_letter(ch) && !is_number(ch)
}

fn match_contraction(chars: &[char], pos: usize) -> usize {
    if pos + 1 >= chars.len() || chars[pos] != '\'' {
        return 0;
    }
    let c1 = chars[pos + 1].to_ascii_lowercase();
    if matches!(c1, 's' | 't' | 'm' | 'd') {
        return 2;
    }
    if pos + 2 < chars.len() {
        let c2 = chars[pos + 2].to_ascii_lowercase();
        if (c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l') {
            return 3;
        }
    }
    0
}

fn match_branch1_at(chars: &[char], start: usize) -> Option<usize> {
    let n = chars.len();
    let mut p = start;
    while p < n && is_upper_or_other_letter_or_mark(chars[p]) {
        p += 1;
    }
    let mut end_lower = p;
    while end_lower < n && is_lower_or_other_letter_or_mark(chars[end_lower]) {
        end_lower += 1;
    }
    if end_lower > p {
        return Some(end_lower + match_contraction(chars, end_lower));
    }
    while p > start {
        p -= 1;
        if is_lower_or_other_letter_or_mark(chars[p]) {
            let mut e = p + 1;
            while e < n && is_lower_or_other_letter_or_mark(chars[e]) {
                e += 1;
            }
            return Some(e + match_contraction(chars, e));
        }
    }
    None
}

fn match_branch2_at(chars: &[char], start: usize) -> Option<usize> {
    let n = chars.len();
    let mut p = start;
    while p < n && is_upper_or_other_letter_or_mark(chars[p]) {
        p += 1;
    }
    if p == start {
        return None;
    }
    while p < n && is_lower_or_other_letter_or_mark(chars[p]) {
        p += 1;
    }
    Some(p + match_contraction(chars, p))
}

fn gpt4o_pretokenize(chars: &[char]) -> Vec<(usize, usize)> {
    let n = chars.len();
    let mut out = Vec::new();
    let mut pos = 0usize;

    while pos < n {
        let ch = chars[pos];

        if is_opt_word_prefix(ch) {
            if let Some(end) = match_branch1_at(chars, pos + 1) {
                out.push((pos, end));
                pos = end;
                continue;
            }
        }
        if let Some(end) = match_branch1_at(chars, pos) {
            out.push((pos, end));
            pos = end;
            continue;
        }

        if is_opt_word_prefix(ch) {
            if let Some(end) = match_branch2_at(chars, pos + 1) {
                out.push((pos, end));
                pos = end;
                continue;
            }
        }
        if let Some(end) = match_branch2_at(chars, pos) {
            out.push((pos, end));
            pos = end;
            continue;
        }

        if is_number(ch) {
            let mut end = pos + 1;
            while end < n && end - pos < 3 && is_number(chars[end]) {
                end += 1;
            }
            out.push((pos, end));
            pos = end;
            continue;
        }

        let punct_start = if ch == ' ' && pos + 1 < n && is_punct_or_symbol(chars[pos + 1]) {
            Some(pos + 1)
        } else if is_punct_or_symbol(ch) {
            Some(pos)
        } else {
            None
        };
        if let Some(mut end) = punct_start {
            while end < n && is_punct_or_symbol(chars[end]) {
                end += 1;
            }
            while end < n && matches!(chars[end], '\r' | '\n' | '/') {
                end += 1;
            }
            out.push((pos, end));
            pos = end;
            continue;
        }

        if ch.is_whitespace() {
            let mut ws_end = pos;
            let mut last_rn_end = 0usize;
            while ws_end < n && chars[ws_end].is_whitespace() {
                if matches!(chars[ws_end], '\r' | '\n') {
                    last_rn_end = ws_end + 1;
                }
                ws_end += 1;
            }
            if last_rn_end > 0 {
                out.push((pos, last_rn_end));
                pos = last_rn_end;
                continue;
            }
            let num_ws = ws_end - pos;
            if num_ws > 1 && ws_end < n {
                out.push((pos, ws_end - 1));
                pos = ws_end - 1;
                continue;
            }
            out.push((pos, ws_end));
            pos = ws_end;
            continue;
        }

        out.push((pos, pos + 1));
        pos += 1;
    }

    out
}
