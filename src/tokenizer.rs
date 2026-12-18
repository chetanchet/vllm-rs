use std::collections::{HashMap, HashSet};
use std::path::Path;

use serde_json::Value;

use crate::types::{ChatMessage, EngineError, Result, TokenId};

/// Reserved token IDs in the builtin byte+subword tokenizer.
pub const PAD_TOKEN_ID: TokenId = 0;
pub const BOS_TOKEN_ID: TokenId = 1;
pub const EOS_TOKEN_ID: TokenId = 2;
pub const UNK_TOKEN_ID: TokenId = 3;
pub const SYSTEM_TOKEN_ID: TokenId = 4;
pub const USER_TOKEN_ID: TokenId = 5;
pub const ASSISTANT_TOKEN_ID: TokenId = 6;
pub const END_TOKEN_ID: TokenId = 7;
pub const BYTE_TOKEN_OFFSET: TokenId = 8;
pub const SUBWORD_TOKEN_OFFSET: TokenId = BYTE_TOKEN_OFFSET + 256;

const BUILTIN_SPECIAL_TOKENS: &[(TokenId, &str)] = &[
    (PAD_TOKEN_ID, "<|pad|>"),
    (BOS_TOKEN_ID, "<|bos|>"),
    (EOS_TOKEN_ID, "<|eos|>"),
    (UNK_TOKEN_ID, "<|unk|>"),
    (SYSTEM_TOKEN_ID, "<|system|>"),
    (USER_TOKEN_ID, "<|user|>"),
    (ASSISTANT_TOKEN_ID, "<|assistant|>"),
    (END_TOKEN_ID, "<|end|>"),
];

/// Common English, whitespace-prefixed, and code subwords used to populate the builtin vocab.
const COMMON_SUBWORDS: &[&str] = &[
    // Common whitespace-prefixed words
    " the", " of", " and", " to", " in", " is", " that", " for", " it", " on",
    " with", " as", " are", " was", " be", " at", " by", " this", " have", " from",
    " or", " an", " not", " but", " what", " all", " were", " we", " when", " your",
    " can", " said", " there", " use", " each", " which", " she", " do", " how", " their",
    " if", " will", " up", " other", " about", " out", " many", " then", " them", " these",
    " so", " some", " her", " would", " make", " like", " him", " into", " time", " has",
    " look", " two", " more", " write", " go", " see", " number", " no", " way", " could",
    " people", " my", " than", " first", " been", " call", " who", " its", " now", " find",
    " hello", " world", " you", " me", " yes", " thank", " thanks", " please", " help", " good",
    " great", " new", " old", " work", " system", " model", " token", " tokens", " prompt", " text",
    " output", " input", " data", " cache", " block", " blocks", " memory", " batch", " fast", " rust",
    " code", " test", " server", " client", " request", " response", " stream", " error", " ok", " true",
    " false", " null", " none", " value", " key", " list", " map", " string", " number", " size",
    " len", " length", " count", " index", " start", " end", " next", " step", " run", " stop",
    // Common bare words and fragments
    "the", "and", "for", "that", "with", "this", "from", "have", "not", "are",
    "ing", "tion", "ment", "ness", "able", "ible", "ous", "ive", "ize", "ise",
    "er", "ed", "es", "ly", "al", "ic", "en", "re", "in", "on",
    "at", "to", "of", "is", "it", "an", "as", "or", "be", "by",
    "Hello", "The", "This", "That", "What", "How", "Why", "When", "Where", "Who",
    "Yes", "No", "OK", "AI", "LLM", "API", "HTTP", "JSON", "CPU", "GPU",
    "KV", "vLLM", "Rust", "Assistant", "User", "System",
    // Code & punctuation sequences
    "  ", "    ", "\n\n", ": ", ", ", ". ", "? ", "! ", "; ", " = ",
    " == ", " != ", " -> ", " => ", "::", "//", "/*", "*/", "()", "{}",
    "[]", "fn ", "let ", "mut ", "pub ", "struct ", "enum ", "impl ", "match ", "return ",
    "async ", "await ", "self", "Self", "Result", "Option", "Some", "None", "Vec", "String",
    "def ", "class ", "import ", "const ", "var ", "function ", "print", "true", "false", "null",
    // More high-frequency words for larger vocabs (e.g., vocab_size = 2048)
    " explain", " answer", " question", " summary", " example", " simple", " clear", " detail",
    " details", " because", " however", " between", " through", " during", " before", " after",
    " above", " below", " over", " under", " again", " further", " once", " here", " why",
    " where", " while", " very", " just", " also", " only", " even", " still", " well",
    " back", " much", " should", " must", " might", " need", " want", " know", " think",
    " take", " give", " tell", " keep", " show", " mean", " same", " different", " large",
    " small", " high", " low", " long", " short", " right", " left", " best", " better",
    " inference", " attention", " transformer", " layer", " layers", " head", " heads", " weight",
    " weights", " tensor", " tensors", " matrix", " vector", " scalar", " float", " bytes",
    " file", " path", " config", " default", " option", " status", " health", " metric",
    " metrics", " latency", " throughput", " prefix", " sequence", " scheduler", " prefill",
    " decode", " sampling", " greedy", " temperature", " logit", " logits", " vocab", " embedding",
    " embeddings", " rotary", " norm", " softmax", " linear", " activation", " forward", " backward",
    " compute", " execute", " allocate", " swap", " preempt", " free", " used", " total",
    " rate", " hit", " miss", " queue", " waiting", " running", " finished", " aborted",
    " prompt:", " answer:", " user:", " assistant:", " system:", " note:", " tip:", " warning:",
    "1.", "2.", "3.", "4.", "5.", "0.", "10", "16", "32", "64",
    "128", "256", "512", "1024", "2048", "00", "ff", "0x", "https://", "http://",
    "localhost", "127.0.0.1", "/v1/", "/health", "/metrics", "POST", "GET", "UTF-8", "ASCII", "CLI",
    "```", "```rust", "```python", "```json", "```bash", "- ", "* ", "> ", "# ", "## ",
    "### ", "\t", "\r\n", "\"", "':", "\",", "\"}", "{\"", "[\"", "\"]",
    "\\n", "\\t", "\\\"", "++", "--", "+=", "-=", "*=", "/=", "&&",
    "||", "<=", ">=", "<<", ">>", "&str", "&mut ", "usize", "u32", "u64",
    "f32", "f64", "bool", "char", "i32", "i64", "Arc", "Mutex", "HashMap", "VecDeque",
];

#[derive(Debug, Clone)]
enum TokenPiece {
    Bytes(Vec<u8>),
    Byte(u8),
}

/// Lossless byte-fallback tokenizer supporting both the builtin vocabulary
/// and HuggingFace `tokenizer.json` files.
#[derive(Debug, Clone)]
pub struct Tokenizer {
    vocab_size: usize,
    bos_token_id: TokenId,
    eos_token_id: TokenId,
    pad_token_id: TokenId,
    unk_token_id: TokenId,
    id_to_piece: Vec<Option<TokenPiece>>,
    text_to_id: HashMap<String, TokenId>,
    byte_tokens: [Option<TokenId>; 256],
    /// Sorted by descending byte length so longer special tokens match first.
    special_tokens: Vec<(String, TokenId)>,
    special_ids: HashSet<TokenId>,
    max_token_bytes: usize,
}

impl Tokenizer {
    /// Build the deterministic builtin tokenizer with special tokens `0..8`,
    /// raw byte tokens `8..264`, and common English/code subwords up to `vocab_size`.
    pub fn builtin(vocab_size: usize) -> Self {
        let size = vocab_size.max(1);
        let mut id_to_piece: Vec<Option<TokenPiece>> = vec![None; size];
        let mut text_to_id: HashMap<String, TokenId> = HashMap::new();
        let mut byte_tokens: [Option<TokenId>; 256] = [None; 256];
        let mut special_tokens: Vec<(String, TokenId)> = Vec::new();
        let mut special_ids: HashSet<TokenId> = HashSet::new();
        let mut max_token_bytes = 1usize;

        for &(id, tok) in BUILTIN_SPECIAL_TOKENS {
            let idx = id as usize;
            if idx < size {
                id_to_piece[idx] = Some(TokenPiece::Bytes(tok.as_bytes().to_vec()));
                text_to_id.insert(tok.to_string(), id);
                special_tokens.push((tok.to_string(), id));
                special_ids.insert(id);
                max_token_bytes = max_token_bytes.max(tok.len());
            }
        }

        for b in 0u8..=255u8 {
            let id = BYTE_TOKEN_OFFSET + b as TokenId;
            let idx = id as usize;
            if idx < size {
                id_to_piece[idx] = Some(TokenPiece::Byte(b));
                byte_tokens[b as usize] = Some(id);
                if b.is_ascii() {
                    let s = (b as char).to_string();
                    text_to_id.entry(s).or_insert(id);
                }
            }
        }

        let mut next_id = SUBWORD_TOKEN_OFFSET as usize;
        for &word in COMMON_SUBWORDS {
            if next_id >= size {
                break;
            }
            if word.len() <= 1 || text_to_id.contains_key(word) {
                continue;
            }
            let id = next_id as TokenId;
            id_to_piece[next_id] = Some(TokenPiece::Bytes(word.as_bytes().to_vec()));
            text_to_id.insert(word.to_string(), id);
            max_token_bytes = max_token_bytes.max(word.len());
            next_id += 1;
        }

        special_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()));

        let pad_token_id = if (PAD_TOKEN_ID as usize) < size { PAD_TOKEN_ID } else { 0 };
        let bos_token_id = if (BOS_TOKEN_ID as usize) < size { BOS_TOKEN_ID } else { 0 };
        let eos_token_id = if (EOS_TOKEN_ID as usize) < size { EOS_TOKEN_ID } else { 0 };
        let unk_token_id = if (UNK_TOKEN_ID as usize) < size { UNK_TOKEN_ID } else { 0 };

        Self {
            vocab_size: size,
            bos_token_id,
            eos_token_id,
            pad_token_id,
            unk_token_id,
            id_to_piece,
            text_to_id,
            byte_tokens,
            special_tokens,
            special_ids,
            max_token_bytes,
        }
    }

    /// Load a tokenizer from a HuggingFace `tokenizer.json` file.
    pub fn from_hf_json_file(path: impl AsRef<Path>) -> Result<Self> {
        let contents = std::fs::read_to_string(path.as_ref()).map_err(|e| {
            EngineError::TokenizerError(format!(
                "failed to read tokenizer file '{}': {e}",
                path.as_ref().display()
            ))
        })?;
        Self::from_hf_json_str(&contents)
    }

    /// Parse a tokenizer from HuggingFace `tokenizer.json` content.
    ///
    /// Reads `model.vocab` (object map or unigram `[piece, score]` array) and `added_tokens`,
    /// supporting `<0xXX>` byte-fallback tokens and greedy longest-match encoding.
    pub fn from_hf_json_str(json: &str) -> Result<Self> {
        let root: Value = serde_json::from_str(json)
            .map_err(|e| EngineError::TokenizerError(format!("invalid tokenizer JSON: {e}")))?;

        let mut entries: Vec<(TokenId, String, bool)> = Vec::new();
        let mut max_id: usize = 0;

        if let Some(vocab) = root.get("model").and_then(|m| m.get("vocab")) {
            match vocab {
                Value::Object(map) => {
                    for (token, id_val) in map {
                        let id = id_val.as_u64().ok_or_else(|| {
                            EngineError::TokenizerError(format!(
                                "vocab entry '{token}' has non-integer id"
                            ))
                        })? as TokenId;
                        max_id = max_id.max(id as usize);
                        entries.push((id, token.clone(), false));
                    }
                }
                Value::Array(arr) => {
                    for (idx, item) in arr.iter().enumerate() {
                        if let Some(pair) = item.as_array() {
                            if let Some(tok) = pair.first().and_then(|v| v.as_str()) {
                                let id = idx as TokenId;
                                max_id = max_id.max(idx);
                                entries.push((id, tok.to_string(), false));
                            }
                        } else if let Some(tok) = item.as_str() {
                            let id = idx as TokenId;
                            max_id = max_id.max(idx);
                            entries.push((id, tok.to_string(), false));
                        }
                    }
                }
                _ => {
                    return Err(EngineError::TokenizerError(
                        "model.vocab must be a JSON object or array".into(),
                    ));
                }
            }
        }

        if let Some(added) = root.get("added_tokens").and_then(|v| v.as_array()) {
            for item in added {
                let Some(id_u64) = item.get("id").and_then(|v| v.as_u64()) else {
                    continue;
                };
                let Some(content) = item.get("content").and_then(|v| v.as_str()) else {
                    continue;
                };
                let is_special = item
                    .get("special")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false);
                let id = id_u64 as TokenId;
                max_id = max_id.max(id as usize);
                entries.push((id, content.to_string(), is_special));
            }
        }

        if entries.is_empty() {
            return Err(EngineError::TokenizerError(
                "tokenizer JSON contains no vocab or added_tokens entries".into(),
            ));
        }

        let vocab_size = max_id + 1;
        let mut id_to_piece: Vec<Option<TokenPiece>> = vec![None; vocab_size];
        let mut text_to_id: HashMap<String, TokenId> = HashMap::new();
        let mut byte_tokens: [Option<TokenId>; 256] = [None; 256];
        let mut special_tokens: Vec<(String, TokenId)> = Vec::new();
        let mut special_ids: HashSet<TokenId> = HashSet::new();
        let mut max_token_bytes = 1usize;

        for (id, token, is_special) in entries {
            let idx = id as usize;
            if let Some(byte) = parse_hex_byte_token(&token) {
                id_to_piece[idx] = Some(TokenPiece::Byte(byte));
                byte_tokens[byte as usize] = Some(id);
                if byte.is_ascii() {
                    text_to_id.entry((byte as char).to_string()).or_insert(id);
                }
                continue;
            }

            id_to_piece[idx] = Some(TokenPiece::Bytes(token.as_bytes().to_vec()));
            if is_special {
                special_ids.insert(id);
                special_tokens.push((token.clone(), id));
            }
            if token.len() == 1 {
                let b = token.as_bytes()[0];
                byte_tokens[b as usize].get_or_insert(id);
            }
            max_token_bytes = max_token_bytes.max(token.len());
            text_to_id.insert(token, id);
        }

        // Deduplicate special tokens keeping longest-first ordering.
        special_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.0.cmp(&b.0)));
        special_tokens.dedup_by(|a, b| a.0 == b.0);

        let unk_from_model = root
            .get("model")
            .and_then(|m| m.get("unk_token"))
            .and_then(|v| v.as_str())
            .and_then(|t| text_to_id.get(t).copied());

        let bos_token_id = find_first_token(
            &text_to_id,
            &["<|bos|>", "<s>", "<|begin_of_text|>", "<bos>"],
        )
        .unwrap_or(0);
        let eos_token_id = find_first_token(
            &text_to_id,
            &["<|eos|>", "</s>", "<|end_of_text|>", "<|eot_id|>", "<eos>"],
        )
        .unwrap_or_else(|| if vocab_size > 2 { 2 } else { 0 });
        let pad_token_id = find_first_token(
            &text_to_id,
            &["<|pad|>", "<pad>", "<|finetune_right_pad_id|>"],
        )
        .unwrap_or(eos_token_id);
        let unk_token_id = unk_from_model
            .or_else(|| find_first_token(&text_to_id, &["<|unk|>", "<unk>"]))
            .unwrap_or(pad_token_id);

        Ok(Self {
            vocab_size,
            bos_token_id,
            eos_token_id,
            pad_token_id,
            unk_token_id,
            id_to_piece,
            text_to_id,
            byte_tokens,
            special_tokens,
            special_ids,
            max_token_bytes,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    pub fn bos_token_id(&self) -> TokenId {
        self.bos_token_id
    }

    pub fn eos_token_id(&self) -> TokenId {
        self.eos_token_id
    }

    pub fn pad_token_id(&self) -> TokenId {
        self.pad_token_id
    }

    /// Encode text using special-token matching followed by greedy longest-match
    /// over the vocabulary with lossless raw-byte fallback.
    pub fn encode(&self, text: &str, add_special_tokens: bool) -> Vec<TokenId> {
        let mut out = Vec::with_capacity(text.len().saturating_add(1));
        if add_special_tokens && (self.bos_token_id as usize) < self.vocab_size {
            out.push(self.bos_token_id);
        }

        let bytes = text.as_bytes();
        let mut pos = 0usize;

        while pos < bytes.len() {
            // 1. Check special tokens first so chat/control tags stay atomic.
            let mut matched_special = None;
            for (tok, id) in &self.special_tokens {
                if bytes[pos..].starts_with(tok.as_bytes()) {
                    matched_special = Some((tok.len(), *id));
                    break;
                }
            }
            if let Some((len, id)) = matched_special {
                out.push(id);
                pos += len;
                continue;
            }

            // 2. Greedy longest match along valid UTF-8 boundaries.
            let rest = &text[pos..];
            let max_end = rest.len().min(self.max_token_bytes);
            let mut end = floor_char_boundary(rest, max_end);
            let mut matched = None;
            while end > 0 {
                let candidate = &rest[..end];
                if let Some(&id) = self.text_to_id.get(candidate) {
                    // Only emit a vocab match if it does not cross into a special token?
                    // Checking special tokens at `pos` already keeps leading tags atomic.
                    // For multi-char matches, ensure we don't swallow an embedded special token.
                    if end > 1 && self.contains_special_token(&candidate[1..]) {
                        // Shrink candidate below the embedded special token.
                    } else {
                        matched = Some((end, id));
                        break;
                    }
                }
                end = floor_char_boundary(rest, end - 1);
            }

            if let Some((len, id)) = matched {
                out.push(id);
                pos += len;
                continue;
            }

            // 3. Lossless byte fallback for the next UTF-8 character.
            let ch_len = rest.chars().next().map(|c| c.len_utf8()).unwrap_or(1);
            for &b in &bytes[pos..pos + ch_len] {
                if let Some(id) = self.byte_tokens[b as usize] {
                    out.push(id);
                } else {
                    out.push(self.unk_token_id);
                }
            }
            pos += ch_len;
        }

        out
    }

    /// Decode a sequence of token IDs into UTF-8 text, reassembling multi-byte
    /// byte-fallback sequences cleanly via `String::from_utf8_lossy`.
    pub fn decode(&self, token_ids: &[TokenId], skip_special_tokens: bool) -> String {
        let mut raw = Vec::with_capacity(token_ids.len() * 2);
        for &id in token_ids {
            if skip_special_tokens && self.special_ids.contains(&id) {
                continue;
            }
            match self.id_to_piece.get(id as usize).and_then(|o| o.as_ref()) {
                Some(TokenPiece::Byte(b)) => raw.push(*b),
                Some(TokenPiece::Bytes(bs)) => raw.extend_from_slice(bs),
                None => {}
            }
        }
        String::from_utf8_lossy(&raw).into_owned()
    }

    /// Decode a single token ID.
    pub fn decode_token(&self, token_id: TokenId, skip_special_tokens: bool) -> String {
        self.decode(&[token_id], skip_special_tokens)
    }

    /// Render a list of chat messages using the `<|system|>`, `<|user|>`,
    /// `<|assistant|>`, and `<|end|>` control tokens.
    pub fn apply_chat_template(
        &self,
        messages: &[ChatMessage],
        add_generation_prompt: bool,
    ) -> String {
        let mut out = String::new();
        for msg in messages {
            let role_tag = match msg.role.trim().to_ascii_lowercase().as_str() {
                "system" => "<|system|>".to_string(),
                "user" => "<|user|>".to_string(),
                "assistant" => "<|assistant|>".to_string(),
                other => format!("<|{other}|>"),
            };
            out.push_str(&role_tag);
            out.push('\n');
            out.push_str(&msg.content);
            out.push_str("<|end|>\n");
        }
        if add_generation_prompt {
            out.push_str("<|assistant|>\n");
        }
        out
    }

    fn contains_special_token(&self, s: &str) -> bool {
        if self.special_tokens.is_empty() || !s.contains('<') {
            return false;
        }
        self.special_tokens
            .iter()
            .any(|(tok, _)| tok.len() > 1 && s.contains(tok.as_str()))
    }
}

fn find_first_token(map: &HashMap<String, TokenId>, candidates: &[&str]) -> Option<TokenId> {
    for &name in candidates {
        if let Some(&id) = map.get(name) {
            return Some(id);
        }
    }
    None
}

fn parse_hex_byte_token(token: &str) -> Option<u8> {
    if token.len() == 6 && token.starts_with("<0x") && token.ends_with('>') {
        u8::from_str_radix(&token[3..5], 16).ok()
    } else {
        None
    }
}

fn floor_char_boundary(s: &str, mut idx: usize) -> usize {
    if idx >= s.len() {
        return s.len();
    }
    while idx > 0 && !s.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builtin_special_token_ids() {
        let tok = Tokenizer::builtin(512);
        assert_eq!(tok.vocab_size(), 512);
        assert_eq!(tok.pad_token_id(), 0);
        assert_eq!(tok.bos_token_id(), 1);
        assert_eq!(tok.eos_token_id(), 2);
        assert_eq!(tok.encode("<|system|>", false), vec![4]);
        assert_eq!(tok.encode("<|user|>", false), vec![5]);
        assert_eq!(tok.encode("<|assistant|>", false), vec![6]);
        assert_eq!(tok.encode("<|end|>", false), vec![7]);
        assert_eq!(tok.decode(&[1, 4, 5, 6, 7, 2], true), "");
        assert_eq!(tok.decode_token(2, false), "<|eos|>");
        assert_eq!(tok.decode_token(2, true), "");
    }

    #[test]
    fn lossless_ascii_and_utf8_roundtrip() {
        let tok = Tokenizer::builtin(512);
        let samples = [
            "",
            "Hello, world! This is vllm-rs in pure Rust.",
            "Line 1\nLine 2\twith\ttabs and \"quotes\" & symbols: ~`!@#$%^&*()_+-={}[]|\\:;'",
            "Unicode: café, naïve, 日本語, 한국어, Ελληνικά, 🚀🔥✨, math: ∑√π≠∞",
            "fn main() { let x = 42; println!(\"{x}\"); }",
        ];
        for s in samples {
            let ids = tok.encode(s, false);
            assert_eq!(tok.decode(&ids, false), s, "roundtrip failed for: {s}");
            let ids_with_bos = tok.encode(s, true);
            assert_eq!(ids_with_bos[0], tok.bos_token_id());
            assert_eq!(tok.decode(&ids_with_bos, true), s);
        }
    }

    #[test]
    fn small_vocab_size_handled_gracefully() {
        let tok = Tokenizer::builtin(128);
        assert_eq!(tok.vocab_size(), 128);
        let ids = tok.encode("hi", true);
        assert!(ids.iter().all(|&id| (id as usize) < 128));
        assert_eq!(tok.decode(&ids, true), "hi");

        let tiny = Tokenizer::builtin(4);
        assert_eq!(tiny.vocab_size(), 4);
        assert_eq!(tiny.encode("a", false), vec![UNK_TOKEN_ID]);
    }

    #[test]
    fn chat_template_formatting_and_roundtrip() {
        let tok = Tokenizer::builtin(512);
        let msgs = vec![
            ChatMessage {
                role: "system".into(),
                content: "You are concise.".into(),
            },
            ChatMessage {
                role: "user".into(),
                content: "Say hi".into(),
            },
        ];
        let prompt = tok.apply_chat_template(&msgs, true);
        assert_eq!(
            prompt,
            "<|system|>\nYou are concise.<|end|>\n<|user|>\nSay hi<|end|>\n<|assistant|>\n"
        );
        let ids = tok.encode(&prompt, false);
        assert_eq!(ids[0], SYSTEM_TOKEN_ID);
        assert!(ids.contains(&USER_TOKEN_ID));
        assert!(ids.contains(&ASSISTANT_TOKEN_ID));
        assert!(ids.contains(&END_TOKEN_ID));
        assert_eq!(tok.decode(&ids, false), prompt);
    }

    #[test]
    fn parse_hf_tokenizer_json_with_added_and_byte_tokens() {
        let json = r#"{
            "model": {
                "type": "BPE",
                "unk_token": "<unk>",
                "vocab": {
                    "<unk>": 0,
                    "<s>": 1,
                    "</s>": 2,
                    "hello": 3,
                    " ": 4,
                    "world": 5,
                    "<0x21>": 6,
                    "<0xF0>": 7,
                    "<0x9F>": 8,
                    "<0x9A>": 9,
                    "<0x80>": 10
                }
            },
            "added_tokens": [
                { "id": 1, "content": "<s>", "special": true },
                { "id": 2, "content": "</s>", "special": true },
                { "id": 11, "content": "<|eot|>", "special": true }
            ]
        }"#;

        let tok = Tokenizer::from_hf_json_str(json).expect("should parse HF tokenizer json");
        assert_eq!(tok.vocab_size(), 12);
        assert_eq!(tok.bos_token_id(), 1);
        assert_eq!(tok.eos_token_id(), 2);

        let ids = tok.encode("hello world!🚀<|eot|>", true);
        assert_eq!(ids, vec![1, 3, 4, 5, 6, 7, 8, 9, 10, 11]);
        assert_eq!(tok.decode(&ids, true), "hello world!🚀");
        assert_eq!(tok.decode(&ids, false), "<s>hello world!🚀<|eot|>");
    }
}
