use std::collections::HashMap;
use std::fs::File;
use std::io::Read;
use std::path::Path;

use serde_json::Value;

use crate::config::ModelConfig;
use crate::model::attention::{paged_attention_token, KvCachePool};
use crate::model::ops::{matvec, rms_norm, rope_inplace, swiglu_inplace};
use crate::types::{EngineError, Result, ScheduledSeq, SeqId};

/// Maximum permitted Safetensors header size (100 MiB, matching upstream spec limit).
const MAX_SAFETENSORS_HEADER_BYTES: usize = 100 * 1024 * 1024;

/// Metadata for a single tensor inside a `.safetensors` file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SafetensorsTensorMeta {
    pub name: String,
    pub dtype: String,
    pub shape: Vec<usize>,
    pub data_offsets: [usize; 2],
}

/// Parsed Safetensors header metadata and tensor directory.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SafetensorsInfo {
    pub header_len: usize,
    pub total_file_bytes: usize,
    pub metadata: HashMap<String, String>,
    pub tensors: Vec<SafetensorsTensorMeta>,
}

fn dtype_byte_size(dtype: &str) -> Option<usize> {
    match dtype {
        "BOOL" | "U8" | "I8" | "F8_E4M3" | "F8_E5M2" => Some(1),
        "I16" | "U16" | "F16" | "BF16" => Some(2),
        "I32" | "U32" | "F32" => Some(4),
        "I64" | "U64" | "F64" => Some(8),
        _ => None,
    }
}

fn read_header_len(prefix: &[u8]) -> Result<usize> {
    if prefix.len() < 8 {
        return Err(EngineError::ModelError(
            "safetensors file truncated: fewer than 8 bytes".into(),
        ));
    }
    let header_len_u64 = u64::from_le_bytes(prefix[..8].try_into().unwrap());
    if header_len_u64 == 0 {
        return Err(EngineError::ModelError(
            "safetensors header length is zero".into(),
        ));
    }
    if header_len_u64 > MAX_SAFETENSORS_HEADER_BYTES as u64 {
        return Err(EngineError::ModelError(format!(
            "safetensors header too large: {header_len_u64} bytes"
        )));
    }
    usize::try_from(header_len_u64)
        .map_err(|_| EngineError::ModelError("safetensors header length overflow".into()))
}

fn parse_header_json(
    header_bytes: &[u8],
    header_len: usize,
    total_file_bytes: usize,
    check_data_bounds: bool,
) -> Result<SafetensorsInfo> {
    let header_str = std::str::from_utf8(header_bytes).map_err(|e| {
        EngineError::ModelError(format!("safetensors header is not valid UTF-8: {e}"))
    })?;
    let value: Value = serde_json::from_str(header_str)
        .map_err(|e| EngineError::ModelError(format!("invalid safetensors JSON header: {e}")))?;
    let obj = value.as_object().ok_or_else(|| {
        EngineError::ModelError("safetensors header root must be a JSON object".into())
    })?;

    let data_section_len = total_file_bytes
        .checked_sub(8)
        .and_then(|v| v.checked_sub(header_len))
        .ok_or_else(|| {
            EngineError::ModelError("safetensors total_file_bytes smaller than header".into())
        })?;

    let mut metadata = HashMap::new();
    let mut tensors = Vec::new();

    for (key, entry) in obj {
        if key == "__metadata__" {
            let meta_obj = entry.as_object().ok_or_else(|| {
                EngineError::ModelError("safetensors __metadata__ must be a JSON object".into())
            })?;
            for (mk, mv) in meta_obj {
                let s = mv.as_str().ok_or_else(|| {
                    EngineError::ModelError(format!(
                        "safetensors __metadata__[{mk}] must be a string"
                    ))
                })?;
                metadata.insert(mk.clone(), s.to_string());
            }
            continue;
        }

        let t_obj = entry.as_object().ok_or_else(|| {
            EngineError::ModelError(format!("safetensors entry '{key}' must be an object"))
        })?;

        let dtype = t_obj
            .get("dtype")
            .and_then(Value::as_str)
            .ok_or_else(|| {
                EngineError::ModelError(format!(
                    "safetensors tensor '{key}' missing string dtype"
                ))
            })?
            .to_string();

        let shape_arr = t_obj
            .get("shape")
            .and_then(Value::as_array)
            .ok_or_else(|| {
                EngineError::ModelError(format!(
                    "safetensors tensor '{key}' missing shape array"
                ))
            })?;
        let mut shape = Vec::with_capacity(shape_arr.len());
        let mut numel: usize = 1;
        for dim_val in shape_arr {
            let dim_u64 = dim_val.as_u64().ok_or_else(|| {
                EngineError::ModelError(format!(
                    "safetensors tensor '{key}' has invalid shape dimension"
                ))
            })?;
            let dim = usize::try_from(dim_u64).map_err(|_| {
                EngineError::ModelError(format!("safetensors tensor '{key}' shape overflow"))
            })?;
            numel = numel.checked_mul(dim).ok_or_else(|| {
                EngineError::ModelError(format!(
                    "safetensors tensor '{key}' element count overflow"
                ))
            })?;
            shape.push(dim);
        }

        let offsets_arr = t_obj
            .get("data_offsets")
            .and_then(Value::as_array)
            .ok_or_else(|| {
                EngineError::ModelError(format!(
                    "safetensors tensor '{key}' missing data_offsets array"
                ))
            })?;
        if offsets_arr.len() != 2 {
            return Err(EngineError::ModelError(format!(
                "safetensors tensor '{key}' data_offsets must have length 2"
            )));
        }
        let start_u64 = offsets_arr[0].as_u64().ok_or_else(|| {
            EngineError::ModelError(format!(
                "safetensors tensor '{key}' has invalid start offset"
            ))
        })?;
        let end_u64 = offsets_arr[1].as_u64().ok_or_else(|| {
            EngineError::ModelError(format!(
                "safetensors tensor '{key}' has invalid end offset"
            ))
        })?;
        let start = usize::try_from(start_u64).map_err(|_| {
            EngineError::ModelError(format!("safetensors tensor '{key}' start offset overflow"))
        })?;
        let end = usize::try_from(end_u64).map_err(|_| {
            EngineError::ModelError(format!("safetensors tensor '{key}' end offset overflow"))
        })?;
        if start > end {
            return Err(EngineError::ModelError(format!(
                "safetensors tensor '{key}' has inverted offsets [{start}, {end}]"
            )));
        }
        let byte_len = end - start;
        if let Some(elem_size) = dtype_byte_size(&dtype) {
            let expected_bytes = numel.checked_mul(elem_size).ok_or_else(|| {
                EngineError::ModelError(format!(
                    "safetensors tensor '{key}' byte length overflow"
                ))
            })?;
            if byte_len != expected_bytes {
                return Err(EngineError::ModelError(format!(
                    "safetensors tensor '{key}' offset span ({byte_len}) != shape*dtype ({expected_bytes})"
                )));
            }
        }
        if check_data_bounds && end > data_section_len {
            return Err(EngineError::ModelError(format!(
                "safetensors tensor '{key}' offset end ({end}) exceeds data section ({data_section_len})"
            )));
        }

        tensors.push(SafetensorsTensorMeta {
            name: key.clone(),
            dtype,
            shape,
            data_offsets: [start, end],
        });
    }

    tensors.sort_by(|a, b| a.name.cmp(&b.name));

    Ok(SafetensorsInfo {
        header_len,
        total_file_bytes,
        metadata,
        tensors,
    })
}

/// Parse a Safetensors header from an in-memory byte slice.
///
/// If `bytes` contains only the 8-byte length prefix plus the JSON header,
/// tensor metadata is validated structurally; if trailing tensor payload bytes
/// are present, `data_offsets` are also checked against the payload length.
pub fn parse_safetensors_header(bytes: &[u8]) -> Result<SafetensorsInfo> {
    let header_len = read_header_len(bytes)?;
    let header_end = 8usize
        .checked_add(header_len)
        .ok_or_else(|| EngineError::ModelError("safetensors header end overflow".into()))?;
    if bytes.len() < header_end {
        return Err(EngineError::ModelError(format!(
            "safetensors header truncated: expected {header_end} bytes, got {}",
            bytes.len()
        )));
    }
    let check_data_bounds = bytes.len() > header_end;
    parse_header_json(
        &bytes[8..header_end],
        header_len,
        bytes.len(),
        check_data_bounds,
    )
}

/// Inspect a `.safetensors` file on disk by reading only its length prefix and JSON header.
pub fn inspect_safetensors_file(path: impl AsRef<Path>) -> Result<SafetensorsInfo> {
    let mut file = File::open(path.as_ref())?;
    let total_file_bytes_u64 = file.metadata()?.len();
    let total_file_bytes = usize::try_from(total_file_bytes_u64)
        .map_err(|_| EngineError::ModelError("safetensors file size overflow".into()))?;

    let mut prefix = [0u8; 8];
    file.read_exact(&mut prefix).map_err(|_| {
        EngineError::ModelError("safetensors file truncated: fewer than 8 bytes".into())
    })?;
    let header_len = read_header_len(&prefix)?;
    let header_end = 8usize
        .checked_add(header_len)
        .ok_or_else(|| EngineError::ModelError("safetensors header end overflow".into()))?;
    if total_file_bytes < header_end {
        return Err(EngineError::ModelError(format!(
            "safetensors header truncated: expected {header_end} bytes, file has {total_file_bytes}"
        )));
    }

    let mut header_bytes = vec![0u8; header_len];
    file.read_exact(&mut header_bytes).map_err(|e| {
        EngineError::ModelError(format!("failed reading safetensors header: {e}"))
    })?;

    parse_header_json(&header_bytes, header_len, total_file_bytes, true)
}

/// Convert IEEE 754 binary16 bits to `f32`.
#[inline]
fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) as u32) << 31;
    let exp = (bits >> 10) & 0x1f;
    let mant = bits & 0x03ff;

    let out_bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            // Subnormal binary16 -> normal binary32.
            let mut m = mant as u32;
            let mut e: i32 = 127 - 15 + 1;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03ff;
            sign | ((e as u32) << 23) | (m << 13)
        }
    } else if exp == 31 {
        if mant == 0 {
            sign | 0x7f80_0000
        } else {
            // Preserve NaN as quiet NaN.
            sign | 0x7fc0_0000 | ((mant as u32) << 13)
        }
    } else {
        let e = (exp as u32) + (127 - 15);
        sign | (e << 23) | ((mant as u32) << 13)
    };

    f32::from_bits(out_bits)
}

/// Convert Brain Floating Point (`bfloat16`) bits to `f32`.
#[inline]
fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// Load a `.safetensors` file and decode all `F32`, `F16`, and `BF16` tensors into `Vec<f32>`.
pub fn load_safetensors_f32(
    path: impl AsRef<Path>,
) -> Result<(SafetensorsInfo, HashMap<String, Vec<f32>>)> {
    let mut file = File::open(path.as_ref())?;
    let total_file_bytes_u64 = file.metadata()?.len();
    let total_file_bytes = usize::try_from(total_file_bytes_u64)
        .map_err(|_| EngineError::ModelError("safetensors file size overflow".into()))?;

    let mut prefix = [0u8; 8];
    file.read_exact(&mut prefix).map_err(|_| {
        EngineError::ModelError("safetensors file truncated: fewer than 8 bytes".into())
    })?;
    let header_len = read_header_len(&prefix)?;
    let header_end = 8usize
        .checked_add(header_len)
        .ok_or_else(|| EngineError::ModelError("safetensors header end overflow".into()))?;
    if total_file_bytes < header_end {
        return Err(EngineError::ModelError(format!(
            "safetensors header truncated: expected {header_end} bytes, file has {total_file_bytes}"
        )));
    }

    let mut header_bytes = vec![0u8; header_len];
    file.read_exact(&mut header_bytes).map_err(|e| {
        EngineError::ModelError(format!("failed reading safetensors header: {e}"))
    })?;
    let info = parse_header_json(&header_bytes, header_len, total_file_bytes, true)?;

    let data_section_len = total_file_bytes - header_end;
    let mut payload = vec![0u8; data_section_len];
    file.read_exact(&mut payload).map_err(|e| {
        EngineError::ModelError(format!("failed reading safetensors payload: {e}"))
    })?;

    let mut tensors = HashMap::with_capacity(info.tensors.len());
    for meta in &info.tensors {
        let [start, end] = meta.data_offsets;
        let raw = &payload[start..end];
        let values: Vec<f32> = match meta.dtype.as_str() {
            "F32" => raw
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect(),
            "F16" => raw
                .chunks_exact(2)
                .map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                .collect(),
            "BF16" => raw
                .chunks_exact(2)
                .map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                .collect(),
            other => {
                return Err(EngineError::ModelError(format!(
                    "unsupported safetensors dtype '{other}' for tensor '{}'",
                    meta.name
                )));
            }
        };
        tensors.insert(meta.name.clone(), values);
    }

    Ok((info, tensors))
}

/// Deterministic SplitMix64 PRNG for repeatable weight initialization.
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Uniform `f32` in `[-1.0, 1.0)`.
    fn next_sym_f32(&mut self) -> f32 {
        let unit = ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32);
        unit * 2.0 - 1.0
    }

    fn fill_scaled(&mut self, len: usize, scale: f32) -> Vec<f32> {
        let mut v = Vec::with_capacity(len);
        for _ in 0..len {
            v.push(self.next_sym_f32() * scale);
        }
        v
    }
}

/// Weight tensors for a single Llama-style decoder layer.
#[derive(Debug, Clone)]
pub struct TransformerLayerWeights {
    /// `[hidden_size]`
    pub attn_norm: Vec<f32>,
    /// `[num_q_heads * head_dim, hidden_size]`
    pub wq: Vec<f32>,
    /// `[num_kv_heads * head_dim, hidden_size]`
    pub wk: Vec<f32>,
    /// `[num_kv_heads * head_dim, hidden_size]`
    pub wv: Vec<f32>,
    /// `[hidden_size, num_q_heads * head_dim]`
    pub wo: Vec<f32>,
    /// `[hidden_size]`
    pub ffn_norm: Vec<f32>,
    /// `[intermediate_size, hidden_size]`
    pub w_gate: Vec<f32>,
    /// `[intermediate_size, hidden_size]`
    pub w_up: Vec<f32>,
    /// `[hidden_size, intermediate_size]`
    pub w_down: Vec<f32>,
}

impl TransformerLayerWeights {
    fn param_count(&self) -> usize {
        self.attn_norm.len()
            + self.wq.len()
            + self.wk.len()
            + self.wv.len()
            + self.wo.len()
            + self.ffn_norm.len()
            + self.w_gate.len()
            + self.w_up.len()
            + self.w_down.len()
    }
}

/// Pure-Rust `f32` Llama-style GQA Transformer with PagedAttention KV cache support.
#[derive(Debug, Clone)]
pub struct LlamaModel {
    config: ModelConfig,
    /// `[vocab_size, hidden_size]`
    pub embed_tokens: Vec<f32>,
    pub layers: Vec<TransformerLayerWeights>,
    /// `[hidden_size]`
    pub norm: Vec<f32>,
    /// `[vocab_size, hidden_size]` when untied; `None` when tied to `embed_tokens`.
    pub lm_head: Option<Vec<f32>>,
}

impl LlamaModel {
    /// Build a deterministically initialized model from `config` using SplitMix64
    /// Xavier-scaled weights.
    pub fn new_random(config: ModelConfig) -> Result<Self> {
        config.validate()?;
        let mut rng = SplitMix64::new(config.seed);

        let vocab = config.vocab_size;
        let hidden = config.hidden_size;
        let inter = config.intermediate_size;
        let head_dim = config.head_dim();
        let q_dim = config.num_attention_heads * head_dim;
        let kv_dim = config.num_key_value_heads * head_dim;

        let hidden_scale = 1.0f32 / (hidden as f32).sqrt();
        let q_scale = 1.0f32 / (q_dim as f32).sqrt();
        let inter_scale = 1.0f32 / (inter as f32).sqrt();

        let embed_tokens = rng.fill_scaled(vocab * hidden, hidden_scale);

        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for _ in 0..config.num_hidden_layers {
            layers.push(TransformerLayerWeights {
                attn_norm: vec![1.0f32; hidden],
                wq: rng.fill_scaled(q_dim * hidden, hidden_scale),
                wk: rng.fill_scaled(kv_dim * hidden, hidden_scale),
                wv: rng.fill_scaled(kv_dim * hidden, hidden_scale),
                wo: rng.fill_scaled(hidden * q_dim, q_scale),
                ffn_norm: vec![1.0f32; hidden],
                w_gate: rng.fill_scaled(inter * hidden, hidden_scale),
                w_up: rng.fill_scaled(inter * hidden, hidden_scale),
                w_down: rng.fill_scaled(hidden * inter, inter_scale),
            });
        }

        let norm = vec![1.0f32; hidden];
        let lm_head = if config.tie_word_embeddings {
            None
        } else {
            Some(rng.fill_scaled(vocab * hidden, hidden_scale))
        };

        Ok(Self {
            config,
            embed_tokens,
            layers,
            norm,
            lm_head,
        })
    }

    /// Construct a model from `config` (alias for [`Self::new_random`]).
    pub fn from_config(config: ModelConfig) -> Result<Self> {
        Self::new_random(config)
    }

    /// Load HuggingFace Llama-format tensor weights from a `.safetensors` file.
    ///
    /// Supported tensor names:
    /// - `model.embed_tokens.weight`
    /// - `model.layers.{i}.input_layernorm.weight`
    /// - `model.layers.{i}.self_attn.{q,k,v,o}_proj.weight`
    /// - `model.layers.{i}.post_attention_layernorm.weight`
    /// - `model.layers.{i}.mlp.{gate,up,down}_proj.weight`
    /// - `model.norm.weight`
    /// - `lm_head.weight`
    ///
    /// Returns the number of tensors loaded.
    pub fn load_safetensors(&mut self, path: impl AsRef<Path>) -> Result<usize> {
        let (info, mut tensors) = load_safetensors_f32(path)?;
        let shapes: HashMap<String, Vec<usize>> = info
            .tensors
            .into_iter()
            .map(|t| (t.name, t.shape))
            .collect();

        let vocab = self.config.vocab_size;
        let hidden = self.config.hidden_size;
        let inter = self.config.intermediate_size;
        let head_dim = self.config.head_dim();
        let q_dim = self.config.num_attention_heads * head_dim;
        let kv_dim = self.config.num_key_value_heads * head_dim;

        let mut loaded = 0usize;

        fn assign_if_present(
            dst: &mut [f32],
            tensors: &mut HashMap<String, Vec<f32>>,
            shapes: &HashMap<String, Vec<usize>>,
            name: &str,
            expected_shape: &[usize],
            loaded: &mut usize,
        ) -> Result<()> {
            if let Some(data) = tensors.remove(name) {
                if let Some(shape) = shapes.get(name) {
                    if shape.as_slice() != expected_shape {
                        return Err(EngineError::ModelError(format!(
                            "tensor '{name}' shape mismatch: expected {expected_shape:?}, got {shape:?}"
                        )));
                    }
                }
                if data.len() != dst.len() {
                    return Err(EngineError::ModelError(format!(
                        "tensor '{name}' element count mismatch: expected {}, got {}",
                        dst.len(),
                        data.len()
                    )));
                }
                dst.copy_from_slice(&data);
                *loaded += 1;
            }
            Ok(())
        }

        assign_if_present(
            &mut self.embed_tokens,
            &mut tensors,
            &shapes,
            "model.embed_tokens.weight",
            &[vocab, hidden],
            &mut loaded,
        )?;

        for (i, layer) in self.layers.iter_mut().enumerate() {
            assign_if_present(
                &mut layer.attn_norm,
                &mut tensors,
                &shapes,
                &format!("model.layers.{i}.input_layernorm.weight"),
                &[hidden],
                &mut loaded,
            )?;
            assign_if_present(
                &mut layer.wq,
                &mut tensors,
                &shapes,
                &format!("model.layers.{i}.self_attn.q_proj.weight"),
                &[q_dim, hidden],
                &mut loaded,
            )?;
            assign_if_present(
                &mut layer.wk,
                &mut tensors,
                &shapes,
                &format!("model.layers.{i}.self_attn.k_proj.weight"),
                &[kv_dim, hidden],
                &mut loaded,
            )?;
            assign_if_present(
                &mut layer.wv,
                &mut tensors,
                &shapes,
                &format!("model.layers.{i}.self_attn.v_proj.weight"),
                &[kv_dim, hidden],
                &mut loaded,
            )?;
            assign_if_present(
                &mut layer.wo,
                &mut tensors,
                &shapes,
                &format!("model.layers.{i}.self_attn.o_proj.weight"),
                &[hidden, q_dim],
                &mut loaded,
            )?;
            assign_if_present(
                &mut layer.ffn_norm,
                &mut tensors,
                &shapes,
                &format!("model.layers.{i}.post_attention_layernorm.weight"),
                &[hidden],
                &mut loaded,
            )?;
            assign_if_present(
                &mut layer.w_gate,
                &mut tensors,
                &shapes,
                &format!("model.layers.{i}.mlp.gate_proj.weight"),
                &[inter, hidden],
                &mut loaded,
            )?;
            assign_if_present(
                &mut layer.w_up,
                &mut tensors,
                &shapes,
                &format!("model.layers.{i}.mlp.up_proj.weight"),
                &[inter, hidden],
                &mut loaded,
            )?;
            assign_if_present(
                &mut layer.w_down,
                &mut tensors,
                &shapes,
                &format!("model.layers.{i}.mlp.down_proj.weight"),
                &[hidden, inter],
                &mut loaded,
            )?;
        }

        assign_if_present(
            &mut self.norm,
            &mut tensors,
            &shapes,
            "model.norm.weight",
            &[hidden],
            &mut loaded,
        )?;

        if let Some(lm_data) = tensors.remove("lm_head.weight") {
            let expected_shape = [vocab, hidden];
            if let Some(shape) = shapes.get("lm_head.weight") {
                if shape.as_slice() != expected_shape {
                    return Err(EngineError::ModelError(format!(
                        "tensor 'lm_head.weight' shape mismatch: expected {expected_shape:?}, got {shape:?}"
                    )));
                }
            }
            if lm_data.len() != vocab * hidden {
                return Err(EngineError::ModelError(format!(
                    "tensor 'lm_head.weight' element count mismatch: expected {}, got {}",
                    vocab * hidden,
                    lm_data.len()
                )));
            }
            self.lm_head = Some(lm_data);
            loaded += 1;
        }

        if loaded == 0 {
            return Err(EngineError::ModelError(
                "no matching Llama tensors found in safetensors file".into(),
            ));
        }

        Ok(loaded)
    }

    pub fn config(&self) -> &ModelConfig {
        &self.config
    }

    /// Total number of scalar parameters held by this model.
    pub fn num_parameters(&self) -> usize {
        let layer_params: usize = self.layers.iter().map(TransformerLayerWeights::param_count).sum();
        let lm_head_params = self.lm_head.as_ref().map_or(0, Vec::len);
        self.embed_tokens.len() + layer_params + self.norm.len() + lm_head_params
    }

    /// Run a scheduled prefill, chunked-prefill, or decode slice for a single sequence.
    ///
    /// Writes computed K/V vectors into `kv_cache` using `scheduled.block_table` and
    /// computes causal PagedAttention for every token position in
    /// `scheduled.start_pos .. scheduled.start_pos + scheduled.num_scheduled_tokens`.
    /// When `scheduled.compute_logits` is true, returns the final token's logits
    /// (`Vec<f32>` of length `vocab_size`).
    pub fn forward_sequence(
        &self,
        scheduled: &ScheduledSeq,
        kv_cache: &mut KvCachePool,
    ) -> Result<Option<Vec<f32>>> {
        let n = scheduled.num_scheduled_tokens;
        if n > scheduled.token_ids.len() {
            return Err(EngineError::InvalidInput(format!(
                "num_scheduled_tokens ({n}) exceeds token_ids length ({})",
                scheduled.token_ids.len()
            )));
        }
        if n == 0 {
            return Ok(None);
        }

        let end_pos = scheduled
            .start_pos
            .checked_add(n)
            .ok_or_else(|| EngineError::InvalidInput("sequence position overflow".into()))?;
        if end_pos > self.config.max_position_embeddings {
            return Err(EngineError::InvalidInput(format!(
                "sequence end position ({end_pos}) exceeds max_position_embeddings ({})",
                self.config.max_position_embeddings
            )));
        }

        let hidden = self.config.hidden_size;
        let inter = self.config.intermediate_size;
        let num_q_heads = self.config.num_attention_heads;
        let num_kv_heads = self.config.num_key_value_heads;
        let head_dim = self.config.head_dim();
        let q_dim = num_q_heads * head_dim;
        let kv_dim = num_kv_heads * head_dim;

        if kv_cache.num_layers() != self.config.num_hidden_layers
            || kv_cache.num_kv_heads() != num_kv_heads
            || kv_cache.head_dim() != head_dim
        {
            return Err(EngineError::ModelError(
                "kv_cache dimensions do not match model config".into(),
            ));
        }

        let block_size = kv_cache.block_size();
        let needed_blocks = end_pos.div_ceil(block_size);
        if scheduled.block_table.len() < needed_blocks {
            return Err(EngineError::InvalidInput(format!(
                "block_table has {} blocks, need at least {needed_blocks} for end_pos={end_pos}",
                scheduled.block_table.len()
            )));
        }
        for &blk in &scheduled.block_table[..needed_blocks] {
            if (blk as usize) >= kv_cache.num_gpu_blocks() {
                return Err(EngineError::InvalidInput(format!(
                    "physical block_id {blk} out of bounds (num_gpu_blocks={})",
                    kv_cache.num_gpu_blocks()
                )));
            }
        }

        let mut x = vec![0.0f32; hidden];
        let mut normed = vec![0.0f32; hidden];
        let mut q = vec![0.0f32; q_dim];
        let mut k = vec![0.0f32; kv_dim];
        let mut v = vec![0.0f32; kv_dim];
        let mut attn_out = vec![0.0f32; q_dim];
        let mut proj_out = vec![0.0f32; hidden];
        let mut gate = vec![0.0f32; inter];
        let mut up = vec![0.0f32; inter];

        for (offset, &token_id) in scheduled.token_ids[..n].iter().enumerate() {
            let tid = token_id as usize;
            if tid >= self.config.vocab_size {
                return Err(EngineError::InvalidInput(format!(
                    "token_id {tid} out of bounds (vocab_size={})",
                    self.config.vocab_size
                )));
            }

            let pos = scheduled.start_pos + offset;
            let block_id = scheduled.block_table[pos / block_size];
            let slot_offset = pos % block_size;

            x.copy_from_slice(&self.embed_tokens[tid * hidden..(tid + 1) * hidden]);

            for (layer_idx, layer) in self.layers.iter().enumerate() {
                // Attention sub-layer.
                rms_norm(&mut normed, &x, &layer.attn_norm, self.config.rms_norm_eps);
                matvec(&mut q, &layer.wq, &normed, q_dim, hidden);
                matvec(&mut k, &layer.wk, &normed, kv_dim, hidden);
                matvec(&mut v, &layer.wv, &normed, kv_dim, hidden);

                rope_inplace(&mut q, num_q_heads, head_dim, pos, self.config.rope_theta);
                rope_inplace(&mut k, num_kv_heads, head_dim, pos, self.config.rope_theta);

                for kvh in 0..num_kv_heads {
                    let ks = &k[kvh * head_dim..(kvh + 1) * head_dim];
                    let vs = &v[kvh * head_dim..(kvh + 1) * head_dim];
                    kv_cache.write_kv(layer_idx, block_id, slot_offset, kvh, ks, vs);
                }

                paged_attention_token(
                    &mut attn_out,
                    &q,
                    kv_cache,
                    layer_idx,
                    &scheduled.block_table,
                    pos + 1,
                    num_q_heads,
                    num_kv_heads,
                    head_dim,
                );

                matvec(&mut proj_out, &layer.wo, &attn_out, hidden, q_dim);
                for (xi, &pi) in x.iter_mut().zip(proj_out.iter()) {
                    *xi += pi;
                }

                // SwiGLU FFN sub-layer.
                rms_norm(&mut normed, &x, &layer.ffn_norm, self.config.rms_norm_eps);
                matvec(&mut gate, &layer.w_gate, &normed, inter, hidden);
                matvec(&mut up, &layer.w_up, &normed, inter, hidden);
                swiglu_inplace(&mut gate, &up);
                matvec(&mut proj_out, &layer.w_down, &gate, hidden, inter);
                for (xi, &pi) in x.iter_mut().zip(proj_out.iter()) {
                    *xi += pi;
                }
            }
        }

        if scheduled.compute_logits {
            rms_norm(&mut normed, &x, &self.norm, self.config.rms_norm_eps);
            let mut logits = vec![0.0f32; self.config.vocab_size];
            let head_weight = self.lm_head.as_deref().unwrap_or(&self.embed_tokens);
            matvec(
                &mut logits,
                head_weight,
                &normed,
                self.config.vocab_size,
                hidden,
            );
            Ok(Some(logits))
        } else {
            Ok(None)
        }
    }

    /// Execute a batch of scheduled sequences sequentially against the shared paged KV pool,
    /// returning `(seq_id, logits)` for every sequence with `compute_logits == true`.
    pub fn forward_batch(
        &self,
        scheduled: &[ScheduledSeq],
        kv_cache: &mut KvCachePool,
    ) -> Result<Vec<(SeqId, Vec<f32>)>> {
        let mut outputs = Vec::new();
        for seq in scheduled {
            if let Some(logits) = self.forward_sequence(seq, kv_cache)? {
                outputs.push((seq.seq_id, logits));
            }
        }
        Ok(outputs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::CacheConfig;
    use crate::types::BlockId;
    use std::path::PathBuf;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_safetensors_path(label: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!(
            "vllm_rs_test_{label}_{}_{nanos}.safetensors",
            std::process::id()
        ))
    }

    fn f32_to_f16_bits(val: f32) -> u16 {
        let bits = val.to_bits();
        let sign = ((bits >> 31) & 1) as u16;
        let exp = ((bits >> 23) & 0xff) as i32;
        let mant = bits & 0x007f_ffff;
        if exp == 0 {
            return sign << 15;
        }
        if exp == 255 {
            return (sign << 15) | (0x1f << 10) | if mant != 0 { 0x0200 } else { 0 };
        }
        let half_exp = exp - 127 + 15;
        if half_exp >= 31 {
            return (sign << 15) | (0x1f << 10);
        }
        if half_exp <= 0 {
            if half_exp < -10 {
                return sign << 15;
            }
            let shifted = (mant | 0x0080_0000) >> (14 - half_exp);
            return (sign << 15) | (shifted as u16);
        }
        (sign << 15) | ((half_exp as u16) << 10) | ((mant >> 13) as u16)
    }

    fn f32_to_bf16_bits(val: f32) -> u16 {
        (val.to_bits() >> 16) as u16
    }

    fn build_safetensors_bytes(header_json: &str, payload: &[u8]) -> Vec<u8> {
        let header_bytes = header_json.as_bytes();
        let mut out = Vec::with_capacity(8 + header_bytes.len() + payload.len());
        out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(header_bytes);
        out.extend_from_slice(payload);
        out
    }

    #[test]
    fn safetensors_f32_f16_bf16_roundtrip_and_model_load() {
        let cfg = ModelConfig {
            name: "test-tiny".into(),
            vocab_size: 8,
            hidden_size: 4,
            intermediate_size: 6,
            num_hidden_layers: 1,
            num_attention_heads: 2,
            num_key_value_heads: 2,
            max_position_embeddings: 16,
            ..ModelConfig::tiny()
        };

        let norm_f32: Vec<f32> = vec![1.0, 2.0, -0.5, 0.25];
        let attn_norm_f16: Vec<f32> = vec![1.5, -2.0, 0.5, 0.125];
        let ffn_norm_bf16: Vec<f32> = vec![0.75, -1.25, 2.5, 0.0];

        let mut payload = Vec::new();
        let s0 = 0usize;
        for &v in &norm_f32 {
            payload.extend_from_slice(&v.to_le_bytes());
        }
        let e0 = payload.len();

        let s1 = payload.len();
        for &v in &attn_norm_f16 {
            payload.extend_from_slice(&f32_to_f16_bits(v).to_le_bytes());
        }
        let e1 = payload.len();

        let s2 = payload.len();
        for &v in &ffn_norm_bf16 {
            payload.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
        }
        let e2 = payload.len();

        let header = format!(
            r#"{{"__metadata__":{{"format":"pt"}},"model.norm.weight":{{"dtype":"F32","shape":[4],"data_offsets":[{s0},{e0}]}},"model.layers.0.input_layernorm.weight":{{"dtype":"F16","shape":[4],"data_offsets":[{s1},{e1}]}},"model.layers.0.post_attention_layernorm.weight":{{"dtype":"BF16","shape":[4],"data_offsets":[{s2},{e2}]}}}}"#
        );
        let file_bytes = build_safetensors_bytes(&header, &payload);

        let parsed = parse_safetensors_header(&file_bytes).unwrap();
        assert_eq!(parsed.metadata.get("format").map(String::as_str), Some("pt"));
        assert_eq!(parsed.tensors.len(), 3);

        // Header-only parse should also succeed.
        let header_only = &file_bytes[..8 + parsed.header_len];
        assert_eq!(
            parse_safetensors_header(header_only).unwrap().tensors.len(),
            3
        );

        let path = temp_safetensors_path("roundtrip");
        std::fs::write(&path, &file_bytes).unwrap();

        let info = inspect_safetensors_file(&path).unwrap();
        assert_eq!(info.total_file_bytes, file_bytes.len());

        let (_info, map) = load_safetensors_f32(&path).unwrap();
        assert_eq!(map["model.norm.weight"], norm_f32);
        for (a, b) in map["model.layers.0.input_layernorm.weight"]
            .iter()
            .zip(&attn_norm_f16)
        {
            assert!((a - b).abs() < 1e-3);
        }
        for (a, b) in map["model.layers.0.post_attention_layernorm.weight"]
            .iter()
            .zip(&ffn_norm_bf16)
        {
            assert!((a - b).abs() < 1e-2);
        }

        let mut model = LlamaModel::new_random(cfg).unwrap();
        let loaded = model.load_safetensors(&path).unwrap();
        assert_eq!(loaded, 3);
        assert_eq!(model.norm, norm_f32);
        assert_eq!(model.layers[0].attn_norm, attn_norm_f16);
        assert_eq!(model.layers[0].ffn_norm, ffn_norm_bf16);

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn safetensors_rejects_malformed_and_truncated_headers() {
        // Fewer than 8 bytes.
        assert!(parse_safetensors_header(&[1, 2, 3]).is_err());

        // Zero header length.
        assert!(parse_safetensors_header(&0u64.to_le_bytes()).is_err());

        // Huge header length.
        let huge = (MAX_SAFETENSORS_HEADER_BYTES as u64 + 1).to_le_bytes();
        assert!(parse_safetensors_header(&huge).is_err());

        // Truncated header.
        let mut trunc = Vec::new();
        trunc.extend_from_slice(&50u64.to_le_bytes());
        trunc.extend_from_slice(b"{}");
        assert!(parse_safetensors_header(&trunc).is_err());

        // Out-of-bounds tensor offsets in file.
        let bad_header = r#"{"w":{"dtype":"F32","shape":[4],"data_offsets":[0,16]}}"#;
        let bytes = build_safetensors_bytes(bad_header, &[0u8; 4]);
        assert!(parse_safetensors_header(&bytes).is_err());

        let path = temp_safetensors_path("truncated_payload");
        std::fs::write(&path, &bytes).unwrap();
        assert!(inspect_safetensors_file(&path).is_err());
        assert!(load_safetensors_f32(&path).is_err());
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn llama_prefill_matches_incremental_decode_and_chunked_prefill() {
        let cfg = ModelConfig::tiny();
        let model = LlamaModel::from_config(cfg.clone()).unwrap();
        assert!(model.num_parameters() > 0);

        let cache_cfg = CacheConfig {
            block_size: 4,
            num_gpu_blocks: 16,
            num_swap_blocks: 4,
            enable_prefix_caching: false,
        };

        let prompt: Vec<u32> = vec![1, 5, 12, 33, 7, 19, 24, 9, 41];
        let block_table: Vec<BlockId> = vec![7, 2, 11]; // non-contiguous blocks

        // 1. Full single-shot prefill.
        let mut kv_prefill = KvCachePool::new(&cfg, &cache_cfg);
        let full_sched = ScheduledSeq {
            seq_id: 1,
            request_id: "r1".into(),
            token_ids: prompt.clone(),
            start_pos: 0,
            num_scheduled_tokens: prompt.len(),
            block_table: block_table.clone(),
            is_prefill: true,
            compute_logits: true,
            is_prefix_cache_hit: false,
            num_cached_tokens: 0,
        };
        let prefill_logits = model
            .forward_sequence(&full_sched, &mut kv_prefill)
            .unwrap()
            .expect("logits expected");

        // 2. Token-by-token incremental decode.
        let mut kv_decode = KvCachePool::new(&cfg, &cache_cfg);
        let mut decode_logits = None;
        for (pos, &tok) in prompt.iter().enumerate() {
            let step = ScheduledSeq {
                seq_id: 2,
                request_id: "r2".into(),
                token_ids: vec![tok],
                start_pos: pos,
                num_scheduled_tokens: 1,
                block_table: block_table.clone(),
                is_prefill: pos + 1 < prompt.len(),
                compute_logits: pos + 1 == prompt.len(),
                is_prefix_cache_hit: false,
                num_cached_tokens: 0,
            };
            decode_logits = model.forward_sequence(&step, &mut kv_decode).unwrap();
        }
        let decode_logits = decode_logits.expect("final decode logits expected");

        // 3. Chunked prefill (split 0..5 without logits, then 5..9 with logits).
        let mut kv_chunk = KvCachePool::new(&cfg, &cache_cfg);
        let chunk1 = ScheduledSeq {
            seq_id: 3,
            request_id: "r3".into(),
            token_ids: prompt[..5].to_vec(),
            start_pos: 0,
            num_scheduled_tokens: 5,
            block_table: block_table.clone(),
            is_prefill: true,
            compute_logits: false,
            is_prefix_cache_hit: false,
            num_cached_tokens: 0,
        };
        assert!(model
            .forward_sequence(&chunk1, &mut kv_chunk)
            .unwrap()
            .is_none());
        let chunk2 = ScheduledSeq {
            seq_id: 3,
            request_id: "r3".into(),
            token_ids: prompt[5..].to_vec(),
            start_pos: 5,
            num_scheduled_tokens: prompt.len() - 5,
            block_table: block_table.clone(),
            is_prefill: true,
            compute_logits: true,
            is_prefix_cache_hit: false,
            num_cached_tokens: 0,
        };
        let chunk_logits = model
            .forward_sequence(&chunk2, &mut kv_chunk)
            .unwrap()
            .expect("chunk2 logits expected");

        assert_eq!(prefill_logits.len(), cfg.vocab_size);
        for i in 0..cfg.vocab_size {
            assert!(prefill_logits[i].is_finite());
            assert!(
                (prefill_logits[i] - decode_logits[i]).abs() < 1e-4,
                "prefill vs decode mismatch at {i}: {} vs {}",
                prefill_logits[i],
                decode_logits[i]
            );
            assert!(
                (prefill_logits[i] - chunk_logits[i]).abs() < 1e-4,
                "prefill vs chunked mismatch at {i}: {} vs {}",
                prefill_logits[i],
                chunk_logits[i]
            );
        }

        // Verify forward_batch filters only sequences with compute_logits == true.
        let mut kv_batch = KvCachePool::new(&cfg, &cache_cfg);
        let batch_out = model
            .forward_batch(&[chunk1, full_sched], &mut kv_batch)
            .unwrap();
        assert_eq!(batch_out.len(), 1);
        assert_eq!(batch_out[0].0, 1);
        assert_eq!(batch_out[0].1.len(), cfg.vocab_size);
    }
}
