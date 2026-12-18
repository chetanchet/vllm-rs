use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::types::{EngineError, PreemptionMode, Result, TokenId};

/// Model architecture configuration (Llama-style GQA Transformer).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelConfig {
    pub name: String,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub max_position_embeddings: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub tie_word_embeddings: bool,
    pub bos_token_id: TokenId,
    pub eos_token_id: TokenId,
    pub pad_token_id: TokenId,
    #[serde(default)]
    pub weights_path: Option<String>,
    #[serde(default)]
    pub tokenizer_path: Option<String>,
    #[serde(default = "default_seed")]
    pub seed: u64,
}

fn default_seed() -> u64 {
    42
}

impl Default for ModelConfig {
    fn default() -> Self {
        Self::tiny()
    }
}

impl ModelConfig {
    /// Tiny deterministic model preset for fast CPU execution and tests.
    pub fn tiny() -> Self {
        Self {
            name: "vllm-rs-tiny".to_string(),
            vocab_size: 512,
            hidden_size: 64,
            intermediate_size: 192,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            max_position_embeddings: 512,
            rms_norm_eps: 1e-5,
            rope_theta: 10_000.0,
            tie_word_embeddings: true,
            bos_token_id: 1,
            eos_token_id: 2,
            pad_token_id: 0,
            weights_path: None,
            tokenizer_path: None,
            seed: 42,
        }
    }

    /// Small preset suitable for local benchmarks on modest CPUs.
    pub fn small() -> Self {
        Self {
            name: "vllm-rs-small".to_string(),
            vocab_size: 2048,
            hidden_size: 128,
            intermediate_size: 384,
            num_hidden_layers: 4,
            num_attention_heads: 8,
            num_key_value_heads: 2,
            max_position_embeddings: 1024,
            rms_norm_eps: 1e-5,
            rope_theta: 10_000.0,
            tie_word_embeddings: true,
            bos_token_id: 1,
            eos_token_id: 2,
            pad_token_id: 0,
            weights_path: None,
            tokenizer_path: None,
            seed: 42,
        }
    }

    /// Per-head embedding dimension.
    pub fn head_dim(&self) -> usize {
        if self.num_attention_heads == 0 {
            0
        } else {
            self.hidden_size / self.num_attention_heads
        }
    }

    /// Number of query heads sharing each KV head (for Grouped-Query Attention).
    pub fn kv_group_size(&self) -> usize {
        if self.num_key_value_heads == 0 {
            0
        } else {
            self.num_attention_heads / self.num_key_value_heads
        }
    }

    /// Load a `ModelConfig` from a JSON file.
    pub fn from_json_file(path: impl AsRef<Path>) -> Result<Self> {
        let data = std::fs::read_to_string(path.as_ref())?;
        let cfg: Self = serde_json::from_str(&data)?;
        cfg.validate()?;
        Ok(cfg)
    }

    /// Validate architectural invariants.
    pub fn validate(&self) -> Result<()> {
        if self.name.trim().is_empty() {
            return Err(EngineError::InvalidConfig("model name must not be empty".into()));
        }
        if self.vocab_size == 0 {
            return Err(EngineError::InvalidConfig("vocab_size must be > 0".into()));
        }
        if self.hidden_size == 0 {
            return Err(EngineError::InvalidConfig("hidden_size must be > 0".into()));
        }
        if self.intermediate_size == 0 {
            return Err(EngineError::InvalidConfig("intermediate_size must be > 0".into()));
        }
        if self.num_hidden_layers == 0 {
            return Err(EngineError::InvalidConfig("num_hidden_layers must be > 0".into()));
        }
        if self.num_attention_heads == 0 {
            return Err(EngineError::InvalidConfig("num_attention_heads must be > 0".into()));
        }
        if self.num_key_value_heads == 0 {
            return Err(EngineError::InvalidConfig("num_key_value_heads must be > 0".into()));
        }
        if self.hidden_size % self.num_attention_heads != 0 {
            return Err(EngineError::InvalidConfig(format!(
                "hidden_size ({}) must be divisible by num_attention_heads ({})",
                self.hidden_size, self.num_attention_heads
            )));
        }
        if self.num_attention_heads % self.num_key_value_heads != 0 {
            return Err(EngineError::InvalidConfig(format!(
                "num_attention_heads ({}) must be divisible by num_key_value_heads ({})",
                self.num_attention_heads, self.num_key_value_heads
            )));
        }
        if self.head_dim() % 2 != 0 {
            return Err(EngineError::InvalidConfig(format!(
                "head_dim ({}) must be even for RoPE",
                self.head_dim()
            )));
        }
        if self.max_position_embeddings == 0 {
            return Err(EngineError::InvalidConfig(
                "max_position_embeddings must be > 0".into(),
            ));
        }
        if !self.rms_norm_eps.is_finite() || self.rms_norm_eps <= 0.0 {
            return Err(EngineError::InvalidConfig(
                "rms_norm_eps must be finite and > 0".into(),
            ));
        }
        if !self.rope_theta.is_finite() || self.rope_theta <= 0.0 {
            return Err(EngineError::InvalidConfig(
                "rope_theta must be finite and > 0".into(),
            ));
        }
        if (self.bos_token_id as usize) >= self.vocab_size {
            return Err(EngineError::InvalidConfig(
                "bos_token_id must be < vocab_size".into(),
            ));
        }
        if (self.eos_token_id as usize) >= self.vocab_size {
            return Err(EngineError::InvalidConfig(
                "eos_token_id must be < vocab_size".into(),
            ));
        }
        if (self.pad_token_id as usize) >= self.vocab_size {
            return Err(EngineError::InvalidConfig(
                "pad_token_id must be < vocab_size".into(),
            ));
        }
        Ok(())
    }
}

/// PagedAttention KV cache allocator configuration.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CacheConfig {
    pub block_size: usize,
    pub num_gpu_blocks: usize,
    pub num_swap_blocks: usize,
    pub enable_prefix_caching: bool,
}

impl Default for CacheConfig {
    fn default() -> Self {
        Self {
            block_size: 16,
            num_gpu_blocks: 128,
            num_swap_blocks: 64,
            enable_prefix_caching: true,
        }
    }
}

impl CacheConfig {
    pub fn validate(&self) -> Result<()> {
        if self.block_size == 0 {
            return Err(EngineError::InvalidConfig("block_size must be > 0".into()));
        }
        if self.num_gpu_blocks == 0 {
            return Err(EngineError::InvalidConfig("num_gpu_blocks must be > 0".into()));
        }
        Ok(())
    }
}

/// Continuous batching scheduler configuration.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SchedulerConfig {
    pub max_num_seqs: usize,
    pub max_num_batched_tokens: usize,
    pub max_model_len: usize,
    pub enable_chunked_prefill: bool,
    pub preemption_mode: PreemptionMode,
}

impl Default for SchedulerConfig {
    fn default() -> Self {
        Self {
            max_num_seqs: 16,
            max_num_batched_tokens: 256,
            max_model_len: 512,
            enable_chunked_prefill: true,
            preemption_mode: PreemptionMode::Recompute,
        }
    }
}

impl SchedulerConfig {
    pub fn validate(&self) -> Result<()> {
        if self.max_num_seqs == 0 {
            return Err(EngineError::InvalidConfig("max_num_seqs must be > 0".into()));
        }
        if self.max_num_batched_tokens == 0 {
            return Err(EngineError::InvalidConfig(
                "max_num_batched_tokens must be > 0".into(),
            ));
        }
        if self.max_model_len == 0 {
            return Err(EngineError::InvalidConfig("max_model_len must be > 0".into()));
        }
        Ok(())
    }
}

/// HTTP server configuration.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ServerConfig {
    pub host: String,
    pub port: u16,
    pub max_connections: usize,
    #[serde(default)]
    pub api_key: Option<String>,
    #[serde(default = "default_request_timeout_ms")]
    pub request_timeout_ms: u64,
}

fn default_request_timeout_ms() -> u64 {
    60_000
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            host: "127.0.0.1".to_string(),
            port: 8000,
            max_connections: 64,
            api_key: None,
            request_timeout_ms: default_request_timeout_ms(),
        }
    }
}

impl ServerConfig {
    pub fn bind_addr(&self) -> String {
        format!("{}:{}", self.host, self.port)
    }

    pub fn validate(&self) -> Result<()> {
        if self.host.trim().is_empty() {
            return Err(EngineError::InvalidConfig("server host must not be empty".into()));
        }
        if self.max_connections == 0 {
            return Err(EngineError::InvalidConfig("max_connections must be > 0".into()));
        }
        Ok(())
    }
}

/// Top-level engine configuration combining model, KV cache, scheduler, and server settings.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EngineConfig {
    pub model: ModelConfig,
    pub cache: CacheConfig,
    pub scheduler: SchedulerConfig,
    pub server: ServerConfig,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self::tiny()
    }
}

impl EngineConfig {
    /// Complete tiny configuration ready for instant local execution and tests.
    pub fn tiny() -> Self {
        let model = ModelConfig::tiny();
        let scheduler = SchedulerConfig {
            max_model_len: model.max_position_embeddings,
            ..SchedulerConfig::default()
        };
        Self {
            model,
            cache: CacheConfig::default(),
            scheduler,
            server: ServerConfig::default(),
        }
    }

    pub fn validate(&self) -> Result<()> {
        self.model.validate()?;
        self.cache.validate()?;
        self.scheduler.validate()?;
        self.server.validate()?;
        if self.scheduler.max_model_len > self.model.max_position_embeddings {
            return Err(EngineError::InvalidConfig(format!(
                "scheduler.max_model_len ({}) exceeds model.max_position_embeddings ({})",
                self.scheduler.max_model_len, self.model.max_position_embeddings
            )));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tiny_config_is_valid() {
        let cfg = EngineConfig::tiny();
        assert!(cfg.validate().is_ok());
        assert_eq!(cfg.model.head_dim(), 16);
        assert_eq!(cfg.model.kv_group_size(), 2);
        assert_eq!(cfg.server.bind_addr(), "127.0.0.1:8000");
    }

    #[test]
    fn invalid_attention_dims_fail() {
        let mut cfg = EngineConfig::tiny();
        cfg.model.num_attention_heads = 3;
        assert!(cfg.validate().is_err());

        let mut cfg = EngineConfig::tiny();
        cfg.model.num_key_value_heads = 3;
        assert!(cfg.validate().is_err());
    }

    #[test]
    fn max_model_len_cannot_exceed_position_embeddings() {
        let mut cfg = EngineConfig::tiny();
        cfg.scheduler.max_model_len = cfg.model.max_position_embeddings + 1;
        assert!(cfg.validate().is_err());
    }
}
