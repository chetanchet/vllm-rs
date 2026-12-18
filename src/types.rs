use std::fmt;
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

pub type TokenId = u32;
pub type SeqId = u64;
pub type BlockId = u32;
pub type RequestId = String;
pub type BlockHash = u64;

/// Current wall-clock timestamp in milliseconds since the Unix epoch.
pub fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/// Strategy used by the scheduler when KV cache blocks run low.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum PreemptionMode {
    #[default]
    Recompute,
    Swap,
}

/// Lifecycle state of an individual sequence.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SequenceStatus {
    Waiting,
    Running,
    Swapped,
    FinishedStopped,
    FinishedLengthCapped,
    FinishedAborted,
}

impl SequenceStatus {
    pub fn is_finished(&self) -> bool {
        matches!(
            self,
            Self::FinishedStopped | Self::FinishedLengthCapped | Self::FinishedAborted
        )
    }
}

/// Reason a sequence finished generating.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FinishReason {
    Stop,
    Length,
    Abort,
}

impl FinishReason {
    pub fn as_openai_str(&self) -> &'static str {
        match self {
            Self::Stop => "stop",
            Self::Length => "length",
            Self::Abort => "stop",
        }
    }
}

/// Single chat message for chat template formatting and `/v1/chat/completions`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

/// Sampling parameters controlling token selection.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SamplingParams {
    #[serde(default = "default_max_tokens")]
    pub max_tokens: usize,
    #[serde(default)]
    pub temperature: f32,
    #[serde(default = "default_top_p")]
    pub top_p: f32,
    #[serde(default)]
    pub top_k: usize,
    #[serde(default)]
    pub min_p: f32,
    #[serde(default = "default_repetition_penalty")]
    pub repetition_penalty: f32,
    #[serde(default)]
    pub presence_penalty: f32,
    #[serde(default)]
    pub frequency_penalty: f32,
    #[serde(default)]
    pub stop_token_ids: Vec<TokenId>,
    #[serde(default)]
    pub stop_strings: Vec<String>,
    #[serde(default)]
    pub seed: Option<u64>,
    #[serde(default)]
    pub ignore_eos: bool,
    #[serde(default = "default_n")]
    pub n: usize,
}

fn default_max_tokens() -> usize {
    64
}

fn default_top_p() -> f32 {
    1.0
}

fn default_repetition_penalty() -> f32 {
    1.0
}

fn default_n() -> usize {
    1
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            max_tokens: default_max_tokens(),
            temperature: 0.0,
            top_p: default_top_p(),
            top_k: 0,
            min_p: 0.0,
            repetition_penalty: default_repetition_penalty(),
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            stop_token_ids: Vec::new(),
            stop_strings: Vec::new(),
            seed: None,
            ignore_eos: false,
            n: 1,
        }
    }
}

impl SamplingParams {
    /// Deterministic greedy decoding with the given `max_tokens`.
    pub fn greedy(max_tokens: usize) -> Self {
        Self {
            max_tokens,
            temperature: 0.0,
            ..Self::default()
        }
    }

    pub fn is_greedy(&self) -> bool {
        self.temperature <= 1e-6
    }

    pub fn validate(&self) -> Result<()> {
        if self.max_tokens == 0 {
            return Err(EngineError::InvalidInput("max_tokens must be > 0".into()));
        }
        if !self.temperature.is_finite() || self.temperature < 0.0 {
            return Err(EngineError::InvalidInput(
                "temperature must be finite and >= 0.0".into(),
            ));
        }
        if !self.top_p.is_finite() || self.top_p <= 0.0 || self.top_p > 1.0 {
            return Err(EngineError::InvalidInput(
                "top_p must be in (0.0, 1.0]".into(),
            ));
        }
        if !self.min_p.is_finite() || self.min_p < 0.0 || self.min_p > 1.0 {
            return Err(EngineError::InvalidInput(
                "min_p must be in [0.0, 1.0]".into(),
            ));
        }
        if !self.repetition_penalty.is_finite() || self.repetition_penalty <= 0.0 {
            return Err(EngineError::InvalidInput(
                "repetition_penalty must be finite and > 0.0".into(),
            ));
        }
        if !self.presence_penalty.is_finite() {
            return Err(EngineError::InvalidInput(
                "presence_penalty must be finite".into(),
            ));
        }
        if !self.frequency_penalty.is_finite() {
            return Err(EngineError::InvalidInput(
                "frequency_penalty must be finite".into(),
            ));
        }
        if self.n == 0 {
            return Err(EngineError::InvalidInput("n must be >= 1".into()));
        }
        Ok(())
    }
}

/// An individual token sequence tracked across KV cache blocks and scheduler queues.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Sequence {
    pub seq_id: SeqId,
    pub request_id: RequestId,
    pub prompt_token_ids: Vec<TokenId>,
    pub output_token_ids: Vec<TokenId>,
    /// Logical block index -> physical GPU block id.
    pub block_table: Vec<BlockId>,
    /// Number of tokens whose KV entries are already computed in the cache.
    pub num_computed_tokens: usize,
    /// Number of prompt tokens satisfied via automatic prefix caching.
    pub num_prefix_cached_tokens: usize,
    pub status: SequenceStatus,
    pub finish_reason: Option<FinishReason>,
    pub arrival_time_ms: u64,
    pub first_token_time_ms: Option<u64>,
    pub finish_time_ms: Option<u64>,
    pub preemption_count: usize,
    pub priority: i32,
}

impl Sequence {
    pub fn new(
        seq_id: SeqId,
        request_id: RequestId,
        prompt_token_ids: Vec<TokenId>,
        arrival_time_ms: u64,
    ) -> Self {
        Self {
            seq_id,
            request_id,
            prompt_token_ids,
            output_token_ids: Vec::new(),
            block_table: Vec::new(),
            num_computed_tokens: 0,
            num_prefix_cached_tokens: 0,
            status: SequenceStatus::Waiting,
            finish_reason: None,
            arrival_time_ms,
            first_token_time_ms: None,
            finish_time_ms: None,
            preemption_count: 0,
            priority: 0,
        }
    }

    pub fn prompt_len(&self) -> usize {
        self.prompt_token_ids.len()
    }

    pub fn output_len(&self) -> usize {
        self.output_token_ids.len()
    }

    pub fn total_len(&self) -> usize {
        self.prompt_token_ids.len() + self.output_token_ids.len()
    }

    pub fn all_token_ids(&self) -> Vec<TokenId> {
        let mut all = Vec::with_capacity(self.total_len());
        all.extend_from_slice(&self.prompt_token_ids);
        all.extend_from_slice(&self.output_token_ids);
        all
    }

    pub fn token_at(&self, index: usize) -> Option<TokenId> {
        if index < self.prompt_token_ids.len() {
            Some(self.prompt_token_ids[index])
        } else {
            self.output_token_ids
                .get(index - self.prompt_token_ids.len())
                .copied()
        }
    }

    pub fn append_token(&mut self, token_id: TokenId) {
        self.output_token_ids.push(token_id);
    }

    pub fn is_prefill(&self) -> bool {
        self.num_computed_tokens < self.prompt_token_ids.len()
    }

    pub fn is_finished(&self) -> bool {
        self.status.is_finished()
    }

    pub fn num_uncomputed_tokens(&self) -> usize {
        self.total_len().saturating_sub(self.num_computed_tokens)
    }

    /// Reset KV state so the sequence can be recomputed after preemption.
    pub fn reset_for_recompute(&mut self) {
        self.num_computed_tokens = 0;
        self.num_prefix_cached_tokens = 0;
        self.block_table.clear();
        self.status = SequenceStatus::Waiting;
        self.preemption_count += 1;
    }
}

/// Group of sequences belonging to the same user request.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SequenceGroup {
    pub request_id: RequestId,
    pub prompt: String,
    pub prompt_token_ids: Vec<TokenId>,
    pub sampling_params: SamplingParams,
    pub arrival_time_ms: u64,
    pub seqs: Vec<Sequence>,
    pub stream: bool,
    pub stop_matched: bool,
}

pub type Request = SequenceGroup;

impl SequenceGroup {
    pub fn new(
        request_id: RequestId,
        prompt: String,
        prompt_token_ids: Vec<TokenId>,
        sampling_params: SamplingParams,
        seq_id: SeqId,
        arrival_time_ms: u64,
        stream: bool,
    ) -> Self {
        let seq = Sequence::new(seq_id, request_id.clone(), prompt_token_ids.clone(), arrival_time_ms);
        Self {
            request_id,
            prompt,
            prompt_token_ids,
            sampling_params,
            arrival_time_ms,
            seqs: vec![seq],
            stream,
            stop_matched: false,
        }
    }

    pub fn is_finished(&self) -> bool {
        self.seqs.iter().all(|s| s.is_finished())
    }

    pub fn primary_seq(&self) -> &Sequence {
        &self.seqs[0]
    }

    pub fn primary_seq_mut(&mut self) -> &mut Sequence {
        &mut self.seqs[0]
    }
}

/// Work item describing tokens of a single sequence to execute in one engine step.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScheduledSeq {
    pub seq_id: SeqId,
    pub request_id: RequestId,
    /// Tokens to run through the Transformer in this step.
    pub token_ids: Vec<TokenId>,
    /// Absolute KV position of `token_ids[0]`.
    pub start_pos: usize,
    pub num_scheduled_tokens: usize,
    /// Physical GPU block table for this sequence covering all positions up to `start_pos + num_scheduled_tokens`.
    pub block_table: Vec<BlockId>,
    pub is_prefill: bool,
    /// True if logits should be computed and a new token sampled after this step.
    pub compute_logits: bool,
    pub is_prefix_cache_hit: bool,
    pub num_cached_tokens: usize,
}

/// Plan emitted by the scheduler for a single engine iteration.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SchedulerOutput {
    pub scheduled_prefills: Vec<ScheduledSeq>,
    pub scheduled_decodes: Vec<ScheduledSeq>,
    pub preempted_seq_ids: Vec<SeqId>,
    /// `(cpu_block_id, gpu_block_id)` pairs to copy CPU -> GPU before running.
    pub blocks_to_swap_in: Vec<(BlockId, BlockId)>,
    /// `(gpu_block_id, cpu_block_id)` pairs to copy GPU -> CPU before running.
    pub blocks_to_swap_out: Vec<(BlockId, BlockId)>,
    /// `(src_gpu_block_id, dst_gpu_block_id)` pairs for Copy-on-Write duplication.
    pub blocks_to_copy: Vec<(BlockId, BlockId)>,
    pub num_batched_tokens: usize,
    pub num_preempted: usize,
    pub prefix_cache_hits: usize,
    pub prefix_cache_queries: usize,
}

impl SchedulerOutput {
    pub fn is_empty(&self) -> bool {
        self.scheduled_prefills.is_empty()
            && self.scheduled_decodes.is_empty()
            && self.blocks_to_swap_in.is_empty()
            && self.blocks_to_swap_out.is_empty()
            && self.blocks_to_copy.is_empty()
    }

    pub fn total_scheduled(&self) -> usize {
        self.scheduled_prefills.len() + self.scheduled_decodes.len()
    }

    pub fn all_scheduled(&self) -> impl Iterator<Item = &ScheduledSeq> {
        self.scheduled_prefills
            .iter()
            .chain(self.scheduled_decodes.iter())
    }
}

/// Token accounting reported with outputs and API responses.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TokenUsage {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub total_tokens: usize,
    pub cached_tokens: usize,
}

/// Per-request output produced after an engine step.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EngineOutput {
    pub request_id: RequestId,
    pub seq_id: SeqId,
    pub prompt: String,
    pub text: String,
    pub delta_text: String,
    pub new_token_id: Option<TokenId>,
    pub token_ids: Vec<TokenId>,
    pub finish_reason: Option<FinishReason>,
    pub finished: bool,
    pub usage: TokenUsage,
    pub ttft_ms: Option<u64>,
    pub total_time_ms: Option<u64>,
}

/// Point-in-time snapshot of engine queues, KV cache utilization, and throughput metrics.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct EngineStats {
    pub num_requests_waiting: usize,
    pub num_requests_running: usize,
    pub num_requests_swapped: usize,
    pub num_requests_finished: usize,
    pub total_requests_received: u64,
    pub total_requests_aborted: u64,
    pub total_steps: u64,
    pub total_prompt_tokens: u64,
    pub total_generation_tokens: u64,
    pub total_preemptions: u64,
    pub gpu_blocks_total: usize,
    pub gpu_blocks_used: usize,
    pub gpu_cache_usage: f32,
    pub cpu_blocks_total: usize,
    pub cpu_blocks_used: usize,
    pub cpu_cache_usage: f32,
    pub prefix_cache_hits: u64,
    pub prefix_cache_queries: u64,
    pub prefix_cache_hit_rate: f32,
    pub avg_ttft_ms: f64,
    pub avg_tpot_ms: f64,
    pub uptime_secs: f64,
    pub tokens_per_second: f64,
}

/// Unified error type for `vllm-rs`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EngineError {
    InvalidConfig(String),
    InvalidInput(String),
    OutOfMemory(String),
    NotFound(String),
    ModelError(String),
    TokenizerError(String),
    ServerError(String),
    Io(String),
}

impl fmt::Display for EngineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig(msg) => write!(f, "invalid config: {msg}"),
            Self::InvalidInput(msg) => write!(f, "invalid input: {msg}"),
            Self::OutOfMemory(msg) => write!(f, "out of memory: {msg}"),
            Self::NotFound(msg) => write!(f, "not found: {msg}"),
            Self::ModelError(msg) => write!(f, "model error: {msg}"),
            Self::TokenizerError(msg) => write!(f, "tokenizer error: {msg}"),
            Self::ServerError(msg) => write!(f, "server error: {msg}"),
            Self::Io(msg) => write!(f, "io error: {msg}"),
        }
    }
}

impl std::error::Error for EngineError {}

impl From<std::io::Error> for EngineError {
    fn from(err: std::io::Error) -> Self {
        Self::Io(err.to_string())
    }
}

impl From<serde_json::Error> for EngineError {
    fn from(err: serde_json::Error) -> Self {
        Self::InvalidInput(format!("json error: {err}"))
    }
}

pub type Result<T> = std::result::Result<T, EngineError>;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sampling_params_validation() {
        assert!(SamplingParams::default().validate().is_ok());
        assert!(SamplingParams::greedy(16).is_greedy());

        let mut p = SamplingParams::default();
        p.max_tokens = 0;
        assert!(p.validate().is_err());

        let mut p = SamplingParams::default();
        p.top_p = 0.0;
        assert!(p.validate().is_err());

        let mut p = SamplingParams::default();
        p.temperature = -0.1;
        assert!(p.validate().is_err());
    }

    #[test]
    fn sequence_lifecycle_helpers() {
        let mut seq = Sequence::new(7, "req-1".into(), vec![1, 2, 3], 100);
        assert!(seq.is_prefill());
        assert_eq!(seq.num_uncomputed_tokens(), 3);
        seq.num_computed_tokens = 3;
        assert!(!seq.is_prefill());
        seq.append_token(4);
        assert_eq!(seq.all_token_ids(), vec![1, 2, 3, 4]);
        assert_eq!(seq.token_at(3), Some(4));
        seq.block_table.push(10);
        seq.reset_for_recompute();
        assert_eq!(seq.num_computed_tokens, 0);
        assert!(seq.block_table.is_empty());
        assert_eq!(seq.status, SequenceStatus::Waiting);
        assert_eq!(seq.preemption_count, 1);
    }

    #[test]
    fn engine_error_display() {
        let e = EngineError::OutOfMemory("no free gpu blocks".into());
        assert!(e.to_string().contains("out of memory"));
    }
}
