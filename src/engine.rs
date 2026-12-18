use std::collections::{HashMap, HashSet};
use std::time::Instant;

use crate::block_manager::BlockManager;
use crate::config::EngineConfig;
use crate::model::{KvCachePool, LlamaModel};
use crate::sampler::Sampler;
use crate::scheduler::Scheduler;
use crate::tokenizer::Tokenizer;
use crate::types::{
    now_ms, ChatMessage, EngineError, EngineOutput, EngineStats, FinishReason, RequestId, Result,
    SamplingParams, ScheduledSeq, SeqId, SequenceGroup, TokenId, TokenUsage,
};

/// Top-level inference engine coordinating tokenization, scheduling, paged KV cache,
/// Transformer forward passes, sampling, streaming outputs, and metrics collection.
pub struct LLMEngine {
    config: EngineConfig,
    model: LlamaModel,
    kv_cache: KvCachePool,
    scheduler: Scheduler,
    sampler: Sampler,
    tokenizer: Tokenizer,

    next_request_id: u64,
    next_seq_id: SeqId,

    // Per-active-sequence tracking for streaming deltas and TTFT.
    prev_decoded_text: HashMap<SeqId, String>,
    first_token_times_ms: HashMap<SeqId, u64>,
    first_token_recorded: HashSet<SeqId>,

    // Cumulative engine metrics.
    start_instant: Instant,
    total_requests_received: u64,
    total_requests_aborted: u64,
    total_requests_finished: usize,
    total_steps: u64,
    total_prompt_tokens: u64,
    total_generation_tokens: u64,
    ttft_sum_ms: f64,
    ttft_count: u64,
    tpot_sum_ms: f64,
    tpot_token_count: f64,
}

impl LLMEngine {
    /// Construct a new `LLMEngine` from an `EngineConfig`.
    ///
    /// Builds a randomly initialized `LlamaModel` (optionally loading weights from
    /// `config.model.weights_path`) and the built-in `Tokenizer` (optionally loading
    /// from `config.model.tokenizer_path`).
    pub fn new(config: EngineConfig) -> Result<Self> {
        config.validate()?;

        let mut model = LlamaModel::new_random(config.model.clone())?;
        if let Some(ref weights_path) = config.model.weights_path {
            model.load_safetensors(weights_path)?;
        }

        let tokenizer = if let Some(ref tokenizer_path) = config.model.tokenizer_path {
            Tokenizer::from_hf_json_file(tokenizer_path)?
        } else {
            Tokenizer::builtin(config.model.vocab_size)
        };

        Self::with_components(config, model, tokenizer)
    }

    /// Construct a new `LLMEngine` from an explicit `LlamaModel` and `Tokenizer`.
    pub fn with_components(
        config: EngineConfig,
        model: LlamaModel,
        tokenizer: Tokenizer,
    ) -> Result<Self> {
        config.validate()?;

        let kv_cache = KvCachePool::new(&config.model, &config.cache);
        let block_manager = BlockManager::new(config.cache.clone());
        let scheduler = Scheduler::new(config.scheduler.clone(), block_manager);
        let sampler = Sampler::new(config.model.seed);

        Ok(Self {
            config,
            model,
            kv_cache,
            scheduler,
            sampler,
            tokenizer,
            next_request_id: 1,
            next_seq_id: 1,
            prev_decoded_text: HashMap::new(),
            first_token_times_ms: HashMap::new(),
            first_token_recorded: HashSet::new(),
            start_instant: Instant::now(),
            total_requests_received: 0,
            total_requests_aborted: 0,
            total_requests_finished: 0,
            total_steps: 0,
            total_prompt_tokens: 0,
            total_generation_tokens: 0,
            ttft_sum_ms: 0.0,
            ttft_count: 0,
            tpot_sum_ms: 0.0,
            tpot_token_count: 0.0,
        })
    }

    pub fn config(&self) -> &EngineConfig {
        &self.config
    }

    pub fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }

    pub fn model(&self) -> &LlamaModel {
        &self.model
    }

    /// Enqueue a text generation request.
    pub fn add_request(
        &mut self,
        request_id: Option<RequestId>,
        prompt: String,
        sampling_params: SamplingParams,
        stream: bool,
    ) -> Result<RequestId> {
        sampling_params.validate()?;

        let req_id = match request_id {
            Some(id) => {
                if id.trim().is_empty() {
                    return Err(EngineError::InvalidInput(
                        "request_id must not be empty".into(),
                    ));
                }
                if self.scheduler.get_request(&id).is_some() {
                    return Err(EngineError::InvalidInput(format!(
                        "duplicate active request_id: {id}"
                    )));
                }
                id
            }
            None => {
                let mut id = format!("req-{}", self.next_request_id);
                self.next_request_id += 1;
                while self.scheduler.get_request(&id).is_some() {
                    id = format!("req-{}", self.next_request_id);
                    self.next_request_id += 1;
                }
                id
            }
        };

        let prompt_token_ids = self.tokenizer.encode(&prompt, true);
        if prompt_token_ids.is_empty() {
            return Err(EngineError::InvalidInput(
                "encoded prompt must contain at least one token".into(),
            ));
        }

        let seq_id = self.next_seq_id;
        self.next_seq_id += 1;

        let group = SequenceGroup::new(
            req_id.clone(),
            prompt,
            prompt_token_ids,
            sampling_params,
            seq_id,
            now_ms(),
            stream,
        );

        self.scheduler.add_request(group)?;
        self.total_requests_received += 1;

        if stream {
            self.prev_decoded_text.insert(seq_id, String::new());
        }

        Ok(req_id)
    }

    /// Format chat messages with the tokenizer's chat template and enqueue a request.
    pub fn add_chat_request(
        &mut self,
        request_id: Option<RequestId>,
        messages: &[ChatMessage],
        sampling_params: SamplingParams,
        stream: bool,
    ) -> Result<RequestId> {
        let prompt = self.tokenizer.apply_chat_template(messages, true);
        self.add_request(request_id, prompt, sampling_params, stream)
    }

    /// Abort an active request and release its KV cache blocks.
    pub fn abort_request(&mut self, request_id: &str) -> bool {
        if let Some(group) = self.scheduler.abort_request(request_id) {
            self.total_requests_aborted += 1;
            for seq in &group.seqs {
                self.cleanup_seq_tracking(seq.seq_id);
            }
            true
        } else {
            false
        }
    }

    /// Returns true if any request is waiting, running, or swapped.
    pub fn has_unfinished_requests(&self) -> bool {
        self.scheduler.has_unfinished_requests()
    }

    /// Execute one continuous-batching engine step.
    ///
    /// Emits `EngineOutput` entries for:
    /// - any sequence that finished during this step, and
    /// - any still-running sequence with `stream == true` that produced a new token.
    pub fn step(&mut self) -> Result<Vec<EngineOutput>> {
        let (outputs, _made_progress) = self.step_internal()?;
        Ok(outputs)
    }

    fn step_internal(&mut self) -> Result<(Vec<EngineOutput>, bool)> {
        let sched_out = self.scheduler.schedule();
        if sched_out.is_empty() {
            return Ok((Vec::new(), false));
        }

        // Apply KV cache swap-in, swap-out, and Copy-on-Write block copies before forward pass.
        self.kv_cache.apply_cache_ops(
            &sched_out.blocks_to_swap_in,
            &sched_out.blocks_to_swap_out,
            &sched_out.blocks_to_copy,
        );

        let scheduled_seqs: Vec<ScheduledSeq> = sched_out.all_scheduled().cloned().collect();
        if scheduled_seqs.is_empty() {
            return Ok((Vec::new(), true));
        }

        let seq_to_req: HashMap<SeqId, RequestId> = scheduled_seqs
            .iter()
            .map(|s| (s.seq_id, s.request_id.clone()))
            .collect();

        // Run Transformer forward pass for all scheduled prefill chunks and decode tokens.
        let batch_logits = self
            .model
            .forward_batch(&scheduled_seqs, &mut self.kv_cache)?;

        // Sample next token for each sequence that requested logits.
        let mut sampled_tokens: Vec<(SeqId, TokenId)> = Vec::with_capacity(batch_logits.len());
        for (seq_id, logits) in &batch_logits {
            let Some(req_id) = seq_to_req.get(seq_id) else {
                continue;
            };
            let Some(group) = self.scheduler.get_request(req_id) else {
                continue;
            };
            let Some(seq) = group.seqs.iter().find(|s| s.seq_id == *seq_id) else {
                continue;
            };

            let history = seq.all_token_ids();
            let seq_seed = group
                .sampling_params
                .seed
                .unwrap_or_else(|| self.config.model.seed.wrapping_add(*seq_id));
            let step_index = seq.output_len();

            let next_token = self.sampler.sample(
                logits,
                &history,
                &group.sampling_params,
                seq_seed,
                step_index,
            );
            sampled_tokens.push((*seq_id, next_token));
        }

        let sampled_map: HashMap<SeqId, TokenId> = sampled_tokens.iter().copied().collect();

        // Update step and token throughput counters.
        self.total_steps += 1;
        let step_prompt_tokens: u64 = scheduled_seqs
            .iter()
            .filter(|s| s.is_prefill)
            .map(|s| s.num_scheduled_tokens as u64)
            .sum();
        self.total_prompt_tokens += step_prompt_tokens;
        self.total_generation_tokens += sampled_tokens.len() as u64;

        let step_now = now_ms();
        let eos_token_id = self.config.model.eos_token_id;
        let mut finished_groups =
            self.scheduler
                .update_after_step(&sched_out, &sampled_tokens, eos_token_id, step_now);

        // Identify sequences that are still active: record TTFT, check stop strings, and collect streaming deltas.
        let mut stop_triggered: Vec<RequestId> = Vec::new();
        let mut active_stream_targets: Vec<(RequestId, SeqId)> = Vec::new();

        for &(seq_id, _tok) in &sampled_tokens {
            let Some(req_id) = seq_to_req.get(&seq_id) else {
                continue;
            };
            let Some(group) = self.scheduler.get_request(req_id) else {
                continue;
            };
            let Some(seq) = group.seqs.iter().find(|s| s.seq_id == seq_id) else {
                continue;
            };
            if seq.is_finished() {
                continue;
            }

            if !self.first_token_recorded.contains(&seq_id) {
                let ft = seq.first_token_time_ms.unwrap_or(step_now);
                self.first_token_times_ms.insert(seq_id, ft);
                self.first_token_recorded.insert(seq_id);
                self.ttft_sum_ms += ft.saturating_sub(seq.arrival_time_ms) as f64;
                self.ttft_count += 1;
            }

            if !group.sampling_params.stop_strings.is_empty() {
                let decoded = self.tokenizer.decode(&seq.output_token_ids, true);
                if find_earliest_stop(&decoded, &group.sampling_params.stop_strings).is_some() {
                    stop_triggered.push(req_id.clone());
                    continue;
                }
            }

            if group.stream {
                active_stream_targets.push((req_id.clone(), seq_id));
            }
        }

        // Complete requests that matched a stop string.
        for req_id in stop_triggered {
            if let Some(mut group) =
                self.scheduler
                    .finish_request(&req_id, FinishReason::Stop, step_now)
            {
                group.stop_matched = true;
                finished_groups.push(group);
            }
        }

        let mut outputs = Vec::with_capacity(active_stream_targets.len() + finished_groups.len());

        // Emit streaming delta outputs for active sequences.
        for (req_id, seq_id) in active_stream_targets {
            let Some(group) = self.scheduler.get_request(&req_id) else {
                continue;
            };
            let Some(seq) = group.seqs.iter().find(|s| s.seq_id == seq_id) else {
                continue;
            };

            let full_text = self.tokenizer.decode(&seq.output_token_ids, true);
            let prev = self
                .prev_decoded_text
                .get(&seq_id)
                .map(|s| s.as_str())
                .unwrap_or("");
            let delta_text = compute_delta(prev, &full_text);
            self.prev_decoded_text.insert(seq_id, full_text.clone());

            let ttft_ms = self
                .first_token_times_ms
                .get(&seq_id)
                .copied()
                .or(seq.first_token_time_ms)
                .map(|ft| ft.saturating_sub(seq.arrival_time_ms));

            outputs.push(EngineOutput {
                request_id: group.request_id.clone(),
                seq_id,
                prompt: group.prompt.clone(),
                text: full_text,
                delta_text,
                new_token_id: sampled_map.get(&seq_id).copied(),
                token_ids: seq.output_token_ids.clone(),
                finish_reason: None,
                finished: false,
                usage: TokenUsage {
                    prompt_tokens: seq.prompt_len(),
                    completion_tokens: seq.output_len(),
                    total_tokens: seq.total_len(),
                    cached_tokens: seq.num_prefix_cached_tokens,
                },
                ttft_ms,
                total_time_ms: None,
            });
        }

        // Emit final outputs for finished sequences.
        for group in finished_groups {
            self.total_requests_finished += 1;

            for seq in &group.seqs {
                let seq_id = seq.seq_id;
                let mut text = self.tokenizer.decode(&seq.output_token_ids, true);
                let mut finish_reason = seq.finish_reason;

                if !group.sampling_params.stop_strings.is_empty() {
                    if let Some(pos) =
                        find_earliest_stop(&text, &group.sampling_params.stop_strings)
                    {
                        text.truncate(pos);
                        if finish_reason != Some(FinishReason::Abort) {
                            finish_reason = Some(FinishReason::Stop);
                        }
                    }
                }

                let delta_text = if group.stream {
                    let prev = self
                        .prev_decoded_text
                        .get(&seq_id)
                        .map(|s| s.as_str())
                        .unwrap_or("");
                    compute_delta(prev, &text)
                } else {
                    text.clone()
                };

                // Record TTFT if the sequence finished on its very first generated token.
                let first_token_time = self
                    .first_token_times_ms
                    .get(&seq_id)
                    .copied()
                    .or(seq.first_token_time_ms)
                    .or_else(|| {
                        if !seq.output_token_ids.is_empty() {
                            Some(step_now)
                        } else {
                            None
                        }
                    });

                let ttft_ms = first_token_time.map(|ft| {
                    let ttft = ft.saturating_sub(seq.arrival_time_ms);
                    if self.first_token_recorded.insert(seq_id) {
                        self.ttft_sum_ms += ttft as f64;
                        self.ttft_count += 1;
                    }
                    ttft
                });

                let finish_time = seq.finish_time_ms.unwrap_or(step_now);
                let total_time_ms = finish_time.saturating_sub(seq.arrival_time_ms);

                if seq.output_len() > 1 {
                    let decode_ms = total_time_ms.saturating_sub(ttft_ms.unwrap_or(0));
                    self.tpot_sum_ms += decode_ms as f64;
                    self.tpot_token_count += (seq.output_len() - 1) as f64;
                }

                outputs.push(EngineOutput {
                    request_id: group.request_id.clone(),
                    seq_id,
                    prompt: group.prompt.clone(),
                    text,
                    delta_text,
                    new_token_id: sampled_map.get(&seq_id).copied(),
                    token_ids: seq.output_token_ids.clone(),
                    finish_reason,
                    finished: true,
                    usage: TokenUsage {
                        prompt_tokens: seq.prompt_len(),
                        completion_tokens: seq.output_len(),
                        total_tokens: seq.total_len(),
                        cached_tokens: seq.num_prefix_cached_tokens,
                    },
                    ttft_ms,
                    total_time_ms: Some(total_time_ms),
                });

                self.cleanup_seq_tracking(seq_id);
            }
        }

        Ok((outputs, true))
    }

    fn cleanup_seq_tracking(&mut self, seq_id: SeqId) {
        self.prev_decoded_text.remove(&seq_id);
        self.first_token_times_ms.remove(&seq_id);
        self.first_token_recorded.remove(&seq_id);
    }

    /// Enqueue a single prompt and run until it finishes.
    pub fn generate(
        &mut self,
        prompt: String,
        sampling_params: SamplingParams,
    ) -> Result<EngineOutput> {
        let req_id = self.add_request(None, prompt, sampling_params, false)?;

        while self.has_unfinished_requests() {
            let (outputs, made_progress) = self.step_internal()?;
            for out in outputs {
                if out.request_id == req_id && out.finished {
                    return Ok(out);
                }
            }
            if !made_progress {
                self.abort_request(&req_id);
                return Err(EngineError::OutOfMemory(
                    "engine stalled: unable to schedule request".into(),
                ));
            }
        }

        Err(EngineError::NotFound(format!(
            "request {req_id} finished without emitting output"
        )))
    }

    /// Enqueue a single prompt, invoke `on_delta` for each streamed output, and return the final output.
    pub fn generate_stream<F>(
        &mut self,
        prompt: String,
        sampling_params: SamplingParams,
        mut on_delta: F,
    ) -> Result<EngineOutput>
    where
        F: FnMut(&EngineOutput),
    {
        let req_id = self.add_request(None, prompt, sampling_params, true)?;

        while self.has_unfinished_requests() {
            let (outputs, made_progress) = self.step_internal()?;
            for out in outputs {
                if out.request_id == req_id {
                    on_delta(&out);
                    if out.finished {
                        return Ok(out);
                    }
                }
            }
            if !made_progress {
                self.abort_request(&req_id);
                return Err(EngineError::OutOfMemory(
                    "engine stalled: unable to schedule streaming request".into(),
                ));
            }
        }

        Err(EngineError::NotFound(format!(
            "request {req_id} finished without emitting output"
        )))
    }

    /// Drive the engine loop until all queued requests complete and return their final outputs.
    pub fn run_to_completion(&mut self) -> Result<Vec<EngineOutput>> {
        let mut finished = Vec::new();

        while self.has_unfinished_requests() {
            let (outputs, made_progress) = self.step_internal()?;
            for out in outputs {
                if out.finished {
                    finished.push(out);
                }
            }
            if !made_progress {
                return Err(EngineError::OutOfMemory(
                    "engine stalled: no unfinished requests could be scheduled".into(),
                ));
            }
        }

        Ok(finished)
    }

    /// Snapshot current queue depths, KV cache utilization, prefix caching, and throughput metrics.
    pub fn stats(&self) -> EngineStats {
        let sched = self.scheduler.stats();
        let blk = &sched.block_stats;

        let gpu_cache_usage = if blk.gpu_blocks_total > 0 {
            blk.gpu_blocks_used as f32 / blk.gpu_blocks_total as f32
        } else {
            0.0
        };
        let cpu_cache_usage = if blk.cpu_blocks_total > 0 {
            blk.cpu_blocks_used as f32 / blk.cpu_blocks_total as f32
        } else {
            0.0
        };
        let prefix_cache_hit_rate = if blk.prefix_cache_queries > 0 {
            blk.prefix_cache_hits as f32 / blk.prefix_cache_queries as f32
        } else {
            0.0
        };

        let avg_ttft_ms = if self.ttft_count > 0 {
            self.ttft_sum_ms / self.ttft_count as f64
        } else {
            0.0
        };
        let avg_tpot_ms = if self.tpot_token_count > 0.0 {
            self.tpot_sum_ms / self.tpot_token_count
        } else {
            0.0
        };

        let uptime_secs = self.start_instant.elapsed().as_secs_f64();
        let tokens_per_second = if uptime_secs > 1e-6 {
            self.total_generation_tokens as f64 / uptime_secs
        } else {
            0.0
        };

        EngineStats {
            num_requests_waiting: sched.num_waiting,
            num_requests_running: sched.num_running,
            num_requests_swapped: sched.num_swapped,
            num_requests_finished: self.total_requests_finished,
            total_requests_received: self.total_requests_received,
            total_requests_aborted: self.total_requests_aborted,
            total_steps: self.total_steps,
            total_prompt_tokens: self.total_prompt_tokens,
            total_generation_tokens: self.total_generation_tokens,
            total_preemptions: sched.total_preemptions,
            gpu_blocks_total: blk.gpu_blocks_total,
            gpu_blocks_used: blk.gpu_blocks_used,
            gpu_cache_usage,
            cpu_blocks_total: blk.cpu_blocks_total,
            cpu_blocks_used: blk.cpu_blocks_used,
            cpu_cache_usage,
            prefix_cache_hits: blk.prefix_cache_hits,
            prefix_cache_queries: blk.prefix_cache_queries,
            prefix_cache_hit_rate,
            avg_ttft_ms,
            avg_tpot_ms,
            uptime_secs,
            tokens_per_second,
        }
    }

    /// Render engine metrics in Prometheus text exposition format 0.0.4.
    pub fn prometheus_metrics(&self) -> String {
        let s = self.stats();
        let mut out = String::with_capacity(2048);

        out.push_str("# HELP vllm_num_requests_waiting Number of requests waiting to be processed.\n");
        out.push_str("# TYPE vllm_num_requests_waiting gauge\n");
        out.push_str(&format!("vllm_num_requests_waiting {}\n", s.num_requests_waiting));

        out.push_str("# HELP vllm_num_requests_running Number of requests currently running.\n");
        out.push_str("# TYPE vllm_num_requests_running gauge\n");
        out.push_str(&format!("vllm_num_requests_running {}\n", s.num_requests_running));

        out.push_str("# HELP vllm_num_requests_swapped Number of requests swapped out to CPU.\n");
        out.push_str("# TYPE vllm_num_requests_swapped gauge\n");
        out.push_str(&format!("vllm_num_requests_swapped {}\n", s.num_requests_swapped));

        out.push_str("# HELP vllm_num_requests_finished_total Total number of finished requests.\n");
        out.push_str("# TYPE vllm_num_requests_finished_total counter\n");
        out.push_str(&format!("vllm_num_requests_finished_total {}\n", s.num_requests_finished));

        out.push_str("# HELP vllm_requests_received_total Total number of requests received.\n");
        out.push_str("# TYPE vllm_requests_received_total counter\n");
        out.push_str(&format!("vllm_requests_received_total {}\n", s.total_requests_received));

        out.push_str("# HELP vllm_requests_aborted_total Total number of aborted requests.\n");
        out.push_str("# TYPE vllm_requests_aborted_total counter\n");
        out.push_str(&format!("vllm_requests_aborted_total {}\n", s.total_requests_aborted));

        out.push_str("# HELP vllm_engine_steps_total Total number of scheduler/forward steps executed.\n");
        out.push_str("# TYPE vllm_engine_steps_total counter\n");
        out.push_str(&format!("vllm_engine_steps_total {}\n", s.total_steps));

        out.push_str("# HELP vllm_prompt_tokens_total Total number of prompt tokens processed.\n");
        out.push_str("# TYPE vllm_prompt_tokens_total counter\n");
        out.push_str(&format!("vllm_prompt_tokens_total {}\n", s.total_prompt_tokens));

        out.push_str("# HELP vllm_generation_tokens_total Total number of generation tokens produced.\n");
        out.push_str("# TYPE vllm_generation_tokens_total counter\n");
        out.push_str(&format!("vllm_generation_tokens_total {}\n", s.total_generation_tokens));

        out.push_str("# HELP vllm_num_preemptions_total Total number of sequence preemptions.\n");
        out.push_str("# TYPE vllm_num_preemptions_total counter\n");
        out.push_str(&format!("vllm_num_preemptions_total {}\n", s.total_preemptions));

        out.push_str("# HELP vllm_gpu_blocks_total Total number of GPU KV cache blocks.\n");
        out.push_str("# TYPE vllm_gpu_blocks_total gauge\n");
        out.push_str(&format!("vllm_gpu_blocks_total {}\n", s.gpu_blocks_total));

        out.push_str("# HELP vllm_gpu_blocks_used Number of GPU KV cache blocks currently in use.\n");
        out.push_str("# TYPE vllm_gpu_blocks_used gauge\n");
        out.push_str(&format!("vllm_gpu_blocks_used {}\n", s.gpu_blocks_used));

        out.push_str("# HELP vllm_gpu_cache_usage_ratio Fraction of GPU KV cache blocks in use.\n");
        out.push_str("# TYPE vllm_gpu_cache_usage_ratio gauge\n");
        out.push_str(&format!("vllm_gpu_cache_usage_ratio {:.6}\n", s.gpu_cache_usage));

        out.push_str("# HELP vllm_cpu_blocks_total Total number of CPU swap KV cache blocks.\n");
        out.push_str("# TYPE vllm_cpu_blocks_total gauge\n");
        out.push_str(&format!("vllm_cpu_blocks_total {}\n", s.cpu_blocks_total));

        out.push_str("# HELP vllm_cpu_blocks_used Number of CPU swap KV cache blocks currently in use.\n");
        out.push_str("# TYPE vllm_cpu_blocks_used gauge\n");
        out.push_str(&format!("vllm_cpu_blocks_used {}\n", s.cpu_blocks_used));

        out.push_str("# HELP vllm_cpu_cache_usage_ratio Fraction of CPU swap KV cache blocks in use.\n");
        out.push_str("# TYPE vllm_cpu_cache_usage_ratio gauge\n");
        out.push_str(&format!("vllm_cpu_cache_usage_ratio {:.6}\n", s.cpu_cache_usage));

        out.push_str("# HELP vllm_prefix_cache_hits_total Total automatic prefix cache block hits.\n");
        out.push_str("# TYPE vllm_prefix_cache_hits_total counter\n");
        out.push_str(&format!("vllm_prefix_cache_hits_total {}\n", s.prefix_cache_hits));

        out.push_str("# HELP vllm_prefix_cache_queries_total Total automatic prefix cache block queries.\n");
        out.push_str("# TYPE vllm_prefix_cache_queries_total counter\n");
        out.push_str(&format!("vllm_prefix_cache_queries_total {}\n", s.prefix_cache_queries));

        out.push_str("# HELP vllm_prefix_cache_hit_rate Automatic prefix cache hit ratio.\n");
        out.push_str("# TYPE vllm_prefix_cache_hit_rate gauge\n");
        out.push_str(&format!("vllm_prefix_cache_hit_rate {:.6}\n", s.prefix_cache_hit_rate));

        out.push_str("# HELP vllm_avg_ttft_ms Average time to first token in milliseconds.\n");
        out.push_str("# TYPE vllm_avg_ttft_ms gauge\n");
        out.push_str(&format!("vllm_avg_ttft_ms {:.3}\n", s.avg_ttft_ms));

        out.push_str("# HELP vllm_avg_tpot_ms Average time per output token in milliseconds.\n");
        out.push_str("# TYPE vllm_avg_tpot_ms gauge\n");
        out.push_str(&format!("vllm_avg_tpot_ms {:.3}\n", s.avg_tpot_ms));

        out.push_str("# HELP vllm_uptime_seconds Engine uptime in seconds.\n");
        out.push_str("# TYPE vllm_uptime_seconds gauge\n");
        out.push_str(&format!("vllm_uptime_seconds {:.3}\n", s.uptime_secs));

        out.push_str("# HELP vllm_avg_generation_throughput_toks_per_s Average generation throughput in tokens per second.\n");
        out.push_str("# TYPE vllm_avg_generation_throughput_toks_per_s gauge\n");
        out.push_str(&format!(
            "vllm_avg_generation_throughput_toks_per_s {:.3}\n",
            s.tokens_per_second
        ));

        out
    }
}

fn find_earliest_stop(text: &str, stop_strings: &[String]) -> Option<usize> {
    let mut earliest: Option<usize> = None;
    for stop in stop_strings {
        if stop.is_empty() {
            continue;
        }
        if let Some(pos) = text.find(stop.as_str()) {
            earliest = match earliest {
                Some(prev) => Some(prev.min(pos)),
                None => Some(pos),
            };
        }
    }
    earliest
}

fn compute_delta(prev: &str, current: &str) -> String {
    if let Some(rest) = current.strip_prefix(prev) {
        rest.to_string()
    } else if current.len() <= prev.len() && prev.starts_with(current) {
        String::new()
    } else {
        let mut common_bytes = 0;
        for (a, b) in prev.chars().zip(current.chars()) {
            if a == b {
                common_bytes += a.len_utf8();
            } else {
                break;
            }
        }
        current[common_bytes..].to_string()
    }
}
