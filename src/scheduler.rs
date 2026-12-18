use std::collections::VecDeque;

use crate::block_manager::{BlockManager, BlockManagerStats};
use crate::config::SchedulerConfig;
use crate::types::{
    now_ms, EngineError, FinishReason, PreemptionMode, Result, ScheduledSeq, SchedulerOutput,
    SeqId, Sequence, SequenceGroup, SequenceStatus, TokenId,
};

/// Snapshot of scheduler queue sizes, preemption count, and KV block stats.
#[derive(Debug, Clone)]
pub struct SchedulerStats {
    pub num_waiting: usize,
    pub num_running: usize,
    pub num_swapped: usize,
    pub num_finished: usize,
    pub total_preemptions: u64,
    pub block_stats: BlockManagerStats,
}

/// Continuous iteration-level batching scheduler implementing vLLM's
/// waiting / running / swapped queues, preemption (recompute or swap),
/// chunked prefill, and prefix-cache-aware admission.
pub struct Scheduler {
    config: SchedulerConfig,
    block_manager: BlockManager,
    waiting: VecDeque<SequenceGroup>,
    running: Vec<SequenceGroup>,
    swapped: VecDeque<SequenceGroup>,
    num_finished: usize,
    total_preemptions: u64,
}

impl Scheduler {
    pub fn new(config: SchedulerConfig, block_manager: BlockManager) -> Self {
        Self {
            config,
            block_manager,
            waiting: VecDeque::new(),
            running: Vec::new(),
            swapped: VecDeque::new(),
            num_finished: 0,
            total_preemptions: 0,
        }
    }

    pub fn config(&self) -> &SchedulerConfig {
        &self.config
    }

    pub fn block_manager(&self) -> &BlockManager {
        &self.block_manager
    }

    pub fn block_manager_mut(&mut self) -> &mut BlockManager {
        &mut self.block_manager
    }

    /// Validate and enqueue a new request in the FCFS waiting queue.
    pub fn add_request(&mut self, mut group: SequenceGroup) -> Result<()> {
        if group.prompt_token_ids.is_empty() {
            return Err(EngineError::InvalidInput(
                "prompt must not be empty".into(),
            ));
        }
        if group.prompt_token_ids.len() >= self.config.max_model_len {
            return Err(EngineError::InvalidInput(format!(
                "prompt length ({}) must be strictly less than max_model_len ({})",
                group.prompt_token_ids.len(),
                self.config.max_model_len
            )));
        }
        if group.seqs.is_empty() {
            return Err(EngineError::InvalidInput(
                "sequence group must contain at least one sequence".into(),
            ));
        }
        for seq in &group.seqs {
            if seq.prompt_token_ids.is_empty() {
                return Err(EngineError::InvalidInput(
                    "sequence prompt must not be empty".into(),
                ));
            }
            if seq.prompt_token_ids.len() >= self.config.max_model_len {
                return Err(EngineError::InvalidInput(format!(
                    "sequence prompt length ({}) must be strictly less than max_model_len ({})",
                    seq.prompt_token_ids.len(),
                    self.config.max_model_len
                )));
            }
        }
        if self.get_request(&group.request_id).is_some() {
            return Err(EngineError::InvalidInput(format!(
                "duplicate request_id: {}",
                group.request_id
            )));
        }

        for seq in &mut group.seqs {
            seq.status = SequenceStatus::Waiting;
        }
        self.waiting.push_back(group);
        Ok(())
    }

    /// Abort a request from any queue, releasing all KV cache blocks.
    pub fn abort_request(&mut self, request_id: &str) -> Option<SequenceGroup> {
        self.finish_request(request_id, FinishReason::Abort, now_ms())
    }

    /// Force-finish a request (e.g., stop string match or abort) and free its blocks.
    pub fn finish_request(
        &mut self,
        request_id: &str,
        reason: FinishReason,
        now_ms: u64,
    ) -> Option<SequenceGroup> {
        let mut group = self.remove_request(request_id)?;
        let status = match reason {
            FinishReason::Stop => SequenceStatus::FinishedStopped,
            FinishReason::Length => SequenceStatus::FinishedLengthCapped,
            FinishReason::Abort => SequenceStatus::FinishedAborted,
        };
        for seq in &mut group.seqs {
            self.block_manager.free(seq.seq_id);
            seq.block_table.clear();
            if !seq.is_finished() {
                seq.status = status;
                seq.finish_reason = Some(reason);
                seq.finish_time_ms = Some(now_ms);
            }
        }
        self.num_finished += 1;
        Some(group)
    }

    /// Produce the execution plan for one engine iteration.
    ///
    /// Priority order (matching vLLM):
    /// 1. `running` sequences (preempting lowest-priority tail on KV exhaustion).
    /// 2. `swapped` sequences (only when no preemption occurred this step).
    /// 3. `waiting` sequences in FCFS order (only when no preemption occurred
    ///    and `swapped` is empty).
    pub fn schedule(&mut self) -> SchedulerOutput {
        let mut output = SchedulerOutput::default();
        let before_stats = self.block_manager.stats();

        let mut remaining_budget = self.config.max_num_batched_tokens;
        let mut scheduled_seq_count = 0usize;
        let mut did_preempt = false;

        // ------------------------------------------------------------------
        // Phase 1: Schedule running sequences (highest priority)
        // ------------------------------------------------------------------
        let mut pending_running: VecDeque<SequenceGroup> = self.running.drain(..).collect();
        let mut next_running: Vec<SequenceGroup> = Vec::with_capacity(pending_running.len());

        while let Some(mut group) = pending_running.pop_front() {
            if group.is_finished() {
                for seq in &mut group.seqs {
                    self.block_manager.free(seq.seq_id);
                    seq.block_table.clear();
                }
                self.num_finished += 1;
                continue;
            }

            if scheduled_seq_count >= self.config.max_num_seqs {
                next_running.push(group);
                continue;
            }

            let num_scheduled = {
                let seq = group.primary_seq();
                self.compute_running_chunk_len(seq, remaining_budget, scheduled_seq_count)
            };

            if num_scheduled == 0 {
                next_running.push(group);
                continue;
            }

            let target_len = group.primary_seq().num_computed_tokens + num_scheduled;

            // Ensure GPU blocks exist for all sequences in this group, preempting
            // the lowest-priority running sequence (back of pending_running) if needed.
            let mut preempted_self = false;
            loop {
                let can_append = group
                    .seqs
                    .iter()
                    .filter(|s| !s.is_finished())
                    .all(|s| self.block_manager.can_append_slots(s.seq_id, target_len));
                if can_append {
                    break;
                }

                if let Some(victim) = pending_running.pop_back() {
                    did_preempt = true;
                    self.preempt_group(victim, &mut output);
                } else {
                    did_preempt = true;
                    self.preempt_group(group.clone(), &mut output);
                    preempted_self = true;
                    break;
                }
            }

            if preempted_self {
                continue;
            }

            // Append slots and capture any Copy-on-Write block copies.
            let mut append_ok = true;
            for seq in &mut group.seqs {
                if seq.is_finished() {
                    continue;
                }
                match self.block_manager.append_slots(seq.seq_id, target_len) {
                    Ok(copies) => {
                        output.blocks_to_copy.extend(copies);
                        if let Some(table) = self.block_manager.block_table(seq.seq_id) {
                            seq.block_table = table.to_vec();
                        }
                    }
                    Err(_) => {
                        append_ok = false;
                        break;
                    }
                }
            }

            if !append_ok {
                did_preempt = true;
                self.preempt_group(group, &mut output);
                continue;
            }

            // Emit ScheduledSeq entries for this group.
            let mut group_tokens = 0usize;
            for seq in &group.seqs {
                if seq.is_finished() {
                    continue;
                }
                let start_pos = seq.num_computed_tokens;
                let total_len = seq.total_len();
                let remaining = total_len.saturating_sub(start_pos);
                let step_len = num_scheduled.min(remaining);
                if step_len == 0 {
                    continue;
                }
                let all_tokens = seq.all_token_ids();
                let token_ids = all_tokens[start_pos..start_pos + step_len].to_vec();
                let is_prefill = start_pos < seq.prompt_len() || step_len > 1;
                let compute_logits = start_pos + step_len == total_len;

                let scheduled = ScheduledSeq {
                    seq_id: seq.seq_id,
                    request_id: seq.request_id.clone(),
                    token_ids,
                    start_pos,
                    num_scheduled_tokens: step_len,
                    block_table: seq.block_table.clone(),
                    is_prefill,
                    compute_logits,
                    is_prefix_cache_hit: false,
                    num_cached_tokens: 0,
                };

                if is_prefill {
                    output.scheduled_prefills.push(scheduled);
                } else {
                    output.scheduled_decodes.push(scheduled);
                }
                group_tokens += step_len;
                scheduled_seq_count += 1;
            }

            remaining_budget = remaining_budget.saturating_sub(group_tokens);
            output.num_batched_tokens += group_tokens;
            next_running.push(group);
        }

        self.running = next_running;

        // ------------------------------------------------------------------
        // Phase 2: Swap in previously preempted sequences (prioritized over waiting)
        // ------------------------------------------------------------------
        if !did_preempt {
            let block_size = self.block_manager.block_size();
            while let Some(front) = self.swapped.front() {
                if scheduled_seq_count >= self.config.max_num_seqs || remaining_budget == 0 {
                    break;
                }

                let seq = front.primary_seq();
                let num_scheduled =
                    self.compute_running_chunk_len(seq, remaining_budget, scheduled_seq_count);
                if num_scheduled == 0 {
                    break;
                }

                // Verify we have GPU blocks for both the swapped-in blocks AND any
                // newly required tail slot(s) for this step.
                let target_len = seq.num_computed_tokens + num_scheduled;
                let can_swap_and_append = front.seqs.iter().all(|s| {
                    if s.is_finished() {
                        return true;
                    }
                    if !self.block_manager.can_swap_in(s.seq_id) {
                        return false;
                    }
                    let needed_blocks = blocks_needed(target_len, block_size);
                    let current_blocks = s.block_table.len();
                    let extra_blocks = needed_blocks.saturating_sub(current_blocks);
                    self.block_manager.num_free_gpu_blocks() >= current_blocks + extra_blocks
                });

                if !can_swap_and_append {
                    break;
                }

                let mut group = match self.swapped.pop_front() {
                    Some(g) => g,
                    None => break,
                };

                let mut swap_ok = true;
                for s in &mut group.seqs {
                    if s.is_finished() {
                        continue;
                    }
                    match self.block_manager.swap_in(s.seq_id) {
                        Ok(pairs) => {
                            output.blocks_to_swap_in.extend(pairs);
                            if let Some(table) = self.block_manager.block_table(s.seq_id) {
                                s.block_table = table.to_vec();
                            }
                            s.status = SequenceStatus::Running;
                        }
                        Err(_) => {
                            swap_ok = false;
                            break;
                        }
                    }
                }

                if !swap_ok {
                    self.swapped.push_front(group);
                    break;
                }

                let mut group_tokens = 0usize;
                let mut append_ok = true;
                for s in &mut group.seqs {
                    if s.is_finished() {
                        continue;
                    }
                    let start_pos = s.num_computed_tokens;
                    let total_len = s.total_len();
                    let step_len = num_scheduled.min(total_len.saturating_sub(start_pos));
                    let seq_target_len = start_pos + step_len;

                    match self.block_manager.append_slots(s.seq_id, seq_target_len) {
                        Ok(copies) => {
                            output.blocks_to_copy.extend(copies);
                            if let Some(table) = self.block_manager.block_table(s.seq_id) {
                                s.block_table = table.to_vec();
                            }
                        }
                        Err(_) => {
                            append_ok = false;
                            break;
                        }
                    }

                    if step_len == 0 {
                        continue;
                    }

                    let all_tokens = s.all_token_ids();
                    let token_ids = all_tokens[start_pos..start_pos + step_len].to_vec();
                    let is_prefill = start_pos < s.prompt_len() || step_len > 1;
                    let compute_logits = start_pos + step_len == total_len;

                    let scheduled = ScheduledSeq {
                        seq_id: s.seq_id,
                        request_id: s.request_id.clone(),
                        token_ids,
                        start_pos,
                        num_scheduled_tokens: step_len,
                        block_table: s.block_table.clone(),
                        is_prefill,
                        compute_logits,
                        is_prefix_cache_hit: false,
                        num_cached_tokens: 0,
                    };
                    if is_prefill {
                        output.scheduled_prefills.push(scheduled);
                    } else {
                        output.scheduled_decodes.push(scheduled);
                    }
                    group_tokens += step_len;
                    scheduled_seq_count += 1;
                }

                if !append_ok {
                    // Swap back out and stop admitting.
                    self.preempt_group(group, &mut output);
                    break;
                }

                remaining_budget = remaining_budget.saturating_sub(group_tokens);
                output.num_batched_tokens += group_tokens;
                self.running.push(group);
            }
        }

        // ------------------------------------------------------------------
        // Phase 3: Admit waiting sequences (FCFS) with optional chunked prefill
        // ------------------------------------------------------------------
        if !did_preempt && self.swapped.is_empty() {
            while let Some(front) = self.waiting.front() {
                if scheduled_seq_count >= self.config.max_num_seqs || remaining_budget == 0 {
                    break;
                }

                let seq = front.primary_seq();
                let all_tokens = seq.all_token_ids();
                let total_len = all_tokens.len();

                if !self.block_manager.can_allocate(&all_tokens) {
                    break;
                }

                // When chunked prefill is disabled, defer if the full uncomputed
                // prompt/sequence exceeds remaining budget (unless it is the very
                // first scheduled sequence and fits within max_model_len).
                if !self.config.enable_chunked_prefill
                    && total_len > remaining_budget
                    && !(scheduled_seq_count == 0 && total_len <= self.config.max_model_len)
                {
                    break;
                }

                let mut group = match self.waiting.pop_front() {
                    Some(g) => g,
                    None => break,
                };

                let mut alloc_ok = true;
                let mut group_tokens = 0usize;
                for s in &mut group.seqs {
                    let s_tokens = s.all_token_ids();
                    match self.block_manager.allocate(s.seq_id, &s_tokens) {
                        Ok((block_table, raw_cached)) => {
                            let s_total = s_tokens.len();
                            let num_cached = raw_cached.min(s_total.saturating_sub(1));
                            s.block_table = block_table;
                            s.num_prefix_cached_tokens = num_cached;
                            s.num_computed_tokens = num_cached;
                            s.status = SequenceStatus::Running;

                            let remaining = s_total.saturating_sub(num_cached);
                            let step_len = if self.config.enable_chunked_prefill {
                                remaining.min(remaining_budget)
                            } else {
                                remaining
                            };
                            if step_len == 0 {
                                continue;
                            }

                            let token_ids = s_tokens[num_cached..num_cached + step_len].to_vec();
                            let compute_logits = num_cached + step_len == s_total;

                            output.scheduled_prefills.push(ScheduledSeq {
                                seq_id: s.seq_id,
                                request_id: s.request_id.clone(),
                                token_ids,
                                start_pos: num_cached,
                                num_scheduled_tokens: step_len,
                                block_table: s.block_table.clone(),
                                is_prefill: true,
                                compute_logits,
                                is_prefix_cache_hit: num_cached > 0,
                                num_cached_tokens: num_cached,
                            });
                            group_tokens += step_len;
                            scheduled_seq_count += 1;
                        }
                        Err(_) => {
                            alloc_ok = false;
                            break;
                        }
                    }
                }

                if !alloc_ok {
                    for s in &mut group.seqs {
                        self.block_manager.free(s.seq_id);
                        s.block_table.clear();
                        s.num_computed_tokens = 0;
                        s.num_prefix_cached_tokens = 0;
                        s.status = SequenceStatus::Waiting;
                    }
                    self.waiting.push_front(group);
                    break;
                }

                remaining_budget = remaining_budget.saturating_sub(group_tokens);
                output.num_batched_tokens += group_tokens;
                self.running.push(group);
            }
        }

        let after_stats = self.block_manager.stats();
        output.prefix_cache_hits = after_stats
            .prefix_cache_hits
            .saturating_sub(before_stats.prefix_cache_hits) as usize;
        output.prefix_cache_queries = after_stats
            .prefix_cache_queries
            .saturating_sub(before_stats.prefix_cache_queries) as usize;

        output
    }

    /// Update sequence progress, prefix cache entries, sampled tokens, and finish states
    /// after one model execution step. Returns newly finished sequence groups.
    pub fn update_after_step(
        &mut self,
        output: &SchedulerOutput,
        sampled_tokens: &[(SeqId, TokenId)],
        eos_token_id: TokenId,
        now_ms: u64,
    ) -> Vec<SequenceGroup> {
        // 1. Advance num_computed_tokens and cache any newly completed full blocks.
        for sched in output.all_scheduled() {
            let cache_update = if let Some(seq) = self.find_running_seq_mut(sched.seq_id) {
                let advanced = sched.start_pos.saturating_add(sched.num_scheduled_tokens);
                let total_len = seq.total_len();
                let new_computed = advanced.min(total_len);
                if new_computed > seq.num_computed_tokens {
                    seq.num_computed_tokens = new_computed;
                }
                let all_tokens = seq.all_token_ids();
                let computed = seq.num_computed_tokens.min(all_tokens.len());
                Some((seq.seq_id, all_tokens, computed))
            } else {
                None
            };
            if let Some((seq_id, all_tokens, computed)) = cache_update {
                self.block_manager
                    .cache_full_blocks(seq_id, &all_tokens[..computed]);
            }
        }

        // 2. Append sampled tokens and check stopping conditions.
        for &(seq_id, token_id) in sampled_tokens {
            for group in &mut self.running {
                let sampling_params = &group.sampling_params;
                if let Some(seq) = group.seqs.iter_mut().find(|s| s.seq_id == seq_id) {
                    if seq.is_finished() {
                        break;
                    }
                    seq.append_token(token_id);
                    if seq.first_token_time_ms.is_none() {
                        seq.first_token_time_ms = Some(now_ms);
                    }

                    let finish_reason = if !sampling_params.ignore_eos && token_id == eos_token_id {
                        Some(FinishReason::Stop)
                    } else if sampling_params.stop_token_ids.contains(&token_id) {
                        Some(FinishReason::Stop)
                    } else if seq.output_len() >= sampling_params.max_tokens {
                        Some(FinishReason::Length)
                    } else if seq.total_len() >= self.config.max_model_len {
                        Some(FinishReason::Length)
                    } else {
                        None
                    };

                    if let Some(reason) = finish_reason {
                        seq.status = match reason {
                            FinishReason::Stop => SequenceStatus::FinishedStopped,
                            FinishReason::Length => SequenceStatus::FinishedLengthCapped,
                            FinishReason::Abort => SequenceStatus::FinishedAborted,
                        };
                        seq.finish_reason = Some(reason);
                        seq.finish_time_ms = Some(now_ms);
                        self.block_manager.free(seq.seq_id);
                        seq.block_table.clear();
                    }
                    break;
                }
            }
        }

        // 3. Remove newly finished groups from running and release any remaining blocks.
        let mut still_running = Vec::with_capacity(self.running.len());
        let mut finished = Vec::new();
        for mut group in self.running.drain(..) {
            if group.is_finished() {
                for seq in &mut group.seqs {
                    self.block_manager.free(seq.seq_id);
                    seq.block_table.clear();
                }
                self.num_finished += 1;
                finished.push(group);
            } else {
                still_running.push(group);
            }
        }
        self.running = still_running;

        finished
    }

    pub fn get_request(&self, request_id: &str) -> Option<&SequenceGroup> {
        self.waiting
            .iter()
            .find(|g| g.request_id == request_id)
            .or_else(|| self.running.iter().find(|g| g.request_id == request_id))
            .or_else(|| self.swapped.iter().find(|g| g.request_id == request_id))
    }

    pub fn get_request_mut(&mut self, request_id: &str) -> Option<&mut SequenceGroup> {
        if let Some(g) = self.waiting.iter_mut().find(|g| g.request_id == request_id) {
            return Some(g);
        }
        if let Some(g) = self.running.iter_mut().find(|g| g.request_id == request_id) {
            return Some(g);
        }
        self.swapped.iter_mut().find(|g| g.request_id == request_id)
    }

    pub fn has_unfinished_requests(&self) -> bool {
        !self.waiting.is_empty() || !self.running.is_empty() || !self.swapped.is_empty()
    }

    pub fn num_waiting(&self) -> usize {
        self.waiting.len()
    }

    pub fn num_running(&self) -> usize {
        self.running.len()
    }

    pub fn num_swapped(&self) -> usize {
        self.swapped.len()
    }

    pub fn stats(&self) -> SchedulerStats {
        SchedulerStats {
            num_waiting: self.waiting.len(),
            num_running: self.running.len(),
            num_swapped: self.swapped.len(),
            num_finished: self.num_finished,
            total_preemptions: self.total_preemptions,
            block_stats: self.block_manager.stats(),
        }
    }

    // ----------------------------------------------------------------------
    // Internal helpers
    // ----------------------------------------------------------------------

    fn compute_running_chunk_len(
        &self,
        seq: &Sequence,
        remaining_budget: usize,
        scheduled_seq_count: usize,
    ) -> usize {
        let remaining = seq.num_uncomputed_tokens();
        if remaining == 0 {
            return 0;
        }
        if seq.is_prefill() || remaining > 1 {
            if self.config.enable_chunked_prefill {
                remaining.min(remaining_budget)
            } else if remaining <= remaining_budget
                || (scheduled_seq_count == 0 && remaining <= self.config.max_model_len)
            {
                remaining
            } else {
                0
            }
        } else {
            // Decode step (1 token).
            if remaining_budget > 0 { 1 } else { 0 }
        }
    }

    fn preempt_group(&mut self, mut group: SequenceGroup, output: &mut SchedulerOutput) {
        let use_swap = matches!(self.config.preemption_mode, PreemptionMode::Swap)
            && group
                .seqs
                .iter()
                .all(|s| s.is_finished() || self.block_manager.can_swap_out(s.seq_id));

        if use_swap {
            let mut swapped_pairs = Vec::new();
            let mut swap_ok = true;
            for seq in &group.seqs {
                if seq.is_finished() {
                    continue;
                }
                match self.block_manager.swap_out(seq.seq_id) {
                    Ok(pairs) => swapped_pairs.extend(pairs),
                    Err(_) => {
                        swap_ok = false;
                        break;
                    }
                }
            }

            if swap_ok {
                output.blocks_to_swap_out.extend(swapped_pairs);
                for seq in &mut group.seqs {
                    if seq.is_finished() {
                        continue;
                    }
                    seq.status = SequenceStatus::Swapped;
                    seq.preemption_count += 1;
                    output.preempted_seq_ids.push(seq.seq_id);
                    output.num_preempted += 1;
                    self.total_preemptions += 1;
                }
                self.swapped.push_front(group);
                return;
            }
        }

        // Default / fallback path: Recompute preemption.
        for seq in &mut group.seqs {
            if seq.is_finished() {
                continue;
            }
            self.block_manager.free(seq.seq_id);
            seq.reset_for_recompute();
            output.preempted_seq_ids.push(seq.seq_id);
            output.num_preempted += 1;
            self.total_preemptions += 1;
        }
        self.waiting.push_front(group);
    }

    fn find_running_seq_mut(&mut self, seq_id: SeqId) -> Option<&mut Sequence> {
        for group in &mut self.running {
            if let Some(seq) = group.seqs.iter_mut().find(|s| s.seq_id == seq_id) {
                return Some(seq);
            }
        }
        None
    }

    fn remove_request(&mut self, request_id: &str) -> Option<SequenceGroup> {
        if let Some(pos) = self.waiting.iter().position(|g| g.request_id == request_id) {
            return self.waiting.remove(pos);
        }
        if let Some(pos) = self.running.iter().position(|g| g.request_id == request_id) {
            return Some(self.running.remove(pos));
        }
        if let Some(pos) = self.swapped.iter().position(|g| g.request_id == request_id) {
            return self.swapped.remove(pos);
        }
        None
    }
}

#[inline]
fn blocks_needed(num_tokens: usize, block_size: usize) -> usize {
    if num_tokens == 0 {
        0
    } else {
        (num_tokens + block_size - 1) / block_size
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::CacheConfig;
    use crate::types::SamplingParams;

    fn make_group(req_id: &str, seq_id: SeqId, prompt: Vec<TokenId>, max_tokens: usize) -> SequenceGroup {
        SequenceGroup::new(
            req_id.to_string(),
            format!("prompt-{req_id}"),
            prompt,
            SamplingParams::greedy(max_tokens),
            seq_id,
            1000 + seq_id,
            false,
        )
    }

    fn make_scheduler(sched_cfg: SchedulerConfig, cache_cfg: CacheConfig) -> Scheduler {
        Scheduler::new(sched_cfg, BlockManager::new(cache_cfg))
    }

    #[test]
    fn validates_prompt_on_add() {
        let sched_cfg = SchedulerConfig {
            max_model_len: 8,
            ..SchedulerConfig::default()
        };
        let mut sched = make_scheduler(sched_cfg, CacheConfig::default());

        assert!(sched.add_request(make_group("empty", 1, vec![], 4)).is_err());
        assert!(sched
            .add_request(make_group("too-long", 2, vec![1; 8], 4))
            .is_err());
        assert!(sched
            .add_request(make_group("ok", 3, vec![1, 2, 3], 4))
            .is_ok());
        assert!(sched
            .add_request(make_group("ok", 4, vec![1, 2, 3], 4))
            .is_err());
    }

    #[test]
    fn fcfs_admission_and_continuous_batching() {
        let sched_cfg = SchedulerConfig {
            max_num_seqs: 2,
            max_num_batched_tokens: 64,
            max_model_len: 64,
            enable_chunked_prefill: true,
            preemption_mode: PreemptionMode::Recompute,
        };
        let cache_cfg = CacheConfig {
            block_size: 4,
            num_gpu_blocks: 32,
            num_swap_blocks: 8,
            enable_prefix_caching: false,
        };
        let mut sched = make_scheduler(sched_cfg, cache_cfg);

        sched.add_request(make_group("r1", 1, vec![10, 11, 12], 3)).unwrap();
        sched.add_request(make_group("r2", 2, vec![20, 21, 22], 3)).unwrap();
        sched.add_request(make_group("r3", 3, vec![30, 31, 32], 3)).unwrap();

        // Step 1: admits r1 and r2 (max_num_seqs = 2), leaves r3 waiting.
        let out1 = sched.schedule();
        assert_eq!(out1.scheduled_prefills.len(), 2);
        assert_eq!(out1.scheduled_prefills[0].request_id, "r1");
        assert_eq!(out1.scheduled_prefills[1].request_id, "r2");
        assert_eq!(sched.num_waiting(), 1);
        assert_eq!(sched.num_running(), 2);

        let fin1 = sched.update_after_step(&out1, &[(1, 100), (2, 200)], 2, 2000);
        assert!(fin1.is_empty());

        // Step 2: r1 and r2 decode; r3 still waiting because max_num_seqs == 2.
        let out2 = sched.schedule();
        assert!(out2.scheduled_prefills.is_empty());
        assert_eq!(out2.scheduled_decodes.len(), 2);
        // Stop r1 via EOS (token 2).
        let fin2 = sched.update_after_step(&out2, &[(1, 2), (2, 201)], 2, 2010);
        assert_eq!(fin2.len(), 1);
        assert_eq!(fin2[0].request_id, "r1");
        assert_eq!(fin2[0].primary_seq().finish_reason, Some(FinishReason::Stop));

        // Step 3: r3 joins mid-decode alongside r2 (continuous batching!).
        let out3 = sched.schedule();
        assert_eq!(out3.scheduled_decodes.len(), 1);
        assert_eq!(out3.scheduled_decodes[0].request_id, "r2");
        assert_eq!(out3.scheduled_prefills.len(), 1);
        assert_eq!(out3.scheduled_prefills[0].request_id, "r3");

        // r2 hits max_tokens = 3 on this step.
        let fin3 = sched.update_after_step(&out3, &[(2, 202), (3, 300)], 2, 2020);
        assert_eq!(fin3.len(), 1);
        assert_eq!(fin3[0].request_id, "r2");
        assert_eq!(
            fin3[0].primary_seq().finish_reason,
            Some(FinishReason::Length)
        );
        assert_eq!(sched.num_running(), 1);
        assert_eq!(sched.num_waiting(), 0);
    }

    #[test]
    fn chunked_prefill_spans_multiple_steps() {
        let sched_cfg = SchedulerConfig {
            max_num_seqs: 4,
            max_num_batched_tokens: 4,
            max_model_len: 64,
            enable_chunked_prefill: true,
            preemption_mode: PreemptionMode::Recompute,
        };
        let cache_cfg = CacheConfig {
            block_size: 4,
            num_gpu_blocks: 16,
            num_swap_blocks: 0,
            enable_prefix_caching: true,
        };
        let mut sched = make_scheduler(sched_cfg, cache_cfg);
        sched
            .add_request(make_group("long", 1, vec![10, 11, 12, 13, 14, 15, 16, 17, 18, 19], 2))
            .unwrap();

        // Chunk 1: [0..4], no logits.
        let o1 = sched.schedule();
        assert_eq!(o1.scheduled_prefills.len(), 1);
        assert_eq!(o1.scheduled_prefills[0].start_pos, 0);
        assert_eq!(o1.scheduled_prefills[0].num_scheduled_tokens, 4);
        assert!(!o1.scheduled_prefills[0].compute_logits);
        sched.update_after_step(&o1, &[], 2, 100);

        // Chunk 2: [4..8], no logits.
        let o2 = sched.schedule();
        assert_eq!(o2.scheduled_prefills.len(), 1);
        assert_eq!(o2.scheduled_prefills[0].start_pos, 4);
        assert_eq!(o2.scheduled_prefills[0].num_scheduled_tokens, 4);
        assert!(!o2.scheduled_prefills[0].compute_logits);
        sched.update_after_step(&o2, &[], 2, 110);

        // Chunk 3: [8..10], emit logits!
        let o3 = sched.schedule();
        assert_eq!(o3.scheduled_prefills.len(), 1);
        assert_eq!(o3.scheduled_prefills[0].start_pos, 8);
        assert_eq!(o3.scheduled_prefills[0].num_scheduled_tokens, 2);
        assert!(o3.scheduled_prefills[0].compute_logits);
        sched.update_after_step(&o3, &[(1, 99)], 2, 120);

        // Decode step: [10..11], emit logits and finish (max_tokens = 2).
        let o4 = sched.schedule();
        assert_eq!(o4.scheduled_decodes.len(), 1);
        assert_eq!(o4.scheduled_decodes[0].token_ids, vec![99]);
        let fin = sched.update_after_step(&o4, &[(1, 100)], 2, 130);
        assert_eq!(fin.len(), 1);
        assert_eq!(fin[0].primary_seq().output_token_ids, vec![99, 100]);
    }

    #[test]
    fn preemption_recompute_preserves_progress_and_recovers() {
        let sched_cfg = SchedulerConfig {
            max_num_seqs: 4,
            max_num_batched_tokens: 64,
            max_model_len: 64,
            enable_chunked_prefill: true,
            preemption_mode: PreemptionMode::Recompute,
        };
        // Only 2 blocks of size 4 => 8 total token slots.
        let cache_cfg = CacheConfig {
            block_size: 4,
            num_gpu_blocks: 2,
            num_swap_blocks: 0,
            enable_prefix_caching: false,
        };
        let mut sched = make_scheduler(sched_cfg, cache_cfg);
        // Each prompt occupies 1 full block (4 tokens); decoding 1 token needs a 2nd block.
        sched.add_request(make_group("r1", 1, vec![1, 2, 3, 4], 3)).unwrap();
        sched.add_request(make_group("r2", 2, vec![5, 6, 7, 8], 3)).unwrap();

        let o1 = sched.schedule();
        assert_eq!(o1.scheduled_prefills.len(), 2);
        sched.update_after_step(&o1, &[(1, 11), (2, 22)], 999, 100);

        // Step 2: both need a 2nd block, only 0 free => r2 is preempted via Recompute.
        let o2 = sched.schedule();
        assert_eq!(o2.preempted_seq_ids, vec![2]);
        assert_eq!(o2.num_preempted, 1);
        assert_eq!(sched.num_waiting(), 1);
        assert_eq!(sched.num_running(), 1);
        assert_eq!(o2.scheduled_decodes.len(), 1);
        assert_eq!(o2.scheduled_decodes[0].request_id, "r1");
        assert_eq!(sched.stats().total_preemptions, 1);

        // Finish r1 so r2 can recompute its full prompt + generated token.
        let fin = sched.update_after_step(&o2, &[(1, 999)], 999, 110);
        assert_eq!(fin.len(), 1);
        assert_eq!(fin[0].request_id, "r1");

        let o3 = sched.schedule();
        assert_eq!(o3.scheduled_prefills.len(), 1);
        assert_eq!(o3.scheduled_prefills[0].request_id, "r2");
        assert_eq!(o3.scheduled_prefills[0].token_ids, vec![5, 6, 7, 8, 22]);
        assert_eq!(o3.scheduled_prefills[0].start_pos, 0);
        assert!(o3.scheduled_prefills[0].compute_logits);
    }

    #[test]
    fn preemption_swap_out_and_swap_in() {
        let sched_cfg = SchedulerConfig {
            max_num_seqs: 4,
            max_num_batched_tokens: 64,
            max_model_len: 64,
            enable_chunked_prefill: true,
            preemption_mode: PreemptionMode::Swap,
        };
        let cache_cfg = CacheConfig {
            block_size: 4,
            num_gpu_blocks: 2,
            num_swap_blocks: 4,
            enable_prefix_caching: false,
        };
        let mut sched = make_scheduler(sched_cfg, cache_cfg);
        sched.add_request(make_group("r1", 1, vec![1, 2, 3, 4], 3)).unwrap();
        sched.add_request(make_group("r2", 2, vec![5, 6, 7, 8], 3)).unwrap();

        let o1 = sched.schedule();
        assert_eq!(o1.scheduled_prefills.len(), 2);
        sched.update_after_step(&o1, &[(1, 11), (2, 22)], 999, 100);

        // Step 2: r2 is swapped out to CPU.
        let o2 = sched.schedule();
        assert_eq!(o2.preempted_seq_ids, vec![2]);
        assert!(!o2.blocks_to_swap_out.is_empty());
        assert_eq!(sched.num_swapped(), 1);
        assert_eq!(sched.num_running(), 1);

        // Finish r1 to free GPU blocks.
        let fin = sched.update_after_step(&o2, &[(1, 999)], 999, 110);
        assert_eq!(fin.len(), 1);

        // Step 3: r2 is swapped back in and resumes decoding from token 22 (not recomputing!).
        let o3 = sched.schedule();
        assert!(!o3.blocks_to_swap_in.is_empty());
        assert_eq!(sched.num_swapped(), 0);
        assert_eq!(sched.num_running(), 1);
        assert_eq!(o3.scheduled_decodes.len(), 1);
        assert_eq!(o3.scheduled_decodes[0].request_id, "r2");
        assert_eq!(o3.scheduled_decodes[0].start_pos, 4);
        assert_eq!(o3.scheduled_decodes[0].token_ids, vec![22]);
    }

    #[test]
    fn abort_request_frees_blocks_across_queues() {
        let sched_cfg = SchedulerConfig {
            max_num_seqs: 1,
            max_num_batched_tokens: 64,
            max_model_len: 64,
            enable_chunked_prefill: true,
            preemption_mode: PreemptionMode::Recompute,
        };
        let cache_cfg = CacheConfig {
            block_size: 4,
            num_gpu_blocks: 4,
            num_swap_blocks: 0,
            enable_prefix_caching: false,
        };
        let mut sched = make_scheduler(sched_cfg, cache_cfg);
        sched.add_request(make_group("r1", 1, vec![1, 2, 3], 4)).unwrap();
        sched.add_request(make_group("r2", 2, vec![4, 5, 6], 4)).unwrap();

        let _ = sched.schedule();
        assert_eq!(sched.block_manager().num_used_gpu_blocks(), 1);

        let aborted_running = sched.abort_request("r1").unwrap();
        assert_eq!(aborted_running.primary_seq().status, SequenceStatus::FinishedAborted);
        assert_eq!(sched.block_manager().num_used_gpu_blocks(), 0);

        let aborted_waiting = sched.abort_request("r2").unwrap();
        assert_eq!(aborted_waiting.primary_seq().status, SequenceStatus::FinishedAborted);
        assert!(!sched.has_unfinished_requests());
        assert!(sched.abort_request("missing").is_none());
    }

    #[test]
    fn prefix_cache_hit_skips_computed_tokens() {
        let sched_cfg = SchedulerConfig {
            max_num_seqs: 4,
            max_num_batched_tokens: 64,
            max_model_len: 64,
            enable_chunked_prefill: true,
            preemption_mode: PreemptionMode::Recompute,
        };
        let cache_cfg = CacheConfig {
            block_size: 4,
            num_gpu_blocks: 16,
            num_swap_blocks: 0,
            enable_prefix_caching: true,
        };
        let mut sched = make_scheduler(sched_cfg, cache_cfg);

        // First request computes and caches block [10, 11, 12, 13].
        sched
            .add_request(make_group("r1", 1, vec![10, 11, 12, 13, 14, 15], 1))
            .unwrap();
        let o1 = sched.schedule();
        assert_eq!(o1.scheduled_prefills[0].num_cached_tokens, 0);
        let fin1 = sched.update_after_step(&o1, &[(1, 50)], 2, 100);
        assert_eq!(fin1.len(), 1);

        // Second request shares the first full block [10, 11, 12, 13].
        sched
            .add_request(make_group("r2", 2, vec![10, 11, 12, 13, 99], 1))
            .unwrap();
        let o2 = sched.schedule();
        assert_eq!(o2.scheduled_prefills.len(), 1);
        let s2 = &o2.scheduled_prefills[0];
        assert!(s2.is_prefix_cache_hit);
        assert_eq!(s2.num_cached_tokens, 4);
        assert_eq!(s2.start_pos, 4);
        assert_eq!(s2.token_ids, vec![99]);
        assert!(s2.compute_logits);
        assert!(o2.prefix_cache_hits >= 1);
    }
}
