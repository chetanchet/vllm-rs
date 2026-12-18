use std::collections::HashMap;

use vllm_rs::engine::LLMEngine;
use vllm_rs::{
    CacheConfig, ChatMessage, EngineConfig, FinishReason, PreemptionMode, SamplingParams,
    SchedulerConfig,
};

fn base_config() -> EngineConfig {
    EngineConfig::tiny()
}

fn greedy(max_tokens: usize) -> SamplingParams {
    SamplingParams {
        max_tokens,
        temperature: 0.0,
        ignore_eos: true,
        ..SamplingParams::default()
    }
}

#[test]
fn single_request_deterministic_greedy_generation() {
    let mut engine_a = LLMEngine::new(base_config()).expect("engine_a init");
    let mut engine_b = LLMEngine::new(base_config()).expect("engine_b init");

    let prompt = "Hello from vllm-rs deterministic test".to_string();
    let out_a = engine_a
        .generate(prompt.clone(), greedy(8))
        .expect("generate a");
    let out_b = engine_b
        .generate(prompt.clone(), greedy(8))
        .expect("generate b");

    assert!(out_a.finished);
    assert!(out_b.finished);
    assert_eq!(out_a.finish_reason, Some(FinishReason::Length));
    assert_eq!(out_a.token_ids.len(), 8);
    assert_eq!(out_a.token_ids, out_b.token_ids);
    assert_eq!(out_a.text, out_b.text);
    assert_eq!(out_a.usage.completion_tokens, 8);
    assert_eq!(
        out_a.usage.total_tokens,
        out_a.usage.prompt_tokens + out_a.usage.completion_tokens
    );

    // Same prompt + explicit seed under stochastic sampling should also be deterministic.
    let sampled_params = SamplingParams {
        max_tokens: 6,
        temperature: 0.9,
        top_p: 0.95,
        seed: Some(12345),
        ignore_eos: true,
        ..SamplingParams::default()
    };
    let s1 = engine_a
        .generate(prompt.clone(), sampled_params.clone())
        .expect("sampled 1");
    let s2 = engine_b
        .generate(prompt, sampled_params)
        .expect("sampled 2");
    assert_eq!(s1.token_ids, s2.token_ids);
}

#[test]
fn continuous_batching_different_max_tokens() {
    let mut engine = LLMEngine::new(base_config()).expect("engine init");

    let id_short = engine
        .add_request(Some("short".into()), "prompt alpha".into(), greedy(2), false)
        .expect("add short");
    let id_mid = engine
        .add_request(Some("mid".into()), "prompt beta".into(), greedy(5), false)
        .expect("add mid");
    let id_long = engine
        .add_request(Some("long".into()), "prompt gamma".into(), greedy(8), false)
        .expect("add long");

    let mut finish_step: HashMap<String, usize> = HashMap::new();
    let mut finished_outputs = HashMap::new();
    let mut step_idx = 0usize;

    while engine.has_unfinished_requests() {
        step_idx += 1;
        let outputs = engine.step().expect("engine step");
        for out in outputs {
            if out.finished {
                finish_step.insert(out.request_id.clone(), step_idx);
                finished_outputs.insert(out.request_id.clone(), out);
            }
        }
        assert!(step_idx < 100, "engine should finish promptly");
    }

    assert_eq!(finished_outputs.len(), 3);
    assert_eq!(finished_outputs[&id_short].usage.completion_tokens, 2);
    assert_eq!(finished_outputs[&id_mid].usage.completion_tokens, 5);
    assert_eq!(finished_outputs[&id_long].usage.completion_tokens, 8);

    assert!(
        finish_step[&id_short] < finish_step[&id_mid],
        "short ({}) should finish before mid ({})",
        finish_step[&id_short],
        finish_step[&id_mid]
    );
    assert!(
        finish_step[&id_mid] < finish_step[&id_long],
        "mid ({}) should finish before long ({})",
        finish_step[&id_mid],
        finish_step[&id_long]
    );
    assert_eq!(engine.stats().num_requests_finished, 3);
    assert_eq!(engine.stats().gpu_blocks_used, 0);
}

#[test]
fn automatic_prefix_caching_records_hits() {
    let mut cfg = base_config();
    cfg.cache = CacheConfig {
        block_size: 4,
        num_gpu_blocks: 64,
        num_swap_blocks: 16,
        enable_prefix_caching: true,
    };

    let mut engine = LLMEngine::new(cfg).expect("engine init");

    let shared_prefix =
        "xqzv plmn rtyu dfgh jklz cvbn qwer tyui asdf ghjk zxcv bnmq";
    let prompt_1 = format!("{shared_prefix} ending one");
    let prompt_2 = format!("{shared_prefix} ending two");

    let tok_len = engine.tokenizer().encode(&prompt_1, true).len();
    assert!(tok_len >= 12, "prompt should span multiple 4-token blocks, got {tok_len}");

    let out_1 = engine.generate(prompt_1, greedy(4)).expect("first gen");
    assert!(out_1.finished);

    let out_2 = engine.generate(prompt_2, greedy(4)).expect("second gen");
    assert!(out_2.finished);

    let stats = engine.stats();
    assert!(stats.prefix_cache_queries > 0, "expected prefix cache queries > 0");
    assert!(
        stats.prefix_cache_hits > 0,
        "expected prefix cache hits > 0, stats={stats:?}"
    );
    assert!(stats.prefix_cache_hit_rate > 0.0);
    assert!(
        out_2.usage.cached_tokens > 0,
        "second request should report cached prompt tokens, got {:?}",
        out_2.usage
    );
}

#[test]
fn chunked_prefill_matches_unchunked_greedy() {
    let prompt = "xqzv plmn rtyu dfgh jklz cvbn qwer tyui asdf ghjk".to_string();

    let mut unchunked_cfg = base_config();
    unchunked_cfg.cache = CacheConfig {
        block_size: 4,
        num_gpu_blocks: 64,
        num_swap_blocks: 16,
        enable_prefix_caching: false,
    };
    unchunked_cfg.scheduler = SchedulerConfig {
        max_num_seqs: 8,
        max_num_batched_tokens: 256,
        max_model_len: unchunked_cfg.model.max_position_embeddings,
        enable_chunked_prefill: false,
        preemption_mode: PreemptionMode::Recompute,
    };

    let mut chunked_cfg = unchunked_cfg.clone();
    chunked_cfg.scheduler.max_num_batched_tokens = 4;
    chunked_cfg.scheduler.enable_chunked_prefill = true;

    let mut unchunked = LLMEngine::new(unchunked_cfg).expect("unchunked engine");
    let mut chunked = LLMEngine::new(chunked_cfg).expect("chunked engine");

    let prompt_len = unchunked.tokenizer().encode(&prompt, true).len();
    assert!(prompt_len > 8, "prompt should require multiple chunks, got {prompt_len}");

    let out_unchunked = unchunked
        .generate(prompt.clone(), greedy(6))
        .expect("unchunked generate");
    let out_chunked = chunked
        .generate(prompt, greedy(6))
        .expect("chunked generate");

    assert!(
        chunked.stats().total_steps > unchunked.stats().total_steps,
        "chunked prefill ({} steps) should take more steps than unchunked ({} steps)",
        chunked.stats().total_steps,
        unchunked.stats().total_steps
    );
    assert_eq!(out_chunked.token_ids, out_unchunked.token_ids);
    assert_eq!(out_chunked.text, out_unchunked.text);
}

#[test]
fn preemption_recompute_completes_under_tight_blocks() {
    let prompts = vec![
        "xqzv plmn rtyu dfgh jklz".to_string(),
        "qwer tyui asdf ghjk zxcv".to_string(),
        "bnmq wert yuio pasd fghj".to_string(),
    ];
    let max_tokens = 12usize;
    let block_size = 4usize;

    let mut probe_cfg = base_config();
    probe_cfg.cache.block_size = block_size;
    let probe = LLMEngine::new(probe_cfg).expect("probe engine");
    let max_prompt_len = prompts
        .iter()
        .map(|p| probe.tokenizer().encode(p, true).len())
        .max()
        .unwrap();
    let max_seq_blocks = (max_prompt_len + max_tokens + block_size - 1) / block_size;
    let prompt_only_blocks = (max_prompt_len + block_size - 1) / block_size;
    // Fits 1 full sequence to completion and admits 2 prompts concurrently,
    // forcing preemption once they grow during decode.
    let tight_gpu_blocks = (2 * prompt_only_blocks).max(max_seq_blocks);

    let mut cfg = base_config();
    cfg.cache = CacheConfig {
        block_size,
        num_gpu_blocks: tight_gpu_blocks,
        num_swap_blocks: 0,
        enable_prefix_caching: false,
    };
    cfg.scheduler = SchedulerConfig {
        max_num_seqs: 4,
        max_num_batched_tokens: 256,
        max_model_len: cfg.model.max_position_embeddings,
        enable_chunked_prefill: false,
        preemption_mode: PreemptionMode::Recompute,
    };

    let mut engine = LLMEngine::new(cfg).expect("engine init");
    for (i, p) in prompts.iter().enumerate() {
        engine
            .add_request(Some(format!("recomp-{i}")), p.clone(), greedy(max_tokens), false)
            .expect("add request");
    }

    let results = engine.run_to_completion().expect("run_to_completion");
    assert_eq!(results.len(), 3);
    for out in &results {
        assert!(out.finished);
        assert_eq!(out.usage.completion_tokens, max_tokens);
    }

    let stats = engine.stats();
    assert_eq!(stats.gpu_blocks_used, 0);
    assert!(
        stats.total_preemptions > 0,
        "expected recompute preemption under tight blocks ({tight_gpu_blocks}), stats={stats:?}"
    );
}

#[test]
fn preemption_swap_completes_under_tight_blocks() {
    let prompts = vec![
        "xqzv plmn rtyu dfgh jklz".to_string(),
        "qwer tyui asdf ghjk zxcv".to_string(),
        "bnmq wert yuio pasd fghj".to_string(),
    ];
    let max_tokens = 12usize;
    let block_size = 4usize;

    let mut probe_cfg = base_config();
    probe_cfg.cache.block_size = block_size;
    let probe = LLMEngine::new(probe_cfg).expect("probe engine");
    let max_prompt_len = prompts
        .iter()
        .map(|p| probe.tokenizer().encode(p, true).len())
        .max()
        .unwrap();
    let max_seq_blocks = (max_prompt_len + max_tokens + block_size - 1) / block_size;
    let prompt_only_blocks = (max_prompt_len + block_size - 1) / block_size;
    let tight_gpu_blocks = (2 * prompt_only_blocks).max(max_seq_blocks);

    let mut cfg = base_config();
    cfg.cache = CacheConfig {
        block_size,
        num_gpu_blocks: tight_gpu_blocks,
        num_swap_blocks: 64,
        enable_prefix_caching: false,
    };
    cfg.scheduler = SchedulerConfig {
        max_num_seqs: 4,
        max_num_batched_tokens: 256,
        max_model_len: cfg.model.max_position_embeddings,
        enable_chunked_prefill: false,
        preemption_mode: PreemptionMode::Swap,
    };

    let mut engine = LLMEngine::new(cfg).expect("engine init");
    for (i, p) in prompts.iter().enumerate() {
        engine
            .add_request(Some(format!("swap-{i}")), p.clone(), greedy(max_tokens), false)
            .expect("add request");
    }

    let results = engine.run_to_completion().expect("run_to_completion");
    assert_eq!(results.len(), 3);
    for out in &results {
        assert!(out.finished);
        assert_eq!(out.usage.completion_tokens, max_tokens);
    }

    let stats = engine.stats();
    assert_eq!(stats.gpu_blocks_used, 0);
    assert_eq!(stats.cpu_blocks_used, 0);
    assert!(
        stats.total_preemptions > 0,
        "expected swap preemption under tight blocks ({tight_gpu_blocks}), stats={stats:?}"
    );
}

#[test]
fn streaming_callback_matches_final_output() {
    let mut engine = LLMEngine::new(base_config()).expect("engine init");
    let mut collected_text = String::new();
    let mut seen_tokens = Vec::new();
    let mut callback_count = 0usize;
    let mut saw_finished = false;

    let final_out = engine
        .generate_stream("Stream test prompt".into(), greedy(6), |out| {
            callback_count += 1;
            collected_text.push_str(&out.delta_text);
            if let Some(tok) = out.new_token_id {
                seen_tokens.push(tok);
            }
            if out.finished {
                saw_finished = true;
            }
        })
        .expect("generate_stream");

    assert!(final_out.finished);
    assert!(saw_finished);
    assert_eq!(callback_count, 6);
    assert_eq!(final_out.token_ids.len(), 6);
    assert_eq!(seen_tokens, final_out.token_ids);
    assert_eq!(collected_text, final_out.text);
}

#[test]
fn abort_request_removes_active_and_frees_blocks() {
    let mut engine = LLMEngine::new(base_config()).expect("engine init");

    let id_a = engine
        .add_request(Some("keep".into()), "Keep running prompt".into(), greedy(6), false)
        .expect("add keep");
    let id_b = engine
        .add_request(Some("drop".into()), "Abort me prompt".into(), greedy(6), false)
        .expect("add drop");

    // Execute one step so both requests allocate KV cache blocks.
    let _ = engine.step().expect("step 1");
    assert!(engine.stats().gpu_blocks_used > 0);

    assert!(engine.abort_request(&id_b));
    assert!(!engine.abort_request(&id_b));
    assert_eq!(engine.stats().total_requests_aborted, 1);

    let finished = engine.run_to_completion().expect("run_to_completion");
    assert_eq!(finished.len(), 1);
    assert_eq!(finished[0].request_id, id_a);
    assert_eq!(finished[0].usage.completion_tokens, 6);

    let stats = engine.stats();
    assert_eq!(stats.gpu_blocks_used, 0);
    assert_eq!(stats.num_requests_running, 0);
    assert_eq!(stats.num_requests_waiting, 0);
}

#[test]
fn prometheus_metrics_contains_expected_names_and_values() {
    let mut engine = LLMEngine::new(base_config()).expect("engine init");
    let _ = engine
        .generate("Metrics verification prompt".into(), greedy(4))
        .expect("generate");

    let metrics = engine.prometheus_metrics();
    assert!(metrics.contains("# HELP "));
    assert!(metrics.contains("# TYPE "));

    let required = [
        "vllm_num_requests_waiting",
        "vllm_num_requests_running",
        "vllm_num_requests_swapped",
        "vllm_num_requests_finished_total",
        "vllm_requests_received_total",
        "vllm_requests_aborted_total",
        "vllm_engine_steps_total",
        "vllm_prompt_tokens_total",
        "vllm_generation_tokens_total",
        "vllm_num_preemptions_total",
        "vllm_gpu_blocks_total",
        "vllm_gpu_blocks_used",
        "vllm_gpu_cache_usage_ratio",
        "vllm_prefix_cache_hits_total",
        "vllm_prefix_cache_queries_total",
        "vllm_prefix_cache_hit_rate",
        "vllm_avg_generation_throughput_toks_per_s",
    ];

    for name in required {
        let line = metrics
            .lines()
            .find(|l| l.starts_with(name) && l.as_bytes().get(name.len()) == Some(&b' '))
            .unwrap_or_else(|| panic!("missing metric line for {name} in:\n{metrics}"));
        let value_str = line.split_whitespace().nth(1).expect("metric value");
        let parsed: f64 = value_str
            .parse()
            .unwrap_or_else(|_| panic!("invalid numeric value '{value_str}' for {name}"));
        assert!(parsed.is_finite(), "non-finite value for {name}: {parsed}");
    }
}

#[test]
fn chat_completion_request_formatting_and_generation() {
    let mut engine = LLMEngine::new(base_config()).expect("engine init");
    let messages = vec![
        ChatMessage {
            role: "system".into(),
            content: "You are concise.".into(),
        },
        ChatMessage {
            role: "user".into(),
            content: "Say hi.".into(),
        },
    ];

    let req_id = engine
        .add_chat_request(Some("chat-1".into()), &messages, greedy(5), false)
        .expect("add_chat_request");
    assert_eq!(req_id, "chat-1");

    let results = engine.run_to_completion().expect("run_to_completion");
    assert_eq!(results.len(), 1);
    let out = &results[0];
    assert!(out.finished);
    assert_eq!(out.request_id, "chat-1");
    assert_eq!(out.usage.completion_tokens, 5);
    assert!(out.prompt.contains("You are concise."));
    assert!(out.prompt.contains("Say hi."));
    assert!(out.usage.prompt_tokens > 0);
}

#[test]
fn stop_string_truncates_and_finishes_with_stop() {
    let mut engine = LLMEngine::new(base_config()).expect("engine init");
    let prompt = "Stop string test prompt".to_string();

    let baseline = engine
        .generate(prompt.clone(), greedy(8))
        .expect("baseline generate");
    if let Some(ch) = baseline.text.chars().nth(2) {
        let stop = ch.to_string();
        let params = SamplingParams {
            max_tokens: 8,
            temperature: 0.0,
            ignore_eos: true,
            stop_strings: vec![stop.clone()],
            ..SamplingParams::default()
        };
        let stopped = engine.generate(prompt, params).expect("stopped generate");
        assert!(stopped.finished);
        assert_eq!(stopped.finish_reason, Some(FinishReason::Stop));
        assert!(
            !stopped.text.contains(&stop),
            "output '{}' should be truncated before stop string '{}'",
            stopped.text,
            stop
        );
    }
}
