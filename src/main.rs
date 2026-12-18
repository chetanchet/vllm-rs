use std::io::{self, Write};
use std::process::ExitCode;
use std::time::Instant;

use vllm_rs::config::{EngineConfig, ModelConfig};
use vllm_rs::engine::LLMEngine;
use vllm_rs::model::{inspect_safetensors_file, LlamaModel};
use vllm_rs::server::Server;
use vllm_rs::tokenizer::Tokenizer;
use vllm_rs::types::{EngineError, PreemptionMode, Result, SamplingParams};

const VERSION: &str = env!("CARGO_PKG_VERSION");

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if let Err(err) = run(&args) {
        eprintln!("error: {err}");
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}

fn run(args: &[String]) -> Result<()> {
    let Some(cmd) = args.first().map(String::as_str) else {
        print_help();
        return Ok(());
    };

    match cmd {
        "-h" | "--help" | "help" => {
            print_help();
            Ok(())
        }
        "-V" | "--version" | "version" => {
            println!("vllm-rs {VERSION}");
            Ok(())
        }
        "serve" => cmd_serve(&args[1..]),
        "generate" => cmd_generate(&args[1..]),
        "bench" => cmd_bench(&args[1..]),
        "inspect-safetensors" => cmd_inspect_safetensors(&args[1..]),
        other => Err(EngineError::InvalidInput(format!(
            "unknown subcommand '{other}'. Run with --help for usage."
        ))),
    }
}

fn print_help() {
    println!(
        "\
vllm-rs {VERSION} — Pure-Rust LLM inference engine with PagedAttention & continuous batching

USAGE:
    vllm-rs <SUBCOMMAND> [OPTIONS]

SUBCOMMANDS:
    serve                  Start the OpenAI-compatible HTTP/1.1 server
    generate               Run a single text generation request
    bench                  Run a continuous-batching & prefix-caching benchmark
    inspect-safetensors    Inspect header, metadata, and tensors of a .safetensors file

GLOBAL OPTIONS:
    -h, --help             Print help information
    -V, --version          Print version information

SERVE OPTIONS:
    --host <HOST>                  Bind host (default: 127.0.0.1)
    --port <PORT>                  Bind port (default: 8000)
    --preset <tiny|small>          Model preset (default: tiny)
    --model-config <PATH>          Path to model config JSON
    --weights <PATH>               Path to .safetensors weights file
    --tokenizer <PATH>             Path to HuggingFace tokenizer.json
    --block-size <N>               KV cache tokens per block (default: 16)
    --num-gpu-blocks <N>           Total GPU KV cache blocks (default: 128)
    --num-swap-blocks <N>          Total CPU swap KV cache blocks (default: 64)
    --max-num-seqs <N>             Max concurrent running sequences (default: 16)
    --max-num-batched-tokens <N>   Max tokens scheduled per step (default: 256)
    --max-model-len <N>            Max sequence length (default: model max_position_embeddings)
    --no-prefix-caching            Disable automatic prefix caching
    --no-chunked-prefill           Disable chunked prefill
    --preemption-mode <MODE>       recompute | swap (default: recompute)
    --api-key <KEY>                Require Authorization: Bearer <KEY> on /v1/* endpoints

GENERATE OPTIONS:
    --prompt <TEXT>                Prompt text (default: \"Hello, world!\")
    --max-tokens <N>               Maximum tokens to generate (default: 32)
    --temperature <F>              Sampling temperature; 0.0 for greedy (default: 0.0)
    --top-p <F>                    Nucleus sampling p (default: 1.0)
    --top-k <N>                    Top-k sampling limit; 0 disables (default: 0)
    --seed <U64>                   Optional sampling RNG seed
    --stream                       Stream tokens to stdout as they are generated
    --stats                        Print engine stats to stderr after completion
    --preset <tiny|small>          Model preset (default: tiny)
    --model-config <PATH>          Path to model config JSON
    --weights <PATH>               Path to .safetensors weights file
    --tokenizer <PATH>             Path to HuggingFace tokenizer.json

BENCH OPTIONS:
    --num-requests <N>             Total requests to submit (default: 16)
    --prompt-len <N>               Approximate prompt length in tokens (default: 32)
    --max-tokens <N>               Max completion tokens per request (default: 16)
    --concurrency <N>              Alias for --max-num-seqs (default: 8)
    --max-num-seqs <N>             Max concurrent running sequences (default: 8)
    --block-size <N>               KV cache tokens per block (default: 16)
    --num-gpu-blocks <N>           Total GPU KV cache blocks (default: 128)
    --prefix-len <N>               Shared prefix length in tokens (default: 16)
    --no-prefix-caching            Disable automatic prefix caching
    --no-chunked-prefill           Disable chunked prefill
    --preemption-mode <MODE>       recompute | swap (default: recompute)
    --preset <tiny|small>          Model preset (default: tiny)"
    );
}

struct ArgIter<'a> {
    args: &'a [String],
    idx: usize,
}

impl<'a> ArgIter<'a> {
    fn new(args: &'a [String]) -> Self {
        Self { args, idx: 0 }
    }

    fn next(&mut self) -> Option<&'a str> {
        let s = self.args.get(self.idx).map(String::as_str);
        if s.is_some() {
            self.idx += 1;
        }
        s
    }

    /// Split `--flag=value` into `("--flag", Some("value"))` or read next arg as value.
    fn split_flag(&mut self, arg: &'a str) -> (&'a str, Option<&'a str>) {
        if let Some((k, v)) = arg.split_once('=') {
            (k, Some(v))
        } else {
            (arg, None)
        }
    }

    fn require_value(&mut self, flag: &str, inline: Option<&'a str>) -> Result<&'a str> {
        if let Some(v) = inline {
            return Ok(v);
        }
        self.next()
            .ok_or_else(|| EngineError::InvalidInput(format!("missing value for {flag}")))
    }
}

fn parse_usize(flag: &str, raw: &str) -> Result<usize> {
    raw.parse::<usize>()
        .map_err(|_| EngineError::InvalidInput(format!("invalid integer for {flag}: '{raw}'")))
}

fn parse_u16(flag: &str, raw: &str) -> Result<u16> {
    raw.parse::<u16>()
        .map_err(|_| EngineError::InvalidInput(format!("invalid port for {flag}: '{raw}'")))
}

fn parse_u64(flag: &str, raw: &str) -> Result<u64> {
    raw.parse::<u64>()
        .map_err(|_| EngineError::InvalidInput(format!("invalid u64 for {flag}: '{raw}'")))
}

fn parse_f32(flag: &str, raw: &str) -> Result<f32> {
    raw.parse::<f32>()
        .map_err(|_| EngineError::InvalidInput(format!("invalid float for {flag}: '{raw}'")))
}

fn parse_preemption_mode(raw: &str) -> Result<PreemptionMode> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "recompute" => Ok(PreemptionMode::Recompute),
        "swap" => Ok(PreemptionMode::Swap),
        other => Err(EngineError::InvalidInput(format!(
            "invalid --preemption-mode '{other}' (expected 'recompute' or 'swap')"
        ))),
    }
}

fn model_from_preset(preset: &str) -> Result<ModelConfig> {
    match preset.trim().to_ascii_lowercase().as_str() {
        "tiny" => Ok(ModelConfig::tiny()),
        "small" => Ok(ModelConfig::small()),
        other => Err(EngineError::InvalidInput(format!(
            "invalid --preset '{other}' (expected 'tiny' or 'small')"
        ))),
    }
}

fn build_engine(
    mut cfg: EngineConfig,
    preset: &str,
    model_config_path: Option<String>,
    weights_path: Option<String>,
    tokenizer_path: Option<String>,
    explicit_max_model_len: Option<usize>,
) -> Result<LLMEngine> {
    cfg.model = if let Some(path) = model_config_path {
        ModelConfig::from_json_file(path)?
    } else {
        model_from_preset(preset)?
    };

    if let Some(ref w) = weights_path {
        cfg.model.weights_path = Some(w.clone());
    }
    if let Some(ref t) = tokenizer_path {
        cfg.model.tokenizer_path = Some(t.clone());
    }

    cfg.scheduler.max_model_len =
        explicit_max_model_len.unwrap_or(cfg.model.max_position_embeddings);
    cfg.validate()?;

    let mut model = LlamaModel::from_config(cfg.model.clone())?;
    if let Some(ref w) = weights_path {
        let loaded = model.load_safetensors(w)?;
        eprintln!("loaded {loaded} tensors from {w}");
    }

    let tokenizer = if let Some(ref t) = tokenizer_path {
        Tokenizer::from_hf_json_file(t)?
    } else {
        Tokenizer::builtin(cfg.model.vocab_size)
    };

    LLMEngine::with_components(cfg, model, tokenizer)
}

fn cmd_serve(args: &[String]) -> Result<()> {
    let mut cfg = EngineConfig::tiny();
    let mut preset = "tiny".to_string();
    let mut model_config_path: Option<String> = None;
    let mut weights_path: Option<String> = None;
    let mut tokenizer_path: Option<String> = None;
    let mut explicit_max_model_len: Option<usize> = None;

    let mut iter = ArgIter::new(args);
    while let Some(arg) = iter.next() {
        let (flag, inline) = iter.split_flag(arg);
        match flag {
            "-h" | "--help" => {
                print_help();
                return Ok(());
            }
            "--host" => cfg.server.host = iter.require_value(flag, inline)?.to_string(),
            "--port" => cfg.server.port = parse_u16(flag, iter.require_value(flag, inline)?)?,
            "--preset" => preset = iter.require_value(flag, inline)?.to_string(),
            "--model-config" => {
                model_config_path = Some(iter.require_value(flag, inline)?.to_string());
            }
            "--weights" => weights_path = Some(iter.require_value(flag, inline)?.to_string()),
            "--tokenizer" => tokenizer_path = Some(iter.require_value(flag, inline)?.to_string()),
            "--block-size" => {
                cfg.cache.block_size = parse_usize(flag, iter.require_value(flag, inline)?)?;
            }
            "--num-gpu-blocks" => {
                cfg.cache.num_gpu_blocks = parse_usize(flag, iter.require_value(flag, inline)?)?;
            }
            "--num-swap-blocks" => {
                cfg.cache.num_swap_blocks = parse_usize(flag, iter.require_value(flag, inline)?)?;
            }
            "--max-num-seqs" => {
                cfg.scheduler.max_num_seqs = parse_usize(flag, iter.require_value(flag, inline)?)?;
            }
            "--max-num-batched-tokens" => {
                cfg.scheduler.max_num_batched_tokens =
                    parse_usize(flag, iter.require_value(flag, inline)?)?;
            }
            "--max-model-len" => {
                explicit_max_model_len =
                    Some(parse_usize(flag, iter.require_value(flag, inline)?)?);
            }
            "--no-prefix-caching" => cfg.cache.enable_prefix_caching = false,
            "--no-chunked-prefill" => cfg.scheduler.enable_chunked_prefill = false,
            "--preemption-mode" => {
                cfg.scheduler.preemption_mode =
                    parse_preemption_mode(iter.require_value(flag, inline)?)?;
            }
            "--api-key" => {
                cfg.server.api_key = Some(iter.require_value(flag, inline)?.to_string());
            }
            other => {
                return Err(EngineError::InvalidInput(format!(
                    "unknown flag for serve: '{other}'"
                )));
            }
        }
    }

    let bind_addr = cfg.server.bind_addr();
    let engine = build_engine(
        cfg,
        &preset,
        model_config_path,
        weights_path,
        tokenizer_path,
        explicit_max_model_len,
    )?;

    let model_name = engine.config().model.name.clone();
    let params = engine.model().num_parameters();
    println!(
        "vllm-rs server listening on http://{bind_addr} (model={model_name}, params={params}, \
         block_size={}, gpu_blocks={}, swap_blocks={}, prefix_caching={}, chunked_prefill={}, preemption={:?})",
        engine.config().cache.block_size,
        engine.config().cache.num_gpu_blocks,
        engine.config().cache.num_swap_blocks,
        engine.config().cache.enable_prefix_caching,
        engine.config().scheduler.enable_chunked_prefill,
        engine.config().scheduler.preemption_mode,
    );

    Server::new(engine).bind_and_serve()
}

fn cmd_generate(args: &[String]) -> Result<()> {
    let cfg = EngineConfig::tiny();
    let mut preset = "tiny".to_string();
    let mut model_config_path: Option<String> = None;
    let mut weights_path: Option<String> = None;
    let mut tokenizer_path: Option<String> = None;
    let mut prompt = "Hello, world!".to_string();
    let mut max_tokens: usize = 32;
    let mut temperature: f32 = 0.0;
    let mut top_p: f32 = 1.0;
    let mut top_k: usize = 0;
    let mut seed: Option<u64> = None;
    let mut stream = false;
    let mut show_stats = false;

    let mut iter = ArgIter::new(args);
    while let Some(arg) = iter.next() {
        let (flag, inline) = iter.split_flag(arg);
        match flag {
            "-h" | "--help" => {
                print_help();
                return Ok(());
            }
            "--prompt" => prompt = iter.require_value(flag, inline)?.to_string(),
            "--max-tokens" => max_tokens = parse_usize(flag, iter.require_value(flag, inline)?)?,
            "--temperature" => temperature = parse_f32(flag, iter.require_value(flag, inline)?)?,
            "--top-p" => top_p = parse_f32(flag, iter.require_value(flag, inline)?)?,
            "--top-k" => top_k = parse_usize(flag, iter.require_value(flag, inline)?)?,
            "--seed" => seed = Some(parse_u64(flag, iter.require_value(flag, inline)?)?),
            "--stream" => stream = true,
            "--stats" => show_stats = true,
            "--preset" => preset = iter.require_value(flag, inline)?.to_string(),
            "--model-config" => {
                model_config_path = Some(iter.require_value(flag, inline)?.to_string());
            }
            "--weights" => weights_path = Some(iter.require_value(flag, inline)?.to_string()),
            "--tokenizer" => tokenizer_path = Some(iter.require_value(flag, inline)?.to_string()),
            other => {
                return Err(EngineError::InvalidInput(format!(
                    "unknown flag for generate: '{other}'"
                )));
            }
        }
    }

    let sampling = SamplingParams {
        max_tokens,
        temperature,
        top_p,
        top_k,
        seed,
        ..SamplingParams::default()
    };
    sampling.validate()?;

    let mut engine = build_engine(
        cfg,
        &preset,
        model_config_path,
        weights_path,
        tokenizer_path,
        None,
    )?;

    let t0 = Instant::now();
    let output = if stream {
        let out = engine.generate_stream(prompt, sampling, |chunk| {
            if !chunk.delta_text.is_empty() {
                print!("{}", chunk.delta_text);
                let _ = io::stdout().flush();
            }
        })?;
        println!();
        out
    } else {
        let out = engine.generate(prompt, sampling)?;
        println!("{}", out.text);
        out
    };
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    if show_stats {
        let stats = engine.stats();
        eprintln!(
            "stats: prompt_tokens={} completion_tokens={} cached_tokens={} elapsed={elapsed_ms:.2}ms \
             tok/s={:.2} finish={:?} gpu_blocks={}/{} prefix_hit_rate={:.1}%",
            output.usage.prompt_tokens,
            output.usage.completion_tokens,
            output.usage.cached_tokens,
            stats.tokens_per_second,
            output.finish_reason,
            stats.gpu_blocks_used,
            stats.gpu_blocks_total,
            stats.prefix_cache_hit_rate * 100.0,
        );
    }

    Ok(())
}

fn cmd_bench(args: &[String]) -> Result<()> {
    let mut cfg = EngineConfig::tiny();
    cfg.scheduler.max_num_seqs = 8;
    let mut preset = "tiny".to_string();
    let mut num_requests: usize = 16;
    let mut prompt_len: usize = 32;
    let mut max_tokens: usize = 16;
    let mut prefix_len: usize = 16;

    let mut iter = ArgIter::new(args);
    while let Some(arg) = iter.next() {
        let (flag, inline) = iter.split_flag(arg);
        match flag {
            "-h" | "--help" => {
                print_help();
                return Ok(());
            }
            "--num-requests" => {
                num_requests = parse_usize(flag, iter.require_value(flag, inline)?)?;
            }
            "--prompt-len" => {
                prompt_len = parse_usize(flag, iter.require_value(flag, inline)?)?;
            }
            "--max-tokens" => {
                max_tokens = parse_usize(flag, iter.require_value(flag, inline)?)?;
            }
            "--concurrency" | "--max-num-seqs" => {
                cfg.scheduler.max_num_seqs = parse_usize(flag, iter.require_value(flag, inline)?)?;
            }
            "--block-size" => {
                cfg.cache.block_size = parse_usize(flag, iter.require_value(flag, inline)?)?;
            }
            "--num-gpu-blocks" => {
                cfg.cache.num_gpu_blocks = parse_usize(flag, iter.require_value(flag, inline)?)?;
            }
            "--prefix-len" => {
                prefix_len = parse_usize(flag, iter.require_value(flag, inline)?)?;
            }
            "--no-prefix-caching" => cfg.cache.enable_prefix_caching = false,
            "--no-chunked-prefill" => cfg.scheduler.enable_chunked_prefill = false,
            "--preemption-mode" => {
                cfg.scheduler.preemption_mode =
                    parse_preemption_mode(iter.require_value(flag, inline)?)?;
            }
            "--preset" => preset = iter.require_value(flag, inline)?.to_string(),
            other => {
                return Err(EngineError::InvalidInput(format!(
                    "unknown flag for bench: '{other}'"
                )));
            }
        }
    }

    if num_requests == 0 {
        return Err(EngineError::InvalidInput("--num-requests must be > 0".into()));
    }
    if max_tokens == 0 {
        return Err(EngineError::InvalidInput("--max-tokens must be > 0".into()));
    }

    let mut engine = build_engine(cfg, &preset, None, None, None, None)?;
    let max_len = engine.config().scheduler.max_model_len;
    let clamped_prompt_len = prompt_len
        .max(1)
        .min(max_len.saturating_sub(max_tokens + 2).max(1));
    let clamped_prefix_len = prefix_len.min(clamped_prompt_len.saturating_sub(1));

    let shared_prefix = build_token_budget_text(engine.tokenizer(), "p", clamped_prefix_len);
    let mut submit_times: std::collections::HashMap<String, Instant> =
        std::collections::HashMap::with_capacity(num_requests);
    let mut latencies_ms: Vec<f64> = Vec::with_capacity(num_requests);
    let mut total_prompt_tokens = 0usize;
    let mut total_completion_tokens = 0usize;
    let mut total_cached_tokens = 0usize;
    let mut peak_gpu_blocks_used = 0usize;

    let sampling = SamplingParams {
        max_tokens,
        temperature: 0.0,
        ignore_eos: true,
        ..SamplingParams::default()
    };

    let bench_start = Instant::now();
    for i in 0..num_requests {
        let suffix_len = clamped_prompt_len.saturating_sub(clamped_prefix_len).max(1);
        let suffix = build_token_budget_text(engine.tokenizer(), &format!("{i}"), suffix_len);
        let prompt = if clamped_prefix_len > 0 {
            format!("{shared_prefix}{suffix}")
        } else {
            suffix
        };
        let req_id = format!("bench-{i}");
        submit_times.insert(req_id.clone(), Instant::now());
        engine.add_request(Some(req_id), prompt, sampling.clone(), false)?;
    }

    while engine.has_unfinished_requests() {
        let outputs = engine.step()?;
        let cur_stats = engine.stats();
        peak_gpu_blocks_used = peak_gpu_blocks_used.max(cur_stats.gpu_blocks_used);
        for out in outputs {
            if out.finished {
                if let Some(t0) = submit_times.remove(&out.request_id) {
                    latencies_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
                }
                total_prompt_tokens += out.usage.prompt_tokens;
                total_completion_tokens += out.usage.completion_tokens;
                total_cached_tokens += out.usage.cached_tokens;
            }
        }
    }
    let elapsed_secs = bench_start.elapsed().as_secs_f64().max(1e-9);
    let stats = engine.stats();

    latencies_ms.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let avg_lat = if latencies_ms.is_empty() {
        0.0
    } else {
        latencies_ms.iter().sum::<f64>() / latencies_ms.len() as f64
    };
    let p50_lat = percentile(&latencies_ms, 50.0);
    let p99_lat = percentile(&latencies_ms, 99.0);

    let req_per_sec = num_requests as f64 / elapsed_secs;
    let out_tok_per_sec = total_completion_tokens as f64 / elapsed_secs;
    let total_tok_per_sec = (total_prompt_tokens + total_completion_tokens) as f64 / elapsed_secs;
    let peak_util = if stats.gpu_blocks_total > 0 {
        (peak_gpu_blocks_used as f64 / stats.gpu_blocks_total as f64) * 100.0
    } else {
        0.0
    };

    println!("=== vllm-rs benchmark ===");
    println!(
        "Config: preset={preset} requests={num_requests} max_num_seqs={} block_size={} \
         gpu_blocks={} prefix_caching={} chunked_prefill={} preemption={:?}",
        engine.config().scheduler.max_num_seqs,
        engine.config().cache.block_size,
        engine.config().cache.num_gpu_blocks,
        engine.config().cache.enable_prefix_caching,
        engine.config().scheduler.enable_chunked_prefill,
        engine.config().scheduler.preemption_mode,
    );
    println!("Elapsed:              {elapsed_secs:.3} s");
    println!(
        "Tokens:               prompt={total_prompt_tokens} completion={total_completion_tokens} cached={total_cached_tokens}"
    );
    println!("Throughput:           {out_tok_per_sec:.1} out tok/s | {total_tok_per_sec:.1} total tok/s | {req_per_sec:.2} req/s");
    println!("Latency (ms):         avg={avg_lat:.2} | p50={p50_lat:.2} | p99={p99_lat:.2}");
    println!("Avg TTFT (ms):        {:.2}", stats.avg_ttft_ms);
    println!(
        "Prefix cache hit:     {:.2}% ({}/{})",
        stats.prefix_cache_hit_rate * 100.0,
        stats.prefix_cache_hits,
        stats.prefix_cache_queries
    );
    println!("Preemptions:          {}", stats.total_preemptions);
    println!(
        "KV block utilization: peak={}/{} ({peak_util:.1}%) | final={}/{}",
        peak_gpu_blocks_used,
        stats.gpu_blocks_total,
        stats.gpu_blocks_used,
        stats.gpu_blocks_total
    );

    Ok(())
}

fn build_token_budget_text(tokenizer: &Tokenizer, tag: &str, target_tokens: usize) -> String {
    if target_tokens == 0 {
        return String::new();
    }
    let mut out = String::new();
    out.push_str(tag);
    let mut step = 0usize;
    while tokenizer.encode(&out, false).len() < target_tokens {
        let ch = (b'a' + (step % 26) as u8) as char;
        out.push(ch);
        step += 1;
        if step > target_tokens.saturating_mul(4).saturating_add(16) {
            break;
        }
    }
    while out.len() > 1 && tokenizer.encode(&out, false).len() > target_tokens {
        out.pop();
    }
    out
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((p / 100.0) * (sorted.len() - 1) as f64).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn cmd_inspect_safetensors(args: &[String]) -> Result<()> {
    let Some(path) = args.first() else {
        return Err(EngineError::InvalidInput(
            "usage: vllm-rs inspect-safetensors <path>".into(),
        ));
    };
    if path == "-h" || path == "--help" {
        print_help();
        return Ok(());
    }

    let info = inspect_safetensors_file(path)?;
    println!("File:          {path}");
    println!("File size:     {} bytes", info.total_file_bytes);
    println!("Header length: {} bytes", info.header_len);
    println!("Tensor count:  {}", info.tensors.len());

    if !info.metadata.is_empty() {
        println!("\nMetadata:");
        let mut keys: Vec<&String> = info.metadata.keys().collect();
        keys.sort();
        for k in keys {
            println!("  {k}: {}", info.metadata[k]);
        }
    }

    let mut total_params: u64 = 0;
    println!("\nTensors:");
    println!(
        "  {:<42} {:<8} {:<20} {:>12} {:>22}",
        "NAME", "DTYPE", "SHAPE", "ELEMENTS", "BYTE OFFSETS"
    );
    for t in &info.tensors {
        let numel: u64 = if t.shape.is_empty() {
            1
        } else {
            t.shape.iter().fold(1u64, |acc, &d| acc.saturating_mul(d as u64))
        };
        total_params = total_params.saturating_add(numel);
        let shape_str = format!("{:?}", t.shape);
        let offset_str = format!("[{}, {})", t.data_offsets[0], t.data_offsets[1]);
        println!(
            "  {:<42} {:<8} {:<20} {:>12} {:>22}",
            t.name, t.dtype, shape_str, numel, offset_str
        );
    }

    println!("\nTotal parameters: {total_params}");
    Ok(())
}
