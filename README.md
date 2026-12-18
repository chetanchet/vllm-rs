# vllm-rs

A modular, vLLM-inspired LLM inference engine written in pure Rust with only two runtime dependencies: `serde` and `serde_json`.

`vllm-rs` implements the core systems architecture of modern LLM serving—PagedAttention block allocation, Copy-on-Write (CoW), Automatic Prefix Caching (APC), continuous iteration-level batching, chunked prefill, preemption (`recompute` and `swap`), a pure-Rust `f32` Llama-style GQA Transformer with Safetensors loading, and an OpenAI-compatible HTTP/1.1 + SSE server—without CUDA, `tokio`, `candle`, or other heavy runtime dependencies.

## Scope & Intent

`vllm-rs` is a **reference pure-Rust CPU inference engine** designed for architectural clarity, experimentation, testing, and lightweight CPU serving.

- By default, models are initialized deterministically with SplitMix64 Xavier-scaled synthetic weights (`tiny` and `small` presets) so the engine, scheduler, KV cache, tokenizer, and HTTP server run immediately with zero external downloads.
- Real HuggingFace Llama-format weights can be loaded from `.safetensors` files (`F32`, `F16`, and `BF16`, converted to `f32`) alongside HuggingFace `tokenizer.json` vocabularies and custom JSON model configs.
- Execution runs purely on CPU in `f32` over `std::net` + OS threads—no GPU acceleration, quantized kernels, or async runtime required.

## Key Features

- **PagedAttention KV Cache & Copy-on-Write**: Contiguous paged `KvCachePool` laid out as `[layer, block_id, slot_offset, kv_head, head_dim]` across primary (GPU-modeled) and swap (CPU-modeled) pools, paired with `BlockManager` reference counting, zero-copy `fork`, and automatic CoW splitting on shared partial tail blocks.
- **Automatic Prefix Caching (APC)**: Deterministic chained 64-bit content hashing (FNV-1a + SplitMix64) over full KV blocks with an intrusive O(1) doubly-linked LRU eviction list. Caps reused prefix blocks at `(tokens.len() - 1) / block_size` so the final prompt token always computes logits.
- **Continuous Iteration-Level Batching**: `Scheduler` manages FCFS `waiting`, `running`, and `swapped` queues, prioritizing active sequences, then swapped-in sequences, then newly admitted waiting sequences under `max_num_seqs` and `max_num_batched_tokens` budgets.
- **Chunked Prefill**: Splits long prefills across steps within `max_num_batched_tokens` (toggleable via `--no-chunked-prefill`) so decode iterations stay responsive alongside prefill work.
- **Preemption (`recompute` | `swap`)**: Under KV block pressure, preempts the lowest-priority tail of `running` sequences either by resetting them to `waiting` for recomputation (`Recompute`, default) or swapping blocks out to the CPU swap pool (`Swap`, falling back to `Recompute` when swap blocks run low).
- **Pure-Rust Llama-Style Transformer**: `f32` decoder implementing RMSNorm, NeoX/half-split RoPE, SwiGLU MLP, Grouped-Query Attention (GQA), causal PagedAttention reading directly through logical-to-physical `block_table`s, and optional tied embeddings.
- **Safetensors Loader & Inspector**: Header validation (100 MiB cap, bounds/shape/overflow checks) plus `F32`/`F16`/`BF16` decoding into `LlamaModel` weights (`model.embed_tokens.weight`, `model.layers.{i}.*`, `model.norm.weight`, `lm_head.weight`).
- **Configurable Token Sampler**: Greedy argmax (NaN-safe, deterministic lowest-index tie-break), temperature scaling, `top_k`, `top_p` (nucleus), `min_p`, `repetition_penalty`, `presence_penalty`, `frequency_penalty`, stop token IDs, stop strings, and deterministic SplitMix64 seeding.
- **Tokenizer**: Lossless built-in byte + subword tokenizer (special tokens `0..8` including chat control tokens `<|system|>`, `<|user|>`, `<|assistant|>`, `<|end|>`, raw bytes `8..264`, and common English/code subwords) plus a HuggingFace `tokenizer.json` loader supporting `model.vocab` objects/arrays, `added_tokens`, and `<0xXX>` byte tokens.
- **OpenAI-Compatible HTTP/1.1 + SSE Server**: Pure `std::net::TcpListener` server with CORS (`OPTIONS`), optional constant-time Bearer auth on `/v1/*`, concurrent request output buffering (`OutputBus` + `Condvar`) so continuous batching never drops tokens, and streaming SSE responses (`data: {...}\n\n` terminated by `data: [DONE]\n\n`).
- **Prometheus Metrics**: `GET /metrics` exposes engine, queue, KV cache, prefix cache, latency, and throughput metrics in Prometheus text exposition format 0.0.4.
- **CLI Subcommands**: `serve`, `generate`, `bench`, and `inspect-safetensors`.

## Architecture

```mermaid
flowchart LR
    Client["HTTP / CLI Client"] --> Server["server.rs (HTTP/1.1 + SSE)"]
    Server --> Engine["engine.rs (LLMEngine)"]
    Client --> Engine

    Engine --> Tok["tokenizer.rs (Tokenizer)"]
    Engine --> Sched["scheduler.rs (Continuous Batching)"]
    Sched --> BM["block_manager.rs (Paged KV + APC + CoW)"]
    Sched --> Plan["SchedulerOutput"]

    Plan --> KV["model/attention.rs (KvCachePool)"]
    Plan --> Model["model/transformer.rs (LlamaModel)"]
    Model --> Ops["model/ops.rs (RMSNorm / RoPE / SwiGLU)"]
    Model <--> KV

    Model --> Logits["Batch Logits"]
    Logits --> Sampler["sampler.rs (Sampler)"]
    Sampler -->|"Next tokens"| Sched
    Sampler --> Engine
    Engine --> Metrics["Prometheus /metrics & EngineStats"]
```

## Quick Start

### Build

```bash
cargo build --release --locked
```

Run the test suite:

```bash
cargo test --locked
```

### Generate Text

Run a single prompt with greedy decoding and print engine stats to `stderr`:

```bash
./target/release/vllm-rs generate \
  --prompt "Hello, world!" \
  --max-tokens 32 \
  --temperature 0.0 \
  --stats
```

Stream tokens incrementally with sampling parameters:

```bash
./target/release/vllm-rs generate \
  --preset small \
  --prompt "Explain PagedAttention" \
  --max-tokens 64 \
  --temperature 0.8 \
  --top-p 0.9 \
  --top-k 40 \
  --seed 123 \
  --stream
```

### Run the Benchmark

Benchmark continuous batching and automatic prefix caching with shared-prefix prompts:

```bash
# Prefix caching enabled (default)
./target/release/vllm-rs bench \
  --num-requests 16 \
  --prompt-len 32 \
  --max-tokens 16 \
  --prefix-len 16 \
  --max-num-seqs 4

# Compare with prefix caching disabled
./target/release/vllm-rs bench \
  --num-requests 16 \
  --prompt-len 32 \
  --max-tokens 16 \
  --prefix-len 16 \
  --max-num-seqs 4 \
  --no-prefix-caching
```

#### Verified Benchmark Results

Synthetic `preset=tiny` CPU benchmark on 2 vCPUs (release binary, `num_requests=16`, `prompt_len=32`, `max_tokens=16`, `prefix_len=16`, `max_num_seqs=4`, `block_size=16`, `gpu_blocks=128`):

| Metric | Prefix Caching ON | Prefix Caching OFF |
| :--- | :---: | :---: |
| Elapsed | `0.023 s` | `0.035 s` |
| Cached tokens | `192` | `0` |
| Output tok/s | `11144.9` | `7355.5` |
| Total tok/s | `34131.4` | `22526.4` |
| Req/s | `696.56` | `459.72` |
| Latency avg / p50 / p99 (ms) | `14.47 / 17.02 / 22.36` | `22.19 / 27.01 / 34.15` |
| Avg TTFT (ms) | `11.56` | `18.69` |
| Prefix cache hit | `37.50% (12/32)` | `0.00% (0/0)` |
| Preemptions | `0` | `0` |
| KV blocks peak / final | `12/128 (9.4%) / 0/128` | `12/128 (9.4%) / 0/128` |

With shared 16-token prefixes, Automatic Prefix Caching increased output throughput by **+51.5%** (`7355.5` → `11144.9 tok/s`) and reduced average TTFT by **-38.1%** (`18.69` → `11.56 ms`).

### Inspect a Safetensors File

Read the header, metadata, tensor shapes, dtypes, element counts, and byte offsets without loading tensor payloads:

```bash
./target/release/vllm-rs inspect-safetensors path/to/model.safetensors
```

### Start the HTTP Server

```bash
./target/release/vllm-rs serve \
  --host 127.0.0.1 \
  --port 8000 \
  --preset tiny \
  --block-size 16 \
  --num-gpu-blocks 128 \
  --num-swap-blocks 64 \
  --max-num-seqs 16 \
  --max-num-batched-tokens 256 \
  --preemption-mode recompute
```

Load custom model config, weights, tokenizer, and require Bearer authentication on `/v1/*`:

```bash
./target/release/vllm-rs serve \
  --model-config path/to/config.json \
  --weights path/to/model.safetensors \
  --tokenizer path/to/tokenizer.json \
  --api-key my-secret-key
```

## CLI Reference

All options accept both `--flag value` and `--flag=value`. Global flags: `-h` / `--help`, `-V` / `--version`.

### `serve`

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--host <HOST>` | `127.0.0.1` | Bind host |
| `--port <PORT>` | `8000` | Bind port |
| `--preset <tiny\|small>` | `tiny` | Built-in `ModelConfig` preset |
| `--model-config <PATH>` | — | Path to a `ModelConfig` JSON file |
| `--weights <PATH>` | — | Path to `.safetensors` weights (`F32`/`F16`/`BF16`) |
| `--tokenizer <PATH>` | — | Path to HuggingFace `tokenizer.json` |
| `--block-size <N>` | `16` | KV cache tokens per physical block |
| `--num-gpu-blocks <N>` | `128` | Total primary (GPU-modeled) KV cache blocks |
| `--num-swap-blocks <N>` | `64` | Total CPU swap KV cache blocks |
| `--max-num-seqs <N>` | `16` | Maximum concurrent running sequences |
| `--max-num-batched-tokens <N>` | `256` | Maximum tokens scheduled per engine step |
| `--max-model-len <N>` | model `max_position_embeddings` | Maximum total sequence length |
| `--no-prefix-caching` | enabled | Disable automatic prefix caching |
| `--no-chunked-prefill` | enabled | Disable chunked prefill |
| `--preemption-mode <MODE>` | `recompute` | `recompute` or `swap` |
| `--api-key <KEY>` | — | Require `Authorization: Bearer <KEY>` on `/v1/*` |

### `generate`

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--prompt <TEXT>` | `"Hello, world!"` | Prompt text |
| `--max-tokens <N>` | `32` | Maximum tokens to generate |
| `--temperature <F>` | `0.0` | Sampling temperature (`0.0` = greedy) |
| `--top-p <F>` | `1.0` | Nucleus sampling probability cutoff |
| `--top-k <N>` | `0` | Top-k limit (`0` disables) |
| `--seed <U64>` | — | Optional deterministic sampling RNG seed |
| `--stream` | off | Stream output tokens to `stdout` |
| `--stats` | off | Print engine stats summary to `stderr` |
| `--preset <tiny\|small>` | `tiny` | Built-in `ModelConfig` preset |
| `--model-config <PATH>` | — | Path to a `ModelConfig` JSON file |
| `--weights <PATH>` | — | Path to `.safetensors` weights |
| `--tokenizer <PATH>` | — | Path to HuggingFace `tokenizer.json` |

### `bench`

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--num-requests <N>` | `16` | Total requests to submit |
| `--prompt-len <N>` | `32` | Approximate prompt length in tokens |
| `--max-tokens <N>` | `16` | Max completion tokens per request |
| `--concurrency <N>` / `--max-num-seqs <N>` | `8` | Maximum concurrent running sequences |
| `--block-size <N>` | `16` | KV cache tokens per block |
| `--num-gpu-blocks <N>` | `128` | Total GPU KV cache blocks |
| `--prefix-len <N>` | `16` | Shared prefix length in tokens |
| `--no-prefix-caching` | enabled | Disable automatic prefix caching |
| `--no-chunked-prefill` | enabled | Disable chunked prefill |
| `--preemption-mode <MODE>` | `recompute` | `recompute` or `swap` |
| `--preset <tiny\|small>` | `tiny` | Built-in `ModelConfig` preset |

### `inspect-safetensors`

```text
vllm-rs inspect-safetensors <path>
```

### Model Presets

| Preset | `vocab_size` | `hidden_size` | `intermediate_size` | `layers` | `q_heads` | `kv_heads` | `max_position_embeddings` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `tiny` (`vllm-rs-tiny`) | 512 | 64 | 192 | 2 | 4 | 2 | 512 |
| `small` (`vllm-rs-small`) | 2048 | 128 | 384 | 4 | 8 | 2 | 1024 |

Both presets use `rms_norm_eps = 1e-5`, `rope_theta = 10000.0`, `tie_word_embeddings = true`, `bos_token_id = 1`, `eos_token_id = 2`, `pad_token_id = 0`, and `seed = 42`.

## HTTP API Examples

All endpoints support CORS (`OPTIONS` returns `204 No Content`). Request bodies are capped at 16 MiB and must include `Content-Length` (`Transfer-Encoding: chunked` is not supported). When `--api-key` is configured, include `-H "Authorization: Bearer <KEY>"` on `/v1/*` requests.

### Health Check

```bash
curl http://127.0.0.1:8000/health
```

Returns `{ "status": "ok", "model": "...", "stats": { ... } }`.

### List Models

```bash
curl http://127.0.0.1:8000/v1/models
```

### Prometheus Metrics

```bash
curl http://127.0.0.1:8000/metrics
```

Exposed metrics (`text/plain; version=0.0.4`):

- **Queues & Requests**: `vllm_num_requests_waiting`, `vllm_num_requests_running`, `vllm_num_requests_swapped`, `vllm_num_requests_finished_total`, `vllm_requests_received_total`, `vllm_requests_aborted_total`
- **Execution & Tokens**: `vllm_engine_steps_total`, `vllm_prompt_tokens_total`, `vllm_generation_tokens_total`, `vllm_num_preemptions_total`
- **KV Cache**: `vllm_gpu_blocks_total`, `vllm_gpu_blocks_used`, `vllm_gpu_cache_usage_ratio`, `vllm_cpu_blocks_total`, `vllm_cpu_blocks_used`, `vllm_cpu_cache_usage_ratio`
- **Prefix Cache**: `vllm_prefix_cache_hits_total`, `vllm_prefix_cache_queries_total`, `vllm_prefix_cache_hit_rate`
- **Latency & Throughput**: `vllm_avg_ttft_ms`, `vllm_avg_tpot_ms`, `vllm_uptime_seconds`, `vllm_avg_generation_throughput_toks_per_s`

### Completions (`POST /v1/completions`)

Non-streaming:

```bash
curl -X POST http://127.0.0.1:8000/v1/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "vllm-rs-tiny",
    "prompt": "Hello, world!",
    "max_tokens": 16,
    "temperature": 0.0
  }'
```

SSE streaming:

```bash
curl -N -X POST http://127.0.0.1:8000/v1/completions \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "Hello, world!",
    "max_tokens": 16,
    "temperature": 0.7,
    "top_p": 0.9,
    "stream": true
  }'
```

### Chat Completions (`POST /v1/chat/completions`)

Non-streaming:

```bash
curl -X POST http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [
      { "role": "system", "content": "You are concise." },
      { "role": "user", "content": "Say hello." }
    ],
    "max_tokens": 16,
    "temperature": 0.0
  }'
```

SSE streaming (emits `chat.completion.chunk` events followed by `data: [DONE]`):

```bash
curl -N -X POST http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [
      { "role": "user", "content": "Say hello." }
    ],
    "max_tokens": 16,
    "temperature": 0.7,
    "seed": 42,
    "stream": true
  }'
```

Both completion endpoints also accept `top_k`, `min_p`, `repetition_penalty`, `presence_penalty`, `frequency_penalty`, `stop` (string or array of strings), `seed`, and `ignore_eos`. Response `usage` includes `prompt_tokens`, `completion_tokens`, `total_tokens`, and `cached_tokens`.

## Project Layout

| Path | Description |
| :--- | :--- |
| `src/lib.rs` | Crate root declaring all modules and re-exporting config and core types |
| `src/main.rs` | CLI entry point (`serve`, `generate`, `bench`, `inspect-safetensors`) |
| `src/config.rs` | Validated `ModelConfig` (`tiny`/`small` presets), `CacheConfig`, `SchedulerConfig`, `ServerConfig`, `EngineConfig` |
| `src/types.rs` | Shared types: `PreemptionMode`, `SequenceStatus`, `FinishReason`, `SamplingParams`, `Sequence`, `SequenceGroup`, `ScheduledSeq`, `SchedulerOutput`, `EngineOutput`, `EngineStats`, `TokenUsage`, `EngineError` |
| `src/block_manager.rs` | `BlockManager` with PagedAttention allocation, CoW refcounting, CPU swap tables, chained FNV-1a/SplitMix64 block hashing, and O(1) LRU prefix cache eviction |
| `src/scheduler.rs` | Continuous batching `Scheduler` (`waiting`/`running`/`swapped` queues, chunked prefill, `Recompute`/`Swap` preemption, prefix-cache-aware admission) |
| `src/sampler.rs` | Deterministic SplitMix64 `Rng` and `Sampler` (greedy, temperature, top-k, top-p, min-p, repetition/frequency/presence penalties) |
| `src/model/mod.rs` | Model submodule exports (`ops`, `attention`, `transformer`) |
| `src/model/ops.rs` | Pure-Rust `f32` kernels (`dot`, `rms_norm`, `matvec`, `matmul`, `rope_inplace`, `silu`, `swiglu_inplace`, `softmax_inplace`) |
| `src/model/attention.rs` | `KvCachePool` (contiguous GPU/CPU paged pools + swap/copy ops) and causal GQA `paged_attention_token` |
| `src/model/transformer.rs` | Safetensors parser/inspector/loader (`F32`/`F16`/`BF16`) and `LlamaModel` forward pass |
| `src/tokenizer.rs` | Built-in byte+subword `Tokenizer`, HuggingFace `tokenizer.json` loader, and chat template formatting |
| `src/engine.rs` | Top-level `LLMEngine` orchestrating tokenization, scheduling, KV ops, forward passes, sampling, streaming deltas, stop strings, and Prometheus metrics |
| `src/server.rs` | Pure `std::net` HTTP/1.1 + SSE `Server` and `ServerHandle` with concurrent `OutputBus` routing and optional Bearer auth |
| `tests/engine_integration.rs` | End-to-end integration tests covering greedy decoding, continuous batching, prefix caching, chunked prefill, `Recompute`/`Swap` preemption, streaming, abort, metrics, chat templates, and stop strings |
| `.github/workflows/ci.yml` | GitHub Actions workflow (`cargo check --all-targets --locked`, `cargo test --locked`, `cargo build --release --locked`) |

## License

Licensed under the [MIT License](LICENSE).
