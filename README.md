# highfrequency_latency_benchmark

This project benchmarks streaming latency for OpenAI-compatible vision-language endpoints and records enough timing data to compare models, settings, and prompt/context sizes later.

It is built around your requested loop:

1. Probe network latency.
2. Send a streaming chat completion request.
3. Print streamed text live in the terminal.
4. Detect `[[ACTION_START]]...[[ACTION_END]]`.
5. Plot the parsed 6-step action block without executing it.
6. Record exact action execution timestamps.
7. Optionally flush the serving cache before sending the next request.

## Setup

```bash
uv sync

ssh -vvv -NT -L 127.0.0.1:33033:jwb0875i.juwels:30000   juelich
```

## Configure

Edit [benchmark_config.py](/home/draken-sukuna/Projects/BA/benchmarker_v2/benchmark_config.py) and change:

- endpoint URL and API key
- model name
- number of experiment iterations
- number of streaming request cycles per iteration
- prompt, context, previous-action history, and optional image inputs
- evaluation mode: `throughput` for request-level decode throughput, `action_block` for `[[ACTION_START]]...[[ACTION_END]]` parsing, or `token_interval` to accept any generated text and record every N streamed output chunks
- `MAX_GENERATED_TOKENS`, which maps to the OpenAI-compatible `max_tokens` request field

The config is code-first on purpose, so it is easy to add or remove context later.

For the low-overhead throughput mode, set these in `benchmark_config.py` or via environment variables:

```bash
VL_BENCH_EVALUATION_MODE=throughput \
VL_BENCH_MAX_TOKENS=512 \
VL_BENCH_REPETITIONS=10 \
VL_BENCH_TOKENIZER_PATH=/p/home/jusers/pakseresht1/juwels/Data/models/Qwen/Qwen3-VL-8B-Instruct \
uv run vl-bench-run --config benchmark_config.py
```

For cold 8-screenshot requests, enable per-request cache salts. This prevents SGLang prefix-cache reuse for every request, including the first request after a previously warmed server:

```bash
VL_BENCH_FORCE_COLD_REQUESTS=1 \
VL_BENCH_EVALUATION_MODE=throughput \
VL_BENCH_MAX_TOKENS=512 \
VL_BENCH_REPETITIONS=10 \
uv run vl-bench-run --config benchmark_config.py
```

## Run

```bash
uv run vl-bench-run --config benchmark_config.py
```

Smoke test the endpoint behavior with:

```bash
uv run vl-bench-smoke --config benchmark_config.py
```

Artifacts are written to `artifacts/<timestamp>_<suite-name>/`.

Important output files:

- `request_metrics.csv`: one row per streamed request
- `action_events.csv`: one row per plotted action step or token milestone, with raw and cache-adjusted timestamps
- `event_log.jsonl`: raw timing events
- `stream_chunks.jsonl`: raw streamed text chunks with timestamps, only populated when `VL_BENCH_SAVE_STREAM_CHUNKS=1`
- `request_payloads/`: the exact JSON payload for each request, only populated when `VL_BENCH_SAVE_REQUEST_PAYLOADS=1`

## Plot

```bash
uv run vl-bench-plot --run-dir artifacts/<timestamp>_<suite-name>
```

This produces:

- `action_gap_analysis.png`
- `context_size_vs_block_latency.png`
- `model_size_vs_block_latency.png` when model sizes are available

To compare multiple artifact folders in one set of plots:

```bash
uv run vl-bench-plot \
  --input "artifacts/<run-a>::Batch A::tab:blue" \
  --input "artifacts/<run-b>::Batch B::tab:orange"
```

For model-size plots, include the model size in billions as a fourth field:

```bash
uv run vl-bench-plot \
  --input "artifacts/2_b::Qwen3-VL-2B::tab:blue::2" \
  --input "artifacts/4_b::Qwen3-VL-4B::tab:purple::4" \
  --input "artifacts/8_b::Qwen3-VL-8B::tab:orange::8"
```

This writes combined plots to a new folder under `artifacts/comparisons/<timestamp>_comparison/`.
You can also choose the destination explicitly:

```bash
uv run vl-bench-plot \
  --input "artifacts/<run-a>::Batch A::tab:blue" \
  --input "artifacts/<run-b>::Batch B::tab:orange" \
  --output-dir artifacts/comparisons/my_compare_run
```

## Notes

- In `throughput` mode, generated output is counted as streamed output chunks/forward-pass units. This means whitespace, punctuation, semicolons, and other non-word output still count. `VL_BENCH_TOKENIZER_PATH` is recorded separately as a text-token diagnostic.
- Input image tokens are estimated with Qwen's image-token rule `h * w / (32 * 32) + 2` on the actual sent image resolution.
- Artifact rows are buffered in memory and written after the run, so per-token disk writes do not affect the measured stream.
- Image content is included in request payloads, but image token accounting depends on the serving stack. The framework records image count separately.
- When `flush_cache_after_stream=True`, the runner calls the server's `/flush_cache` endpoint after each stream. Flush duration is recorded in `request_metrics.csv` and subtracted from `execution_adjusted_perf_ns` in `action_events.csv` so action-gap plots do not count cache-management overhead.
- Block-latency plots use median and p90 lines for peak latency and low-latency action gaps instead of full-block averages.
- The live action plot is only a visualization; no model output is executed.


## PLAN 

### Context Lenght
1 image 
2 image 
4 images 
8 images 
16 images


### Model Size 
Qwen/Qwen3-VL-4B-Instruct
Qwen/Qwen3-VL-8B-Instruct
Qwen/Qwen3-VL-4B-Instruct

### Optimization 
TP 1 
TP 2 
TP 4

Quantization 4-bit
