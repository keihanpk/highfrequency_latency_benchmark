# highfrequency_latency_benchmark

This project benchmarks streaming latency for OpenAI-compatible vision-language endpoints and records enough timing data to compare models, settings, and prompt/context sizes later.

It is built around your requested loop:

1. Probe network latency.
2. Send a streaming chat completion request.
3. Print streamed text live in the terminal.
4. Detect `<|action_start|>...<|action_end|>`.
5. Plot the parsed 6-step action block without executing it.
6. Record exact action execution timestamps.
7. Immediately send the next request after the action block finishes streaming.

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

The config is code-first on purpose, so it is easy to add or remove context later.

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
- `action_events.csv`: one row per plotted action execution step
- `event_log.jsonl`: raw timing events
- `stream_chunks.jsonl`: raw streamed text chunks with timestamps
- `request_payloads/`: the exact JSON payload for each request

## Plot

```bash
uv run vl-bench-plot --run-dir artifacts/<timestamp>_<suite-name>
```

This produces:

- `latency_overview.png`
- `action_gap_analysis.png`
- `token_latency_scatter.png`

## Notes

- Input token counts are estimated client-side with `tiktoken`.
- Image content is included in request payloads, but image token accounting depends on the serving stack. The framework records image count separately.
- The live action plot is only a visualization; no model output is executed.
