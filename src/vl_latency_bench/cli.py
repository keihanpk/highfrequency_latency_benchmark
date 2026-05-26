from __future__ import annotations

import argparse
import asyncio
import base64
import csv
import importlib.util
import json
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from statistics import median

import httpx
import matplotlib.pyplot as plt

from vl_latency_bench.config_types import (
    EVALUATION_MODE_THROUGHPUT,
    EVALUATION_MODE_TOKEN_INTERVAL,
    BenchmarkSuiteConfig,
    ExperimentConfig,
    TokenCounterConfig,
)
from vl_latency_bench.runner import run_suite
from vl_latency_bench.token_counter import estimate_payload_tokens


@dataclass(slots=True)
class PlotRun:
    run_dir: Path
    label: str
    color: str
    model_size_b: float | None
    request_rows: list[dict[str, str]]
    action_rows: list[dict[str, str]]


STALE_PLOT_FILENAMES = [
    "action_gap_analysis.png",
    "latency_overview.png",
    "token_latency_scatter.png",
    "context_size_vs_average_block_latency.png",
    "context_size_vs_block_latency.png",
    "context_size_vs_throughput.png",
    "model_size_vs_block_latency.png",
    "model_size_vs_throughput.png",
    "comparison_fairness_summary.csv",
    "throughput_overview.png",
    "throughput_comparison.png",
    "throughput_latency_comparison.png",
    "throughput_comparison_summary.csv",
]


def load_config(config_path: str) -> BenchmarkSuiteConfig:
    path = Path(config_path).resolve()
    spec = importlib.util.spec_from_file_location("benchmark_config_module", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load config from {path}.")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    config = getattr(module, "SUITE_CONFIG", None)
    if config is None:
        raise RuntimeError("Config file must define SUITE_CONFIG.")
    return config


def run_main() -> None:
    parser = argparse.ArgumentParser(description="Run the VL streaming latency benchmark.")
    parser.add_argument("--config", default="benchmark_config.py")
    args = parser.parse_args()

    config = load_config(args.config)
    run_dir = asyncio.run(run_suite(config))
    print(f"\n uv run vl-bench-plot --run-dir  {run_dir} \n")


def _build_smoke_payloads(experiment: ExperimentConfig) -> list[tuple[str, dict]]:
    model = experiment.endpoint.model
    simple_text = (
        "simple_text",
        {
            "model": model,
            "messages": [{"role": "user", "content": "Reply with exactly: OK"}],
            "stream": False,
            "temperature": 0.0,
            "max_tokens": 16,
        },
    )
    forced_action = (
        "forced_action_text_only",
        {
            "model": model,
            "messages": [
                {
                    "role": "system",
                    "content": "Return exactly one action block and nothing else.",
                },
                {
                    "role": "user",
                    "content": "Return exactly this string and nothing else: [[ACTION_START]]0 0 0 ; ; ; ; ; ;[[ACTION_END]]",
                },
            ],
            "stream": False,
            "temperature": 0.0,
            "max_tokens": 64,
        },
    )

    payloads = [simple_text, forced_action]
    if experiment.request.image_inputs:
        image_input = experiment.request.image_inputs[0]
        image_path = Path(image_input.source)
        image_data = base64.b64encode(image_path.read_bytes()).decode("ascii")
        image_caption = (
            "image_caption",
            {
                "model": model,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "What is shown in this image? Answer in five words only."},
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/png;base64,{image_data}",
                                    "detail": image_input.detail,
                                },
                            },
                        ],
                    }
                ],
                "stream": False,
                "temperature": 0.0,
                "max_tokens": 32,
            },
        )
        payloads.append(image_caption)
    return payloads


def smoke_main() -> None:
    parser = argparse.ArgumentParser(description="Run minimal endpoint smoke tests.")
    parser.add_argument("--config", default="benchmark_config.py")
    parser.add_argument("--experiment-index", type=int, default=0)
    args = parser.parse_args()

    config = load_config(args.config)
    experiment = config.experiments[args.experiment_index]
    base_url = experiment.endpoint.base_url.rstrip("/")
    headers = {
        "Authorization": f"Bearer {experiment.endpoint.api_key}",
        "Content-Type": "application/json",
    }
    headers.update(experiment.endpoint.extra_headers)

    with httpx.Client(timeout=experiment.endpoint.timeout_s, verify=experiment.endpoint.verify_ssl) as client:
        for name, payload in _build_smoke_payloads(experiment):
            response = client.post(
                f"{base_url}{experiment.endpoint.chat_completions_path}",
                headers=headers,
                json=payload,
            )
            print(f"\n### {name}")
            print(f"status: {response.status_code}")
            print(f"content-type: {response.headers.get('content-type')}")
            try:
                data = response.json()
            except Exception:
                print(response.text[:4000])
                continue

            choice = data.get("choices", [{}])[0]
            message = choice.get("message", {})
            content = message.get("content")
            finish_reason = choice.get("finish_reason")
            usage = data.get("usage", {})
            print(f"finish_reason: {finish_reason}")
            print(f"usage: {json.dumps(usage, ensure_ascii=False)}")
            print(f"content: {repr(content)}")


def _load_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _to_float(row: dict[str, str], key: str) -> float:
    value = row.get(key, "")
    return float(value) if value else 0.0


def _optional_float(row: dict[str, str], key: str) -> float | None:
    value = row.get(key, "").strip()
    if not value:
        return None
    try:
        return float(value)
    except ValueError:
        return None


def _action_event_perf_ns(row: dict[str, str]) -> int:
    return int(row.get("execution_adjusted_perf_ns") or row["execution_perf_ns"])


def _event_kind(row: dict[str, str]) -> str:
    event_kind = row.get("event_kind", "").strip()
    if event_kind:
        return event_kind
    return "action_step" if int(row["step_index"]) >= 0 else "mouse_ready"


def _is_latency_event(row: dict[str, str]) -> bool:
    return int(row["step_index"]) >= 0


def _has_token_interval_events(action_rows: list[dict[str, str]]) -> bool:
    return any(_event_kind(row) == EVALUATION_MODE_TOKEN_INTERVAL for row in action_rows)


def _evaluation_mode(row: dict[str, str]) -> str:
    return row.get("evaluation_mode", "").strip() or "action_block"


def _plot_run_uses_token_intervals(plot_run: PlotRun) -> bool:
    return any(_evaluation_mode(row) == EVALUATION_MODE_TOKEN_INTERVAL for row in plot_run.request_rows)


def _row_has_throughput_metrics(row: dict[str, str]) -> bool:
    return any(
        _optional_float(row, key) is not None
        for key in (
            "decode_forward_passes_per_s",
            "request_forward_passes_per_s",
            "decode_throughput_tokens_per_s",
            "request_output_throughput_tokens_per_s",
            "decode_duration_ms",
            "streamed_chunk_count",
        )
    )


def _plot_run_uses_throughput(plot_run: PlotRun) -> bool:
    return any(
        _evaluation_mode(row) == EVALUATION_MODE_THROUGHPUT
        or _row_has_throughput_metrics(row)
        for row in plot_run.request_rows
    )


def _comparison_uses_throughput(plot_runs: list[PlotRun]) -> bool:
    return any(_plot_run_uses_throughput(plot_run) for plot_run in plot_runs)


def _comparison_uses_stream_chunk_milestones(plot_runs: list[PlotRun]) -> bool:
    modes = {
        _evaluation_mode(row)
        for plot_run in plot_runs
        for row in plot_run.request_rows
    }
    return EVALUATION_MODE_TOKEN_INTERVAL in modes or len(modes) > 1


def _comparison_stream_chunk_interval(plot_runs: list[PlotRun]) -> int:
    intervals = [
        int(row["token_interval"])
        for plot_run in plot_runs
        for row in plot_run.request_rows
        if row.get("token_interval", "").strip()
    ]
    return min(intervals) if intervals else 8


def _cache_adjusted_key_step_gaps_ms(action_rows: list[dict[str, str]]) -> list[float]:
    gaps_ms: list[float] = []
    for rows in _action_rows_by_request(action_rows).values():
        ordered_rows = sorted(rows, key=_action_event_perf_ns)
        gaps_ms.extend(
            [
                (_action_event_perf_ns(current_row) - _action_event_perf_ns(previous_row))
                / 1_000_000
                for previous_row, current_row in zip(ordered_rows, ordered_rows[1:])
            ]
        )
    return gaps_ms


def _augment_request_rows_with_payload_estimates(
    run_dir: Path,
    request_rows: list[dict[str, str]],
) -> list[dict[str, str]]:
    payload_dir = run_dir / "request_payloads"
    if not payload_dir.exists():
        return request_rows

    for row in request_rows:
        request_sequence = int(row["request_sequence"])
        experiment_label = row["experiment_label"]
        payload_path = payload_dir / f"{request_sequence:05d}_{experiment_label}.json"
        if not payload_path.exists():
            continue

        tokenizer_mode = row.get("prompt_tokenizer_mode", "")
        encoding_name = (
            tokenizer_mode.split(":", 1)[1].split("+", 1)[0]
            if tokenizer_mode.startswith("tiktoken:")
            else "o200k_base"
        )
        payload = json.loads(payload_path.read_text(encoding="utf-8"))
        estimate = estimate_payload_tokens(payload, TokenCounterConfig(encoding_name=encoding_name))

        row["prompt_tokens_estimated"] = str(estimate.estimated_tokens)
        row["prompt_text_tokens_estimated"] = str(estimate.text_tokens)
        row["prompt_image_tokens_estimated"] = str(estimate.image_tokens)
        row["prompt_image_count"] = str(estimate.image_count)
        row["prompt_text_characters"] = str(estimate.text_characters)
        row["prompt_tokenizer_mode"] = estimate.mode
    return request_rows


def _remove_stale_plots(output_dir: Path) -> None:
    for filename in STALE_PLOT_FILENAMES:
        path = output_dir / filename
        if path.exists():
            path.unlink()


def _plot_action_gap_analysis(run_dir: Path, action_rows: list[dict[str, str]]) -> None:
    gap_ms = _cache_adjusted_key_step_gaps_ms(action_rows)
    if not gap_ms:
        return

    indices = list(range(1, len(gap_ms) + 1))
    has_token_interval_events = _has_token_interval_events(action_rows)
    title_prefix = (
        "Cache-Adjusted Consecutive Token-Milestone"
        if has_token_interval_events
        else "Cache-Adjusted Consecutive Key-Step"
    )

    figure, axes = plt.subplots(2, 1, figsize=(12, 8), constrained_layout=True)
    axes[0].plot(indices, gap_ms, marker="o")
    if not has_token_interval_events:
        axes[0].axhline(33.0, color="tab:red", linestyle="--", label="Target 33ms")
    axes[0].set_title(f"{title_prefix} Execution Gaps")
    axes[0].set_xlabel("Token Milestone Transition Index" if has_token_interval_events else "Action Transition Index")
    axes[0].set_ylabel("Gap (ms)")
    axes[0].grid(True, alpha=0.25)
    if not has_token_interval_events:
        axes[0].legend()

    axes[1].hist(gap_ms, bins=min(30, max(5, len(gap_ms) // 2)))
    axes[1].set_title(f"Distribution of {title_prefix} Execution Gaps")
    axes[1].set_xlabel("Gap (ms)")
    axes[1].set_ylabel("Count")
    axes[1].grid(True, alpha=0.25)

    figure.savefig(run_dir / "action_gap_analysis.png", dpi=180)
    plt.close(figure)


def _request_key(row: dict[str, str]) -> tuple[str, str, str, str, str]:
    return (
        row["suite_label"],
        row["experiment_label"],
        row["iteration_index"],
        row["stream_index"],
        row["request_sequence"],
    )


def _excluded_overhead_ns_by_request(
    request_rows: list[dict[str, str]],
) -> dict[tuple[str, str, str, str, str], int]:
    excluded_overhead_by_request: dict[tuple[str, str, str, str, str], int] = {}
    excluded_overhead_ns = 0
    for row in sorted(request_rows, key=lambda request_row: int(request_row["request_sequence"])):
        excluded_overhead_by_request[_request_key(row)] = excluded_overhead_ns
        flush_ms = _to_float(row, "post_stream_cache_flush_ms")
        excluded_overhead_ns += int(flush_ms * 1_000_000)
    return excluded_overhead_by_request


def _synthesize_token_interval_rows_from_stream_chunks(
    run_dir: Path,
    request_rows: list[dict[str, str]],
) -> list[dict[str, str]]:
    stream_chunk_path = run_dir / "stream_chunks.jsonl"
    if not stream_chunk_path.exists():
        return []

    token_request_rows = {
        _request_key(row): row
        for row in request_rows
        if row.get("evaluation_mode") == EVALUATION_MODE_TOKEN_INTERVAL
        and row.get("token_interval", "").strip()
    }
    if not token_request_rows:
        return []

    excluded_overhead_by_request = _excluded_overhead_ns_by_request(request_rows)
    emitted_units_by_request = {request_key: 0 for request_key in token_request_rows}
    emitted_characters_by_request = {request_key: 0 for request_key in token_request_rows}
    event_count_by_request = {request_key: 0 for request_key in token_request_rows}
    next_threshold_by_request = {
        request_key: int(row["token_interval"])
        for request_key, row in token_request_rows.items()
    }
    synthesized_rows: list[dict[str, str]] = []

    with stream_chunk_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            chunk = json.loads(line)
            if chunk.get("type") not in {"stream_chunk", "stream_matched_stop", "non_stream_response"}:
                continue

            request_key = (
                str(chunk["suite_label"]),
                str(chunk["experiment_label"]),
                str(chunk["iteration_index"]),
                str(chunk["stream_index"]),
                str(chunk["request_sequence"]),
            )
            request_row = token_request_rows.get(request_key)
            if request_row is None:
                continue

            content = chunk.get("content", "")
            if not isinstance(content, str) or not content:
                continue

            emitted_units_by_request[request_key] += 1
            emitted_characters_by_request[request_key] += len(content)
            while emitted_units_by_request[request_key] >= next_threshold_by_request[request_key]:
                execution_perf_ns = int(chunk["perf_ns"])
                excluded_overhead_ns = excluded_overhead_by_request.get(request_key, 0)
                adjusted_perf_ns = execution_perf_ns - excluded_overhead_ns
                token_threshold = next_threshold_by_request[request_key]
                event_index = event_count_by_request[request_key]
                synthesized_rows.append(
                    {
                        "suite_label": request_row["suite_label"],
                        "experiment_label": request_row["experiment_label"],
                        "iteration_index": request_row["iteration_index"],
                        "stream_index": request_row["stream_index"],
                        "request_sequence": request_row["request_sequence"],
                        "step_index": str(event_index),
                        "event_kind": EVALUATION_MODE_TOKEN_INTERVAL,
                        "token_threshold": str(token_threshold),
                        "output_tokens_estimated": str(emitted_units_by_request[request_key]),
                        "token_count_mode": "stream_chunks",
                        "streamed_characters": str(emitted_characters_by_request[request_key]),
                        "execution_wall_utc": str(chunk["wall_utc"]),
                        "execution_perf_ns": str(execution_perf_ns),
                        "execution_adjusted_perf_ns": str(adjusted_perf_ns),
                        "execution_elapsed_ms": str(execution_perf_ns / 1_000_000),
                        "excluded_overhead_ms": str(excluded_overhead_ns / 1_000_000),
                        "mouse_x": "",
                        "mouse_y": "",
                        "scroll": "",
                        "keys": "",
                        "label": f">={token_threshold} streamed token chunks",
                        "action_block": "",
                    }
                )
                event_count_by_request[request_key] += 1
                next_threshold_by_request[request_key] += int(request_row["token_interval"])

    return synthesized_rows


def _synthesize_stream_chunk_interval_rows_from_stream_chunks(
    run_dir: Path,
    request_rows: list[dict[str, str]],
    token_interval: int,
) -> list[dict[str, str]]:
    stream_chunk_path = run_dir / "stream_chunks.jsonl"
    if not stream_chunk_path.exists():
        return []

    request_rows_by_key = {_request_key(row): row for row in request_rows}
    excluded_overhead_by_request = _excluded_overhead_ns_by_request(request_rows)
    emitted_tokens_by_request = {request_key: 0 for request_key in request_rows_by_key}
    emitted_characters_by_request = {request_key: 0 for request_key in request_rows_by_key}
    event_count_by_request = {request_key: 0 for request_key in request_rows_by_key}
    next_threshold_by_request = {
        request_key: token_interval
        for request_key in request_rows_by_key
    }
    synthesized_rows: list[dict[str, str]] = []

    with stream_chunk_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            chunk = json.loads(line)
            if chunk.get("type") not in {"stream_chunk", "stream_matched_stop", "non_stream_response"}:
                continue

            request_key = (
                str(chunk["suite_label"]),
                str(chunk["experiment_label"]),
                str(chunk["iteration_index"]),
                str(chunk["stream_index"]),
                str(chunk["request_sequence"]),
            )
            request_row = request_rows_by_key.get(request_key)
            if request_row is None:
                continue

            content = chunk.get("content", "")
            if not isinstance(content, str) or not content:
                continue

            emitted_tokens_by_request[request_key] += 1
            emitted_characters_by_request[request_key] += len(content)
            while emitted_tokens_by_request[request_key] >= next_threshold_by_request[request_key]:
                execution_perf_ns = int(chunk["perf_ns"])
                excluded_overhead_ns = excluded_overhead_by_request.get(request_key, 0)
                adjusted_perf_ns = execution_perf_ns - excluded_overhead_ns
                token_threshold = next_threshold_by_request[request_key]
                event_index = event_count_by_request[request_key]
                synthesized_rows.append(
                    {
                        "suite_label": request_row["suite_label"],
                        "experiment_label": request_row["experiment_label"],
                        "iteration_index": request_row["iteration_index"],
                        "stream_index": request_row["stream_index"],
                        "request_sequence": request_row["request_sequence"],
                        "step_index": str(event_index),
                        "event_kind": EVALUATION_MODE_TOKEN_INTERVAL,
                        "token_threshold": str(token_threshold),
                        "output_tokens_estimated": str(emitted_tokens_by_request[request_key]),
                        "token_count_mode": "stream_chunks",
                        "streamed_characters": str(emitted_characters_by_request[request_key]),
                        "execution_wall_utc": str(chunk["wall_utc"]),
                        "execution_perf_ns": str(execution_perf_ns),
                        "execution_adjusted_perf_ns": str(adjusted_perf_ns),
                        "execution_elapsed_ms": str(execution_perf_ns / 1_000_000),
                        "excluded_overhead_ms": str(excluded_overhead_ns / 1_000_000),
                        "mouse_x": "",
                        "mouse_y": "",
                        "scroll": "",
                        "keys": "",
                        "label": f">={token_threshold} streamed token chunks",
                        "action_block": "",
                    }
                )
                event_count_by_request[request_key] += 1
                next_threshold_by_request[request_key] += token_interval

    return synthesized_rows


def _with_stream_chunk_interval_rows(plot_run: PlotRun, token_interval: int) -> PlotRun:
    token_rows = _synthesize_stream_chunk_interval_rows_from_stream_chunks(
        plot_run.run_dir,
        plot_run.request_rows,
        token_interval,
    )
    return PlotRun(
        run_dir=plot_run.run_dir,
        label=plot_run.label,
        color=plot_run.color,
        model_size_b=plot_run.model_size_b,
        request_rows=plot_run.request_rows,
        action_rows=token_rows or plot_run.action_rows,
    )


def _load_action_rows_for_plot(
    run_dir: Path,
    request_rows: list[dict[str, str]],
) -> list[dict[str, str]]:
    if any(_evaluation_mode(row) == EVALUATION_MODE_TOKEN_INTERVAL for row in request_rows):
        synthesized_rows = _synthesize_token_interval_rows_from_stream_chunks(run_dir, request_rows)
        if synthesized_rows:
            return synthesized_rows

    action_rows = _load_csv_rows(run_dir / "action_events.csv")
    if action_rows:
        return action_rows
    return _synthesize_token_interval_rows_from_stream_chunks(run_dir, request_rows)


def _action_rows_by_request(
    action_rows: list[dict[str, str]],
) -> dict[tuple[str, str, str, str, str], list[dict[str, str]]]:
    grouped_rows: dict[tuple[str, str, str, str, str], list[dict[str, str]]] = {}
    for row in action_rows:
        if not _is_latency_event(row):
            continue
        grouped_rows.setdefault(_request_key(row), []).append(row)

    for rows in grouped_rows.values():
        rows.sort(key=lambda row: (int(row["step_index"]), _action_event_perf_ns(row)))
    return grouped_rows


def _percentile(values: list[float], percentile: float) -> float:
    if not values:
        return 0.0
    sorted_values = sorted(values)
    if len(sorted_values) == 1:
        return sorted_values[0]

    position = (len(sorted_values) - 1) * percentile
    lower_index = int(position)
    upper_index = min(lower_index + 1, len(sorted_values) - 1)
    fraction = position - lower_index
    return sorted_values[lower_index] + (
        (sorted_values[upper_index] - sorted_values[lower_index]) * fraction
    )


def _infer_model_size_b(request_rows: list[dict[str, str]]) -> float | None:
    values: set[float] = set()
    for row in request_rows:
        value = row.get("model_size_b", "").strip()
        if value:
            values.add(float(value))
    if len(values) > 1:
        raise ValueError("A single run contains multiple model_size_b values.")
    return next(iter(values), None)


def _set_model_size_on_rows(request_rows: list[dict[str, str]], model_size_b: float) -> None:
    for row in request_rows:
        row["model_size_b"] = str(model_size_b)


def _collect_block_latency_samples(
    plot_runs: list[PlotRun],
    x_value_for_request: Callable[[PlotRun, dict[str, str]], float | int | None],
) -> dict[float, dict[str, list[float]]]:
    samples_by_x: dict[float, dict[str, list[float]]] = {}
    for plot_run in plot_runs:
        action_rows_by_request = _action_rows_by_request(plot_run.action_rows)
        for request_row in plot_run.request_rows:
            action_rows = action_rows_by_request.get(_request_key(request_row), [])
            if not action_rows:
                continue

            x_value = x_value_for_request(plot_run, request_row)
            if x_value is None:
                continue

            request_uses_token_intervals = any(
                _event_kind(row) == EVALUATION_MODE_TOKEN_INTERVAL
                for row in action_rows
            )
            executable_rows = [
                row
                for row in action_rows
                if _is_latency_event(row)
                and (request_uses_token_intervals or int(row["step_index"]) <= 5)
            ]
            if not executable_rows or int(executable_rows[0]["step_index"]) != 0:
                continue

            x_samples = samples_by_x.setdefault(float(x_value), {"peak": [], "low": []})
            x_samples["peak"].append(
                (
                    int(executable_rows[0]["execution_perf_ns"])
                    - int(request_row["request_started_perf_ns"])
                )
                / 1_000_000
            )

            for previous_row, current_row in zip(executable_rows, executable_rows[1:]):
                previous_step = int(previous_row["step_index"])
                current_step = int(current_row["step_index"])
                if current_step != previous_step + 1:
                    continue
                x_samples["low"].append(
                    (
                        _action_event_perf_ns(current_row)
                        - _action_event_perf_ns(previous_row)
                    )
                    / 1_000_000
                )
    return samples_by_x


def _plot_block_latency_quantiles(
    output_dir: Path,
    plot_runs: list[PlotRun],
    output_filename: str,
    title: str,
    xlabel: str,
    x_value_for_request: Callable[[PlotRun, dict[str, str]], float | int | None],
) -> bool:
    samples_by_x = _collect_block_latency_samples(plot_runs, x_value_for_request)
    peak_x_values = [
        x
        for x in sorted(samples_by_x)
        if samples_by_x[x]["peak"]
    ]
    low_x_values = [
        x
        for x in sorted(samples_by_x)
        if samples_by_x[x]["low"]
    ]
    if not peak_x_values and not low_x_values:
        return False

    figure, ax = plt.subplots(figsize=(12, 5), constrained_layout=True)
    if peak_x_values:
        peak_median = [median(samples_by_x[x]["peak"]) for x in peak_x_values]
        peak_p90 = [_percentile(samples_by_x[x]["peak"], 0.90) for x in peak_x_values]
        ax.plot(peak_x_values, peak_median, marker="o", color="tab:red", label="Peak median")
        ax.plot(peak_x_values, peak_p90, marker="o", linestyle="--", color="tab:red", label="Peak p90")
    if low_x_values:
        low_median = [median(samples_by_x[x]["low"]) for x in low_x_values]
        low_p90 = [_percentile(samples_by_x[x]["low"], 0.90) for x in low_x_values]
        ax.plot(low_x_values, low_median, marker="s", color="tab:blue", label="Low median")
        ax.plot(low_x_values, low_p90, marker="s", linestyle="--", color="tab:blue", label="Low p90")
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Latency (ms)")
    ax.grid(True, alpha=0.25)
    ax.legend()

    figure.savefig(output_dir / output_filename, dpi=180)
    plt.close(figure)
    return True


def _plot_context_size_vs_block_latency(output_dir: Path, plot_runs: list[PlotRun]) -> bool:
    return _plot_block_latency_quantiles(
        output_dir=output_dir,
        plot_runs=plot_runs,
        output_filename="context_size_vs_block_latency.png",
        title="Context Size vs Block Latency Quantiles",
        xlabel="Estimated Prompt Tokens",
        x_value_for_request=lambda _plot_run, row: int(row["prompt_tokens_estimated"]),
    )


def _plot_model_size_vs_block_latency(output_dir: Path, plot_runs: list[PlotRun]) -> bool:
    if any(plot_run.model_size_b is None for plot_run in plot_runs):
        return False

    return _plot_block_latency_quantiles(
        output_dir=output_dir,
        plot_runs=plot_runs,
        output_filename="model_size_vs_block_latency.png",
        title="Model Size vs Block Latency Quantiles",
        xlabel="Model Size (B parameters)",
        x_value_for_request=lambda plot_run, _row: plot_run.model_size_b,
    )


def _successful_request_rows(plot_run: PlotRun) -> list[dict[str, str]]:
    return [
        row
        for row in plot_run.request_rows
        if row.get("status", "ok").strip() in {"", "ok"}
    ]


def _throughput_rows(plot_run: PlotRun) -> list[dict[str, str]]:
    return [
        row
        for row in _successful_request_rows(plot_run)
        if _evaluation_mode(row) == EVALUATION_MODE_THROUGHPUT
        or _row_has_throughput_metrics(row)
    ]


def _metric_values(rows: list[dict[str, str]], key: str, positive: bool = True) -> list[float]:
    values: list[float] = []
    for row in rows:
        value = _optional_float(row, key)
        if value is None:
            continue
        if positive and value <= 0:
            continue
        values.append(value)
    return values


def _row_forward_passes(row: dict[str, str]) -> float | None:
    return (
        _optional_float(row, "forward_passes_estimated")
        or _optional_float(row, "streamed_chunk_count")
        or (
            _optional_float(row, "output_tokens_estimated")
            if row.get("output_token_count_mode", "").startswith("stream_chunks")
            else None
        )
    )


def _row_decode_forward_passes_per_s(row: dict[str, str]) -> float | None:
    explicit = _optional_float(row, "decode_forward_passes_per_s")
    if explicit is not None:
        return explicit

    forward_passes = _row_forward_passes(row)
    decode_duration_ms = _optional_float(row, "decode_duration_ms")
    if forward_passes is not None and decode_duration_ms and decode_duration_ms > 0:
        counted_passes = max(0.0, forward_passes - 1.0)
        if counted_passes > 0:
            return counted_passes / (decode_duration_ms / 1_000)
    return _optional_float(row, "decode_throughput_tokens_per_s")


def _row_request_forward_passes_per_s(row: dict[str, str]) -> float | None:
    explicit = _optional_float(row, "request_forward_passes_per_s")
    if explicit is not None:
        return explicit

    forward_passes = _row_forward_passes(row)
    last_token_ms = _optional_float(row, "time_to_last_token_ms")
    if forward_passes is not None and last_token_ms and last_token_ms > 0:
        return forward_passes / (last_token_ms / 1_000)
    return _optional_float(row, "request_output_throughput_tokens_per_s")


def _row_text_tokens(row: dict[str, str]) -> float | None:
    explicit = _optional_float(row, "output_text_tokens_estimated")
    if explicit is not None:
        return explicit
    if not row.get("output_token_count_mode", "").startswith("stream_chunks"):
        return _optional_float(row, "output_tokens_estimated")
    return None


def _derived_metric_values(
    rows: list[dict[str, str]],
    value_for_row: Callable[[dict[str, str]], float | None],
    positive: bool = True,
) -> list[float]:
    values: list[float] = []
    for row in rows:
        value = value_for_row(row)
        if value is None:
            continue
        if positive and value <= 0:
            continue
        values.append(value)
    return values


def _plot_box_series(
    ax,
    series: list[list[float]],
    labels: list[str],
    colors: list[str],
    ylabel: str,
    title: str,
) -> None:
    positions = list(range(1, len(series) + 1))
    box = ax.boxplot(series, positions=positions, patch_artist=True, showfliers=True)
    for patch, color in zip(box["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.35)
    ax.set_xticks(positions)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, axis="y", alpha=0.25)


def _plot_throughput_overview(output_dir: Path, plot_run: PlotRun) -> bool:
    rows = _throughput_rows(plot_run)
    if not rows:
        return False

    sequences = [int(row["request_sequence"]) for row in rows]
    decode_tps = [_row_decode_forward_passes_per_s(row) for row in rows]
    request_tps = [_row_request_forward_passes_per_s(row) for row in rows]
    ttft_ms = [_optional_float(row, "time_to_first_token_ms") for row in rows]
    decode_ms = [_optional_float(row, "decode_duration_ms") for row in rows]
    last_token_ms = [_optional_float(row, "time_to_last_token_ms") for row in rows]
    forward_passes = [_row_forward_passes(row) for row in rows]
    text_tokens = [_row_text_tokens(row) for row in rows]

    figure, axes = plt.subplots(3, 1, figsize=(12, 10), constrained_layout=True)

    if any(value is not None for value in decode_tps):
        axes[0].plot(
            [seq for seq, value in zip(sequences, decode_tps) if value is not None],
            [value for value in decode_tps if value is not None],
            marker="o",
            label="Decode forward passes",
        )
    if any(value is not None for value in request_tps):
        axes[0].plot(
            [seq for seq, value in zip(sequences, request_tps) if value is not None],
            [value for value in request_tps if value is not None],
            marker="s",
            label="Request forward passes",
        )
    axes[0].set_title("Per-Request Forward-Pass Throughput")
    axes[0].set_xlabel("Request Sequence")
    axes[0].set_ylabel("Forward passes/s")
    axes[0].grid(True, alpha=0.25)
    axes[0].legend()

    for values, label, marker in (
        (ttft_ms, "TTFT", "o"),
        (decode_ms, "Decode duration", "s"),
        (last_token_ms, "Last token latency", "^"),
    ):
        if any(value is not None for value in values):
            axes[1].plot(
                [seq for seq, value in zip(sequences, values) if value is not None],
                [value for value in values if value is not None],
                marker=marker,
                label=label,
            )
    axes[1].set_title("Per-Request Timing")
    axes[1].set_xlabel("Request Sequence")
    axes[1].set_ylabel("ms")
    axes[1].grid(True, alpha=0.25)
    axes[1].legend()

    if any(value is not None for value in forward_passes):
        axes[2].plot(
            [seq for seq, value in zip(sequences, forward_passes) if value is not None],
            [value for value in forward_passes if value is not None],
            marker="o",
            color="tab:green",
            label="Forward-pass units",
        )
    if any(value is not None for value in text_tokens):
        axes[2].plot(
            [seq for seq, value in zip(sequences, text_tokens) if value is not None],
            [value for value in text_tokens if value is not None],
            marker="s",
            color="tab:purple",
            label="Tokenizer text tokens",
        )
    axes[2].set_title("Generated Units Counted")
    axes[2].set_xlabel("Request Sequence")
    axes[2].set_ylabel("Count")
    axes[2].grid(True, alpha=0.25)
    axes[2].legend()

    figure.savefig(output_dir / "throughput_overview.png", dpi=180)
    plt.close(figure)
    return True


def _write_throughput_summary(output_dir: Path, plot_runs: list[PlotRun]) -> None:
    summary_path = output_dir / "throughput_comparison_summary.csv"
    with summary_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "label",
                "requests",
                "median_decode_forward_passes_per_s",
                "p10_decode_forward_passes_per_s",
                "p90_decode_forward_passes_per_s",
                "median_request_forward_passes_per_s",
                "median_forward_passes",
                "median_text_tokens",
                "median_decode_tokens_per_s",
                "p10_decode_tokens_per_s",
                "p90_decode_tokens_per_s",
                "median_request_tokens_per_s",
                "median_ttft_ms",
                "median_decode_duration_ms",
                "median_time_to_last_token_ms",
                "median_output_tokens",
            ],
        )
        writer.writeheader()
        for plot_run in plot_runs:
            rows = _throughput_rows(plot_run)
            decode_tps = _derived_metric_values(rows, _row_decode_forward_passes_per_s)
            request_tps = _derived_metric_values(rows, _row_request_forward_passes_per_s)
            forward_passes = _derived_metric_values(rows, _row_forward_passes)
            text_tokens = _derived_metric_values(rows, _row_text_tokens)
            ttft = _metric_values(rows, "time_to_first_token_ms")
            decode_ms = _metric_values(rows, "decode_duration_ms")
            last_token = _metric_values(rows, "time_to_last_token_ms")
            writer.writerow(
                {
                    "label": plot_run.label,
                    "requests": len(rows),
                    "median_decode_forward_passes_per_s": median(decode_tps) if decode_tps else "",
                    "p10_decode_forward_passes_per_s": _percentile(decode_tps, 0.10) if decode_tps else "",
                    "p90_decode_forward_passes_per_s": _percentile(decode_tps, 0.90) if decode_tps else "",
                    "median_request_forward_passes_per_s": median(request_tps) if request_tps else "",
                    "median_forward_passes": median(forward_passes) if forward_passes else "",
                    "median_text_tokens": median(text_tokens) if text_tokens else "",
                    "median_decode_tokens_per_s": median(decode_tps) if decode_tps else "",
                    "p10_decode_tokens_per_s": _percentile(decode_tps, 0.10) if decode_tps else "",
                    "p90_decode_tokens_per_s": _percentile(decode_tps, 0.90) if decode_tps else "",
                    "median_request_tokens_per_s": median(request_tps) if request_tps else "",
                    "median_ttft_ms": median(ttft) if ttft else "",
                    "median_decode_duration_ms": median(decode_ms) if decode_ms else "",
                    "median_time_to_last_token_ms": median(last_token) if last_token else "",
                    "median_output_tokens": median(forward_passes) if forward_passes else "",
                }
            )


def _plot_comparison_throughput(output_dir: Path, plot_runs: list[PlotRun]) -> bool:
    decode_series: list[list[float]] = []
    request_series: list[list[float]] = []
    labels: list[str] = []
    colors: list[str] = []
    for plot_run in plot_runs:
        rows = _throughput_rows(plot_run)
        decode_tps = _derived_metric_values(rows, _row_decode_forward_passes_per_s)
        request_tps = _derived_metric_values(rows, _row_request_forward_passes_per_s)
        if not decode_tps and not request_tps:
            continue
        labels.append(plot_run.label)
        colors.append(plot_run.color)
        decode_series.append(decode_tps or [0.0])
        request_series.append(request_tps or [0.0])

    if not labels:
        return False

    figure, axes = plt.subplots(2, 1, figsize=(12, 8), constrained_layout=True)
    _plot_box_series(
        axes[0],
        decode_series,
        labels,
        colors,
        "Forward passes/s",
        "Decode Forward-Pass Throughput: First Output Unit to Last Output Unit",
    )
    _plot_box_series(
        axes[1],
        request_series,
        labels,
        colors,
        "Forward passes/s",
        "Request Forward-Pass Throughput: Request Start to Last Output Unit",
    )
    figure.savefig(output_dir / "throughput_comparison.png", dpi=180)
    plt.close(figure)
    return True


def _plot_comparison_throughput_latency(output_dir: Path, plot_runs: list[PlotRun]) -> bool:
    labels: list[str] = []
    colors: list[str] = []
    ttft_series: list[list[float]] = []
    decode_series: list[list[float]] = []
    last_token_series: list[list[float]] = []
    for plot_run in plot_runs:
        rows = _throughput_rows(plot_run)
        ttft = _metric_values(rows, "time_to_first_token_ms")
        decode_ms = _metric_values(rows, "decode_duration_ms")
        last_token_ms = _metric_values(rows, "time_to_last_token_ms")
        if not ttft and not decode_ms and not last_token_ms:
            continue
        labels.append(plot_run.label)
        colors.append(plot_run.color)
        ttft_series.append(ttft or [0.0])
        decode_series.append(decode_ms or [0.0])
        last_token_series.append(last_token_ms or [0.0])

    if not labels:
        return False

    figure, axes = plt.subplots(3, 1, figsize=(12, 10), constrained_layout=True)
    _plot_box_series(axes[0], ttft_series, labels, colors, "ms", "Time To First Token")
    _plot_box_series(axes[1], decode_series, labels, colors, "ms", "Decode Duration")
    _plot_box_series(axes[2], last_token_series, labels, colors, "ms", "Time To Last Token")
    figure.savefig(output_dir / "throughput_latency_comparison.png", dpi=180)
    plt.close(figure)
    return True


def _collect_request_metric_samples(
    plot_runs: list[PlotRun],
    metric_key: str,
    x_value_for_request: Callable[[PlotRun, dict[str, str]], float | int | None],
) -> dict[str, dict[float, list[float]]]:
    samples_by_run: dict[str, dict[float, list[float]]] = {}
    for plot_run in plot_runs:
        run_samples = samples_by_run.setdefault(plot_run.label, {})
        for row in _throughput_rows(plot_run):
            x_value = x_value_for_request(plot_run, row)
            if metric_key == "decode_forward_passes_per_s":
                y_value = _row_decode_forward_passes_per_s(row)
            elif metric_key == "request_forward_passes_per_s":
                y_value = _row_request_forward_passes_per_s(row)
            else:
                y_value = _optional_float(row, metric_key)
            if x_value is None or y_value is None or y_value <= 0:
                continue
            run_samples.setdefault(float(x_value), []).append(y_value)
    return samples_by_run


def _plot_request_metric_quantiles(
    output_dir: Path,
    plot_runs: list[PlotRun],
    metric_key: str,
    output_filename: str,
    title: str,
    xlabel: str,
    ylabel: str,
    x_value_for_request: Callable[[PlotRun, dict[str, str]], float | int | None],
) -> bool:
    samples_by_run = _collect_request_metric_samples(plot_runs, metric_key, x_value_for_request)
    if not any(samples_by_x for samples_by_x in samples_by_run.values()):
        return False

    figure, ax = plt.subplots(figsize=(12, 5), constrained_layout=True)
    for plot_run in plot_runs:
        samples_by_x = samples_by_run.get(plot_run.label, {})
        x_values = sorted(x for x, values in samples_by_x.items() if values)
        if not x_values:
            continue
        medians = [median(samples_by_x[x]) for x in x_values]
        p10 = [_percentile(samples_by_x[x], 0.10) for x in x_values]
        ax.plot(x_values, medians, marker="o", color=plot_run.color, label=f"{plot_run.label} median")
        ax.plot(
            x_values,
            p10,
            marker="o",
            linestyle="--",
            color=plot_run.color,
            alpha=0.75,
            label=f"{plot_run.label} p10",
        )

    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.25)
    ax.legend()
    figure.savefig(output_dir / output_filename, dpi=180)
    plt.close(figure)
    return True


def _plot_context_size_vs_throughput(output_dir: Path, plot_runs: list[PlotRun]) -> bool:
    return _plot_request_metric_quantiles(
        output_dir=output_dir,
        plot_runs=plot_runs,
        metric_key="decode_forward_passes_per_s",
        output_filename="context_size_vs_throughput.png",
        title="Context Size vs Decode Forward-Pass Throughput",
        xlabel="Estimated Prompt Tokens",
        ylabel="Forward passes/s",
        x_value_for_request=lambda _plot_run, row: _optional_float(row, "prompt_tokens_estimated"),
    )


def _plot_model_size_vs_throughput(output_dir: Path, plot_runs: list[PlotRun]) -> bool:
    if any(plot_run.model_size_b is None for plot_run in plot_runs):
        return False

    return _plot_request_metric_quantiles(
        output_dir=output_dir,
        plot_runs=plot_runs,
        metric_key="decode_forward_passes_per_s",
        output_filename="model_size_vs_throughput.png",
        title="Model Size vs Decode Forward-Pass Throughput",
        xlabel="Model Size (B parameters)",
        ylabel="Forward passes/s",
        x_value_for_request=lambda plot_run, _row: plot_run.model_size_b,
    )


def _parse_compare_input(raw_value: str) -> tuple[Path, str, str, float | None]:
    parts = [part.strip() for part in raw_value.split("::")]
    if len(parts) not in {3, 4} or not all(parts[:3]):
        raise argparse.ArgumentTypeError(
            "Expected --input values in the form path::label::color or path::label::color::model_size_b"
        )

    model_size_b: float | None = None
    if len(parts) == 4:
        if not parts[3]:
            raise argparse.ArgumentTypeError("model_size_b cannot be empty.")
        try:
            model_size_b = float(parts[3])
        except ValueError as exc:
            raise argparse.ArgumentTypeError(
                f"model_size_b must be numeric, got: {parts[3]}"
            ) from exc

    run_dir_text, label, color = parts[:3]
    return Path(run_dir_text).resolve(), label, color, model_size_b


def _load_plot_run(
    run_dir: Path,
    label: str,
    color: str,
    model_size_b: float | None,
) -> PlotRun:
    request_path = run_dir / "request_metrics.csv"
    action_path = run_dir / "action_events.csv"
    if not request_path.exists():
        raise FileNotFoundError(f"Missing request metrics file: {request_path}")
    if not action_path.exists():
        raise FileNotFoundError(f"Missing action events file: {action_path}")

    request_rows = _augment_request_rows_with_payload_estimates(
        run_dir,
        _load_csv_rows(request_path),
    )
    resolved_model_size_b = model_size_b
    if resolved_model_size_b is None:
        resolved_model_size_b = _infer_model_size_b(request_rows)
    else:
        _set_model_size_on_rows(request_rows, resolved_model_size_b)

    return PlotRun(
        run_dir=run_dir,
        label=label,
        color=color,
        model_size_b=resolved_model_size_b,
        request_rows=request_rows,
        action_rows=_load_action_rows_for_plot(run_dir, request_rows),
    )


def _default_comparison_output_dir(first_run_dir: Path) -> Path:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return first_run_dir.parent / "comparisons" / f"{timestamp}_comparison"


def _token_threshold(row: dict[str, str]) -> int | None:
    value = row.get("token_threshold", "").strip()
    return int(value) if value else None


def _token_latency_samples_by_threshold(plot_run: PlotRun) -> dict[int, list[float]]:
    request_rows_by_key = {_request_key(row): row for row in plot_run.request_rows}
    samples_by_threshold: dict[int, list[float]] = {}
    for request_key, rows in _action_rows_by_request(plot_run.action_rows).items():
        request_row = request_rows_by_key.get(request_key)
        if request_row is None:
            continue
        request_started_perf_ns = int(request_row["request_started_perf_ns"])
        for row in rows:
            threshold = _token_threshold(row)
            if threshold is None:
                continue
            samples_by_threshold.setdefault(threshold, []).append(
                (int(row["execution_perf_ns"]) - request_started_perf_ns) / 1_000_000
            )
    return samples_by_threshold


def _token_gap_samples_by_transition(plot_run: PlotRun) -> dict[tuple[int, int], list[float]]:
    samples_by_transition: dict[tuple[int, int], list[float]] = {}
    for rows in _action_rows_by_request(plot_run.action_rows).values():
        token_rows = [
            row for row in rows
            if _token_threshold(row) is not None
        ]
        token_rows.sort(key=lambda row: (_token_threshold(row) or 0, _action_event_perf_ns(row)))
        for previous_row, current_row in zip(token_rows, token_rows[1:]):
            previous_threshold = _token_threshold(previous_row)
            current_threshold = _token_threshold(current_row)
            if previous_threshold is None or current_threshold is None:
                continue
            samples_by_transition.setdefault((previous_threshold, current_threshold), []).append(
                (_action_event_perf_ns(current_row) - _action_event_perf_ns(previous_row))
                / 1_000_000
            )
    return samples_by_transition


def _common_keys_by_run(samples_by_run: dict[str, dict]) -> list:
    if not samples_by_run:
        return []
    common_keys: set | None = None
    for samples in samples_by_run.values():
        keys = set(samples)
        common_keys = keys if common_keys is None else common_keys & keys
    return sorted(common_keys or set())


def _stream_chunk_counts_by_request(plot_run: PlotRun) -> dict[tuple[str, str, str, str, str], int]:
    stream_chunk_path = plot_run.run_dir / "stream_chunks.jsonl"
    counts = {_request_key(row): 0 for row in plot_run.request_rows}
    if not stream_chunk_path.exists():
        return counts
    with stream_chunk_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            chunk = json.loads(line)
            if chunk.get("type") not in {"stream_chunk", "stream_matched_stop", "non_stream_response"}:
                continue
            content = chunk.get("content", "")
            if not isinstance(content, str) or not content:
                continue
            request_key = (
                str(chunk["suite_label"]),
                str(chunk["experiment_label"]),
                str(chunk["iteration_index"]),
                str(chunk["stream_index"]),
                str(chunk["request_sequence"]),
            )
            if request_key in counts:
                counts[request_key] += 1
    return counts


def _write_fairness_summary(output_dir: Path, plot_runs: list[PlotRun], common_thresholds: list[int]) -> None:
    summary_path = output_dir / "comparison_fairness_summary.csv"
    with summary_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "label",
                "evaluation_modes",
                "requests",
                "min_streamed_token_chunks",
                "median_streamed_token_chunks",
                "max_streamed_token_chunks",
                "min_streamed_characters",
                "median_streamed_characters",
                "max_streamed_characters",
                "common_max_token_chunk_threshold",
            ],
        )
        writer.writeheader()
        for plot_run in plot_runs:
            streamed_characters = [
                int(row.get("streamed_characters") or 0)
                for row in plot_run.request_rows
            ]
            stream_chunk_counts = list(_stream_chunk_counts_by_request(plot_run).values())
            writer.writerow(
                {
                    "label": plot_run.label,
                    "evaluation_modes": " ".join(sorted({_evaluation_mode(row) for row in plot_run.request_rows})),
                    "requests": len(plot_run.request_rows),
                    "min_streamed_token_chunks": min(stream_chunk_counts) if stream_chunk_counts else 0,
                    "median_streamed_token_chunks": median(stream_chunk_counts) if stream_chunk_counts else 0,
                    "max_streamed_token_chunks": max(stream_chunk_counts) if stream_chunk_counts else 0,
                    "min_streamed_characters": min(streamed_characters) if streamed_characters else 0,
                    "median_streamed_characters": median(streamed_characters) if streamed_characters else 0,
                    "max_streamed_characters": max(streamed_characters) if streamed_characters else 0,
                    "common_max_token_chunk_threshold": max(common_thresholds) if common_thresholds else "",
                }
            )


def _plot_comparison_stream_chunk_milestones(output_dir: Path, plot_runs: list[PlotRun]) -> None:
    latency_samples_by_run = {
        plot_run.label: _token_latency_samples_by_threshold(plot_run)
        for plot_run in plot_runs
    }
    gap_samples_by_run = {
        plot_run.label: _token_gap_samples_by_transition(plot_run)
        for plot_run in plot_runs
    }
    common_thresholds = _common_keys_by_run(latency_samples_by_run)
    common_transitions = _common_keys_by_run(gap_samples_by_run)
    _write_fairness_summary(output_dir, plot_runs, common_thresholds)

    figure, axes = plt.subplots(2, 1, figsize=(12, 8), constrained_layout=True)

    for plot_run in plot_runs:
        run_latency_samples = latency_samples_by_run[plot_run.label]
        if common_thresholds:
            median_latency = [median(run_latency_samples[threshold]) for threshold in common_thresholds]
            p90_latency = [_percentile(run_latency_samples[threshold], 0.90) for threshold in common_thresholds]
            axes[0].plot(
                common_thresholds,
                median_latency,
                marker="o",
                color=plot_run.color,
                label=f"{plot_run.label} median",
            )
            axes[0].plot(
                common_thresholds,
                p90_latency,
                marker="o",
                linestyle="--",
                color=plot_run.color,
                alpha=0.75,
                label=f"{plot_run.label} p90",
            )

        run_gap_samples = gap_samples_by_run[plot_run.label]
        if common_transitions:
            x_values = [transition[1] for transition in common_transitions]
            median_gaps = [median(run_gap_samples[transition]) for transition in common_transitions]
            p90_gaps = [_percentile(run_gap_samples[transition], 0.90) for transition in common_transitions]
            axes[1].plot(
                x_values,
                median_gaps,
                marker="s",
                color=plot_run.color,
                label=f"{plot_run.label} median",
            )
            axes[1].plot(
                x_values,
                p90_gaps,
                marker="s",
                linestyle="--",
                color=plot_run.color,
                alpha=0.75,
                label=f"{plot_run.label} p90",
            )

    if common_thresholds:
        axes[0].set_title("Common Streamed-Token-Chunk Milestone Latency")
        axes[0].set_xlabel("Streamed Token Chunks")
        axes[0].set_ylabel("Latency From Request Start (ms)")
        axes[0].grid(True, alpha=0.25)
        axes[0].legend()
    else:
        axes[0].axis("off")
        axes[0].text(0.5, 0.5, "No common streamed-token-chunk milestones.", ha="center", va="center")

    if common_transitions:
        axes[1].set_title("Common Consecutive Streamed-Token-Chunk Milestone Gaps")
        axes[1].set_xlabel("Current Streamed-Token-Chunk Threshold")
        axes[1].set_ylabel("Gap (ms)")
        axes[1].grid(True, alpha=0.25)
        axes[1].legend()
    else:
        axes[1].axis("off")
        axes[1].text(
            0.5,
            0.5,
            "No fair gap comparison: at least one run does not reach two common milestones.",
            ha="center",
            va="center",
        )

    figure.savefig(output_dir / "action_gap_analysis.png", dpi=180)
    plt.close(figure)


def _plot_comparison_action_gap_analysis(output_dir: Path, plot_runs: list[PlotRun]) -> None:
    figure, axes = plt.subplots(2, 1, figsize=(12, 8), constrained_layout=True)
    has_token_interval_events = any(
        _has_token_interval_events(plot_run.action_rows)
        for plot_run in plot_runs
    )
    title_prefix = (
        "Cache-Adjusted Consecutive Token-Milestone"
        if has_token_interval_events
        else "Cache-Adjusted Consecutive Key-Step"
    )

    for plot_run in plot_runs:
        gap_ms = _cache_adjusted_key_step_gaps_ms(plot_run.action_rows)
        if not gap_ms:
            continue

        indices = list(range(1, len(gap_ms) + 1))
        axes[0].plot(
            indices,
            gap_ms,
            marker="o",
            color=plot_run.color,
            label=plot_run.label,
            alpha=0.9,
        )
        axes[1].hist(
            gap_ms,
            bins=min(30, max(5, len(gap_ms) // 2)),
            color=plot_run.color,
            alpha=0.35,
            label=plot_run.label,
        )

    if not has_token_interval_events:
        axes[0].axhline(33.0, color="tab:red", linestyle="--", label="Target 33ms")
    axes[0].set_title(f"{title_prefix} Execution Gaps")
    axes[0].set_xlabel("Token Milestone Transition Index" if has_token_interval_events else "Action Transition Index")
    axes[0].set_ylabel("Gap (ms)")
    axes[0].grid(True, alpha=0.25)
    axes[0].legend()

    axes[1].set_title(f"Distribution of {title_prefix} Execution Gaps")
    axes[1].set_xlabel("Gap (ms)")
    axes[1].set_ylabel("Count")
    axes[1].grid(True, alpha=0.25)
    axes[1].legend()

    figure.savefig(output_dir / "action_gap_analysis.png", dpi=180)
    plt.close(figure)


def _comparison_context_x_values(plot_runs: list[PlotRun]) -> set[int]:
    return {
        int(row["prompt_tokens_estimated"])
        for plot_run in plot_runs
        for row in plot_run.request_rows
        if row.get("prompt_tokens_estimated", "").strip()
    }


def _comparison_model_x_values(plot_runs: list[PlotRun]) -> set[float]:
    return {
        plot_run.model_size_b
        for plot_run in plot_runs
        if plot_run.model_size_b is not None
    }


def _plot_comparison_runs(plot_runs: list[PlotRun], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    _remove_stale_plots(output_dir)

    if _comparison_uses_throughput(plot_runs):
        _write_throughput_summary(output_dir, plot_runs)
        _plot_comparison_throughput(output_dir, plot_runs)
        _plot_comparison_throughput_latency(output_dir, plot_runs)
        if len(_comparison_context_x_values(plot_runs)) > 1:
            _plot_context_size_vs_throughput(output_dir, plot_runs)
        if len(_comparison_model_x_values(plot_runs)) > 1:
            _plot_model_size_vs_throughput(output_dir, plot_runs)
        return

    comparison_plot_runs = plot_runs
    if _comparison_uses_stream_chunk_milestones(plot_runs):
        token_interval = _comparison_stream_chunk_interval(plot_runs)
        comparison_plot_runs = [
            _with_stream_chunk_interval_rows(plot_run, token_interval)
            for plot_run in plot_runs
        ]
        _plot_comparison_stream_chunk_milestones(output_dir, comparison_plot_runs)
    else:
        _plot_comparison_action_gap_analysis(output_dir, comparison_plot_runs)

    if len(_comparison_context_x_values(comparison_plot_runs)) > 1:
        _plot_context_size_vs_block_latency(output_dir, comparison_plot_runs)
    if len(_comparison_model_x_values(comparison_plot_runs)) > 1:
        _plot_model_size_vs_block_latency(output_dir, comparison_plot_runs)


def plot_main() -> None:
    parser = argparse.ArgumentParser(description="Plot saved benchmark results.")
    parser.add_argument("--run-dir")
    parser.add_argument(
        "--input",
        action="append",
        default=[],
        metavar="PATH::LABEL::COLOR[::MODEL_SIZE_B]",
        help=(
            "Comparison input in the form path::label::color or "
            "path::label::color::model_size_b. Quote the value if the label contains spaces."
        ),
    )
    parser.add_argument("--output-dir")
    args = parser.parse_args()

    if args.run_dir and args.input:
        parser.error("Use either --run-dir for a single run or repeated --input values for comparison mode.")
    if not args.run_dir and not args.input:
        parser.error("Provide --run-dir for single-run plotting or at least two --input values for comparison mode.")

    if args.run_dir:
        run_dir = Path(args.run_dir).resolve()
        request_rows = _augment_request_rows_with_payload_estimates(
            run_dir,
            _load_csv_rows(run_dir / "request_metrics.csv"),
        )
        action_rows = _load_action_rows_for_plot(run_dir, request_rows)
        model_size_b = _infer_model_size_b(request_rows)
        if model_size_b is not None:
            _set_model_size_on_rows(request_rows, model_size_b)
        plot_run = PlotRun(
            run_dir=run_dir,
            label=run_dir.name,
            color="tab:blue",
            model_size_b=model_size_b,
            request_rows=request_rows,
            action_rows=action_rows,
        )

        _remove_stale_plots(run_dir)
        if _plot_run_uses_throughput(plot_run):
            _plot_throughput_overview(run_dir, plot_run)
            if len(_comparison_context_x_values([plot_run])) > 1:
                _plot_context_size_vs_throughput(run_dir, [plot_run])
            if len(_comparison_model_x_values([plot_run])) > 1:
                _plot_model_size_vs_throughput(run_dir, [plot_run])
            print(f"Plots written to: {run_dir}")
            return

        _plot_action_gap_analysis(run_dir, action_rows)
        _plot_context_size_vs_block_latency(run_dir, [plot_run])
        _plot_model_size_vs_block_latency(run_dir, [plot_run])
        print(f"Plots written to: {run_dir}")
        return

    if len(args.input) < 2:
        parser.error("Comparison mode requires at least two --input values.")

    parsed_inputs = [_parse_compare_input(raw_value) for raw_value in args.input]
    plot_runs = [
        _load_plot_run(run_dir, label, color, model_size_b)
        for run_dir, label, color, model_size_b in parsed_inputs
    ]
    output_dir = Path(args.output_dir).resolve() if args.output_dir else _default_comparison_output_dir(
        plot_runs[0].run_dir
    )

    _plot_comparison_runs(plot_runs, output_dir)
    print(f"Comparison plots written to: {output_dir}")
