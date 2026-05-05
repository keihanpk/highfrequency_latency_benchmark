from __future__ import annotations

import argparse
import asyncio
import base64
import csv
import importlib.util
import json
from pathlib import Path

import httpx
import matplotlib.pyplot as plt

from vl_latency_bench.config_types import BenchmarkSuiteConfig, ExperimentConfig
from vl_latency_bench.runner import run_suite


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
    print(f"Artifacts written to: {run_dir}")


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
                    "content": "Return exactly this string and nothing else: <|action_start|>0 0 0 ; ; ; ; ; ; <|action_end|>",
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


def _plot_latency_overview(run_dir: Path, request_rows: list[dict[str, str]]) -> None:
    figure, ax = plt.subplots(figsize=(12, 5), constrained_layout=True)
    sequences = [int(row["request_sequence"]) for row in request_rows]
    adjusted = [_to_float(row, "time_to_action_end_minus_network_ms") for row in request_rows]
    ttft = [_to_float(row, "time_to_first_token_ms") for row in request_rows]
    rtt = [_to_float(row, "network_rtt_ms") for row in request_rows]

    ax.plot(sequences, adjusted, marker="o", label="Action end - RTT")
    ax.plot(sequences, ttft, marker="s", label="TTFT")
    ax.plot(sequences, rtt, marker="^", label="Network RTT")
    ax.set_title("Latency Overview")
    ax.set_xlabel("Request Sequence")
    ax.set_ylabel("Milliseconds")
    ax.grid(True, alpha=0.25)
    ax.legend()
    figure.savefig(run_dir / "latency_overview.png", dpi=180)
    plt.close(figure)


def _plot_action_gap_analysis(run_dir: Path, action_rows: list[dict[str, str]]) -> None:
    ordered_rows = sorted(action_rows, key=lambda row: int(row["execution_perf_ns"]))
    perf_ns = [int(row["execution_perf_ns"]) for row in ordered_rows]
    if len(perf_ns) < 2:
        return

    gap_ms = [
        (perf_ns[index] - perf_ns[index - 1]) / 1_000_000
        for index in range(1, len(perf_ns))
    ]
    indices = list(range(1, len(perf_ns)))

    figure, axes = plt.subplots(2, 1, figsize=(12, 8), constrained_layout=True)
    axes[0].plot(indices, gap_ms, marker="o")
    axes[0].axhline(33.0, color="tab:red", linestyle="--", label="Target 33ms")
    axes[0].set_title("Gap Between Consecutive Action Executions")
    axes[0].set_xlabel("Action Transition Index")
    axes[0].set_ylabel("Gap (ms)")
    axes[0].grid(True, alpha=0.25)
    axes[0].legend()

    axes[1].hist(gap_ms, bins=min(30, max(5, len(gap_ms) // 2)))
    axes[1].set_title("Distribution of Action Execution Gaps")
    axes[1].set_xlabel("Gap (ms)")
    axes[1].set_ylabel("Count")
    axes[1].grid(True, alpha=0.25)

    figure.savefig(run_dir / "action_gap_analysis.png", dpi=180)
    plt.close(figure)


def _plot_token_latency_scatter(run_dir: Path, request_rows: list[dict[str, str]]) -> None:
    figure, ax = plt.subplots(figsize=(12, 5), constrained_layout=True)
    tokens = [int(row["prompt_tokens_estimated"]) for row in request_rows]
    adjusted = [_to_float(row, "time_to_action_end_minus_network_ms") for row in request_rows]

    ax.scatter(tokens, adjusted)
    ax.set_title("Prompt Tokens vs Network-Adjusted Latency")
    ax.set_xlabel("Estimated Prompt Tokens")
    ax.set_ylabel("Action End - RTT (ms)")
    ax.grid(True, alpha=0.25)

    figure.savefig(run_dir / "token_latency_scatter.png", dpi=180)
    plt.close(figure)


def plot_main() -> None:
    parser = argparse.ArgumentParser(description="Plot saved benchmark results.")
    parser.add_argument("--run-dir", required=True)
    args = parser.parse_args()

    run_dir = Path(args.run_dir).resolve()
    request_rows = _load_csv_rows(run_dir / "request_metrics.csv")
    action_rows = _load_csv_rows(run_dir / "action_events.csv")

    _plot_latency_overview(run_dir, request_rows)
    _plot_action_gap_analysis(run_dir, action_rows)
    _plot_token_latency_scatter(run_dir, request_rows)
    print(f"Plots written to: {run_dir}")
