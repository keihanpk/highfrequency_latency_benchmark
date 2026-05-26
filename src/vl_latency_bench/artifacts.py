from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from vl_latency_bench.config_types import BenchmarkSuiteConfig


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


REQUEST_METRIC_FIELDNAMES = [
    "suite_label",
    "experiment_label",
    "iteration_index",
    "stream_index",
    "request_sequence",
    "request_started_wall_utc",
    "request_started_perf_ns",
    "network_rtt_ms",
    "response_header_latency_ms",
    "time_to_first_token_ms",
    "time_to_last_token_ms",
    "time_to_action_end_ms",
    "time_to_action_end_minus_network_ms",
    "time_to_completion_ms",
    "time_to_completion_minus_network_ms",
    "post_stream_cache_flush_ms",
    "post_stream_cache_flush_status",
    "post_stream_cache_flush_failure_reason",
    "status",
    "failure_reason",
    "finish_reason",
    "prompt_tokens_estimated",
    "prompt_text_tokens_estimated",
    "prompt_image_tokens_estimated",
    "prompt_tokenizer_mode",
    "prompt_text_characters",
    "prompt_image_count",
    "target_output_tokens",
    "output_tokens_estimated",
    "output_token_count_mode",
    "output_text_tokens_estimated",
    "output_text_token_count_mode",
    "streamed_chunk_count",
    "forward_passes_estimated",
    "payload_bytes",
    "streamed_characters",
    "decode_duration_ms",
    "decode_tokens_counted",
    "decode_throughput_tokens_per_s",
    "request_output_throughput_tokens_per_s",
    "decode_forward_passes_counted",
    "decode_forward_passes_per_s",
    "request_forward_passes_per_s",
    "evaluation_mode",
    "token_interval",
    "token_count_mode",
    "token_event_count",
    "model",
    "model_size_b",
    "action_block",
    "generated_text",
]


ACTION_EVENT_FIELDNAMES = [
    "suite_label",
    "experiment_label",
    "iteration_index",
    "stream_index",
    "request_sequence",
    "step_index",
    "event_kind",
    "token_threshold",
    "output_tokens_estimated",
    "token_count_mode",
    "streamed_characters",
    "execution_wall_utc",
    "execution_perf_ns",
    "execution_adjusted_perf_ns",
    "execution_elapsed_ms",
    "excluded_overhead_ms",
    "mouse_x",
    "mouse_y",
    "scroll",
    "keys",
    "label",
    "action_block",
]


class ArtifactWriter:
    def __init__(self, config: BenchmarkSuiteConfig) -> None:
        self.config = config
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        self.run_dir = Path(config.artifact_root) / f"{timestamp}_{config.suite_label}"
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.request_payload_dir = self.run_dir / "request_payloads"
        self._event_log_records: list[dict[str, Any]] = []
        self._stream_chunk_records: list[dict[str, Any]] = []
        self._request_metric_records: list[dict[str, Any]] = []
        self._action_event_records: list[dict[str, Any]] = []
        self._request_payload_records: list[tuple[str, int, dict[str, Any]]] = []
        self._closed = False

    def log_event(self, event: dict[str, Any]) -> None:
        self._event_log_records.append(event)

    def log_stream_chunk(self, enabled: bool, chunk: dict[str, Any]) -> None:
        if not enabled:
            return
        self._stream_chunk_records.append(chunk)

    def save_request_payload(
        self,
        enabled: bool,
        experiment_label: str,
        request_sequence: int,
        payload: dict[str, Any],
    ) -> None:
        if not enabled:
            return
        self._request_payload_records.append((experiment_label, request_sequence, payload))

    def write_request_metric(self, record: dict[str, Any]) -> None:
        self._request_metric_records.append(record)

    def write_action_event(self, record: dict[str, Any]) -> None:
        self._action_event_records.append(record)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True

        (self.run_dir / "run_manifest.json").write_text(
            json.dumps(self.config.to_json(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        with (self.run_dir / "event_log.jsonl").open("w", encoding="utf-8") as handle:
            for event in self._event_log_records:
                handle.write(json.dumps(event, ensure_ascii=False) + "\n")

        with (self.run_dir / "stream_chunks.jsonl").open("w", encoding="utf-8") as handle:
            for chunk in self._stream_chunk_records:
                handle.write(json.dumps(chunk, ensure_ascii=False) + "\n")

        with (self.run_dir / "request_metrics.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=REQUEST_METRIC_FIELDNAMES, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(self._request_metric_records)

        with (self.run_dir / "action_events.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=ACTION_EVENT_FIELDNAMES, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(self._action_event_records)

        if self._request_payload_records:
            self.request_payload_dir.mkdir(exist_ok=True)
            for experiment_label, request_sequence, payload in self._request_payload_records:
                path = self.request_payload_dir / f"{request_sequence:05d}_{experiment_label}.json"
                path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
