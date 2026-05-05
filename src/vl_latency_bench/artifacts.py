from __future__ import annotations

import csv
import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from vl_latency_bench.config_types import BenchmarkSuiteConfig


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class ArtifactWriter:
    def __init__(self, config: BenchmarkSuiteConfig) -> None:
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        self.run_dir = Path(config.artifact_root) / f"{timestamp}_{config.suite_label}"
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.request_payload_dir = self.run_dir / "request_payloads"
        self.request_payload_dir.mkdir(exist_ok=True)

        self._event_log_file = (self.run_dir / "event_log.jsonl").open("w", encoding="utf-8")
        self._stream_chunk_file = (self.run_dir / "stream_chunks.jsonl").open("w", encoding="utf-8")
        self._request_metrics_file = (self.run_dir / "request_metrics.csv").open(
            "w",
            encoding="utf-8",
            newline="",
        )
        self._action_events_file = (self.run_dir / "action_events.csv").open(
            "w",
            encoding="utf-8",
            newline="",
        )

        self.request_metrics_writer = csv.DictWriter(
            self._request_metrics_file,
            fieldnames=[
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
                "time_to_action_end_ms",
                "time_to_action_end_minus_network_ms",
                "status",
                "failure_reason",
                "finish_reason",
                "prompt_tokens_estimated",
                "prompt_tokenizer_mode",
                "prompt_text_characters",
                "prompt_image_count",
                "output_tokens_estimated",
                "payload_bytes",
                "streamed_characters",
                "model",
                "action_block",
            ],
        )
        self.request_metrics_writer.writeheader()

        self.action_events_writer = csv.DictWriter(
            self._action_events_file,
            fieldnames=[
                "suite_label",
                "experiment_label",
                "iteration_index",
                "stream_index",
                "request_sequence",
                "step_index",
                "execution_wall_utc",
                "execution_perf_ns",
                "execution_elapsed_ms",
                "mouse_x",
                "mouse_y",
                "scroll",
                "keys",
                "label",
                "action_block",
            ],
        )
        self.action_events_writer.writeheader()

        manifest_path = self.run_dir / "run_manifest.json"
        manifest_path.write_text(
            json.dumps(config.to_json(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    def log_event(self, event: dict[str, Any]) -> None:
        self._event_log_file.write(json.dumps(event, ensure_ascii=False) + "\n")
        self._event_log_file.flush()

    def log_stream_chunk(self, enabled: bool, chunk: dict[str, Any]) -> None:
        if not enabled:
            return
        self._stream_chunk_file.write(json.dumps(chunk, ensure_ascii=False) + "\n")
        self._stream_chunk_file.flush()

    def save_request_payload(
        self,
        enabled: bool,
        experiment_label: str,
        request_sequence: int,
        payload: dict[str, Any],
    ) -> None:
        if not enabled:
            return
        path = self.request_payload_dir / f"{request_sequence:05d}_{experiment_label}.json"
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    def write_request_metric(self, record: dict[str, Any]) -> None:
        self.request_metrics_writer.writerow(record)
        self._request_metrics_file.flush()

    def write_action_event(self, record: dict[str, Any]) -> None:
        self.action_events_writer.writerow(record)
        self._action_events_file.flush()

    def close(self) -> None:
        self._event_log_file.close()
        self._stream_chunk_file.close()
        self._request_metrics_file.close()
        self._action_events_file.close()
