from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any
from urllib.parse import urljoin

import httpx

from vl_latency_bench.action_parser import ActionBlock, extract_action_block, parse_action_block, parse_action_progress
from vl_latency_bench.artifacts import ArtifactWriter, utc_now_iso
from vl_latency_bench.config_types import (
    EVALUATION_MODE_ACTION_BLOCK,
    EVALUATION_MODE_THROUGHPUT,
    EVALUATION_MODE_TOKEN_INTERVAL,
    BenchmarkSuiteConfig,
    ExperimentConfig,
)
from vl_latency_bench.live_plot import LivePlotter
from vl_latency_bench.token_counter import count_text_tokens, estimate_payload_tokens, estimate_text_tokens


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class TerminalStreamView:
    def __init__(self, width: int = 140) -> None:
        self.width = width
        self.enabled = False
        self._last_rendered = ""

    def update(self, text: str) -> None:
        return

    def clear(self, message: str = "waiting for new tokens...") -> None:
        return

    def print_notice(self, message: str) -> None:
        return


@dataclass(slots=True)
class StreamResult:
    action_block: ActionBlock | None
    action_end_perf_ns: int | None
    action_end_wall_utc: str | None
    completion_perf_ns: int | None
    completion_wall_utc: str | None
    request_started_perf_ns: int
    request_started_wall_utc: str
    response_header_latency_ms: float
    time_to_first_token_ms: float | None
    time_to_last_token_ms: float | None
    time_to_action_end_ms: float | None
    time_to_completion_ms: float | None
    network_rtt_ms: float
    streamed_text: str
    output_tokens_estimated: int
    prompt_tokens_estimated: int
    prompt_text_tokens_estimated: int
    prompt_image_tokens_estimated: int
    prompt_tokenizer_mode: str
    prompt_text_characters: int
    prompt_image_count: int
    payload_bytes: int
    status: str
    finish_reason: str | None = None
    failure_reason: str = ""
    realtime_executed: bool = False
    token_event_count: int = 0
    output_token_count_mode: str = ""
    output_text_tokens_estimated: int = 0
    output_text_token_count_mode: str = ""
    decode_duration_ms: float | None = None
    decode_tokens_counted: int = 0
    decode_throughput_tokens_per_s: float | None = None
    request_output_throughput_tokens_per_s: float | None = None
    streamed_chunk_count: int = 0
    forward_passes_estimated: int = 0
    decode_forward_passes_counted: int = 0
    decode_forward_passes_per_s: float | None = None
    request_forward_passes_per_s: float | None = None
    target_output_tokens: int = 0


@dataclass(slots=True)
class CacheFlushResult:
    elapsed_ns: int
    status: str
    failure_reason: str = ""

    @property
    def elapsed_ms(self) -> float:
        return self.elapsed_ns / 1_000_000

    @property
    def success(self) -> bool:
        return self.status == "ok"


def _record_action_event(
    artifact_writer: ArtifactWriter,
    suite_label: str,
    experiment_label: str,
    iteration_index: int,
    stream_index: int,
    request_sequence: int,
    step_index: int,
    execution_perf_ns: int,
    execution_wall_utc: str,
    mouse_x: int,
    mouse_y: int,
    scroll: int,
    keys: list[str],
    label: str,
    action_block: str,
    excluded_overhead_ns: int,
    event_kind: str = "action_step",
    token_threshold: int | str = "",
    output_tokens_estimated: int | str = "",
    streamed_characters: int | str = "",
) -> None:
    adjusted_perf_ns = execution_perf_ns - excluded_overhead_ns
    artifact_writer.write_action_event(
        {
            "suite_label": suite_label,
            "experiment_label": experiment_label,
            "iteration_index": iteration_index,
            "stream_index": stream_index,
            "request_sequence": request_sequence,
            "step_index": step_index,
            "event_kind": event_kind,
            "token_threshold": token_threshold,
            "output_tokens_estimated": output_tokens_estimated,
            "token_count_mode": "",
            "streamed_characters": streamed_characters,
            "execution_wall_utc": execution_wall_utc,
            "execution_perf_ns": execution_perf_ns,
            "execution_adjusted_perf_ns": adjusted_perf_ns,
            "execution_elapsed_ms": execution_perf_ns / 1_000_000,
            "excluded_overhead_ms": excluded_overhead_ns / 1_000_000,
            "mouse_x": mouse_x,
            "mouse_y": mouse_y,
            "scroll": scroll,
            "keys": " ".join(keys),
            "label": label,
            "action_block": action_block,
        }
    )
    artifact_writer.log_event(
        {
            "type": "action_plotted",
            "suite_label": suite_label,
            "experiment_label": experiment_label,
            "iteration_index": iteration_index,
            "stream_index": stream_index,
            "request_sequence": request_sequence,
            "step_index": step_index,
            "wall_utc": execution_wall_utc,
            "perf_ns": execution_perf_ns,
            "adjusted_perf_ns": adjusted_perf_ns,
            "excluded_overhead_ms": excluded_overhead_ns / 1_000_000,
            "keys": keys,
            "event_kind": event_kind,
            "token_threshold": token_threshold,
            "output_tokens_estimated": output_tokens_estimated,
            "streamed_characters": streamed_characters,
            "token_count_mode": "stream_chunks",
        }
    )


def _record_realtime_action_progress(
    artifact_writer: ArtifactWriter,
    suite_label: str,
    experiment_label: str,
    iteration_index: int,
    stream_index: int,
    request_sequence: int,
    streamed_text: str,
    execution_perf_ns: int,
    execution_wall_utc: str,
    mouse_emitted: bool,
    emitted_step_indices: set[int],
    excluded_overhead_ns: int,
) -> bool:
    progress = parse_action_progress(streamed_text)
    if (
        not progress
        or not progress.mouse_ready
        or progress.mouse_x is None
        or progress.mouse_y is None
        or progress.scroll is None
    ):
        return mouse_emitted

    if not mouse_emitted:
        mouse_emitted = True
        _record_action_event(
            artifact_writer=artifact_writer,
            suite_label=suite_label,
            experiment_label=experiment_label,
            iteration_index=iteration_index,
            stream_index=stream_index,
            request_sequence=request_sequence,
            step_index=-1,
            execution_perf_ns=execution_perf_ns,
            execution_wall_utc=execution_wall_utc,
            mouse_x=progress.mouse_x,
            mouse_y=progress.mouse_y,
            scroll=progress.scroll,
            keys=[],
            label="mouse-ready",
            action_block=streamed_text,
            excluded_overhead_ns=excluded_overhead_ns,
            event_kind="mouse_ready",
        )

    for step in progress.completed_steps:
        if step.step_index in emitted_step_indices:
            continue
        emitted_step_indices.add(step.step_index)
        _record_action_event(
            artifact_writer=artifact_writer,
            suite_label=suite_label,
            experiment_label=experiment_label,
            iteration_index=iteration_index,
            stream_index=stream_index,
            request_sequence=request_sequence,
            step_index=step.step_index,
            execution_perf_ns=execution_perf_ns,
            execution_wall_utc=execution_wall_utc,
            mouse_x=progress.mouse_x,
            mouse_y=progress.mouse_y,
            scroll=progress.scroll,
            keys=step.keys,
            label=step.label,
            action_block=streamed_text,
            excluded_overhead_ns=excluded_overhead_ns,
        )

    return mouse_emitted


def _record_token_interval_event(
    artifact_writer: ArtifactWriter,
    suite_label: str,
    experiment_label: str,
    iteration_index: int,
    stream_index: int,
    request_sequence: int,
    event_index: int,
    token_threshold: int,
    output_tokens_estimated: int,
    streamed_characters: int,
    execution_perf_ns: int,
    execution_wall_utc: str,
    excluded_overhead_ns: int,
) -> None:
    adjusted_perf_ns = execution_perf_ns - excluded_overhead_ns
    record = {
        "suite_label": suite_label,
        "experiment_label": experiment_label,
        "iteration_index": iteration_index,
        "stream_index": stream_index,
        "request_sequence": request_sequence,
        "step_index": event_index,
        "event_kind": "token_interval",
        "token_threshold": token_threshold,
        "output_tokens_estimated": output_tokens_estimated,
        "token_count_mode": "stream_chunks",
        "streamed_characters": streamed_characters,
        "execution_wall_utc": execution_wall_utc,
        "execution_perf_ns": execution_perf_ns,
        "execution_adjusted_perf_ns": adjusted_perf_ns,
        "execution_elapsed_ms": execution_perf_ns / 1_000_000,
        "excluded_overhead_ms": excluded_overhead_ns / 1_000_000,
        "mouse_x": "",
        "mouse_y": "",
        "scroll": "",
        "keys": "",
        "label": f">={token_threshold} output tokens",
        "action_block": "",
    }
    artifact_writer.write_action_event(record)
    artifact_writer.log_event(
        {
            "type": "token_interval_plotted",
            "suite_label": suite_label,
            "experiment_label": experiment_label,
            "iteration_index": iteration_index,
            "stream_index": stream_index,
            "request_sequence": request_sequence,
            "step_index": event_index,
            "wall_utc": execution_wall_utc,
            "perf_ns": execution_perf_ns,
            "adjusted_perf_ns": adjusted_perf_ns,
            "excluded_overhead_ms": excluded_overhead_ns / 1_000_000,
            "token_threshold": token_threshold,
            "output_tokens_estimated": output_tokens_estimated,
            "streamed_characters": streamed_characters,
        }
    )


def _record_token_interval_progress(
    artifact_writer: ArtifactWriter,
    suite_label: str,
    experiment: ExperimentConfig,
    iteration_index: int,
    stream_index: int,
    request_sequence: int,
    streamed_text: str,
    execution_perf_ns: int,
    execution_wall_utc: str,
    excluded_overhead_ns: int,
    next_token_threshold: int,
    token_event_count: int,
    output_tokens_so_far: int,
) -> tuple[int, int]:
    while output_tokens_so_far >= next_token_threshold:
        _record_token_interval_event(
            artifact_writer=artifact_writer,
            suite_label=suite_label,
            experiment_label=experiment.label,
            iteration_index=iteration_index,
            stream_index=stream_index,
            request_sequence=request_sequence,
            event_index=token_event_count,
            token_threshold=next_token_threshold,
            output_tokens_estimated=output_tokens_so_far,
            streamed_characters=len(streamed_text),
            execution_perf_ns=execution_perf_ns,
            execution_wall_utc=execution_wall_utc,
            excluded_overhead_ns=excluded_overhead_ns,
        )
        token_event_count += 1
        next_token_threshold += experiment.evaluation.token_interval
    return next_token_threshold, token_event_count


def _server_root_url(base_url: str) -> str:
    stripped = base_url.rstrip("/")
    return stripped[:-3] if stripped.endswith("/v1") else stripped


async def flush_model_cache(
    client: httpx.AsyncClient,
    suite_config: BenchmarkSuiteConfig,
    experiment: ExperimentConfig,
    artifact_writer: ArtifactWriter,
    request_sequence: int,
    iteration_index: int,
    stream_index: int,
) -> CacheFlushResult:
    endpoint = experiment.endpoint
    flush_url = urljoin(
        _server_root_url(endpoint.base_url).rstrip("/") + "/",
        endpoint.flush_cache_path.lstrip("/"),
    )
    started_perf_ns = time.perf_counter_ns()
    started_wall_utc = _utc_now_iso()
    artifact_writer.log_event(
        {
            "type": "cache_flush_started",
            "suite_label": suite_config.suite_label,
            "experiment_label": experiment.label,
            "iteration_index": iteration_index,
            "stream_index": stream_index,
            "request_sequence": request_sequence,
            "wall_utc": started_wall_utc,
            "perf_ns": started_perf_ns,
            "url": flush_url,
            "timeout_s": endpoint.flush_cache_timeout_s,
        }
    )

    failure_reason = ""
    status = "ok"
    response_status_code: int | None = None
    response_text = ""
    try:
        response = await client.post(
            flush_url,
            params={"timeout": endpoint.flush_cache_timeout_s},
            headers=_build_headers(endpoint.api_key, endpoint.extra_headers),
        )
        response_status_code = response.status_code
        response_text = response.text.strip()
        if response.status_code >= 400:
            status = "failed"
            failure_reason = f"HTTP {response.status_code}: {response_text[:500]}"
    except httpx.HTTPError as exc:
        status = "failed"
        failure_reason = repr(exc)

    finished_perf_ns = time.perf_counter_ns()
    elapsed_ns = finished_perf_ns - started_perf_ns
    result = CacheFlushResult(
        elapsed_ns=elapsed_ns,
        status=status,
        failure_reason=failure_reason,
    )
    artifact_writer.log_event(
        {
            "type": "cache_flush_completed",
            "suite_label": suite_config.suite_label,
            "experiment_label": experiment.label,
            "iteration_index": iteration_index,
            "stream_index": stream_index,
            "request_sequence": request_sequence,
            "wall_utc": _utc_now_iso(),
            "perf_ns": finished_perf_ns,
            "elapsed_ms": result.elapsed_ms,
            "status": status,
            "failure_reason": failure_reason,
            "response_status_code": response_status_code,
            "response_text": response_text[:500],
        }
    )
    return result


async def probe_network_rtt(
    client: httpx.AsyncClient,
    experiment: ExperimentConfig,
) -> float:
    endpoint = experiment.endpoint
    if endpoint.latency_probe_samples <= 0:
        return 0.0
    probe_url = urljoin(endpoint.base_url.rstrip("/") + "/", endpoint.latency_probe_path.lstrip("/"))
    samples_ms: list[float] = []
    for _ in range(max(1, endpoint.latency_probe_samples)):
        started_ns = time.perf_counter_ns()
        response = await client.request(
            endpoint.latency_probe_method.upper(),
            probe_url,
            headers=_build_headers(endpoint.api_key, endpoint.extra_headers),
        )
        response.raise_for_status()
        ended_ns = time.perf_counter_ns()
        samples_ms.append((ended_ns - started_ns) / 1_000_000)
    samples_ms.sort()
    return samples_ms[len(samples_ms) // 2]


def _build_headers(api_key: str, extra_headers: dict[str, str]) -> dict[str, str]:
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    headers.update(extra_headers)
    return headers


async def run_stream_request(
    client: httpx.AsyncClient,
    suite_config: BenchmarkSuiteConfig,
    experiment: ExperimentConfig,
    artifact_writer: ArtifactWriter,
    stream_view: TerminalStreamView,
    request_sequence: int,
    iteration_index: int,
    stream_index: int,
    previous_action_blocks: list[str],
    excluded_overhead_ns: int,
) -> StreamResult:
    payload = experiment.build_payload(
        previous_action_blocks,
        request_sequence=request_sequence,
    )
    prompt_estimate = estimate_payload_tokens(payload, experiment.token_counter)
    payload_bytes = len(json.dumps(payload, ensure_ascii=False).encode("utf-8"))
    artifact_writer.save_request_payload(
        suite_config.save_request_payloads,
        experiment.label,
        request_sequence,
        payload,
    )

    network_rtt_ms = await probe_network_rtt(client, experiment)
    artifact_writer.log_event(
        {
            "type": "latency_probe",
            "suite_label": suite_config.suite_label,
            "experiment_label": experiment.label,
            "iteration_index": iteration_index,
            "stream_index": stream_index,
            "request_sequence": request_sequence,
            "network_rtt_ms": network_rtt_ms,
            "wall_utc": utc_now_iso(),
            "perf_ns": time.perf_counter_ns(),
        }
    )

    endpoint = experiment.endpoint
    url = urljoin(endpoint.base_url.rstrip("/") + "/", endpoint.chat_completions_path.lstrip("/"))
    request_started_perf_ns = time.perf_counter_ns()
    request_started_wall_utc = _utc_now_iso()
    response_header_latency_ms = 0.0
    first_token_perf_ns: int | None = None
    last_token_perf_ns: int | None = None
    action_end_perf_ns: int | None = None
    action_end_wall_utc: str | None = None
    finish_reason: str | None = None
    streamed_text = ""
    streamed_parts: list[str] = []
    chunk_index = 0
    mouse_emitted = False
    emitted_step_indices: set[int] = set()
    evaluation_mode = experiment.evaluation.mode
    needs_chunk_wall_utc = suite_config.save_stream_chunks or evaluation_mode in {
        EVALUATION_MODE_ACTION_BLOCK,
        EVALUATION_MODE_TOKEN_INTERVAL,
    }
    next_token_threshold = experiment.evaluation.token_interval
    token_event_count = 0
    output_token_units = 0
    completion_perf_ns: int | None = None
    completion_wall_utc: str | None = None

    artifact_writer.log_event(
        {
            "type": "request_started",
            "suite_label": suite_config.suite_label,
            "experiment_label": experiment.label,
            "iteration_index": iteration_index,
            "stream_index": stream_index,
            "request_sequence": request_sequence,
            "wall_utc": request_started_wall_utc,
            "perf_ns": request_started_perf_ns,
            "payload_bytes": payload_bytes,
            "cache_salt": payload.get("cache_salt"),
        }
    )

    if experiment.generation.stream_response:
        async with client.stream(
            "POST",
            url,
            json=payload,
            headers=_build_headers(endpoint.api_key, endpoint.extra_headers),
        ) as response:
            response.raise_for_status()
            response_header_latency_ms = (time.perf_counter_ns() - request_started_perf_ns) / 1_000_000

            async for line in response.aiter_lines():
                if not line or not line.startswith("data:"):
                    continue
                data = line.removeprefix("data:").strip()
                if data == "[DONE]":
                    completion_perf_ns = time.perf_counter_ns()
                    completion_wall_utc = _utc_now_iso()
                    break

                now_perf_ns = time.perf_counter_ns()
                now_wall_utc = _utc_now_iso() if needs_chunk_wall_utc else ""
                try:
                    payload_chunk = json.loads(data)
                except json.JSONDecodeError:
                    artifact_writer.log_event(
                        {
                            "type": "stream_chunk_decode_error",
                            "suite_label": suite_config.suite_label,
                            "experiment_label": experiment.label,
                            "iteration_index": iteration_index,
                            "stream_index": stream_index,
                            "request_sequence": request_sequence,
                            "wall_utc": now_wall_utc or _utc_now_iso(),
                            "perf_ns": now_perf_ns,
                            "raw_data": data,
                        }
                    )
                    continue

                choice = payload_chunk["choices"][0]
                finish_reason = choice.get("finish_reason") or finish_reason
                matched_stop = choice.get("matched_stop")

                delta = choice.get("delta", {})
                content = delta.get("content", "")
                if isinstance(content, list):
                    content = "".join(
                        item.get("text", "")
                        for item in content
                        if isinstance(item, dict)
                    )
                if not content:
                    if (
                        finish_reason == "stop"
                        and isinstance(matched_stop, str)
                        and matched_stop
                        and matched_stop not in streamed_text
                    ):
                        now_perf_ns = time.perf_counter_ns()
                        now_wall_utc = _utc_now_iso() if needs_chunk_wall_utc else ""
                        if first_token_perf_ns is None:
                            first_token_perf_ns = now_perf_ns
                        last_token_perf_ns = now_perf_ns
                        if evaluation_mode == EVALUATION_MODE_THROUGHPUT:
                            streamed_parts.append(matched_stop)
                        else:
                            streamed_text += matched_stop
                        output_token_units += 1
                        if suite_config.save_stream_chunks:
                            artifact_writer.log_stream_chunk(
                                True,
                                {
                                    "type": "stream_matched_stop",
                                    "suite_label": suite_config.suite_label,
                                    "experiment_label": experiment.label,
                                    "iteration_index": iteration_index,
                                    "stream_index": stream_index,
                                    "request_sequence": request_sequence,
                                    "chunk_index": chunk_index + 1,
                                    "wall_utc": now_wall_utc,
                                    "perf_ns": now_perf_ns,
                                    "content": matched_stop,
                                    "finish_reason": finish_reason,
                                },
                            )
                        if evaluation_mode == EVALUATION_MODE_TOKEN_INTERVAL:
                            next_token_threshold, token_event_count = _record_token_interval_progress(
                                artifact_writer=artifact_writer,
                                suite_label=suite_config.suite_label,
                                experiment=experiment,
                                iteration_index=iteration_index,
                                stream_index=stream_index,
                                request_sequence=request_sequence,
                                streamed_text=streamed_text,
                                execution_perf_ns=now_perf_ns,
                                execution_wall_utc=now_wall_utc,
                                excluded_overhead_ns=excluded_overhead_ns,
                                next_token_threshold=next_token_threshold,
                                token_event_count=token_event_count,
                                output_tokens_so_far=output_token_units,
                            )
                        elif evaluation_mode == EVALUATION_MODE_ACTION_BLOCK:
                            mouse_emitted = _record_realtime_action_progress(
                                artifact_writer=artifact_writer,
                                suite_label=suite_config.suite_label,
                                experiment_label=experiment.label,
                                iteration_index=iteration_index,
                                stream_index=stream_index,
                                request_sequence=request_sequence,
                                streamed_text=streamed_text,
                                execution_perf_ns=now_perf_ns,
                                execution_wall_utc=now_wall_utc,
                                mouse_emitted=mouse_emitted,
                                emitted_step_indices=emitted_step_indices,
                                excluded_overhead_ns=excluded_overhead_ns,
                            )
                            if extract_action_block(streamed_text) is not None:
                                action_end_perf_ns = now_perf_ns
                                action_end_wall_utc = now_wall_utc
                                completion_perf_ns = now_perf_ns
                                completion_wall_utc = now_wall_utc
                                break
                    continue

                if first_token_perf_ns is None:
                    first_token_perf_ns = now_perf_ns
                last_token_perf_ns = now_perf_ns

                chunk_index += 1
                output_token_units += 1
                if evaluation_mode == EVALUATION_MODE_THROUGHPUT:
                    streamed_parts.append(content)
                else:
                    streamed_text += content
                if suite_config.save_stream_chunks:
                    artifact_writer.log_stream_chunk(
                        True,
                        {
                            "type": "stream_chunk",
                            "suite_label": suite_config.suite_label,
                            "experiment_label": experiment.label,
                            "iteration_index": iteration_index,
                            "stream_index": stream_index,
                            "request_sequence": request_sequence,
                            "chunk_index": chunk_index,
                            "wall_utc": now_wall_utc,
                            "perf_ns": now_perf_ns,
                            "content": content,
                            "finish_reason": payload_chunk["choices"][0].get("finish_reason"),
                        },
                    )

                if evaluation_mode == EVALUATION_MODE_TOKEN_INTERVAL:
                    next_token_threshold, token_event_count = _record_token_interval_progress(
                        artifact_writer=artifact_writer,
                        suite_label=suite_config.suite_label,
                        experiment=experiment,
                        iteration_index=iteration_index,
                        stream_index=stream_index,
                        request_sequence=request_sequence,
                        streamed_text=streamed_text,
                        execution_perf_ns=now_perf_ns,
                        execution_wall_utc=now_wall_utc,
                        excluded_overhead_ns=excluded_overhead_ns,
                        next_token_threshold=next_token_threshold,
                        token_event_count=token_event_count,
                        output_tokens_so_far=output_token_units,
                    )
                elif evaluation_mode == EVALUATION_MODE_ACTION_BLOCK:
                    mouse_emitted = _record_realtime_action_progress(
                        artifact_writer=artifact_writer,
                        suite_label=suite_config.suite_label,
                        experiment_label=experiment.label,
                        iteration_index=iteration_index,
                        stream_index=stream_index,
                        request_sequence=request_sequence,
                        streamed_text=streamed_text,
                        execution_perf_ns=now_perf_ns,
                        execution_wall_utc=now_wall_utc,
                        mouse_emitted=mouse_emitted,
                        emitted_step_indices=emitted_step_indices,
                        excluded_overhead_ns=excluded_overhead_ns,
                    )

                    if extract_action_block(streamed_text) is not None:
                        action_end_perf_ns = now_perf_ns
                        action_end_wall_utc = now_wall_utc
                        completion_perf_ns = now_perf_ns
                        completion_wall_utc = now_wall_utc
                        break
    else:
        response = await client.post(
            url,
            json=payload,
            headers=_build_headers(endpoint.api_key, endpoint.extra_headers),
        )
        response.raise_for_status()
        now_perf_ns = time.perf_counter_ns()
        now_wall_utc = _utc_now_iso()
        response_header_latency_ms = (now_perf_ns - request_started_perf_ns) / 1_000_000
        data = response.json()
        choice = data["choices"][0]
        finish_reason = choice.get("finish_reason")
        content = choice.get("message", {}).get("content", "") or ""
        if isinstance(content, list):
            content = "".join(
                item.get("text", "")
                for item in content
                if isinstance(item, dict)
            )
        streamed_text = content
        if content:
            first_token_perf_ns = now_perf_ns
            last_token_perf_ns = now_perf_ns
            completion_perf_ns = now_perf_ns
            completion_wall_utc = now_wall_utc
            output_token_units = max(1, estimate_text_tokens(content, experiment.token_counter))
            if evaluation_mode == EVALUATION_MODE_ACTION_BLOCK:
                action_end_perf_ns = now_perf_ns
                action_end_wall_utc = now_wall_utc
            stream_view.print_notice(f"response> {streamed_text}")
            if suite_config.save_stream_chunks:
                artifact_writer.log_stream_chunk(
                    True,
                    {
                        "type": "non_stream_response",
                        "suite_label": suite_config.suite_label,
                        "experiment_label": experiment.label,
                        "iteration_index": iteration_index,
                        "stream_index": stream_index,
                        "request_sequence": request_sequence,
                        "chunk_index": 1,
                        "wall_utc": now_wall_utc,
                        "perf_ns": now_perf_ns,
                        "content": content,
                        "finish_reason": finish_reason,
                    },
                )
            if evaluation_mode == EVALUATION_MODE_TOKEN_INTERVAL:
                next_token_threshold, token_event_count = _record_token_interval_progress(
                    artifact_writer=artifact_writer,
                    suite_label=suite_config.suite_label,
                    experiment=experiment,
                    iteration_index=iteration_index,
                    stream_index=stream_index,
                    request_sequence=request_sequence,
                    streamed_text=streamed_text,
                    execution_perf_ns=now_perf_ns,
                    execution_wall_utc=now_wall_utc,
                    excluded_overhead_ns=excluded_overhead_ns,
                    next_token_threshold=next_token_threshold,
                    token_event_count=token_event_count,
                    output_tokens_so_far=output_token_units,
                )

    if first_token_perf_ns is not None and completion_perf_ns is None:
        completion_perf_ns = action_end_perf_ns or time.perf_counter_ns()
        completion_wall_utc = action_end_wall_utc or _utc_now_iso()

    if first_token_perf_ns is None:
        failure_reason = "The model stream ended before returning any text tokens."
        empty_output_count_mode = (
            "stream_chunks:forward_passes"
            if evaluation_mode in {EVALUATION_MODE_TOKEN_INTERVAL, EVALUATION_MODE_THROUGHPUT}
            else "empty"
        )
        artifact_writer.log_event(
            {
                "type": "stream_failed",
                "suite_label": suite_config.suite_label,
                "experiment_label": experiment.label,
                "iteration_index": iteration_index,
                "stream_index": stream_index,
                "request_sequence": request_sequence,
                "wall_utc": _utc_now_iso(),
                "perf_ns": time.perf_counter_ns(),
                "failure_reason": failure_reason,
                "streamed_text": streamed_text,
            }
        )
        stream_view.print_notice(f"invalid stream: {failure_reason}")
        return StreamResult(
            action_block=None,
            action_end_perf_ns=None,
            action_end_wall_utc=None,
            completion_perf_ns=None,
            completion_wall_utc=None,
            request_started_perf_ns=request_started_perf_ns,
            request_started_wall_utc=request_started_wall_utc,
            response_header_latency_ms=response_header_latency_ms,
            time_to_first_token_ms=None,
            time_to_last_token_ms=None,
            time_to_action_end_ms=None,
            time_to_completion_ms=None,
            network_rtt_ms=network_rtt_ms,
            streamed_text=streamed_text,
            output_tokens_estimated=0,
            prompt_tokens_estimated=prompt_estimate.estimated_tokens,
            prompt_text_tokens_estimated=prompt_estimate.text_tokens,
            prompt_image_tokens_estimated=prompt_estimate.image_tokens,
            prompt_tokenizer_mode=prompt_estimate.mode,
            prompt_text_characters=prompt_estimate.text_characters,
            prompt_image_count=prompt_estimate.image_count,
            payload_bytes=payload_bytes,
            status="invalid_response",
            finish_reason=finish_reason,
            failure_reason=failure_reason,
            token_event_count=token_event_count,
            output_token_count_mode=empty_output_count_mode,
            output_text_tokens_estimated=0,
            output_text_token_count_mode="empty",
            decode_duration_ms=None,
            decode_tokens_counted=0,
            decode_throughput_tokens_per_s=None,
            request_output_throughput_tokens_per_s=None,
            streamed_chunk_count=output_token_units,
            forward_passes_estimated=output_token_units,
            decode_forward_passes_counted=0,
            decode_forward_passes_per_s=None,
            request_forward_passes_per_s=None,
            target_output_tokens=experiment.generation.max_tokens,
        )

    if evaluation_mode == EVALUATION_MODE_THROUGHPUT and streamed_parts:
        streamed_text = "".join(streamed_parts)

    time_to_first_token_ms = (first_token_perf_ns - request_started_perf_ns) / 1_000_000
    if completion_perf_ns is None:
        completion_perf_ns = action_end_perf_ns or last_token_perf_ns or first_token_perf_ns
        completion_wall_utc = _utc_now_iso()
    if last_token_perf_ns is None:
        last_token_perf_ns = completion_perf_ns
    time_to_last_token_ms = (last_token_perf_ns - request_started_perf_ns) / 1_000_000
    time_to_completion_ms = (completion_perf_ns - request_started_perf_ns) / 1_000_000
    output_text_token_count = count_text_tokens(streamed_text, experiment.token_counter)
    if evaluation_mode in {EVALUATION_MODE_TOKEN_INTERVAL, EVALUATION_MODE_THROUGHPUT}:
        output_tokens_estimated = output_token_units
        output_token_count_mode = "stream_chunks:forward_passes"
    else:
        output_tokens_estimated = output_text_token_count.count
        output_token_count_mode = output_text_token_count.mode
    forward_passes_estimated = output_token_units
    decode_duration_ms = (last_token_perf_ns - first_token_perf_ns) / 1_000_000
    decode_forward_passes_counted = max(0, forward_passes_estimated - 1)
    decode_forward_passes_per_s = (
        decode_forward_passes_counted / (decode_duration_ms / 1_000)
        if decode_duration_ms > 0 and decode_forward_passes_counted > 0
        else None
    )
    request_forward_passes_per_s = (
        forward_passes_estimated / (time_to_last_token_ms / 1_000)
        if time_to_last_token_ms > 0 and forward_passes_estimated > 0
        else None
    )
    decode_tokens_counted = decode_forward_passes_counted
    decode_throughput_tokens_per_s = decode_forward_passes_per_s
    request_output_throughput_tokens_per_s = request_forward_passes_per_s

    if evaluation_mode in {EVALUATION_MODE_TOKEN_INTERVAL, EVALUATION_MODE_THROUGHPUT}:
        artifact_writer.log_event(
            {
                "type": "generation_completed",
                "suite_label": suite_config.suite_label,
                "experiment_label": experiment.label,
                "iteration_index": iteration_index,
                "stream_index": stream_index,
                "request_sequence": request_sequence,
                "wall_utc": completion_wall_utc,
                "perf_ns": completion_perf_ns,
                "time_to_last_token_ms": time_to_last_token_ms,
                "time_to_completion_ms": time_to_completion_ms,
                "output_tokens_estimated": output_tokens_estimated,
                "output_token_count_mode": output_token_count_mode,
                "output_text_tokens_estimated": output_text_token_count.count,
                "output_text_token_count_mode": output_text_token_count.mode,
                "streamed_chunk_count": output_token_units,
                "forward_passes_estimated": forward_passes_estimated,
                "decode_duration_ms": decode_duration_ms,
                "decode_tokens_counted": decode_tokens_counted,
                "decode_throughput_tokens_per_s": decode_throughput_tokens_per_s,
                "request_output_throughput_tokens_per_s": request_output_throughput_tokens_per_s,
                "decode_forward_passes_counted": decode_forward_passes_counted,
                "decode_forward_passes_per_s": decode_forward_passes_per_s,
                "request_forward_passes_per_s": request_forward_passes_per_s,
                "token_count_mode": (
                    "stream_chunks"
                    if evaluation_mode == EVALUATION_MODE_TOKEN_INTERVAL
                    else output_token_count_mode
                ),
                "token_event_count": token_event_count,
            }
        )
        return StreamResult(
            action_block=None,
            action_end_perf_ns=None,
            action_end_wall_utc=None,
            completion_perf_ns=completion_perf_ns,
            completion_wall_utc=completion_wall_utc,
            request_started_perf_ns=request_started_perf_ns,
            request_started_wall_utc=request_started_wall_utc,
            response_header_latency_ms=response_header_latency_ms,
            time_to_first_token_ms=time_to_first_token_ms,
            time_to_last_token_ms=time_to_last_token_ms,
            time_to_action_end_ms=None,
            time_to_completion_ms=time_to_completion_ms,
            network_rtt_ms=network_rtt_ms,
            streamed_text=streamed_text,
            output_tokens_estimated=output_tokens_estimated,
            prompt_tokens_estimated=prompt_estimate.estimated_tokens,
            prompt_text_tokens_estimated=prompt_estimate.text_tokens,
            prompt_image_tokens_estimated=prompt_estimate.image_tokens,
            prompt_tokenizer_mode=prompt_estimate.mode,
            prompt_text_characters=prompt_estimate.text_characters,
            prompt_image_count=prompt_estimate.image_count,
            payload_bytes=payload_bytes,
            status="ok",
            finish_reason=finish_reason,
            token_event_count=token_event_count,
            output_token_count_mode=output_token_count_mode,
            output_text_tokens_estimated=output_text_token_count.count,
            output_text_token_count_mode=output_text_token_count.mode,
            decode_duration_ms=decode_duration_ms,
            decode_tokens_counted=decode_tokens_counted,
            decode_throughput_tokens_per_s=decode_throughput_tokens_per_s,
            request_output_throughput_tokens_per_s=request_output_throughput_tokens_per_s,
            streamed_chunk_count=output_token_units,
            forward_passes_estimated=forward_passes_estimated,
            decode_forward_passes_counted=decode_forward_passes_counted,
            decode_forward_passes_per_s=decode_forward_passes_per_s,
            request_forward_passes_per_s=request_forward_passes_per_s,
            target_output_tokens=experiment.generation.max_tokens,
        )

    if action_end_perf_ns is None or action_end_wall_utc is None:
        failure_reason = "The model stream ended before the action block was complete."
        artifact_writer.log_event(
            {
                "type": "stream_failed",
                "suite_label": suite_config.suite_label,
                "experiment_label": experiment.label,
                "iteration_index": iteration_index,
                "stream_index": stream_index,
                "request_sequence": request_sequence,
                "wall_utc": _utc_now_iso(),
                "perf_ns": time.perf_counter_ns(),
                "failure_reason": failure_reason,
                "streamed_text": streamed_text,
            }
        )
        stream_view.print_notice(f"invalid stream: {failure_reason}")
        return StreamResult(
            action_block=None,
            action_end_perf_ns=None,
            action_end_wall_utc=None,
            completion_perf_ns=completion_perf_ns,
            completion_wall_utc=completion_wall_utc,
            request_started_perf_ns=request_started_perf_ns,
            request_started_wall_utc=request_started_wall_utc,
            response_header_latency_ms=response_header_latency_ms,
            time_to_first_token_ms=time_to_first_token_ms,
            time_to_last_token_ms=time_to_last_token_ms,
            time_to_action_end_ms=None,
            time_to_completion_ms=time_to_completion_ms,
            network_rtt_ms=network_rtt_ms,
            streamed_text=streamed_text,
            output_tokens_estimated=output_tokens_estimated,
            prompt_tokens_estimated=prompt_estimate.estimated_tokens,
            prompt_text_tokens_estimated=prompt_estimate.text_tokens,
            prompt_image_tokens_estimated=prompt_estimate.image_tokens,
            prompt_tokenizer_mode=prompt_estimate.mode,
            prompt_text_characters=prompt_estimate.text_characters,
            prompt_image_count=prompt_estimate.image_count,
            payload_bytes=payload_bytes,
            status="invalid_response",
            finish_reason=finish_reason,
            failure_reason=failure_reason,
            token_event_count=token_event_count,
            output_token_count_mode=output_token_count_mode,
            output_text_tokens_estimated=output_text_token_count.count,
            output_text_token_count_mode=output_text_token_count.mode,
            decode_duration_ms=decode_duration_ms,
            decode_tokens_counted=decode_tokens_counted,
            decode_throughput_tokens_per_s=decode_throughput_tokens_per_s,
            request_output_throughput_tokens_per_s=request_output_throughput_tokens_per_s,
            streamed_chunk_count=output_token_units,
            forward_passes_estimated=forward_passes_estimated,
            decode_forward_passes_counted=decode_forward_passes_counted,
            decode_forward_passes_per_s=decode_forward_passes_per_s,
            request_forward_passes_per_s=request_forward_passes_per_s,
            target_output_tokens=experiment.generation.max_tokens,
        )

    time_to_action_end_ms = (action_end_perf_ns - request_started_perf_ns) / 1_000_000
    try:
        action_block = parse_action_block(streamed_text)
    except ValueError as exc:
        failure_reason = f"Action block parse failed: {exc}"
        artifact_writer.log_event(
            {
                "type": "stream_failed",
                "suite_label": suite_config.suite_label,
                "experiment_label": experiment.label,
                "iteration_index": iteration_index,
                "stream_index": stream_index,
                "request_sequence": request_sequence,
                "wall_utc": _utc_now_iso(),
                "perf_ns": time.perf_counter_ns(),
                "failure_reason": failure_reason,
                "streamed_text": streamed_text,
            }
        )
        stream_view.print_notice(f"invalid stream: {failure_reason}")
        return StreamResult(
            action_block=None,
            action_end_perf_ns=action_end_perf_ns,
            action_end_wall_utc=action_end_wall_utc,
            completion_perf_ns=completion_perf_ns,
            completion_wall_utc=completion_wall_utc,
            request_started_perf_ns=request_started_perf_ns,
            request_started_wall_utc=request_started_wall_utc,
            response_header_latency_ms=response_header_latency_ms,
            time_to_first_token_ms=time_to_first_token_ms,
            time_to_last_token_ms=time_to_last_token_ms,
            time_to_action_end_ms=time_to_action_end_ms,
            time_to_completion_ms=time_to_completion_ms,
            network_rtt_ms=network_rtt_ms,
            streamed_text=streamed_text,
            output_tokens_estimated=output_tokens_estimated,
            prompt_tokens_estimated=prompt_estimate.estimated_tokens,
            prompt_text_tokens_estimated=prompt_estimate.text_tokens,
            prompt_image_tokens_estimated=prompt_estimate.image_tokens,
            prompt_tokenizer_mode=prompt_estimate.mode,
            prompt_text_characters=prompt_estimate.text_characters,
            prompt_image_count=prompt_estimate.image_count,
            payload_bytes=payload_bytes,
            status="invalid_response",
            finish_reason=finish_reason,
            failure_reason=failure_reason,
            token_event_count=token_event_count,
            streamed_chunk_count=output_token_units,
            target_output_tokens=experiment.generation.max_tokens,
        )

    artifact_writer.log_event(
        {
            "type": "action_block_completed",
            "suite_label": suite_config.suite_label,
            "experiment_label": experiment.label,
            "iteration_index": iteration_index,
            "stream_index": stream_index,
            "request_sequence": request_sequence,
            "wall_utc": action_end_wall_utc,
            "perf_ns": action_end_perf_ns,
            "time_to_action_end_ms": time_to_action_end_ms,
            "time_to_last_token_ms": time_to_last_token_ms,
            "output_tokens_estimated": output_tokens_estimated,
            "output_token_count_mode": output_token_count_mode,
            "output_text_tokens_estimated": output_text_token_count.count,
            "output_text_token_count_mode": output_text_token_count.mode,
            "forward_passes_estimated": forward_passes_estimated,
            "decode_duration_ms": decode_duration_ms,
            "decode_throughput_tokens_per_s": decode_throughput_tokens_per_s,
            "decode_forward_passes_per_s": decode_forward_passes_per_s,
            "action_block": action_block.raw_block,
        }
    )

    return StreamResult(
        action_block=action_block,
        action_end_perf_ns=action_end_perf_ns,
        action_end_wall_utc=action_end_wall_utc,
        completion_perf_ns=completion_perf_ns,
        completion_wall_utc=completion_wall_utc,
        request_started_perf_ns=request_started_perf_ns,
        request_started_wall_utc=request_started_wall_utc,
        response_header_latency_ms=response_header_latency_ms,
        time_to_first_token_ms=time_to_first_token_ms,
        time_to_last_token_ms=time_to_last_token_ms,
        time_to_action_end_ms=time_to_action_end_ms,
        time_to_completion_ms=time_to_completion_ms,
        network_rtt_ms=network_rtt_ms,
        streamed_text=streamed_text,
        output_tokens_estimated=output_tokens_estimated,
        prompt_tokens_estimated=prompt_estimate.estimated_tokens,
        prompt_text_tokens_estimated=prompt_estimate.text_tokens,
        prompt_image_tokens_estimated=prompt_estimate.image_tokens,
        prompt_tokenizer_mode=prompt_estimate.mode,
        prompt_text_characters=prompt_estimate.text_characters,
        prompt_image_count=prompt_estimate.image_count,
        payload_bytes=payload_bytes,
        status="ok",
        finish_reason=finish_reason,
        realtime_executed=experiment.generation.stream_response,
        token_event_count=token_event_count,
        output_token_count_mode=output_token_count_mode,
        output_text_tokens_estimated=output_text_token_count.count,
        output_text_token_count_mode=output_text_token_count.mode,
        decode_duration_ms=decode_duration_ms,
        decode_tokens_counted=decode_tokens_counted,
        decode_throughput_tokens_per_s=decode_throughput_tokens_per_s,
        request_output_throughput_tokens_per_s=request_output_throughput_tokens_per_s,
        streamed_chunk_count=output_token_units,
        forward_passes_estimated=forward_passes_estimated,
        decode_forward_passes_counted=decode_forward_passes_counted,
        decode_forward_passes_per_s=decode_forward_passes_per_s,
        request_forward_passes_per_s=request_forward_passes_per_s,
        target_output_tokens=experiment.generation.max_tokens,
    )


async def execute_action_block(
    suite_config: BenchmarkSuiteConfig,
    experiment: ExperimentConfig,
    artifact_writer: ArtifactWriter,
    live_plotter: LivePlotter | None,
    stream_view: TerminalStreamView,
    request_sequence: int,
    iteration_index: int,
    stream_index: int,
    action_block: ActionBlock,
    action_end_perf_ns: int,
    excluded_overhead_ns: int,
) -> None:
    if live_plotter is not None:
        live_plotter.update_action_block(
            experiment.label,
            iteration_index,
            stream_index,
            action_block,
            experiment.action_step_interval_ms,
        )
    stream_view.clear()

    step_interval_ns = experiment.action_step_interval_ms * 1_000_000
    execution_base_perf_ns = max(action_end_perf_ns, time.perf_counter_ns())
    for step in action_block.steps:
        target_perf_ns = execution_base_perf_ns + (step.step_index * step_interval_ns)
        while True:
            now_perf_ns = time.perf_counter_ns()
            remaining_ns = target_perf_ns - now_perf_ns
            if remaining_ns <= 0:
                break
            await asyncio.sleep(min(remaining_ns / 1_000_000_000, 0.005))

        execution_perf_ns = time.perf_counter_ns()
        execution_wall_utc = _utc_now_iso()
        _record_action_event(
            artifact_writer=artifact_writer,
            suite_label=suite_config.suite_label,
            experiment_label=experiment.label,
            iteration_index=iteration_index,
            stream_index=stream_index,
            request_sequence=request_sequence,
            step_index=step.step_index,
            execution_perf_ns=execution_perf_ns,
            execution_wall_utc=execution_wall_utc,
            mouse_x=action_block.mouse_x,
            mouse_y=action_block.mouse_y,
            scroll=action_block.scroll,
            keys=step.keys,
            label=step.label,
            action_block=action_block.raw_block,
            excluded_overhead_ns=excluded_overhead_ns,
        )


async def run_suite(config: BenchmarkSuiteConfig) -> str:
    artifact_writer = ArtifactWriter(config)
    live_plotter = LivePlotter() if config.enable_live_plot else None
    stream_view = TerminalStreamView()
    request_sequence = 0
    action_tasks: list[asyncio.Task[None]] = []
    excluded_overhead_ns = 0

    try:
        for experiment in config.experiments:
            timeout = httpx.Timeout(experiment.endpoint.timeout_s)
            async with httpx.AsyncClient(timeout=timeout, verify=experiment.endpoint.verify_ssl) as client:
                previous_action_blocks: list[str] = []
                for iteration_index in range(experiment.iterations):
                    for stream_index in range(experiment.streams_per_iteration):
                        request_sequence += 1
                        result = await run_stream_request(
                            client=client,
                            suite_config=config,
                            experiment=experiment,
                            artifact_writer=artifact_writer,
                            stream_view=stream_view,
                            request_sequence=request_sequence,
                            iteration_index=iteration_index,
                            stream_index=stream_index,
                            previous_action_blocks=previous_action_blocks,
                            excluded_overhead_ns=excluded_overhead_ns,
                        )

                        adjusted_action_end_ms = (
                            max(0.0, result.time_to_action_end_ms - result.network_rtt_ms)
                            if result.time_to_action_end_ms is not None
                            else None
                        )
                        adjusted_completion_ms = (
                            max(0.0, result.time_to_completion_ms - result.network_rtt_ms)
                            if result.time_to_completion_ms is not None
                            else None
                        )
                        if live_plotter is not None:
                            live_plotter.update_request_metrics(
                                request_sequence=request_sequence,
                                prompt_tokens=result.prompt_tokens_estimated,
                                adjusted_latency_ms=(
                                    adjusted_action_end_ms
                                    if adjusted_action_end_ms is not None
                                    else adjusted_completion_ms or 0.0
                                ),
                                ttft_ms=result.time_to_first_token_ms or 0.0,
                                network_rtt_ms=result.network_rtt_ms,
                            )

                        if result.status == "ok" and result.action_block is not None and result.action_end_perf_ns is not None:
                            previous_action_blocks.append(result.action_block.raw_block)
                            if not result.realtime_executed:
                                action_excluded_overhead_ns = excluded_overhead_ns
                                action_tasks.append(
                                    asyncio.create_task(
                                        execute_action_block(
                                            suite_config=config,
                                            experiment=experiment,
                                            artifact_writer=artifact_writer,
                                            live_plotter=live_plotter,
                                            stream_view=stream_view,
                                            request_sequence=request_sequence,
                                            iteration_index=iteration_index,
                                            stream_index=stream_index,
                                            action_block=result.action_block,
                                            action_end_perf_ns=result.action_end_perf_ns,
                                            excluded_overhead_ns=action_excluded_overhead_ns,
                                        )
                                    )
                                )
                                action_tasks = [task for task in action_tasks if not task.done()]

                        cache_flush_result: CacheFlushResult | None = None
                        cache_flush_error: RuntimeError | None = None
                        if experiment.endpoint.flush_cache_after_stream:
                            cache_flush_result = await flush_model_cache(
                                client=client,
                                suite_config=config,
                                experiment=experiment,
                                artifact_writer=artifact_writer,
                                request_sequence=request_sequence,
                                iteration_index=iteration_index,
                                stream_index=stream_index,
                            )
                            excluded_overhead_ns += cache_flush_result.elapsed_ns
                            if (
                                not cache_flush_result.success
                                and experiment.endpoint.flush_cache_required
                            ):
                                cache_flush_error = RuntimeError(
                                    "Cache flush failed after "
                                    f"request {request_sequence}: "
                                    f"{cache_flush_result.failure_reason}"
                                )

                        artifact_writer.write_request_metric(
                            {
                                "suite_label": config.suite_label,
                                "experiment_label": experiment.label,
                                "iteration_index": iteration_index,
                                "stream_index": stream_index,
                                "request_sequence": request_sequence,
                                "force_cold_request": experiment.generation.force_cold_requests,
                                "cache_salt": (
                                    experiment.generation.cache_salt_for_request(request_sequence)
                                    or ""
                                ),
                                "request_started_wall_utc": result.request_started_wall_utc,
                                "request_started_perf_ns": result.request_started_perf_ns,
                                "network_rtt_ms": result.network_rtt_ms,
                                "response_header_latency_ms": result.response_header_latency_ms,
                                "time_to_first_token_ms": result.time_to_first_token_ms,
                                "time_to_last_token_ms": result.time_to_last_token_ms,
                                "time_to_action_end_ms": result.time_to_action_end_ms,
                                "time_to_action_end_minus_network_ms": (
                                    adjusted_action_end_ms
                                    if adjusted_action_end_ms is not None
                                    else ""
                                ),
                                "time_to_completion_ms": result.time_to_completion_ms,
                                "time_to_completion_minus_network_ms": (
                                    adjusted_completion_ms
                                    if adjusted_completion_ms is not None
                                    else ""
                                ),
                                "post_stream_cache_flush_ms": (
                                    cache_flush_result.elapsed_ms
                                    if cache_flush_result is not None
                                    else ""
                                ),
                                "post_stream_cache_flush_status": (
                                    cache_flush_result.status
                                    if cache_flush_result is not None
                                    else ""
                                ),
                                "post_stream_cache_flush_failure_reason": (
                                    cache_flush_result.failure_reason
                                    if cache_flush_result is not None
                                    else ""
                                ),
                                "status": result.status,
                                "failure_reason": result.failure_reason,
                                "finish_reason": result.finish_reason,
                                "prompt_tokens_estimated": result.prompt_tokens_estimated,
                                "prompt_text_tokens_estimated": result.prompt_text_tokens_estimated,
                                "prompt_image_tokens_estimated": result.prompt_image_tokens_estimated,
                                "prompt_tokenizer_mode": result.prompt_tokenizer_mode,
                                "prompt_text_characters": result.prompt_text_characters,
                                "prompt_image_count": result.prompt_image_count,
                                "target_output_tokens": result.target_output_tokens,
                                "output_tokens_estimated": result.output_tokens_estimated,
                                "output_token_count_mode": result.output_token_count_mode,
                                "output_text_tokens_estimated": result.output_text_tokens_estimated,
                                "output_text_token_count_mode": result.output_text_token_count_mode,
                                "streamed_chunk_count": result.streamed_chunk_count,
                                "forward_passes_estimated": result.forward_passes_estimated,
                                "payload_bytes": result.payload_bytes,
                                "streamed_characters": len(result.streamed_text),
                                "decode_duration_ms": result.decode_duration_ms,
                                "decode_tokens_counted": result.decode_tokens_counted,
                                "decode_throughput_tokens_per_s": result.decode_throughput_tokens_per_s,
                                "request_output_throughput_tokens_per_s": result.request_output_throughput_tokens_per_s,
                                "decode_forward_passes_counted": result.decode_forward_passes_counted,
                                "decode_forward_passes_per_s": result.decode_forward_passes_per_s,
                                "request_forward_passes_per_s": result.request_forward_passes_per_s,
                                "evaluation_mode": experiment.evaluation.mode,
                                "token_interval": (
                                    experiment.evaluation.token_interval
                                    if experiment.evaluation.mode == EVALUATION_MODE_TOKEN_INTERVAL
                                    else ""
                                ),
                                "token_count_mode": (
                                    "stream_chunks"
                                    if experiment.evaluation.mode == EVALUATION_MODE_TOKEN_INTERVAL
                                    else (
                                        result.output_token_count_mode
                                        if experiment.evaluation.mode == EVALUATION_MODE_THROUGHPUT
                                        else ""
                                    )
                                ),
                                "token_event_count": result.token_event_count,
                                "model": experiment.endpoint.model,
                                "model_size_b": (
                                    experiment.model_size_b
                                    if experiment.model_size_b is not None
                                    else ""
                                ),
                                "action_block": result.action_block.raw_block if result.action_block else "",
                                "generated_text": result.streamed_text,
                            }
                        )
                        if cache_flush_error is not None:
                            raise cache_flush_error

        if action_tasks:
            await asyncio.gather(*action_tasks)
        if live_plotter is not None:
            live_plotter.finalize()
        return str(artifact_writer.run_dir)
    finally:
        artifact_writer.close()
