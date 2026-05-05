from __future__ import annotations

import asyncio
import json
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any
from urllib.parse import urljoin

import httpx

from vl_latency_bench.action_parser import ActionBlock, parse_action_block, parse_action_progress
from vl_latency_bench.artifacts import ArtifactWriter, utc_now_iso
from vl_latency_bench.config_types import BenchmarkSuiteConfig, ExperimentConfig
from vl_latency_bench.live_plot import LivePlotter
from vl_latency_bench.token_counter import estimate_payload_tokens, estimate_text_tokens


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class TerminalStreamView:
    def __init__(self, width: int = 140) -> None:
        self.width = width
        self.enabled = sys.stdout.isatty()
        self._last_rendered = ""

    def update(self, text: str) -> None:
        preview = text[-self.width :]
        if self.enabled:
            sys.stdout.write("\r\033[2Kstream> " + preview)
            sys.stdout.flush()
        else:
            if preview != self._last_rendered:
                print(f"stream> {preview}")
        self._last_rendered = preview

    def clear(self, message: str = "waiting for new tokens...") -> None:
        if self.enabled:
            sys.stdout.write("\r\033[2K")
            sys.stdout.flush()
            print(message)
        else:
            print(message)
        self._last_rendered = ""

    def print_notice(self, message: str) -> None:
        if self.enabled:
            sys.stdout.write("\r\033[2K")
            sys.stdout.flush()
        print(message)
        self._last_rendered = ""


@dataclass(slots=True)
class StreamResult:
    action_block: ActionBlock | None
    action_end_perf_ns: int | None
    action_end_wall_utc: str | None
    request_started_perf_ns: int
    request_started_wall_utc: str
    response_header_latency_ms: float
    time_to_first_token_ms: float | None
    time_to_action_end_ms: float | None
    network_rtt_ms: float
    streamed_text: str
    output_tokens_estimated: int
    prompt_tokens_estimated: int
    prompt_tokenizer_mode: str
    prompt_text_characters: int
    prompt_image_count: int
    payload_bytes: int
    status: str
    finish_reason: str | None = None
    failure_reason: str = ""
    realtime_executed: bool = False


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
) -> None:
    artifact_writer.write_action_event(
        {
            "suite_label": suite_label,
            "experiment_label": experiment_label,
            "iteration_index": iteration_index,
            "stream_index": stream_index,
            "request_sequence": request_sequence,
            "step_index": step_index,
            "execution_wall_utc": execution_wall_utc,
            "execution_perf_ns": execution_perf_ns,
            "execution_elapsed_ms": execution_perf_ns / 1_000_000,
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
            "keys": keys,
        }
    )


async def probe_network_rtt(
    client: httpx.AsyncClient,
    experiment: ExperimentConfig,
) -> float:
    endpoint = experiment.endpoint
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
) -> StreamResult:
    payload = experiment.build_payload(previous_action_blocks)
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
    action_end_perf_ns: int | None = None
    action_end_wall_utc: str | None = None
    finish_reason: str | None = None
    streamed_text = ""
    chunk_index = 0
    mouse_emitted = False
    emitted_step_indices: set[int] = set()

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
                    break

                now_perf_ns = time.perf_counter_ns()
                now_wall_utc = _utc_now_iso()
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
                            "wall_utc": now_wall_utc,
                            "perf_ns": now_perf_ns,
                            "raw_data": data,
                        }
                    )
                    continue

                finish_reason = payload_chunk["choices"][0].get("finish_reason") or finish_reason

                delta = payload_chunk["choices"][0].get("delta", {})
                content = delta.get("content", "")
                if isinstance(content, list):
                    content = "".join(
                        item.get("text", "")
                        for item in content
                        if isinstance(item, dict)
                    )
                if not content:
                    continue

                if first_token_perf_ns is None:
                    first_token_perf_ns = now_perf_ns

                chunk_index += 1
                streamed_text += content
                stream_view.update(streamed_text)
                artifact_writer.log_stream_chunk(
                    suite_config.save_stream_chunks,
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

                progress = parse_action_progress(streamed_text)
                if progress and progress.mouse_ready and progress.mouse_x is not None and progress.mouse_y is not None and progress.scroll is not None:
                    if not mouse_emitted:
                        mouse_emitted = True
                        _record_action_event(
                            artifact_writer=artifact_writer,
                            suite_label=suite_config.suite_label,
                            experiment_label=experiment.label,
                            iteration_index=iteration_index,
                            stream_index=stream_index,
                            request_sequence=request_sequence,
                            step_index=-1,
                            execution_perf_ns=now_perf_ns,
                            execution_wall_utc=now_wall_utc,
                            mouse_x=progress.mouse_x,
                            mouse_y=progress.mouse_y,
                            scroll=progress.scroll,
                            keys=[],
                            label="mouse-ready",
                            action_block=streamed_text,
                        )

                    for step in progress.completed_steps:
                        if step.step_index in emitted_step_indices:
                            continue
                        emitted_step_indices.add(step.step_index)
                        _record_action_event(
                            artifact_writer=artifact_writer,
                            suite_label=suite_config.suite_label,
                            experiment_label=experiment.label,
                            iteration_index=iteration_index,
                            stream_index=stream_index,
                            request_sequence=request_sequence,
                            step_index=step.step_index,
                            execution_perf_ns=now_perf_ns,
                            execution_wall_utc=now_wall_utc,
                            mouse_x=progress.mouse_x,
                            mouse_y=progress.mouse_y,
                            scroll=progress.scroll,
                            keys=step.keys,
                            label=step.label,
                            action_block=streamed_text,
                        )

                if "<|action_end|>" in streamed_text:
                    action_end_perf_ns = now_perf_ns
                    action_end_wall_utc = now_wall_utc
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
            action_end_perf_ns = now_perf_ns
            action_end_wall_utc = now_wall_utc
            stream_view.print_notice(f"response> {streamed_text}")
            artifact_writer.log_stream_chunk(
                suite_config.save_stream_chunks,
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

    if first_token_perf_ns is None:
        failure_reason = "The model stream ended before returning any text tokens."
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
            request_started_perf_ns=request_started_perf_ns,
            request_started_wall_utc=request_started_wall_utc,
            response_header_latency_ms=response_header_latency_ms,
            time_to_first_token_ms=None,
            time_to_action_end_ms=None,
            network_rtt_ms=network_rtt_ms,
            streamed_text=streamed_text,
            output_tokens_estimated=0,
            prompt_tokens_estimated=prompt_estimate.estimated_tokens,
            prompt_tokenizer_mode=prompt_estimate.mode,
            prompt_text_characters=prompt_estimate.text_characters,
            prompt_image_count=prompt_estimate.image_count,
            payload_bytes=payload_bytes,
            status="invalid_response",
            finish_reason=finish_reason,
            failure_reason=failure_reason,
        )

    time_to_first_token_ms = (first_token_perf_ns - request_started_perf_ns) / 1_000_000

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
            request_started_perf_ns=request_started_perf_ns,
            request_started_wall_utc=request_started_wall_utc,
            response_header_latency_ms=response_header_latency_ms,
            time_to_first_token_ms=time_to_first_token_ms,
            time_to_action_end_ms=None,
            network_rtt_ms=network_rtt_ms,
            streamed_text=streamed_text,
            output_tokens_estimated=estimate_text_tokens(streamed_text, experiment.token_counter),
            prompt_tokens_estimated=prompt_estimate.estimated_tokens,
            prompt_tokenizer_mode=prompt_estimate.mode,
            prompt_text_characters=prompt_estimate.text_characters,
            prompt_image_count=prompt_estimate.image_count,
            payload_bytes=payload_bytes,
            status="invalid_response",
            finish_reason=finish_reason,
            failure_reason=failure_reason,
        )

    time_to_action_end_ms = (action_end_perf_ns - request_started_perf_ns) / 1_000_000
    output_tokens_estimated = estimate_text_tokens(streamed_text, experiment.token_counter)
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
            request_started_perf_ns=request_started_perf_ns,
            request_started_wall_utc=request_started_wall_utc,
            response_header_latency_ms=response_header_latency_ms,
            time_to_first_token_ms=time_to_first_token_ms,
            time_to_action_end_ms=time_to_action_end_ms,
            network_rtt_ms=network_rtt_ms,
            streamed_text=streamed_text,
            output_tokens_estimated=output_tokens_estimated,
            prompt_tokens_estimated=prompt_estimate.estimated_tokens,
            prompt_tokenizer_mode=prompt_estimate.mode,
            prompt_text_characters=prompt_estimate.text_characters,
            prompt_image_count=prompt_estimate.image_count,
            payload_bytes=payload_bytes,
            status="invalid_response",
            finish_reason=finish_reason,
            failure_reason=failure_reason,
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
            "action_block": action_block.raw_block,
        }
    )

    return StreamResult(
        action_block=action_block,
        action_end_perf_ns=action_end_perf_ns,
        action_end_wall_utc=action_end_wall_utc,
        request_started_perf_ns=request_started_perf_ns,
        request_started_wall_utc=request_started_wall_utc,
        response_header_latency_ms=response_header_latency_ms,
        time_to_first_token_ms=time_to_first_token_ms,
        time_to_action_end_ms=time_to_action_end_ms,
        network_rtt_ms=network_rtt_ms,
        streamed_text=streamed_text,
        output_tokens_estimated=output_tokens_estimated,
        prompt_tokens_estimated=prompt_estimate.estimated_tokens,
        prompt_tokenizer_mode=prompt_estimate.mode,
        prompt_text_characters=prompt_estimate.text_characters,
        prompt_image_count=prompt_estimate.image_count,
        payload_bytes=payload_bytes,
        status="ok",
        finish_reason=finish_reason,
        realtime_executed=experiment.generation.stream_response,
    )


async def execute_action_block(
    suite_config: BenchmarkSuiteConfig,
    experiment: ExperimentConfig,
    artifact_writer: ArtifactWriter,
    live_plotter: LivePlotter,
    stream_view: TerminalStreamView,
    request_sequence: int,
    iteration_index: int,
    stream_index: int,
    action_block: ActionBlock,
    action_end_perf_ns: int,
) -> None:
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
        )


async def run_suite(config: BenchmarkSuiteConfig) -> str:
    artifact_writer = ArtifactWriter(config)
    live_plotter = LivePlotter()
    stream_view = TerminalStreamView()
    request_sequence = 0
    action_tasks: list[asyncio.Task[None]] = []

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
                        )

                        adjusted_action_end_ms = (
                            max(0.0, result.time_to_action_end_ms - result.network_rtt_ms)
                            if result.time_to_action_end_ms is not None
                            else 0.0
                        )
                        live_plotter.update_request_metrics(
                            request_sequence=request_sequence,
                            prompt_tokens=result.prompt_tokens_estimated,
                            adjusted_latency_ms=adjusted_action_end_ms,
                            ttft_ms=result.time_to_first_token_ms or 0.0,
                            network_rtt_ms=result.network_rtt_ms,
                        )

                        if result.status == "ok" and result.action_block is not None and result.action_end_perf_ns is not None:
                            previous_action_blocks.append(result.action_block.raw_block)
                            if not result.realtime_executed:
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
                                        )
                                    )
                                )
                                action_tasks = [task for task in action_tasks if not task.done()]

                        artifact_writer.write_request_metric(
                            {
                                "suite_label": config.suite_label,
                                "experiment_label": experiment.label,
                                "iteration_index": iteration_index,
                                "stream_index": stream_index,
                                "request_sequence": request_sequence,
                                "request_started_wall_utc": result.request_started_wall_utc,
                                "request_started_perf_ns": result.request_started_perf_ns,
                                "network_rtt_ms": result.network_rtt_ms,
                                "response_header_latency_ms": result.response_header_latency_ms,
                                "time_to_first_token_ms": result.time_to_first_token_ms,
                                "time_to_action_end_ms": result.time_to_action_end_ms,
                                "time_to_action_end_minus_network_ms": adjusted_action_end_ms,
                                "status": result.status,
                                "failure_reason": result.failure_reason,
                                "finish_reason": result.finish_reason,
                                "prompt_tokens_estimated": result.prompt_tokens_estimated,
                                "prompt_tokenizer_mode": result.prompt_tokenizer_mode,
                                "prompt_text_characters": result.prompt_text_characters,
                                "prompt_image_count": result.prompt_image_count,
                                "output_tokens_estimated": result.output_tokens_estimated,
                                "payload_bytes": result.payload_bytes,
                                "streamed_characters": len(result.streamed_text),
                                "model": experiment.endpoint.model,
                                "action_block": result.action_block.raw_block if result.action_block else "",
                            }
                        )

        if action_tasks:
            await asyncio.gather(*action_tasks)
        live_plotter.finalize()
        return str(artifact_writer.run_dir)
    finally:
        artifact_writer.close()
