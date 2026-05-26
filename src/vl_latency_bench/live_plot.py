from __future__ import annotations

from dataclasses import dataclass

import matplotlib.pyplot as plt

from vl_latency_bench.action_parser import ActionBlock


@dataclass(slots=True)
class RequestPoint:
    request_sequence: int
    prompt_tokens: int
    adjusted_latency_ms: float
    ttft_ms: float
    network_rtt_ms: float


class LivePlotter:
    def __init__(self) -> None:
        self.interactive = "agg" not in plt.get_backend().lower()
        if self.interactive:
            plt.ion()
        self.figure, (self.action_ax, self.metrics_ax) = plt.subplots(
            2,
            1,
            figsize=(12, 8),
            constrained_layout=True,
        )
        self.token_ax = self.metrics_ax.twinx()
        self.request_points: list[RequestPoint] = []
        self._style_axes()

    def _style_axes(self) -> None:
        self.action_ax.set_title("Latest Parsed Action Block")
        self.action_ax.set_xlabel("Scheduled Offset (ms)")
        self.action_ax.set_ylabel("Step")
        self.metrics_ax.set_title("Prompt Tokens vs Latency")
        self.metrics_ax.set_xlabel("Request Sequence")
        self.metrics_ax.set_ylabel("Latency (ms)")

    def update_action_block(
        self,
        experiment_label: str,
        iteration_index: int,
        stream_index: int,
        action_block: ActionBlock,
        step_interval_ms: int,
    ) -> None:
        self.action_ax.clear()
        self.action_ax.set_title(
            f"Latest Parsed Action Block: {experiment_label} / iter {iteration_index} / stream {stream_index}"
        )
        self.action_ax.set_xlabel("Scheduled Offset (ms)")
        self.action_ax.set_ylabel("Step")
        self.action_ax.set_xlim(0, step_interval_ms * len(action_block.steps))
        self.action_ax.set_ylim(0.5, len(action_block.steps) + 0.5)
        self.action_ax.set_yticks(range(1, len(action_block.steps) + 1))
        self.action_ax.set_yticklabels([f"Step {step}" for step in range(1, len(action_block.steps) + 1)])
        self.action_ax.grid(True, axis="x", alpha=0.25)

        for step in action_block.steps:
            start_ms = step.step_index * step_interval_ms
            self.action_ax.broken_barh([(start_ms, step_interval_ms)], (step.step_index + 0.6, 0.8))
            self.action_ax.text(
                start_ms + 1,
                step.step_index + 1,
                step.label,
                va="center",
                fontsize=9,
            )

        mouse_label = f"mouse=({action_block.mouse_x}, {action_block.mouse_y}, {action_block.scroll})"
        self.action_ax.text(
            0.99,
            0.02,
            mouse_label,
            transform=self.action_ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=10,
        )
        self._refresh()

    def update_request_metrics(
        self,
        request_sequence: int,
        prompt_tokens: int,
        adjusted_latency_ms: float,
        ttft_ms: float,
        network_rtt_ms: float,
    ) -> None:
        self.request_points.append(
            RequestPoint(
                request_sequence=request_sequence,
                prompt_tokens=prompt_tokens,
                adjusted_latency_ms=adjusted_latency_ms,
                ttft_ms=ttft_ms,
                network_rtt_ms=network_rtt_ms,
            )
        )

        self.metrics_ax.clear()
        self.token_ax.clear()
        self.metrics_ax.set_title("Prompt Tokens vs Latency")
        self.metrics_ax.set_xlabel("Request Sequence")
        self.metrics_ax.set_ylabel("Latency (ms)")
        self.metrics_ax.grid(True, alpha=0.25)

        sequences = [point.request_sequence for point in self.request_points]
        adjusted = [point.adjusted_latency_ms for point in self.request_points]
        ttft = [point.ttft_ms for point in self.request_points]
        network = [point.network_rtt_ms for point in self.request_points]
        prompt_tokens = [point.prompt_tokens for point in self.request_points]

        self.metrics_ax.plot(sequences, adjusted, marker="o", label="Measured latency - RTT")
        self.metrics_ax.plot(sequences, ttft, marker="s", label="TTFT")
        self.metrics_ax.plot(sequences, network, marker="^", label="Network RTT")
        self.metrics_ax.legend(loc="upper left")

        self.token_ax.set_ylabel("Prompt Tokens")
        self.token_ax.plot(sequences, prompt_tokens, color="tab:orange", linestyle="--", marker="x")

        self._refresh()

    def _refresh(self) -> None:
        self.figure.canvas.draw_idle()
        if self.interactive:
            plt.pause(0.001)

    def finalize(self) -> None:
        if self.interactive:
            plt.ioff()
            plt.show(block=False)
