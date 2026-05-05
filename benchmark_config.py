from __future__ import annotations

import os

from vl_latency_bench.config_types import (
    BenchmarkSuiteConfig,
    ExperimentConfig,
    GenerationConfig,
    ImageInput,
    OpenAICompatibleEndpoint,
    RequestTemplate,
    TokenCounterConfig,
)


SYSTEM_PROMPT = """You are a game-control policy model.
Return exactly one action block and nothing else.
Do not explain your answer.
If uncertain, still return a valid exploratory action block.
Do not always fall back to <|action_start|>0 0 0 ; ; ; ; ; ;<|action_end|>.
If you are unsure, vary the output while keeping the format valid.
Prefer at least one non-zero mouse value or at least one non-empty key group."""

PROMPT_TEMPLATE = """Use the attached game image as the current screen.
Output exactly one valid action block and nothing else.

Required format:
<|action_start|>X Y Z ; group1 ; group2 ; group3 ; group4 ; group5 ; group6<|action_end|>

Rules:
- Output exactly one line.
- Output no text before or after the action block.
- X Y Z are integers.
- Keep exactly 6 key groups after X Y Z.
- Empty groups are allowed.
- Use only keys from: W A S D Space Shift E Q LeftMouse RightMouse.
- If unsure, choose a small exploratory action.

Example of a valid exploratory action:
<|action_start|>0 0 0 ; W ; D ; ; ; ; Space<|action_end|>

Now output a new valid block for this image in the same style.
Task:
<instruction>"""

BASE_URL = "http://127.0.0.1:33033/v1"
MODEL="Qwen3-VL-32B-Instruct"

SUITE_CONFIG = BenchmarkSuiteConfig(
    suite_label="qwen_vl_latency_suite",
    artifact_root="artifacts",
    save_stream_chunks=True,
    save_request_payloads=True,
    experiments=[
        ExperimentConfig(
            label="image_qwen_vl",
            iterations=3,
            streams_per_iteration=5,
            endpoint=OpenAICompatibleEndpoint(
                base_url=BASE_URL,
                api_key=os.getenv("OPENAI_API_KEY", "EMPTY"),
                model=MODEL,
                extra_headers={},
                latency_probe_path="/models",
                latency_probe_method="GET",
                latency_probe_samples=3,
                timeout_s=90.0,
            ),
            request=RequestTemplate(
                system_prompt=SYSTEM_PROMPT,
                prompt_template=PROMPT_TEMPLATE,
                instruction="Return the next six 33ms control groups.",
                extra_messages=[],
                image_inputs=[
                    ImageInput(
                        source="images /image.png",
                        kind="file",
                        detail="low",
                        max_edge=384,
                        output_format="JPEG",
                        jpeg_quality=70,
                    ),
                ],
                include_previous_action_blocks=0,
            ),
            generation=GenerationConfig(
                stream_response=True,
                temperature=0.0,
                max_tokens=64,
                extra_body={},
            ),
            token_counter=TokenCounterConfig(
                encoding_name="o200k_base",
            ),
        ),
    ],
)
