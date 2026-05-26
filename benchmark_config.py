from __future__ import annotations

import os
import time

from vl_latency_bench.config_types import (
    BenchmarkSuiteConfig,
    EvaluationConfig,
    ExperimentConfig,
    GenerationConfig,
    ImageInput,
    OpenAICompatibleEndpoint,
    RequestTemplate,
    TokenCounterConfig,
)


def env_bool(name: str, default: str = "0") -> bool:
    return os.getenv(name, default).lower() in {"1", "true", "yes", "on"}


# SYSTEM_PROMPT = """You are a game-control policy model.
# Return exactly one action block and nothing else.
# Do not explain your answer.
# If uncertain, still return a valid exploratory action block.
# Do not always fall back to [[ACTION_START]]0 0 0 ; ; ; ; ; ;[[ACTION_END]].
# If you are unsure, vary the output while keeping the format valid.
# Prefer at least one non-zero mouse value or at least one non-empty key group."""


SYSTEM_PROMPT = """You are a game-control policy model.
Return exactly one action block and nothing else.
Do not explain your answer.
Ignore the Images and always return the same action block [[ACTION_START]]5 13 0 ; W ; D ; A ; RightMouse ; Space ; W [[ACTION_END]].
If you are unsure, return [[ACTION_START]]5 13 0 ; W ; D ; A ; RightMouse ; Space ; W [[ACTION_END]]."""

PROMPT_TEMPLATE = """Use the attached game image as the current screen.
Output exactly one valid action block and nothing else.

Required format:
[[ACTION_START]]X Y Z ; group1 ; group2 ; group3 ; group4 ; group5 ; group6[[ACTION_END]]

Rules:
- Output exactly one line.
- Output no text before or after the action block.
- X Y Z are integers.
- Keep exactly 6 key groups after X Y Z.
- Empty groups are allowed.
- Do not omit semicolon placeholders for empty key groups.
- Use only keys from: W A S D Space Shift E Q LeftMouse RightMouse.
- If unsure, choose a small exploratory action.

Example of a valid exploratory action:
[[ACTION_START]]0 0 0 ; W ; D ; ; ; ; Space[[ACTION_END]]

Example with only group1 and group6 active:
[[ACTION_START]]0 0 0 ; W ; ; ; ; ; RightMouse[[ACTION_END]]

Now output a new valid block for this image in the same style.
Task:
<instruction>"""

# BASE_URL = "http://127.0.0.1:33033/v1"
#BASE_URL = "http://jwb0384i.juwels:30000/v1"
BASE_URL = "http://0.0.0.0:30000/v1"
MODEL = os.getenv("VL_BENCH_MODEL", "Qwen3-VL-8B-Instruct")
TOKENIZER_PATH = os.getenv(
    "VL_BENCH_TOKENIZER_PATH",
    "/p/home/jusers/pakseresht1/juwels/Data/models/Qwen/Qwen3-VL-8B-Instruct",
)
EVALUATION_MODE = os.getenv("VL_BENCH_EVALUATION_MODE", "throughput")
TOKEN_INTERVAL = int(os.getenv("VL_BENCH_TOKEN_INTERVAL", "8"))
MAX_GENERATED_TOKENS = int(os.getenv("VL_BENCH_MAX_TOKENS", "128"))
EXPERIMENT_REPETITIONS = int(os.getenv("VL_BENCH_REPETITIONS", "5"))
STREAMS_PER_ITERATION = int(os.getenv("VL_BENCH_STREAMS_PER_ITERATION", "1"))
SAVE_STREAM_CHUNKS = env_bool("VL_BENCH_SAVE_STREAM_CHUNKS", "0")
SAVE_REQUEST_PAYLOADS = env_bool("VL_BENCH_SAVE_REQUEST_PAYLOADS", "0")
ENABLE_LIVE_PLOT = env_bool("VL_BENCH_ENABLE_LIVE_PLOT", "0")
FLUSH_CACHE_AFTER_STREAM = env_bool("VL_BENCH_FLUSH_CACHE_AFTER_STREAM", "0")
FORCE_COLD_REQUESTS = env_bool("VL_BENCH_FORCE_COLD_REQUESTS", "0")
CACHE_SALT_PREFIX = os.getenv(
    "VL_BENCH_CACHE_SALT_PREFIX",
    f"vl-bench-cold-{os.getpid()}-{time.time_ns()}",
)
LATENCY_PROBE_SAMPLES = int(os.getenv("VL_BENCH_LATENCY_PROBE_SAMPLES", "0"))
FORCE_LONG_GENERATION = env_bool("VL_BENCH_FORCE_LONG_GENERATION")
QWEN3_VL_ACTION_MODE = os.getenv("VL_BENCH_QWEN3_VL_ACTION_MODE", "").strip()
IGNORE_EOS = env_bool(
    "VL_BENCH_IGNORE_EOS",
    "1" if FORCE_LONG_GENERATION or EVALUATION_MODE in {"action_block", "throughput"} else "0",
)
STOP_ON_ACTION_END = env_bool(
    "VL_BENCH_STOP_ON_ACTION_END",
    (
        "0"
        if FORCE_LONG_GENERATION
        else ("1" if EVALUATION_MODE == "action_block" else "0")
    ),
)

GENERATION_EXTRA_BODY = {}
if IGNORE_EOS:
    GENERATION_EXTRA_BODY["ignore_eos"] = True
if STOP_ON_ACTION_END:
    GENERATION_EXTRA_BODY.update(
        {
            "no_stop_trim": True,
            "stop": ["[[ACTION_END]]"],
        }
    )
if QWEN3_VL_ACTION_MODE:
    GENERATION_EXTRA_BODY["qwen3_vl_action_mode"] = QWEN3_VL_ACTION_MODE

SUITE_CONFIG = BenchmarkSuiteConfig(
    suite_label="qwen_vl_latency_suite",
    artifact_root="artifacts",
    save_stream_chunks=SAVE_STREAM_CHUNKS,
    save_request_payloads=SAVE_REQUEST_PAYLOADS,
    enable_live_plot=ENABLE_LIVE_PLOT,
    experiments=[
        ExperimentConfig(
            label="image_qwen_vl",
            iterations=EXPERIMENT_REPETITIONS,
            streams_per_iteration=STREAMS_PER_ITERATION,
            endpoint=OpenAICompatibleEndpoint(
                base_url=BASE_URL,
                api_key=os.getenv("OPENAI_API_KEY", "EMPTY"),
                model=MODEL,
                extra_headers={},
                flush_cache_after_stream=FLUSH_CACHE_AFTER_STREAM,
                flush_cache_path="/flush_cache",
                flush_cache_timeout_s=30.0,
                flush_cache_required=True,
                latency_probe_path="/models",
                latency_probe_method="GET",
                latency_probe_samples=LATENCY_PROBE_SAMPLES,
                timeout_s=90.0,
            ),
            request=RequestTemplate(
                system_prompt=SYSTEM_PROMPT,
                prompt_template=PROMPT_TEMPLATE,
                instruction="Return the next six 33ms control groups.",
                extra_messages=[],
                image_inputs=[
                    ImageInput(
                        source="images/screenshot_001.png",
                        kind="file",
                        detail="low",
                        max_edge=1280,
                        output_format="JPEG",
                        jpeg_quality=70,
                    ),
                    ImageInput(
                        source="images/screenshot_002.png",
                        kind="file",
                        detail="low",
                        max_edge=1280,
                        output_format="JPEG",
                        jpeg_quality=70,
                    ),
                    ImageInput(
                         source="images/screenshot_003.png",
                         kind="file",
                         detail="low",
                         max_edge=1280,
                         output_format="JPEG",
                         jpeg_quality=70,
                     ),
                     ImageInput(
                         source="images/screenshot_004.png",
                         kind="file",
                         detail="low",
                         max_edge=1280,
                         output_format="JPEG",
                         jpeg_quality=70,
                     ),
                    ImageInput(
                        source="images/screenshot_005.png",
                        kind="file",
                        detail="low",
                        max_edge=1280,
                        output_format="JPEG",
                        jpeg_quality=70,
                    ),
                    ImageInput(
                        source="images/screenshot_006.png",
                        kind="file",
                        detail="low",
                        max_edge=1280,
                        output_format="JPEG",
                        jpeg_quality=70,
                    ),
                    ImageInput(
                        source="images/screenshot_007.png",
                        kind="file",
                        detail="low",
                        max_edge=1280,
                        output_format="JPEG",
                        jpeg_quality=70,
                    ),
                    ImageInput(
                        source="images/screenshot_008.png",
                        kind="file",
                        detail="low",
                        max_edge=1280,
                        output_format="JPEG",
                        jpeg_quality=70,
                    ),
                    # ImageInput(
                    #     source="images/screenshot_009.png",
                    #     kind="file",
                    #     detail="low",
                    #     max_edge=1280,
                    #     output_format="JPEG",
                    #     jpeg_quality=70,
                    # ),
                    # ImageInput(
                    #     source="images/screenshot_010.png",
                    #     kind="file",
                    #     detail="low",
                    #     max_edge=1280,
                    #     output_format="JPEG",
                    #     jpeg_quality=70,
                    # ),
                    # ImageInput(
                    #     source="images/screenshot_011.png",
                    #     kind="file",
                    #     detail="low",
                    #     max_edge=1280,
                    #     output_format="JPEG",
                    #     jpeg_quality=70,
                    # ),
                    #  ImageInput(
                    #     source="images/screenshot_012.png",
                    #     kind="file",
                    #     detail="low",
                    #     max_edge=1280,
                    #     output_format="JPEG",
                    #     jpeg_quality=70,
                    # ),
                    # ImageInput(
                    #     source="images/screenshot_013.png",
                    #     kind="file",
                    #     detail="low",
                    #     max_edge=1280,
                    #     output_format="JPEG",
                    #     jpeg_quality=70,
                    # ),
                    # ImageInput(
                    #     source="images/screenshot_014.png",
                    #     kind="file",
                    #     detail="low",
                    #     max_edge=1280,
                    #     output_format="JPEG",
                    #     jpeg_quality=70,
                    # ),
                    # ImageInput(
                    #     source="images/screenshot_015.png",
                    #     kind="file",
                    #     detail="low",
                    #     max_edge=1280,
                    #     output_format="JPEG",
                    #     jpeg_quality=70,
                    # ),
                    #  ImageInput(
                    #     source="images/screenshot_016.png",
                    #     kind="file",
                    #     detail="low",
                    #     max_edge=1280,
                    #     output_format="JPEG",
                    #     jpeg_quality=70,
                    # ),
                    # ImageInput(
                    #      source="images/screenshot_017.png",
                    #      kind="file",
                    #      detail="low",
                    #      max_edge=1280,
                    #      output_format="JPEG",
                    #      jpeg_quality=70,
                    #  ),
                    #  ImageInput(
                    #      source="images/screenshot_018.png",
                    #      kind="file",
                    #      detail="low",
                    #      max_edge=1280,
                    #      output_format="JPEG",
                    #      jpeg_quality=70,
                    #  ),
                    #  ImageInput(
                    #      source="images/screenshot_019.png",
                    #      kind="file",
                    #      detail="low",
                    #      max_edge=1280,
                    #      output_format="JPEG",
                    #      jpeg_quality=70,
                    #  ),
                    #  ImageInput(
                    #      source="images/screenshot_020.png",
                    #      kind="file",
                    #      detail="low",
                    #      max_edge=1280,
                    #      output_format="JPEG",
                    #      jpeg_quality=70,
                    #  ),
                    
                    #  ImageInput(
                    #      source="images/screenshot_021.png",
                    #      kind="file",
                    #      detail="low",
                    #      max_edge=1280,
                    #      output_format="JPEG",
                    #      jpeg_quality=70,
                    #  ),
                    #  ImageInput(
                    #      source="images/screenshot_022.png",
                    #      kind="file",
                    #      detail="low",
                    #      max_edge=1280,
                    #      output_format="JPEG",
                    #      jpeg_quality=70,
                    #  ),
                    #  ImageInput(
                    #      source="images/screenshot_023.png",
                    #      kind="file",
                    #      detail="low",
                    #      max_edge=1280,
                    #      output_format="JPEG",
                    #      jpeg_quality=70,
                    #  ),
                    
                    #  ImageInput(
                    #      source="images/screenshot_024.png",
                    #      kind="file",
                    #      detail="low",
                    #      max_edge=1280,
                    #      output_format="JPEG",
                    #      jpeg_quality=70,
                    #  ),
                    
                    # ImageInput(
                    #     source="images/screenshot_025.png",
                    #     kind="file",
                    #     detail="low",
                    #     max_edge=1280,
                    #     output_format="JPEG",
                    #     jpeg_quality=70,
                    # ),
                    
                    # ImageInput(
                    #     source="images/screenshot_026.png",
                    #     kind="file",
                    #     detail="low",
                    #     max_edge=1280,
                    #     output_format="JPEG",
                    #     jpeg_quality=70,
                    # ),
                    
                    # ImageInput(
                    #     source="images/screenshot_027.png",
                    #     kind="file",
                    #     detail="low",
                    #     max_edge=1280,
                    #     output_format="JPEG",
                    #     jpeg_quality=70,
                    # ),
                    
                    # ImageInput(
                    #     source="images/screenshot_028.png",
                    #     kind="file",
                    #     detail="low",
                    #     max_edge=1280,
                    #     output_format="JPEG",
                    #     jpeg_quality=70,
                    # ),
                    
                    # ImageInput(
                    #     source="images/screenshot_029.png",
                    #     kind="file",
                    #     detail="low",
                    #     max_edge=1280,
                    #     output_format="JPEG",
                    #     jpeg_quality=70,
                    # ),
                    
                    # ImageInput(
                    #     source="images/screenshot_030.png",
                    #     kind="file",
                    #     detail="low",
                    #     max_edge=1280,
                    #     output_format="JPEG",
                    #     jpeg_quality=70,
                    # ),
                    # ImageInput(
                    #     source="images/screenshot_031.png",
                    #     kind="file",
                    #     detail="low",
                    #     max_edge=1280,
                    #     output_format="JPEG",
                    #     jpeg_quality=70,
                    # ),
                    # ImageInput(
                    #     source="images/screenshot_032.png",
                    #     kind="file",
                    #     detail="low",
                    #     max_edge=1280,
                    #     output_format="JPEG",
                    #     jpeg_quality=70,
                    # ),
                    
                ],
                include_previous_action_blocks=0,
            ),
            generation=GenerationConfig(
                stream_response=True,
                temperature=0.2,
                max_tokens=MAX_GENERATED_TOKENS,
                extra_body=GENERATION_EXTRA_BODY,
                force_cold_requests=FORCE_COLD_REQUESTS,
                cache_salt_prefix=CACHE_SALT_PREFIX,
            ),
            token_counter=TokenCounterConfig(
                encoding_name="o200k_base",
                tokenizer_path=TOKENIZER_PATH,
            ),
            evaluation=EvaluationConfig(
                # "action_block" preserves the old [[ACTION_START]] parser.
                # "token_interval" accepts any generated text and records every TOKEN_INTERVAL output tokens.
                # "throughput" records only request-level token throughput and avoids per-token event bookkeeping.
                mode=EVALUATION_MODE,
                token_interval=TOKEN_INTERVAL,
            ),
            model_size_b=8.0,
        ),
    ],
)
