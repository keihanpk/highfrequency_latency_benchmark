from __future__ import annotations

import base64
import io
import mimetypes
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image

EVALUATION_MODE_ACTION_BLOCK = "action_block"
EVALUATION_MODE_TOKEN_INTERVAL = "token_interval"
EVALUATION_MODE_THROUGHPUT = "throughput"
EVALUATION_MODES = {
    EVALUATION_MODE_ACTION_BLOCK,
    EVALUATION_MODE_TOKEN_INTERVAL,
    EVALUATION_MODE_THROUGHPUT,
}


@dataclass(slots=True)
class ImageInput:
    source: str
    kind: str = "file"
    detail: str = "auto"
    mime_type: str | None = None
    max_edge: int | None = None
    output_format: str | None = None
    jpeg_quality: int = 85

    def _encode_file_image(self, path: Path) -> tuple[str, str]:
        if self.max_edge is None and self.output_format is None and self.mime_type is None:
            mime_type = mimetypes.guess_type(path.name)[0] or "image/png"
            encoded = base64.b64encode(path.read_bytes()).decode("ascii")
            return mime_type, encoded

        with Image.open(path) as image:
            image = image.convert("RGB")
            if self.max_edge is not None:
                image.thumbnail((self.max_edge, self.max_edge))

            output_format = (self.output_format or "JPEG").upper()
            mime_type = self.mime_type or {
                "JPEG": "image/jpeg",
                "JPG": "image/jpeg",
                "PNG": "image/png",
                "WEBP": "image/webp",
            }.get(output_format, "image/jpeg")

            buffer = io.BytesIO()
            save_kwargs: dict[str, Any] = {}
            if output_format in {"JPEG", "JPG", "WEBP"}:
                save_kwargs["quality"] = self.jpeg_quality
            image.save(buffer, format=output_format, **save_kwargs)
            encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
            return mime_type, encoded

    def to_openai_part(self) -> dict[str, Any]:
        if self.kind == "url":
            return {
                "type": "image_url",
                "image_url": {
                    "url": self.source,
                    "detail": self.detail,
                },
            }

        path = Path(self.source)
        mime_type, encoded = self._encode_file_image(path)
        return {
            "type": "image_url",
            "image_url": {
                "url": f"data:{mime_type};base64,{encoded}",
                "detail": self.detail,
            },
        }


@dataclass(slots=True)
class RequestTemplate:
    prompt_template: str
    instruction: str
    system_prompt: str | None = None
    extra_messages: list[dict[str, Any]] = field(default_factory=list)
    image_inputs: list[ImageInput] = field(default_factory=list)
    include_previous_action_blocks: int = 0

    def build_messages(self, previous_action_blocks: list[str]) -> list[dict[str, Any]]:
        messages: list[dict[str, Any]] = []
        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})

        rendered_prompt = self.prompt_template.replace("<instruction>", self.instruction)
        user_parts: list[dict[str, Any]] = [{"type": "text", "text": rendered_prompt}]
        user_parts.extend(image_input.to_openai_part() for image_input in self.image_inputs)
        messages.append({"role": "user", "content": user_parts})

        if self.include_previous_action_blocks > 0 and previous_action_blocks:
            selected = previous_action_blocks[-self.include_previous_action_blocks :]
            previous_text = "\n".join(
                f"{index + 1}. {action_block}" for index, action_block in enumerate(selected)
            )
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "Previous action outputs for continuity:\n"
                        f"{previous_text}"
                    ),
                }
            )

        messages.extend(self.extra_messages)
        return messages


@dataclass(slots=True)
class OpenAICompatibleEndpoint:
    base_url: str
    api_key: str
    model: str
    chat_completions_path: str = "/chat/completions"
    flush_cache_after_stream: bool = False
    flush_cache_path: str = "/flush_cache"
    flush_cache_timeout_s: float = 30.0
    flush_cache_required: bool = True
    latency_probe_path: str = "/models"
    latency_probe_method: str = "GET"
    latency_probe_samples: int = 3
    timeout_s: float = 60.0
    verify_ssl: bool = True
    extra_headers: dict[str, str] = field(default_factory=dict)


@dataclass(slots=True)
class GenerationConfig:
    stream_response: bool = True
    temperature: float = 0.0
    max_tokens: int = 192
    top_p: float | None = None
    extra_body: dict[str, Any] = field(default_factory=dict)
    force_cold_requests: bool = False
    cache_salt_prefix: str = "vl-bench-cold"

    def cache_salt_for_request(self, request_sequence: int | None) -> str | None:
        if not self.force_cold_requests:
            return None
        if request_sequence is None:
            raise ValueError("request_sequence is required when force_cold_requests=True.")
        return f"{self.cache_salt_prefix}-request-{request_sequence}"


@dataclass(slots=True)
class TokenCounterConfig:
    encoding_name: str = "o200k_base"
    fallback_chars_per_token: float = 4.0
    tokenizer_path: str | None = None


@dataclass(slots=True)
class EvaluationConfig:
    mode: str = EVALUATION_MODE_ACTION_BLOCK
    token_interval: int = 8

    def __post_init__(self) -> None:
        if self.mode not in EVALUATION_MODES:
            allowed_modes = ", ".join(sorted(EVALUATION_MODES))
            raise ValueError(f"Unsupported evaluation mode {self.mode!r}. Expected one of: {allowed_modes}.")
        if self.token_interval < 1:
            raise ValueError("token_interval must be at least 1.")


@dataclass(slots=True)
class ExperimentConfig:
    label: str
    iterations: int
    streams_per_iteration: int
    endpoint: OpenAICompatibleEndpoint
    request: RequestTemplate
    generation: GenerationConfig = field(default_factory=GenerationConfig)
    token_counter: TokenCounterConfig = field(default_factory=TokenCounterConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    action_step_interval_ms: int = 33
    model_size_b: float | None = None

    def build_payload(
        self,
        previous_action_blocks: list[str],
        request_sequence: int | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.endpoint.model,
            "messages": self.request.build_messages(previous_action_blocks),
            "stream": self.generation.stream_response,
            "temperature": self.generation.temperature,
            "max_tokens": self.generation.max_tokens,
        }
        if self.generation.top_p is not None:
            payload["top_p"] = self.generation.top_p
        payload.update(self.generation.extra_body)
        cache_salt = self.generation.cache_salt_for_request(request_sequence)
        if cache_salt is not None:
            payload["cache_salt"] = cache_salt
        return payload


@dataclass(slots=True)
class BenchmarkSuiteConfig:
    suite_label: str
    artifact_root: str = "artifacts"
    save_stream_chunks: bool = True
    save_request_payloads: bool = True
    enable_live_plot: bool = False
    experiments: list[ExperimentConfig] = field(default_factory=list)

    def to_json(self) -> dict[str, Any]:
        return asdict(self)
