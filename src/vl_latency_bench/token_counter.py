from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any

import tiktoken

from vl_latency_bench.config_types import TokenCounterConfig


@dataclass(slots=True)
class TokenEstimate:
    estimated_tokens: int
    text_characters: int
    image_count: int
    mode: str


def _flatten_message_text(content: Any) -> tuple[str, int]:
    if isinstance(content, str):
        return content, 0

    if isinstance(content, list):
        text_parts: list[str] = []
        image_count = 0
        for part in content:
            if part.get("type") == "text":
                text_parts.append(part.get("text", ""))
            elif part.get("type") == "image_url":
                image_count += 1
        return "\n".join(text_parts), image_count

    return json.dumps(content, ensure_ascii=False), 0


def estimate_payload_tokens(
    payload: dict[str, Any],
    config: TokenCounterConfig,
) -> TokenEstimate:
    text_segments: list[str] = []
    image_count = 0
    for message in payload.get("messages", []):
        role = message.get("role", "unknown")
        content_text, content_image_count = _flatten_message_text(message.get("content"))
        text_segments.append(f"{role}: {content_text}")
        image_count += content_image_count

    serialized_text = "\n".join(text_segments)
    text_characters = len(serialized_text)

    try:
        encoding = tiktoken.get_encoding(config.encoding_name)
        estimated_tokens = len(encoding.encode(serialized_text))
        mode = f"tiktoken:{config.encoding_name}"
    except Exception:
        estimated_tokens = max(1, math.ceil(text_characters / config.fallback_chars_per_token))
        mode = "fallback:characters"

    return TokenEstimate(
        estimated_tokens=estimated_tokens,
        text_characters=text_characters,
        image_count=image_count,
        mode=mode,
    )


def estimate_text_tokens(text: str, config: TokenCounterConfig) -> int:
    try:
        encoding = tiktoken.get_encoding(config.encoding_name)
        return len(encoding.encode(text))
    except Exception:
        return max(1, math.ceil(len(text) / config.fallback_chars_per_token))
