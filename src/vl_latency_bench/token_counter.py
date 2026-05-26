from __future__ import annotations

import base64
import binascii
import io
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import tiktoken
from PIL import Image

from vl_latency_bench.config_types import TokenCounterConfig


@dataclass(slots=True)
class TokenEstimate:
    estimated_tokens: int
    text_tokens: int
    image_tokens: int
    text_characters: int
    image_count: int
    mode: str


@dataclass(slots=True)
class TextTokenCount:
    count: int
    mode: str


_TOKENIZER_CACHE: dict[str, Any] = {}


def _tokenizer_file_from_path(tokenizer_path: str) -> Path:
    path = Path(tokenizer_path)
    if path.is_dir():
        return path / "tokenizer.json"
    return path


def _count_with_tokenizers(text: str, tokenizer_path: str) -> TextTokenCount | None:
    tokenizer_file = _tokenizer_file_from_path(tokenizer_path)
    if not tokenizer_file.exists():
        return None

    cache_key = str(tokenizer_file.resolve())
    tokenizer = _TOKENIZER_CACHE.get(cache_key)
    if tokenizer is None:
        try:
            from tokenizers import Tokenizer
        except Exception:
            return None
        tokenizer = Tokenizer.from_file(cache_key)
        _TOKENIZER_CACHE[cache_key] = tokenizer

    return TextTokenCount(
        count=len(tokenizer.encode(text, add_special_tokens=False).ids),
        mode=f"tokenizers:{cache_key}",
    )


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


def _estimate_image_tokens_from_url(image_url: str) -> int:
    if not image_url.startswith("data:"):
        return 0

    _, _, encoded = image_url.partition(",")
    if not encoded:
        return 0

    try:
        image_bytes = base64.b64decode(encoded)
    except (binascii.Error, ValueError):
        return 0

    with Image.open(io.BytesIO(image_bytes)) as image:
        width, height = image.size
    return math.ceil((width * height) / (32 * 32) + 2)


def _estimate_content_image_tokens(content: Any) -> tuple[int, int]:
    if not isinstance(content, list):
        return 0, 0

    image_count = 0
    image_tokens = 0
    for part in content:
        if part.get("type") != "image_url":
            continue
        image_count += 1
        image_payload = part.get("image_url", {})
        if isinstance(image_payload, dict):
            image_tokens += _estimate_image_tokens_from_url(image_payload.get("url", ""))
    return image_count, image_tokens


def estimate_payload_tokens(
    payload: dict[str, Any],
    config: TokenCounterConfig,
) -> TokenEstimate:
    text_segments: list[str] = []
    image_count = 0
    image_tokens = 0
    for message in payload.get("messages", []):
        role = message.get("role", "unknown")
        content_text, content_image_count = _flatten_message_text(message.get("content"))
        message_image_count, message_image_tokens = _estimate_content_image_tokens(message.get("content"))
        text_segments.append(f"{role}: {content_text}")
        image_count += max(content_image_count, message_image_count)
        image_tokens += message_image_tokens

    serialized_text = "\n".join(text_segments)
    text_characters = len(serialized_text)

    text_count = count_text_tokens(serialized_text, config)
    text_tokens = text_count.count
    mode = f"{text_count.mode}+image_area"

    estimated_tokens = text_tokens + image_tokens

    return TokenEstimate(
        estimated_tokens=estimated_tokens,
        text_tokens=text_tokens,
        image_tokens=image_tokens,
        text_characters=text_characters,
        image_count=image_count,
        mode=mode,
    )


def count_text_tokens(text: str, config: TokenCounterConfig) -> TextTokenCount:
    if not text:
        return TextTokenCount(count=0, mode="empty")

    if config.tokenizer_path:
        tokenizers_count = _count_with_tokenizers(text, config.tokenizer_path)
        if tokenizers_count is not None:
            return tokenizers_count

    try:
        encoding = tiktoken.get_encoding(config.encoding_name)
        return TextTokenCount(
            count=len(encoding.encode(text)),
            mode=f"tiktoken:{config.encoding_name}",
        )
    except Exception:
        return TextTokenCount(
            count=max(1, math.ceil(len(text) / config.fallback_chars_per_token)),
            mode="fallback:characters",
        )


def estimate_text_tokens(text: str, config: TokenCounterConfig) -> int:
    return count_text_tokens(text, config).count
