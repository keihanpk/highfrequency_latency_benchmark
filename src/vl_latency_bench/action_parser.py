from __future__ import annotations

import re
from dataclasses import dataclass


ACTION_BLOCK_PATTERN = re.compile(
    r"<\|action_start\|>(.*?)<\|action_end\|>",
    re.DOTALL,
)


@dataclass(slots=True)
class ActionStep:
    step_index: int
    keys: list[str]
    label: str


@dataclass(slots=True)
class ActionBlock:
    raw_block: str
    mouse_x: int
    mouse_y: int
    scroll: int
    steps: list[ActionStep]


@dataclass(slots=True)
class ActionProgress:
    mouse_ready: bool
    mouse_x: int | None
    mouse_y: int | None
    scroll: int | None
    completed_steps: list[ActionStep]
    is_complete: bool


def extract_action_block(text: str) -> str | None:
    match = ACTION_BLOCK_PATTERN.search(text)
    if not match:
        return None
    return match.group(0)


def parse_action_block(text: str) -> ActionBlock:
    block = extract_action_block(text)
    if block is None:
        raise ValueError("No action block found in streamed text.")

    inner = block.replace("<|action_start|>", "", 1).replace("<|action_end|>", "", 1).strip()
    parts = [part.strip() for part in inner.split(";")]
    if len(parts) != 7:
        raise ValueError(
            "Expected one mouse section and six key sections inside the action block."
        )

    mouse_tokens = parts[0].split()
    if len(mouse_tokens) != 3:
        raise ValueError("Mouse section must contain exactly three integers: X Y Z.")

    mouse_x, mouse_y, scroll = (int(token) for token in mouse_tokens)
    steps: list[ActionStep] = []
    for step_offset, raw_keys in enumerate(parts[1:]):
        keys = raw_keys.split() if raw_keys else []
        label = " ".join(keys) if keys else "(no keys)"
        steps.append(ActionStep(step_index=step_offset, keys=keys, label=label))

    return ActionBlock(
        raw_block=block,
        mouse_x=mouse_x,
        mouse_y=mouse_y,
        scroll=scroll,
        steps=steps,
    )


def parse_action_progress(text: str) -> ActionProgress | None:
    start_marker = "<|action_start|>"
    end_marker = "<|action_end|>"
    start_index = text.find(start_marker)
    if start_index == -1:
        return None

    inner = text[start_index + len(start_marker) :]
    is_complete = False
    if end_marker in inner:
        inner = inner.split(end_marker, 1)[0]
        is_complete = True

    parts = inner.split(";")
    mouse_ready = False
    mouse_x: int | None = None
    mouse_y: int | None = None
    scroll: int | None = None
    completed_steps: list[ActionStep] = []

    if len(parts) >= 2:
        mouse_tokens = parts[0].strip().split()
        if len(mouse_tokens) == 3:
            try:
                mouse_x, mouse_y, scroll = (int(token) for token in mouse_tokens)
                mouse_ready = True
            except ValueError:
                mouse_ready = False

    if mouse_ready:
        completed_group_parts = parts[1:] if is_complete else parts[1:-1]
        for step_index, raw_keys in enumerate(completed_group_parts[:6]):
            keys = raw_keys.strip().split() if raw_keys.strip() else []
            completed_steps.append(
                ActionStep(
                    step_index=step_index,
                    keys=keys,
                    label=" ".join(keys) if keys else "(no keys)",
                )
            )

    return ActionProgress(
        mouse_ready=mouse_ready,
        mouse_x=mouse_x,
        mouse_y=mouse_y,
        scroll=scroll,
        completed_steps=completed_steps,
        is_complete=is_complete,
    )
