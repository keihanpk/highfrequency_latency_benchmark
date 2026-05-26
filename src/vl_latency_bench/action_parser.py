from __future__ import annotations

from dataclasses import dataclass


PRIMARY_ACTION_START_MARKER = "[[ACTION_START]]"
PRIMARY_ACTION_END_MARKER = "[[ACTION_END]]"
LEGACY_ACTION_START_MARKER = "<|action_start|>"
LEGACY_ACTION_END_MARKER = "<|action_end|>"
ACTION_MARKER_PAIRS = [
    (PRIMARY_ACTION_START_MARKER, PRIMARY_ACTION_END_MARKER),
    (LEGACY_ACTION_START_MARKER, LEGACY_ACTION_END_MARKER),
]
EXPECTED_KEY_SECTION_COUNT = 6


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
    for start_marker, end_marker in ACTION_MARKER_PAIRS:
        start_index = text.find(start_marker)
        if start_index == -1:
            continue
        end_index = text.find(end_marker, start_index + len(start_marker))
        if end_index == -1:
            continue
        end_index += len(end_marker)
        return text[start_index:end_index]
    return None


def _normalize_key_sections(key_sections: list[str]) -> list[str]:
    key_sections = [section.strip() for section in key_sections]
    if len(key_sections) == EXPECTED_KEY_SECTION_COUNT:
        return key_sections

    if len(key_sections) == EXPECTED_KEY_SECTION_COUNT - 1:
        if key_sections and key_sections[-1] and any(not section for section in key_sections[:-1]):
            return key_sections[:-1] + [""] + [key_sections[-1]]
        return key_sections + [""]

    raise ValueError(
        "Expected one mouse section and six key sections inside the action block."
    )


def _format_inner_action_block(mouse_tokens: list[str], key_sections: list[str]) -> str:
    inner = " ".join(mouse_tokens)
    for key_section in key_sections:
        inner += " ;"
        if key_section:
            inner += f" {key_section}"
    return inner


def parse_action_block(text: str) -> ActionBlock:
    block = extract_action_block(text)
    if block is None:
        raise ValueError("No action block found in streamed text.")

    inner = block
    block_markers = ACTION_MARKER_PAIRS[0]
    for start_marker, end_marker in ACTION_MARKER_PAIRS:
        if block.startswith(start_marker) and block.endswith(end_marker):
            block_markers = (start_marker, end_marker)
            inner = block[len(start_marker) : -len(end_marker)].strip()
            break
    parts = [part.strip() for part in inner.split(";")]
    if len(parts) < 2:
        raise ValueError(
            "Expected one mouse section and six key sections inside the action block."
        )

    mouse_tokens = parts[0].split()
    if len(mouse_tokens) != 3:
        raise ValueError("Mouse section must contain exactly three integers: X Y Z.")

    mouse_x, mouse_y, scroll = (int(token) for token in mouse_tokens)
    key_sections = _normalize_key_sections(parts[1:])
    steps: list[ActionStep] = []
    for step_offset, raw_keys in enumerate(key_sections):
        keys = raw_keys.split() if raw_keys else []
        label = " ".join(keys) if keys else "(no keys)"
        steps.append(ActionStep(step_index=step_offset, keys=keys, label=label))

    start_marker, end_marker = block_markers
    normalized_block = (
        f"{start_marker}"
        f"{_format_inner_action_block(mouse_tokens, key_sections)}"
        f"{end_marker}"
    )
    return ActionBlock(
        raw_block=normalized_block,
        mouse_x=mouse_x,
        mouse_y=mouse_y,
        scroll=scroll,
        steps=steps,
    )


def parse_action_progress(text: str) -> ActionProgress | None:
    selected_markers: tuple[str, str] | None = None
    start_index = -1
    for start_marker, end_marker in ACTION_MARKER_PAIRS:
        start_index = text.find(start_marker)
        if start_index != -1:
            selected_markers = (start_marker, end_marker)
            break
    if selected_markers is None:
        return None

    start_marker, end_marker = selected_markers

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
        if is_complete:
            try:
                completed_group_parts = _normalize_key_sections(parts[1:])
            except ValueError:
                completed_group_parts = [part.strip() for part in parts[1:]]
        else:
            completed_group_parts = [part.strip() for part in parts[1:-1]]
        for step_index, raw_keys in enumerate(completed_group_parts[:6]):
            keys = raw_keys.split() if raw_keys else []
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
