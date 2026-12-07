"""Project native tool actions into the unchanged deterministic eval scorers."""

from __future__ import annotations

import json
import re
from typing import Any

from competition.audio_sft.build_dataset_v3 import add_native_trace
from competition.audio_sft.stream_compiler import (
    CALL_CLOSE,
    CALL_OPEN,
    TOOL_QUOTE,
    normalize_stream_action_for_eval,
)

_NATIVE = re.compile(
    r"call:(delegate|cancel)\{query:" + re.escape(TOOL_QUOTE) + r"([^<\r\n]+)" + re.escape(TOOL_QUOTE) + r"\}"
)
_JSON_FORM = re.compile(r'call:(delegate|cancel)\{query:("(?:[^"\\\r\n]|\\.)+")\}')


def normalize_native_action(raw: str) -> str:
    """Map complete native calls; malformed or legacy-only tool predictions stay invalid."""
    text = raw.strip()
    wrapped = text.startswith(CALL_OPEN) and text.endswith(CALL_CLOSE)
    match = _NATIVE.fullmatch(text.removeprefix(CALL_OPEN).removesuffix(CALL_CLOSE)) if wrapped else None
    json_form = _JSON_FORM.fullmatch(text) if not wrapped else None
    if match or json_form:
        kind, query = (match or json_form).groups()
        if json_form:
            try:
                query = json.loads(query)
            except json.JSONDecodeError:
                return ""
        if not query.strip() or any(char in query for char in "<\r\n"):
            return ""
        return "<delegate> " + ("cancel " if kind == "cancel" else "") + query.strip()
    if text == "." or text.startswith("<say>"):
        return normalize_stream_action_for_eval(text)
    return ""


def frozen_native_input(record: dict[str, Any]) -> dict[str, Any]:
    """Adapt only inference input; pass the original eval_v1 record to the frozen scorer."""
    prompt = record["system_prompt"].replace("`<delegate> <request>`", "the native delegate call")
    prompt = prompt.replace("`<delegate> `", "the native delegate call")
    prompt = prompt.replace("[bg]", "native delegate tool responses")
    return add_native_trace({**record, "system_prompt": prompt})


def project_native_reference(record: dict[str, Any]) -> dict[str, Any]:
    """Keep on-disk eval_v3 targets native while reusing the ordered legacy metric implementation."""
    events = []
    for event in record.get("events", []):
        mapped = normalize_native_action(event["action"])
        if not mapped:
            raise ValueError(f"Invalid gold action for {record['clip_id']}")
        events.append({**event, "action": mapped})
    return {**record, "events": events}
