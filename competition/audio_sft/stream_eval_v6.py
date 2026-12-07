"""Project single-tool native delegate(query) actions into unchanged eval scorers."""

from __future__ import annotations

import json
import re
from typing import Any

from competition.audio_sft.stream_compiler import (
    CALL_CLOSE,
    CALL_OPEN,
    SINGLE_TOOL_STREAM_FORMAT,
    TOOL_QUOTE,
    native_tool_call,
    native_tool_response,
    normalize_stream_action_for_eval,
)
from competition.audio_sft.stream_eval_v5 import project_native_reference

_DELEGATE_ONLY = re.compile(
    r"call:delegate\{query:" + re.escape(TOOL_QUOTE) + r"([^<\r\n]+)" + re.escape(TOOL_QUOTE) + r"\}"
)
_JSON_DELEGATE_ONLY = re.compile(r'call:delegate\{query:("(?:[^"\\\r\n]|\\.)+")\}')


def normalize_single_tool_action(raw: str) -> str:
    """Accept ONLY native call:delegate{query:...}; reject call:cancel and legacy tags."""
    text = raw.strip()
    wrapped = text.startswith(CALL_OPEN) and text.endswith(CALL_CLOSE)
    match = _DELEGATE_ONLY.fullmatch(text.removeprefix(CALL_OPEN).removesuffix(CALL_CLOSE)) if wrapped else None
    json_form = _JSON_DELEGATE_ONLY.fullmatch(text) if not wrapped else None
    if match or json_form:
        (query,) = (match or json_form).groups()
        if json_form:
            try:
                query = json.loads(query)
            except json.JSONDecodeError:
                return ""
        if not query.strip() or any(char in query for char in "<\r\n"):
            return ""
        return "<delegate> " + query.strip()
    if text == "." or text.startswith("<say>"):
        return normalize_stream_action_for_eval(text)
    return ""


def add_single_tool_trace(row: dict[str, Any]) -> dict[str, Any]:
    """Migrate legacy or v3 annotations into strict single-tool v4 format (zero call:cancel)."""
    dispatches: list[tuple[float, str]] = []
    events: list[dict[str, Any]] = []
    for event in row.get("events", []):
        action = str(event["action"]).strip()
        if action.startswith("<delegate> cancel "):
            req = action.removeprefix("<delegate> cancel ").strip()
            action = native_tool_call("delegate", f"cancel {req}")
        elif action.startswith("<delegate> "):
            req = action.removeprefix("<delegate> ").strip()
            action = native_tool_call("delegate", req)
            if not req.lower().startswith("cancel "):
                dispatches.append((float(event["t"]), f"r{len(dispatches) + 1}"))
        elif action.startswith(CALL_OPEN + "call:cancel{"):
            inner = action.removeprefix(CALL_OPEN + "call:cancel{query:").removesuffix("}" + CALL_CLOSE)
            req = inner.removeprefix(TOOL_QUOTE).removesuffix(TOOL_QUOTE).strip()
            if not req.lower().startswith("cancel "):
                req = f"cancel {req}"
            action = native_tool_call("delegate", req)
        elif action.startswith(CALL_OPEN + "call:delegate{"):
            inner = action.removeprefix(CALL_OPEN + "call:delegate{query:").removesuffix("}" + CALL_CLOSE)
            req = inner.removeprefix(TOOL_QUOTE).removesuffix(TOOL_QUOTE).strip()
            if not req.lower().startswith("cancel "):
                dispatches.append((float(event["t"]), f"r{len(dispatches) + 1}"))
        if "call:cancel" in action:
            raise ValueError(f"call:cancel survived migration in {row.get('clip_id')}: {action!r}")
        events.append({**event, "action": action})

    bg: list[dict[str, Any]] = []
    for entry in row.get("bg_injections", []):
        text = str(entry["text"]).strip()
        if text.startswith("<|tool_response>") and text.endswith("<tool_response|>"):
            bg.append(dict(entry))
            continue
        result = text.removeprefix("[bg] ").strip()
        late = result.startswith("Late result for canceled request: ")
        prior = [request_id for t, request_id in dispatches if t <= float(entry["t"])]
        stale = late or row.get("sub_slice") == "stale_bg" or not prior
        request_id = prior[-1] if prior else "r0"
        bg.append(
            {
                **entry,
                "text": native_tool_response(request_id, result.removeprefix("Late result for canceled request: ")),
                "request_id": request_id,
                "stale": stale,
            }
        )
    return {**row, "events": events, "bg_injections": bg, "stream_format": SINGLE_TOOL_STREAM_FORMAT}


def frozen_v6_input(record: dict[str, Any]) -> dict[str, Any]:
    """Adapt frozen eval_v1 inference input for single-tool delegate(query) without mutating disk."""
    prompt = record["system_prompt"].replace("`<delegate> <request>`", "the native delegate call")
    prompt = prompt.replace("`<delegate> `", "the native delegate call")
    prompt = prompt.replace("[bg]", "native delegate tool responses")
    return add_single_tool_trace({**record, "system_prompt": prompt})


def eval_v3_v6_input(record: dict[str, Any]) -> dict[str, Any]:
    """Adapt held-out eval_v3 inference system prompt in memory for single-tool delegate(query)."""
    prompt = record["system_prompt"].replace(
        "Use delegate for background work and cancel to stop the same request.",
        "Use delegate for background work, including updates or cancellations in its query.",
    )
    return {**record, "system_prompt": prompt, "stream_format": SINGLE_TOOL_STREAM_FORMAT}


def project_v6_reference(record: dict[str, Any]) -> dict[str, Any]:
    """Project held-out eval_v3 gold references (native delegate/cancel) for eval_metrics_v2."""
    return project_native_reference(record)
