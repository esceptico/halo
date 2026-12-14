"""Opportunity-window + holistic semantic rewards for 200 ms audio-stream GRPO."""

from __future__ import annotations

import json
import math
import os
import re
import time
import urllib.error
import urllib.request
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

from halo.data.audio_stream import CALL_CLOSE, CALL_OPEN, STREAM_SAY_TOKEN, STREAM_WAIT_TOKEN

# Structural grammar parsers for Gemma-4 native tool call blocks only (never used for content scoring).
_CALL_BLOCK_RE = re.compile(r"<\|tool_call>call:([A-Za-z0-9_]+)\{(.*?)\}<tool_call\|>", re.S)
_ARG_PAIR_RE = re.compile(r"([A-Za-z0-9_]+)\s*:\s*(?:<\|\"\|>(.*?)<\|\"\|>|([^,}]+))")


@dataclass(frozen=True)
class ParsedStreamAction:
    """One parsed non-wait action emitted at tick ``tick`` (end time ``t_s = (tick + 1) * 0.2``)."""

    tick: int
    t_s: float
    kind: str  # "say" | "tool" | "invalid"
    text: str
    tool_name: str | None = None
    tool_args: tuple[tuple[str, str], ...] = ()


def _parse_single_call_block(
    match: re.Match[str],
    *,
    tick: int,
    t_s: float,
) -> ParsedStreamAction:
    tool_name = match.group(1)
    raw_args = match.group(2)
    pairs: list[tuple[str, str]] = []
    for m in _ARG_PAIR_RE.finditer(raw_args):
        key = m.group(1).strip()
        val = (m.group(2) if m.group(2) is not None else m.group(3) or "").strip()
        pairs.append((key, val))
    return ParsedStreamAction(
        tick=tick,
        t_s=t_s,
        kind="tool",
        text=match.group(0),
        tool_name=tool_name,
        tool_args=tuple(sorted(pairs)),
    )


def parse_stream_actions(
    raw_text: str,
    *,
    tick: int,
    wait_token: str = STREAM_WAIT_TOKEN,
    say_token: str = STREAM_SAY_TOKEN,
    tick_ms: int = 200,
) -> list[ParsedStreamAction]:
    """Parse one decoded tick emission into ``[]`` (wait) or 1+ :class:`ParsedStreamAction` items."""
    cleaned = raw_text.strip()
    t_s = round((tick + 1) * (tick_ms / 1000.0), 4)
    if not cleaned:
        return [ParsedStreamAction(tick=tick, t_s=t_s, kind="invalid", text=raw_text)]
    if cleaned in (wait_token, STREAM_WAIT_TOKEN, "<wait>"):
        return []
    if cleaned.startswith(say_token):
        body = cleaned[len(say_token) :].strip()
        if not body or "<|tool_call>" in body or "<unused" in body or "<say>" in body:
            return [ParsedStreamAction(tick=tick, t_s=t_s, kind="invalid", text=cleaned)]
        return [ParsedStreamAction(tick=tick, t_s=t_s, kind="say", text=body)]
    if cleaned.startswith(STREAM_SAY_TOKEN):
        body = cleaned[len(STREAM_SAY_TOKEN) :].strip()
        if not body or "<|tool_call>" in body or "<unused" in body:
            return [ParsedStreamAction(tick=tick, t_s=t_s, kind="invalid", text=cleaned)]
        return [ParsedStreamAction(tick=tick, t_s=t_s, kind="say", text=body)]
    if cleaned.startswith(CALL_OPEN) and cleaned.endswith(CALL_CLOSE):
        matches = list(_CALL_BLOCK_RE.finditer(cleaned))
        if matches and "".join(m.group(0) for m in matches).replace(" ", "") == cleaned.replace(" ", ""):
            return [_parse_single_call_block(m, tick=tick, t_s=t_s) for m in matches]
        return [ParsedStreamAction(tick=tick, t_s=t_s, kind="invalid", text=cleaned)]
    return [ParsedStreamAction(tick=tick, t_s=t_s, kind="invalid", text=cleaned)]


def parse_stream_action(
    raw_text: str,
    *,
    tick: int,
    wait_token: str = STREAM_WAIT_TOKEN,
    say_token: str = STREAM_SAY_TOKEN,
    tick_ms: int = 200,
) -> ParsedStreamAction | None:
    """Parse one decoded tick emission into ``None`` (wait) or a :class:`ParsedStreamAction`."""
    items = parse_stream_actions(raw_text, tick=tick, wait_token=wait_token, say_token=say_token, tick_ms=tick_ms)
    return items[0] if items else None


def _format_actions_for_judge(actions: Sequence[ParsedStreamAction]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for a in actions:
        if a.kind == "tool":
            out.append({"t_s": round(a.t_s, 2), "kind": "delegate", "args": dict(a.tool_args)})
        elif a.kind == "say":
            out.append({"t_s": round(a.t_s, 2), "kind": "say", "text": a.text})
        else:
            out.append({"t_s": round(a.t_s, 2), "kind": "invalid", "text": a.text[:80]})
    return out


def judge_rollout_group_semantic(
    record: Mapping[str, Any],
    group_actions: Sequence[Sequence[ParsedStreamAction]],
    *,
    say_token: str = STREAM_SAY_TOKEN,
    wait_token: str = STREAM_WAIT_TOKEN,
    tick_ms: int = 200,
) -> list[float]:
    """Grade each positive rollout's semantic quality in ``[-0.40, +0.40]`` via parallel LLM judge.

    Zero regex, zero stopwords, zero lexical F1. Returns ``0.0`` when no API key is configured
    or on negative/empty rollouts where structural timing/restraint already governs the reward.
    """
    n = len(group_actions)
    expected_raw = list(record.get("events", []))
    if not expected_raw:
        return [0.0] * n

    openai_key = os.getenv("OPENAI_API_KEY", "").strip()
    openrouter_key = os.getenv("OPENROUTER_API_KEY", "").strip()
    if openai_key:
        url = "https://api.openai.com/v1/chat/completions"
        api_key = openai_key
        model = os.getenv("HALO_GRPO_JUDGE_MODEL", "gpt-6.1-terra")
        use_openai = True
    elif openrouter_key:
        url = "https://openrouter.ai/api/v1/chat/completions"
        api_key = openrouter_key
        model = os.getenv("HALO_GRPO_JUDGE_MODEL", "openai/gpt-5.4-mini")
        use_openai = False
    else:
        return [0.0] * n

    expected_parsed: list[ParsedStreamAction] = []
    for ev in expected_raw:
        t_val = float(ev["t"])
        tick = max(0, int(round(t_val * 1000.0 / tick_ms)) - 1)
        p = parse_stream_action(str(ev["action"]), tick=tick, wait_token=wait_token, say_token=say_token, tick_ms=tick_ms)
        if p is not None:
            expected_parsed.append(p)

    ref_summary = _format_actions_for_judge(expected_parsed)
    sys_prompt = (
        "You grade a real-time 200ms voice interaction model rollout against reference actions. "
        "Return JSON ONLY: {\"score\": float in [-1.0, 1.0]}. "
        "+1.0 = accurate, natural, concise, preserves cancel/update polarity and worker facts, no hallucination or refusal; "
        "0.0 = partially right or vague; "
        "-1.0 = wrong topic, hallucinated fact, wrong cancel polarity, robotic refusal, or incoherent loop."
    )
    context_payload = {
        "system_prompt": str(record.get("system_prompt", ""))[:240],
        "history": (record.get("history") or [])[-4:],
        "background_injections": [str(b.get("text", ""))[:200] for b in (record.get("bg_injections") or [])[:4]],
        "reference_actions": ref_summary,
    }

    def _score_one(idx: int) -> float:
        acts = [a for a in group_actions[idx] if a.kind != "invalid"]
        if not acts:
            return 0.0
        usr_payload = json.dumps(
            {**context_payload, "predicted_actions": _format_actions_for_judge(acts)},
            ensure_ascii=False,
        )
        body: dict[str, Any] = {
            "model": model,
            "response_format": {"type": "json_object"},
            "messages": [{"role": "system", "content": sys_prompt}, {"role": "user", "content": usr_payload}],
        }
        if use_openai:
            body["max_completion_tokens"] = 120
        else:
            body["max_tokens"] = 120
            body["temperature"] = 0.0
        req = urllib.request.Request(
            url,
            data=json.dumps(body).encode("utf-8"),
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            method="POST",
        )
        for attempt in range(2):
            try:
                with urllib.request.urlopen(req, timeout=25) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                parsed = json.loads(str(data["choices"][0]["message"]["content"]).strip())
                raw_s = float(parsed.get("score", 0.0))
                clamped = max(-1.0, min(1.0, raw_s))
                return round(0.40 * clamped, 4)
            except (urllib.error.URLError, TimeoutError, ValueError, KeyError, IndexError, json.JSONDecodeError):
                time.sleep(0.5 * (attempt + 1))
        return 0.0

    with ThreadPoolExecutor(max_workers=min(4, max(1, n))) as pool:
        return list(pool.map(_score_one, range(n)))


def score_audio_stream_rollout(
    record: Mapping[str, Any],
    predicted_actions: Sequence[ParsedStreamAction],
    *,
    say_token: str = STREAM_SAY_TOKEN,
    wait_token: str = STREAM_WAIT_TOKEN,
    tick_ms: int = 200,
    semantic_score: float = 0.0,
) -> tuple[float, dict[str, float]]:
    """Compute an opportunity-window + holistic semantic trajectory reward in ``[-2.0, +1.0]``.

    Zero regex content heuristics, zero stopwords, zero lexical F1:
    - Negatives (Smart-Turn mid-thought pauses, AMI chatter):
      ``+1.0`` for 0 actions; smooth negative penalty ``-1.0 - 0.35*(k-1)`` for false triggers
      (extra ``-0.30`` per unsolicited ``delegate``).
    - Positives (real-human QA, multi-turn chat, async delegation/cancellation):
      Smooth Gaussian latency peak inside ``[lo, hi]``, proportional early-interrupt penalty
      (no flat cliff), smooth late decay, ``+0.20`` multi-step completion bonus when all expected
      actions land cleanly with zero spam, plus ``semantic_score`` in ``[-0.40, +0.40]``.
    """
    expected_raw = list(record.get("events", []))
    expected: list[ParsedStreamAction] = []
    for ev in expected_raw:
        t_val = float(ev["t"])
        tick = max(0, int(round(t_val * 1000.0 / tick_ms)) - 1)
        parsed = parse_stream_action(
            str(ev["action"]), tick=tick, wait_token=wait_token, say_token=say_token, tick_ms=tick_ms
        )
        if parsed is not None:
            expected.append(
                ParsedStreamAction(
                    tick=tick,
                    t_s=t_val,
                    kind=parsed.kind,
                    text=parsed.text,
                    tool_name=parsed.tool_name,
                    tool_args=parsed.tool_args,
                )
            )

    invalid_count = sum(1 for a in predicted_actions if a.kind == "invalid")
    valid_preds = [a for a in predicted_actions if a.kind != "invalid"]

    # Case 1: Restraint / mid-thought pause / unaddressed meeting chatter
    if not expected:
        total_bad = len(predicted_actions)
        if total_bad == 0:
            return 1.0, {"restraint_ok": 1.0, "false_triggers": 0.0, "invalid": 0.0, "semantic": 0.0}
        tool_bad = sum(1 for a in valid_preds if a.kind == "tool")
        reward = max(-2.0, -1.0 - 0.35 * min(total_bad - 1, 3) - 0.30 * min(tool_bad, 2))
        return reward, {
            "restraint_ok": 0.0,
            "false_triggers": float(total_bad),
            "invalid": float(invalid_count),
            "semantic": 0.0,
        }

    # Case 2: Positive clip with 1+ expected actions
    if not valid_preds:
        return max(-2.0, -1.20 - min(0.50, 0.25 * invalid_count)), {
            "missed_all": 1.0,
            "matched_frac": 0.0,
            "early_count": 0.0,
            "extra_actions": 0.0,
            "invalid": float(invalid_count),
            "semantic": 0.0,
        }

    window_min = record.get("window_min_t")
    window_max = record.get("window_max_t")
    used_pred_idxs: set[int] = set()
    prev_matched_j = -1
    event_scores: list[float] = []
    early_count = 0
    matched_count = 0

    for exp_idx, exp in enumerate(expected):
        best_j: int | None = None
        best_dist = float("inf")
        for j, pred in enumerate(valid_preds):
            if j <= prev_matched_j or j in used_pred_idxs or pred.kind != exp.kind:
                continue
            if exp.kind == "tool" and pred.tool_name != exp.tool_name:
                continue
            dist = abs(pred.t_s - exp.t_s)
            if dist < best_dist:
                best_dist = dist
                best_j = j
        if best_j is None:
            event_scores.append(-0.80)
            continue
        used_pred_idxs.add(best_j)
        prev_matched_j = best_j
        pred = valid_preds[best_j]
        matched_count += 1

        if exp_idx == 0 and window_min is not None:
            lo = float(window_min)
            hi = float(window_max) if window_max is not None else exp.t_s + 2.0
        else:
            lo = max(0.0, exp.t_s - 0.4)
            hi = exp.t_s + 2.0

        if pred.t_s < lo - 1e-6:
            early_count += 1
            earliness = min(1.0, (lo - pred.t_s) / 1.5)
            timing = -0.30 - 0.55 * earliness
        elif pred.t_s <= hi + 1e-6:
            lag = max(0.0, pred.t_s - exp.t_s)
            timing = 0.60 * math.exp(-0.5 * (lag / 0.8) ** 2)
        else:
            late = pred.t_s - hi
            timing = 0.25 * math.exp(-late / 2.0)

        event_scores.append(timing)

    mean_event = sum(event_scores) / len(event_scores)
    extra_preds = len(valid_preds) - len(used_pred_idxs)

    # Penalize back-to-back stuttered say emissions within 2.0s when extra
    dup_say = 0
    if extra_preds > 0:
        say_times = [a.t_s for a in valid_preds if a.kind == "say"]
        for i in range(1, len(say_times)):
            if say_times[i] - say_times[i - 1] <= 2.0:
                dup_say += 1

    # Penalize unsolicited tool calls on non-tool clips
    expects_any_tool = any(e.kind == "tool" for e in expected)
    unsolicited_tool = sum(1 for a in valid_preds if a.kind == "tool") if not expects_any_tool else 0

    if matched_count == len(expected) and extra_preds == 0 and invalid_count == 0 and early_count == 0:
        struct_bonus = 0.20
    else:
        struct_bonus = (
            -0.70 * min(extra_preds, 3)
            - 0.50 * min(invalid_count, 3)
            - 0.35 * min(dup_say, 2)
            - 0.50 * min(unsolicited_tool, 2)
        )

    sem = max(-0.40, min(0.40, float(semantic_score)))
    reward = max(-2.0, min(1.0, mean_event + struct_bonus + sem))
    metrics = {
        "missed_all": 0.0,
        "matched_frac": matched_count / len(expected),
        "early_count": float(early_count),
        "extra_actions": float(extra_preds),
        "invalid": float(invalid_count),
        "semantic": sem,
    }
    return reward, metrics
