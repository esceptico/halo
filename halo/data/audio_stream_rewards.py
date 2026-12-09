"""Verifiable trajectory rewards for on-policy 200 ms continuous audio-stream GRPO."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from halo.data.audio_stream import CALL_CLOSE, CALL_OPEN, STREAM_SAY_TOKEN, STREAM_WAIT_TOKEN

_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "i",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "them",
        "they",
        "this",
        "to",
        "was",
        "with",
        "you",
        "your",
    }
)
_CALL_RE = re.compile(r"^<\|tool_call>call:([A-Za-z0-9_]+)\{(.*)\}<tool_call\|>$", re.S)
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


def _norm_words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", re.sub(r"(?<=\d),(?=\d)", "", text.lower()))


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
    """Parse one decoded tick emission into ``[]`` (wait) or 1+ :class:`ParsedStreamAction` items.

    Supports multiple native ``<|tool_call>call:...<tool_call|>`` blocks emitted on the same tick.
    """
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


def _content_f1(pred_text: str, ref_text: str) -> float:
    p = set(_norm_words(pred_text)) - _STOPWORDS
    r = set(_norm_words(ref_text)) - _STOPWORDS
    if not r:
        return 1.0 if p else 0.0
    if not p:
        return 0.0
    ref_nums = {w for w in r if w.isdigit()}
    pred_nums = {w for w in p if w.isdigit()}
    if ref_nums and not (ref_nums <= pred_nums):
        return 0.0
    inter = len(p & r)
    return (2.0 * inter) / (len(p) + len(r))


def _tool_match_score(pred: ParsedStreamAction, exp: ParsedStreamAction) -> float:
    if pred.kind != "tool" or exp.kind != "tool":
        return 0.0
    if pred.tool_name != exp.tool_name:
        return 0.0
    exp_map = dict(exp.tool_args)
    pred_map = dict(pred.tool_args)
    if not exp_map:
        return 1.0
    # Enforce cancel polarity when calling delegate
    if exp.tool_name == "delegate":
        exp_q = exp_map.get("query", "").strip().lower()
        pred_q = pred_map.get("query", "").strip().lower()
        if exp_q.startswith("cancel ") != pred_q.startswith("cancel "):
            return 0.0
    scores: list[float] = []
    for k, exp_v in exp_map.items():
        if k not in pred_map:
            scores.append(0.0)
            continue
        pred_v = pred_map[k]
        if pred_v.lower() == exp_v.lower():
            scores.append(1.0)
        else:
            scores.append(_content_f1(pred_v, exp_v))
    return sum(scores) / len(scores)


def _is_repetitive(text: str) -> bool:
    words = _norm_words(text)
    if len(words) < 6:
        return False
    unique_ratio = len(set(words)) / len(words)
    return unique_ratio < 0.35


def score_audio_stream_rollout(
    record: Mapping[str, Any],
    predicted_actions: Sequence[ParsedStreamAction],
    *,
    say_token: str = STREAM_SAY_TOKEN,
    wait_token: str = STREAM_WAIT_TOKEN,
    tick_ms: int = 200,
) -> tuple[float, dict[str, float]]:
    """Compute a deterministic verifiable trajectory reward in ``[-2.0, +1.0]``.

    Designed for on-policy audio-stream GRPO:
    - Negatives (silence, room noise, side-talk, speech-then-silence):
      ``+1.0`` for 0 actions; ``-1.0 - 0.25 * min(k - 1, 4)`` for ``k >= 1`` false triggers (floor ``-2.0``).
    - Positives (QA, multi-turn, live translation, delegation/tool-use, TimeSpeak/CueSpeak):
      Missed required reply scores ``-1.0`` (so all-wait never beats an attempted reply);
      early interruption scores ``-0.8``; trailing phantom repeats incur ``-0.7``;
      exact turn timing, tool name/arguments, and Turn-1 factual/format alignment earn up to ``+1.0``.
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

    # Case 1: Restraint / Silence / Noise / Side-Talk negative clip
    if not expected:
        total_bad = len(predicted_actions)
        if total_bad == 0:
            return 1.0, {"restraint_ok": 1.0, "false_triggers": 0.0, "invalid": 0.0}
        reward = max(-2.0, -1.0 - 0.25 * min(total_bad - 1, 4))
        return reward, {
            "restraint_ok": 0.0,
            "false_triggers": float(total_bad),
            "invalid": float(invalid_count),
        }

    # Case 2: Positive clip with 1+ expected actions (say and/or tool)
    if not valid_preds:
        # All-wait or only invalid emissions on a positive clip: strict penalty so silence never wins
        return -1.0 - min(0.5, 0.25 * invalid_count), {
            "missed_all": 1.0,
            "timing_score": 0.0,
            "tool_score": 0.0,
            "extra_actions": 0.0,
            "invalid": float(invalid_count),
        }

    window_min = record.get("window_min_t")
    window_max = record.get("window_max_t")
    used_pred_idxs: set[int] = set()
    prev_matched_j = -1
    event_scores: list[float] = []
    early_count = 0
    matched_count = 0
    tool_scores: list[float] = []

    for exp_idx, exp in enumerate(expected):
        # Match monotonically (j > prev_matched_j) so a reply before a tool call cannot match post-tool say
        best_j: int | None = None
        best_dist = float("inf")
        for j, pred in enumerate(valid_preds):
            if j <= prev_matched_j or j in used_pred_idxs or pred.kind != exp.kind:
                continue
            dist = abs(pred.t_s - exp.t_s)
            if dist < best_dist:
                best_dist = dist
                best_j = j
        if best_j is None:
            event_scores.append(-0.8)
            continue
        used_pred_idxs.add(best_j)
        prev_matched_j = best_j
        pred = valid_preds[best_j]
        matched_count += 1

        # Timing window check (strict on Turn 1 / window_min_t to prevent early interruption)
        if exp_idx == 0 and window_min is not None:
            lo = float(window_min)
            hi = float(window_max) if window_max is not None else exp.t_s + 2.0
        else:
            lo = max(0.0, exp.t_s - 0.4)
            hi = exp.t_s + 2.0

        if pred.t_s < lo - 1e-6:
            early_count += 1
            timing = -0.8
        elif pred.t_s <= hi + 1e-6:
            # Reward crisp latency within window (max 0.45 so content/tool accuracy strictly differentiates ties)
            lag = max(0.0, pred.t_s - exp.t_s)
            timing = max(0.20, 0.45 - 0.12 * lag)
        else:
            late = pred.t_s - hi
            timing = max(0.0, 0.15 - 0.08 * late)

        if exp.kind == "tool":
            t_match = _tool_match_score(pred, exp)
            tool_scores.append(t_match)
            ev_score = timing + (0.45 * t_match if t_match >= 0.5 else -0.5)
        else:
            # Differentiate fluent wrong replies (~0.55) from accurate replies (~0.90) without hitting 1.0 ceiling
            fmt_ok = (len(pred.text.split()) >= 1) and not _is_repetitive(pred.text)
            fmt_bonus = 0.10 if fmt_ok else -0.4
            content_bonus = 0.35 * _content_f1(pred.text, exp.text) if exp_idx == 0 else 0.15 * _content_f1(pred.text, exp.text)
            ev_score = timing + fmt_bonus + content_bonus
        event_scores.append(ev_score)

    mean_event = sum(event_scores) / len(event_scores)
    extra_preds = len(valid_preds) - len(used_pred_idxs)
    # Trailing-silence / phantom-repeat discipline: reward clean stop (+0.10), penalize extra hallucinations
    if extra_preds == 0 and invalid_count == 0 and early_count == 0:
        restraint_bonus = 0.10
    else:
        restraint_bonus = -0.60 * min(extra_preds, 3) - 0.35 * min(invalid_count, 3)

    # Extra penalty if model called an unsolicited tool when no tool was expected
    expects_any_tool = any(e.kind == "tool" for e in expected)
    unsolicited_tool = sum(1 for a in valid_preds if a.kind == "tool") if not expects_any_tool else 0
    if unsolicited_tool:
        restraint_bonus -= 0.5 * min(unsolicited_tool, 2)

    reward = max(-2.0, min(1.0, mean_event + restraint_bonus))
    metrics = {
        "missed_all": 0.0,
        "matched_frac": matched_count / len(expected),
        "early_count": float(early_count),
        "extra_actions": float(extra_preds),
        "tool_score": (sum(tool_scores) / len(tool_scores)) if tool_scores else 1.0,
        "invalid": float(invalid_count),
    }
    return reward, metrics
