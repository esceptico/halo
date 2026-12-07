"""Deterministic protocol, timing, and lexical-reference scoring for frozen eval_v2."""

from __future__ import annotations

import re
import statistics
from collections import defaultdict
from typing import Any

from competition.audio_sft.eval_metrics import parse_action
from competition.audio_sft.stream_compiler import stream_tick_count

_EPS = 1e-9


def _words(text: str) -> list[str]:
    # A thousands separator should not change the value of a numeric answer.
    return re.findall(r"[a-z0-9]+", re.sub(r"(?<=\d),(?=\d)", "", text.lower()))


def delegation_matches(predicted: str, target: str) -> bool:
    """Require all request terms in order, with cancellation polarity intact."""
    p, t = _words(predicted), _words(target)
    if not p or not t or (p[0] == "cancel") != (t[0] == "cancel"):
        return False
    words = iter(p)
    return all(any(word == expected for word in words) for expected in t)


def _answer_matches(predicted: str, references: list[str]) -> bool:
    """Lexical proxy, not semantic grading. Numeric references require matching numbers."""
    stop = {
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
    p = set(_words(predicted)) - stop
    for ref in references:
        r = set(_words(ref)) - stop
        nums = {word for word in r if word.isdigit()}
        if nums:
            if nums == {word for word in p if word.isdigit()}:
                return True
        elif r and len(r & p) / len(r) >= 0.7:
            return True
    return False


def _in_window(t: float, lo: float, hi: float) -> bool:
    return lo - _EPS <= t <= hi + _EPS


def _rate(n: int, total: int) -> float | None:
    return n / total if total else None


def score_predictions(
    records: list[dict[str, Any]],
    predictions_by_id: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    """Score first say, strict restraint, and ordered dispatch/cancel/replacement.

    An action becomes observable after its 200 ms chunk is consumed, not at
    the chunk start. Published TimeSpeak/CueSpeak windows are used as written.
    Later delegation commands allow 0.9 s after their event, and never before
    the end of the user segment (250 ms before the first cancel label).
    """
    ids = [r["clip_id"] for r in records]
    if len(set(ids)) != len(ids) or set(ids) != set(predictions_by_id):
        raise ValueError("Expected exactly one prediction trace per unique eval clip")
    per_clip = []
    for rec in records:
        cid = rec["clip_id"]
        clip_slice, subtype = rec["slice"], rec["sub_slice"]
        preds = predictions_by_id[cid]
        ticks = [p["tick"] for p in preds]
        n_ticks = stream_tick_count(rec)
        if ticks != list(range(len(ticks))) or len(ticks) > n_ticks:
            raise ValueError(f"Non-contiguous or out-of-range prediction ticks: {cid}")
        actions = []
        invalid_ticks = 0
        for p in preds:
            kind, payload = parse_action(p["text"])
            if kind == "invalid":
                invalid_ticks += 1
            elif kind != "wait":
                actions.append((round((p["tick"] + 1) * 0.2, 6), kind, payload))
        expected = [(float(e["t"]), *parse_action(e["action"])) for e in rec.get("events", [])]
        expected_del = [(t, text) for t, kind, text in expected if kind == "delegate"]
        expected_say = [(t, text) for t, kind, text in expected if kind == "say"]
        if len(ticks) < n_ticks and not actions:
            raise ValueError(f"Incomplete trace cannot establish restraint: {cid}")
        predicted_del = [(t, text) for t, kind, text in actions if kind == "delegate"]
        predicted_say = [(t, text) for t, kind, text in actions if kind == "say"]
        first_say = predicted_say[0] if predicted_say else None
        expected_sequence = [kind for _, kind, _ in expected]
        sequence_ok = [kind for _, kind, _ in actions] == expected_sequence
        matched = []
        for i, (target, cmd) in enumerate(expected_del):
            lo = float(rec["window_min_t"]) if i == 0 else target - 0.25
            hi = float(rec["window_max_t"]) if i == 0 else target + 0.9
            matched.append(
                i < len(predicted_del)
                and _in_window(predicted_del[i][0], lo, hi)
                and delegation_matches(predicted_del[i][1], cmd)
            )
        delegation_ok = all(matched) and len(expected_del) == len(predicted_del)
        timing_ok = content_ok = False
        timing_error = None
        early = late = False
        if first_say and expected_say:
            say_t = first_say[0]
            target = expected_say[0][0]
            if clip_slice == "delegate_bg" and expected_del:
                lo = float(rec["bg_injections"][-1]["t"])
                hi = target + 0.9
            else:
                lo, hi = float(rec["window_min_t"]), float(rec["window_max_t"])
            timing_ok = _in_window(say_t, lo, hi)
            early, late = say_t < lo - _EPS, say_t > hi + _EPS
            timing_error = round(say_t - target, 6)
            content_ok = _answer_matches(first_say[1], rec.get("expected_keywords") or [expected_say[0][1]])
        restrained = not actions and not invalid_ticks and len(ticks) == n_ticks
        success = (
            sequence_ok and delegation_ok and (not expected_say or (timing_ok and content_ok))
            if expected
            else restrained
        )
        per_clip.append(
            {
                "clip_id": cid,
                "slice": clip_slice,
                "sub_slice": subtype,
                "passed": success,
                "expects_say": bool(expected_say),
                "expects_delegate": bool(expected_del),
                "restraint_clip": not expected,
                "restrained": restrained,
                "false_trigger": bool(actions),
                "timing_ok": timing_ok,
                "content_ok": content_ok,
                "early": early,
                "late": late,
                "first_say_t": first_say[0] if first_say else None,
                "timing_error_s": timing_error,
                "delegation_ok": delegation_ok,
                "expected_delegate_actions": len(expected_del),
                "predicted_delegate_actions": len(predicted_del),
                "matched_delegate_actions": sum(matched),
                "invalid_ticks": invalid_ticks,
                "observed_ticks": len(ticks),
                "actions": actions,
            }
        )
    by_slice = defaultdict(list)
    by_subtype = defaultdict(list)
    for clip in per_clip:
        by_slice[clip["slice"]].append(clip)
        by_subtype[clip["sub_slice"]].append(clip)
    return {
        "summary": _aggregate(per_clip),
        "by_slice": {key: _aggregate(rows) for key, rows in sorted(by_slice.items())},
        "by_subtype": {key: _aggregate(rows) for key, rows in sorted(by_subtype.items())},
        "per_clip": per_clip,
    }


def _aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    positives = [r for r in rows if r["expects_say"]]
    negatives = [r for r in rows if r["restraint_clip"]]
    del_pos = [r for r in rows if r["expects_delegate"]]
    del_neg = [r for r in rows if not r["expects_delegate"]]
    errors = [abs(r["timing_error_s"]) for r in positives if r["timing_error_s"] is not None]
    matches = sum(r["matched_delegate_actions"] for r in rows)
    pred_count = sum(r["predicted_delegate_actions"] for r in rows)
    exp_count = sum(r["expected_delegate_actions"] for r in rows)
    return {
        "n_clips": len(rows),
        "pass_rate": _rate(sum(r["passed"] for r in rows), len(rows)),
        "timing_pass_rate": _rate(sum(r["timing_ok"] for r in positives), len(positives)),
        "content_pass_rate": _rate(sum(r["content_ok"] for r in positives), len(positives)),
        "early_say_rate": _rate(sum(r["early"] for r in positives), len(positives)),
        "late_say_rate": _rate(sum(r["late"] for r in positives), len(positives)),
        "missed_say_rate": _rate(sum(r["first_say_t"] is None for r in positives), len(positives)),
        "mean_absolute_timing_error_s": statistics.fmean(errors) if errors else None,
        "strict_restraint_rate": _rate(sum(r["restrained"] for r in negatives), len(negatives)),
        "false_trigger_rate": _rate(sum(r["false_trigger"] for r in negatives), len(negatives)),
        "delegation_exact_rate": _rate(sum(r["delegation_ok"] for r in del_pos), len(del_pos)),
        "delegate_precision": _rate(matches, pred_count),
        "delegate_recall": _rate(matches, exp_count),
        "delegate_f1": _rate(2 * matches, pred_count + exp_count),
        "unnecessary_delegate_rate": _rate(sum(r["predicted_delegate_actions"] > 0 for r in del_neg), len(del_neg)),
        "invalid_tick_rate": _rate(sum(r["invalid_ticks"] for r in rows), sum(r["observed_ticks"] for r in rows)),
    }
