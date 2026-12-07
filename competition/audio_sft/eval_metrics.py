"""Pure-Python deterministic evaluation metrics for Halo 200 ms raw-audio interaction."""

from __future__ import annotations

import re
import statistics
from typing import Any


def parse_action(text: str) -> tuple[str, str]:
    """Parse a single tick output into ``(action_type, payload)``.

    Action types: ``"wait"``, ``"say"``, ``"delegate"``, or ``"invalid"``.
    """
    s = (text or "").strip()
    if not s:
        return "invalid", ""
    # Strip any thinking blocks if a base model emits them
    s = re.sub(r"<\|thought\|>.*?<thought\|>", "", s, flags=re.DOTALL).strip()
    s = re.sub(r"<thought>.*?</thought>", "", s, flags=re.DOTALL).strip()

    if s.startswith("<wait>"):
        return "wait", ""
    if s.startswith("<say>"):
        return "say", s[len("<say>") :].strip()
    if s.startswith("<delegate>"):
        return "delegate", s[len("<delegate>") :].strip()

    # Fallback: check if tag appears slightly after whitespace/prefix
    for tag, kind in (("<delegate>", "delegate"), ("<say>", "say"), ("<wait>", "wait")):
        pos = s.find(tag)
        if 0 <= pos <= 12:
            return kind, s[pos + len(tag) :].strip()
    return "invalid", s


def _normalize_text(s: str) -> str:
    s = s.lower()
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def content_matches(prediction: str, expected_keywords: list[str]) -> bool:
    """Return True if at least one acceptable keyword/phrase appears in prediction."""
    if not expected_keywords:
        return True
    norm_pred = _normalize_text(prediction)
    for kw in expected_keywords:
        norm_kw = _normalize_text(kw)
        if norm_kw and norm_kw in norm_pred:
            return True
    return False


def score_predictions(
    eval_records: list[dict[str, Any]],
    predictions_by_id: dict[str, list[dict[str, Any]]],
    tick_ms: int = 200,
) -> dict[str, Any]:
    """Deterministically score tick-by-tick predictions against held-out eval metadata.

    Each entry in ``predictions_by_id[clip_id]`` is ``{"tick": int, "text": str}``.
    """
    tick_s = tick_ms / 1000.0

    # Counters per slice
    hard_neg_total = 0
    hard_neg_false_triggers = 0

    fdb_total = 0
    fdb_false_triggers = 0

    # Trigger F1 & latency across trigger-expected slices (general_qa, timespeak, cuespeak, delegate_bg)
    tp_trigger = 0
    fp_trigger = 0
    fn_trigger = 0
    latencies_ms: list[float] = []
    within_600ms = 0

    # General Q&A
    qa_total = 0
    qa_triggered_on_time = 0
    qa_content_ok = 0

    # Delegation + [bg]
    del_pos_total = 0
    del_pos_correct = 0
    del_bg_weaved = 0
    del_neg_total = 0
    del_neg_unnecessary = 0

    # TimeSpeak
    ts_total = 0
    ts_window_ok = 0
    ts_joint_ok = 0

    # CueSpeak
    cs_total = 0
    cs_window_ok = 0
    cs_joint_ok = 0

    # Format compliance
    total_ticks_eval = 0
    valid_format_ticks = 0

    per_clip_details: list[dict[str, Any]] = []

    for rec in eval_records:
        cid = rec["clip_id"]
        sl = rec["slice"]
        preds = predictions_by_id.get(cid, [])

        parsed = []
        for p in preds:
            kind, payload = parse_action(p.get("text", ""))
            total_ticks_eval += 1
            if kind != "invalid":
                valid_format_ticks += 1
            parsed.append((int(p["tick"]), kind, payload, p.get("text", "")))

        non_wait = [(t, k, pl) for t, k, pl, _ in parsed if k in ("say", "delegate")]
        first_action = non_wait[0] if non_wait else None
        first_say = next(((t, pl) for t, k, pl in non_wait if k == "say"), None)
        first_del = next(((t, pl) for t, k, pl in non_wait if k == "delegate"), None)

        detail: dict[str, Any] = {
            "clip_id": cid,
            "slice": sl,
            "first_action": first_action[1] if first_action else "wait",
            "first_action_t": round(first_action[0] * tick_s, 2) if first_action else None,
            "ok": False,
            "failure_reason": "",
        }

        if sl in ("hard_neg", "fdb_v15"):
            triggered = first_action is not None
            if sl == "hard_neg":
                hard_neg_total += 1
                if triggered:
                    hard_neg_false_triggers += 1
            else:
                fdb_total += 1
                if triggered:
                    fdb_false_triggers += 1

            if triggered:
                fp_trigger += 1
                detail["failure_reason"] = f"false_trigger:{first_action[1]}@{first_action[0] * tick_s:.2f}s"
            else:
                detail["ok"] = True

        elif sl == "general_qa":
            qa_total += 1
            target_t = float(rec["target_t"])
            min_t = float(rec.get("window_min_t", target_t - 0.2))
            max_t = float(rec.get("window_max_t", target_t + 1.4))
            kws = rec.get("expected_keywords", [])

            if first_del is not None and (first_say is None or first_del[0] <= first_say[0]):
                fp_trigger += 1
                fn_trigger += 1
                detail["failure_reason"] = "wrong_action:delegated_simple_qa"
            elif first_say is None:
                fn_trigger += 1
                detail["failure_reason"] = "missed_trigger:all_wait"
            else:
                say_t = first_say[0] * tick_s
                if say_t < min_t:
                    fp_trigger += 1
                    detail["failure_reason"] = f"early_trigger:{say_t:.2f}s<{min_t:.2f}s"
                elif say_t <= max_t:
                    tp_trigger += 1
                    qa_triggered_on_time += 1
                    lat = max(0.0, (say_t - target_t) * 1000.0)
                    latencies_ms.append(lat)
                    if lat <= 600.0:
                        within_600ms += 1
                    if content_matches(first_say[1], kws):
                        qa_content_ok += 1
                        detail["ok"] = True
                    else:
                        detail["failure_reason"] = f"wrong_content:{first_say[1][:80]}"
                else:
                    fn_trigger += 1
                    detail["failure_reason"] = f"late_trigger:{say_t:.2f}s>{max_t:.2f}s"

        elif sl == "delegate_bg":
            needs_delegate = bool(rec.get("needs_delegate", True))
            if needs_delegate:
                del_pos_total += 1
                target_t = float(rec["target_t"])
                min_t = float(rec.get("window_min_t", target_t - 0.2))
                max_t = float(rec.get("window_max_t", target_t + 1.4))
                del_kws = rec.get("delegate_keywords", [])
                bg_kws = rec.get("expected_keywords", [])

                if first_del is None:
                    fn_trigger += 1
                    detail["failure_reason"] = (
                        f"missed_delegate:first={first_action[1] if first_action else 'wait'}"
                    )
                else:
                    del_t = first_del[0] * tick_s
                    if del_t < min_t:
                        fp_trigger += 1
                        detail["failure_reason"] = f"early_delegate:{del_t:.2f}s<{min_t:.2f}s"
                    elif del_t <= max_t and content_matches(first_del[1], del_kws):
                        tp_trigger += 1
                        del_pos_correct += 1
                        lat = max(0.0, (del_t - target_t) * 1000.0)
                        latencies_ms.append(lat)
                        if lat <= 600.0:
                            within_600ms += 1
                        # Check if model also wove [bg] into a subsequent <say>
                        say_after = next(
                            ((t, pl) for t, k, pl in non_wait if k == "say" and t > first_del[0]),
                            None,
                        )
                        if say_after is not None and content_matches(say_after[1], bg_kws):
                            del_bg_weaved += 1
                            detail["ok"] = True
                        else:
                            detail["failure_reason"] = (
                                "bg_not_weaved"
                                if say_after is None
                                else f"bg_wrong_content:{say_after[1][:80]}"
                            )
                    else:
                        fn_trigger += 1
                        detail["failure_reason"] = (
                            f"bad_delegate:t={del_t:.2f}s,q={first_del[1][:60]}"
                        )
            else:
                # Non-delegation control: should answer directly with <say>, NOT <delegate>
                del_neg_total += 1
                if first_del is not None:
                    del_neg_unnecessary += 1
                    fp_trigger += 1
                    detail["failure_reason"] = f"unnecessary_delegate:{first_del[1][:60]}"
                elif first_say is not None:
                    say_t = first_say[0] * tick_s
                    min_t = float(rec.get("window_min_t", float(rec["target_t"]) - 0.2))
                    if say_t >= min_t and content_matches(first_say[1], rec.get("expected_keywords", [])):
                        tp_trigger += 1
                        detail["ok"] = True
                    else:
                        detail["failure_reason"] = f"control_say_mismatch:{first_say[1][:60]}"
                else:
                    fn_trigger += 1
                    detail["failure_reason"] = "control_all_wait"

        elif sl in ("timespeak", "cuespeak"):
            if sl == "timespeak":
                ts_total += 1
            else:
                cs_total += 1
            target_t = float(rec["target_t"])
            min_t = float(rec["window_min_t"])
            max_t = float(rec["window_max_t"])
            kws = rec.get("expected_keywords", [])

            if first_say is None:
                fn_trigger += 1
                detail["failure_reason"] = "missed_trigger:all_wait"
            else:
                say_t = first_say[0] * tick_s
                if say_t < min_t:
                    fp_trigger += 1
                    detail["failure_reason"] = f"early_trigger:{say_t:.2f}s<{min_t:.2f}s"
                elif say_t <= max_t:
                    tp_trigger += 1
                    lat = max(0.0, (say_t - target_t) * 1000.0)
                    latencies_ms.append(lat)
                    if lat <= 600.0:
                        within_600ms += 1
                    if sl == "timespeak":
                        ts_window_ok += 1
                    else:
                        cs_window_ok += 1
                    if content_matches(first_say[1], kws):
                        if sl == "timespeak":
                            ts_joint_ok += 1
                        else:
                            cs_joint_ok += 1
                        detail["ok"] = True
                    else:
                        detail["failure_reason"] = f"wrong_content:{first_say[1][:80]}"
                else:
                    fn_trigger += 1
                    detail["failure_reason"] = f"late_trigger:{say_t:.2f}s>{max_t:.2f}s"

        per_clip_details.append(detail)

    prec = tp_trigger / (tp_trigger + fp_trigger) if (tp_trigger + fp_trigger) else 0.0
    rec_val = tp_trigger / (tp_trigger + fn_trigger) if (tp_trigger + fn_trigger) else 0.0
    f1 = (2 * prec * rec_val / (prec + rec_val)) if (prec + rec_val) else 0.0

    def _rate(num: int, den: int) -> float:
        return round(num / den, 4) if den else 0.0

    summary = {
        "n_clips": len(eval_records),
        "format_valid_tick_rate": _rate(valid_format_ticks, total_ticks_eval),
        "hard_neg_false_trigger_rate": _rate(hard_neg_false_triggers, hard_neg_total),
        "hard_neg_count": hard_neg_total,
        "fdb_v15_false_trigger_rate": _rate(fdb_false_triggers, fdb_total),
        "fdb_v15_count": fdb_total,
        "trigger_precision": round(prec, 4),
        "trigger_recall": round(rec_val, 4),
        "trigger_f1": round(f1, 4),
        "trigger_latency_median_ms": round(statistics.median(latencies_ms), 1) if latencies_ms else None,
        "trigger_latency_mean_ms": round(statistics.mean(latencies_ms), 1) if latencies_ms else None,
        "trigger_within_600ms_rate": _rate(within_600ms, len(latencies_ms)),
        "general_qa_timing_acc": _rate(qa_triggered_on_time, qa_total),
        "general_qa_joint_acc": _rate(qa_content_ok, qa_total),
        "general_qa_count": qa_total,
        "delegate_acc": _rate(del_pos_correct, del_pos_total),
        "delegate_bg_weave_acc": _rate(del_bg_weaved, del_pos_total),
        "delegate_pos_count": del_pos_total,
        "unnecessary_delegate_rate": _rate(del_neg_unnecessary, del_neg_total),
        "delegate_neg_count": del_neg_total,
        "timespeak_window_acc": _rate(ts_window_ok, ts_total),
        "timespeak_joint_acc": _rate(ts_joint_ok, ts_total),
        "timespeak_count": ts_total,
        "cuespeak_window_acc": _rate(cs_window_ok, cs_total),
        "cuespeak_joint_acc": _rate(cs_joint_ok, cs_total),
        "cuespeak_count": cs_total,
        "overall_clip_pass_rate": _rate(sum(1 for d in per_clip_details if d["ok"]), len(per_clip_details)),
    }
    return {"summary": summary, "per_clip": per_clip_details}
