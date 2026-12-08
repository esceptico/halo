"""Tick-boundary preference pair construction and stratified sampling for streaming DPO."""

from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

from competition.audio_sft.stream_compiler import CALL_OPEN, stream_event_tick

DEFAULT_DPO_QUOTAS: dict[str, int] = {
    "timespeak": 600,
    "hard_neg": 500,
    "cuespeak": 350,
    "general_qa": 350,
    "delegate_bg": 300,
    "text_replay": 250,
}


@dataclass(frozen=True)
class TickPreference:
    """One binary tick-level preference pair at logit index `logit_idx` (= pos_k - 1)."""

    logit_idx: int
    chosen_id: int
    rejected_id: int
    weight: float
    kind: str  # "timespeak_early" | "hard_neg_mine" | "positive_trigger" | "direct_no_delegate"


def select_stratified_dpo_records(
    records: list[dict[str, Any]],
    *,
    quotas: dict[str, int] | None = None,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Deterministically sample a balanced calibration subset from halo_audio_v4 train rows.

    Prioritizes real conversational speech (open-yap, AMI, LibriSpeech) within `hard_neg`
    so backchannel / side-talk restraint gets strong coverage without losing synthetic cases.
    """
    target = dict(DEFAULT_DPO_QUOTAS if quotas is None else quotas)
    rng = random.Random(seed)
    by_slice: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        by_slice[str(rec["slice"])].append(rec)

    selected: list[dict[str, Any]] = []
    for sl, quota in target.items():
        pool = list(by_slice.get(sl, []))
        if len(pool) < quota:
            raise ValueError(f"Slice {sl!r} has only {len(pool)} rows; need {quota}")
        if sl == "hard_neg":
            real_pool = [r for r in pool if "open-yap" in str(r.get("source", "")) or "ami" in str(r.get("source", "")) or "librispeech" in str(r.get("source", ""))]
            synth_pool = [r for r in pool if r not in real_pool]
            rng.shuffle(real_pool)
            rng.shuffle(synth_pool)
            n_real = min(len(real_pool), int(round(quota * 0.8)))
            n_synth = quota - n_real
            chosen = real_pool[:n_real] + synth_pool[:n_synth]
            if len(chosen) < quota:
                chosen.extend(real_pool[n_real : n_real + (quota - len(chosen))])
        elif sl == "timespeak":
            # Stratify evenly across requested delays so short & long delays both calibrate cleanly
            by_delay: dict[float, list[dict[str, Any]]] = defaultdict(list)
            for r in pool:
                by_delay[float(r.get("delay_s", 0.0))].append(r)
            for bucket in by_delay.values():
                rng.shuffle(bucket)
            chosen = []
            delay_keys = sorted(by_delay)
            idx = 0
            while len(chosen) < quota:
                bucket = by_delay[delay_keys[idx % len(delay_keys)]]
                if bucket:
                    chosen.append(bucket.pop())
                idx += 1
        else:
            rng.shuffle(pool)
            chosen = pool[:quota]
        selected.extend(chosen)

    rng.shuffle(selected)
    return selected


def build_static_tick_preferences(
    record: dict[str, Any],
    tick_positions: list[int],
    *,
    wait_id: int,
    say_start_id: int,
    call_open_id: int,
    timespeak_pre_ticks: int = 6,
) -> tuple[list[TickPreference], list[int]]:
    """Build deterministic tick preferences + candidate wait-tick indices for online ref mining.

    Returns:
        static_prefs: Fixed preferences (TimeSpeak early-fire window + all positive trigger ticks).
        mine_wait_ticks: Tick indices where gold is `<wait>` and we should mine the top-K hardest
            ticks from the reference model logits (`z_ref`).
    """
    n_ticks = len(tick_positions)
    sl = str(record.get("slice", ""))
    sub = str(record.get("sub_slice", ""))
    events = record.get("events", [])
    action_ticks: dict[int, str] = {}
    for ev in events:
        k = stream_event_tick(record, float(ev["t"]))
        action_ticks[k] = str(ev["action"]).strip()

    static_prefs: list[TickPreference] = []
    covered_wait_ticks: set[int] = set()

    # 1. Positive action trigger ticks: anchor chosen action start vs wait
    for k, act in sorted(action_ticks.items()):
        logit_idx = tick_positions[k] - 1
        if act.startswith(CALL_OPEN):
            static_prefs.append(TickPreference(logit_idx, call_open_id, wait_id, 2.0, "positive_trigger"))
        elif act.startswith("<say>"):
            static_prefs.append(TickPreference(logit_idx, say_start_id, wait_id, 2.0, "positive_trigger"))
            if sl == "delegate_bg" and sub == "direct_control":
                static_prefs.append(TickPreference(logit_idx, say_start_id, call_open_id, 1.0, "direct_no_delegate"))

    # 2. TimeSpeak pre-target silent countdown ticks: explicitly suppress early <say>
    if sl == "timespeak" and len(action_ticks) == 1:
        (k_star,) = action_ticks.keys()
        words = record.get("words") or []
        if words:
            k_speech_end = stream_event_tick(record, float(words[-1]["end"]))
        elif record.get("speech_end_s") is not None:
            k_speech_end = stream_event_tick(record, float(record["speech_end_s"]))
        else:
            k_speech_end = max(0, k_star - timespeak_pre_ticks)
        lo = max(k_speech_end, k_star - timespeak_pre_ticks)
        for k in range(lo, k_star):
            dist = k_star - k  # 1..timespeak_pre_ticks
            w = 1.2 if dist <= 4 else 0.6
            static_prefs.append(TickPreference(tick_positions[k] - 1, wait_id, say_start_id, w, "timespeak_early"))
            covered_wait_ticks.add(k)

    # 3. Candidate wait ticks for online reference-model hard-negative mining
    mine_wait_ticks: list[int] = []
    for k in range(n_ticks):
        if k in action_ticks or k in covered_wait_ticks:
            continue
        mine_wait_ticks.append(k)

    return static_prefs, mine_wait_ticks


def mine_hard_wait_preferences(
    slice_name: str,
    mine_wait_ticks: list[int],
    tick_positions: list[int],
    ref_wait_logits: list[float],
    ref_say_logits: list[float],
    ref_call_logits: list[float],
    *,
    wait_id: int,
    say_start_id: int,
    call_open_id: int,
) -> list[TickPreference]:
    """Select the top-K wait ticks where the reference model is most tempted to false-trigger."""
    if not mine_wait_ticks:
        return []

    top_k_by_slice = {
        "hard_neg": 4,
        "cuespeak": 3,
        "timespeak": 2,
        "general_qa": 2,
        "delegate_bg": 2,
    }
    k_limit = top_k_by_slice.get(slice_name, 2)
    scored: list[tuple[float, int, int]] = []
    for tick_idx in mine_wait_ticks:
        l_idx = tick_positions[tick_idx] - 1
        w_log = ref_wait_logits[l_idx]
        s_log = ref_say_logits[l_idx]
        c_log = ref_call_logits[l_idx]
        if s_log >= c_log:
            margin = s_log - w_log
            rej_id = say_start_id
        else:
            margin = c_log - w_log
            rej_id = call_open_id
        scored.append((margin, l_idx, rej_id))

    scored.sort(key=lambda item: item[0], reverse=True)
    mined: list[TickPreference] = []
    for margin, l_idx, rej_id in scored[:k_limit]:
        # Upweight ticks where ref actually false-triggered (margin > 0)
        weight = 1.5 if margin > 0.0 else 0.8
        mined.append(TickPreference(l_idx, wait_id, rej_id, weight, "hard_neg_mine"))
    return mined
