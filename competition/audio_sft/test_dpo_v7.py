"""Unit tests for tick-boundary DPO preference construction, mining, and tick alignment."""

from __future__ import annotations

from collections import Counter

from competition.audio_sft import build_dataset_v2 as v2
from competition.audio_sft import dpo_pairs
from competition.audio_sft import stream_compiler as stream


class ToyTokenizer:
    def encode(self, text, add_special_tokens=False):
        assert not add_special_tokens
        return [ord(c) for c in text]


def test_stream_compiler_tick_positions_match_exact_action_start_tokens():
    rec = {
        "clip_id": "ts_pos_check",
        "slice": "timespeak",
        "stream_format": stream.SINGLE_TOOL_STREAM_FORMAT,
        "n_frames": 3200 * 10,
        "words": [{"word": "hi", "start": 0.0, "end": 0.4}],
        "delay_s": 1.0,
        "events": [{"t": 1.4, "action": "<say> Hi there."}],
        "bg_injections": [],
    }
    seq = stream.build_stream_sequence(rec, ToyTokenizer(), [99, 100], ord("."), ord("\n"), wait_weight=0.35)
    assert len(seq["tick_positions"]) == 10
    # Tick 6 corresponds to t=1.4 (ceil(1.4*5)-1 = 6) -> `<say> Hi there.` starts with ord("<")
    for k, pos in enumerate(seq["tick_positions"]):
        if k == 6:
            assert seq["input_ids"][pos] == ord("<")
            assert seq["labels"][pos] == ord("<")
            assert seq["is_action_mask"][pos] is True
        else:
            assert seq["input_ids"][pos] == ord(".")
            assert seq["is_wait_mask"][pos] is True


def test_timespeak_static_preferences_suppress_early_window_and_anchor_target():
    rec = {
        "clip_id": "ts_01",
        "slice": "timespeak",
        "sub_slice": "delayed_answer",
        "n_frames": 3200 * 20,
        "words": [{"word": "end", "start": 0.8, "end": 1.0}],  # speech ends at tick 4 (1.0s)
        "delay_s": 2.0,
        "events": [{"t": 3.0, "action": "<say> Four."}],  # target tick 14 (3.0s)
        "bg_injections": [],
    }
    seq = stream.build_stream_sequence(rec, ToyTokenizer(), [1, 2, 3], ord("."), ord("\n"))
    wait_id, say_id, call_id = ord("."), ord("<"), 48
    static_prefs, mine_ticks = dpo_pairs.build_static_tick_preferences(
        rec,
        seq["tick_positions"],
        wait_id=wait_id,
        say_start_id=say_id,
        call_open_id=call_id,
        timespeak_pre_ticks=6,
    )
    by_kind = Counter(p.kind for p in static_prefs)
    assert by_kind["positive_trigger"] == 1
    assert by_kind["timespeak_early"] == 6  # ticks 8..13 (1..6 ticks before tick 14)

    pos_pref = next(p for p in static_prefs if p.kind == "positive_trigger")
    assert pos_pref.logit_idx == seq["tick_positions"][14] - 1
    assert (pos_pref.chosen_id, pos_pref.rejected_id) == (say_id, wait_id)

    early_logits = {p.logit_idx for p in static_prefs if p.kind == "timespeak_early"}
    assert early_logits == {seq["tick_positions"][k] - 1 for k in range(8, 14)}
    assert all((p.chosen_id, p.rejected_id) == (wait_id, say_id) for p in static_prefs if p.kind == "timespeak_early")
    assert 14 not in mine_ticks and all(k not in mine_ticks for k in range(8, 14))


def test_online_hard_negative_mining_picks_highest_false_trigger_risk_ticks():
    tick_positions = [10, 20, 30, 40, 50, 60]
    mine_ticks = [0, 1, 2, 3, 4, 5]
    n_len = 65
    ref_w = [5.0] * n_len
    ref_s = [0.0] * n_len
    ref_c = [-1.0] * n_len
    # Simulate strong false-trigger temptation on tick 2 (say > wait) and tick 4 (call > wait)
    ref_s[tick_positions[2] - 1] = 7.0
    ref_c[tick_positions[4] - 1] = 6.5
    ref_s[tick_positions[1] - 1] = 4.2
    ref_s[tick_positions[5] - 1] = 3.0

    mined = dpo_pairs.mine_hard_wait_preferences(
        "hard_neg",
        mine_ticks,
        tick_positions,
        ref_w,
        ref_s,
        ref_c,
        wait_id=1,
        say_start_id=2,
        call_open_id=3,
    )
    assert len(mined) == 4
    assert [p.logit_idx for p in mined] == [
        tick_positions[2] - 1,
        tick_positions[4] - 1,
        tick_positions[1] - 1,
        tick_positions[5] - 1,
    ]
    assert mined[0].rejected_id == 2 and mined[0].weight == 1.5  # actual false trigger
    assert mined[1].rejected_id == 3 and mined[1].weight == 1.5  # actual delegate false trigger
    assert mined[2].rejected_id == 2 and mined[2].weight == 0.8  # near miss


def test_stratified_dpo_sampler_balances_delays_and_prioritizes_real_hard_negs():
    records = []
    for i in range(100):
        records.append({"clip_id": f"ts_{i}", "slice": "timespeak", "delay_s": [1.0, 2.0, 4.0, 5.0][i % 4]})
    for i in range(60):
        src = v2.OPEN_YAP if i < 20 else (v2.AMI if i < 40 else v2.DESIGN)
        records.append({"clip_id": f"hn_{i}", "slice": "hard_neg", "source": src})
    for sl in ("cuespeak", "general_qa", "delegate_bg", "text_replay"):
        for i in range(30):
            records.append({"clip_id": f"{sl}_{i}", "slice": sl})

    quotas = {"timespeak": 20, "hard_neg": 25, "cuespeak": 10, "general_qa": 10, "delegate_bg": 10, "text_replay": 5}
    sampled = dpo_pairs.select_stratified_dpo_records(records, quotas=quotas, seed=42)
    assert Counter(r["slice"] for r in sampled) == quotas
    ts_delays = Counter(r["delay_s"] for r in sampled if r["slice"] == "timespeak")
    assert set(ts_delays.values()) == {5}  # perfectly balanced across all 4 delays
    hn_real = sum(r["source"] in (v2.OPEN_YAP, v2.AMI) for r in sampled if r["slice"] == "hard_neg")
    assert hn_real == 20  # 80% real speech in hard_neg
