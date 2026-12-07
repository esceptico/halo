"""Unit tests for the Halo 200 ms raw-audio SFT data compiler and deterministic evaluator."""

from __future__ import annotations

import tempfile
from pathlib import Path

from competition.audio_sft.eval_metrics import content_matches, parse_action, score_predictions
from competition.audio_sft.scenarios import build_scenario_specs
from competition.audio_sft.tick_compiler import (
    compile_clip_to_messages,
    slice_wav_to_ticks,
    time_to_tick,
    write_wav_pcm16,
)


def test_disjoint_train_eval_specs() -> None:
    train, ev = build_scenario_specs()
    assert len(train) == 185
    assert len(ev) == 60
    assert {r["speaker"] for r in train}.isdisjoint({r["speaker"] for r in ev})
    assert {r["system_prompt"] for r in train}.isdisjoint({r["system_prompt"] for r in ev})


def test_slice_and_compile_arrow_safe() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        wav_path = Path(tmp) / "clip.wav"
        # 0.5 seconds of silence at 16 kHz = 8000 int16 samples -> 3 ticks (0.6 s zero-padded)
        write_wav_pcm16(wav_path, b"\x00\x00" * 8000, sample_rate=16_000)
        ticks = slice_wav_to_ticks(wav_path, Path(tmp) / "ticks", tick_ms=200)
        assert len(ticks) == 3

        rec = {
            "clip_id": "test_001",
            "split": "train",
            "slice": "delegate_bg",
            "system_prompt": "Test prompt.",
            "events": [
                {"t": 0.2, "action": "<delegate> check weather"},
                {"t": 0.4, "action": "<say> It is sunny."},
            ],
            "bg_injections": [{"t": 0.4, "text": "[bg] Sunny 22C"}],
        }
        compiled = compile_clip_to_messages(rec, ticks, tick_ms=200)
        msgs = compiled["messages"]
        assert len(msgs) == 1 + 2 * 3
        # Arrow-safe: every content field is a list of dicts
        for m in msgs:
            assert isinstance(m["content"], list)
            for part in m["content"]:
                assert isinstance(part, dict)
        assert msgs[2]["content"][0]["text"] == "<wait>"
        assert msgs[4]["content"][0]["text"] == "<delegate> check weather"
        assert msgs[5]["content"][1]["text"] == "[bg] Sunny 22C"
        assert msgs[6]["content"][0]["text"] == "<say> It is sunny."


def test_parse_action_and_scoring() -> None:
    assert parse_action("<wait>") == ("wait", "")
    assert parse_action("<say> Paris.") == ("say", "Paris.")
    assert parse_action("<delegate> check weather") == ("delegate", "check weather")
    assert parse_action("<thought>hmm</thought><say> Oslo.") == ("say", "Oslo.")
    assert parse_action("Hello there!") == ("invalid", "Hello there!")
    assert content_matches("The capital is Oslo.", ["oslo"])
    assert time_to_tick(0.4) == 2

    eval_records = [
        {"clip_id": "hn1", "slice": "hard_neg"},
        {
            "clip_id": "qa1",
            "slice": "general_qa",
            "target_t": 1.0,
            "window_min_t": 0.8,
            "window_max_t": 2.0,
            "expected_keywords": ["oslo"],
        },
        {
            "clip_id": "ts1",
            "slice": "timespeak",
            "target_t": 3.0,
            "window_min_t": 2.6,
            "window_max_t": 4.0,
            "expected_keywords": ["vienna"],
        },
    ]
    preds = {
        "hn1": [{"tick": 0, "text": "<wait>"}, {"tick": 1, "text": "<wait>"}],
        "qa1": [{"tick": 4, "text": "<wait>"}, {"tick": 5, "text": "<say> Oslo."}],
        "ts1": [{"tick": 14, "text": "<wait>"}, {"tick": 15, "text": "<say> Vienna."}],
    }
    res = score_predictions(eval_records, preds, tick_ms=200)
    s = res["summary"]
    assert s["hard_neg_false_trigger_rate"] == 0.0
    assert s["general_qa_joint_acc"] == 1.0
    assert s["timespeak_joint_acc"] == 1.0
    assert s["trigger_f1"] == 1.0
    assert s["overall_clip_pass_rate"] == 1.0
