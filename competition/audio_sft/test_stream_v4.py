"""Mechanical regression tests for tick-independent streaming and eval_v2."""

from __future__ import annotations

import struct

import pytest

from competition.audio_sft.eval_metrics_v2 import score_predictions
from competition.audio_sft.stream_compiler import (
    AUDIO_BOS_TOKEN_ID,
    AUDIO_TOKEN_ID,
    build_stream_sequence,
    iter_stream_audio,
    resolve_stream_special_ids,
    stream_event_tick,
)
from competition.audio_sft.test_stream_v3 import _StubTokenizer
from competition.audio_sft.tick_compiler import write_wav_pcm16


def _example(subtype, *, slice_name="delegate_bg", events=(), bg=(), **fields):
    return {
        "clip_id": subtype,
        "slice": slice_name,
        "sub_slice": subtype,
        "n_frames": 32_000,
        "window_min_t": 0.2,
        "window_max_t": 0.5,
        "events": [{"t": t, "action": a} for t, a in events],
        "bg_injections": [{"t": t, "text": text} for t, text in bg],
        **fields,
    }


def _compile(rec):
    tok = _StubTokenizer()
    wait_id, nl_id = resolve_stream_special_ids(tok)
    seq = build_stream_sequence(rec, tok, [AUDIO_BOS_TOKEN_ID], wait_id, nl_id, wait_weight=0.4)
    return seq, tok


def test_full_wav_sample_alignment_and_partial_pad(tmp_path):
    path = tmp_path / "full.wav"
    samples = list(range(-3200, 3201))
    write_wav_pcm16(path, struct.pack(f"<{len(samples)}h", *samples))
    rec = _example("full", wav_path=str(path), n_frames=len(samples))
    frames = list(iter_stream_audio(rec))
    assert len(frames) == 3
    assert all(len(frame) == 3200 for frame in frames)
    assert frames[0] == [x / 32768.0 for x in samples[:3200]]
    assert frames[1] == [x / 32768.0 for x in samples[3200:6400]]
    assert frames[2] == [3200 / 32768.0] + [0.0] * 3199
    assert [stream_event_tick(rec, t) for t in (0.0, 0.19999, 0.2, 0.20001, 0.4)] == [0, 0, 0, 1, 1]
    assert stream_event_tick({"tick_paths": ["a", "b"]}, 0.2) == 1
    seq, _ = _compile(rec)
    assert seq["input_ids"].count(AUDIO_BOS_TOKEN_ID) == 1
    assert seq["input_ids"].count(AUDIO_TOKEN_ID) == seq["n_audio_tokens"] == 15


@pytest.mark.parametrize(
    "subtype, acts, backgrounds",
    [
        ("no_cue", [], []),
        ("stale_bg", [], [(0.25, "[bg] old result")]),
        ("cancel", [(0.2, "<delegate> task A"), (0.6, "<delegate> cancel task A")], [(0.8, "[bg] late A")]),
        (
            "revise",
            [
                (0.2, "<delegate> task A"),
                (0.6, "<delegate> cancel task A"),
                (1.0, "<delegate> task B"),
                (1.6, "<say> result B"),
            ],
            [(0.8, "[bg] late A"), (1.4, "[bg] result B")],
        ),
    ],
)
def test_compiler_preserves_actions_and_masks_background(subtype, acts, backgrounds):
    seq, tok = _compile(_example(subtype, events=acts, bg=backgrounds))
    assert seq["n_wait_tokens"] == 10 - len(acts)
    labels = [label for label, supervised in zip(seq["labels"], seq["is_action_mask"], strict=False) if supervised]
    assert labels == [token for _, action in acts for token in tok.encode(action) + tok.encode("\n")]
    bg = tok.encode("[bg]")[0]
    indexes = [i for i, token in enumerate(seq["input_ids"]) if token == bg]
    assert len(indexes) == len(backgrounds)
    for i, (_, text) in zip(indexes, backgrounds, strict=False):
        bg_len = len(tok.encode("\n" + text + "\n"))
        assert seq["labels"][i - 1 : i - 1 + bg_len] == [-100] * bg_len
        assert seq["loss_weights"][i - 1 : i - 1 + bg_len] == [0.0] * bg_len


def _trace(rec, actions):
    return {rec["clip_id"]: [{"tick": i, "text": actions.get(i, "<wait>")} for i in range(10)]}


def test_scorer_uses_end_of_tick_and_requires_numeric_value():
    rec = _example(
        "delay", slice_name="timespeak", events=[(0.39994, "<say> 1250")], window_min_t=0.398, window_max_t=0.499
    )
    res = score_predictions([rec], _trace(rec, {1: "<say> 1,250"}))["per_clip"][0]
    assert res["first_say_t"] == 0.4 and res["passed"]
    assert score_predictions([rec], _trace(rec, {0: "<say> 1,250"}))["per_clip"][0]["early"]
    assert not score_predictions([rec], _trace(rec, {1: "<say> 12,500"}))["per_clip"][0]["passed"]


def test_scorer_checks_revise_order_wrong_entity_and_negatives():
    rec = _example(
        "revise",
        events=[
            (0.2, "<delegate> task A"),
            (0.6, "<delegate> cancel task A"),
            (1.0, "<delegate> task B"),
            (1.6, "<say> result B"),
        ],
        bg=[(0.8, "[bg] late A"), (1.4, "[bg] result B")],
    )
    correct = {0: "<delegate> task A", 2: "<delegate> cancel task A", 4: "<delegate> task B", 7: "<say> result B"}
    assert score_predictions([rec], _trace(rec, correct))["summary"]["pass_rate"] == 1
    assert score_predictions([rec], _trace(rec, {**correct, 4: "<delegate> task A"}))["summary"]["pass_rate"] == 0
    assert score_predictions([rec], _trace(rec, {**correct, 2: "<wait>"}))["summary"]["pass_rate"] == 0
    for sub, group in [("stale_bg", "delegate_bg"), ("no_cue", "cuespeak"), ("real", "hard_neg")]:
        negative = _example(sub, slice_name=group)
        assert score_predictions([negative], _trace(negative, {}))["summary"]["strict_restraint_rate"] == 1
        assert (
            score_predictions([negative], _trace(negative, {1: "<say> hello"}))["summary"]["false_trigger_rate"] == 1
        )


def test_feature_extractor_count_matches_audio_placeholders(tmp_path):
    transformers = pytest.importorskip("transformers")
    np = pytest.importorskip("numpy")
    try:
        processor = transformers.AutoProcessor.from_pretrained("google/gemma-4-12B-it", local_files_only=True)
    except OSError:
        pytest.skip("Gemma 4 Unified processor is not cached")
    path = tmp_path / "unaligned.wav"
    write_wav_pcm16(path, b"\x00\x01" * 3201)
    rec = _example("actual_features", wav_path=str(path), n_frames=3201)
    frames = np.asarray(list(iter_stream_audio(rec)), dtype=np.float32)
    fe = processor.feature_extractor
    seq, _ = _compile(rec)
    full = fe([frames.reshape(-1)], sampling_rate=16_000, return_tensors="np")
    assert full["input_features_mask"].sum() == seq["input_ids"].count(AUDIO_TOKEN_ID)
    for frame in frames:
        result = fe([frame], sampling_rate=16_000, return_tensors="np")
        assert result["input_features_mask"].sum() == 5
