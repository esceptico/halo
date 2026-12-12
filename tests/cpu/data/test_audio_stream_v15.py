#!/usr/bin/env python3
"""Training-only contrasts for grounded handoffs, withdrawal, overlap and unanswered jobs."""

import hashlib
import json
from copy import deepcopy

import numpy as np
import pytest
import yaml

from competition.audio_sft import build_dataset_v15 as builder
from competition.audio_sft.build_dataset_v15 import V15, revise
from competition.audio_sft.gemma_tool_parser import format_gemma_tool_call, format_gemma_tool_response
from competition.audio_sft.stream_compiler import SINGLE_TOOL_DECLARATIONS
from competition.audio_sft.tick_compiler import SAMPLE_RATE, write_wav_pcm16
from competition.audio_sft.voice_session import CANCEL, decode_action


def _call(query):
    return format_gemma_tool_call("delegate", {"query": query})


def _receipt(t, text, **extra):
    return {"t": t, "text": format_gemma_tool_response("delegate", {"result": text, **extra})}


def _clip(group_id, first="search", kind="2call_chain"):
    return {
        "clip_id": "a_training_take",
        "split": "train",
        "slice": "delegate_complex",
        "sub_slice": kind,
        "group_id": group_id,
        "stream_format": "v4",
        "tool_declarations": list(SINGLE_TOOL_DECLARATIONS),
        "wav_path": "/mnt/data/halo_audio_v12_v2/source.wav",
        "n_frames": SAMPLE_RATE * 16,
        "duration_s": 16,
        "events": [{"t": 3.0, "action": _call(first)}, {"t": 12.4, "action": "<say> Found it."}],
        "bg_injections": [_receipt(12, "Found it.")],
    }


def _revise(row, pcm=None, *, new_detector=lambda: lambda frame: False):
    if pcm is None:
        pcm = bytes(2 * row["n_frames"])
    return revise(row, pcm, new_detector=new_detector)


@pytest.mark.parametrize(
    ("script", "leaked", "required"),
    [
        ("chain_inv_pay_v1", "INV-412", ("ACC-301", "unpaid", "open one")),
        ("chain_svc_restart", "POOL-VE-02", ("if error rate is high", "us-west-2", "gracefully")),
        ("chain_ship_return_v1", "RMA-209", ("SHP-5521", "if it was delivered", "wrong size")),
        ("chain3_inv_pay_email_v1", "RCP-510", ("ACC-740", "receipt code", "finance")),
        ("chain3_hotel_book_note", "BK-334", ("Montreal", "top option", "travel notebook")),
    ],
)
def test_dispatch_cannot_depend_on_future_result(script, leaked, required):
    row = _clip("v12v2_mp:" + script, "use " + leaked)
    row["bg_injections"] = [_receipt(12, leaked)]
    old = deepcopy(row)
    first, _ = _revise(row)
    assert old == row
    row["bg_injections"] = [_receipt(12, "Different receipt")]
    second, _ = _revise(row)
    assert first["events"][0] == second["events"][0]
    query = decode_action(first["events"][0]["action"])["tool_args"]["query"]
    assert leaked not in query and all(word in query for word in required)
    assert first["bg_injections"] == old["bg_injections"]


def test_parallel_prices_stay_with_their_tickers_even_if_the_second_lookup_finishes_first():
    row = _clip("v12v2_mp:par_two_stocks_v2", "check AMZN and META", "2tool_parallel")
    row["events"][-1]["action"] = "<say> AMZN is trading at $204.20 and META is at $589.10."
    row["bg_injections"] = [_receipt(12, "{price_usd:589.1} | {price_usd:204.2}")]
    revised, _ = _revise(row)
    dispatch = deepcopy(revised["events"][0])
    builder._link_results(revised)
    assert revised["events"][0] == dispatch
    assert revised["bg_injections"] == [
        _receipt(
            revised["events"][-1]["t"],
            '[{"tool":"lookup_stock","args":{"ticker":"AMZN"},"result":{"price_usd":204.2}},'
            '{"tool":"lookup_stock","args":{"ticker":"META"},"result":{"price_usd":589.1}}]',
        )
    ]


@pytest.mark.parametrize("damage", ["missing", "duplicate", "wrong_answer"])
def test_linking_refuses_unverified_results(damage):
    row = _clip("v12v2_mp:par_two_stocks", kind="2tool_parallel")
    row["events"][-1]["action"] = "<say> AMZN is trading at $204.20 and META is at $589.10."
    parts = ["{price_usd:204.2}", "{price_usd:589.1}"]
    if damage == "missing":
        parts.pop()
    elif damage == "duplicate":
        parts.append(parts[-1])
    else:
        row["events"][-1]["action"] = "<say> AMZN is trading at $589.10."
    row["bg_injections"] = [_receipt(12, " | ".join(parts))]
    with pytest.raises(ValueError, match="Unmatched operation"):
        builder._link_results(row)


def test_unreliable_take_is_excluded_and_non_training_rows_refused():
    row = _clip("v12v2_mp:chain_ship_return")
    assert _revise(row) is None
    row["split"] = "eval"
    with pytest.raises(ValueError, match="split"):
        _revise(row)


@pytest.mark.parametrize("suffix", ["", "_v1", "_v2"])
def test_reserved_scripts_exclude_all_takes(suffix):
    assert _revise(_clip("v12v2_slow:slow_pending_only_3" + suffix)) is None
    assert _revise(_clip("v12v2_slow:slow_pending_only_30" + suffix)) is not None
    assert _revise(_clip("v14_sc:greet_5" + suffix)) is None
    assert _revise(_clip("v12v2_wake_positive:wake_1" + suffix)) is None
    assert _revise(_clip("v12v2_wake_positive:wake_10" + suffix)) is not None


def test_a_cancel_or_update_requires_an_existing_request():
    for query in [CANCEL, CANCEL + "; new task", "update previous request: change date"]:
        with pytest.raises(ValueError, match="No request"):
            _revise(_clip("v12v2_mp:another", first=query))
    with pytest.raises(ValueError, match="unanswered"):
        _revise(_clip("v12v2_slow:unknown", kind="pending_wait_only"))
    with pytest.raises(ValueError, match="replacement request"):
        _revise(_clip("v12v2_bi:unknown", kind="redirect"))


def test_cancel_only_replaces_speech_and_labels_together():
    row = _clip("v12v2_bi:bi_fare_bos_nyc_v1", "search fares")
    row["slice"] = "delegate_barge_in"
    row["events"].insert(1, {"t": 10.0, "action": _call(CANCEL + "; new search")})
    row["bg_injections"].insert(0, _receipt(10.6, "old answer", stale=True))
    pcm = np.zeros(row["n_frames"], dtype="<i2")
    pcm[6 * SAMPLE_RATE : 7 * SAMPLE_RATE] = 17
    pcm[8 * SAMPLE_RATE : 9 * SAMPLE_RATE] = 99
    edited, audio = _revise(row, pcm.tobytes())
    assert edited["sub_slice"] == "cancel_only"
    assert edited["events"][0] == row["events"][0]
    assert edited["events"][1]["action"] == _call(CANCEL)
    assert len(edited["events"]) == 2 and not edited["bg_injections"]
    assert 7.04 < edited["events"][1]["t"] < edited["duration_s"]
    assert len(audio) == 2 * edited["n_frames"] < pcm.nbytes
    assert max(np.frombuffer(audio, dtype="<i2")) == 17
    assert edited["wav_path"].startswith(str(V15))
    row["group_id"] = "v12v2_bi:bi_fare_bos_nyc_v2"
    redirect, original = _revise(row, pcm.tobytes())
    assert original == pcm.tobytes()
    assert redirect["events"][:2] == row["events"][:2]
    assert redirect["bg_injections"] == [row["bg_injections"][1]]


def test_result_during_speech_does_not_displace_the_foreground_answer():
    row = _clip("v12v2_del:del_chat_1", kind="with_chat")
    row["slice"] = "delegate_async_chat"
    row["events"][1:1] = [{"t": 3.2, "action": "<say> Checking."}, {"t": 9, "action": "<say> Four."}]
    pcm = np.zeros(row["n_frames"], dtype="<i2")
    pcm[6 * SAMPLE_RATE : 6 * SAMPLE_RATE + 3200] = 111
    early, _ = _revise(row, pcm.tobytes())
    assert early["worker_ready_s"] == 6.2
    assert early["bg_injections"][0]["t"] == early["events"][-1]["t"] == 10
    assert early["events"][:-1] == row["events"][:-1]
    assert early["events"][-1]["t"] >= 10
    row["group_id"] += "_v2"
    late, audio = _revise(row, pcm.tobytes())
    assert audio.startswith(pcm.tobytes())
    assert late["events"][:-1] == early["events"][:-1]
    assert 33 < late["worker_ready_s"] == late["bg_injections"][0]["t"] == late["events"][-1]["t"]
    assert late["events"][-1]["t"] < late["duration_s"]


def test_speech_resets_the_quiet_window_even_after_the_worker_finishes():
    row = _clip("v12v2_mp:chain_inv_pay")
    ready, _ = _revise(row)
    available = ready["worker_ready_s"]
    active_tick = round(available * 5)
    frames = iter(range(1, 81))
    held, _ = _revise(row, new_detector=lambda: lambda frame: next(frames) == active_tick)
    assert held["worker_ready_s"] == available
    assert held["events"][-1]["t"] == held["bg_injections"][0]["t"] == available + 1
    with pytest.raises(ValueError, match="No quiet opening"):
        _revise(row, new_detector=lambda: lambda frame: True)


@pytest.mark.parametrize("suffix", ["", "_v1", "_v2"])
def test_pending_audio_never_invents_a_result(suffix):
    row = _clip("v12v2_slow:slow_pending_only_2" + suffix, kind="pending_wait_only")
    row["events"].pop()
    row["bg_injections"] = []
    pending, audio = _revise(row)
    assert pending["events"] == row["events"] and not pending["bg_injections"]
    assert "worker_ready_s" not in pending
    assert len(audio) == 2 * pending["n_frames"] >= 2 * row["n_frames"]
    if suffix == "_v2":
        assert len(audio) > 60 * SAMPLE_RATE


def test_release_checks_inherited_pcm_even_when_manifests_match(tmp_path, monkeypatch):
    source = tmp_path / "original"
    monkeypatch.setattr(builder, "V14", source)
    wav = source / "take.wav"
    pcm = bytes(2 * SAMPLE_RATE)
    write_wav_pcm16(wav, pcm)
    train = json.dumps({"wav_path": str(wav)}).encode()
    anchors = b"{}\n"
    release = tmp_path / "derived"
    release.mkdir()
    (release / "train_sft.jsonl").write_bytes(train)
    (release / "plain_general_anchors.jsonl").write_bytes(anchors)
    report = {"source": builder.TRAIN_SHA, "files": builder._files(release), "counts": {"audio": 1}}
    (release / "review.json").write_text(json.dumps(report), encoding="utf-8")
    recordings = {str(wav): hashlib.sha256(pcm).hexdigest()}
    monkeypatch.setattr(builder, "V15_SHA", builder._release_hash(train, anchors, recordings, report))
    assert builder.verify_v15(release) == {"audio": 1}
    altered = {**report, "worker_ready_s": {"job": 0.2}}
    (release / "review.json").write_text(json.dumps(altered), encoding="utf-8")
    with pytest.raises(ValueError, match="timing"):
        builder.verify_v15(release)
    (release / "review.json").write_text(json.dumps(report), encoding="utf-8")
    write_wav_pcm16(wav, b"\x01\x00" + pcm[2:])
    with pytest.raises(ValueError, match="labels, timing or audio"):
        builder.verify_v15(release)


@pytest.mark.parametrize("bad_time", [0, 0.15, 3, 16, 17])
def test_bad_receipt_time_cannot_be_clamped_or_reordered(bad_time):
    row = _clip("v12v2_mp:chain_inv_pay")
    row["bg_injections"][0]["t"] = bad_time
    with pytest.raises(ValueError):
        _revise(row)


def test_both_stages_use_only_v15_and_stack_the_fresh_adapter():
    configs = []
    for stage in ("warmup", "sft"):
        with open(f"examples/sft/gemma4/gemma4-12b-audio-stream-v15-{stage}.yaml", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        assert cfg["dataset"] == [str(V15 / name) for name in ("train_sft.jsonl", "plain_general_anchors.jsonl")]
        assert cfg["output_dir"].startswith(str(V15 / "checkpoints"))
        assert cfg["audio_stream_mode"] and cfg["report_to"] == "none"
        configs.append(cfg)
    assert configs[0]["output_dir"] == configs[1]["audio_stream_base_adapter_path"]
    assert configs[0]["output_dir"] != configs[1]["output_dir"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
