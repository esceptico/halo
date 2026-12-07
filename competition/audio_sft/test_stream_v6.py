"""Single-tool delegate(query) syntax, v4 10k dataset specs, licenses, and TimeSpeak audit."""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path

import pytest

from competition.audio_sft import build_dataset_v2 as v2
from competition.audio_sft import build_dataset_v3 as v3
from competition.audio_sft import build_dataset_v4 as v4
from competition.audio_sft import eval_metrics_v2, versioning
from competition.audio_sft import stream_compiler as stream
from competition.audio_sft.qa_bank_v4 import qa_pairs_v4
from competition.audio_sft.stream_eval_v6 import (
    add_single_tool_trace,
    eval_v3_v6_input,
    frozen_v6_input,
    normalize_single_tool_action,
    project_v6_reference,
)


class ToyTokenizer:
    def encode(self, text, add_special_tokens=False):
        assert not add_special_tokens
        return [ord(c) for c in text]


class ToyProcessor:
    tokenizer = ToyTokenizer()

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        assert not tokenize
        last = messages[1]["content"][0]
        user = last["text"] if last["type"] == "text" else "<|audio|>"
        answer_open = "<|turn>model\n" if add_generation_prompt else ""
        return "<|turn>system\n" + messages[0]["content"][0]["text"] + "<turn|>\n<|turn>user\n" + user + answer_open


def test_single_tool_declaration_has_only_delegate_and_zero_cancel():
    assert len(stream.SINGLE_TOOL_DECLARATIONS) == 1
    decl = stream.SINGLE_TOOL_DECLARATIONS[0]
    assert "declaration:delegate{" in decl
    assert "declaration:cancel" not in decl
    assert "query:{" in decl
    processor = ToyProcessor()
    prefix = stream.build_stream_prefix_ids(processor, v4.SYSTEM["train"], native=True, single_tool=True)
    rendered = "".join(map(chr, prefix[:-1]))
    assert decl in rendered
    assert "declaration:cancel" not in rendered
    assert prefix[-1] == stream.AUDIO_BOS_TOKEN_ID


def test_single_tool_normalizer_accepts_delegate_and_rejects_cancel_and_legacy():
    ok = '<|tool_call>call:delegate{query:<|"|>cancel flight status Iberia six four two<|"|>}<tool_call|>'
    assert normalize_single_tool_action(ok) == "<delegate> cancel flight status Iberia six four two"
    assert normalize_single_tool_action('call:delegate{query:"cancel flight status Iberia six four two"}') == (
        "<delegate> cancel flight status Iberia six four two"
    )
    assert normalize_single_tool_action(
        '<|tool_call>call:cancel{query:<|"|>flight status Iberia six four two<|"|>}<tool_call|>'
    ) == ""
    assert normalize_single_tool_action('call:cancel{query:"flight status Iberia six four two"}') == ""
    assert normalize_single_tool_action("<delegate> lookup weather") == ""
    assert normalize_single_tool_action(".") == "<wait>"
    assert normalize_single_tool_action("<say> Hello.") == "<say> Hello."


def test_single_tool_migration_round_trips_and_matches_eval_v3_cancel():
    v3_cancel_row = {
        "clip_id": "cancel_01",
        "n_frames": 3200 * 6,
        "events": [
            {"t": 0.2, "action": '<|tool_call>call:delegate{query:<|"|>flight status Iberia six four two<|"|>}<tool_call|>'},
            {"t": 0.6, "action": '<|tool_call>call:cancel{query:<|"|>flight status Iberia six four two<|"|>}<tool_call|>'},
        ],
        "bg_injections": [
            {
                "t": 0.8,
                "text": (
                    '<|tool_response>response:delegate{request_id:<|"|>r1<|"|>,result:<|"|>Delayed.<|"|>,'
                    'status:<|"|>completed<|"|>}<tool_response|>'
                ),
                "request_id": "r1",
                "stale": True,
            }
        ],
    }
    migrated = add_single_tool_trace(v3_cancel_row)
    assert migrated["stream_format"] == stream.SINGLE_TOOL_STREAM_FORMAT
    assert not v4.FORBIDDEN_CANCEL_CALL.search(json.dumps(migrated))
    assert migrated["events"][1]["action"] == (
        '<|tool_call>call:delegate{query:<|"|>cancel flight status Iberia six four two<|"|>}<tool_call|>'
    )

    # Check eval_v3 scoring compatibility: gold has call:cancel, v6 prediction emits call:delegate{query:"cancel ..."}
    projected_gold = project_v6_reference(v3_cancel_row)
    pred_norm = normalize_single_tool_action(migrated["events"][1]["action"])
    assert projected_gold["events"][1]["action"] == pred_norm
    assert eval_metrics_v2.delegation_matches(
        pred_norm.removeprefix("<delegate> "),
        projected_gold["events"][1]["action"].removeprefix("<delegate> "),
    )

    # Stream compiler must forbid call:cancel when stream_format == "v4"
    compiled = stream.build_stream_sequence(migrated, ToyTokenizer(), [42], ord("."), ord("\n"), wait_weight=0.25)
    assert compiled["n_wait_tokens"] == 4
    bad_v4 = {**v3_cancel_row, "stream_format": stream.SINGLE_TOOL_STREAM_FORMAT}
    with pytest.raises(ValueError, match="Forbidden call:cancel"):
        stream.build_stream_sequence(bad_v4, ToyTokenizer(), [42], ord("."), ord("\n"), wait_weight=0.25)


def test_text_replay_v4_uses_single_tool_declarations():
    replays = v4.text_replays_v4()
    assert len(replays) == v4.TEXT_REPLAY_COUNT == 1110
    rec = replays[0]
    assert rec["stream_format"] == stream.SINGLE_TOOL_STREAM_FORMAT
    seq = stream.build_text_replay_sequence(rec, ToyProcessor(), action_weight=1.0)
    prompt = "".join(chr(i) for i, label in zip(seq["input_ids"], seq["labels"], strict=True) if label == -100)
    assert stream.SINGLE_TOOL_DECLARATIONS[0] in prompt
    assert "declaration:cancel" not in prompt


def test_eval_input_adapters_do_not_mutate_originals():
    orig_v1 = {
        "system_prompt": "Use `<delegate> <request>` and `[bg]`.",
        "events": [{"t": 1.0, "action": "<delegate> cancel check weather"}],
        "bg_injections": [{"t": 1.5, "text": "[bg] Late result for canceled request: Sunny."}],
    }
    adapted_v1 = frozen_v6_input(orig_v1)
    assert adapted_v1["stream_format"] == stream.SINGLE_TOOL_STREAM_FORMAT
    assert "call:cancel" not in json.dumps(adapted_v1)
    assert orig_v1["events"][0]["action"] == "<delegate> cancel check weather"

    orig_v3 = {
        "system_prompt": v3.SYSTEM["eval"],
        "events": [{"t": 1.0, "action": '<|tool_call>call:cancel{query:<|"|>check weather<|"|>}<tool_call|>'}],
    }
    adapted_v3 = eval_v3_v6_input(orig_v3)
    assert adapted_v3["stream_format"] == stream.SINGLE_TOOL_STREAM_FORMAT
    assert "and cancel to stop" not in adapted_v3["system_prompt"]
    assert orig_v3["system_prompt"] == v3.SYSTEM["eval"]


def test_v4_specs_licenses_qa_disjointness_and_quotas():
    versioning.assert_permissive_licenses(v4.LICENSES)
    specs = v4.build_new_tts_specs()
    assert len(specs) == 6800
    assert Counter(s["slice"] for s in specs) == v4.NEW_TTS_QUOTAS
    assert Counter(s["slice"] for s in specs if s.get("real_stem_role")) == v4.HYBRID_REAL_STEM_QUOTAS
    assert sum(v4.REAL_STEM_POOL_COUNTS.values()) == sum(v4.HYBRID_REAL_STEM_QUOTAS.values()) == 2650
    assert sum(v4.NEW_REAL_HARD_NEG.values()) == 675

    # Zero call:cancel, zero forbidden cups, disjoint voices and cues from eval
    serialized = json.dumps(specs)
    assert not v4.FORBIDDEN_CANCEL_CALL.search(serialized)
    assert not v3.FORBIDDEN_CUPS.search(serialized)
    eval_voices = set(v2.DESIGNS["eval"])
    assert not (set(v4.TRAIN_DESIGNS) & eval_voices)
    eval_cues = set(v2.CUES[-2:])
    assert not (set(v4.V4_CUES) & eval_cues)

    # Check QA bank disjointness against v1/v3 audio + eval pools
    audio_qa = qa_pairs_v4("audio")
    replay_qa = qa_pairs_v4("replay")
    assert len(audio_qa) >= 6000
    assert len(replay_qa) == 1110
    assert {v2.normalize(q) for q, _ in audio_qa}.isdisjoint({v2.normalize(q) for q, _ in replay_qa})

    # If local frozen eval metadata exists in .arden-tmp, check zero text overlap with replay/audio QA
    repo_root = Path(__file__).resolve().parents[2]
    for meta_rel in (".arden-tmp/frozen_v1_meta.jsonl", ".arden-tmp/halo-v5/eval_v3_meta.jsonl"):
        p = repo_root / meta_rel
        if p.exists():
            eval_texts = {
                v2.normalize(t)
                for line in p.read_text(encoding="utf-8").splitlines()
                if line.strip()
                for r in [json.loads(line)]
                for t in [r.get("full_text", ""), *r.get("segments", [])]
                if t
            }
            assert {v2.normalize(q) for q, _ in replay_qa}.isdisjoint(eval_texts)
            assert {v2.normalize(q) for q, _ in audio_qa}.isdisjoint(eval_texts)
            assert {v2.normalize(" ".join(s["segments"])) for s in specs}.isdisjoint(eval_texts)


def test_timespeak_leading_silence_quantization_within_100ms():
    rate = v2.RATE
    for delay_s, _ in v4.V4_DELAYS:
        for base_end in (1.37, 2.83, 4.19, 6.01):
            requested = base_end + delay_s
            leading = (-(round(requested * rate) + 1)) % (rate // 5)
            aligned_end = base_end + leading / rate
            target = round(aligned_end + delay_s, 6)
            boundary = (math.floor(target * 5 + 1e-7) + 1) / 5
            assert boundary >= target
            assert boundary - target <= 0.1 + 1e-6


def test_render_aligned_v4_hybrid_preroll_and_cuespeak(tmp_path: Path):
    np = pytest.importorskip("numpy")

    (tmp_path / "wavs").mkdir()
    rate = v2.RATE
    tone = (0.2 * np.sin(2 * math.pi * 440 * np.arange(int(rate * 1.5), dtype=np.float32) / rate)).astype(np.float32)
    stem_audio = (0.15 * np.sin(2 * math.pi * 330 * np.arange(int(rate * 2.0), dtype=np.float32) / rate)).astype(
        np.float32
    )
    stem_meta = {
        "source": v2.AMI,
        "source_audio_id": f"{v2.AMI}:utt_001",
        "speaker_ids": [f"{v2.AMI}:spk_train_99"],
        "text": "Wait, let's check the slides from yesterday.",
    }

    specs = v4.build_new_tts_specs()
    ts_spec = next(s for s in specs if s["slice"] == "timespeak" and s["real_stem_role"] == "preroll")
    ts_words = [
        [{"word": "wait", "start": 0.0, "end": 1.2}],
        [{"word": "question", "start": 0.0, "end": 1.13}],
    ]
    ts_row = v4.render_aligned_v4(
        ts_spec, [tone, tone], ts_words, tmp_path, stem_meta, stem_audio, wav_root=tmp_path, source_revision="rev1"
    )
    ts_migrated = add_single_tool_trace(ts_row)
    assert ts_migrated["real_stem_source"] == v2.AMI
    assert f"{v2.AMI}:spk_train_99" in ts_migrated["speaker_ids"]
    target = float(ts_migrated["events"][0]["t"])
    aligned_end = float(ts_migrated["words"][-1]["end"])
    scheduled = aligned_end + float(ts_migrated["delay_s"])
    emitted = (stream.stream_event_tick(ts_migrated, target) + 1) / 5
    assert abs(scheduled - target) <= 1 / rate
    assert abs(emitted - scheduled) <= 0.100001

    cs_spec = next(
        s for s in specs if s["slice"] == "cuespeak" and s["real_stem_role"] == "middle_distractor" and s["actions"]
    )
    cue_words = [
        {"word": w, "start": 0.1 * i, "end": 0.1 * (i + 1)}
        for i, w in enumerate(cs_spec["cue"].split())
    ]
    cs_row = v4.render_aligned_v4(
        cs_spec,
        [tone, tone[: int(rate * 0.8)]],
        [[{"word": "question", "start": 0.0, "end": 1.2}], cue_words],
        tmp_path,
        stem_meta,
        stem_audio,
        wav_root=tmp_path,
        source_revision="rev1",
    )
    assert cs_row["real_stem_role"] == "middle_distractor"
    assert cs_row["real_stem_source"] == v2.AMI
    assert cs_row["events"][0]["action"].startswith("<say> ")

