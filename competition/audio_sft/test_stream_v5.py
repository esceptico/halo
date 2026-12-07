"""Native Gemma 4 token syntax, masks, legacy projection, and v3 data audits."""

from __future__ import annotations

import pytest

from competition.audio_sft import build_dataset_v2 as v2
from competition.audio_sft import build_dataset_v3 as data
from competition.audio_sft import stream_compiler as stream
from competition.audio_sft.stream_eval_v5 import frozen_native_input, normalize_native_action, project_native_reference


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


def test_native_declarations_exact_and_only_native():
    assert stream.TOOL_DECLARATIONS == (
        '<|tool>declaration:delegate{description:<|"|>Start background work.<|"|>,parameters:{properties:{query:{description:<|"|>The background request.<|"|>,type:<|"|>STRING<|"|>}},required:[<|"|>query<|"|>],type:<|"|>OBJECT<|"|>}}<tool|>',
        '<|tool>declaration:cancel{description:<|"|>Cancel an active background task.<|"|>,parameters:{properties:{query:{description:<|"|>The background request to cancel.<|"|>,type:<|"|>STRING<|"|>}},required:[<|"|>query<|"|>],type:<|"|>OBJECT<|"|>}}<tool|>',
    )
    processor = ToyProcessor()
    with_tools = stream.build_stream_prefix_ids(processor, data.SYSTEM["train"], native=True)
    without_tools = stream.build_stream_prefix_ids(processor, data.SYSTEM["train"])
    assert "".join(stream.TOOL_DECLARATIONS) in "".join(map(chr, with_tools[:-1]))
    assert "<|tool>" not in "".join(map(chr, without_tools[:-1]))
    assert with_tools[-1] == without_tools[-1] == stream.AUDIO_BOS_TOKEN_ID


def test_native_actions_round_trip_and_mask_worker_response():
    old = {
        "clip_id": "work",
        "n_frames": 3200 * 5,
        "events": [
            {"t": 0.2, "action": "<delegate> lookup weather"},
            {"t": 0.4, "action": "<delegate> cancel lookup weather"},
        ],
        "bg_injections": [{"t": 0.6, "text": "[bg] Late result for canceled request: Cloudy."}],
    }
    new = data.add_native_trace(old)
    assert new["events"][0]["action"] == '<|tool_call>call:delegate{query:<|"|>lookup weather<|"|>}<tool_call|>'
    assert new["events"][1]["action"] == '<|tool_call>call:cancel{query:<|"|>lookup weather<|"|>}<tool_call|>'
    assert new["bg_injections"][0]["text"] == (
        '<|tool_response>response:delegate{request_id:<|"|>r1<|"|>,result:<|"|>Cloudy.<|"|>,'
        'status:<|"|>completed<|"|>}<tool_response|>'
    )
    assert new["bg_injections"][0]["stale"]
    assert project_native_reference(new)["events"] == old["events"]
    assert normalize_native_action('call:cancel{query:"lookup weather"}') == "<delegate> cancel lookup weather"
    assert normalize_native_action('<|tool_call>call:delegate{query:<|"|>lookup weather<|"|>}') == ""
    assert normalize_native_action("<delegate> lookup weather") == ""
    assert normalize_native_action(".") == "<wait>"
    with pytest.raises(ValueError, match="Invalid Gemma"):
        stream.native_tool_call("delegate", 'bad <|"|> marker')
    compiled = stream.build_stream_sequence(new, ToyTokenizer(), [42], ord("."), ord("\n"), wait_weight=0.4)
    visible = "".join(chr(t) if t != stream.AUDIO_TOKEN_ID else "~" for t in compiled["input_ids"])
    for entry, supervised in [(e["action"], True) for e in new["events"]] + [(new["bg_injections"][0]["text"], False)]:
        start = visible.index(entry)
        idx = slice(start, start + len(entry))
        assert compiled["is_action_mask"][idx] == [supervised] * len(entry)
        assert compiled["labels"][idx] == ([ord(c) for c in entry] if supervised else [-100] * len(entry))
        assert compiled["loss_weights"][idx] == [float(supervised)] * len(entry)
    assert compiled["n_wait_tokens"] == 3
    assert compiled["n_audio_tokens"] == 25


def test_frozen_native_input_does_not_mutate_record():
    legacy = {
        "system_prompt": "Use `<delegate> <request>` and `[bg]`.",
        "events": [{"t": 1, "action": "<delegate> do work"}],
        "bg_injections": [{"t": 2, "text": "[bg] Done"}],
    }
    migrated = frozen_native_input(legacy)
    assert "native delegate call" in migrated["system_prompt"]
    assert migrated["bg_injections"][0]["request_id"] == "r1"
    assert legacy["events"][0]["action"] == "<delegate> do work"
    assert legacy["bg_injections"][0]["text"] == "[bg] Done"


def test_text_replay_has_no_audio_and_only_answer_supervision():
    record = {"system_prompt": data.SYSTEM["train"], "full_text": "What makes fog?", "answer": "Suspended droplets."}
    seq = stream.build_text_replay_sequence(record, ToyProcessor(), action_weight=1.0)
    assert seq["n_audio_tokens"] == seq["n_wait_tokens"] == 0
    assert "".join(chr(i) for i in seq["labels"] if i != -100) == "<say> Suspended droplets.<turn|>"
    assert not any(seq["mm_token_type_ids"])
    prompt = "".join(chr(i) for i, label in zip(seq["input_ids"], seq["labels"], strict=True) if label == -100)
    assert all(tool in prompt for tool in stream.TOOL_DECLARATIONS)
    assert "What makes fog?" in prompt


def test_qa_and_negatives_are_disjoint_and_not_repetitive():
    qa = {split: data.synthetic_replacements(split) for split in ("train", "eval")}
    direct = [row for row in qa["train"] if row["slice"] == "general_qa"]
    assert len(direct) == len({v2.normalize(r["segments"][0]) for r in direct}) == 500
    assert len({v2.normalize(r["actions"][0][-1]) for r in direct}) == 500
    assert {v2.normalize(r["segments"][0]) for r in qa["train"]}.isdisjoint(
        {v2.normalize(r["segments"][0]) for r in qa["eval"]}
    )
    assert not any(data.FORBIDDEN_CUPS.search(str(r)) for rows in qa.values() for r in rows)
    neg = data.side_negative_specs()
    assert len(neg) == 275
    assert len({v2.normalize(r["segments"][0]) for r in neg}) == 275
    assert not any(r["actions"] or r["background"] for r in neg)
    replay = data.text_replays(2525)
    assert len(replay) == 281
    assert all(r["system_prompt"] == data.SYSTEM["train"] and r["modality"] == "text" for r in replay)
