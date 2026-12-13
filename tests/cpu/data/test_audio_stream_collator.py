#!/usr/bin/env python3
"""AudioStreamDataCollator, weighted stream loss, tick-boundary DPO loss, and config validation contracts."""

import array
import json
import wave
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from halo.configs.preference import AudioStreamDPOScriptArguments
from halo.configs.sft import AudioStreamArguments, SFTScriptArguments
from halo.data.audio_stream import (
    AUDIO_BOS_TOKEN_ID,
    AUDIO_TOKEN_ID,
    AUDIO_TOKENS_PER_TICK,
    CALL_CLOSE,
    CALL_OPEN,
    RESPONSE_CLOSE,
    RESPONSE_OPEN,
    SAMPLE_RATE,
    SAMPLES_PER_TICK,
    SINGLE_TOOL_STREAM_FORMAT,
    TOOL_CLOSE,
    TOOL_OPEN,
    TOOL_QUOTE,
    AudioStreamDataset,
    TickPreference,
    build_audio_stream_loss_fn,
    build_static_tick_preferences,
    compute_tick_dpo_loss,
    load_audio_stream_records,
    mine_hard_wait_preferences,
    select_stratified_dpo_records,
)
from halo.data.collators.audio_stream import AudioStreamDataCollator
from halo.kernels.logprobs import LABEL_IGNORE_INDEX


class _FakeTokenizer:
    pad_token_id = 0

    def __init__(self):
        self._vocab = {
            "<pad>": 0,
            "<unused0>": 6,
            "<unused1>": 7,
            ".": 10,
            "\n": 11,
            "<say>": 12,
            "<turn|>": 13,
            TOOL_OPEN: 20,
            TOOL_CLOSE: 21,
            CALL_OPEN: 22,
            CALL_CLOSE: 23,
            RESPONSE_OPEN: 24,
            RESPONSE_CLOSE: 25,
            TOOL_QUOTE: 26,
            "<|audio>": AUDIO_BOS_TOKEN_ID,
        }
        self._next_id = 100

    def get_vocab(self) -> dict[str, int]:
        return dict(self._vocab)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if text in self._vocab:
            return [self._vocab[text]]
        tokens: list[int] = []
        pos = 0
        specials = sorted(self._vocab, key=len, reverse=True)
        while pos < len(text):
            matched = next((tok for tok in specials if text.startswith(tok, pos)), None)
            if matched is not None:
                tokens.append(self._vocab[matched])
                pos += len(matched)
                continue
            end = pos + 1
            while end < len(text) and not any(text.startswith(tok, end) for tok in specials) and text[end] != " ":
                end += 1
            piece = text[pos:end]
            if piece not in self._vocab:
                self._vocab[piece] = self._next_id
                self._next_id += 1
            tokens.append(self._vocab[piece])
            pos = end + 1 if end < len(text) and text[end] == " " else end
        return tokens


class _FakeFeatureExtractor:
    def __init__(self, frame_delta: int = 0):
        self.frame_delta = frame_delta

    def __call__(self, pcms, sampling_rate: int = SAMPLE_RATE, return_tensors: str = "pt"):
        assert sampling_rate == SAMPLE_RATE
        assert return_tensors == "pt"
        counts = [len(pcm) // 640 + self.frame_delta for pcm in pcms]
        max_frames = max(counts)
        features = torch.zeros((len(pcms), max_frames, 4), dtype=torch.float32)
        mask = torch.zeros((len(pcms), max_frames), dtype=torch.long)
        for row, count in enumerate(counts):
            mask[row, :count] = 1
        return {"input_features": features, "input_features_mask": mask}


class _FakeProcessor:
    def __init__(self, frame_delta: int = 0):
        self.tokenizer = _FakeTokenizer()
        self.feature_extractor = _FakeFeatureExtractor(frame_delta=frame_delta)

    def apply_chat_template(self, messages, tokenize: bool = False, add_generation_prompt: bool = False) -> str:
        parts = []
        for msg in messages:
            content = msg["content"]
            if isinstance(content, str):
                parts.append(content)
            elif content[0]["type"] == "audio":
                parts.append("<|audio>")
            else:
                parts.append(content[0]["text"])
        return " ".join(parts)


def _write_wav(path: Path, n_ticks: int) -> int:
    n_frames = n_ticks * SAMPLES_PER_TICK
    pcm = array.array("h", [0] * n_frames)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(pcm.tobytes())
    return n_frames


def _audio_record(tmp_path: Path, clip_id: str, *, n_ticks: int = 3, events=None, slice_name: str = "general_qa"):
    wav_path = tmp_path / f"{clip_id}.wav"
    n_frames = _write_wav(wav_path, n_ticks)
    return {
        "clip_id": clip_id,
        "slice": slice_name,
        "stream_format": SINGLE_TOOL_STREAM_FORMAT,
        "system_prompt": "Listen and emit <wait> or <say>.",
        "wav_path": str(wav_path),
        "n_frames": n_frames,
        "events": events if events is not None else [{"t": 0.6, "action": "<say> Hi."}],
        "bg_injections": [],
    }


def _text_record(clip_id: str = "text_0"):
    return {
        "clip_id": clip_id,
        "slice": "text_replay",
        "modality": "text",
        "stream_format": SINGLE_TOOL_STREAM_FORMAT,
        "system_prompt": "Listen and emit <wait> or <say>.",
        "full_text": "What is two plus two?",
        "answer": "Four.",
    }


def test_collator_builds_clean_model_forward_mixed_batch(tmp_path):
    records = [_audio_record(tmp_path, "a0", n_ticks=3), _text_record("t0")]
    manifest = tmp_path / "train.jsonl"
    manifest.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")

    loaded = load_audio_stream_records(str(manifest))
    dataset = AudioStreamDataset(loaded)
    processor = _FakeProcessor()
    collator = AudioStreamDataCollator(processor, records=dataset.records, max_length=512)

    batch = collator([dataset[0], dataset[1]])

    assert set(batch) == {
        "input_ids",
        "attention_mask",
        "labels",
        "mm_token_type_ids",
        "input_features",
        "input_features_mask",
    }
    assert batch["input_ids"].shape[0] == 2
    assert batch["input_features"].shape[0] == 1
    assert int((batch["input_ids"][0] == AUDIO_TOKEN_ID).sum()) == 3 * AUDIO_TOKENS_PER_TICK
    assert int((batch["mm_token_type_ids"][0] == 3).sum()) == 3 * AUDIO_TOKENS_PER_TICK
    assert int(batch["input_features_mask"][0].sum()) == 3 * AUDIO_TOKENS_PER_TICK
    assert (batch["labels"][1] != LABEL_IGNORE_INDEX).any()


def test_weighted_loss_fn_distinguishes_wait_dots_from_sentence_periods():
    """A wait '.' immediately after -100 gets wait_weight; wait-only clips must NOT cancel wait_weight."""
    wait_id = 10
    # Positions: [audio(-100), wait(.), audio(-100), <say>(12), Hi(100), .(10), \n(11)]
    labels = torch.tensor([[LABEL_IGNORE_INDEX, wait_id, LABEL_IGNORE_INDEX, 12, 100, wait_id, 11]])
    torch.manual_seed(0)
    logits = torch.randn(1, labels.shape[1], 128)

    loss_fn = build_audio_stream_loss_fn(wait_id=wait_id, wait_weight=0.30, action_weight=1.0)
    actual = loss_fn({"logits": logits}, labels)

    per_tok = F.cross_entropy(logits[:, :-1].reshape(-1, 128), labels[:, 1:].reshape(-1), ignore_index=-100, reduction="none")
    expected_weights = torch.tensor([0.30, 0.0, 1.0, 1.0, 1.0, 1.0])
    n_valid = (labels[:, 1:] != LABEL_IGNORE_INDEX).sum().float()
    expected = (per_tok * expected_weights).sum() / n_valid
    assert torch.allclose(actual, expected, atol=1e-5)

    # Wait-only clip with batch_size=1 must preserve exact wait_weight (no wait_weight/wait_weight cancellation!)
    wait_only = torch.tensor([[LABEL_IGNORE_INDEX, wait_id, LABEL_IGNORE_INDEX, wait_id, LABEL_IGNORE_INDEX, wait_id]])
    wo_logits = torch.randn(1, wait_only.shape[1], 128)
    loss_008 = build_audio_stream_loss_fn(wait_id=wait_id, wait_weight=0.08, action_weight=1.0)({"logits": wo_logits}, wait_only)
    loss_100 = build_audio_stream_loss_fn(wait_id=wait_id, wait_weight=1.0, action_weight=1.0)({"logits": wo_logits}, wait_only)
    assert torch.allclose(loss_008, 0.08 * loss_100, atol=1e-5)

    # decision_weight boosts boundary <unused1> / <|tool_call> without affecting plain-text anchors
    dec_loss = build_audio_stream_loss_fn(
        wait_id=wait_id,
        wait_weight=0.10,
        action_weight=1.0,
        decision_weight=3.0,
        decision_token_ids=[12, 22],
    )({"logits": logits}, labels)
    dec_weights = torch.tensor([0.10, 0.0, 3.0, 1.0, 1.0, 1.0])
    assert torch.allclose(dec_loss, (per_tok * dec_weights).sum() / n_valid, atol=1e-5)


def test_collator_supports_history_and_ignore_wait_ticks(tmp_path):
    rec = _audio_record(tmp_path, "hist_grace", n_ticks=4, events=[{"t": 0.6, "action": "<say> Done."}])
    rec["history"] = [
        {"role": "user", "content": "I am flying to Tokyo next week."},
        {"role": "assistant", "content": "Got it, Tokyo next week."},
    ]
    rec["ignore_wait_ticks"] = [1]
    collator = AudioStreamDataCollator(_FakeProcessor(), max_length=512, wait_token="<unused0>", say_token="<unused1>")
    batch = collator([rec])
    ids = batch["input_ids"][0].tolist()
    lbls = batch["labels"][0].tolist()
    # History text appears in prefix before <|audio>
    audio_bos_pos = ids.index(AUDIO_BOS_TOKEN_ID)
    assert audio_bos_pos > 15
    # Tick 0 wait is supervised, tick 1 wait is masked (-100) while staying in input_ids
    wait_positions = [i for i, tok in enumerate(ids) if i > audio_bos_pos and tok == collator.wait_id]
    assert len(wait_positions) == 3  # ticks 0, 1, 3
    assert lbls[wait_positions[0]] == collator.wait_id
    assert lbls[wait_positions[1]] == LABEL_IGNORE_INDEX
    assert lbls[wait_positions[2]] == collator.wait_id


def test_collator_rejects_frame_mismatch_and_overlength_and_cancel(tmp_path):
    rec = _audio_record(tmp_path, "a1", n_ticks=2)
    collator_bad_frames = AudioStreamDataCollator(_FakeProcessor(frame_delta=1), max_length=512)
    with pytest.raises(ValueError, match="input_features_mask valid frames"):
        collator_bad_frames([rec])

    collator_short = AudioStreamDataCollator(_FakeProcessor(), max_length=5)
    with pytest.raises(ValueError, match="exceeds max_length"):
        collator_short([rec])

    bad_cancel = _audio_record(
        tmp_path,
        "a2",
        n_ticks=2,
        events=[{"t": 0.4, "action": f'{CALL_OPEN}call:cancel{{query:{TOOL_QUOTE}stop{TOOL_QUOTE}}}{CALL_CLOSE}'}],
    )
    collator_ok = AudioStreamDataCollator(_FakeProcessor(), max_length=512)
    with pytest.raises(ValueError, match="call:cancel"):
        collator_ok([bad_cancel])


def test_tick_dpo_preferences_mining_and_exact_loss(tmp_path):
    rec = _audio_record(
        tmp_path,
        "ts0",
        n_ticks=5,
        slice_name="timespeak",
        events=[{"t": 1.0, "action": "<say> Now."}],
    )
    rec["speech_end_s"] = 0.2
    processor = _FakeProcessor()
    collator = AudioStreamDataCollator(processor, max_length=512, include_tick_preferences=True, require_single_tool=True)
    batch = collator([rec])
    meta = batch["audio_stream_dpo_meta"]

    assert meta.is_audio is True
    assert any(p.kind == "timespeak_early" for p in meta.static_prefs)
    assert any(p.kind == "positive_trigger" for p in meta.static_prefs)

    seq_len = batch["input_ids"].shape[1]
    wait_logits = [0.0] * seq_len
    say_logits = [-1.0] * seq_len
    call_logits = [-2.0] * seq_len
    static_prefs, mine_ticks = build_static_tick_preferences(
        rec, meta.tick_positions, wait_id=10, say_start_id=12, call_open_id=22
    )
    assert static_prefs
    if mine_ticks:
        target_logit_idx = meta.tick_positions[mine_ticks[0]] - 1
        say_logits[target_logit_idx] = 2.0
        mined = mine_hard_wait_preferences(
            "timespeak",
            mine_ticks,
            meta.tick_positions,
            wait_logits,
            say_logits,
            call_logits,
            wait_id=10,
            say_start_id=12,
            call_open_id=22,
        )
        assert mined[0].logit_idx == target_logit_idx
        assert mined[0].weight == 1.5

    pol = torch.zeros(1, 4, 32)
    ref = torch.zeros(1, 4, 32)
    pol[0, 1, 10] = 2.0
    pol[0, 1, 12] = 0.5
    ref[0, 1, 10] = 0.5
    ref[0, 1, 12] = 0.0
    loss, margin, acc = compute_tick_dpo_loss(pol, ref, [TickPreference(1, 10, 12, 1.0, "timespeak_early")], beta=0.7)
    expected = -F.logsigmoid(torch.tensor(0.7 * (1.5 - 0.5)))
    assert torch.allclose(loss, expected, atol=1e-6)
    assert margin == pytest.approx(1.0)
    assert acc == pytest.approx(1.0)


def test_stratified_dpo_selection_prioritizes_real_hard_neg():
    rows = [
        {"clip_id": f"r{i}", "slice": "hard_neg", "source": "ami"} for i in range(4)
    ] + [
        {"clip_id": f"s{i}", "slice": "hard_neg", "source": "synth"} for i in range(4)
    ] + [
        {"clip_id": f"ts{i}", "slice": "timespeak", "delay_s": float(i % 2 + 1)} for i in range(4)
    ]
    selected = select_stratified_dpo_records(rows, quotas={"hard_neg": 5, "timespeak": 2}, seed=7)
    hard_negs = [row for row in selected if row["slice"] == "hard_neg"]
    assert sum(row["source"] == "ami" for row in hard_negs) == 4


def test_audio_stream_config_validation():
    with pytest.raises(ValueError, match="audio_stream_mode off"):
        AudioStreamArguments(audio_stream_mode=False, audio_stream_wait_weight=0.25)
    with pytest.raises(ValueError, match="audio_stream_wait_weight"):
        AudioStreamArguments(audio_stream_mode=True, audio_stream_wait_weight=0.0)
    with pytest.raises(ValueError, match="audio_stream_warmup_tokens_only"):
        AudioStreamArguments(audio_stream_mode=True, audio_stream_warmup_tokens_only=True)
    with pytest.raises(ValueError, match="audio_stream_mode on"):
        SFTScriptArguments(audio_stream_mode=True, tree_packing=True)
    with pytest.raises(ValueError, match="dpo_beta"):
        AudioStreamDPOScriptArguments(dpo_beta=0.0)
    assert AudioStreamArguments(audio_stream_mode=True, audio_stream_wait_weight=0.30).audio_stream_mode is True


def test_reserved_unused_tokens_and_plain_text_anchor(tmp_path):
    audio_rec = _audio_record(tmp_path, "u0", n_ticks=3)
    plain_rec = {
        "clip_id": "p0",
        "slice": "plain_general",
        "modality": "plain_text",
        "messages": [
            {"role": "user", "content": "Say hello."},
            {"role": "assistant", "content": "Hello."},
        ],
    }
    collator = AudioStreamDataCollator(
        _FakeProcessor(),
        max_length=512,
        wait_token="<unused0>",
        say_token="<unused1>",
        include_tick_preferences=True,
        require_single_tool=True,
    )
    assert collator.wait_id == 6
    assert collator.say_token_id == 7
    assert collator.say_start_id == 7

    audio_batch = collator([audio_rec])
    assert (audio_batch["labels"][0] == 6).sum().item() == 2
    assert (audio_batch["labels"][0] == 7).sum().item() == 1
    assert any(p.chosen_id == 7 and p.rejected_id == 6 for p in audio_batch["audio_stream_dpo_meta"].static_prefs)

    plain_batch = collator([plain_rec])
    assert plain_batch["audio_stream_dpo_meta"].is_audio is False
    assert (plain_batch["labels"][0] == 6).sum().item() == 0
    assert (plain_batch["labels"][0] == 7).sum().item() == 0
    assert (plain_batch["labels"][0] != LABEL_IGNORE_INDEX).any()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
