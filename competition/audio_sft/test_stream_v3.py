"""Mechanical unit tests for stripped-wrapper 200 ms streaming SFT (`sft_v3_stream`)."""

from __future__ import annotations

import tempfile
from pathlib import Path

from competition.audio_sft.eval_metrics import parse_action, score_predictions
from competition.audio_sft.scenarios import EVAL_SYSTEM_PROMPTS, TRAIN_SYSTEM_PROMPTS
from competition.audio_sft.stream_compiler import (
    AUDIO_BOS_TOKEN_ID,
    AUDIO_SAMPLES_PER_TOKEN,
    AUDIO_TOKEN_ID,
    AUDIO_TOKENS_PER_TICK,
    STREAM_WAIT_TOKEN,
    adapt_system_prompt_for_stream,
    build_stream_sequence,
    load_tick_wavs_float32,
    normalize_stream_action_for_eval,
    resolve_stream_special_ids,
)
from competition.audio_sft.tick_compiler import slice_wav_to_ticks, write_wav_pcm16


class _StubTokenizer:
    """Deterministic single-word/char tokenizer for mechanical unit tests."""

    def __init__(self) -> None:
        self._vocab: dict[str, int] = {
            STREAM_WAIT_TOKEN: 236761,
            "\n": 107,
            "<|audio>": AUDIO_BOS_TOKEN_ID,
            "<say>": 500,
            "<delegate>": 501,
            "[bg]": 502,
        }
        self._next_id = 1000

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if text in self._vocab:
            return [self._vocab[text]]
        ids: list[int] = []
        for part in text.replace("\n", " \n ").split(" "):
            if not part:
                continue
            if part not in self._vocab:
                self._vocab[part] = self._next_id
                self._next_id += 1
            ids.append(self._vocab[part])
        return ids


def test_adapted_prompts_stay_disjoint() -> None:
    tr = {adapt_system_prompt_for_stream(p) for p in TRAIN_SYSTEM_PROMPTS}
    ev = {adapt_system_prompt_for_stream(p) for p in EVAL_SYSTEM_PROMPTS}
    assert tr.isdisjoint(ev)
    for p in tr | ev:
        assert "<wait>" not in p
        assert "." in p


def test_sequence_construction_masking_and_weights() -> None:
    tok = _StubTokenizer()
    wait_id, nl_id = resolve_stream_special_ids(tok)
    assert wait_id == 236761
    assert nl_id == 107

    with tempfile.TemporaryDirectory() as tmp:
        wav_path = Path(tmp) / "clip.wav"
        # 0.8s @ 16kHz = 12800 samples -> 4 ticks (4 * 3200 = 12800 -> 20 audio frames)
        write_wav_pcm16(wav_path, b"\x00\x00" * 12800, sample_rate=16_000)
        tick_paths = slice_wav_to_ticks(wav_path, Path(tmp) / "ticks", tick_ms=200)
        assert len(tick_paths) == 4

        pcm = load_tick_wavs_float32(tick_paths)
        assert len(pcm) == len(tick_paths) * AUDIO_TOKENS_PER_TICK * AUDIO_SAMPLES_PER_TOKEN
        n_frames = len(pcm) // AUDIO_SAMPLES_PER_TOKEN
        assert n_frames == 20

        rec = {
            "clip_id": "unit_del_001",
            "split": "train",
            "slice": "delegate_bg",
            "system_prompt": TRAIN_SYSTEM_PROMPTS[0],
            "tick_paths": tick_paths,
            "events": [
                {"t": 0.2, "action": "<delegate> check weather"},
                {"t": 0.6, "action": "<say> It is sunny."},
            ],
            "bg_injections": [{"t": 0.6, "text": "[bg] Sunny 22C"}],
        }
        prefix_ids = [2, 10, 11, AUDIO_BOS_TOKEN_ID]
        seq = build_stream_sequence(
            rec,
            tok,
            prefix_ids=prefix_ids,
            wait_token_id=wait_id,
            newline_token_id=nl_id,
            wait_weight=0.2,
            action_weight=1.0,
        )

        # Length alignment across all parallel arrays
        L = len(seq["input_ids"])
        assert len(seq["labels"]) == L
        assert len(seq["loss_weights"]) == L
        assert len(seq["mm_token_type_ids"]) == L
        assert len(seq["is_wait_mask"]) == L
        assert len(seq["is_action_mask"]) == L

        # Exact audio token count == feature extractor frames
        audio_count = sum(1 for x in seq["input_ids"] if x == AUDIO_TOKEN_ID)
        assert audio_count == n_frames == seq["n_audio_tokens"] == 20
        assert sum(1 for m in seq["mm_token_type_ids"] if m == 3) == 20

        # Prefix and audio tokens are strictly masked (-100, weight 0.0)
        assert seq["labels"][: len(prefix_ids)] == [-100] * len(prefix_ids)
        assert seq["loss_weights"][: len(prefix_ids)] == [0.0] * len(prefix_ids)
        for tid, lbl, w, mm in zip(
            seq["input_ids"], seq["labels"], seq["loss_weights"], seq["mm_token_type_ids"]
        ):
            if tid == AUDIO_TOKEN_ID:
                assert lbl == -100
                assert w == 0.0
                assert mm == 3
            else:
                assert mm == 0

        # [bg] injection tokens are masked (-100, weight 0.0)
        bg_tok = tok.encode("[bg]")[0]
        bg_indices = [i for i, tid in enumerate(seq["input_ids"]) if tid == bg_tok]
        assert len(bg_indices) == 1
        assert seq["labels"][bg_indices[0]] == -100
        assert seq["loss_weights"][bg_indices[0]] == 0.0

        # Wait ticks (tick 0 and tick 2) are supervised with wait_weight=0.2
        assert seq["n_wait_tokens"] == 2
        wait_positions = [i for i, is_w in enumerate(seq["is_wait_mask"]) if is_w]
        assert len(wait_positions) == 2
        for pos in wait_positions:
            assert seq["input_ids"][pos] == wait_id
            assert seq["labels"][pos] == wait_id
            assert seq["loss_weights"][pos] == 0.2

        # Action ticks (tick 1 <delegate> and tick 3 <say>) end with newline and have weight 1.0
        assert seq["n_action_tokens"] > 0
        action_positions = [i for i, is_a in enumerate(seq["is_action_mask"]) if is_a]
        assert len(action_positions) == seq["n_action_tokens"]
        for pos in action_positions:
            assert seq["labels"][pos] == seq["input_ids"][pos]
            assert seq["loss_weights"][pos] == 1.0
        # Final token of sequence is the newline closing `<say> It is sunny.\n`
        assert seq["input_ids"][-1] == nl_id
        assert seq["labels"][-1] == nl_id


def test_action_parser_round_trip() -> None:
    assert parse_action(normalize_stream_action_for_eval(".")) == ("wait", "")
    assert parse_action(normalize_stream_action_for_eval(".\n")) == ("wait", "")
    assert parse_action(normalize_stream_action_for_eval("<say> Oslo.\n")) == ("say", "Oslo.")
    assert parse_action(normalize_stream_action_for_eval("<delegate> check flights\n")) == (
        "delegate",
        "check flights",
    )

    eval_records = [
        {
            "clip_id": "qa_rt",
            "slice": "general_qa",
            "target_t": 0.4,
            "window_min_t": 0.2,
            "window_max_t": 1.4,
            "expected_keywords": ["oslo"],
        }
    ]
    preds = {
        "qa_rt": [
            {"tick": 0, "text": normalize_stream_action_for_eval(".")},
            {"tick": 1, "text": normalize_stream_action_for_eval(".")},
            {"tick": 2, "text": normalize_stream_action_for_eval("<say> Oslo.\n")},
        ]
    }
    scored = score_predictions(eval_records, preds, tick_ms=200)
    assert scored["summary"]["general_qa_joint_acc"] == 1.0
    assert scored["summary"]["format_valid_tick_rate"] == 1.0


if __name__ == "__main__":
    test_adapted_prompts_stay_disjoint()
    test_sequence_construction_masking_and_weights()
    test_action_parser_round_trip()
    print("ALL STREAM V3 UNIT TESTS PASSED")
