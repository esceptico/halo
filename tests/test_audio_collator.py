"""Mechanical CPU tests for raw-audio input support in Halo's VLM data pipeline."""

from __future__ import annotations

import base64
import io
import json
import wave
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from datasets import Dataset, DatasetDict
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from transformers import PreTrainedTokenizerFast
from transformers.models.gemma4 import Gemma4AudioFeatureExtractor, Gemma4Config

from halo.data.collators.vlm import VLMDataCollator
from halo.data.conversation import (
    UNSUPPORTED_MEDIA_PART_TYPES,
    conversation_carries_audio,
    conversation_carries_media,
    reject_image_content,
    reject_unsupported_media_parts,
)
from halo.data.pipeline.map_column_types import build_pinned_map_fn
from halo.data.pipeline.vlm_rows import build_vlm_row_processor, vlm_map_features
from halo.data.vlm_detection import (
    _declares_images_locally,
    dataset_image_evidence,
    is_vlm_run_across_ranks,
)
from halo.data.vlm_render import (
    decode_audio,
    decode_audio_part,
    encode_conversation_audios,
    extract_conversation_media,
    resolve_image_token_ids,
)

SAMPLE_RATE = 16_000
CHUNK_MS = 200
CHUNK_SAMPLES = SAMPLE_RATE * CHUNK_MS // 1000  # 3200

_SPECIAL_TOKENS = ("<unk>", "<eos>", "<pad>", "<bos>", "<start_of_turn>", "<end_of_turn>")
_AUDIO_TOKENS = {
    "boa_token": "<start_of_audio>",
    "audio_token": "<audio_soft_token>",
    "eoa_token": "<end_of_audio>",
}
_WORDS = (
    "system user model You are a voice assistant . [bg] weather ready "
    "<wait> <delegate> check_weather <say> It is sunny ."
).split()
_CHAT_TEMPLATE = (
    "{{ bos_token }}"
    "{% for m in messages %}"
    "<start_of_turn>{{ 'model' if m['role'] == 'assistant' else m['role'] }} "
    "{% if m['content'] is string %}{{ m['content'] }} "
    "{% else %}{% for p in m['content'] %}"
    "{% if p['type'] == 'audio' %}<audio_soft_token> "
    "{% elif p['type'] == 'text' %}{{ p['text'] }} {% endif %}"
    "{% endfor %}{% endif %}"
    "<end_of_turn> "
    "{% endfor %}"
)
_RESPONSE_MARKER = "<start_of_turn>model"
_AUDIO_SOFT_TOKENS_PER_CHUNK = 5  # 200 ms / 40 ms per token on Gemma 4


def _make_wav_bytes(samples: np.ndarray, *, sample_rate: int = SAMPLE_RATE, channels: int = 1) -> bytes:
    pcm = np.clip(np.round(samples * 32767.0), -32768, 32767).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def _write_wav(path, freq_hz: float = 440.0, *, channels: int = 1) -> np.ndarray:
    t = np.arange(CHUNK_SAMPLES, dtype=np.float32) / SAMPLE_RATE
    mono = 0.5 * np.sin(2.0 * np.pi * freq_hz * t).astype(np.float32)
    if channels == 1:
        data = mono
    else:
        right = 0.25 * np.cos(2.0 * np.pi * freq_hz * t).astype(np.float32)
        data = np.stack([mono, right], axis=1)
    path.write_bytes(_make_wav_bytes(data, channels=channels))
    return mono if channels == 1 else data.mean(axis=1, dtype=np.float32)


def _mock_gemma4_tokenizer() -> PreTrainedTokenizerFast:
    vocab = {tok: i for i, tok in enumerate((*_SPECIAL_TOKENS, *_AUDIO_TOKENS.values(), *_WORDS))}
    backend = Tokenizer(WordLevel(vocab, unk_token="<unk>"))
    backend.pre_tokenizer = WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="<unk>",
        eos_token="<eos>",
        pad_token="<pad>",
        bos_token="<bos>",
        extra_special_tokens=_AUDIO_TOKENS,
    )
    tokenizer.add_special_tokens(
        {"additional_special_tokens": ["<start_of_turn>", "<end_of_turn>"]},
        replace_extra_special_tokens=False,
    )
    return tokenizer


class MockGemma4AudioProcessor:
    """Minimal stand-in for Gemma4Processor: expands <audio_soft_token> and emits input_features + masks."""

    chat_template = _CHAT_TEMPLATE

    def __init__(self, tokenizer: PreTrainedTokenizerFast):
        self.tokenizer = tokenizer
        self.audio_token = _AUDIO_TOKENS["audio_token"]
        self.boa_token = _AUDIO_TOKENS["boa_token"]
        self.eoa_token = _AUDIO_TOKENS["eoa_token"]
        self.audio_token_id = tokenizer.convert_tokens_to_ids(self.audio_token)
        self.calls: list[dict] = []

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, **kwargs) -> str:
        parts = [self.tokenizer.bos_token]
        for m in messages:
            role = "model" if m["role"] == "assistant" else m["role"]
            content = m.get("content")
            if isinstance(content, str):
                body = content
            else:
                body = " ".join(
                    self.audio_token if p.get("type") == "audio" else p.get("text", "")
                    for p in content
                )
            parts.append(f"<start_of_turn>{role} {body} <end_of_turn>")
        return " ".join(parts)

    def __call__(self, text, images=None, audio=None, return_tensors="pt", padding=True, add_special_tokens=False, **kw):
        self.calls.append({"text": list(text), "images": images, "audio": audio})
        audio_iter = iter(audio or ())
        consumed = 0
        expanded_texts = []
        replacement = " ".join(
            [self.boa_token, *([self.audio_token] * _AUDIO_SOFT_TOKENS_PER_CHUNK), self.eoa_token]
        )
        for t in text:
            out_tokens = []
            for tok in t.split():
                if tok == self.audio_token:
                    next(audio_iter)
                    consumed += 1
                    out_tokens.append(replacement)
                else:
                    out_tokens.append(tok)
            expanded_texts.append(" ".join(out_tokens))

        encoded = self.tokenizer(
            expanded_texts, padding=padding, return_tensors=return_tensors, add_special_tokens=add_special_tokens
        )
        batch = dict(encoded)
        batch["mm_token_type_ids"] = (batch["input_ids"] == self.audio_token_id).long() * 2
        if audio is not None:
            assert consumed == len(audio), f"placeholder count {consumed} != audio count {len(audio)}"
            n_frames, n_mels = 20, 128
            batch["input_features"] = torch.stack(
                [torch.from_numpy(a[: n_frames * n_mels].reshape(n_frames, n_mels)) for a in audio]
            )
            batch["input_features_mask"] = torch.ones((len(audio), n_frames), dtype=torch.bool)
        return batch


def test_audio_allowed_while_unsupported_media_still_rejected():
    assert "audio" not in UNSUPPORTED_MEDIA_PART_TYPES
    assert {"video", "video_url", "audio_url", "input_audio", "image_url", "input_image"} <= UNSUPPORTED_MEDIA_PART_TYPES

    audio_conv = [{"role": "user", "content": [{"type": "audio", "audio": "clip.wav"}]}]
    reject_unsupported_media_parts(audio_conv, "test")
    assert conversation_carries_audio(audio_conv)
    assert conversation_carries_media(audio_conv)

    # Text pipeline must still refuse audio parts
    with pytest.raises(ValueError, match="audio content part"):
        reject_image_content(audio_conv, "text row")

    for bad_type in ("video", "audio_url", "input_audio", "video_url"):
        bad_conv = [{"role": "user", "content": [{"type": bad_type}]}]
        with pytest.raises(ValueError, match="no Halo collator feeds a processor"):
            reject_unsupported_media_parts(bad_conv, "test")


def test_wav_and_array_audio_decoding(tmp_path):
    mono_path = tmp_path / "tick_mono.wav"
    expected_mono = _write_wav(mono_path, freq_hz=440.0, channels=1)

    decoded = decode_audio(str(mono_path))
    assert decoded.shape == (CHUNK_SAMPLES,)
    assert decoded.dtype == np.float32
    assert -1.0 <= float(decoded.min()) and float(decoded.max()) <= 1.0
    np.testing.assert_allclose(decoded, expected_mono, atol=1e-4)

    stereo_path = tmp_path / "tick_stereo.wav"
    expected_stereo = _write_wav(stereo_path, freq_hz=330.0, channels=2)
    decoded_stereo = decode_audio(stereo_path)
    assert decoded_stereo.shape == (CHUNK_SAMPLES,)
    assert decoded_stereo.dtype == np.float32
    np.testing.assert_allclose(decoded_stereo, expected_stereo, atol=1e-4)

    # Raw float32 ndarray and {"array", "sampling_rate"} dict
    raw_arr = np.linspace(-0.8, 0.8, CHUNK_SAMPLES, dtype=np.float32)
    np.testing.assert_array_equal(decode_audio(raw_arr), raw_arr)
    np.testing.assert_array_equal(decode_audio({"array": raw_arr, "sampling_rate": SAMPLE_RATE}), raw_arr)

    # Data URI and base64 part
    b64 = base64.b64encode(mono_path.read_bytes()).decode("ascii")
    np.testing.assert_allclose(decode_audio_part({"type": "audio", "base64": b64}), expected_mono, atol=1e-4)
    np.testing.assert_allclose(
        decode_audio_part({"type": "audio", "url": f"file://{mono_path}"}), expected_mono, atol=1e-4
    )


def _interleaved_audio_conversation(wav_paths: list[str]) -> list[dict]:
    return [
        {"role": "system", "content": [{"type": "text", "text": "You are a voice assistant ."}]},
        {"role": "user", "content": [{"type": "audio", "audio": wav_paths[0]}]},
        {"role": "assistant", "content": [{"type": "text", "text": "<wait>"}]},
        {
            "role": "user",
            "content": [
                {"type": "audio", "audio": wav_paths[1]},
                {"type": "text", "text": "[bg] weather ready"},
            ],
        },
        {"role": "assistant", "content": [{"type": "text", "text": "<delegate> check_weather"}]},
        {"role": "user", "content": [{"type": "audio", "audio": wav_paths[2]}]},
        {"role": "assistant", "content": [{"type": "text", "text": "<say> It is sunny ."}]},
    ]


def test_interleaved_multiturn_audio_dataset_and_collator(tmp_path):
    wavs_row0 = [tmp_path / f"r0_t{i}.wav" for i in range(3)]
    wavs_row1 = [tmp_path / f"r1_t{i}.wav" for i in range(3)]
    expected_clips = [_write_wav(p, freq_hz=200.0 + 100.0 * i) for i, p in enumerate(wavs_row0 + wavs_row1)]

    raw_ds = Dataset.from_list(
        [
            {"conversation": _interleaved_audio_conversation([str(p) for p in wavs_row0])},
            {"conversation": _interleaved_audio_conversation([str(p) for p in wavs_row1])},
        ]
    )

    process_row = build_vlm_row_processor(conversation_field="conversation")
    mapped = raw_ds.map(
        build_pinned_map_fn(process_row, vlm_map_features(), batched=False),
        remove_columns=["conversation"],
        features=vlm_map_features(),
        load_from_cache_file=False,
    )
    assert len(mapped) == 2
    assert mapped[0]["images"] == []
    assert len(mapped[0]["audios"]) == 3

    tokenizer = _mock_gemma4_tokenizer()
    processor = MockGemma4AudioProcessor(tokenizer)
    model_config = SimpleNamespace(eos_token_id=[tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<end_of_turn>")])

    collator = VLMDataCollator(
        processor,
        tokenizer,
        max_length=512,
        train_on_completions_only=True,
        response_prompt_template=_RESPONSE_MARKER,
        model_config=model_config,
    )

    batch = collator([mapped[0], mapped[1]])

    # Processor received text= and flat audio= (6 clips total), and NO images=
    assert len(processor.calls) == 1
    call = processor.calls[0]
    assert call["images"] is None
    assert len(call["text"]) == 2
    assert len(call["audio"]) == 6
    for got, exp in zip(call["audio"], expected_clips, strict=True):
        assert got.shape == (CHUNK_SAMPLES,)
        assert got.dtype == np.float32
        np.testing.assert_allclose(got, exp, atol=1e-4)

    # Audio feature tensors preserved in collated batch
    assert batch["input_features"].shape == (6, 20, 128)
    assert batch["input_features_mask"].shape == (6, 20)
    assert batch["mm_token_type_ids"].shape == batch["input_ids"].shape
    assert (batch["mm_token_type_ids"] == 2).sum().item() == 6 * _AUDIO_SOFT_TOKENS_PER_CHUNK

    # Label masking: audio/system/user/[bg] masked with -100; assistant turns supervised
    audio_ids = resolve_image_token_ids(tokenizer, processor)
    assert processor.audio_token_id in audio_ids
    for row_idx in range(2):
        ids = batch["input_ids"][row_idx]
        labels = batch["labels"][row_idx]
        for tok_id in audio_ids:
            assert (labels[ids == tok_id] == -100).all()

        supervised_tokens = tokenizer.convert_ids_to_tokens(ids[labels != -100].tolist())
        assert "<wait>" in supervised_tokens
        assert "<delegate>" in supervised_tokens
        assert "check_weather" in supervised_tokens
        assert "<say>" in supervised_tokens
        assert "sunny" in supervised_tokens
        assert "[bg]" not in supervised_tokens
        assert "weather" not in supervised_tokens
        assert "assistant" not in supervised_tokens

    # Even with train_on_completions_only=False, audio placeholder/boundary tokens stay masked
    full_collator = VLMDataCollator(
        processor,
        tokenizer,
        max_length=512,
        train_on_completions_only=False,
        model_config=model_config,
    )
    full_batch = full_collator([mapped[0]])
    for tok_id in audio_ids:
        assert (full_batch["labels"][full_batch["input_ids"] == tok_id] == -100).all()


def test_audio_only_rows_route_through_multimodal_vlm_detection(tmp_path):
    wav_path = tmp_path / "tick.wav"
    _write_wav(wav_path)
    conv = [
        {"role": "user", "content": [{"type": "audio", "audio": str(wav_path)}]},
        {"role": "assistant", "content": [{"type": "text", "text": "<wait>"}]},
    ]

    # 1. Arrow-struct conversation column (no images column)
    ds_struct = DatasetDict({"train": Dataset.from_list([{"conversation": conv}])})
    assert _declares_images_locally(ds_struct, "conversation") is True
    assert dataset_image_evidence(ds_struct) is not None

    # 2. JSON-string conversation column (no images column)
    ds_json = DatasetDict({"train": Dataset.from_list([{"conversation": json.dumps(conv)}])})
    assert _declares_images_locally(ds_json, "conversation") is True

    # 3. Full is_vlm_run_across_ranks with Gemma4Config
    args = SimpleNamespace(images_field=None, conversation_field="conversation")
    cfg = Gemma4Config()
    assert is_vlm_run_across_ranks(args, "google/gemma-4-12B-it", ds_struct, config=cfg) is True
    assert is_vlm_run_across_ranks(args, "google/gemma-4-12B-it", ds_json, config=cfg) is True

    # 4. Plain text dataset still stays on text path
    ds_text = DatasetDict(
        {"train": Dataset.from_list([{"conversation": [{"role": "user", "content": "hello"}]}])}
    )
    assert is_vlm_run_across_ranks(args, "google/gemma-4-12B-it", ds_text, config=cfg) is False


def test_decoded_wav_feeds_real_gemma4_audio_feature_extractor(tmp_path):
    wavs = [tmp_path / f"chunk_{i}.wav" for i in range(3)]
    for i, p in enumerate(wavs):
        _write_wav(p, freq_hz=220.0 * (i + 1))

    clips = [decode_audio(str(p)) for p in wavs]
    fe = Gemma4AudioFeatureExtractor()
    out = fe(clips, return_tensors="pt")
    assert "input_features" in out and "input_features_mask" in out
    assert out["input_features"].shape[0] == 3
    assert out["input_features"].dtype == torch.float32
    assert out["input_features_mask"].shape[:2] == out["input_features"].shape[:2]
    assert torch.isfinite(out["input_features"]).all()
