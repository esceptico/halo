"""Runtime collator for stripped-wrapper 200 ms continuous audio-stream SFT and tick-boundary DPO."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from halo.data.audio_stream import (
    AUDIO_TOKEN_ID,
    NATIVE_STREAM_FORMAT,
    SAMPLE_RATE,
    SINGLE_TOOL_STREAM_FORMAT,
    STREAM_SAY_TOKEN,
    STREAM_WAIT_TOKEN,
    TickPreference,
    build_plain_text_anchor_sequence,
    build_static_tick_preferences,
    build_stream_prefix_ids,
    build_stream_sequence,
    build_text_replay_sequence,
    iter_stream_audio,
    resolve_dpo_decision_ids,
    resolve_say_token_id,
    resolve_stream_special_ids,
    verify_native_tool_tokenizer,
)
from halo.kernels.logprobs import LABEL_IGNORE_INDEX


@dataclass(frozen=True)
class AudioStreamDpoMeta:
    """Per-example tick metadata forwarded intact to :class:`AudioStreamDPOTrainer`."""

    is_audio: bool
    slice_name: str
    tick_positions: tuple[int, ...]
    static_prefs: tuple[TickPreference, ...]
    mine_wait_ticks: tuple[int, ...]


class AudioStreamDataCollator:
    """Compile audio-stream and text-replay rows on the fly into padded model-forward tensors."""

    required_dataset_columns: tuple[str, ...] = ("record_index",)

    def __init__(
        self,
        processor: Any,
        *,
        records: Sequence[Mapping[str, Any]] | None = None,
        max_length: int | None = None,
        wait_token: str = STREAM_WAIT_TOKEN,
        say_token: str = STREAM_SAY_TOKEN,
        include_tick_preferences: bool = False,
        require_single_tool: bool = False,
    ):
        self.processor = processor
        self.tokenizer = processor.tokenizer
        self.feature_extractor = processor.feature_extractor
        self.records = records
        self.max_length = max_length
        self.wait_token = wait_token
        self.say_token = say_token
        self.include_tick_preferences = include_tick_preferences
        self.require_single_tool = require_single_tool
        self.pad_token_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 0
        self._prefix_cache: dict[
            tuple[str, bool, bool, tuple[str, ...] | None, tuple[tuple[str, str], ...]], list[int]
        ] = {}
        self.say_token_id = resolve_say_token_id(self.tokenizer, say_token=say_token)

        if include_tick_preferences:
            self.wait_id, self.newline_id, self.say_start_id, self.call_open_id = resolve_dpo_decision_ids(
                self.tokenizer, wait_token=wait_token, say_token=say_token
            )
            verify_native_tool_tokenizer(self.tokenizer)
        else:
            self.wait_id, self.newline_id = resolve_stream_special_ids(self.tokenizer, wait_token=wait_token)
            self.say_start_id = self.say_token_id
            self.call_open_id = None
            if records and any(
                rec.get("stream_format") in (NATIVE_STREAM_FORMAT, SINGLE_TOOL_STREAM_FORMAT) for rec in records
            ):
                verify_native_tool_tokenizer(self.tokenizer)

    def _resolve_record(self, example: Mapping[str, Any]) -> Mapping[str, Any]:
        if "record_index" in example:
            if self.records is None:
                raise ValueError("AudioStreamDataCollator received record_index without a records table.")
            return self.records[int(example["record_index"])]
        return example

    def _prefix_ids(
        self,
        system_prompt: str,
        *,
        native: bool,
        single_tool: bool,
        tool_declarations: Sequence[str] | None = None,
        history: Sequence[Mapping[str, Any]] | None = None,
    ) -> list[int]:
        decl_key = tuple(tool_declarations) if tool_declarations is not None else None
        hist_key = tuple(
            (str(turn.get("role", "")).strip(), str(turn.get("content", "")).strip())
            for turn in (history or ())
            if str(turn.get("role", "")).strip() in ("user", "assistant") and str(turn.get("content", "")).strip()
        )
        key = (system_prompt, native, single_tool, decl_key, hist_key)
        cached = self._prefix_cache.get(key)
        if cached is None:
            cached = build_stream_prefix_ids(
                self.processor,
                system_prompt,
                native=native,
                single_tool=single_tool,
                tool_declarations=tool_declarations,
                history=history,
                wait_token=self.wait_token,
                say_token=self.say_token,
            )
            self._prefix_cache[key] = cached
        return cached

    def __call__(self, examples: list[dict[str, Any]]) -> dict[str, Any]:
        if not examples:
            raise ValueError("AudioStreamDataCollator received an empty batch.")
        if self.include_tick_preferences and len(examples) != 1:
            raise ValueError(
                f"AudioStreamDataCollator with include_tick_preferences=True requires batch size 1, got {len(examples)}."
            )

        compiled: list[dict[str, Any]] = []
        audio_pcms: list[np.ndarray] = []
        audio_token_counts: list[int] = []
        audio_clip_ids: list[str] = []
        dpo_meta: AudioStreamDpoMeta | None = None

        for raw in examples:
            record = self._resolve_record(raw)
            modality = record.get("modality")
            if modality == "plain_text":
                seq = build_plain_text_anchor_sequence(record, self.processor, action_weight=1.0)
                if self.include_tick_preferences:
                    dpo_meta = AudioStreamDpoMeta(
                        is_audio=False,
                        slice_name=str(record.get("slice", "plain_general")),
                        tick_positions=(),
                        static_prefs=(),
                        mine_wait_ticks=(),
                    )
                compiled.append(seq)
                continue

            stream_fmt = record.get("stream_format")
            if self.require_single_tool and stream_fmt != SINGLE_TOOL_STREAM_FORMAT:
                raise ValueError(
                    f"Expected single-tool format {SINGLE_TOOL_STREAM_FORMAT!r}, got {stream_fmt!r} "
                    f"on {record.get('clip_id')!r}."
                )
            single_tool = stream_fmt == SINGLE_TOOL_STREAM_FORMAT
            native = stream_fmt in (NATIVE_STREAM_FORMAT, SINGLE_TOOL_STREAM_FORMAT)
            is_text = modality == "text"

            if is_text:
                if not native:
                    raise ValueError(f"Text replay row {record.get('clip_id')!r} requires native stream format.")
                seq = build_text_replay_sequence(
                    record,
                    self.processor,
                    action_weight=1.0,
                    wait_token=self.wait_token,
                    say_token=self.say_token,
                )
                if self.include_tick_preferences:
                    dpo_meta = AudioStreamDpoMeta(
                        is_audio=False,
                        slice_name=str(record.get("slice", "")),
                        tick_positions=(),
                        static_prefs=(),
                        mine_wait_ticks=(),
                    )
            else:
                raw_decls = record.get("tool_declarations")
                prefix = self._prefix_ids(
                    str(record["system_prompt"]),
                    native=native,
                    single_tool=single_tool,
                    tool_declarations=raw_decls if raw_decls is not None else None,
                    history=record.get("history"),
                )
                seq = build_stream_sequence(
                    record,
                    self.tokenizer,
                    prefix_ids=prefix,
                    wait_token_id=self.wait_id,
                    newline_token_id=self.newline_id,
                    say_token_id=self.say_token_id,
                    audio_token_id=AUDIO_TOKEN_ID,
                )
                pcm = np.asarray(list(iter_stream_audio(record)), dtype=np.float32).reshape(-1)
                audio_pcms.append(pcm)
                audio_token_counts.append(int(seq["n_audio_tokens"]))
                audio_clip_ids.append(str(record.get("clip_id", "")))
                if self.include_tick_preferences:
                    static_prefs, mine_wait_ticks = build_static_tick_preferences(
                        record,
                        seq["tick_positions"],
                        wait_id=self.wait_id,
                        say_start_id=int(self.say_start_id),
                        call_open_id=int(self.call_open_id),
                    )
                    dpo_meta = AudioStreamDpoMeta(
                        is_audio=True,
                        slice_name=str(record.get("slice", "")),
                        tick_positions=tuple(seq["tick_positions"]),
                        static_prefs=tuple(static_prefs),
                        mine_wait_ticks=tuple(mine_wait_ticks),
                    )
            compiled.append(seq)

        max_len = max(len(seq["input_ids"]) for seq in compiled)
        if self.max_length is not None and max_len > self.max_length:
            raise ValueError(
                f"AudioStreamDataCollator: sequence length {max_len} exceeds max_length={self.max_length}. "
                "Audio stream rows cannot be truncated without desyncing audio tokens from mel frames; "
                "increase max_length."
            )

        pads = [max_len - len(seq["input_ids"]) for seq in compiled]
        batch: dict[str, Any] = {
            "input_ids": torch.tensor(
                [seq["input_ids"] + [self.pad_token_id] * pad for seq, pad in zip(compiled, pads, strict=True)],
                dtype=torch.long,
            ),
            "attention_mask": torch.tensor(
                [[1] * len(seq["input_ids"]) + [0] * pad for seq, pad in zip(compiled, pads, strict=True)],
                dtype=torch.long,
            ),
            "labels": torch.tensor(
                [seq["labels"] + [LABEL_IGNORE_INDEX] * pad for seq, pad in zip(compiled, pads, strict=True)],
                dtype=torch.long,
            ),
            "mm_token_type_ids": torch.tensor(
                [seq["mm_token_type_ids"] + [0] * pad for seq, pad in zip(compiled, pads, strict=True)],
                dtype=torch.long,
            ),
        }

        if audio_pcms:
            fe_out = self.feature_extractor(audio_pcms, sampling_rate=SAMPLE_RATE, return_tensors="pt")
            input_features = fe_out["input_features"]
            input_features_mask = fe_out["input_features_mask"]
            for idx, (expected_tokens, clip_id) in enumerate(zip(audio_token_counts, audio_clip_ids, strict=True)):
                actual_frames = int(input_features_mask[idx].sum().item())
                if actual_frames != expected_tokens:
                    raise ValueError(
                        f"Clip {clip_id!r}: audio tokens ({expected_tokens}) != "
                        f"input_features_mask valid frames ({actual_frames})."
                    )
            batch["input_features"] = input_features
            batch["input_features_mask"] = input_features_mask

        if dpo_meta is not None:
            batch["audio_stream_dpo_meta"] = dpo_meta

        return batch
