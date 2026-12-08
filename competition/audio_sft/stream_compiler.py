"""Stripped-wrapper 200 ms continuous streaming compiler for Gemma 4 raw-audio SFT.

Instead of wrapping every 200 ms audio tick in full `<|turn>user` / `<|audio>` / `<audio|>` /
`<|turn>model` chat turns (which degrades Gemma 4 audio comprehension), this compiler opens
a single continuous `<|audio>` stream and interleaves:
  - 5 raw-audio soft tokens (`audio_token_id=258881`, 40 ms each = 200 ms)
  - optional background results (masked from loss)
  - one-token wait (`.`), `<say>`, or a tool call (native in format v3).
"""

from __future__ import annotations

import array
import math
import re
import sys
import wave
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Protocol

from competition.audio_sft.tick_compiler import SAMPLE_RATE, TICK_MS, time_to_tick

AUDIO_TOKEN_ID = 258881
AUDIO_BOS_TOKEN_ID = 256000
AUDIO_SAMPLES_PER_TOKEN = 640
AUDIO_TOKENS_PER_TICK = (SAMPLE_RATE * TICK_MS // 1000) // AUDIO_SAMPLES_PER_TOKEN  # 5
STREAM_WAIT_TOKEN = "."
NATIVE_STREAM_FORMAT = "v3"
SINGLE_TOOL_STREAM_FORMAT = "v4"
GEMMA4_REVISION = "43c9d014b231474fa7212dbb48a762566c2b255d"
TOOL_OPEN, TOOL_CLOSE = "<|tool>", "<tool|>"
CALL_OPEN, CALL_CLOSE = "<|tool_call>", "<tool_call|>"
RESPONSE_OPEN, RESPONSE_CLOSE = "<|tool_response>", "<tool_response|>"
TOOL_QUOTE = '<|"|>'


def _tool_string(value: str) -> str:
    if not value.strip() or "<" in value or "\n" in value or "\r" in value:
        raise ValueError("Invalid Gemma tool string")
    return f"{TOOL_QUOTE}{value}{TOOL_QUOTE}"


def _tool_declaration(name: str, description: str, query_description: str) -> str:
    q = _tool_string
    return (
        f"{TOOL_OPEN}declaration:{name}{{description:{q(description)},parameters:{{"
        f"properties:{{query:{{description:{q(query_description)},type:{q('STRING')}}}}},"
        f"required:[{q('query')}],type:{q('OBJECT')}}}}}{TOOL_CLOSE}"
    )


TOOL_DECLARATIONS = (
    _tool_declaration("delegate", "Start background work.", "The background request."),
    _tool_declaration("cancel", "Cancel an active background task.", "The background request to cancel."),
)
SINGLE_TOOL_DECLARATIONS = (
    _tool_declaration(
        "delegate",
        "Start, update, or cancel background work.",
        "The background request, including any update or cancellation.",
    ),
)


def native_tool_call(name: str, query: str) -> str:
    if name not in ("delegate", "cancel"):
        raise ValueError(f"Unexpected tool {name!r}")
    return f"{CALL_OPEN}call:{name}{{query:{_tool_string(query)}}}{CALL_CLOSE}"


def native_tool_response(request_id: str, result: str) -> str:
    return (
        f"{RESPONSE_OPEN}response:delegate{{request_id:{_tool_string(request_id)},"
        f"result:{_tool_string(result)},status:{_tool_string('completed')}}}{RESPONSE_CLOSE}"
    )


def verify_native_tool_tokenizer(tokenizer: TokenizerLike) -> dict[str, int]:
    tokens = (TOOL_OPEN, TOOL_CLOSE, CALL_OPEN, CALL_CLOSE, RESPONSE_OPEN, RESPONSE_CLOSE, TOOL_QUOTE)
    ids = {token: tokenizer.encode(token, add_special_tokens=False) for token in tokens}
    if any(len(parts) != 1 for parts in ids.values()) or len({tuple(parts) for parts in ids.values()}) != len(tokens):
        raise ValueError(f"Gemma 4 tokenizer does not have distinct native tool tokens: {ids}")
    return {token: parts[0] for token, parts in ids.items()}


class TokenizerLike(Protocol):
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]: ...


def adapt_system_prompt_for_stream(system_prompt: str) -> str:
    """Adapt a tick-based system prompt to the stripped-wrapper `.` wait format.

    Preserves strict train/eval prompt disjointness by applying a deterministic token-level
    substitution of `<wait>` -> `.`.
    """
    adapted = re.sub(r"<wait>", STREAM_WAIT_TOKEN, system_prompt)
    return adapted


def load_tick_wavs_float32(tick_paths: list[str | Path]) -> list[float]:
    """Load and concatenate 200 ms mono 16-bit 16 kHz PCM tick WAVs into float32 [-1, 1]."""
    samples_per_tick = SAMPLE_RATE * TICK_MS // 1000
    out: list[float] = []
    for p in tick_paths:
        with wave.open(str(p), "rb") as wf:
            if wf.getnchannels() != 1 or wf.getsampwidth() != 2 or wf.getframerate() != SAMPLE_RATE:
                raise ValueError(
                    f"Unexpected WAV format at {p}: ch={wf.getnchannels()} "
                    f"sw={wf.getsampwidth()} sr={wf.getframerate()}"
                )
            raw = wf.readframes(wf.getnframes())
        arr = array.array("h")
        arr.frombytes(raw)
        # Ensure exact 3200 samples per 200 ms tick
        if len(arr) < samples_per_tick:
            arr.extend([0] * (samples_per_tick - len(arr)))
        elif len(arr) > samples_per_tick:
            arr = arr[:samples_per_tick]
        out.extend(v / 32768.0 for v in arr)
    return out


SAMPLES_PER_TICK = SAMPLE_RATE * TICK_MS // 1000


def iter_stream_audio(record: dict[str, Any]) -> Iterator[list[float]]:
    """Yield 200 ms PCM chunks; only the final continuous chunk is zero-padded."""
    if record.get("tick_paths"):
        for path in record["tick_paths"]:
            yield load_tick_wavs_float32([path])
        return
    path = record["wav_path"]
    with wave.open(str(path), "rb") as wf:
        if (wf.getnchannels(), wf.getsampwidth(), wf.getframerate()) != (1, 2, SAMPLE_RATE):
            raise ValueError(f"Expected mono 16-bit {SAMPLE_RATE} Hz PCM at {path}")
        if wf.getnframes() != record["n_frames"]:
            raise ValueError(f"WAV frame count disagrees with metadata at {path}")
        for start in range(0, wf.getnframes(), SAMPLES_PER_TICK):
            remaining = min(SAMPLES_PER_TICK, wf.getnframes() - start)
            samples = array.array("h")
            samples.frombytes(wf.readframes(remaining))
            if len(samples) != remaining:
                raise ValueError(f"Truncated WAV at {path}")
            if sys.byteorder != "little":
                samples.byteswap()
            yield [v / 32768.0 for v in samples] + [0.0] * (SAMPLES_PER_TICK - remaining)


def stream_tick_count(record: dict[str, Any]) -> int:
    if record.get("tick_paths"):
        return len(record["tick_paths"])
    return math.ceil(record.get("n_frames", 0) / SAMPLES_PER_TICK)


def stream_event_tick(record: dict[str, Any], t: float, tick_ms: int = TICK_MS) -> int:
    """v2 events become available at the first tick end at or after t."""
    if record.get("tick_paths"):
        idx = time_to_tick(t, tick_ms=tick_ms)
    else:
        idx = math.ceil(t * 1000 / tick_ms - 1e-9) - 1
    return min(max(0, idx), stream_tick_count(record) - 1)


def stream_bg_by_tick(record: dict[str, Any], tick_ms: int = TICK_MS) -> dict[int, list[str]]:
    grouped: dict[int, list[str]] = {}
    for bg in record.get("bg_injections", []):
        k = stream_event_tick(record, float(bg["t"]), tick_ms)
        grouped.setdefault(k, []).append(str(bg["text"]).strip())
    return grouped


def build_stream_prefix_ids(
    processor: Any, system_prompt: str, *, native: bool = False, single_tool: bool = False
) -> list[int]:
    """Build the Gemma 4 prefix token IDs up to and including the single `<|audio>` opener."""
    adapted = adapt_system_prompt_for_stream(system_prompt)
    if single_tool:
        adapted += "\n" + "".join(SINGLE_TOOL_DECLARATIONS)
    elif native:
        adapted += "\n" + "".join(TOOL_DECLARATIONS)
    messages = [
        {"role": "system", "content": [{"type": "text", "text": adapted}]},
        {"role": "user", "content": [{"type": "audio"}]},
    ]
    prompt_text = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False,
    )
    # `apply_chat_template` emits `<|audio|>` as the placeholder before processor expansion;
    # slice right before `<|audio|>` and append the single `<|audio>` (`256000`) stream opener.
    if "<|audio>" in prompt_text:
        prefix_text = prompt_text[: prompt_text.find("<|audio>") + len("<|audio>")]
        ids = processor.tokenizer.encode(prefix_text, add_special_tokens=False)
    elif "<|audio|>" in prompt_text:
        prefix_text = prompt_text[: prompt_text.find("<|audio|>")]
        ids = processor.tokenizer.encode(prefix_text, add_special_tokens=False)
        ids.append(AUDIO_BOS_TOKEN_ID)
    else:
        raise ValueError(
            f"Expected '<|audio>' or '<|audio|>' in Gemma 4 chat template, got: {prompt_text!r}"
        )
    if not ids or ids[-1] != AUDIO_BOS_TOKEN_ID:
        if AUDIO_BOS_TOKEN_ID in ids:
            ids = ids[: ids.index(AUDIO_BOS_TOKEN_ID) + 1]
        else:
            ids.append(AUDIO_BOS_TOKEN_ID)
    return ids


def build_text_replay_sequence(
    record: dict[str, Any], processor: Any, *, action_weight: float
) -> dict[str, Any]:
    """Use the same system/tool context and supervise only the assistant answer."""
    decls = SINGLE_TOOL_DECLARATIONS if record.get("stream_format") == SINGLE_TOOL_STREAM_FORMAT else TOOL_DECLARATIONS
    adapted = adapt_system_prompt_for_stream(record["system_prompt"]) + "\n" + "".join(decls)
    prompt = processor.apply_chat_template(
        [
            {"role": "system", "content": [{"type": "text", "text": adapted}]},
            {"role": "user", "content": [{"type": "text", "text": record["full_text"]}]},
        ],
        tokenize=False,
        add_generation_prompt=True,
    )
    tokenizer = processor.tokenizer
    prefix = tokenizer.encode(prompt, add_special_tokens=False)
    answer = tokenizer.encode("<say> " + record["answer"] + "<turn|>", add_special_tokens=False)
    return {
        "input_ids": prefix + answer,
        "labels": [-100] * len(prefix) + answer,
        "loss_weights": [0.0] * len(prefix) + [action_weight] * len(answer),
        "mm_token_type_ids": [0] * (len(prefix) + len(answer)),
        "is_wait_mask": [False] * (len(prefix) + len(answer)),
        "is_action_mask": [False] * len(prefix) + [True] * len(answer),
        "n_audio_tokens": 0,
        "n_wait_tokens": 0,
        "n_action_tokens": len(answer),
    }


def resolve_stream_special_ids(tokenizer: TokenizerLike) -> tuple[int, int]:
    """Return `(wait_token_id, newline_token_id)` and verify both are single tokens."""
    wait_ids = tokenizer.encode(STREAM_WAIT_TOKEN, add_special_tokens=False)
    if len(wait_ids) != 1:
        raise ValueError(f"Expected single token for {STREAM_WAIT_TOKEN!r}, got {wait_ids}")
    nl_ids = tokenizer.encode("\n", add_special_tokens=False)
    if len(nl_ids) != 1:
        raise ValueError(f"Expected single token for newline, got {nl_ids}")
    return int(wait_ids[0]), int(nl_ids[0])


def build_stream_sequence(
    record: dict[str, Any],
    tokenizer: TokenizerLike,
    prefix_ids: list[int],
    wait_token_id: int,
    newline_token_id: int,
    *,
    audio_token_id: int = AUDIO_TOKEN_ID,
    audio_tokens_per_tick: int = AUDIO_TOKENS_PER_TICK,
    wait_weight: float = 0.2,
    action_weight: float = 1.0,
    tick_ms: int = TICK_MS,
) -> dict[str, Any]:
    """Compile one clip record into stripped-wrapper streaming token arrays for weighted SFT.

    Returns a dict with:
      - `input_ids`: list[int]
      - `labels`: list[int] (`-100` on prefix, audio tokens, and `[bg]` injections)
      - `loss_weights`: list[float] (`0.0` on masked, `wait_weight` on `.`, `action_weight` on actions)
      - `mm_token_type_ids`: list[int] (`3` on audio tokens, `0` elsewhere)
      - `is_wait_mask`: list[bool] (True on supervised wait tokens)
      - `is_action_mask`: list[bool] (True on supervised `<say>`/`<delegate>` tokens)
      - `n_ticks`, `n_audio_tokens`, `n_wait_tokens`, `n_action_tokens`
    """
    n_ticks = stream_tick_count(record)
    if n_ticks <= 0:
        raise ValueError(f"Clip {record.get('clip_id')} has no audio ticks")

    stream_fmt = record.get("stream_format")
    is_native_fmt = stream_fmt in (NATIVE_STREAM_FORMAT, SINGLE_TOOL_STREAM_FORMAT)
    action_by_tick: dict[int, str] = {}
    for ev in record.get("events", []):
        k = stream_event_tick(record, float(ev["t"]), tick_ms)
        if k in action_by_tick and not record.get("tick_paths"):
            raise ValueError(f"Clip {record['clip_id']} has multiple actions on tick {k}")
        action = str(ev["action"]).strip()
        if is_native_fmt and action.startswith("<delegate>"):
            raise ValueError(f"Legacy tool call in native stream {record['clip_id']}")
        if stream_fmt == SINGLE_TOOL_STREAM_FORMAT and "call:cancel" in action:
            raise ValueError(f"Forbidden call:cancel in single-tool stream {record['clip_id']}")
        action_by_tick[k] = action

    bg_by_tick = stream_bg_by_tick(record, tick_ms)
    if is_native_fmt and any(
        not (line.startswith(RESPONSE_OPEN) and line.endswith(RESPONSE_CLOSE))
        for lines in bg_by_tick.values() for line in lines
    ):
        raise ValueError(f"Legacy background result in native stream {record['clip_id']}")

    input_ids: list[int] = list(prefix_ids)
    labels: list[int] = [-100] * len(prefix_ids)
    loss_weights: list[float] = [0.0] * len(prefix_ids)
    mm_token_type_ids: list[int] = [0] * len(prefix_ids)
    is_wait_mask: list[bool] = [False] * len(prefix_ids)
    is_action_mask: list[bool] = [False] * len(prefix_ids)
    tick_positions: list[int] = []

    n_audio_tokens = 0
    n_wait_tokens = 0
    n_action_tokens = 0

    for idx in range(n_ticks):
        # 1) 200 ms raw-audio soft tokens (5 tokens = 3200 samples)
        input_ids.extend([audio_token_id] * audio_tokens_per_tick)
        labels.extend([-100] * audio_tokens_per_tick)
        loss_weights.extend([0.0] * audio_tokens_per_tick)
        mm_token_type_ids.extend([3] * audio_tokens_per_tick)
        is_wait_mask.extend([False] * audio_tokens_per_tick)
        is_action_mask.extend([False] * audio_tokens_per_tick)
        n_audio_tokens += audio_tokens_per_tick

        # 2) Optional background result injection (masked from loss)
        if idx in bg_by_tick:
            bg_text = "\n" + "\n".join(bg_by_tick[idx]) + "\n"
            bg_ids = tokenizer.encode(bg_text, add_special_tokens=False)
            input_ids.extend(bg_ids)
            labels.extend([-100] * len(bg_ids))
            loss_weights.extend([0.0] * len(bg_ids))
            mm_token_type_ids.extend([0] * len(bg_ids))
            is_wait_mask.extend([False] * len(bg_ids))
            is_action_mask.extend([False] * len(bg_ids))

        # 3) Supervised model action at tick `idx`
        tick_positions.append(len(input_ids))
        act_text = action_by_tick.get(idx)
        if not act_text or act_text == "<wait>":
            input_ids.append(wait_token_id)
            labels.append(wait_token_id)
            loss_weights.append(wait_weight)
            mm_token_type_ids.append(0)
            is_wait_mask.append(True)
            is_action_mask.append(False)
            n_wait_tokens += 1
        else:
            # Encode body and newline separately so trailing punctuation never merges with `\n`
            act_ids = tokenizer.encode(act_text, add_special_tokens=False) + [newline_token_id]
            input_ids.extend(act_ids)
            labels.extend(act_ids)
            loss_weights.extend([action_weight] * len(act_ids))
            mm_token_type_ids.extend([0] * len(act_ids))
            is_wait_mask.extend([False] * len(act_ids))
            is_action_mask.extend([True] * len(act_ids))
            n_action_tokens += len(act_ids)

    expected_audio = n_ticks * audio_tokens_per_tick
    if n_audio_tokens != expected_audio:
        raise AssertionError(f"Audio token mismatch: {n_audio_tokens} != {expected_audio}")

    return {
        "clip_id": record["clip_id"],
        "split": record.get("split", ""),
        "slice": record.get("slice", ""),
        "input_ids": input_ids,
        "labels": labels,
        "loss_weights": loss_weights,
        "mm_token_type_ids": mm_token_type_ids,
        "is_wait_mask": is_wait_mask,
        "is_action_mask": is_action_mask,
        "tick_positions": tick_positions,
        "n_ticks": n_ticks,
        "n_audio_tokens": n_audio_tokens,
        "n_wait_tokens": n_wait_tokens,
        "n_action_tokens": n_action_tokens,
    }


def normalize_stream_action_for_eval(raw_text: str) -> str:
    """Convert a raw stripped-wrapper tick output into `eval_metrics.parse_action` format."""
    s = (raw_text or "").strip()
    if not s:
        return ""
    if s == STREAM_WAIT_TOKEN:
        return "<wait>"
    first_line = s.splitlines()[0].strip()
    if first_line == STREAM_WAIT_TOKEN:
        return "<wait>"
    return first_line
