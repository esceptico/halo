"""Tick-independent raw-audio metadata and 200 ms PCM WAV tick compiler for Halo SFT."""

from __future__ import annotations

import math
import wave
from pathlib import Path
from typing import Any

SAMPLE_RATE = 16_000
TICK_MS = 200
SAMPLES_PER_TICK = SAMPLE_RATE * TICK_MS // 1000  # 3200 samples


def read_wav_pcm16(path: str | Path) -> tuple[bytes, int]:
    """Read a mono 16-bit PCM WAV file and return (raw_pcm_bytes, sample_rate)."""
    with wave.open(str(path), "rb") as wf:
        if wf.getnchannels() != 1 or wf.getsampwidth() != 2:
            raise ValueError(
                f"Expected mono 16-bit PCM WAV at {path}, got "
                f"channels={wf.getnchannels()} sampwidth={wf.getsampwidth()}"
            )
        sr = wf.getframerate()
        return wf.readframes(wf.getnframes()), sr


def write_wav_pcm16(path: str | Path, pcm_bytes: bytes, sample_rate: int = SAMPLE_RATE) -> None:
    """Write mono 16-bit PCM bytes to a WAV file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)


def slice_wav_to_ticks(
    wav_path: str | Path,
    out_dir: str | Path,
    tick_ms: int = TICK_MS,
    max_duration_s: float | None = None,
) -> list[str]:
    """Slice a 16 kHz mono 16-bit PCM WAV into fixed-duration tick WAV files.

    Zero-pads the final chunk to exactly ``tick_ms`` so every audio tick has uniform length.
    Returns sorted list of absolute tick WAV paths.
    """
    pcm, sr = read_wav_pcm16(wav_path)
    if sr != SAMPLE_RATE:
        raise ValueError(f"Expected {SAMPLE_RATE} Hz WAV at {wav_path}, got {sr} Hz")

    bytes_per_tick = (sr * tick_ms // 1000) * 2  # 2 bytes per int16 sample
    if max_duration_s is not None:
        max_bytes = int(math.ceil(max_duration_s * sr)) * 2
        pcm = pcm[:max_bytes]

    n_ticks = max(1, math.ceil(len(pcm) / bytes_per_tick))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    paths: list[str] = []
    for idx in range(n_ticks):
        start = idx * bytes_per_tick
        chunk = pcm[start : start + bytes_per_tick]
        if len(chunk) < bytes_per_tick:
            chunk = chunk + b"\x00" * (bytes_per_tick - len(chunk))
        tick_path = out_dir / f"tick_{idx:04d}.wav"
        write_wav_pcm16(tick_path, chunk, sample_rate=sr)
        paths.append(str(tick_path))
    return paths


def time_to_tick(t_sec: float, tick_ms: int = TICK_MS) -> int:
    """Convert a continuous timestamp in seconds to its 0-based tick index."""
    if t_sec <= 0.0:
        return 0
    return int(math.floor(t_sec / (tick_ms / 1000.0) + 1e-9))


def compile_clip_to_messages(
    record: dict[str, Any],
    tick_paths: list[str],
    tick_ms: int = TICK_MS,
) -> dict[str, Any]:
    """Compile a tick-independent clip metadata record into Halo's Arrow-safe messages format.

    Every ``content`` field is strictly a list of typed dicts so PyArrow never sees mixed
    string/list schemas in the ``messages`` column.

    Expected ``record`` fields:
      - ``system_prompt``: str
      - ``events``: list of dicts with ``{"t": float, "action": str}`` (sorted by ``t``)
      - ``bg_injections``: optional list of dicts with ``{"t": float, "text": str}``
    """
    n_ticks = len(tick_paths)
    action_by_tick: dict[int, str] = {}
    for ev in record.get("events", []):
        k = min(max(0, time_to_tick(float(ev["t"]), tick_ms=tick_ms)), n_ticks - 1)
        action_by_tick[k] = str(ev["action"]).strip()

    bg_by_tick: dict[int, list[str]] = {}
    for bg in record.get("bg_injections", []):
        k = min(max(0, time_to_tick(float(bg["t"]), tick_ms=tick_ms)), n_ticks - 1)
        bg_by_tick.setdefault(k, []).append(str(bg["text"]).strip())

    messages: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": [{"type": "text", "text": str(record["system_prompt"])}],
        }
    ]

    for idx, wav_path in enumerate(tick_paths):
        user_content: list[dict[str, Any]] = [{"type": "audio", "audio": wav_path}]
        if idx in bg_by_tick:
            bg_block = "\n".join(bg_by_tick[idx])
            user_content.append({"type": "text", "text": bg_block})
        messages.append({"role": "user", "content": user_content})

        assistant_text = action_by_tick.get(idx, "<wait>")
        messages.append(
            {
                "role": "assistant",
                "content": [{"type": "text", "text": assistant_text}],
            }
        )

    return {
        "clip_id": record["clip_id"],
        "split": record["split"],
        "slice": record["slice"],
        "messages": messages,
    }
