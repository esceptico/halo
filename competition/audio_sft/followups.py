"""Paired training conversations share a request, speaker and room until the user changes course."""

import hashlib
import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from competition.audio_sft.gemma_tool_parser import format_gemma_tool_call, format_gemma_tool_response
from competition.audio_sft.stream_compiler import SINGLE_TOOL_DECLARATIONS, SINGLE_TOOL_STREAM_FORMAT
from competition.audio_sft.tick_compiler import SAMPLE_RATE, SAMPLES_PER_TICK, read_wav_pcm16
from competition.audio_sft.voice_session import CANCEL

SCRIPTS = Path(__file__).with_suffix(".jsonl")
GAPS = (0, 1, 2, 4, 6, 8, 11, 16, 34, 76, 180)  # Idle ticks between dispatch and the second recording.


@dataclass(frozen=True)
class Followup:
    id: str
    voice: str
    request: str
    cancel: str
    keep: str
    reply: str = ""
    redirect: str = ""
    query: str = ""
    result: str = ""

    def turns(self) -> tuple[str, ...]:
        return ("cancel", "keep", "redirect") if self.redirect else ("cancel", "keep")

    def recording(self, turn: str) -> str:
        text = getattr(self, turn)
        key = hashlib.sha256(f"{self.voice}\n{text}".encode()).hexdigest()
        return f"{self.id}_{turn}_{key[:16]}.wav"


def scenarios() -> Iterator[Followup]:
    seen = set()
    for line in SCRIPTS.read_text(encoding="utf-8").splitlines():
        case = Followup(**json.loads(line))
        if not case.id.isalnum() or case.id in seen:
            raise ValueError(f"Invalid or repeated follow-up ID {case.id!r}")
        seen.add(case.id)
        if len({bool(case.redirect), bool(case.query), bool(case.result)}) != 1:
            raise ValueError(f"Incomplete replacement in {case.id}")
        phrases = [getattr(case, turn).strip().casefold() for turn in ("request", *case.turns())]
        if not all(phrases) or len(set(phrases)) != len(phrases):
            raise ValueError(f"Empty or conflicting utterance in {case.id}")
        yield case


def _read(path: Path) -> np.ndarray:
    raw, rate = read_wav_pcm16(path)
    samples = np.frombuffer(raw, dtype="<i2").astype(np.int32)
    if rate != SAMPLE_RATE or not samples.size or np.max(np.abs(samples)) < 256:
        raise ValueError(f"Expected audible 16 kHz speech in {path.name}")
    return samples


def _events(case: Followup, turn: str, start: float, decision: float) -> tuple[str, list[dict], list[dict]]:
    events = [{"t": start, "action": format_gemma_tool_call("delegate", {"query": case.request})}]
    if turn == "keep":
        if not case.reply:
            return "pending_wait_only", events, []
        kind, result = "continue", case.reply
    else:
        control = CANCEL if turn == "cancel" else f"{CANCEL}; {case.query}"
        events.append({"t": decision, "action": format_gemma_tool_call("delegate", {"query": control})})
        if turn == "cancel":
            return "cancel_only", events, []
        kind, result = "redirect", case.result
    arrival = round(decision + 1.4, 1)
    events.append({"t": arrival, "action": f"<say> {result}"})
    return kind, events, [{"t": arrival, "text": format_gemma_tool_response("delegate", result)}]


def build_followups(case: Followup, source: Path, output: Path) -> Iterator[tuple[dict[str, Any], bytes]]:
    """Use one audible prefix and one duration for all outcomes of a task. Keep both spoken turns intact."""
    seed = int.from_bytes(hashlib.sha256(case.id.encode()).digest()[:4])
    rng = np.random.default_rng(seed)
    first = _read(source / case.recording("request"))
    turns = {k: _read(source / case.recording(k)) for k in case.turns()}
    if len({v.tobytes() for v in turns.values()}) != len(turns):
        raise ValueError(f"Conflicting actions for identical audio in {case.id}")
    width = SAMPLES_PER_TICK
    lead = int(rng.integers(0, 3 * width))
    dispatch = (lead + len(first) + width - 1) // width + 1
    offset = (dispatch + GAPS[seed % len(GAPS)]) * width
    # A rendered turn already includes trailing quiet. One more wait can release a queued result before a stop.
    decisions = {k: (offset + len(v) + width - 1) // width for k, v in turns.items()}
    length = (max(decisions.values()) + 19) * width
    level = int(rng.integers(5, 110))
    background = rng.integers(-level, level + 1, length, dtype=np.int32)
    gain = int(rng.integers(42, 97))
    background[lead : lead + len(first)] += first * gain // 100
    prompt = ("", "You are a helpful, natural real-time voice assistant.", "Be concise, natural, and direct.")[
        seed // len(GAPS) % 3
    ]
    for turn, samples in turns.items():
        audio = background.copy()
        audio[offset : offset + len(samples)] += samples * gain // 100
        kind, events, receipts = _events(
            case, turn, dispatch * width / SAMPLE_RATE, decisions[turn] * width / SAMPLE_RATE
        )
        key = f"v15_{case.id}_{turn}"
        yield (
            {
                "clip_id": key,
                "group_id": f"v15_followup:{case.id}",
                "split": "train",
                "slice": "delegate_barge_in",
                "sub_slice": kind,
                "source": f"kokoro/{case.voice}",
                "augmentation": f"gain{gain}_noise{level}",
                "modality": "audio_stream",
                "stream_format": SINGLE_TOOL_STREAM_FORMAT,
                "system_prompt": prompt,
                "tool_declarations": list(SINGLE_TOOL_DECLARATIONS),
                "wav_path": str(output / "wavs" / f"{key}.wav"),
                "n_frames": length,
                "duration_s": length / SAMPLE_RATE,
                "events": events,
                "bg_injections": receipts,
                "eval_spec": {"expected_events": []},
            },
            audio.astype("<i2").tobytes(),
        )
