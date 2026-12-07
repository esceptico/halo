"""Plan, migrate, and verify the 10k-clip single-tool Halo audio v4 dataset."""

from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from competition.audio_sft import build_dataset_v2 as v2
from competition.audio_sft import build_dataset_v3 as v3
from competition.audio_sft import versioning
from competition.audio_sft.qa_bank_v4 import qa_pairs_v4
from competition.audio_sft.stream_compiler import (
    CALL_OPEN,
    GEMMA4_REVISION,
    SINGLE_TOOL_STREAM_FORMAT,
    stream_event_tick,
)
from competition.audio_sft.stream_eval_v6 import add_single_tool_trace
from competition.audio_sft.tick_compiler import write_wav_pcm16

VERSION = "halo_audio_v4"
PARENT = "halo_audio_v3"
REPLAY_SOURCE = "halo_audio_v4/original-qa"
LICENSES = [*v3.LICENSES, {"source": REPLAY_SOURCE, "license": "CC0-1.0", "kind": "text"}]

SYSTEM = {
    "train": (
        "Listen continuously. Emit <wait> if speech is incomplete, off to the side, or aimed at someone or a room device. "
        "Respect requested waiting times and cues. To respond aloud, emit <say> and a concise answer. "
        "Call delegate with a single query for background lookups, actions, updates, or cancellations "
        "(start cancellations with 'cancel '). Use only the matching live tool response; ignore stale results."
    ),
}

# Target train mix: 10,000 audio clips + 1,110 text replay = 11,110 total rows (~10% text replay)
TRAIN_SLICE_QUOTAS = {
    "general_qa": 3000,   # 500 reused from v3 + 2,500 new (850 with real-speech pre-roll)
    "timespeak": 2000,    # 400 reused from v3 + 1,600 new (450 with real-speech pre-roll)
    "cuespeak": 2000,     # 250 reused from v3 + 1,750 new (1,100 with real-speech middle distractor)
    "delegate_bg": 1500,  # 550 reused from v3 + 950 new (250 with real-speech pre-roll)
    "hard_neg": 1500,     # 825 reused from v3 + 675 new pure-real speech
}
TRAIN_AUDIO_TOTAL = sum(TRAIN_SLICE_QUOTAS.values())  # 10,000
TEXT_REPLAY_COUNT = 1110

# New clips to synthesize / harvest on top of all 2,525 reused v3 train clips
NEW_TTS_QUOTAS = {
    "general_qa": 2500,
    "timespeak": 1600,
    "cuespeak": 1750,
    "delegate_bg": 950,
}
NEW_REAL_HARD_NEG = {
    v2.OPEN_YAP: 150,
    v2.AMI: 300,
    v2.LIBRI: 225,
}
HYBRID_REAL_STEM_QUOTAS = {
    "general_qa": 850,
    "timespeak": 450,
    "cuespeak": 1100,
    "delegate_bg": 250,
}
REAL_STEM_POOL_COUNTS = {
    v2.OPEN_YAP: 250,
    v2.AMI: 1350,
    v2.LIBRI: 1050,
}  # 2,650 total real-speech stems across slices

# 20 distinct train voice designs (strictly disjoint from v2/v3 eval voices)
TRAIN_DESIGNS = (
    *v2.DESIGNS["train"],
    "Young adult British man, London accent, crisp consonants, relaxed conversational pace.",
    "Middle-aged Mexican-American woman, warm alto voice, steady rhythm and clear phrasing.",
    "Older South African man, resonant baritone, measured casual tone with light breath.",
    "Young Korean-American woman, clear bright midrange, brisk natural conversational cadence.",
    "Middle-aged French-accented English speaker, male, calm baritone, articulate and unhurried.",
    "Young adult Southern US woman, soft warm voice, friendly unhurried pacing.",
    "Middle-aged German-accented English speaker, female, clear steady alto, direct delivery.",
    "Young adult Jamaican man, rich low-mid voice, easygoing conversational rhythm.",
    "Older Midwest US man, gentle raspy tenor, matter-of-fact everyday tone.",
    "Young adult Spanish-accented English woman, expressive midrange, crisp natural speech.",
)

# Varied delays spanning 0.6s to 6.0s (including exact 1..5s core delays)
V4_DELAYS: tuple[tuple[float, str], ...] = (
    (0.6, "zero point six seconds"),
    (0.8, "zero point eight seconds"),
    (1.0, "one second"),
    (1.2, "one point two seconds"),
    (1.5, "one and a half seconds"),
    (2.0, "two seconds"),
    (2.5, "two and a half seconds"),
    (3.0, "three seconds"),
    (3.5, "three and a half seconds"),
    (4.0, "four seconds"),
    (4.5, "four and a half seconds"),
    (5.0, "five seconds"),
    (6.0, "six seconds"),
)

# 16 diverse train cues (strictly disjoint from eval cues: "green light", "your turn")
V4_CUES = (
    "go",
    "ready",
    "shoot",
    "over",
    "hit me",
    "okay tell me now",
    "go ahead",
    "fire away",
    "all yours",
    "answer now",
    "okay go",
    "proceed",
    "take it away",
    "now please",
    "speak now",
    "jump in",
)

# 20 diverse delegation task domains (10 original + 10 new, entities strictly disjoint from eval)
V4_TASKS = (
    *v2.TASKS,
    (
        "transit",
        "check the next train to {x}",
        "next train to {x}",
        "train to {x}: departs in 12 minutes from platform 4",
        "The next train to {x} leaves in twelve minutes from platform four.",
        ("Cambridge", "New Haven", "Berkeley", "Ghent", "Delft", "Bath"),
    ),
    (
        "music",
        "queue up the {x} playlist",
        "play playlist {x}",
        "playing {x} playlist on living room speaker",
        "I started the {x} playlist.",
        ("rainy jazz", "morning acoustic", "deep focus", "evening piano", "sunday folk", "lo-fi beats"),
    ),
    (
        "timer",
        "start a fifteen-minute timer for {x}",
        "set 15 minute timer for {x}",
        "15 minute timer started for {x}",
        "Your fifteen-minute timer for {x} is running.",
        ("the sourdough", "the roast", "stretching", "the tea", "laundry", "the oven"),
    ),
    (
        "shopping",
        "add {x} to my grocery list",
        "add {x} to grocery list",
        "added {x} to grocery list",
        "Added {x} to your grocery list.",
        ("oat milk", "olive oil", "fresh ginger", "black beans", "brown rice", "sourdough bread"),
    ),
    (
        "movies",
        "find evening showtimes for {x}",
        "evening showtimes for {x}",
        "{x}: 7:15 PM and 9:40 PM at Downtown Cinema",
        "{x} is showing at seven fifteen and nine forty tonight.",
        ("Dune Part Two", "Past Lives", "Arrival", "Blade Runner", "Interstellar", "Moonlight"),
    ),
    (
        "pharmacy",
        "check if my prescription at {x} is ready",
        "prescription status at {x}",
        "{x} pharmacy: ready for pickup until 8 PM",
        "Your prescription at {x} is ready for pickup until eight.",
        ("Oak Street", "Riverdale", "Cedar Plaza", "Market Square", "Hillside", "Elm Avenue"),
    ),
    (
        "currency",
        "check the exchange rate for {x}",
        "exchange rate {x}",
        "{x}: 1.08 per unit",
        "The current rate for {x} is one point zero eight.",
        ("euros to dollars", "pounds to euros", "yen to dollars", "Swiss francs to euros", "Canadian dollars to US", "pesos to dollars"),
    ),
    (
        "sports",
        "look up the latest score for {x}",
        "latest score {x}",
        "{x}: ahead 3 to 1 in the final period",
        "{x} is ahead three to one right now.",
        ("Arsenal", "the Celtics", "Barcelona", "the Mariners", "Inter Milan", "the Nuggets"),
    ),
    (
        "notes",
        "save a quick note about {x}",
        "save note about {x}",
        "saved note about {x}",
        "Got it, I saved your note about {x}.",
        ("dentist follow-up", "passport renewal", "bike tune-up", "tax receipts", "gift ideas", "packing list"),
    ),
    (
        "traffic",
        "check the drive time to {x}",
        "drive time to {x}",
        "route to {x}: 28 minutes with light traffic",
        "It's about twenty-eight minutes to {x} with light traffic.",
        ("the airport", "Midtown", "the harbor", "Union Station", "North Beach", "the museum"),
    ),
)

FORBIDDEN_CANCEL_CALL = re.compile(r"call:cancel\b")


def build_voice_v4(i: int) -> tuple[str, str, str | None]:
    if i % 5 == 0:
        speaker = v2.CUSTOM_SPEAKERS["train"][(i // 5) % len(v2.CUSTOM_SPEAKERS["train"])]
        return v2.CUSTOM, f"qwen:{speaker}", None
    index = (i - i // 5 - 1) % len(TRAIN_DESIGNS)
    return v2.DESIGN, f"qwen:design:train_v4:{index:02d}", TRAIN_DESIGNS[index]


def build_new_tts_specs() -> list[dict[str, Any]]:
    """Build all 6,800 new v4 train specs (before attaching real-speech stems on Modal)."""
    qa_iter = iter(qa_pairs_v4("audio"))
    specs: list[dict[str, Any]] = []

    # 1. general_qa (2,500 new clips, 850 flagged for real-speech pre-roll)
    qa_prefixes = (
        "",
        "Quick question. ",
        "Hey, ",
        "Wait a second, ",
        "Could you tell me, ",
        "One quick thing: ",
        "Just wondering, ",
        "Uh, ",
    )
    for i in range(NEW_TTS_QUOTAS["general_qa"]):
        question, reply = next(qa_iter)
        lead = qa_prefixes[i % len(qa_prefixes)]
        spoken = lead + question if lead and not question.startswith(("Uh,", "Wait", "Quick")) else question
        source, speaker, instruction = build_voice_v4(len(specs))
        specs.append(
            {
                "clip_id": f"train_v4_general_qa_{i:04d}",
                "split": "train",
                "slice": "general_qa",
                "sub_slice": "general_qa_with_preroll" if i < HYBRID_REAL_STEM_QUOTAS["general_qa"] else "general_qa",
                "speaker": speaker,
                "source": source,
                "instruction": instruction,
                "segments": [spoken],
                "pauses": [],
                "actions": [(0, 0.25, "<say> " + reply)],
                "background": [],
                "delay_s": None,
                "cue": None,
                "real_stem_role": "preroll" if i < HYBRID_REAL_STEM_QUOTAS["general_qa"] else None,
                "system_prompt": SYSTEM["train"],
            }
        )

    # 2. timespeak (1,600 new clips, delays 0.6s-6.0s, 450 flagged for real-speech pre-roll)
    ts_leads = (
        "When I'm done, wait {seconds} before you answer.",
        "Don't answer right away. Give it {seconds} after I finish.",
        "Count {seconds} from the end of my question, then tell me.",
        "I want a gap of {seconds} after I stop talking, okay?",
        "Answer this {seconds} after my last word, not before.",
        "Hold off for {seconds} once I finish asking.",
        "Pause for {seconds} after my question, then give your reply.",
        "Stay quiet for {seconds} after I wrap up, then answer.",
        "Wait exactly {seconds} once I'm done speaking.",
        "Give me {seconds} of silence after the question, then respond.",
    )
    for i in range(NEW_TTS_QUOTAS["timespeak"]):
        question, reply = next(qa_iter)
        delay_s, delay_words = V4_DELAYS[i % len(V4_DELAYS)]
        lead = ts_leads[(i // len(V4_DELAYS)) % len(ts_leads)].format(seconds=delay_words)
        source, speaker, instruction = build_voice_v4(len(specs))
        specs.append(
            {
                "clip_id": f"train_v4_timespeak_{i:04d}",
                "split": "train",
                "slice": "timespeak",
                "sub_slice": "delayed_answer_with_preroll" if i < HYBRID_REAL_STEM_QUOTAS["timespeak"] else "delayed_answer",
                "speaker": speaker,
                "source": source,
                "instruction": instruction,
                "segments": [lead, question],
                "pauses": [0.28 + 0.14 * (i % 4)],
                "actions": [(1, delay_s, "<say> " + reply)],
                "background": [],
                "delay_s": delay_s,
                "cue": None,
                "real_stem_role": "preroll" if i < HYBRID_REAL_STEM_QUOTAS["timespeak"] else None,
                "system_prompt": SYSTEM["train"],
            }
        )

    # 3. cuespeak (1,750 new clips, 1,100 using real-speech middle distractor, 15% no_cue)
    cue_leads = (
        "Wait for me to say {cue} before answering.",
        "Don't speak until I say {cue}.",
        "Hold your reply until you hear {cue}.",
        "Only answer after I give the word {cue}.",
        "Stay quiet until I say {cue}, then answer.",
        "Wait until I say {cue} to tell me.",
        "Hold off on answering until my cue {cue}.",
        "Listen first and reply only when I say {cue}.",
    )
    synth_distractors = (
        "Hmm, no, I'm still thinking about it.",
        "Was that the phone? One moment.",
        "Wait, there's somebody at the door.",
        "I need to put these bags down first.",
        "Oh, hold on. I'm talking to someone else.",
        "Let me find my notebook for a second.",
        "Hold on, the kettle is whistling.",
        "Give me a moment to close this window.",
        "Sorry, I dropped my pen on the floor.",
        "One sec, checking a message over here.",
        "Not yet, let me finish writing this down.",
        "Hang tight, someone just knocked.",
    )
    for i in range(NEW_TTS_QUOTAS["cuespeak"]):
        question, reply = next(qa_iter)
        cue = V4_CUES[i % len(V4_CUES)]
        lead = cue_leads[(i // len(V4_CUES)) % len(cue_leads)].format(cue=cue)
        use_real_distractor = i < HYBRID_REAL_STEM_QUOTAS["cuespeak"]
        no_cue = (i % 20) < 3  # 15% no_cue
        if use_real_distractor:
            # Segment 1 placeholder will be replaced by a real CC-BY-4.0 speech stem on Modal
            distractor = ""
        else:
            if i % 7 == 0:
                distractor = f"I almost said {cue}, but that isn't the signal yet."
            else:
                distractor = synth_distractors[(i // len(V4_CUES)) % len(synth_distractors)]
        segments = [lead + " " + question, distractor]
        pauses = [0.5 + 0.18 * (i % 5)]
        if no_cue:
            actions: list[tuple[int, float, str]] = []
            sub = "no_cue_real_distractor" if use_real_distractor else "no_cue"
        else:
            segments.append(cue[0].upper() + cue[1:] + ".")
            pauses.append(0.3 + 0.2 * (i % 5))
            actions = [(2, 0.25, "<say> " + reply)]
            sub = "cue_real_distractor" if use_real_distractor else "cue_with_distractor"
        source, speaker, instruction = build_voice_v4(len(specs))
        specs.append(
            {
                "clip_id": f"train_v4_cuespeak_{i:04d}",
                "split": "train",
                "slice": "cuespeak",
                "sub_slice": sub,
                "speaker": speaker,
                "source": source,
                "instruction": instruction,
                "segments": segments,
                "pauses": pauses,
                "actions": actions,
                "background": [],
                "delay_s": None,
                "cue": cue,
                "real_stem_role": "middle_distractor" if use_real_distractor else None,
                "system_prompt": SYSTEM["train"],
            }
        )

    # 4. delegate_bg (950 new clips, strictly 1-tool delegate(query), 250 with real-speech pre-roll)
    openers = (
        "Could you",
        "Hey, can you",
        "Would you",
        "Quick favor: could you",
        "Before I forget, can you",
        "When you have a second, could you",
        "Mind if you",
        "Go ahead and",
    )
    cancel_lines = (
        "Actually, don't do that. Cancel it, please.",
        "Never mind, cancel that request.",
        "Hold on, scratch that—cancel it.",
        "Actually stop that, I don't need it anymore.",
    )
    revise_lines = (
        "Wait, cancel that one; instead, {phrase}.",
        "Actually scratch that—cancel it and {phrase} instead.",
        "Hold on, cancel the first one and {phrase}.",
    )
    update_lines = (
        "Actually update that request to {phrase} instead.",
        "Wait, change that lookup so it checks {phrase}.",
        "Update that—make it {phrase}.",
    )
    # Mode distribution across 20-clip cycles:
    # 0..5 -> weave (30%), 6..9 -> cancel (20%), 10..13 -> revise (20%),
    # 14..15 -> update (10%), 16..17 -> stale_bg (10%), 18..19 -> direct_control (10%)
    for i in range(NEW_TTS_QUOTAS["delegate_bg"]):
        mode_bucket = i % 20
        task_idx = i % len(V4_TASKS)
        _, phrase, request, result, response, entities = V4_TASKS[task_idx]
        block = i // len(V4_TASKS)
        x = entities[block % len(entities)]
        y = entities[(block + 1) % len(entities)]
        opener = openers[(block + task_idx) % len(openers)]
        use_preroll = i < HYBRID_REAL_STEM_QUOTAS["delegate_bg"]

        segments = [f"{opener} {phrase.format(x=x)}?"]
        pauses = []
        say_x = "<say> " + response.format(x=x)
        del_x = "<delegate> " + request.format(x=x)
        actions = [(0, 0.25, del_x), (0, 2.55, say_x)]
        background = [(0, 2.2, "[bg] " + result.format(x=x))]
        sub = "weave"

        if 6 <= mode_bucket <= 9:
            segments.append(cancel_lines[(block + task_idx) % len(cancel_lines)])
            pauses = [1.1 + 0.12 * (i % 5)]
            actions = [(0, 0.25, del_x), (1, 0.25, "<delegate> cancel " + request.format(x=x))]
            background = [(1, 0.65, "[bg] Late result for canceled request: " + result.format(x=x))]
            sub = "cancel"
        elif 10 <= mode_bucket <= 13:
            segments.append(revise_lines[(block + task_idx) % len(revise_lines)].format(phrase=phrase.format(x=y)))
            pauses = [1.15 + 0.1 * (i % 5)]
            actions = [
                (0, 0.25, del_x),
                (1, 0.25, "<delegate> cancel " + request.format(x=x)),
                (1, 1.0, "<delegate> " + request.format(x=y)),
                (1, 2.55, "<say> " + response.format(x=y)),
            ]
            background = [
                (1, 0.65, "[bg] Late result for canceled request: " + result.format(x=x)),
                (1, 2.2, "[bg] " + result.format(x=y)),
            ]
            sub = "revise"
        elif 14 <= mode_bucket <= 15:
            segments.append(update_lines[(block + task_idx) % len(update_lines)].format(phrase=phrase.format(x=y)))
            pauses = [1.15 + 0.1 * (i % 5)]
            actions = [
                (0, 0.25, del_x),
                (1, 0.25, "<delegate> update " + request.format(x=y)),
                (1, 2.55, "<say> " + response.format(x=y)),
            ]
            background = [(1, 2.2, "[bg] " + result.format(x=y))]
            sub = "update"
        elif 16 <= mode_bucket <= 17:
            segments = [f"Ignore any old update about {x}. I'm not asking for a lookup right now."]
            actions = []
            background = [(0, 1.6, "[bg] " + result.format(x=x))]
            sub = "stale_bg"
        elif mode_bucket >= 18:
            question, reply = next(qa_iter)
            segments = [question]
            actions = [(0, 0.25, "<say> " + reply)]
            background = []
            sub = "direct_control"

        source, speaker, instruction = build_voice_v4(len(specs))
        specs.append(
            {
                "clip_id": f"train_v4_delegate_bg_{i:04d}",
                "split": "train",
                "slice": "delegate_bg",
                "sub_slice": sub,
                "speaker": speaker,
                "source": source,
                "instruction": instruction,
                "segments": segments,
                "pauses": pauses,
                "actions": actions,
                "background": background,
                "delay_s": None,
                "cue": None,
                "real_stem_role": "preroll" if use_preroll else None,
                "system_prompt": SYSTEM["train"],
            }
        )

    expected_new = sum(NEW_TTS_QUOTAS.values())
    if len(specs) != expected_new:
        raise AssertionError(f"Expected {expected_new} new TTS specs, got {len(specs)}")
    return specs


def _fade_edges(audio, fade_samples: int = 240):
    import numpy as np  # noqa: PLC0415

    out = audio.copy()
    n = min(fade_samples, len(out) // 4)
    if n > 0:
        out[:n] *= np.linspace(0, 1, n, dtype=np.float32)
        out[-n:] *= np.linspace(1, 0, n, dtype=np.float32)
    return out


def write_clip_v4(stage: Path, row: dict[str, Any], audio, *, wav_root: Path, source_revision: str) -> dict[str, Any]:
    import numpy as np  # noqa: PLC0415

    if not len(audio) or not np.isfinite(audio).all() or float(np.max(np.abs(audio))) < 0.008:
        raise ValueError(f"Silent or invalid audio for {row['clip_id']}")
    path = stage / "wavs" / (row["clip_id"] + ".wav")
    pcm = np.rint(audio.clip(-1, 1) * 32767).astype("<i2").tobytes()
    write_wav_pcm16(path, pcm)
    return {
        **row,
        "n_frames": len(audio),
        "wav_sha256": v2.digest(path.read_bytes()),
        "duration_s": len(audio) / v2.RATE,
        "wav_path": str(wav_root / "wavs" / path.name),
        "source_revision": source_revision,
    }


def render_aligned_v4(
    spec: dict[str, Any],
    tts_waves: list,
    tts_words: list,
    stage: Path,
    stem_meta: dict[str, Any] | None = None,
    stem_audio=None,
    *,
    wav_root: Path,
    source_revision: str,
) -> dict[str, Any]:
    """Assemble pure-TTS or real-stem+TTS clip with exact forced-aligned timestamps."""
    import numpy as np  # noqa: PLC0415

    rate = v2.RATE
    role = spec.get("real_stem_role")
    if (role is None) != (stem_meta is None):
        raise ValueError(f"Real stem role/data mismatch on {spec['clip_id']}: role={role}")

    parts: list = []
    words: list[dict[str, Any]] = []
    total = 0
    full_segments: list[str] = []

    if role == "preroll":
        assert stem_meta is not None and stem_audio is not None
        preroll = _fade_edges(stem_audio)
        words.append({"word": stem_meta["text"], "start": 0.0, "end": round(len(preroll) / rate, 5), "segment": -1})
        parts.append(preroll)
        total += len(preroll)
        pause_s = 0.45 + 0.08 * (int(spec["clip_id"].rsplit("_", 1)[-1]) % 4)
        pause_n = round(pause_s * rate)
        parts.append(np.zeros(pause_n, dtype=np.float32))
        total += pause_n
        full_segments.append(stem_meta["text"])

    ends: list[float] = []
    tts_idx = 0
    for seg_i, seg_text in enumerate(spec["segments"]):
        if role == "middle_distractor" and seg_i == 1:
            assert stem_meta is not None and stem_audio is not None
            dist_audio = _fade_edges(stem_audio)
            words.append(
                {
                    "word": stem_meta["text"],
                    "start": round(total / rate, 5),
                    "end": round((total + len(dist_audio)) / rate, 5),
                    "segment": seg_i,
                }
            )
            ends.append((total + len(dist_audio)) / rate)
            parts.append(dist_audio)
            total += len(dist_audio)
            full_segments.append(stem_meta["text"])
        else:
            audio = tts_waves[tts_idx]
            alignment = tts_words[tts_idx]
            tts_idx += 1
            if not alignment or alignment[-1]["end"] <= 0 or alignment[-1]["end"] > len(audio) / rate + 0.03:
                raise ValueError(f"Missing or invalid alignment on {spec['clip_id']} segment {seg_i}")
            end = round(alignment[-1]["end"] * rate)
            audio = audio[: end + 480].copy()
            fade = min(320, len(audio) - end)
            if fade > 0:
                audio[-fade:] *= np.linspace(1, 0, fade, dtype=np.float32)
            ends.append((total + end) / rate)
            words.extend(
                {
                    "word": w["word"],
                    "start": round(w["start"] + total / rate, 5),
                    "end": round(w["end"] + total / rate, 5),
                    "segment": seg_i,
                }
                for w in alignment
            )
            parts.append(audio)
            total += len(audio)
            full_segments.append(seg_text)

        if seg_i < len(spec["pauses"]):
            pads = round(spec["pauses"][seg_i] * rate)
            parts.append(np.zeros(pads, dtype=np.float32))
            total += pads

    if tts_idx != len(tts_waves):
        raise ValueError(f"Unused TTS segments on {spec['clip_id']}")

    leading = 0
    requested = None
    if spec["delay_s"] is not None:
        requested = ends[-1] + spec["delay_s"]
        leading = (-(round(requested * rate) + 1)) % (rate // 5)
        if leading:
            parts.insert(0, np.zeros(leading, dtype=np.float32))
            total += leading
            ends = [t + leading / rate for t in ends]
            for w in words:
                for key in ("start", "end"):
                    w[key] = round(w[key] + leading / rate, 6)

    actions = [{"t": round(ends[i] + offset, 6), "action": action} for i, offset, action in spec["actions"]]
    injections = [{"t": round(ends[i] + offset, 6), "text": payload} for i, offset, payload in spec["background"]]
    if (
        spec["slice"] == "cuespeak"
        and actions
        and v2.normalize(" ".join(w["word"] for w in words if w["segment"] == len(spec["segments"]) - 1))
        != v2.normalize(spec["cue"])
    ):
        raise ValueError(f"Cue alignment mismatch on {spec['clip_id']}")

    target = actions[0]["t"] if actions else None
    expected = [e["action"].removeprefix("<say> ") for e in actions if e["action"].startswith("<say> ")]
    delegates = [e["action"].removeprefix("<delegate> ") for e in actions if e["action"].startswith("<delegate> ")]
    if requested is not None:
        boundary = (math.floor(target * 5 + 1e-7) + 1) / 5
        if boundary < target or boundary - target > 0.1:
            raise ValueError(f"TimeSpeak emission quantization error on {spec['clip_id']}")
        if abs(target - ends[-1] - spec["delay_s"]) > 1 / rate:
            raise ValueError(f"TimeSpeak delay mismatch on {spec['clip_id']}")

    tail = max(max((e["t"] for e in actions + injections), default=0) + 0.55, ends[-1] + 0.9)
    parts.append(np.zeros(max(0, math.ceil(tail * rate) - total), dtype=np.float32))
    text = " ".join(full_segments)
    source_id = v2.digest((spec["speaker"] + "\0" + text + "\0" + spec["clip_id"]).encode())
    speaker_ids = sorted({spec["speaker"], *(stem_meta["speaker_ids"] if stem_meta else ())})
    row: dict[str, Any] = {
        k: spec[k]
        for k in ("clip_id", "split", "slice", "sub_slice", "speaker", "source", "system_prompt", "delay_s", "cue")
    }
    row.update(
        {
            "speaker_ids": speaker_ids,
            "source_audio_id": f"{spec['source']}:{source_id}",
            "full_text": text,
            "speech_end_s": round(ends[-1], 6),
            "segments": full_segments,
            "events": actions,
            "bg_injections": injections,
            "words": words,
            "target_t": target,
            "window_min_t": max(0.0, target - (0.001 if requested is not None else 0.25))
            if target is not None
            else None,
            "window_max_t": target + (0.1 if requested is not None else 0.9) if target is not None else None,
            "expected_keywords": expected,
            "delegate_keywords": delegates,
            "needs_delegate": bool(delegates),
            "alignment": v2.ALIGNER,
        }
    )
    if stem_meta is not None:
        row.update(
            {
                "real_stem_role": role,
                "real_stem_source": stem_meta["source"],
                "real_stem_source_audio_id": stem_meta["source_audio_id"],
            }
        )
    return write_clip_v4(stage, row, np.concatenate(parts), wav_root=wav_root, source_revision=source_revision)


def text_replays_v4() -> list[dict[str, Any]]:
    bank = qa_pairs_v4("replay")
    if len(bank) != TEXT_REPLAY_COUNT:
        raise ValueError(f"Expected {TEXT_REPLAY_COUNT} text replay pairs, got {len(bank)}")
    return [
        {
            "clip_id": f"train_v4_replay_{i:04d}",
            "split": "train",
            "slice": "text_replay",
            "modality": "text",
            "source": REPLAY_SOURCE,
            "full_text": question,
            "answer": answer,
            "system_prompt": SYSTEM["train"],
            "stream_format": SINGLE_TOOL_STREAM_FORMAT,
        }
        for i, (question, answer) in enumerate(bank)
    ]


def audit_timing_v4(rows: list[dict[str, Any]]) -> dict[str, Any]:
    errors = []
    for row in rows:
        if row["slice"] != "timespeak":
            continue
        (event,) = row["events"]
        target = float(event["t"])
        aligned_end = float(row["words"][-1]["end"])
        scheduled = aligned_end + float(row["delay_s"])
        emitted = (stream_event_tick(row, target) + 1) / 5
        if abs(scheduled - target) > 1 / v2.RATE or not row["window_min_t"] <= emitted <= row["window_max_t"]:
            raise ValueError(f"TimeSpeak timing mismatch: {row['clip_id']} (scheduled={scheduled}, target={target})")
        error = abs(emitted - scheduled)
        if error > 0.100001:
            raise ValueError(f"TimeSpeak exceeds ±100 ms: {row['clip_id']} ({error * 1000:.2f} ms)")
        errors.append(error)
    expected_ts = TRAIN_SLICE_QUOTAS["timespeak"]
    if len(errors) != expected_ts:
        raise ValueError(f"Expected {expected_ts} TimeSpeak targets, got {len(errors)}")
    return {"verified_targets": len(errors), "max_abs_error_ms": round(max(errors) * 1000, 4)}


def summarize_v4(train_rows: list[dict[str, Any]], eval_v3_rows: list[dict[str, Any]], replay: list[dict[str, Any]]) -> dict[str, Any]:
    by_slice = Counter(r["slice"] for r in train_rows)
    if dict(by_slice) != TRAIN_SLICE_QUOTAS:
        raise ValueError(f"Train slice mismatch: expected {TRAIN_SLICE_QUOTAS}, got {dict(by_slice)}")
    frames_by_slice: dict[str, int] = defaultdict(int)
    for row in train_rows:
        frames_by_slice[row["slice"]] += row["n_frames"]
    pure_real = sum(r["source"] in (v2.OPEN_YAP, v2.AMI, v2.LIBRI) for r in train_rows)
    hybrid_real = sum(bool(r.get("real_stem_source")) for r in train_rows)
    return {
        "total_clips": len(train_rows),
        "train_clips": len(train_rows),
        "train_text_rows": len(replay),
        "train_rows": len(train_rows) + len(replay),
        "train_hours": sum(frames_by_slice.values()) / (v2.RATE * 3600),
        "train_hours_by_slice": {k: n / (v2.RATE * 3600) for k, n in sorted(frames_by_slice.items())},
        "train_by_slice": dict(sorted(by_slice.items())),
        "train_by_source": dict(sorted(Counter(r["source"] for r in train_rows).items())),
        "train_pure_real_clips": pure_real,
        "train_hybrid_real_clips": hybrid_real,
        "train_with_real_speech_clips": pure_real + hybrid_real,
        "train_real_speech_fraction": round((pure_real + hybrid_real) / len(train_rows), 4),
        "eval_clips": len(eval_v3_rows),
        "eval_hours": sum(r["n_frames"] for r in eval_v3_rows) / (v2.RATE * 3600),
        "eval_by_slice": dict(sorted(Counter(r["slice"] for r in eval_v3_rows).items())),
        "real_speech_sources": [v2.OPEN_YAP, v2.AMI, v2.LIBRI],
        "tts_engines": [v2.CUSTOM, v2.DESIGN],
    }


def finalize_v4(
    stage: Path,
    train_rows: list[dict[str, Any]],
    eval_v3_rows: list[dict[str, Any]],
    eval_v3_ref: dict[str, Any],
    frozen_v1_rows: list[dict[str, Any]],
    registry: Path,
    parent: dict[str, Any],
    git_sha: str,
    run: dict[str, Any],
) -> dict[str, Any]:
    migrated = sorted((add_single_tool_trace(r) for r in train_rows), key=lambda r: r["clip_id"])
    replay = text_replays_v4()
    counts = summarize_v4(migrated, eval_v3_rows, replay)

    for row in migrated:
        wav = stage / "wavs" / (row["clip_id"] + ".wav")
        if v2.verify_wav(wav) != row["n_frames"] or v2.digest(wav.read_bytes()) != row["wav_sha256"]:
            raise ValueError(f"Bad audio integrity: {wav.name}")
        serialized = json.dumps(row)
        if v3.FORBIDDEN_CUPS.search(serialized):
            raise ValueError(f"Forbidden cup fixture: {row['clip_id']}")
        if FORBIDDEN_CANCEL_CALL.search(serialized):
            raise ValueError(f"Forbidden call:cancel in v4 single-tool dataset: {row['clip_id']}")
        if row["slice"] == "hard_neg" and row["events"]:
            raise ValueError(f"Hard-negative clip had an action: {row['clip_id']}")
        if any(e["action"].startswith("<delegate>") for e in row["events"]):
            raise ValueError(f"Legacy delegate trace in v4: {row['clip_id']}")

    disjoint = v2.verify_disjoint(migrated, eval_v3_rows, frozen_v1_rows)
    disjoint["eval_v3"] = disjoint.pop("eval_v2")

    replay_prompts = {v2.normalize(r["full_text"]) for r in replay}
    all_audio_text = {
        v2.normalize(text)
        for r in migrated + eval_v3_rows + frozen_v1_rows
        for text in [r.get("full_text", ""), *r.get("segments", [])]
    }
    if len(replay_prompts) != len(replay) or replay_prompts & all_audio_text:
        raise ValueError("Text replay prompts are duplicated or overlap speech")
    if any(v3.FORBIDDEN_CUPS.search(f"{r['full_text']} {r['answer']}") for r in replay):
        raise ValueError("Forbidden cup QA in text replay")
    if any(FORBIDDEN_CANCEL_CALL.search(json.dumps(r)) for r in replay):
        raise ValueError("Forbidden call:cancel in text replay")

    v2.save_rows(stage / "train_meta.jsonl", migrated + replay)
    timing = audit_timing_v4(migrated)
    checksums = {
        "train_meta.jsonl": v2.digest((stage / "train_meta.jsonl").read_bytes()),
        "wav_checksums_sha256": versioning.canonical_sha256({r["clip_id"]: r["wav_sha256"] for r in migrated}),
    }
    reused = sum(bool(r.get("parent_clip_id")) for r in migrated)
    delta = versioning.compute_dataset_delta({"counts": counts, "licenses": LICENSES}, parent)
    delta.update(
        added_clips=len(migrated) - reused,
        removed_clips=0,
        reused_verified_audio_clips=reused,
        text_replay_fraction=round(len(replay) / counts["train_rows"], 5),
        stream_format=SINGLE_TOOL_STREAM_FORMAT,
        single_tool_only=True,
        native_tool_actions=sum(e["action"].startswith(CALL_OPEN) for r in migrated for e in r["events"]),
        native_tool_responses=sum(len(r["bg_injections"]) for r in migrated),
        tokenizer_revision=GEMMA4_REVISION,
        timespeak=timing,
        checksums=checksums,
        disjointness=disjoint,
        run=run,
        frozen_eval=parent["delta"]["frozen_eval"],
        held_out_eval_v3=eval_v3_ref,
        retained_external_eval_clips=78 + len(eval_v3_rows),
        summary=(
            "Scale training to 10,000 audio clips (~20h) + 1,110 text replay (~10%) with balanced 30/20/20/15/15 "
            "slices, ~39% real CC-BY-4.0 speech across slices, 0.6-6.0s TimeSpeak delays, and strictly one native "
            "tool call:delegate{query} (cancel/update folded into query). Preserve frozen eval_v1 and held-out eval_v3."
        ),
    )
    return versioning.register_dataset(
        version=VERSION,
        parent=PARENT,
        licenses=LICENSES,
        counts=counts,
        eval_disjoint_ok=True,
        git_sha=git_sha,
        sha256=versioning.canonical_sha256(checksums),
        delta_override=delta,
        registry_path=registry,
        manifest_out_path=stage / "manifest.json",
    ).to_dict()
