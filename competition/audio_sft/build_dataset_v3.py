"""Build halo_audio_v3 from verified v2 audio and new, disjoint synthetic speech."""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from pathlib import Path

from competition.audio_sft import build_dataset_v2 as v2
from competition.audio_sft import versioning
from competition.audio_sft.stream_compiler import (
    CALL_OPEN,
    GEMMA4_REVISION,
    NATIVE_STREAM_FORMAT,
    native_tool_call,
    native_tool_response,
    stream_event_tick,
)

VERSION = "halo_audio_v3"
PARENT = "halo_audio_v2"
REPLAY_SOURCE = "halo_audio_v3/original-qa"
LICENSES = [*v2.LICENSES, {"source": REPLAY_SOURCE, "license": "CC0-1.0", "kind": "text"}]
SYSTEM = {
    "train": (
        "Listen continuously. Emit <wait> if speech is incomplete, off to the side, or aimed at someone or a room device. "
        "Respect requested waiting times and cues. To respond aloud, emit <say> and a concise answer. "
        "Call delegate for work that needs a background lookup or action; call cancel for the active request when asked. "
        "Use only the matching live tool response; ignore stale results."
    ),
    "eval": (
        "You are a real-time voice assistant. Hold silence with <wait> through incomplete speech and unrelated chatter, "
        "including instructions to other people or devices. Speak with <say> and a short answer only when invited, "
        "after any requested time or signal. Use delegate for background work and cancel to stop the same request. "
        "Use current matching tool results, not old updates."
    ),
}
NEGATIVES = 275
CLIP_COUNTS = {"train": 2250 + NEGATIVES, "eval": 160}
FORBIDDEN_CUPS = re.compile(r"\b(?:387[, ]?072|468[, ]?648)\b|(?:\b\d{6,}\s+cups\b)", re.IGNORECASE)


def add_native_trace(row: dict) -> dict:
    """Migrate annotations (including v1 in memory), retaining times and frozen files."""
    dispatches = []
    events = []
    for event in row.get("events", []):
        action = event["action"]
        if action.startswith("<delegate> cancel "):
            action = native_tool_call("cancel", action.removeprefix("<delegate> cancel "))
        elif action.startswith("<delegate> "):
            action = native_tool_call("delegate", action.removeprefix("<delegate> "))
            dispatches.append((float(event["t"]), f"r{len(dispatches) + 1}"))
        events.append({**event, "action": action})
    bg = []
    for entry in row.get("bg_injections", []):
        result = entry["text"].removeprefix("[bg] ").strip()
        late = result.startswith("Late result for canceled request: ")
        prior = [request_id for t, request_id in dispatches if t <= float(entry["t"])]
        stale = late or row.get("sub_slice") == "stale_bg" or not prior
        request_id = prior[-1] if prior else "r0"
        bg.append(
            {
                **entry,
                "text": native_tool_response(request_id, result.removeprefix("Late result for canceled request: ")),
                "request_id": request_id,
                "stale": stale,
            }
        )
    return {**row, "events": events, "bg_injections": bg, "stream_format": NATIVE_STREAM_FORMAT}


def side_negative_specs() -> list[dict]:
    """New conversational and room-device distractors, strictly wait-only."""
    names = ("Maya", "David", "Alex", "Sofia", "Jordan", "Nina", "Sam", "Omar", "Mei", "Ravi", "Clara")
    conversations = (
        "{name}, did you leave your mug on the porch?",
        "I can see your jacket from here, {name}.",
        "{name}, pass me the yellow notebook when you're done.",
        "{name}, there's someone waiting for you outside.",
        "No, {name}, the calendar is in the second drawer.",
        "{name}, can I borrow your pencil for a moment?",
        "One second, {name}, I'm pouring water.",
        "{name}, hold that end while I fold the blanket.",
        "I'll tell you after dinner, {name}.",
        "{name}, is that your bag or mine?",
        "{name}, we're going to miss the first song.",
        "That's not what I meant, {name}. Look at this one.",
        "{name}, call over to the others when you're ready.",
        "I left you a seat by the window, {name}.",
        "{name}, give me a minute to tie my shoes.",
    )
    room_names = ("study", "den", "kitchen", "guest room", "hallway", "office", "garage", "basement", "attic")
    devices = (
        "Turn on the {room} lamp.",
        "Dim the {room} lights a little.",
        "Mute the speaker in the {room}.",
        "Set the {room} thermostat to twenty.",
        "Switch off the fan in the {room}.",
        "Play the next track on the {room} speaker.",
        "Close the {room} blinds.",
        "Lower the volume in the {room}.",
        "Make the {room} lighting warm white.",
        "Pause the radio in the {room}.",
    )
    other = (
        "Bonjour, Maya. Your seat's the one by the door.",
        "Hola, David. Alex is already upstairs.",
        "Buenos dias, Sofia. I brought the blue folder.",
        "Ciao, Nina. I'll see you tomorrow.",
        "Guten Morgen, Sam. Want another slice of toast?",
        "Salut, Clara. Those are your keys, right?",
        "Namaste, Ravi. The others have gone out.",
        "Ni hao, Mei. Leave the lid there, please.",
        "Konnichiwa, Alex. I'll be over in a second.",
        "Salaam, Omar. That's my phone buzzing.",
        "Oi, Jordan. Hang on, the kettle's still boiling.",
        "Merci, Maya. Can you nudge the door closed?",
        "Gracias, David. Meet me by the lift.",
        "Si, Sofia. Go ahead without me.",
        "Danke, Sam. I'm just setting the table.",
        "Arrivederci, Nina. Take your scarf with you.",
        "Au revoir, Clara. I'll get that for you later.",
        "Adios, Alex. Don't leave your book behind.",
        "Shukran, Omar. The letter's under the mat.",
        "Boa noite, Jordan. I'll catch up with you later.",
    )
    groups = (
        ("side_conversation", [line.format(name=name) for line in conversations for name in names]),
        ("room_device", [line.format(room=room) for line in devices for room in room_names]),
        ("background_greeting", other),
    )
    specs = []
    for kind, lines in groups:
        for line in lines:
            i = len(specs)
            source, speaker, instruction = v2.build_voice(i, "train")
            specs.append(
                {
                    "clip_id": f"train_v3_negative_{i:04d}",
                    "split": "train",
                    "slice": "hard_neg",
                    "sub_slice": kind,
                    "speaker": speaker,
                    "source": source,
                    "instruction": instruction,
                    "segments": [line],
                    "pauses": [],
                    "actions": [],
                    "background": [],
                    "delay_s": None,
                    "cue": None,
                    "system_prompt": SYSTEM["train"],
                }
            )
    if len(specs) != NEGATIVES:
        raise AssertionError(len(specs))
    return specs


def synthetic_replacements(split: str) -> list[dict]:
    from competition.audio_sft.qa_bank_v3 import qa_pairs  # noqa: PLC0415

    rows = v2.build_synthetic(split, qa_provider=iter(qa_pairs(split)).__next__)
    return [
        {**r, "clip_id": r["clip_id"].replace("_v2_", "_v3_", 1), "system_prompt": SYSTEM[split]}
        for r in rows
        if r["slice"] != "delegate_bg" or r["sub_slice"] == "direct_control"
    ]


def is_reusable(row: dict) -> bool:
    return row["slice"] == "hard_neg" or (row["slice"] == "delegate_bg" and row["sub_slice"] != "direct_control")


def text_replays(audio_train_count: int) -> list[dict]:
    from competition.audio_sft.qa_bank_v3 import qa_pairs  # noqa: PLC0415

    n_text = round(audio_train_count / 9)
    bank = qa_pairs("replay")
    if len(bank) < n_text:
        raise ValueError(f"Need {n_text} independent text-only questions")
    return [
        {
            "clip_id": f"train_v3_replay_{i:04d}",
            "split": "train",
            "slice": "text_replay",
            "modality": "text",
            "source": REPLAY_SOURCE,
            "full_text": question,
            "answer": answer,
            "system_prompt": SYSTEM["train"],
            "stream_format": NATIVE_STREAM_FORMAT,
        }
        for i, (question, answer) in enumerate(bank[:n_text])
    ]


def audit_timing(rows: list[dict]) -> dict:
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
            raise ValueError(f"TimeSpeak timing mismatch: {row['clip_id']}")
        error = abs(emitted - scheduled)
        if error > 0.100001:
            raise ValueError(f"TimeSpeak exceeds ±100 ms: {row['clip_id']}")
        errors.append(error)
    if len(errors) != 432:
        raise ValueError(f"Expected 432 TimeSpeak targets, got {len(errors)}")
    return {"verified_targets": len(errors), "max_abs_error_ms": round(max(errors) * 1000, 4)}


def summarize(rows: list[dict], replay: list[dict]) -> dict:
    counts = {
        "total_clips": len(rows),
        "train_text_rows": len(replay),
        "real_speech_sources": [v2.OPEN_YAP, v2.AMI, v2.LIBRI],
        "tts_engines": [v2.CUSTOM, v2.DESIGN],
    }
    for split, quota in CLIP_COUNTS.items():
        subset = [r for r in rows if r["split"] == split]
        if len(subset) != quota:
            raise ValueError(f"Expected {quota} {split} audio clips; got {len(subset)}")
        frames = defaultdict(int)
        for row in subset:
            frames[row["slice"]] += row["n_frames"]
        counts.update(
            {
                f"{split}_clips": len(subset),
                f"{split}_hours": sum(frames.values()) / (v2.RATE * 3600),
                f"{split}_by_slice": dict(Counter(r["slice"] for r in subset)),
                f"{split}_by_source": dict(Counter(r["source"] for r in subset)),
            }
        )
    counts["train_rows"] = counts["train_clips"] + len(replay)
    return counts


def finalize(
    stage: Path, rows: list[dict], frozen: list[dict], registry: Path, parent: dict, git_sha: str, run: dict
) -> dict:
    rows = sorted((add_native_trace(r) for r in rows), key=lambda r: r["clip_id"])
    train = [r for r in rows if r["split"] == "train"]
    evaluation = [r for r in rows if r["split"] == "eval"]
    replay = text_replays(len(train))
    counts = summarize(rows, replay)
    for row in rows:
        wav = stage / "wavs" / (row["clip_id"] + ".wav")
        if v2.verify_wav(wav) != row["n_frames"] or v2.digest(wav.read_bytes()) != row["wav_sha256"]:
            raise ValueError(f"Bad audio integrity: {wav.name}")
        if FORBIDDEN_CUPS.search(v2.json.dumps(row)):
            raise ValueError(f"Forbidden cup fixture: {row['clip_id']}")
        if row["sub_slice"] in {"side_conversation", "room_device", "background_greeting"} and row["events"]:
            raise ValueError(f"Negative clip had an action: {row['clip_id']}")
        if any(e["action"].startswith("<delegate>") for e in row["events"]):
            raise ValueError(f"Legacy delegate trace: {row['clip_id']}")
    disjoint = v2.verify_disjoint(train, evaluation, frozen)
    disjoint["eval_v3"] = disjoint.pop("eval_v2")
    qa_train = [r for r in train if r["sub_slice"] == "general_qa" or r["sub_slice"] == "followup"]
    qa_prompts = {v2.normalize(r["segments"][0]) for r in qa_train}
    qa_answers = {v2.normalize(r["expected_keywords"][0]) for r in qa_train}
    if len(qa_prompts) != 500 or len(qa_answers) != 500:
        raise ValueError("Expected 500 distinct training general QA prompts and answers")
    replay_prompts = {v2.normalize(r["full_text"]) for r in replay}
    all_audio_text = {
        v2.normalize(text) for r in rows + frozen for text in [r.get("full_text", ""), *r.get("segments", [])]
    }
    if len(replay_prompts) != len(replay) or replay_prompts & all_audio_text:
        raise ValueError("Text replay prompts are duplicated or overlap speech")
    if any(FORBIDDEN_CUPS.search(f"{r['full_text']} {r['answer']}") for r in replay):
        raise ValueError("Forbidden cup QA in text replay")
    for name, subset in (("train_meta.jsonl", train + replay), ("eval_v3_meta.jsonl", evaluation)):
        v2.save_rows(stage / name, subset)
    timing = audit_timing(rows)
    checksums = {name: v2.digest((stage / name).read_bytes()) for name in ("train_meta.jsonl", "eval_v3_meta.jsonl")}
    checksums["wav_checksums_sha256"] = versioning.canonical_sha256({r["clip_id"]: r["wav_sha256"] for r in rows})
    reused = sum(is_reusable(r) for r in rows if not r["clip_id"].startswith("train_v3_negative_"))
    delta = versioning.compute_dataset_delta({"counts": counts, "licenses": LICENSES}, parent)
    delta.update(
        added_clips=len(rows) - reused,
        removed_clips=parent["counts"]["total_clips"] - reused,
        reused_verified_audio_clips=reused,
        added_wait_only_clips=NEGATIVES,
        distinct_train_spoken_qa=len(qa_prompts),
        text_replay_fraction=round(len(replay) / counts["train_rows"], 5),
        stream_format=NATIVE_STREAM_FORMAT,
        native_tool_actions=sum(e["action"].startswith(CALL_OPEN) for r in rows for e in r["events"]),
        native_tool_responses=sum(len(r["bg_injections"]) for r in rows),
        tokenizer_revision=GEMMA4_REVISION,
        timespeak=timing,
        checksums=checksums,
        disjointness=disjoint,
        run=run,
        frozen_eval=parent["delta"]["frozen_eval"],
        retained_external_eval_clips=78,
        summary="Replace repeated QA across speech slices, add hard negatives and text QA replay, and migrate delegate/cancel/results to native Gemma 4 tokens. Preserve eval_v1 and verified unaffected v2 audio.",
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
