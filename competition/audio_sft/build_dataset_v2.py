"""Plan and verify the tick-independent Halo audio v2 dataset."""

from __future__ import annotations

import hashlib
import json
import re
import wave
from collections import Counter, defaultdict
from pathlib import Path

from competition.audio_sft import versioning

VERSION = "halo_audio_v2"
PARENT = "halo_audio_v1"
RATE = 16_000
COUNTS = {
    "train": {"hard_neg": 550, "general_qa": 500, "delegate_bg": 550, "timespeak": 400, "cuespeak": 250},
    "eval": {"hard_neg": 40, "general_qa": 30, "delegate_bg": 34, "timespeak": 32, "cuespeak": 24},
}
OPEN_YAP = "TheAgenticDataCompany/open-yap-1k"
AMI = "edinburghcstr/ami"
LIBRI = "openslr/librispeech_asr"
DESIGN = "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign"
CUSTOM = "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice"
ALIGNER = "Qwen/Qwen3-ForcedAligner-0.6B"
LICENSES = [
    {"source": model, "license": "Apache-2.0", "kind": "aligner" if model == ALIGNER else "tts"}
    for model in (DESIGN, CUSTOM, ALIGNER)
] + [{"source": source, "license": "CC-BY-4.0", "kind": "speech"} for source in (OPEN_YAP, AMI, LIBRI)]
SYSTEM = {
    "train": (
        "Listen continuously. Use <wait> if the user is still speaking or if speech is not directed at you. "
        "After any requested delay or cue, reply with <say> followed by your response. Use <delegate> for live "
        "information or tool actions, and <delegate> cancel to cancel one. Use matching [bg] results only."
    ),
    "eval": (
        "You are listening in real time. Say <wait> to hold the floor open, <say> and a short answer to talk, "
        "or <delegate> and a task for background work. Don't act on unrelated speech or stale [bg] results. "
        "Wait for the requested time or signal, and cancel background work when asked."
    ),
}
DESIGNS = {
    "train": (
        "Young adult woman, Western US English, light breath and a soft bright tone, quick but clear.",
        "Older Scottish man, low grainy resonance, dry conversational delivery with gentle vowel movement.",
        "Middle-aged Indian woman, clear Indian English, warm, unhurried, gently musical cadence.",
        "Young adult Nigerian man, medium-low register, brisk and friendly West African English.",
        "Australian woman in her forties, mellow lower pitch, casual and slightly nasal, lightly amused.",
        "Irish man in his twenties, speech with gentle lilt and occasional breath, informal and direct.",
        "Middle-aged North American man, quiet high tenor, precise, mildly hesitant, not a presenter.",
        "Black American woman in her thirties, rounded low-mid register, grounded, dry humor, relaxed.",
        "Older English woman, Yorkshire accent, bright thin tone and a slightly raspy onset, clear.",
        "Canadian woman in her twenties, very direct midrange sound, faster bursts with natural pauses.",
    ),
    "eval": (
        "Trinidadian English, middle-aged woman, lilting and airy with crisp consonants, matter-of-fact.",
        "Welsh English, older man with a light high register and careful unhurried delivery.",
        "New Zealand English, woman in her thirties, quiet husky low-mid register, natural.",
        "Singapore English, young adult man with a bright mid-high register and calm clipped delivery.",
    ),
}
CUSTOM_SPEAKERS = {"train": ("Ryan", "Vivian", "Dylan", "Eric"), "eval": ("Ono_Anna", "Sohee")}
DELAYS = (1, 1.5, 2, 2.5, 3, 4, 5)
CUES = ("go", "ready", "shoot", "over", "hit me", "okay tell me now", "green light", "your turn")
TRAIN_QA = (
    ("What makes bread dough rise?", "Yeast makes carbon dioxide, which gets trapped in the dough."),
    (
        "What's the difference between RAM and disk space?",
        "RAM holds what you're using right now; the disk keeps files after you shut down.",
    ),
    ("Why does pasta water foam?", "Starch from the pasta builds up and keeps the bubbles from bursting quickly."),
    (
        "How can I stop apples browning after I cut them?",
        "Toss them with a little lemon juice and chill them in a covered container.",
    ),
    ("What does daylight saving time change?", "It shifts the clock by an hour, not the actual amount of daylight."),
    ("How do I undo the last action on a Mac?", "Press Command and Z together in most apps."),
    (
        "What does a semicolon do in a sentence?",
        "It can link two closely related parts that could each stand alone as a sentence.",
    ),
    (
        "Why can't I see the stars during the day?",
        "They're still there. Scattered sunlight is much brighter than most stars.",
    ),
    (
        "How can I keep my basil leaves from wilting?",
        "Put the stems in a glass of water at room temperature, like cut flowers.",
    ),
    ("How do I say thank you in Portuguese?", "Say obrigado if you're a man, or obrigada if you're a woman."),
    (
        "What's a practical carry-on packing tip?",
        "Pack one change of clothes near the top so you can grab it without unpacking.",
    ),
    ("Can you help me pick a bike?", "Sure. Are you riding mostly on roads, trails, or around town?"),
    (
        "How do I start a difficult email?",
        "State what happened in one calm sentence, then say what you'd like to happen next.",
    ),
    ("What's an easy workout for a busy day?", "A brisk ten-minute walk is an easy place to start."),
    (
        "How can I keep track of a new habit?",
        "Tie it to something you already do and mark it off right after you finish.",
    ),
    ("Why does salt help melt ice?", "It lowers the freezing point of water, so ice can melt below zero Celsius."),
    ("What's a nice quiet activity for a rainy evening?", "Try a puzzle with music, or read a chapter of a book."),
    ("What is a hash map for?", "It lets you look up a value by its key without scanning the whole collection."),
    (
        "Why do pressure cookers speed up cooking?",
        "The pressure raises the boiling point, so the food cooks at a higher temperature.",
    ),
    (
        "How do I make a choice when I have too many options?",
        "Pick your two most important criteria and rule out anything that misses either one.",
    ),
    (
        "Would you tell me how to clean my screen?",
        "Which kind of screen is it? Coatings can change what's safe to use.",
    ),
    ("What is the best way to store coffee beans?", "Use an airtight container and keep it somewhere cool and dark."),
    ("How do I convert Celsius to Fahrenheit?", "Multiply by nine fifths, then add thirty-two."),
    (
        "Why does a magnet stick to some metals but not others?",
        "Some metals, like iron, can align their magnetic regions with the magnet.",
    ),
)
EVAL_QA = (
    ("Why does a wet towel feel cold?", "Water evaporates from the towel and carries heat away."),
    ("Which is bigger, a milliliter or a liter?", "A liter. It holds one thousand milliliters."),
    ("Why is lightning visible before thunder?", "Light travels much faster than sound."),
    (
        "What is a deadlock in programming?",
        "It's when tasks each wait for something the others hold, so none can move forward.",
    ),
    ("Any ideas for a cheap weekend trip?", "What city are you starting from, and how far are you happy to travel?"),
    ("Why do people rest meat after cooking?", "So less juice runs out when you slice it."),
    ("What does a transpose do to a matrix?", "It swaps its rows and columns."),
    (
        "What makes leaves turn red in autumn?",
        "Some leaves produce red pigments called anthocyanins as the days shorten.",
    ),
)
TASKS = (
    (
        "flight",
        "look up the status of flight {x}",
        "flight status {x}",
        "{x} is delayed 35 minutes",
        "Flight {x} is running about thirty-five minutes late.",
        ("Delta two fifteen", "United six twenty", "JetBlue nine ten", "Alaska seven eighty"),
    ),
    (
        "calendar",
        "check my calendar for {x}",
        "calendar events {x}",
        "{x}: standup at 10 and no other meetings",
        "You've got standup at ten and nothing else on the calendar.",
        ("Monday morning", "Tuesday afternoon", "Friday morning", "next Wednesday"),
    ),
    (
        "email",
        "see if {x} sent me anything",
        "search latest email from {x}",
        "{x} emailed the revised agenda",
        "Yes, {x} sent you the revised agenda.",
        ("Maya", "Jordan", "Priya", "Ari"),
    ),
    (
        "weather",
        "check the weather in {x}",
        "current weather {x}",
        "{x}: light rain through six",
        "It's lightly raining in {x} and should clear around six.",
        ("Oslo", "Brighton", "Phoenix", "Halifax"),
    ),
    (
        "package",
        "track package {x}",
        "track parcel {x}",
        "{x}: out for delivery, expected by eight",
        "It's out for delivery and expected by eight.",
        ("Echo one nine", "Mike four two", "Romeo five six", "Tango two two"),
    ),
    (
        "booking",
        "look up the reservation at {x}",
        "find reservation at {x}",
        "{x} reservation: two guests, seven thirty",
        "You're booked for two at seven thirty.",
        ("the Harbor Inn", "Cedar Cafe", "Little Fig", "Olive Table"),
    ),
    (
        "markets",
        "get the current quote for {x}",
        "current market quote {x}",
        "{x}: 84 US dollars",
        "The latest quote is eighty-four US dollars.",
        ("Avalanche", "Litecoin", "Intel", "Ford"),
    ),
    (
        "docs",
        "find the return policy on {x}'s site",
        "find return policy {x}",
        "{x}: unopened returns within 14 days",
        "They accept unopened returns within fourteen days.",
        ("Blue Lamp", "North Market", "Copper Box", "Fern Supply"),
    ),
    (
        "reminder",
        "set a reminder at six to {x}",
        "set reminder at six to {x}",
        "reminder to {x} set for six",
        "Done. I'll remind you at six.",
        ("water the plants", "send the draft", "move the laundry", "call Jamie"),
    ),
    (
        "home",
        "dim the lights in {x} to fifty percent",
        "dim lights {x} to 50 percent",
        "{x} lights set to 50 percent",
        "The lights are at fifty percent.",
        ("the kitchen", "the hallway", "the den", "the entryway"),
    ),
)
EVAL_ENTITIES = (
    "Iberia six four two",
    "Thursday evening",
    "Samira",
    "Anchorage",
    "Zulu eight three",
    "Juniper Bistro",
    "Solana",
    "Willow Depot",
    "take out the bins",
    "the art studio",
)


EVAL_REPLACEMENTS = (
    "Spirit five three six",
    "Saturday afternoon",
    "Wren",
    "Santa Fe",
    "Quebec six four",
    "Maple Lodge",
    "Cardano",
    "Rose Hardware",
    "bring the recycling in",
    "the basement",
)


def normalize(text: str) -> str:
    return " ".join(re.findall(r"[^\W_]+", text.casefold()))


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def save_rows(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows), encoding="utf-8"
    )


def build_qa(i: int, split: str) -> tuple[str, str]:
    bank = TRAIN_QA if split == "train" else EVAL_QA
    mode = i % 5
    n = i // 5
    if mode == 0:
        a, b = ((n % 53) + 13, (n * 7 % 67) + 9) if split == "train" else (137 + n, 26 + n * 9)
        return f"Uh, what do you get if you add {a} and {b}?", f"That adds up to {a + b}."
    if mode == 1:
        a, b = ((n % 27) + 3, (n * 5 % 31) + 4) if split == "train" else (41 + n, 13 + n * 3)
        return (
            f"I'm lining up {a} trays with {b} cups on each. How many cups is that?",
            f"That's {a * b} cups in total.",
        )
    question, reply = bank[(n * 3 + mode) % len(bank)]
    prefix = (
        "",
        "Hmm, ",
        "Wait a second. ",
        "One quick thing. ",
        "I keep wondering about this. ",
        "Uh, ",
        "Maybe you can help. ",
    )
    return prefix[(n // 8 + mode) % len(prefix)] + question, reply


def build_voice(i: int, split: str) -> tuple[str, str, str | None]:
    if i % 4 == 0:
        speaker = CUSTOM_SPEAKERS[split][i // 4 % len(CUSTOM_SPEAKERS[split])]
        return CUSTOM, f"qwen:{speaker}", None
    index = (i - i // 4 - 1) % len(DESIGNS[split])
    return DESIGN, f"qwen:design:{split}:{index:02d}", DESIGNS[split][index]


def build_synthetic(split: str, *, qa_provider=None) -> list[dict]:
    """Build supervised events as offsets from aligned segment ends, never from byte duration."""
    rows = []
    for kind, count in COUNTS[split].items():
        if kind == "hard_neg":
            continue
        for i in range(count):
            if qa_provider is None:
                question, reply = build_qa(i + 17 * len(rows) if kind != "general_qa" else i, split)
            elif kind == "delegate_bg" and (i // len(TASKS) + i % len(TASKS)) % 6 != 4:
                question, reply = "", ""
            else:
                question, reply = qa_provider()
            sub = kind
            delay = None
            cue = None
            segments = [question]
            pauses = []
            actions = [(0, 0.25, "<say> " + reply)]
            background = []
            if kind == "general_qa" and i % 8 == 7 and qa_provider is None:
                segments.append("And could you put that a bit more simply?")
                pauses = [1.6]
                actions.append((1, 0.25, "<say> Sure. " + reply))
                sub = "followup"
            elif kind == "timespeak":
                delay = DELAYS[i % len(DELAYS)]
                seconds = {
                    1: "one second",
                    1.5: "a second and a half",
                    2: "two seconds",
                    2.5: "two and a half seconds",
                    3: "three seconds",
                    4: "four seconds",
                    5: "five seconds",
                }[delay]
                lead = (
                    f"When I'm done, wait {seconds} before you answer.",
                    f"Don't answer right away. Give it {seconds} after I finish.",
                    f"Count {seconds} from the end of my question, then tell me.",
                    f"I want a gap of {seconds} after I stop talking, okay?",
                    f"Answer this {seconds} after my last word, not before.",
                )
                if split == "eval":
                    lead = (
                        f"Let {seconds} pass once my question ends, and only then speak.",
                        f"Give me your answer after I'm quiet for {seconds}.",
                    )
                segments = [lead[i // len(DELAYS) % len(lead)], question]
                pauses = [0.3 + 0.16 * (i % 4)]
                actions = [(1, delay, "<say> " + reply)]
                sub = "delayed_answer"
            elif kind == "cuespeak":
                cue = CUES[i % 6] if split == "train" else CUES[-2 + i % 2]
                lead = f"Wait for me to say {cue} before answering."
                if split == "eval":
                    lead = f"Keep your answer to yourself until you hear me say {cue}."
                distractors = (
                    "Hmm, no, I'm still thinking about it.",
                    "Was that the phone? One moment.",
                    f"I almost said {cue}, but that isn't the signal yet.",
                    "Wait, there's somebody at the door.",
                    "I need to put these bags down first.",
                    "Oh, hold on. I'm talking to someone else.",
                )
                segments = [lead + " " + question, distractors[i // len(CUES) % len(distractors)]]
                pauses = [0.6 + 0.2 * (i % 5)]
                if i % 4 == 0:
                    actions = []
                    sub = "no_cue"
                else:
                    segments.append(cue.capitalize() + ".")
                    pauses.append(0.3 + 0.24 * (i % 5))
                    actions = [(2, 0.25, "<say> " + reply)]
                    sub = "cue_with_distractor"
            elif kind == "delegate_bg":
                task = i % len(TASKS)
                _, phrase, request, result, response, entities = TASKS[task]
                block = i // len(TASKS)
                x = entities[block % len(entities)] if split == "train" else EVAL_ENTITIES[task]
                y = entities[(block + 1) % len(entities)] if split == "train" else EVAL_REPLACEMENTS[task]
                opener = (
                    "Could you",
                    "Hey, can you",
                    "Would you",
                    "Quick favor: could you",
                    "Before I forget, can you",
                    "When you have a second, could you",
                )
                if split == "eval":
                    opener = ("Do me a favor and", "I need you to", "Please")
                segments = [
                    opener[(block // 4 + task) % len(opener)]
                    + " "
                    + phrase.format(x=x)
                    + ("?" if split == "train" else ".")
                ]
                say = "<say> " + response.format(x=x)
                delegate = "<delegate> " + request.format(x=x)
                actions = [(0, 0.25, delegate), (0, 2.55, say)]
                background = [(0, 2.2, "[bg] " + result.format(x=x))]
                sub = "weave"
                mode = (block + task) % 6
                if mode in (1, 2):
                    revision = (
                        "Actually, don't do that. Cancel it, please."
                        if mode == 1
                        else f"Wait, cancel that one; instead, {phrase.format(x=y)}."
                    )
                    segments.append(revision)
                    pauses = [1.2 + 0.1 * (i % 5)]
                    actions = [(0, 0.25, delegate), (1, 0.25, "<delegate> cancel " + request.format(x=x))]
                    background = [(1, 0.65, "[bg] Late result for canceled request: " + result.format(x=x))]
                    if mode == 2:
                        actions.extend(
                            [(1, 1.0, "<delegate> " + request.format(x=y)), (1, 2.55, "<say> " + response.format(x=y))]
                        )
                        background.append((1, 2.2, "[bg] " + result.format(x=y)))
                    sub = "cancel" if mode == 1 else "revise"
                elif mode == 3:
                    segments = [f"Ignore any old update about {x}. I'm not asking for a lookup."]
                    actions = []
                    sub = "stale_bg"
                elif mode == 4:
                    segments = [question]
                    actions = [(0, 0.25, "<say> " + reply)]
                    background = []
                    sub = "direct_control"
            model, speaker, instruction = build_voice(len(rows), split)
            rows.append(
                {
                    "clip_id": f"{split}_v2_{kind}_{i:04d}",
                    "split": split,
                    "slice": kind,
                    "sub_slice": sub,
                    "speaker": speaker,
                    "source": model,
                    "instruction": instruction,
                    "segments": segments,
                    "pauses": pauses,
                    "actions": actions,
                    "background": background,
                    "delay_s": delay,
                    "cue": cue,
                    "system_prompt": SYSTEM[split],
                }
            )
    return rows


def verify_disjoint(train: list[dict], evaluation: list[dict], frozen: list[dict]) -> dict:
    """Raise on known ID, text or waveform overlap and return the legacy coverage limits."""

    def fields(rows: list[dict]) -> dict[str, set]:
        return {
            "system prompts": {normalize(r["system_prompt"]) for r in rows},
            "spoken prompts": {normalize(r["full_text"]) for r in rows if r.get("full_text")},
            "speaker IDs": {s.casefold() for r in rows for s in r.get("speaker_ids", [r["speaker"]])},
            "source audio IDs": {r["source_audio_id"] for r in rows if r.get("source_audio_id")},
            "clip IDs": {r["clip_id"] for r in rows},
            "waveform hashes": {r["wav_sha256"] for r in rows if r.get("wav_sha256")},
        }

    if len(frozen) != 78 or sum(r.get("slice") == "fdb_v15" for r in frozen) != 18:
        raise ValueError("Unexpected frozen eval_v1 inventory")
    for pool, rows in (("eval_v2", evaluation), ("eval_v1", frozen)):
        a, b = fields(train), fields(rows)
        for field in a:
            shared = a[field] & b[field]
            if shared:
                raise ValueError(f"{pool}: {len(shared)} overlapping {field}; example={min(shared)!r}")
    if any(
        not r.get("full_text") or not r.get("speaker_ids") or not r.get("source_audio_id") for r in train + evaluation
    ):
        raise ValueError("Every new clip needs recorded transcript, stable speakers and source ID")
    if len({r["wav_sha256"] for r in train + evaluation}) != len(train + evaluation):
        raise ValueError("Duplicate audio within the new build")
    return {
        "eval_v2": "pass",
        "eval_v1_known_fields": "pass",
        "eval_v1_unavailable": "18 FDB clips lack transcripts and source speaker IDs; FDB is excluded from v2 sources",
    }


def build_counts(rows: list[dict]) -> dict:
    counts = {"total_clips": len(rows), "tts_engines": [CUSTOM, DESIGN], "real_speech_sources": [OPEN_YAP, AMI, LIBRI]}
    for split, quota in COUNTS.items():
        subset = [r for r in rows if r["split"] == split]
        by_slice = Counter(r["slice"] for r in subset)
        if by_slice != quota:
            raise ValueError(f"{split}: expected {quota}, got {dict(by_slice)}")
        frames = defaultdict(int)
        for row in subset:
            frames[row["slice"]] += row["n_frames"]
        counts.update(
            {
                f"{split}_clips": len(subset),
                f"{split}_by_slice": dict(by_slice),
                f"{split}_hours_by_slice": {k: n / (RATE * 3600) for k, n in frames.items()},
                f"{split}_hours": sum(frames.values()) / (RATE * 3600),
                f"{split}_by_source": dict(Counter(r["source"] for r in subset)),
                f"{split}_real": sum(r["slice"] == "hard_neg" for r in subset),
                f"{split}_tts": sum(r["slice"] != "hard_neg" for r in subset),
            }
        )
    return counts


def verify_wav(path: Path) -> int:
    with wave.open(str(path), "rb") as handle:
        if (handle.getframerate(), handle.getnchannels(), handle.getsampwidth()) != (RATE, 1, 2):
            raise ValueError(f"Incorrect WAV format: {path.name}")
        return handle.getnframes()


def finalize(root: Path, parent_root: Path, rows: list[dict], registry: Path, git_sha: str, run: dict) -> dict:
    frozen_path = parent_root / "eval_meta.jsonl"
    frozen = load_rows(frozen_path)
    for row in frozen:
        rel = Path(row["wav_path"]).relative_to(parent_root)
        row["wav_sha256"] = digest((parent_root / rel).read_bytes())
    rows.sort(key=lambda r: r["clip_id"])
    for row in rows:
        audio = root / "wavs" / (row["clip_id"] + ".wav")
        if verify_wav(audio) != row["n_frames"] or digest(audio.read_bytes()) != row["wav_sha256"]:
            raise ValueError(f"Failed WAV verification: {audio.name}")
    train = [r for r in rows if r["split"] == "train"]
    evaluation = [r for r in rows if r["split"] == "eval"]
    disjoint = verify_disjoint(train, evaluation, frozen)
    counts = build_counts(rows)
    for filename, subset in (("train_meta.jsonl", train), ("eval_v2_meta.jsonl", evaluation)):
        save_rows(root / filename, subset)
    frozen_ref = {
        "path": str(frozen_path),
        "clips": len(frozen),
        "meta_sha256": digest(frozen_path.read_bytes()),
        "wav_checksums_sha256": versioning.canonical_sha256({r["clip_id"]: r["wav_sha256"] for r in frozen}),
        "hours": sum(r["duration_s"] for r in frozen) / 3600,
    }
    parent_manifest = versioning.load_datasets_registry(registry)[PARENT].to_dict()
    parent_train = load_rows(parent_root / "train_meta.jsonl")
    if len(parent_train) != parent_manifest["counts"]["train_clips"]:
        raise ValueError("Parent train metadata does not match registry")
    delta = versioning.compute_dataset_delta({"counts": counts, "licenses": LICENSES}, parent_manifest)
    delta.update(
        {
            "added_clips": len(rows),
            "removed_clips": len(parent_train),
            "retained_external_eval_clips": len(frozen),
            "frozen_eval": frozen_ref,
            "disjointness": disjoint,
            "checksums": {
                name: digest((root / name).read_bytes()) for name in ("train_meta.jsonl", "eval_v2_meta.jsonl")
            },
            "run": run,
            "summary": f"Replace all {len(parent_train)} v1 training clips with {len(train)} new clips; add {len(evaluation)} eval_v2 clips; retain frozen eval_v1 externally.",
        }
    )
    # The old eval remains in the logical lineage, but is not copied or licensed as v2.
    delta["by_slice_delta"] = {
        **{
            f"train/{key}": counts["train_by_slice"].get(key, 0)
            - parent_manifest["counts"]["train_by_slice"].get(key, 0)
            for key in sorted(counts["train_by_slice"].keys() | parent_manifest["counts"]["train_by_slice"].keys())
        },
        **{f"eval_v2/{key}": n for key, n in counts["eval_by_slice"].items()},
    }
    delta["checksums"]["wav_checksums_sha256"] = versioning.canonical_sha256(
        {r["clip_id"]: r["wav_sha256"] for r in rows}
    )
    manifest = versioning.register_dataset(
        version=VERSION,
        parent=PARENT,
        licenses=LICENSES,
        counts=counts,
        eval_disjoint_ok=True,
        git_sha=git_sha,
        sha256=versioning.canonical_sha256(delta["checksums"]),
        delta_override=delta,
        registry_path=registry,
        manifest_out_path=root / "manifest.json",
    )
    return manifest.to_dict()


def sample_rows(rows: list[dict]) -> list[dict]:
    train = [r for r in rows if r["split"] == "train"]
    real = [next(r for r in train if r["source"] == source) for source in (OPEN_YAP, AMI)]
    synthetic = []
    for source, kind in ((CUSTOM, "general_qa"), (DESIGN, "timespeak"), (DESIGN, "cuespeak")):
        synthetic.append(
            next(
                r
                for r in train
                if r["source"] == source
                and r["slice"] == kind
                and r["speaker"] not in {s["speaker"] for s in synthetic}
            )
        )
    return real + synthetic
