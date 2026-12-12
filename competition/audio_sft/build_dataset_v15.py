"""Build v15 from the reviewed v14 recordings and paired follow-ups. Read training data only."""

import argparse
import hashlib
import json
import math
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np

from competition.audio_sft.followups import SCRIPTS, build_followups, scenarios
from competition.audio_sft.gemma_tool_parser import (
    RESPONSE_CLOSE,
    RESPONSE_OPEN,
    TOOL_QUOTE,
    format_gemma_tool_call,
    format_gemma_tool_response,
    format_gemma_tool_value,
)
from competition.audio_sft.stream_compiler import SINGLE_TOOL_DECLARATIONS
from competition.audio_sft.tick_compiler import SAMPLE_RATE, SAMPLES_PER_TICK, read_wav_pcm16, write_wav_pcm16
from competition.audio_sft.v12_v2_scenarios import build_honest_tool_pairs, build_multistep_and_parallel_specs
from competition.audio_sft.voice_session import (
    CANCEL,
    QUIET_TICKS,
    SAY_TOKEN,
    ReplyGate,
    decode_action,
    replacement_query,
)

DATA = Path("/mnt/data")
V14 = DATA / "halo_audio_v14"
V15 = DATA / "halo_audio_v15_r3"
FOLLOWUPS = DATA / "halo_audio_v15_followups"
TRAIN_SHA = "ec97c6568a08db66b42f6569ca59d85e756515eab8693d42057908888830dc58"
ANCHOR_SHA = "fcf708d8308030d9e4825cb6b66f0ecab388efce1c33eb82f1558fdd3186e4a7"
PCM_INDEX_SHA = "b465c38557bc5f416f35684ae688711bfc321b0b6e666a2cbf671263afb8b06d"
V15_SHA = "31bdd311f2ec667c2949d4870a738b6306ef74a3e0f06038aa8414fa2522f43f"
TICKS_PER_SECOND = SAMPLE_RATE // SAMPLES_PER_TICK
Record = dict[str, Any]
Detector = Callable[[bytes], bool]

# Specific takes whose audio did not establish all the fields in the scripted request.
QUARANTINE = {
    "chain_fare_hold_v2": "cheapest",
    "chain3_flat_tour_slack": "viewing and channel",
    "chain3_svc_restart_ticket_v2": "service, region and restart condition",
    "chain_ship_return_v2": "initial shipment check",
    "chain_hotel_den_v1": "reservation and best match",
    "chain_rest_sea": "cuisine, time and party size",
    "chain_ship_return": "sounds like SHP-521, not SHP-5521",
    "chain_svc_restart_v1": "service name and graceful restart",
    "chain3_flat_tour_slack_v1": "listing name and Slack",
    "chain_svc_restart_v2": "region and error condition",
    "chain3_svc_restart_ticket": "service and region",
    "chain_hotel_pdx_v2": "find or buy",
    "chain_flat_tour": "initial instruction and booking",
    "chain_fare_la_v2": "fare search",
    "chain3_cat_spec_basket": "price ceiling and switch specification",
    "chain_hotel_pdx_v1": "search and booking",
    "chain_flat_tour_v1": "booking",
    "chain_flat_bk_v2": "booking",
    "chain_cat_basket_v1": "two units or two different items",
    "chain_flat_bk": "bedroom count and viewing",
}

# Hold out whole recording families for repeated utterances, tasks and closely paraphrased scripts.
# The split filter never looks at a model's predictions or at evaluation answer fields.
RESERVED = {
    "v12v2_ll:ll_qa_1",
    "v12v2_bi:conv_bi_4",
    "v12v2_cw:cue_nearmiss_1",
    "v12v2_mp:chain_hotel_pdx",
    "v12v2_ts:ts_cd_plank",
    "v12v2_ts:ts_sw_cook",
    "v12v2_slow:slow_pending_only_3",
    "v12v2_system_prompt_style:style_butler_1",
    "v12v2_system_prompt_style:style_butler_2",
    "v12v2_system_prompt_style:style_coach_2",
    "v12v2_system_prompt_style:style_fr_1",
    "v12v2_wake_positive:wake_1",
    "v14_sc:fact_2",
    "v14_sc:greet_2",
    "v14_sc:greet_4",
    "v14_sc:greet_5",
    "v14_mp:mp_hear",
    "v14_mp:mp_hi",
    "v14_mp:mp_live",
    "v14_mt:mt_greet_math",
    "v14_mt:mt_hear_cap",
}
RESERVED_ANCHORS = {
    "plain_gen_gk_0043",
    "plain_gen_if_json_0002",
    "plain_gen_multiturn_0017",
    "plain_gen_multiturn_0027",
    "plain_gen_multiturn_0037",
    "v12_anchor_hygiene_0_19",
    "v12_anchor_hygiene_1_19",
}


def _group(record: Record) -> str:
    name, _, take = record["group_id"].rpartition("_v")
    return name if take.isdecimal() else record["group_id"]


# Auditioned ends in seconds, after a complete stop phrase and before the first replacement word.
# Replace one take per script, so no clip has two conflicting targets at the same prefix.
STOP_ENDS = {
    "bi_cat_sony_bose_v1": 8.60,  # Hold on, drop Sony.
    "bi_fare_bos_nyc_v1": 7.04,  # Actually stop.
    "bi_sf_oakland_flat_v2": 9.28,  # Wait, cancel San Francisco.
    "bi_sushi_ramen": 5.84,  # Actually stop.
    "bi_paris_rome": 6.30,  # Actually never mind Paris.
    "bi_hotel_la_sd_v1": 7.56,  # Wait, skip Los Angeles.
}


COMPLEX_TASKS = {spec["id"]: spec for spec in build_multistep_and_parallel_specs("train")}


def _queries() -> dict[str, str]:
    """Use only the original user instruction. Downstream tool arguments can contain future facts."""
    queries = {
        spec["id"]: spec["script"]
        for spec in COMPLEX_TASKS.values()
        if spec["kind"] == "chain" or spec["id"] in ("par_home_nbhd", "par_inbox_hours")
    }
    for spec in build_honest_tool_pairs("train"):
        if spec["id"] in {
            "hotel_chicago",
            "hotel_boston",
            "gym_hours",
            "hours_library",
            "fare_nyc_dc",
            "transit_bart",
            "transit_walk_union",
            "austin_homes",
        }:
            queries[spec["id"]] = spec["script"]
    queries.update(
        sf_flat_long="Find a quiet one-bedroom flat in San Francisco under $3000/month for a move next month.",
        cd_flights_lisbon="Search cheap flights to Lisbon for next Friday.",
        cd_unread_dm="Check my inbox for urgent messages.",
    )
    return queries


QUERIES = _queries()


def _link_results(row: Record) -> None:
    """Attach each result to its operation. V14 joined anonymous payloads in completion order."""
    spec = COMPLEX_TASKS[_group(row).partition(":")[2]]
    operations = spec["steps" if spec["kind"] == "chain" else "calls"]
    (receipt,) = row["bg_injections"]
    payload = receipt["text"].split(TOOL_QUOTE)
    expected = [format_gemma_tool_value(result).replace(TOOL_QUOTE, '"') for _, _, result in operations]
    if (
        len(payload) != 3
        or Counter(payload[1].split(" | ")) != Counter(expected)
        or row["events"][-1]["action"].removeprefix("<say>").strip() != spec["answer"]
    ):
        raise ValueError(f"Unmatched operation or answer for {row['clip_id']}")
    # Arguments learned during earlier steps belong here, never in the initial user request.
    linked = [{"tool": tool, "args": args, "result": result} for tool, args, result in operations]
    receipt["text"] = format_gemma_tool_response("delegate", json.dumps(linked, separators=(",", ":")))


def _tick(event: Record) -> int:
    value = event["t"] * TICKS_PER_SECOND
    if not math.isfinite(value) or value != round(value) or value <= 0:
        raise ValueError(f"Off-grid timestamp {event['t']}")
    return int(value)


def _validate(row: Record) -> None:
    cid = row["clip_id"]
    if (
        row["split"] != "train"
        or row["stream_format"] != "v4"
        or row["tool_declarations"] != list(SINGLE_TOOL_DECLARATIONS)
    ):
        raise ValueError(f"Unexpected split or tool contract for {cid}")
    events, receipts = row["events"], row["bg_injections"]
    times = [_tick(e) for e in events]
    if times != sorted(set(times)) or any(_tick(e) * SAMPLES_PER_TICK >= row["n_frames"] for e in events + receipts):
        raise ValueError(f"Duplicate, unordered or out-of-bounds event for {cid}")
    calls = []
    for e in events:
        action = e["action"]
        if action.startswith("<say>"):
            action = SAY_TOKEN + action.removeprefix("<say>")
        parsed = decode_action(action)
        if parsed.get("invalid"):
            raise ValueError(f"Malformed action for {cid}")
        if parsed["kind"] == "tool":
            calls.append((_tick(e), parsed["tool_args"]["query"]))
    kind = row["sub_slice"]
    if calls and replacement_query(calls[0][1]) is not None:
        raise ValueError(f"No request to replace for {cid}")
    if kind == "cancel_only":
        if receipts or len(events) != 2 or len(calls) != 2 or calls[-1][1] != CANCEL:
            raise ValueError(f"Unexpected action after cancellation for {cid}")
        return
    if kind == "pending_wait_only":
        if receipts or len(calls) != 1:
            raise ValueError(f"Expected a single unanswered request for {cid}")
        return
    if kind == "redirect":
        if len(calls) != 2 or not replacement_query(calls[1][1]):
            raise ValueError(f"Missing replacement request for {cid}")
    elif len(calls) > 1:
        raise ValueError(f"Unexpected second handoff for {cid}")
    if not receipts and not calls:
        return
    if len(receipts) != 1 or not calls or not events[-1]["action"].startswith("<say>"):
        raise ValueError(f"Expected one receipt and a final answer for {cid}")
    receipt = receipts[0]
    prefix = RESPONSE_OPEN + "response:delegate{result:" + TOOL_QUOTE
    suffix = TOOL_QUOTE + "}" + RESPONSE_CLOSE
    text = receipt["text"]
    if not text.startswith(prefix) or not text.endswith(suffix) or not text[len(prefix) : -len(suffix)].strip():
        raise ValueError(f"Stale or malformed receipt for {cid}")
    # Halo masks receipts and places them before the action on the same tick. The worker
    # can finish earlier, but the model sees neither its payload nor its arrival metadata then.
    ready = _tick({"t": row["worker_ready_s"]})
    if ready <= calls[-1][0] or _tick(receipt) != times[-1] or times[-1] < max(ready, times[-2] + QUIET_TICKS):
        raise ValueError(f"Result outside the live request for {cid}")


def _cancel_only(row: Record, pcm: bytes, seconds: float) -> bytes:
    first = row["events"][0]
    end = round(seconds * SAMPLE_RATE)
    cancel = math.ceil(end / SAMPLES_PER_TICK) + 4
    if not _tick(first) < end / SAMPLES_PER_TICK < _tick(row["events"][1]):
        raise ValueError(f"Invalid cut for {row['clip_id']}")
    replacement = row["events"][1]["t"]
    row["events"] = [
        first,
        {"t": cancel / TICKS_PER_SECOND, "action": format_gemma_tool_call("delegate", {"query": CANCEL})},
    ]
    row["bg_injections"] = []
    row["sub_slice"] = "cancel_only"
    # Keep room tone from this recording's original quiet tail. Blend the seam over 20 ms.
    sample = np.frombuffer(pcm, dtype="<i2")
    length = (cancel + 8) * SAMPLES_PER_TICK
    fade = SAMPLE_RATE // 50
    start = end - fade
    tail = sample[-(length - start) :]
    if len(sample) - len(tail) < round(replacement * SAMPLE_RATE):
        raise ValueError("Not enough room tone")
    output = np.concatenate([sample[:start], tail])
    mix = np.linspace(0, 1, fade)
    output[start:end] = np.rint(sample[start:end] * (1 - mix) + tail[:fade] * mix)
    return output.tobytes()


def _extend_room_tone(pcm: bytes, length: int, seed: int) -> bytes:
    """Extend a synthetic clip with overlapping sections of its own post-speech room tone."""
    source = np.frombuffer(pcm, dtype="<i2")
    if length <= len(source):
        return pcm
    noise = source[-SAMPLE_RATE:]
    rng = np.random.default_rng(seed)
    fade = SAMPLE_RATE // 50
    mix = np.linspace(0, 1, fade)
    output = np.empty(length, dtype="<i2")
    output[: len(source)] = source
    pos = len(source)
    while pos < length:
        n = min(SAMPLE_RATE // 2, length - pos)
        start = int(rng.integers(len(noise) - n - fade + 1))
        segment = noise[start : start + n + fade]
        output[pos - fade : pos] = np.rint(output[pos - fade : pos] * (1 - mix) + segment[:fade] * mix)
        output[pos : pos + n] = segment[fade:]
        pos += n
    return output.tobytes()


def _retime(row: Record, pcm: bytes, take: int, new_detector: Callable[[], Detector]) -> bytes:
    events, receipts = row["events"], row["bg_injections"]
    kind = row["sub_slice"]
    # The schedule depends on the recording ID, never a worker answer or an evaluation item.
    seed = int.from_bytes(hashlib.sha256(row["clip_id"].encode()).digest()[:4])
    if (take and kind in ("late_response", "pending_wait_only")) or (take == 2 and kind == "with_chat"):
        delay = (12 if take == 1 else 33) + 3 * ((seed // 4) % 6)
        arrival = _tick(events[0]) + delay * TICKS_PER_SECOND
        # Match the horizons of successful and unanswered jobs.
        pcm = _extend_room_tone(pcm, (arrival + 18) * SAMPLES_PER_TICK, seed)
    elif kind == "with_chat":
        side = _tick(events[-2])
        if take == 0:
            # Orpheus inserts 1.8 s between utterances and the action follows speech by 0.4 s.
            left, right = _tick(events[0]) + 8, side - 3
            ticks = np.frombuffer(
                pcm, dtype="<i2", count=(right - left) * SAMPLES_PER_TICK, offset=left * SAMPLES_PER_TICK * 2
            ).reshape(-1, SAMPLES_PER_TICK)
            arrival = left + int(np.argmax(np.mean(ticks.astype(float) ** 2, axis=1))) + 1
        else:
            arrival = side + 1
    elif receipts:
        arrival = _tick(receipts[0])
        if arrival <= _tick(events[0]) or arrival * SAMPLES_PER_TICK >= row["n_frames"]:
            raise ValueError(f"Invalid source result time for {row['clip_id']}")
        arrival += seed % 4
    if receipts:
        row["worker_ready_s"] = arrival / TICKS_PER_SECOND
        # Preserve the conversation through the last foreground label. Even room noise can
        # delay the first safe opening, so advance the live detector over the actual PCM.
        foreground = _tick(events[-2])
        gate = ReplyGate()
        detect = new_detector()
        width = 2 * SAMPLES_PER_TICK
        for tick in range(1, len(pcm) // width + 1):
            speech = detect(pcm[(tick - 1) * width : tick * width])
            if gate.advance(speech=speech, occupied=tick <= foreground) and tick >= arrival:
                events[-1]["t"] = receipts[0]["t"] = tick / TICKS_PER_SECOND
                break
        else:
            raise ValueError(f"No quiet opening for {row['clip_id']}")
    return pcm


def revise(record: Record, pcm: bytes, *, new_detector: Callable[[], Detector]) -> tuple[Record, bytes] | None:
    if record["split"] != "train" or len(pcm) != 2 * record["n_frames"]:
        raise ValueError(f"Unexpected split or PCM length for {record['clip_id']}")
    row = deepcopy(record)
    family, _, script = row["group_id"].partition(":")
    if _group(row) in RESERVED or (family == "v12v2_mp" and script in QUARANTINE):
        return None
    take = 1 if script.endswith("_v1") else 2 if script.endswith("_v2") else 0
    key = _group(row).partition(":")[2]
    events = row["events"]
    if row["slice"] in ("delegate_complex", "delegate_request", "casual_delegate") and key in QUERIES:
        events[0]["action"] = format_gemma_tool_call("delegate", {"query": QUERIES[key]})
    if row["slice"] == "delegate_barge_in":
        stale, current = row["bg_injections"]
        if ",stale:true}" not in stale["text"] or _tick(stale) <= _tick(events[1]):
            raise ValueError(f"Unexpected redirect for {row['clip_id']}")
        row["bg_injections"] = [current]
        row["sub_slice"] = "redirect"
        if script in STOP_ENDS:
            pcm = _cancel_only(row, pcm, STOP_ENDS[script])
    if key == "del_fail_1":
        for event, field in ((row["bg_injections"][0], "text"), (events[-1], "action")):
            event[field] = event[field].replace(" after 30 seconds", "")
    if row["bg_injections"] or row["sub_slice"] == "pending_wait_only":
        pcm = _retime(row, pcm, take, new_detector)
    if len(pcm) != 2 * record["n_frames"]:
        row["n_frames"] = len(pcm) // 2
        row["duration_s"] = row["n_frames"] / SAMPLE_RATE
        row["wav_path"] = str(V15 / "wavs" / (row["clip_id"] + ".wav"))
    _validate(row)
    return row, pcm


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _files(root: Path) -> dict[str, str]:
    return {
        str(f.relative_to(root)): _digest(f.read_bytes())
        for f in [
            root / "train_sft.jsonl",
            root / "plain_general_anchors.jsonl",
            *sorted((root / "wavs").glob("*.wav")),
        ]
    }


def _release_hash(train: bytes, anchors: bytes, recordings: dict[str, str], report: Record) -> str:
    return _digest(json.dumps([_digest(train), _digest(anchors), recordings, report], sort_keys=True).encode())


def _anchors(source: bytes) -> bytes:
    return b"".join(
        line for line in source.splitlines(keepends=True) if json.loads(line)["clip_id"] not in RESERVED_ANCHORS
    )


def verify_v15(root: Path = V15) -> dict[str, Any]:
    """Bind labels, pending-job timing and every referenced recording to the reviewed release."""
    report = json.loads((root / "review.json").read_bytes())
    if report.get("followup_scripts") != _digest(SCRIPTS.read_bytes()):
        raise ValueError("The reviewed follow-up scripts do not match this release")
    if report["source"] != TRAIN_SHA or report["files"] != _files(root):
        raise ValueError("Incomplete or modified v15 training set")
    train = (root / "train_sft.jsonl").read_bytes()
    anchors = (root / "plain_general_anchors.jsonl").read_bytes()

    def recording(path: str) -> tuple[str, str]:
        wav = Path(path)
        if wav.is_relative_to(V15):
            wav = root / wav.relative_to(V15)
        elif not wav.is_relative_to(V14) and not wav.is_relative_to(DATA / "halo_audio_v12_v2"):
            raise ValueError(f"Unrecognized waveform path {path}")
        pcm, rate = read_wav_pcm16(wav)
        if rate != SAMPLE_RATE:
            raise ValueError(f"Unexpected sample rate for {path}")
        return path, _digest(pcm)

    paths = {json.loads(line)["wav_path"] for line in train.splitlines()}
    with ThreadPoolExecutor(max_workers=8) as pool:
        recordings = dict(pool.map(recording, sorted(paths)))
    if _release_hash(train, anchors, recordings, report) != V15_SHA:
        raise ValueError("Training labels, timing or audio differ from the reviewed v15 release")
    return report["counts"]


def build_v15(destination: Path = V15, *, new_detector: Callable[[], Detector]) -> dict[str, Any]:
    """Stage an immutable release. WAV references always resolve under the data volume's canonical mount."""
    if destination.exists():
        return verify_v15(destination)
    source = (V14 / "train_sft.jsonl").read_bytes()
    anchors = (V14 / "plain_general_anchors.jsonl").read_bytes()
    if _digest(source) != TRAIN_SHA or _digest(anchors) != ANCHOR_SHA:
        raise ValueError("Training manifest or anchors changed since the v14 audio review")
    anchors = _anchors(anchors)
    cases = list(scenarios())
    if not FOLLOWUPS.is_dir():
        raise FileNotFoundError(f"Missing reviewed speech in {FOLLOWUPS}. See the audio preparation instructions.")
    counts = Counter()
    pcm_hashes = {}
    skipped = {}
    reserved = []
    ready_times = {}
    with TemporaryDirectory(dir=destination.parent) as tmp:
        work = Path(tmp)
        with (work / "train_sft.jsonl").open("w", encoding="utf-8") as out:

            def store(row: Record, audio: bytes) -> None:
                path = Path(row["wav_path"])
                if path.is_relative_to(V15):
                    write_wav_pcm16(work / path.relative_to(V15), audio)
                    counts["derived_wavs"] += 1
                if row["sub_slice"] in ("cancel_only", "redirect", "pending_wait_only", "continue"):
                    counts[row["sub_slice"]] += 1
                if row["bg_injections"]:
                    counts["answered"] += 1
                    ready = ready_times[row["clip_id"]] = row.pop("worker_ready_s")
                    if _tick(row["events"][-1]) > max(_tick({"t": ready}), _tick(row["events"][-2]) + QUIET_TICKS):
                        counts["held_for_speech"] += 1
                    if ready - row["events"][0]["t"] > 30:
                        counts["over_30s"] += 1
                    if row["sub_slice"] == "with_chat" and ready < row["events"][-2]["t"]:
                        counts["during_followup"] += 1
                counts["audio"] += 1
                out.write(json.dumps(row, ensure_ascii=False) + "\n")

            for original in map(json.loads, source.splitlines()):
                path = original["wav_path"]
                pcm, rate = read_wav_pcm16(path)
                if rate != SAMPLE_RATE:
                    raise ValueError(f"Unexpected sample rate for {path}")
                pcm_hashes[path] = _digest(pcm)
                edited = revise(original, pcm, new_detector=new_detector)
                if edited is None:
                    script = original["group_id"].partition(":")[2]
                    if script in QUARANTINE:
                        skipped[original["clip_id"]] = QUARANTINE[script]
                    else:
                        reserved.append(original["clip_id"])
                    continue
                row, audio = edited
                if row["slice"] == "delegate_complex":
                    _link_results(row)
                    counts["linked_receipts"] += 1
                if row["events"] and row["events"][0] != original["events"][0]:
                    counts["changed_handoffs"] += 1
                store(row, audio)
            for case in cases:
                for row, audio in build_followups(case, FOLLOWUPS, V15):
                    if row["bg_injections"]:
                        audio = _retime(row, audio, 0, new_detector)
                    _validate(row)
                    counts["followups"] += 1
                    store(row, audio)
        if _digest(json.dumps(pcm_hashes, sort_keys=True).encode()) != PCM_INDEX_SHA or len(skipped) != len(
            QUARANTINE
        ):
            raise ValueError("Audio changed since review")
        (work / "plain_general_anchors.jsonl").write_bytes(anchors)
        counts["quarantined"] = len(skipped)
        counts["reserved_audio"] = len(reserved)
        counts["reserved_anchors"] = len(RESERVED_ANCHORS)
        counts["anchors"] = len(anchors.splitlines())
        report = {
            "source": TRAIN_SHA,
            "followup_scripts": _digest(SCRIPTS.read_bytes()),
            "files": _files(work),
            "counts": counts,
            "quarantine": skipped,
            "reserved": sorted(reserved),
            "worker_ready_s": ready_times,
        }
        (work / "review.json").write_text(json.dumps(report, sort_keys=True, indent=2) + "\n", encoding="utf-8")
        info = verify_v15(work)
        work.rename(destination)
    return info


if __name__ == "__main__":
    from competition.audio_sft.voice_activity import new_detector

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=V15, help="Staging directory for the halo_audio_v15_r3 volume tree"
    )
    print(json.dumps(build_v15(parser.parse_args().output, new_detector=new_detector), sort_keys=True))  # noqa: T201
