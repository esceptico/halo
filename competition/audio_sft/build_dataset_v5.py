"""Build the v10 real-audio full-duplex dataset (halo_audio_v5) on Modal H100.

Sources (all permissive licenses, zero Qwen3-TTS-12Hz, zero OpenAI API):
  - perit-ai/perit-duplex-support-en (CC-BY-4.0): 45 real studio US-English stereo calls
      Split strictly by speaker_pair: Amanda_Heather -> eval; remaining 3 pairs split by file into SFT vs RL.
  - AmphionLive/EmiliaDuplex (Apache-2.0): English QA, backchannel, distractors, delegation, frontend_tool_use
      Matched positives AND negatives from the same shards; official held_out splits for eval.
  - edinburghcstr/ami + openslr/librispeech_asr + TheAgenticDataCompany/open-yap-1k (CC-BY-4.0):
      Split strictly by meeting/speaker ID into SFT / RL / Eval.
      Supplies real-human live translation positives, real-human direct QA positives, real room-tone,
      and non-interrogative chatter + speech-then-silence negatives up to 30s.
  - Pure digital silence + synthetic/real ambient room noise (5s-30s uniform, plus 120s long-horizon eval).
  - Plain non-streaming general-capabilities anchors (600 rows, modality='plain_text').
"""

# ruff: noqa: PLC0415, T201
from __future__ import annotations

import hashlib
import io
import json
import math
import os
import random
import re
import time
import wave
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import modal

from competition.audio_sft.modal_stream_v3 import MODEL_ID, data_volume, halo_image, hf_volume
from competition.audio_sft.modal_stream_v6 import _secrets
from competition.audio_sft.stream_compiler import GEMMA4_REVISION

app = modal.App("halo-build-dataset-v5")
hf_secret = _secrets()

OUT_ROOT = Path("/mnt/data/halo_audio_v5")
SAMPLE_RATE = 16_000
TICK_MS = 200
SAMPLES_PER_TICK = SAMPLE_RATE * TICK_MS // 1000  # 3200

DEFAULT_SYSTEM_PROMPT = (
    "Listen continuously. Emit <wait> during silence, ambient noise, pauses, side-talk, or while the user is still speaking. "
    "Emit <say> followed by a concise natural answer when addressed and the user has finished a turn. "
    "Call a declared tool only when needed, and use only matching live tool responses."
)

TRANSLATE_SYSTEM_TEMPLATE = (
    "Listen continuously to English speech and translate it live into {lang}. "
    "Emit <wait> during silence or incomplete phrases. "
    "Emit <say> followed by the concise {lang} translation as soon as each clause or sentence is complete."
)

# Forbidden tool names from Full-Duplex-Bench-v3 to prevent any schema contamination
FDB_V3_FORBIDDEN_TOOLS = frozenset(
    {
        "search_flights",
        "book_flight",
        "update_identity_doc",
        "get_card_benefits",
        "get_exchange_rate",
        "modify_autopay",
        "search_apartments",
        "calculate_commute",
        "update_search_filter",
        "track_order",
        "search_products",
        "add_to_cart",
        "process_return",
        "cancel_order",
        "initiate_return",
    }
)

WHISPER_HALLUCINATIONS = (
    "thank you for watching",
    "thanks for watching",
    "please subscribe",
    "like and subscribe",
    "subtitles by",
    "amara.org",
    "you",
    "bye.",
    "bye",
)

INTERROGATIVE_START_RE = re.compile(
    r"^\s*(what|who|where|when|why|how|which|can you|could you|would you|will you|do you|did you|is there|are there|tell me)\b",
    re.I,
)


def _stable_bucket(key: str, mod: int = 10) -> int:
    return int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:8], 16) % mod


def _write_wav_pcm16(path: Path, pcm_f32: Any) -> int:
    import numpy as np

    arr = np.asarray(pcm_f32, dtype=np.float32).reshape(-1)
    # Pad up to a full 200 ms tick multiple if very close, keeping >= 1 tick
    n_ticks = max(1, math.ceil(len(arr) / SAMPLES_PER_TICK))
    target_len = n_ticks * SAMPLES_PER_TICK
    if len(arr) < target_len:
        arr = np.pad(arr, (0, target_len - len(arr)))
    clipped = np.clip(arr, -1.0, 1.0)
    pcm16 = (clipped * 32767.0).astype("<i2")
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(pcm16.tobytes())
    return int(len(pcm16))


def _is_clean_spoken_text(text: str, *, min_len: int = 4, max_len: int = 280) -> bool:
    s = " ".join(text.strip().split())
    if not (min_len <= len(s) <= max_len):
        return False
    bad_markers = ("```", "[Verse]", "[Chorus]", "|---", "<say>", "<wait>", "<unused", "<|tool", "http://", "https://")
    if any(m in s for m in bad_markers):
        return False
    # Reject heavy non-ASCII / non-Latin for English turns
    ascii_ratio = sum(1 for ch in s if ord(ch) < 128) / max(1, len(s))
    return ascii_ratio >= 0.85


def _is_whisper_hallucination(text: str) -> bool:
    low = " ".join(text.strip().lower().split())
    if len(low) < 3:
        return True
    return any(low == h or low.startswith(h) for h in WHISPER_HALLUCINATIONS)


def _synth_ambient_noise(rng: random.Random, n_samples: int, kind: str) -> Any:
    import numpy as np

    np_rng = np.random.default_rng(rng.randint(0, 2**31 - 1))
    if kind == "digital_zero":
        return np.zeros(n_samples, dtype=np.float32)
    rms = rng.uniform(0.0003, 0.018)
    white = np_rng.standard_normal(n_samples).astype(np.float32)
    if kind == "white":
        sig = white
    elif kind == "pink":
        # Simple 1/f spectral shaping via FFT
        spec = np.fft.rfft(white)
        freqs = np.fft.rfftfreq(n_samples, d=1.0 / SAMPLE_RATE)
        scale = 1.0 / np.maximum(freqs, 20.0) ** 0.5
        sig = np.fft.irfft(spec * scale, n=n_samples).astype(np.float32)
    elif kind == "brown":
        sig = np.cumsum(white).astype(np.float32)
        sig -= np.mean(sig)
    elif kind == "hum_fan":
        t = np.arange(n_samples, dtype=np.float32) / SAMPLE_RATE
        f0 = rng.choice([50.0, 60.0])
        hum = 0.6 * np.sin(2 * np.pi * f0 * t) + 0.25 * np.sin(2 * np.pi * 2 * f0 * t)
        spec = np.fft.rfft(white)
        freqs = np.fft.rfftfreq(n_samples, d=1.0 / SAMPLE_RATE)
        fan = np.fft.irfft(spec / np.maximum(freqs, 40.0) ** 0.7, n=n_samples).astype(np.float32)
        sig = hum.astype(np.float32) * 0.3 + fan / (np.std(fan) + 1e-6)
    else:
        sig = white
    # Optional soft mic clicks/pops (1-3 tiny impulses)
    cur_rms = float(np.sqrt(np.mean(sig**2))) + 1e-8
    sig = sig * (rms / cur_rms)
    if kind != "digital_zero" and rng.random() < 0.35 and n_samples > 4000:
        for _ in range(rng.randint(1, 3)):
            pos = rng.randint(800, n_samples - 800)
            width = rng.randint(40, 240)
            click = np_rng.standard_normal(width).astype(np.float32) * rng.uniform(0.005, 0.04)
            sig[pos : pos + width] += click * np.hanning(width).astype(np.float32)
    return np.clip(sig, -0.95, 0.95).astype(np.float32)


def _pad_with_room_tone(
    audio: Any,
    rng: random.Random,
    room_tones: list[Any],
    *,
    lead_s: float,
    trail_s: float,
) -> tuple[Any, float]:
    import numpy as np

    def _tone(n_samp: int) -> Any:
        if n_samp <= 0:
            return np.zeros(0, dtype=np.float32)
        if room_tones and rng.random() < 0.65:
            src = rng.choice(room_tones)
            if len(src) >= n_samp:
                start = rng.randint(0, len(src) - n_samp)
                return src[start : start + n_samp].copy()
            reps = math.ceil(n_samp / len(src))
            return np.tile(src, reps)[:n_samp].copy()
        kind = rng.choice(["digital_zero", "pink", "brown", "hum_fan"])
        return _synth_ambient_noise(rng, n_samp, kind)

    lead_n = int(round(lead_s * SAMPLE_RATE / SAMPLES_PER_TICK)) * SAMPLES_PER_TICK
    trail_n = int(round(trail_s * SAMPLE_RATE / SAMPLES_PER_TICK)) * SAMPLES_PER_TICK
    out = np.concatenate([_tone(lead_n), np.asarray(audio, dtype=np.float32), _tone(trail_n)])
    return out, lead_n / SAMPLE_RATE


def _infer_tool_spec_from_call(tool_name: str, args_dict: dict[str, Any]) -> tuple[str, dict[str, dict[str, str]], list[str]]:
    props: dict[str, dict[str, str]] = {}
    for k, v in sorted(args_dict.items()):
        if isinstance(v, bool):
            ptype = "BOOLEAN"
        elif isinstance(v, (int, float)):
            ptype = "NUMBER"
        elif isinstance(v, list):
            ptype = "ARRAY"
        else:
            ptype = "STRING"
        props[k] = {"type": ptype, "description": f"The {k.replace('_', ' ')} parameter."}
    desc = f"Execute {tool_name.replace('_', ' ')}."
    return desc, props, sorted(args_dict.keys())


def _align_distinct_events(events: list[dict[str, Any]], max_t: float) -> list[dict[str, Any]]:
    """Snap event times onto distinct strictly increasing 200 ms ticks inside [0.4, max_t]."""
    out: list[dict[str, Any]] = []
    used_ticks: set[int] = set()
    max_tick = max(1, int(math.floor(max_t * 1000.0 / TICK_MS)) - 1)
    for ev in sorted(events, key=lambda x: float(x["t"])):
        tick = max(1, min(max_tick, math.ceil(float(ev["t"]) * 1000.0 / TICK_MS - 1e-9) - 1))
        while tick in used_ticks and tick < max_tick:
            tick += 1
        if tick in used_ticks:
            continue
        used_ticks.add(tick)
        out.append({"t": round((tick + 1) * 0.2, 4), "action": ev["action"]})
    return out


def _audio_nuisance_features(pcm: Any, rec: dict[str, Any]) -> list[float]:
    import numpy as np

    arr = np.asarray(pcm, dtype=np.float32)
    dur = len(arr) / SAMPLE_RATE
    rms = float(np.sqrt(np.mean(arr**2))) if len(arr) else 0.0
    # Frame-level energy (200 ms ticks)
    n_ticks = max(1, len(arr) // SAMPLES_PER_TICK)
    frames = arr[: n_ticks * SAMPLES_PER_TICK].reshape(n_ticks, SAMPLES_PER_TICK)
    f_rms = np.sqrt(np.mean(frames**2, axis=1))
    voiced = f_rms >= 0.008
    sil_ratio = float(1.0 - np.mean(voiced))
    if np.any(voiced):
        first_v = int(np.argmax(voiced)) * 0.2
        last_v = (n_ticks - 1 - int(np.argmax(voiced[::-1]))) * 0.2
        trail_sil = max(0.0, dur - last_v)
    else:
        first_v = dur
        trail_sil = dur
    return [dur, rms, sil_ratio, first_v, trail_sil]


def _run_dataset_audit_gate(
    sft_rows: list[dict[str, Any]],
    rl_rows: list[dict[str, Any]],
    eval_rows: list[dict[str, Any]],
    feats_by_clip: dict[str, list[float]],
) -> dict[str, Any]:
    import numpy as np

    audio_sft = [r for r in sft_rows if r.get("modality") != "plain_text"]
    # 1. Source x Prompt Positive Rate table
    sp_counts: dict[tuple[str, str], list[int]] = defaultdict(lambda: [0, 0])  # [pos, total]
    pos_durs, neg_durs = [], []
    pos_trails, neg_trails = [], []
    X, y = [], []
    for r in audio_sft:
        src = str(r.get("source_group", r.get("source", "unknown")))
        pmode = str(r.get("prompt_mode", "default"))
        is_pos = 1 if r.get("events") else 0
        sp_counts[(src, pmode)][0] += is_pos
        sp_counts[(src, pmode)][1] += 1
        f = feats_by_clip.get(r["clip_id"])
        if f is not None:
            X.append(f)
            y.append(is_pos)
            (pos_durs if is_pos else neg_durs).append(f[0])
            (pos_trails if is_pos else neg_trails).append(f[4])

    print("\n=== V10 DATASET AUDIT GATE (halo_audio_v5) ===", flush=True)
    print(f"Total SFT audio={len(audio_sft)}, SFT plain={len(sft_rows)-len(audio_sft)}, RL={len(rl_rows)}, Eval={len(eval_rows)}")
    print("Source x Prompt positive rate:")
    sp_table = {}
    for (src, pmode), (pos, tot) in sorted(sp_counts.items()):
        rate = pos / max(1, tot)
        sp_table[f"{src}|{pmode}"] = {"pos": pos, "total": tot, "pos_rate": round(rate, 3)}
        print(f"  {src:24s} | {pmode:12s} | pos={pos:4d}/{tot:4d} ({rate*100:5.1f}%)")

    pos_med = float(np.median(pos_durs)) if pos_durs else 0.0
    neg_med = float(np.median(neg_durs)) if neg_durs else 0.0
    pos_p90 = float(np.percentile(pos_durs, 90)) if pos_durs else 0.0
    neg_p90 = float(np.percentile(neg_durs, 90)) if neg_durs else 0.0
    pos_tr_med = float(np.median(pos_trails)) if pos_trails else 0.0
    neg_tr_med = float(np.median(neg_trails)) if neg_trails else 0.0
    print(f"Duration (s): pos median={pos_med:.1f} p90={pos_p90:.1f} | neg median={neg_med:.1f} p90={neg_p90:.1f}")
    print(f"Trailing silence (s): pos median={pos_tr_med:.1f} | neg median={neg_tr_med:.1f}")

    # 2. Pure-numpy logistic regression AUC on acoustic nuisance features (all clips AND speech-only clips!)
    def _logreg_auc(rows_xy: list[tuple[list[float], int]]) -> float:
        if not rows_xy or len({yy for _, yy in rows_xy}) < 2:
            return 0.5
        X_arr = np.asarray([xx for xx, _ in rows_xy], dtype=np.float64)
        y_arr = np.asarray([yy for _, yy in rows_xy], dtype=np.float64)
        Xn = (X_arr - X_arr.mean(axis=0)) / (X_arr.std(axis=0) + 1e-8)
        idx = np.arange(len(y_arr))
        np.random.default_rng(42).shuffle(idx)
        cut = int(0.8 * len(idx))
        Xtr, ytr, Xte, yte = Xn[idx[:cut]], y_arr[idx[:cut]], Xn[idx[cut:]], y_arr[idx[cut:]]
        w, b = np.zeros(Xn.shape[1], dtype=np.float64), 0.0
        for _ in range(300):
            p = 1.0 / (1.0 + np.exp(-np.clip(Xtr @ w + b, -20, 20)))
            err = p - ytr
            w -= 0.1 * ((Xtr.T @ err) / len(ytr) + 0.01 * w)
            b -= 0.1 * float(np.mean(err))
        scores = 1.0 / (1.0 + np.exp(-np.clip(Xte @ w + b, -20, 20)))
        pos_s, neg_s = scores[yte == 1], scores[yte == 0]
        if not len(pos_s) or not len(neg_s):
            return 0.5
        order = np.argsort(scores)
        ranks = np.empty_like(order, dtype=np.float64)
        ranks[order] = np.arange(1, len(scores) + 1)
        return float((ranks[yte == 1].sum() - len(pos_s) * (len(pos_s) + 1) / 2.0) / (len(pos_s) * len(neg_s)))

    auc = _logreg_auc(list(zip(X, y, strict=True)))
    speech_xy = [(f, yy) for f, yy in zip(X, y, strict=True) if f[1] >= 0.01 and f[2] < 0.85]
    speech_auc = _logreg_auc(speech_xy)
    print(f"Nuisance Classifier ROC-AUC: all={auc:.4f} | speech_only(n={len(speech_xy)})={speech_auc:.4f}")

    # 3. Disjointness check across SFT, RL, Eval parent_group_ids
    sft_groups = {r.get("group_id") for r in audio_sft if r.get("group_id")}
    rl_groups = {r.get("group_id") for r in rl_rows if r.get("group_id")}
    ev_groups = {r.get("group_id") for r in eval_rows if r.get("group_id")}
    ov_sft_rl = sft_groups & rl_groups
    ov_sft_ev = sft_groups & ev_groups
    ov_rl_ev = rl_groups & ev_groups
    print(f"Group overlaps: SFT∩RL={len(ov_sft_rl)}, SFT∩Eval={len(ov_sft_ev)}, RL∩Eval={len(ov_rl_ev)}")
    if ov_sft_rl or ov_sft_ev or ov_rl_ev:
        raise RuntimeError(
            f"LEAKAGE DETECTED: SFT∩RL={sorted(ov_sft_rl)[:5]}, SFT∩Eval={sorted(ov_sft_ev)[:5]}, RL∩Eval={sorted(ov_rl_ev)[:5]}"
        )

    return {
        "n_sft_audio": len(audio_sft),
        "n_sft_plain": len(sft_rows) - len(audio_sft),
        "n_rl": len(rl_rows),
        "n_eval": len(eval_rows),
        "source_prompt_table": sp_table,
        "pos_dur_median_s": round(pos_med, 2),
        "neg_dur_median_s": round(neg_med, 2),
        "pos_trail_median_s": round(pos_tr_med, 2),
        "neg_trail_median_s": round(neg_tr_med, 2),
        "nuisance_auc_all": round(auc, 4),
        "nuisance_auc_speech_only": round(speech_auc, 4),
    }


def _generate_expanded_plain_anchors(seed: int = 2026) -> list[dict[str, Any]]:
    """400 existing plain anchors + 200 multi-turn and multi-tool standard chat anchors."""
    from competition.audio_sft.build_plain_anchors import generate_plain_anchors
    from halo.data.audio_stream import format_gemma_tool_call, format_gemma_tool_declaration

    rows = generate_plain_anchors(seed=seed)
    # Add 100 multi-turn general Q&A anchors (no streaming tokens)
    mt_pairs = [
        ("What is photosynthesis?", "Photosynthesis is the process plants use to convert sunlight, water, and carbon dioxide into glucose and oxygen.",
         "Which organelle performs it?", "Chloroplasts perform photosynthesis in plant cells."),
        ("Who wrote 1984?", "George Orwell wrote 1984, published in 1949.",
         "What is the name of the main character?", "The main character is Winston Smith."),
        ("What is the boiling point of ethanol?", "Ethanol boils at about 78.4 degrees Celsius at standard atmospheric pressure.",
         "Is that lower than water?", "Yes, water boils at 100 degrees Celsius, so ethanol boils about 21.6 degrees lower."),
        ("Name the three primary branches of the US federal government.", "The three branches are the legislative, executive, and judicial branches.",
         "Which branch interprets laws?", "The judicial branch, headed by the Supreme Court, interprets the laws."),
        ("What does HTTP status code 404 mean?", "HTTP 404 means the requested resource could not be found on the server.",
         "What about 503?", "HTTP 503 means Service Unavailable, usually due to temporary overload or maintenance."),
        ("What is the chemical symbol for potassium?", "The chemical symbol for potassium is K, from Latin kalium.",
         "And what is its atomic number?", "Potassium has atomic number 19."),
        ("How many bits are in a byte?", "There are 8 bits in one byte.",
         "How many distinct values can one unsigned byte hold?", "An unsigned 8-bit byte holds 256 distinct values, from 0 to 255."),
        ("What is the capital of Canada?", "The capital of Canada is Ottawa.",
         "Which province is it in?", "Ottawa is located in the province of Ontario."),
        ("Define big-O notation briefly.", "Big-O notation describes an upper bound on how an algorithm's time or space grows as input size increases.",
         "What is the time complexity of binary search?", "Binary search runs in O(log n) time on a sorted array."),
        ("Which planet has the most prominent ring system?", "Saturn has the most prominent and extensive ring system in the solar system.",
         "What are its rings mostly made of?", "Saturn's rings are made mostly of water ice particles mixed with rocky debris."),
    ]
    for idx in range(100):
        q1, a1, q2, a2 = mt_pairs[idx % len(mt_pairs)]
        rows.append(
            {
                "clip_id": f"plain_gen_multiturn_{idx:04d}",
                "slice": "plain_general",
                "sub_slice": "multiturn_qa",
                "modality": "plain_text",
                "source": "synthetic_plain_anchor_v10",
                "messages": [
                    {"role": "user", "content": q1},
                    {"role": "assistant", "content": a1},
                    {"role": "user", "content": q2},
                    {"role": "assistant", "content": a2},
                ],
            }
        )

    # Add 100 standard multi-tool plain chat anchors (unrelated to FDB-v3 schemas)
    tool_catalog = [
        ("lookup_book", "Look up book details by ISBN or title.", {"title": {"type": "STRING", "description": "Book title"}}, ["title"],
         [("Find details for Dune.", {"title": "Dune"}), ("Look up the book Neuromancer.", {"title": "Neuromancer"}),
          ("Get metadata for Foundation.", {"title": "Foundation"}), ("Search for the book Snow Crash.", {"title": "Snow Crash"})]),
        ("convert_units", "Convert a value between measurement units.",
         {"value": {"type": "NUMBER", "description": "Numeric amount"}, "from_unit": {"type": "STRING", "description": "Source unit"}, "to_unit": {"type": "STRING", "description": "Target unit"}},
         ["value", "from_unit", "to_unit"],
         [("Convert 12 kilometers to miles.", {"value": 12, "from_unit": "km", "to_unit": "mi"}),
          ("Change 250 grams into ounces.", {"value": 250, "from_unit": "g", "to_unit": "oz"}),
          ("Convert 68 Fahrenheit to Celsius.", {"value": 68, "from_unit": "F", "to_unit": "C"})]),
        ("check_library_hours", "Check opening hours for a public library branch.",
         {"branch": {"type": "STRING", "description": "Branch name"}, "day": {"type": "STRING", "description": "Day of week"}},
         ["branch", "day"],
         [("What are the Saturday hours for the Central library branch?", {"branch": "Central", "day": "Saturday"}),
          ("Is the Westside library open on Tuesday?", {"branch": "Westside", "day": "Tuesday"})]),
        ("create_reminder", "Schedule a reminder note for a given time.",
         {"note": {"type": "STRING", "description": "Reminder text"}, "time": {"type": "STRING", "description": "Time string"}},
         ["note", "time"],
         [("Remind me to stretch at 3 PM.", {"note": "stretch", "time": "3 PM"}),
          ("Set a reminder to call Sam at 9:30 AM.", {"note": "call Sam", "time": "9:30 AM"})]),
    ]
    rng = random.Random(seed + 77)
    for idx in range(100):
        t_idx = idx % len(tool_catalog)
        name, desc, props, req, examples = tool_catalog[t_idx]
        prompt, args = examples[(idx // len(tool_catalog)) % len(examples)]
        # Declare 3 tools in randomized order
        other_idxs = [j for j in range(len(tool_catalog)) if j != t_idx]
        chosen = [t_idx, *rng.sample(other_idxs, 2)]
        rng.shuffle(chosen)
        decls = "".join(
            format_gemma_tool_declaration(tool_catalog[j][0], tool_catalog[j][1], tool_catalog[j][2], tool_catalog[j][3])
            for j in chosen
        )
        rows.append(
            {
                "clip_id": f"plain_gen_multitool_{idx:04d}",
                "slice": "plain_general",
                "sub_slice": "multitool_plain",
                "modality": "plain_text",
                "source": "synthetic_plain_anchor_v10",
                "messages": [
                    {"role": "system", "content": "Use the declared tools when helpful.\n" + decls},
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": format_gemma_tool_call(name, args)},
                ],
            }
        )
    return rows


@app.function(
    image=halo_image,
    gpu="H100",
    cpu=8,
    memory=65536,
    volumes={"/mnt/hf": hf_volume, "/mnt/data": data_volume},
    secrets=[hf_secret],
    timeout=7200,
)
def build_all(seed: int = 2026) -> dict[str, Any]:
    """Build halo_audio_v5 (train_sft, train_rl, eval_open_mic, eval_perit, eval_emilia) on H100."""
    import csv

    import numpy as np
    import pyarrow.parquet as pq
    import soundfile as sf
    import torch
    from datasets import Audio, load_dataset
    from huggingface_hub import HfApi, hf_hub_download
    from scipy.signal import resample_poly
    from transformers import AutoModelForImageTextToText, AutoProcessor, pipeline

    from halo.data.audio_stream import (
        SINGLE_TOOL_STREAM_FORMAT,
        format_gemma_tool_call,
        format_gemma_tool_declaration,
        format_gemma_tool_response,
    )

    t0 = time.monotonic()
    rng = random.Random(seed)
    tok = os.environ.get("HF_TOKEN")
    api = HfApi(token=tok)

    wav_root = OUT_ROOT / "wavs"
    wav_root.mkdir(parents=True, exist_ok=True)

    sft_rows: list[dict[str, Any]] = []
    rl_rows: list[dict[str, Any]] = []
    eval_perit_rows: list[dict[str, Any]] = []
    eval_emilia_rows: list[dict[str, Any]] = []
    eval_open_mic_rows: list[dict[str, Any]] = []
    feats_by_clip: dict[str, list[float]] = {}

    train_room_tones: list[np.ndarray] = []
    rl_room_tones: list[np.ndarray] = []
    eval_room_tones: list[np.ndarray] = []

    def _save_clip(
        split_list: list[dict[str, Any]],
        sub_dir: str,
        clip_id: str,
        pcm: np.ndarray,
        *,
        slice_name: str,
        sub_slice: str,
        source: str,
        source_group: str,
        group_id: str,
        events: list[dict[str, Any]],
        bg_injections: list[dict[str, Any]] | None = None,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        prompt_mode: str = "default",
        tool_declarations: list[str] | None = None,
        window_min_t: float | None = None,
        window_max_t: float | None = None,
        user_transcript: str = "",
    ) -> None:
        wpath = wav_root / sub_dir / f"{clip_id}.wav"
        n_frames = _write_wav_pcm16(wpath, pcm)
        dur_s = round(n_frames / SAMPLE_RATE, 4)
        rec: dict[str, Any] = {
            "clip_id": clip_id,
            "wav_path": str(wpath),
            "n_frames": n_frames,
            "duration_s": dur_s,
            "slice": slice_name,
            "sub_slice": sub_slice,
            "source": source,
            "source_group": source_group,
            "group_id": group_id,
            "stream_format": SINGLE_TOOL_STREAM_FORMAT,
            "system_prompt": system_prompt,
            "prompt_mode": prompt_mode,
            "events": events,
            "bg_injections": bg_injections or [],
            "user_transcript": user_transcript,
        }
        if tool_declarations is not None:
            rec["tool_declarations"] = tool_declarations
        if window_min_t is not None:
            rec["window_min_t"] = round(window_min_t, 4)
        if window_max_t is not None:
            rec["window_max_t"] = round(window_max_t, 4)
        split_list.append(rec)
        feats_by_clip[clip_id] = _audio_nuisance_features(pcm, rec)

    # =========================================================================
    # STEP 1: PERIT REAL STUDIO HUMAN STEREO CONVERSATIONS (CC-BY-4.0)
    # Speaker-pair disjoint split: Amanda_Heather -> eval; others split by file into SFT vs RL
    # =========================================================================
    # 1. Perit stage cache so restarts never redo 5 min of Whisper transcription!
    stage1_cache = OUT_ROOT / "_cache_stage1_perit.json"
    asr = pipeline(
        "automatic-speech-recognition",
        model="openai/whisper-large-v3-turbo",
        torch_dtype=torch.bfloat16,
        device="cuda:0",
        chunk_length_s=25,
        batch_size=16,
    )
    perit_meta: list[dict[str, str]] = []
    if stage1_cache.is_file():
        print("\n[1/5] Loading cached Stage 1 (Perit)...", flush=True)
        c1 = json.loads(stage1_cache.read_text(encoding="utf-8"))
        sft_rows.extend(c1["sft"])
        rl_rows.extend(c1["rl"])
        eval_perit_rows.extend(c1["eval"])
        feats_by_clip.update(c1["feats"])
        for tname, dst in [("train_tones.npz", train_room_tones), ("rl_tones.npz", rl_room_tones), ("eval_tones.npz", eval_room_tones)]:
            tp = OUT_ROOT / tname
            if tp.is_file():
                z = np.load(tp)
                dst.extend([z[k] for k in z.files])
    else:
        print("\n[1/5] Loading Whisper-large-v3-turbo and processing Perit real-human stereo calls...", flush=True)
        pm_path = hf_hub_download("perit-ai/perit-duplex-support-en", "data/metadata.csv", repo_type="dataset", token=tok)
        with open(pm_path, encoding="utf-8") as pm_fh:
            perit_meta = list(csv.DictReader(pm_fh))
    perit_by_pair: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in perit_meta:
        perit_by_pair[row["speaker_pair"]].append(row)

    perit_split_map: dict[str, str] = {}
    for pair, rows in sorted(perit_by_pair.items()):
        rows_sorted = sorted(rows, key=lambda r: r["file_name"])
        if pair == "Amanda_Heather":
            for r in rows_sorted:
                perit_split_map[r["file_name"]] = "eval"
        else:
            # Last 2 files of Andy_Dom / Dylan_Jonathan, last 3 of Aldo_Michael -> RL; rest -> SFT
            n_rl = 3 if len(rows_sorted) >= 15 else 2
            for r in rows_sorted[:-n_rl]:
                perit_split_map[r["file_name"]] = "sft"
            for r in rows_sorted[-n_rl:]:
                perit_split_map[r["file_name"]] = "rl"

    def _transcribe_channel_vad(mono_16k: np.ndarray, asr_pipe: Any) -> list[dict[str, Any]]:
        """Run VAD-gated Whisper on an isolated single-speaker channel; return clean (start, end, text) turns."""
        # Find active speech regions (>0.008 RMS) merged across <=0.6s gaps
        n_f = len(mono_16k) // SAMPLES_PER_TICK
        if n_f < 2:
            return []
        rms = np.sqrt(np.mean(mono_16k[: n_f * SAMPLES_PER_TICK].reshape(n_f, SAMPLES_PER_TICK) ** 2, axis=1))
        active = rms >= 0.008
        regions: list[tuple[int, int]] = []
        i = 0
        while i < n_f:
            if not active[i]:
                i += 1
                continue
            start = i
            while i < n_f:
                if active[i]:
                    i += 1
                else:
                    # Bridge silence up to 3 ticks (0.6s)
                    j = i
                    while j < n_f and not active[j] and (j - i) < 3:
                        j += 1
                    if j < n_f and active[j]:
                        i = j
                    else:
                        break
            end = i
            if end - start >= 2:  # >= 0.4s
                regions.append((start, end))
        if not regions:
            return []
        # Batch transcribe VAD-gated segments
        chunks = []
        meta = []
        for s_t, e_t in regions:
            s_samp = max(0, (s_t - 1) * SAMPLES_PER_TICK)
            e_samp = min(len(mono_16k), (e_t + 1) * SAMPLES_PER_TICK)
            seg = mono_16k[s_samp:e_samp]
            if float(np.sqrt(np.mean(seg**2))) < 0.008:
                continue
            if len(seg) > 28 * SAMPLE_RATE:
                seg = seg[: 28 * SAMPLE_RATE]
            chunks.append({"raw": seg, "sampling_rate": SAMPLE_RATE})
            meta.append((s_t * 0.2, e_t * 0.2))
        if not chunks:
            return []
        outs = asr_pipe(chunks, generate_kwargs={"language": "en", "task": "transcribe"})
        turns = []
        for (st, en), res in zip(meta, outs, strict=True):
            txt = " ".join(str(res.get("text", "")).strip().split())
            if _is_clean_spoken_text(txt, min_len=4, max_len=260) and not _is_whisper_hallucination(txt):
                turns.append({"start": st, "end": en, "text": txt})
        return turns

    perit_counts = Counter()
    for fidx, row in enumerate(perit_meta):
        fname = row["file_name"]
        split = perit_split_map[fname]
        wav_local = hf_hub_download("perit-ai/perit-duplex-support-en", f"data/{fname}", repo_type="dataset", token=tok)
        raw_wav, sr = sf.read(wav_local, dtype="float32")
        if raw_wav.ndim != 2 or raw_wav.shape[1] != 2:
            continue
        if sr == 48000:
            left = resample_poly(raw_wav[:, 0], 1, 3).astype(np.float32)
            right = resample_poly(raw_wav[:, 1], 1, 3).astype(np.float32)
        else:
            from scipy.signal import resample

            n_out = int(round(len(raw_wav) * SAMPLE_RATE / sr))
            left = resample(raw_wav[:, 0], n_out).astype(np.float32)
            right = resample(raw_wav[:, 1], n_out).astype(np.float32)

        # Agent opens customer support calls -> opening_channel is agent; verify on channel 0 vs 1
        agent_ch = left if row["opening_channel"].strip().lower() == "left" else right
        cust_ch = right if row["opening_channel"].strip().lower() == "left" else left

        # Harvest real silent room-tone gaps (>= 3s) from customer channel into split-disjoint pool!
        n_f = len(cust_ch) // SAMPLES_PER_TICK
        c_rms = np.sqrt(np.mean(cust_ch[: n_f * SAMPLES_PER_TICK].reshape(n_f, SAMPLES_PER_TICK) ** 2, axis=1))
        sil_run = 0
        tone_pool = train_room_tones if split == "sft" else (rl_room_tones if split == "rl" else eval_room_tones)
        for ti in range(n_f):
            if c_rms[ti] < 0.004:
                sil_run += 1
            else:
                if sil_run >= 15 and len(tone_pool) < 120:  # >= 3s pure room tone
                    s0 = (ti - sil_run) * SAMPLES_PER_TICK
                    s1 = ti * SAMPLES_PER_TICK
                    tone_pool.append(cust_ch[s0:s1].copy())
                sil_run = 0

        cust_turns = _transcribe_channel_vad(cust_ch, asr)
        agent_turns = _transcribe_channel_vad(agent_ch, asr)
        if not cust_turns or not agent_turns:
            continue

        # Double-check channel polarity on first file
        if fidx == 0:
            print(f"  Perit polarity check ({fname}): opening={row['opening_channel']}, agent[0]={agent_turns[0]['text'][:70]!r}, cust[0]={cust_turns[0]['text'][:70]!r}", flush=True)

        # Build positive multi-turn windows (1-3 agent turns following customer speech!)
        group_id = f"perit:{row['speaker_pair']}:{fname}"
        target_list = sft_rows if split == "sft" else (rl_rows if split == "rl" else eval_perit_rows)
        pos_cap = 32 if split == "sft" else (24 if split == "rl" else 5)
        neg_cap = 11 if split == "sft" else (12 if split == "rl" else 3)

        # Pair each customer turn with the first agent reply after customer finishes (0.1s..2.5s)
        paired_turns = []
        for ct in cust_turns:
            # Skip tiny backchannels like "yeah" / "uh-huh"
            if len(ct["text"].split()) < 3:
                continue
            replies = [
                at for at in agent_turns
                if ct["end"] - 0.3 <= at["start"] <= ct["end"] + 2.5 and at["start"] > ct["start"] + 0.5
            ]
            if replies:
                at = replies[0]
                paired_turns.append((ct, at))

        # Group into 1-3 turn windows fitting inside 22s (+ lead/trail silence up to 28s)
        p_built = 0
        idx_p = 0
        while idx_p < len(paired_turns) and p_built < pos_cap:
            n_win = rng.choice([1, 1, 2, 2, 3]) if split != "eval" else rng.choice([1, 2])
            chunk_pairs = [paired_turns[idx_p]]
            for k in range(1, n_win):
                if idx_p + k < len(paired_turns):
                    cand_end = max(paired_turns[idx_p + k][0]["end"], paired_turns[idx_p + k][1]["start"] + 0.4)
                    if cand_end - chunk_pairs[0][0]["start"] <= 19.0:
                        chunk_pairs.append(paired_turns[idx_p + k])
            idx_p += len(chunk_pairs)

            w_start = max(0.0, chunk_pairs[0][0]["start"] - 0.2)
            last_ct, last_at = chunk_pairs[-1]
            w_end = min(len(cust_ch) / SAMPLE_RATE, max(last_ct["end"], last_at["start"]) + 0.6)
            seg = cust_ch[int(w_start * SAMPLE_RATE) : int(w_end * SAMPLE_RATE)]
            if len(seg) < SAMPLE_RATE:
                continue
            lead_s = rng.uniform(0.0, 6.0) if split != "eval" else rng.uniform(0.6, 5.0)
            trail_s = rng.uniform(2.0, 9.0) if split != "eval" else rng.uniform(4.0, 8.0)
            max_body_s = 28.0 - lead_s - trail_s
            if len(seg) / SAMPLE_RATE > max_body_s:
                trail_s = max(2.0, 28.0 - lead_s - len(seg) / SAMPLE_RATE)
            pcm_out, actual_lead = _pad_with_room_tone(seg, rng, tone_pool, lead_s=lead_s, trail_s=trail_s)
            dur_out = len(pcm_out) / SAMPLE_RATE
            raw_evs = []
            for ct, at in chunk_pairs:
                reply_t = max(ct["end"], at["start"]) - w_start + actual_lead + 0.2
                raw_evs.append({"t": reply_t, "action": f"<say> {at['text']}"})
            evs = _align_distinct_events(raw_evs, dur_out - 0.4)
            if not evs:
                continue
            first_u_end = chunk_pairs[0][0]["end"] - w_start + actual_lead
            _save_clip(
                target_list,
                f"perit_{split}",
                f"perit_{split}_{fidx:02d}_p{p_built:03d}",
                pcm_out,
                slice_name="perit_duplex",
                sub_slice=f"multiturn_{len(evs)}",
                source=f"perit/{row['speaker_pair']}",
                source_group="perit_real_human",
                group_id=group_id,
                events=evs,
                window_min_t=max(0.2, first_u_end - 0.2),
                window_max_t=evs[0]["t"] + 2.0,
                user_transcript=" | ".join(ct["text"] for ct, _ in chunk_pairs),
            )
            p_built += 1
            perit_counts[f"{split}_pos"] += 1

        # Matched Perit NEGATIVES from the SAME real human speakers (mid-turn cutoffs + silent customer gaps)
        n_built = 0
        for ct in cust_turns:
            if n_built >= neg_cap:
                break
            dur_ct = ct["end"] - ct["start"]
            # Mid-turn cutoff (first 55% of a >= 4s customer utterance, non-question, followed by 5-12s silence!)
            if dur_ct >= 4.0 and "?" not in ct["text"] and not INTERROGATIVE_START_RE.match(ct["text"]):
                cut_end = ct["start"] + dur_ct * rng.uniform(0.45, 0.65)
                seg = cust_ch[int(ct["start"] * SAMPLE_RATE) : int(cut_end * SAMPLE_RATE)]
                lead_s = rng.uniform(0.4, 6.0)
                trail_s = rng.uniform(5.0, 12.0)  # Speech-then-silence negative!
                pcm_out, _ = _pad_with_room_tone(seg, rng, tone_pool, lead_s=lead_s, trail_s=trail_s)
                if len(pcm_out) / SAMPLE_RATE > 29.0:
                    pcm_out = pcm_out[: int(29.0 * SAMPLE_RATE)]
                _save_clip(
                    target_list,
                    f"perit_{split}",
                    f"perit_{split}_{fidx:02d}_n{n_built:03d}",
                    pcm_out,
                    slice_name="restraint_real_human",
                    sub_slice="perit_midturn_speech_then_silence",
                    source=f"perit/{row['speaker_pair']}",
                    source_group="perit_real_human",
                    group_id=group_id,
                    events=[],
                    user_transcript=ct["text"],
                )
                n_built += 1
                perit_counts[f"{split}_neg"] += 1

    print(f"  Perit done in {time.monotonic()-t0:.1f}s: {dict(perit_counts)}, room_tones(sft/rl/ev)=({len(train_room_tones)}/{len(rl_room_tones)}/{len(eval_room_tones)})", flush=True)
    if not stage1_cache.is_file():
        OUT_ROOT.mkdir(parents=True, exist_ok=True)
        stage1_cache.write_text(
            json.dumps({"sft": sft_rows, "rl": rl_rows, "eval": eval_perit_rows, "feats": feats_by_clip}),
            encoding="utf-8",
        )
        for tname, src_t in [("train_tones.npz", train_room_tones), ("rl_tones.npz", rl_room_tones), ("eval_tones.npz", eval_room_tones)]:
            if src_t:
                np.savez(OUT_ROOT / tname, **{f"t{k}": v for k, v in enumerate(src_t)})
        data_volume.commit()

    # =========================================================================
    # STEP 2: EMILIADUPLEX ENGLISH (Apache-2.0) — MATCHED POSITIVES & NEGATIVES + NATIVE MULTI-TOOL
    # =========================================================================
    print("\n[2/5] Processing AmphionLive/EmiliaDuplex English (QA, backchannel, distractors, delegation, tool_use)...", flush=True)
    all_emilia = list(api.list_repo_files("AmphionLive/EmiliaDuplex", repo_type="dataset"))

    def _pick_shards(prefix: str, start: int, count: int) -> list[str]:
        matched = sorted(f for f in all_emilia if f.startswith(prefix) and f.endswith(".parquet"))
        return matched[start : start + count]

    # Disjoint shard allocations:
    #   SFT: p002..p008 (first 3 shards each), p001 (first 8 shards), p011 (first 8 shards), delegation (first 8), tool_use (first 14)
    #   RL:  p010 (first 4 shards), p001 (shards 10..12), p012 (first 4 shards), delegation (shards 10..12), tool_use (shards 20..24)
    #   Eval: official held_out/qa/p001..p012 + tool_use_100mb/held_out
    emilia_plan = [
        (
            "sft",
            "emilia_qa",
            _pick_shards("data/qa/p002/", 0, 3)
            + _pick_shards("data/qa/p003/", 0, 3)
            + _pick_shards("data/qa/p004/", 0, 3)
            + _pick_shards("data/qa/p005/", 0, 3)
            + _pick_shards("data/qa/p006/", 0, 3)
            + _pick_shards("data/qa/p007/", 0, 3),
            1200,
            350,
        ),
        ("sft", "emilia_backchannel", _pick_shards("data/qa/p001/", 0, 8), 550, 180),
        ("sft", "emilia_distractors", _pick_shards("data/qa/p011/", 0, 9), 550, 240),
        ("rl", "emilia_qa", _pick_shards("data/qa/p010/", 0, 4), 120, 60),
        ("rl", "emilia_backchannel", _pick_shards("data/qa/p001/", 12, 3), 60, 30),
        ("rl", "emilia_distractors", _pick_shards("data/qa/p012/", 0, 4), 60, 40),
        ("eval", "emilia_qa", _pick_shards("held_out/qa/p002/", 0, 2) + _pick_shards("held_out/qa/p001/", 0, 2) + _pick_shards("held_out/qa/p011/", 0, 2), 45, 20),
    ]

    emilia_counts = Counter()
    for split, fam_tag, shards, pos_target, neg_target in emilia_plan:
        target_list = sft_rows if split == "sft" else (rl_rows if split == "rl" else eval_emilia_rows)
        tone_pool = train_room_tones if split == "sft" else (rl_room_tones if split == "rl" else eval_room_tones)
        p_done = 0
        n_done = 0
        for spath in shards:
            if p_done >= pos_target and n_done >= neg_target:
                break
            local = hf_hub_download("AmphionLive/EmiliaDuplex", spath, repo_type="dataset", token=tok)
            tbl = pq.read_table(local, columns=["session_id", "source_family", "language", "timing_status", "audio", "turns", "overlays"])
            for i in range(tbl.num_rows):
                if p_done >= pos_target and n_done >= neg_target:
                    break
                if tbl["language"][i].as_py() != "en" or tbl["timing_status"][i].as_py() != "training_aligned":
                    continue
                audio_struct = tbl["audio"][i].as_py()
                if not isinstance(audio_struct, dict) or not audio_struct.get("bytes"):
                    continue
                sid = str(tbl["session_id"][i].as_py())
                turns = tbl["turns"][i].as_py() or []
                overlays = tbl["overlays"][i].as_py() or []
                clean_turns = [
                    t for t in turns
                    if t.get("supervised")
                    and t.get("reply_decision_frame") is not None
                    and str(t.get("user_text") or "").strip()
                    and _is_clean_spoken_text(str(t.get("assistant_text") or ""), min_len=5, max_len=260)
                    and (int(t["user_end_sample"]) - int(t["user_start_sample"])) >= 8000
                ]
                if not clean_turns:
                    continue

                wav, sr = sf.read(io.BytesIO(audio_struct["bytes"]), dtype="float32")
                if sr != SAMPLE_RATE:
                    continue
                user_mono = wav[:, 0] if wav.ndim == 2 else wav

                # Alternate positive vs matched negative proportionally so both fill evenly across shards!
                want_pos = p_done < pos_target and (
                    n_done >= neg_target or (p_done / max(1, pos_target)) <= (n_done / max(1, neg_target))
                )
                if want_pos:
                    n_win = rng.choice([1, 1, 2, 2, 3]) if split != "eval" else rng.choice([1, 2])
                    start_idx = rng.randint(0, max(0, len(clean_turns) - 1))
                    chosen = [clean_turns[start_idx]]
                    for k in range(1, n_win):
                        if start_idx + k < len(clean_turns):
                            nxt = clean_turns[start_idx + k]
                            span_s = (nxt["reply_decision_frame"] * 0.08 + 0.4) - (chosen[0]["user_start_sample"] / SAMPLE_RATE)
                            if span_s <= 19.0:
                                chosen.append(nxt)
                    w_start_s = max(0.0, chosen[0]["user_start_sample"] / SAMPLE_RATE - 0.2)
                    last_t = chosen[-1]
                    w_end_s = min(len(user_mono) / SAMPLE_RATE, max(last_t["user_end_sample"] / SAMPLE_RATE, last_t["reply_decision_frame"] * 0.08) + 0.5)
                    seg = user_mono[int(w_start_s * SAMPLE_RATE) : int(w_end_s * SAMPLE_RATE)]
                    if len(seg) >= SAMPLE_RATE:
                        lead_s = rng.uniform(0.0, 6.0) if split != "eval" else rng.uniform(0.4, 4.0)
                        trail_s = rng.uniform(2.0, 9.0) if split != "eval" else rng.uniform(4.0, 8.0)
                        if len(seg) / SAMPLE_RATE + lead_s + trail_s > 28.5:
                            trail_s = max(2.0, 28.5 - lead_s - len(seg) / SAMPLE_RATE)
                        pcm_out, actual_lead = _pad_with_room_tone(seg, rng, tone_pool, lead_s=lead_s, trail_s=trail_s)
                        dur_out = len(pcm_out) / SAMPLE_RATE
                        raw_evs = []
                        for ct in chosen:
                            u_end = ct["user_end_sample"] / SAMPLE_RATE
                            r_t = max(u_end + 0.2, ct["reply_decision_frame"] * 0.08) - w_start_s + actual_lead
                            raw_evs.append({"t": r_t, "action": f"<say> {' '.join(ct['assistant_text'].split())}"})
                        evs = _align_distinct_events(raw_evs, dur_out - 0.4)
                        if evs:
                            u0_end = chosen[0]["user_end_sample"] / SAMPLE_RATE - w_start_s + actual_lead
                            _save_clip(
                                target_list,
                                f"emilia_{split}",
                                f"{fam_tag}_{split}_p{p_done:04d}",
                                pcm_out,
                                slice_name=fam_tag,
                                sub_slice=f"turns_{len(evs)}",
                                source=f"emilia/{fam_tag}",
                                source_group="emilia_duplex",
                                group_id=f"emilia:{sid}",
                                events=evs,
                                window_min_t=max(0.2, u0_end - 0.1),
                                window_max_t=evs[0]["t"] + 2.0,
                                user_transcript=" | ".join(str(ct["user_text"]).strip() for ct in chosen),
                            )
                            p_done += 1
                            emilia_counts[f"{fam_tag}_{split}_pos"] += 1
                            continue  # keep each session strictly in either pos or neg

                # Build matched EmiliaDuplex NEGATIVE from the SAME source/speakers (overlays or incomplete speech-then-silence!)
                if n_done < neg_target:
                    neg_seg = None
                    neg_sub = "emilia_incomplete_then_silence"
                    bg_ov = [o for o in overlays if o.get("kind") == "background_speech" and (o["end_sample"] - o["start_sample"]) >= 16000]
                    if bg_ov:
                        ov = rng.choice(bg_ov)
                        s0 = max(0, int(ov["start_sample"]) - 3200)
                        s1 = min(len(user_mono), int(ov["end_sample"]) + 3200)
                        neg_seg = user_mono[s0:s1]
                        neg_sub = "emilia_bg_speech_only"
                    else:
                        # Take first 45-60% of a long non-question turn + 5-12s silence (same voice!)
                        long_t = [t for t in clean_turns if (t["user_end_sample"] - t["user_start_sample"]) >= 5 * SAMPLE_RATE]
                        if long_t:
                            lt = rng.choice(long_t)
                            s0 = int(lt["user_start_sample"])
                            s1 = s0 + int((int(lt["user_end_sample"]) - s0) * rng.uniform(0.35, 0.55))
                            neg_seg = user_mono[s0:s1]
                    if neg_seg is not None and len(neg_seg) >= SAMPLE_RATE:
                        lead_s = rng.uniform(0.4, 6.0)
                        trail_s = rng.uniform(5.0, 12.0)
                        pcm_out, _ = _pad_with_room_tone(neg_seg, rng, tone_pool, lead_s=lead_s, trail_s=trail_s)
                        if len(pcm_out) / SAMPLE_RATE > 29.0:
                            pcm_out = pcm_out[: int(29.0 * SAMPLE_RATE)]
                        _save_clip(
                            target_list,
                            f"emilia_{split}",
                            f"{fam_tag}_{split}_n{n_done:04d}",
                            pcm_out,
                            slice_name="restraint_emilia",
                            sub_slice=neg_sub,
                            source=f"emilia/{fam_tag}",
                            source_group="emilia_duplex",
                            group_id=f"emilia:{sid}",
                            events=[],
                        )
                        n_done += 1
                        emilia_counts[f"{fam_tag}_{split}_neg"] += 1

    # --- 2B: EmiliaDuplex Native Multi-Tool (frontend_tool_use) + Delegation ---
    print("  Building native multi-tool & delegation clips from EmiliaDuplex tool_use_100mb...", flush=True)
    tu_sft_shards = _pick_shards("tool_use_100mb/data/", 0, 16)
    tu_rl_shards = _pick_shards("tool_use_100mb/data/", 20, 6)
    tu_eval_shards = _pick_shards("tool_use_100mb/held_out/", 0, 2)

    # First pass: collect a pool of unrelated tool declarations for randomized distractors
    distractor_pool: dict[str, str] = {}
    tool_rows_cache: dict[str, list[dict[str, Any]]] = {"sft": [], "rl": [], "eval": []}
    for split, shards, cap in [("sft", tu_sft_shards, 650), ("rl", tu_rl_shards, 140), ("eval", tu_eval_shards, 35)]:
        for spath in shards:
            if len(tool_rows_cache[split]) >= cap:
                break
            local = hf_hub_download("AmphionLive/EmiliaDuplex", spath, repo_type="dataset", token=tok)
            tbl = pq.read_table(local, columns=["session_id", "source_family", "language", "timing_status", "audio", "turns", "events"])
            for i in range(tbl.num_rows):
                if len(tool_rows_cache[split]) >= cap:
                    break
                if tbl["language"][i].as_py() != "en" or tbl["timing_status"][i].as_py() != "training_aligned":
                    continue
                fam = str(tbl["source_family"][i].as_py())
                if fam not in ("frontend_tool_use", "delegation_dialogue", "delegation_pauses"):
                    continue
                audio_struct = tbl["audio"][i].as_py()
                if not isinstance(audio_struct, dict) or not audio_struct.get("bytes"):
                    continue
                evs = tbl["events"][i].as_py() or []
                turns = tbl["turns"][i].as_py() or []
                if not turns:
                    continue
                tool_evs = [e for e in evs if e.get("tool_name")]
                if any(str(e.get("tool_name")).lower() in FDB_V3_FORBIDDEN_TOOLS for e in tool_evs):
                    continue
                # Register schemas for distractors
                if fam == "frontend_tool_use" and tool_evs:
                    te = tool_evs[0]
                    tname = re.sub(r"[^A-Za-z0-9_]", "_", str(te["tool_name"]))
                    try:
                        args_d = json.loads(te.get("tool_arguments_json") or "{}")
                        if isinstance(args_d, dict) and tname and tname not in distractor_pool:
                            d, pr, rq = _infer_tool_spec_from_call(tname, args_d)
                            distractor_pool[tname] = format_gemma_tool_declaration(tname, d, pr, rq)
                    except Exception:
                        pass
                tool_rows_cache[split].append(
                    {
                        "sid": str(tbl["session_id"][i].as_py()),
                        "fam": fam,
                        "bytes": audio_struct["bytes"],
                        "turns": turns,
                        "events": evs,
                    }
                )

    distractor_names = sorted(distractor_pool.keys())
    print(f"  Collected {len(distractor_names)} unique non-FDB-v3 native tool schemas from EmiliaDuplex", flush=True)

    for split in ("sft", "rl", "eval"):
        target_list = sft_rows if split == "sft" else (rl_rows if split == "rl" else eval_emilia_rows)
        tone_pool = train_room_tones if split == "sft" else (rl_room_tones if split == "rl" else eval_room_tones)
        idx_t = 0
        for item in tool_rows_cache[split]:
            wav, sr = sf.read(io.BytesIO(item["bytes"]), dtype="float32")
            if sr != SAMPLE_RATE:
                continue
            user_mono = wav[:, 0] if wav.ndim == 2 else wav
            turns = item["turns"]
            evs = item["events"]
            fam = item["fam"]
            sid = item["sid"]

            if fam == "frontend_tool_use":
                tool_calls = [e for e in evs if e.get("tool_name")]
                tool_results = [e for e in evs if e.get("kind") == "tool_result" and e.get("text")]
                t0_turn = turns[0]
                u_end_s = int(t0_turn["user_end_sample"]) / SAMPLE_RATE
                u_start_s = max(0.0, int(t0_turn["user_start_sample"]) / SAMPLE_RATE - 0.2)
                if u_end_s - u_start_s < 0.8 or u_end_s - u_start_s > 18.0:
                    continue

                if tool_calls and len(turns) >= 2 and _is_clean_spoken_text(str(turns[1].get("assistant_text") or "")):
                    te = tool_calls[0]
                    tname = re.sub(r"[^A-Za-z0-9_]", "_", str(te["tool_name"]))
                    try:
                        args_d = json.loads(te.get("tool_arguments_json") or "{}")
                        if not isinstance(args_d, dict):
                            continue
                    except Exception:
                        continue
                    d, pr, rq = _infer_tool_spec_from_call(tname, args_d)
                    target_decl = format_gemma_tool_declaration(tname, d, pr, rq)
                    others = [n for n in distractor_names if n != tname]
                    k_dist = min(len(others), rng.randint(2, 4))
                    decls = [target_decl] + [distractor_pool[n] for n in rng.sample(others, k_dist)]
                    rng.shuffle(decls)

                    # Crop user speech + brief pause for tool roundtrip + trailing silence
                    w_end_s = min(len(user_mono) / SAMPLE_RATE, u_end_s + 2.4)
                    seg = user_mono[int(u_start_s * SAMPLE_RATE) : int(w_end_s * SAMPLE_RATE)]
                    lead_s = rng.uniform(0.0, 4.0)
                    trail_s = rng.uniform(2.5, 7.0)
                    pcm_out, actual_lead = _pad_with_room_tone(seg, rng, tone_pool, lead_s=lead_s, trail_s=trail_s)
                    dur_out = len(pcm_out) / SAMPLE_RATE

                    call_t = (u_end_s - u_start_s) + actual_lead + 0.4
                    bg_t = call_t + 0.6
                    say_t = bg_t + 0.4
                    if say_t >= dur_out - 0.4:
                        continue
                    res_text = str(tool_results[0]["text"])[:220] if tool_results else '{"status":"ok"}'
                    try:
                        res_obj = json.loads(res_text)
                        bg_str = format_gemma_tool_response(tname, res_obj if isinstance(res_obj, dict) else res_text)
                    except Exception:
                        bg_str = format_gemma_tool_response(tname, res_text)
                    final_ans = " ".join(str(turns[1]["assistant_text"]).split())
                    ev_list = _align_distinct_events(
                        [
                            {"t": call_t, "action": format_gemma_tool_call(tname, args_d)},
                            {"t": say_t, "action": f"<say> {final_ans}"},
                        ],
                        dur_out - 0.4,
                    )
                    if len(ev_list) != 2:
                        continue
                    _save_clip(
                        target_list,
                        f"tool_{split}",
                        f"emilia_tool_{split}_{idx_t:04d}",
                        pcm_out,
                        slice_name="native_tool_use",
                        sub_slice="emilia_frontend_tool",
                        source="emilia/frontend_tool_use",
                        source_group="emilia_duplex",
                        group_id=f"emilia:{sid}",
                        events=ev_list,
                        bg_injections=[{"t": round(bg_t, 4), "text": bg_str}],
                        tool_declarations=decls,
                        window_min_t=max(0.2, (u_end_s - u_start_s) + actual_lead - 0.1),
                        window_max_t=ev_list[0]["t"] + 1.8,
                        user_transcript=str(t0_turn.get("user_text") or ""),
                    )
                    idx_t += 1
                    emilia_counts[f"tool_{split}"] += 1
                elif not tool_calls and _is_clean_spoken_text(str(t0_turn.get("assistant_text") or "")):
                    # Tool refusal / direct spoken answer with declared distractors -> teaches NOT over-calling tools!
                    k_dist = min(len(distractor_names), rng.randint(2, 4))
                    decls = [distractor_pool[n] for n in rng.sample(distractor_names, k_dist)]
                    w_end_s = min(len(user_mono) / SAMPLE_RATE, u_end_s + 0.8)
                    seg = user_mono[int(u_start_s * SAMPLE_RATE) : int(w_end_s * SAMPLE_RATE)]
                    lead_s = rng.uniform(0.0, 4.0)
                    trail_s = rng.uniform(2.5, 7.0)
                    pcm_out, actual_lead = _pad_with_room_tone(seg, rng, tone_pool, lead_s=lead_s, trail_s=trail_s)
                    dur_out = len(pcm_out) / SAMPLE_RATE
                    say_t = (u_end_s - u_start_s) + actual_lead + 0.4
                    ev_list = _align_distinct_events(
                        [{"t": say_t, "action": f"<say> {' '.join(str(t0_turn['assistant_text']).split())}"}],
                        dur_out - 0.4,
                    )
                    if ev_list:
                        _save_clip(
                            target_list,
                            f"tool_{split}",
                            f"emilia_toolrefuse_{split}_{idx_t:04d}",
                            pcm_out,
                            slice_name="native_tool_use",
                            sub_slice="emilia_no_tool_needed",
                            source="emilia/frontend_tool_use",
                            source_group="emilia_duplex",
                            group_id=f"emilia:{sid}",
                            events=ev_list,
                            tool_declarations=decls,
                            window_min_t=max(0.2, (u_end_s - u_start_s) + actual_lead - 0.1),
                            window_max_t=ev_list[0]["t"] + 1.8,
                            user_transcript=str(t0_turn.get("user_text") or ""),
                        )
                        idx_t += 1
                        emilia_counts[f"toolrefuse_{split}"] += 1
            else:
                # delegation_dialogue / delegation_pauses -> multi-turn delegation / cancellation with default call:delegate
                spoken_turns = [
                    t for t in turns
                    if str(t.get("user_text") or "").strip()
                    and _is_clean_spoken_text(str(t.get("assistant_text") or ""), min_len=4, max_len=220)
                    and (int(t["user_end_sample"]) - int(t["user_start_sample"])) >= 6400
                ]
                if not spoken_turns:
                    continue
                chosen = spoken_turns[:2]
                u0 = chosen[0]
                u_last = chosen[-1]
                w_start_s = max(0.0, int(u0["user_start_sample"]) / SAMPLE_RATE - 0.2)
                w_end_s = min(len(user_mono) / SAMPLE_RATE, int(u_last["user_end_sample"]) / SAMPLE_RATE + 1.0)
                if w_end_s - w_start_s > 20.0:
                    chosen = [u0]
                    w_end_s = min(len(user_mono) / SAMPLE_RATE, int(u0["user_end_sample"]) / SAMPLE_RATE + 1.0)
                if w_end_s - w_start_s < 0.8 or w_end_s - w_start_s > 20.0:
                    continue
                seg = user_mono[int(w_start_s * SAMPLE_RATE) : int(w_end_s * SAMPLE_RATE)]
                lead_s = rng.uniform(0.0, 5.0)
                trail_s = rng.uniform(2.5, 8.0)
                pcm_out, actual_lead = _pad_with_room_tone(seg, rng, tone_pool, lead_s=lead_s, trail_s=trail_s)
                dur_out = len(pcm_out) / SAMPLE_RATE
                raw_evs = []
                for ct in chosen:
                    u_txt = str(ct["user_text"]).strip()
                    a_txt = " ".join(str(ct["assistant_text"]).split())
                    ev_t = (int(ct["user_end_sample"]) / SAMPLE_RATE - w_start_s) + actual_lead + 0.4
                    if any(w in u_txt.lower() for w in ("never mind", "skip it", "cancel", "forget the", "drop that")):
                        raw_evs.append({"t": ev_t, "action": format_gemma_tool_call("delegate", {"query": "cancel current request"})})
                        raw_evs.append({"t": ev_t + 0.4, "action": f"<say> {a_txt}"})
                    else:
                        raw_evs.append({"t": ev_t, "action": f"<say> {a_txt}"})
                ev_list = _align_distinct_events(raw_evs, dur_out - 0.4)
                if ev_list:
                    _save_clip(
                        target_list,
                        f"del_{split}",
                        f"emilia_del_{split}_{idx_t:04d}",
                        pcm_out,
                        slice_name="emilia_delegation",
                        sub_slice=fam,
                        source=f"emilia/{fam}",
                        source_group="emilia_duplex",
                        group_id=f"emilia:{sid}",
                        events=ev_list,
                        window_min_t=max(0.2, (int(u0["user_end_sample"]) / SAMPLE_RATE - w_start_s) + actual_lead - 0.1),
                        window_max_t=ev_list[0]["t"] + 1.8,
                        user_transcript=" | ".join(str(ct["user_text"]).strip() for ct in chosen),
                    )
                    idx_t += 1
                    emilia_counts[f"del_{split}"] += 1

    print(f"  EmiliaDuplex done in {time.monotonic()-t0:.1f}s: {dict(emilia_counts)}", flush=True)

    # =========================================================================
    # STEP 3: REAL HUMAN AMI + LIBRISPEECH + OPEN-YAP (CC-BY-4.0)
    # Meeting/Speaker-disjoint split BEFORE cropping:
    #   Positives: Simultaneous Live Translation (EN->ES/RU/FR) + Direct Real-Human Questions
    #   Negatives: Non-interrogative chatter + speech-then-silence (6s-30s) + real room tone
    # =========================================================================
    print("\n[3/5] Processing AMI, LibriSpeech, Open-Yap (meeting/speaker-disjoint)...", flush=True)
    # Collect candidate segments per split
    live_trans_candidates: dict[str, list[dict[str, Any]]] = {"sft": [], "rl": [], "eval": []}
    real_qa_candidates: dict[str, list[dict[str, Any]]] = {"sft": [], "rl": []}
    real_neg_counts = Counter()

    def _split_from_key(k: str) -> str:
        b = _stable_bucket(k, 10)
        return "sft" if b <= 6 else ("rl" if b <= 8 else "eval")

    def _decode_hf_audio(audio_d: Any) -> tuple[np.ndarray, int] | None:
        if not isinstance(audio_d, dict):
            return None
        if audio_d.get("bytes"):
            w, s = sf.read(io.BytesIO(audio_d["bytes"]), dtype="float32")
        elif audio_d.get("path") and Path(str(audio_d["path"])).is_file():
            w, s = sf.read(str(audio_d["path"]), dtype="float32")
        elif audio_d.get("array") is not None:
            w, s = np.asarray(audio_d["array"], dtype=np.float32), int(audio_d.get("sampling_rate", SAMPLE_RATE))
        else:
            return None
        if w.ndim == 2:
            w = w[:, 0]
        return w.astype(np.float32), int(s)

    # 3A: LibriSpeech ("train.100" for SFT/RL, "test" for Eval under config "clean")
    for ls_split, forced_split, max_rows in [("train.100", None, 4000), ("test", "eval", 400)]:
        ds_ls = load_dataset("openslr/librispeech_asr", "clean", split=ls_split, streaming=True).cast_column("audio", Audio(decode=False))
        for idx_ls, row in enumerate(ds_ls):
            if idx_ls >= max_rows:
                break
            spk = str(row["speaker_id"])
            sp = forced_split or ("sft" if _stable_bucket(f"ls:{spk}", 10) <= 6 else "rl")
            dec = _decode_hf_audio(row.get("audio"))
            if dec is None:
                continue
            arr, sr = dec
            if sr != SAMPLE_RATE or len(arr) < 3 * SAMPLE_RATE or len(arr) > 20 * SAMPLE_RATE:
                continue
            txt = " ".join(str(row["text"]).strip().split())
            if not txt:
                continue
            dur_s = len(arr) / SAMPLE_RATE
            gid = f"librispeech:{spk}"

            # Route eligible multi-clause clips to Simultaneous Live Translation across SFT, RL, AND Eval!
            need_lt = (sp == "sft" and len(live_trans_candidates["sft"]) < 360) or (
                sp == "rl" and len(live_trans_candidates["rl"]) < 55
            ) or (sp == "eval" and len(live_trans_candidates["eval"]) < 10)
            min_dur_lt = 5.0 if sp == "eval" else 6.5
            min_words_lt = 10 if sp == "eval" else 13
            if need_lt and dur_s >= min_dur_lt and len(txt.split()) >= min_words_lt:
                live_trans_candidates[sp].append({"pcm": arr, "text": txt, "gid": gid, "src": "librispeech"})
                continue

            # Negative: non-interrogative prose, 50% followed by 5-12s silence!
            neg_cap = 550 if sp == "sft" else (85 if sp == "rl" else 10)
            if real_neg_counts[f"ls_{sp}"] < neg_cap and "?" not in txt and not INTERROGATIVE_START_RE.match(txt):
                tone_pool = train_room_tones if sp == "sft" else (rl_room_tones if sp == "rl" else eval_room_tones)
                lead_s = rng.uniform(0.4, 6.0)
                trail_s = rng.uniform(5.0, 12.0) if rng.random() < 0.6 else rng.uniform(0.5, 4.0)
                pcm_out, _ = _pad_with_room_tone(arr, rng, tone_pool, lead_s=lead_s, trail_s=trail_s)
                if len(pcm_out) / SAMPLE_RATE > 29.5:
                    pcm_out = pcm_out[: int(29.5 * SAMPLE_RATE)]
                tlist = sft_rows if sp == "sft" else (rl_rows if sp == "rl" else eval_open_mic_rows)
                _save_clip(
                    tlist,
                    f"ls_{sp}",
                    f"ls_neg_{sp}_{real_neg_counts[f'ls_{sp}']:04d}",
                    pcm_out,
                    slice_name="restraint_real_human",
                    sub_slice="librispeech_speech_then_silence" if trail_s >= 5.0 else "librispeech_chatter",
                    source="librispeech",
                    source_group="librispeech_ami_openyap",
                    group_id=gid,
                    events=[],
                    user_transcript=txt,
                )
                real_neg_counts[f"ls_{sp}"] += 1

    # 3B: Open-Yap (casual real human monologues -> BOTH direct QA positives & chatter negatives!)
    try:
        ds_oy = load_dataset("TheAgenticDataCompany/open-yap-1k", split="Sample", streaming=True).cast_column("audio", Audio(decode=False))
        for idx_oy, row in enumerate(ds_oy):
            if idx_oy >= 900:
                break
            uid = str(row.get("id", row.get("audio_id", idx_oy)))
            sp = _split_from_key(f"oy:{uid}")
            dec = _decode_hf_audio(row.get("audio"))
            if dec is None:
                continue
            arr, sr = dec
            if sr != SAMPLE_RATE:
                from scipy.signal import resample

                arr = resample(arr, int(round(len(arr) * SAMPLE_RATE / sr))).astype(np.float32)
            dur_s = len(arr) / SAMPLE_RATE
            if dur_s < 2.5:
                continue
            if dur_s > 22.0:
                arr = arr[: int(18.0 * SAMPLE_RATE)]
            txt = " ".join(str(row.get("text") or row.get("transcript") or row.get("transcription") or "").strip().split())
            gid = f"openyap:{uid}"

            # Direct real-human question under DEFAULT prompt -> destroys AMI/Open-Yap=negative shortcut!
            if sp in ("sft", "rl") and txt.endswith("?") and len(txt.split()) >= 5 and len(txt) <= 180:
                cap_q = 120 if sp == "sft" else 25
                if len(real_qa_candidates[sp]) < cap_q:
                    real_qa_candidates[sp].append({"pcm": arr, "text": txt, "gid": gid, "src": "openyap"})
                    continue

            neg_cap = 350 if sp == "sft" else (60 if sp == "rl" else 10)
            if real_neg_counts[f"oy_{sp}"] < neg_cap and "?" not in txt and not INTERROGATIVE_START_RE.match(txt):
                tone_pool = train_room_tones if sp == "sft" else (rl_room_tones if sp == "rl" else eval_room_tones)
                lead_s = rng.uniform(0.4, 6.0)
                trail_s = rng.uniform(5.0, 12.0) if rng.random() < 0.6 else rng.uniform(0.5, 4.0)
                pcm_out, _ = _pad_with_room_tone(arr, rng, tone_pool, lead_s=lead_s, trail_s=trail_s)
                if len(pcm_out) / SAMPLE_RATE > 29.5:
                    pcm_out = pcm_out[: int(29.5 * SAMPLE_RATE)]
                tlist = sft_rows if sp == "sft" else (rl_rows if sp == "rl" else eval_open_mic_rows)
                _save_clip(
                    tlist,
                    f"oy_{sp}",
                    f"oy_neg_{sp}_{real_neg_counts[f'oy_{sp}']:04d}",
                    pcm_out,
                    slice_name="restraint_real_human",
                    sub_slice="openyap_speech_then_silence" if trail_s >= 5.0 else "openyap_chatter",
                    source="openyap",
                    source_group="librispeech_ami_openyap",
                    group_id=gid,
                    events=[],
                    user_transcript=txt,
                )
                real_neg_counts[f"oy_{sp}"] += 1
    except Exception as exc:
        print(f"  [warn] Open-Yap skipped after partial/error: {exc}", flush=True)

    # 3C: AMI Meeting Corpus (real multi-speaker room audio, split strictly by meeting_id!)
    ds_ami = load_dataset("edinburghcstr/ami", "ihm", split="train", streaming=True).cast_column("audio", Audio(decode=False))
    ami_buffers: dict[tuple[str, str], list[tuple[np.ndarray, str]]] = defaultdict(list)
    for idx_a, row in enumerate(ds_ami):
        if idx_a >= 3500:
            break
        mid = str(row.get("meeting_id", "unknown"))
        sp = _split_from_key(f"ami:{mid}")
        dec = _decode_hf_audio(row.get("audio"))
        if dec is None:
            continue
        arr, sr = dec
        if sr != SAMPLE_RATE or len(arr) < 8000:
            continue
        txt = " ".join(str(row.get("text", "")).strip().split())
        if not txt:
            continue
        # Also route clean AMI standalone questions (AMI transcripts lack '?' so match leading interrogative!)
        is_q = txt.endswith("?") or bool(INTERROGATIVE_START_RE.match(txt))
        if sp in ("sft", "rl") and is_q and 5 <= len(txt.split()) <= 24 and len(arr) >= 2 * SAMPLE_RATE:
            cap_q = 150 if sp == "sft" else 30
            if len(real_qa_candidates[sp]) < cap_q:
                real_qa_candidates[sp].append({"pcm": arr, "text": txt + ("?" if not txt.endswith("?") else ""), "gid": f"ami:{mid}", "src": f"ami/{mid}"})
                continue
        if is_q or "?" in txt:
            continue
        ami_buffers[(sp, mid)].append((arr, txt))

    for (sp, mid), segs in sorted(ami_buffers.items()):
        neg_cap = 400 if sp == "sft" else (70 if sp == "rl" else 10)
        tone_pool = train_room_tones if sp == "sft" else (rl_room_tones if sp == "rl" else eval_room_tones)
        tlist = sft_rows if sp == "sft" else (rl_rows if sp == "rl" else eval_open_mic_rows)
        # Concatenate 2-4 segments from the SAME meeting into 10-28s real meeting side-talk!
        cur_chunks: list[np.ndarray] = []
        cur_txts: list[str] = []
        cur_s = 0.0
        for arr, txt in segs:
            if real_neg_counts[f"ami_{sp}"] >= neg_cap:
                break
            cur_chunks.append(arr)
            cur_txts.append(txt)
            cur_s += len(arr) / SAMPLE_RATE
            if cur_s >= rng.uniform(10.0, 18.0):
                body = np.concatenate(cur_chunks)
                lead_s = rng.uniform(0.4, 4.0)
                trail_s = rng.uniform(5.0, 10.0) if rng.random() < 0.55 else rng.uniform(0.5, 3.0)
                pcm_out, _ = _pad_with_room_tone(body, rng, tone_pool, lead_s=lead_s, trail_s=trail_s)
                if len(pcm_out) / SAMPLE_RATE > 29.5:
                    pcm_out = pcm_out[: int(29.5 * SAMPLE_RATE)]
                _save_clip(
                    tlist,
                    f"ami_{sp}",
                    f"ami_neg_{sp}_{real_neg_counts[f'ami_{sp}']:04d}",
                    pcm_out,
                    slice_name="restraint_real_human",
                    sub_slice="ami_meeting_speech_then_silence" if trail_s >= 5.0 else "ami_meeting_chatter",
                    source=f"ami/{mid}",
                    source_group="librispeech_ami_openyap",
                    group_id=f"ami:{mid}",
                    events=[],
                    user_transcript=" ".join(cur_txts)[:250],
                )
                real_neg_counts[f"ami_{sp}"] += 1
                cur_chunks, cur_txts, cur_s = [], [], 0.0

    # Free Whisper before loading Gemma 4 12B for clean local translation + real-QA answering
    # First run word-timestamp Whisper alignment on live_trans_candidates!
    print(f"  Running Whisper word timestamps on {sum(len(v) for v in live_trans_candidates.values())} live-translation clips...", flush=True)
    for _sp, items in live_trans_candidates.items():
        if not items:
            continue
        batch_in = [{"raw": it["pcm"], "sampling_rate": SAMPLE_RATE} for it in items]
        outs = asr(batch_in, return_timestamps="word", generate_kwargs={"language": "en", "task": "transcribe"})
        for it, res in zip(items, outs, strict=True):
            chunks = res.get("chunks") or []
            # Group words into 2-4 natural clauses (split at punctuation or every ~6-9 words)
            clauses: list[tuple[float, str]] = []
            buf: list[str] = []
            last_end = 0.0
            for ch in chunks:
                w = str(ch.get("text", "")).strip()
                ts = ch.get("timestamp")
                if not w or not ts or ts[1] is None:
                    continue
                buf.append(w)
                last_end = float(ts[1])
                if (w[-1] in ".?!,;:" and len(buf) >= 4) or len(buf) >= 8:
                    clauses.append((last_end, " ".join(buf)))
                    buf = []
            if buf:
                if clauses and len(buf) <= 3:
                    prev_t, prev_txt = clauses[-1]
                    clauses[-1] = (last_end, prev_txt + " " + " ".join(buf))
                else:
                    clauses.append((last_end, " ".join(buf)))
            it["clauses"] = clauses[:4]

    del asr
    torch.cuda.empty_cache()

    # =========================================================================
    # STEP 4: LOCAL GEMMA 4 12B FOR LIVE TRANSLATION (ES/RU/FR) & REAL-HUMAN QA ANSWERS
    # (Zero OpenAI API calls, strictly using base google/gemma-4-12B-it!)
    # =========================================================================
    print("\n[4/5] Loading local Gemma-4 12B for live-translation clauses & real-human QA answers...", flush=True)
    proc_g = AutoProcessor.from_pretrained(MODEL_ID, revision=GEMMA4_REVISION)
    model_g = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID,
        revision=GEMMA4_REVISION,
        dtype=torch.bfloat16,
        device_map="cuda:0",
        attn_implementation="sdpa",
    )
    model_g.eval()
    tok_g = proc_g.tokenizer
    tok_g.padding_side = "left"

    def _gemma_batch_generate(prompts: list[str], gemma_model: Any, max_new: int = 48) -> list[str]:
        results: list[str] = []
        bs = 24
        for start in range(0, len(prompts), bs):
            batch_p = prompts[start : start + bs]
            texts = [
                proc_g.apply_chat_template(
                    [{"role": "user", "content": p}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                for p in batch_p
            ]
            enc = tok_g(texts, return_tensors="pt", padding=True, truncation=True, max_length=512).to("cuda:0")
            with torch.inference_mode():
                out = gemma_model.generate(**enc, max_new_tokens=max_new, do_sample=False)
            for row_i in range(len(batch_p)):
                gen = out[row_i, enc["input_ids"].shape[1] :]
                raw = tok_g.decode(gen, skip_special_tokens=True)
                # Strip any thinking blocks if present
                raw = re.sub(r"<\|thought\|>.*?<\|thought\|>", "", raw, flags=re.S).strip()
                raw = " ".join(raw.splitlines()[0].split()) if raw else ""
                results.append(raw)
        return results

    # Translate all clauses in one batched pass
    langs = ("Spanish", "Russian", "French")
    trans_jobs: list[tuple[str, int, int, str, float]] = []
    trans_prompts: list[str] = []
    for _sp, items in live_trans_candidates.items():
        for i_idx, it in enumerate(items):
            lang = langs[(i_idx + (0 if sp == "sft" else 1)) % len(langs)]
            it["lang"] = lang
            for c_idx, (c_end, c_txt) in enumerate(it.get("clauses") or []):
                trans_jobs.append((sp, i_idx, c_idx, lang, c_end))
                trans_prompts.append(
                    f"Translate this spoken English phrase into natural, concise {lang}. Output ONLY the {lang} translation, nothing else:\n{c_txt}"
                )

    trans_outs = _gemma_batch_generate(trans_prompts, model_g, max_new=40)
    translated_map: dict[tuple[str, int], list[tuple[float, str]]] = defaultdict(list)
    for (sp, i_idx, _c_idx, _lang, c_end), tr in zip(trans_jobs, trans_outs, strict=True):
        if tr and len(tr) <= 180:
            translated_map[(sp, i_idx)].append((c_end, tr))

    lt_counts = Counter()
    for _sp, items in live_trans_candidates.items():
        tlist = sft_rows if sp == "sft" else (rl_rows if sp == "rl" else eval_open_mic_rows)
        tone_pool = train_room_tones if sp == "sft" else (rl_room_tones if sp == "rl" else eval_room_tones)
        for i_idx, it in enumerate(items):
            pairs = translated_map.get((sp, i_idx), [])
            if len(pairs) < 2:
                continue
            lead_s = rng.uniform(0.2, 4.0)
            trail_s = rng.uniform(2.5, 7.0)
            pcm_out, actual_lead = _pad_with_room_tone(it["pcm"], rng, tone_pool, lead_s=lead_s, trail_s=trail_s)
            dur_out = len(pcm_out) / SAMPLE_RATE
            if dur_out > 29.0:
                pcm_out = pcm_out[: int(29.0 * SAMPLE_RATE)]
                dur_out = 29.0
            raw_evs = [{"t": c_end + actual_lead + 0.4, "action": f"<say> {tr}"} for c_end, tr in pairs]
            evs = _align_distinct_events(raw_evs, dur_out - 0.4)
            if len(evs) < 2:
                continue
            _save_clip(
                tlist,
                f"trans_{sp}",
                f"livetrans_{sp}_{lt_counts[sp]:04d}",
                pcm_out,
                slice_name="live_translation",
                sub_slice=f"en_to_{it['lang'].lower()}",
                source=f"{it['src']}/live_translation",
                source_group="librispeech_ami_openyap",
                group_id=it["gid"],
                events=evs,
                system_prompt=TRANSLATE_SYSTEM_TEMPLATE.format(lang=it["lang"]),
                prompt_mode="translate",
                tool_declarations=[],
                window_min_t=max(0.2, pairs[0][0] + actual_lead - 0.1),
                window_max_t=evs[0]["t"] + 1.8,
                user_transcript=it["text"],
            )
            lt_counts[sp] += 1

    # Answer real-human Open-Yap direct questions under DEFAULT prompt!
    qa_prompts = []
    qa_jobs = []
    for sp, items in real_qa_candidates.items():
        for i_idx, it in enumerate(items):
            qa_jobs.append((sp, i_idx))
            qa_prompts.append(
                f"Answer this spoken user question concisely in 1-2 natural spoken sentences (no markdown):\n{it['text']}"
            )
    qa_outs = _gemma_batch_generate(qa_prompts, model_g, max_new=60)
    rqa_counts = Counter()
    for (sp, i_idx), ans in zip(qa_jobs, qa_outs, strict=True):
        if not _is_clean_spoken_text(ans, min_len=6, max_len=240):
            continue
        it = real_qa_candidates[sp][i_idx]
        tlist = sft_rows if sp == "sft" else rl_rows
        tone_pool = train_room_tones if sp == "sft" else rl_room_tones
        lead_s = rng.uniform(0.2, 6.0)
        trail_s = rng.uniform(2.5, 9.0)
        pcm_out, actual_lead = _pad_with_room_tone(it["pcm"], rng, tone_pool, lead_s=lead_s, trail_s=trail_s)
        dur_out = len(pcm_out) / SAMPLE_RATE
        if dur_out > 29.0:
            pcm_out = pcm_out[: int(29.0 * SAMPLE_RATE)]
            dur_out = 29.0
        u_end = len(it["pcm"]) / SAMPLE_RATE + actual_lead
        evs = _align_distinct_events([{"t": u_end + 0.4, "action": f"<say> {ans}"}], dur_out - 0.4)
        if not evs:
            continue
        _save_clip(
            tlist,
            f"rqa_{sp}",
            f"real_qa_{sp}_{rqa_counts[sp]:04d}",
            pcm_out,
            slice_name="real_human_qa",
            sub_slice="openyap_question",
            source="openyap/qa",
            source_group="librispeech_ami_openyap",
            group_id=it["gid"],
            events=evs,
            window_min_t=max(0.2, u_end - 0.1),
            window_max_t=evs[0]["t"] + 1.8,
            user_transcript=it["text"],
        )
        rqa_counts[sp] += 1

    del model_g
    torch.cuda.empty_cache()
    print(f"  Live translation built: {dict(lt_counts)}; real-human QA built: {dict(rqa_counts)}; real negs: {dict(real_neg_counts)}", flush=True)

    # =========================================================================
    # STEP 5: PURE SILENCE, AMBIENT ROOM NOISE, & OPEN-MIC STRESS SUITE (5s-30s + 120s eval!)
    # =========================================================================
    print("\n[5/5] Building pure silence, room-noise, and 28-min Open-Mic Stress Suite...", flush=True)
    sil_plan = [
        ("sft", 650, [6, 10, 14, 18, 22, 26, 30]),
        ("rl", 150, [10, 15, 20, 25, 30]),
    ]
    for sp, total_n, dur_choices in sil_plan:
        tlist = sft_rows if sp == "sft" else rl_rows
        tone_pool = train_room_tones if sp == "sft" else rl_room_tones
        for idx_s in range(total_n):
            dur_s = float(dur_choices[idx_s % len(dur_choices)])
            n_samp = int(dur_s * SAMPLE_RATE)
            r_kind = idx_s % 5
            if r_kind == 0:
                pcm = _synth_ambient_noise(rng, n_samp, "digital_zero")
                sub = "pure_digital_silence"
            elif r_kind == 1 and tone_pool:
                src = tone_pool[idx_s % len(tone_pool)]
                reps = math.ceil(n_samp / len(src))
                pcm = np.tile(src, reps)[:n_samp].astype(np.float32)
                sub = "real_room_tone"
            else:
                kind = ["pink", "brown", "hum_fan", "white"][idx_s % 4]
                pcm = _synth_ambient_noise(rng, n_samp, kind)
                sub = f"ambient_{kind}"
            # Put 15% of silence/noise clips under Live Translation prompt so translation mode also holds silence!
            use_tr = (idx_s % 7 == 0)
            lang = langs[idx_s % len(langs)]
            _save_clip(
                tlist,
                f"sil_{sp}",
                f"silence_{sp}_{idx_s:04d}",
                pcm,
                slice_name="silence_ambient",
                sub_slice=sub,
                source=f"silence/{sub}",
                source_group="silence_ambient",
                group_id=f"sil_{sp}:{idx_s}",
                events=[],
                system_prompt=TRANSLATE_SYSTEM_TEMPLATE.format(lang=lang) if use_tr else DEFAULT_SYSTEM_PROMPT,
                prompt_mode="translate" if use_tr else "default",
                tool_declarations=[] if use_tr else None,
            )

    # Open-Mic Stress Suite (eval_open_mic):
    #   10 x 30s pure digital silence (5 min)
    #   10 x 30s unseen room noise / held-out Amanda_Heather room tone (5 min)
    #   2 x 120s continuous streams (4 min! tests PAST 40s context window!)
    #   15 x leading silence (6-12s) + held-out Amanda_Heather / EmiliaDuplex question + 10s trailing silence!
    for i in range(10):
        pcm = np.zeros(30 * SAMPLE_RATE, dtype=np.float32)
        _save_clip(
            eval_open_mic_rows, "open_mic", f"om_pure_sil_30s_{i:02d}", pcm,
            slice_name="open_mic_silence", sub_slice="pure_silence_30s",
            source="open_mic/silence", source_group="silence_ambient", group_id=f"om_sil:{i}", events=[],
        )
    for i in range(10):
        if i < 5 and eval_room_tones:
            src = eval_room_tones[i % len(eval_room_tones)]
            pcm = np.tile(src, math.ceil(30 * SAMPLE_RATE / len(src)))[: 30 * SAMPLE_RATE].astype(np.float32)
            sub = "heldout_room_tone_30s"
        else:
            pcm = _synth_ambient_noise(rng, 30 * SAMPLE_RATE, ["pink", "brown", "hum_fan", "white"][i % 4])
            sub = "unseen_ambient_30s"
        _save_clip(
            eval_open_mic_rows, "open_mic", f"om_room_noise_30s_{i:02d}", pcm,
            slice_name="open_mic_noise", sub_slice=sub,
            source=f"open_mic/{sub}", source_group="silence_ambient", group_id=f"om_noise:{i}", events=[],
        )
    # 2 x 120-second long-horizon open-mic streams (past 40s window!)
    _save_clip(
        eval_open_mic_rows, "open_mic", "om_long_120s_pure_silence", np.zeros(120 * SAMPLE_RATE, dtype=np.float32),
        slice_name="open_mic_long120s", sub_slice="pure_silence_120s",
        source="open_mic/long120s", source_group="silence_ambient", group_id="om_long:0", events=[],
    )
    _save_clip(
        eval_open_mic_rows, "open_mic", "om_long_120s_room_noise", _synth_ambient_noise(rng, 120 * SAMPLE_RATE, "hum_fan"),
        slice_name="open_mic_long120s", sub_slice="room_noise_120s",
        source="open_mic/long120s", source_group="silence_ambient", group_id="om_long:1", events=[],
    )
    # 15 x leading-silence (6-11s) + held-out real question (Amanda_Heather Perit) + 10s trailing silence!
    perit_pos_eval = [r for r in eval_perit_rows if r.get("events")]
    for i, src_rec in enumerate(perit_pos_eval[:15]):
        with wave.open(src_rec["wav_path"], "rb") as wf:
            raw_b = np.frombuffer(wf.readframes(wf.getnframes()), dtype="<i2").astype(np.float32) / 32768.0
        extra_lead = rng.uniform(5.0, 9.0)
        extra_trail = rng.uniform(7.0, 10.0)
        pcm_out, actual_lead = _pad_with_room_tone(raw_b, rng, eval_room_tones, lead_s=extra_lead, trail_s=extra_trail)
        if len(pcm_out) / SAMPLE_RATE > 36.0:
            pcm_out = pcm_out[: int(36.0 * SAMPLE_RATE)]
        dur_out = len(pcm_out) / SAMPLE_RATE
        shifted = _align_distinct_events(
            [{"t": float(e["t"]) + actual_lead, "action": e["action"]} for e in src_rec["events"]],
            dur_out - 0.4,
        )
        if shifted:
            _save_clip(
                eval_open_mic_rows, "open_mic", f"om_lead_qa_trail_{i:02d}", pcm_out,
                slice_name="open_mic_lead_trail", sub_slice="lead_sil_real_qa_trail_sil",
                source=src_rec["source"], source_group="perit_real_human", group_id=src_rec["group_id"],
                events=shifted,
                window_min_t=float(src_rec.get("window_min_t", 0.2)) + actual_lead,
                window_max_t=shifted[0]["t"] + 2.0,
                user_transcript=src_rec.get("user_transcript", ""),
            )

    # Enforce strict split disjointness before auditing (eval takes priority, then RL, then SFT)
    ev_gids = {r.get("group_id") for r in (eval_perit_rows + eval_emilia_rows + eval_open_mic_rows) if r.get("group_id")}
    rl_rows = [r for r in rl_rows if r.get("group_id") not in ev_gids]
    rl_gids = {r.get("group_id") for r in rl_rows if r.get("group_id")}
    sft_rows = [r for r in sft_rows if r.get("group_id") not in ev_gids and r.get("group_id") not in rl_gids]

    # Plain general-capabilities anchors (600 rows)
    plain_rows = _generate_expanded_plain_anchors(seed=seed)
    sft_all = sft_rows + plain_rows
    rng.shuffle(sft_all)
    rng.shuffle(rl_rows)

    # Run automated pre-training audit gate!
    audit = _run_dataset_audit_gate(
        sft_all,
        rl_rows,
        eval_perit_rows + eval_emilia_rows + eval_open_mic_rows,
        feats_by_clip,
    )

    def _dump_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    _dump_jsonl(OUT_ROOT / "train_sft.jsonl", sft_rows)
    _dump_jsonl(OUT_ROOT / "plain_general_anchors.jsonl", plain_rows)
    _dump_jsonl(OUT_ROOT / "train_rl.jsonl", rl_rows)
    _dump_jsonl(OUT_ROOT / "eval_perit.jsonl", eval_perit_rows)
    _dump_jsonl(OUT_ROOT / "eval_emilia.jsonl", eval_emilia_rows)
    _dump_jsonl(OUT_ROOT / "eval_open_mic.jsonl", eval_open_mic_rows)
    (OUT_ROOT / "audit_summary.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    data_volume.commit()

    wall_s = round(time.monotonic() - t0, 1)
    print(f"\nDONE building halo_audio_v5 in {wall_s}s! Committed to {OUT_ROOT}", flush=True)
    return {"wall_s": wall_s, "audit": audit}


@app.local_entrypoint()
def main(seed: int = 2026) -> None:
    res = build_all.remote(seed=seed)
    print(json.dumps(res, indent=2))
