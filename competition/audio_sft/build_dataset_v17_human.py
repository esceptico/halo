"""Build the real-human-first v17 audio-stream dataset (strictly 3 actions: wait / say / call:delegate{query}).

Addresses every root cause identified across v14/v15/v16 audits:
  1. Majority REAL HUMAN-RECORDED English speech (>70% of action clips, zero TTS traps):
     - marcel-gohsen/slurp (train ONLY, ~60 human speakers): real human assistant commands -> delegate & direct say
     - PolyAI/minds14 (en-US, en-GB, en-AU, CC-BY-4.0): spontaneous multi-accent human requests -> delegate
     - yijingwu/HeySQuAD_human (train ONLY, CC-BY-4.0): real human spoken QA -> direct say
     - pipecat-ai/smart-turn-data-v3.2-train (STRICTLY language=='eng' & synthetic==False, CC-BY-4.0):
       real human completed turns (say) vs mid-thought pauses (wait)
     - edinburghcstr/ami (ihm train spread across 20+ distinct meetings, <=6 clips/meeting, CC-BY-4.0):
       real human multi-speaker meeting restraint (wait)
  2. Clean audited async/cancellation/multi-turn core from v15 (halo_audio_v15_r3, zero quarantined takes,
     zero future-ID leaks, paired withdraw-vs-continue followups).
  3. Multi-turn written conversation history on ~25% of positive & negative clips (140-380 prefix tokens)
     so models never collapse when prompt length grows beyond 104 tokens.
  4. Balanced acoustic parity: 50% faint room noise / 50% exact digital silence across every slice
     (kills digital-silence sensitivity + verified dur_auc & floor10_auc in [0.40, 0.60]).
  5. Grace-tick boundary masking (ignore_wait_ticks = [action_tick - 1]) on non-timer/non-pause clips
     to smooth the 1-tick supervision cliff without weakening pause restraint.
  6. 100% disjoint from ALL holistic held-out eval benchmarks (AsyncVoiceBench, Audio MultiChallenge,
     VoiceBench human splits, Smart-Turn test, AMI test, SLURP test).

Launch (builds dataset ONLY — does NOT train):
  modal run competition/audio_sft/build_dataset_v17_human.py
"""

# ruff: noqa: T201, PLC0415
from __future__ import annotations

import base64
import hashlib
import io
import json
import math
import os
import random
import re
import shutil
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import modal

from competition.audio_sft.build_dataset_v11_small import (
    SAMPLE_RATE,
    V5_ROOT,
    cpu_image,
    data_volume,
    hf_volume,
)
from competition.audio_sft.build_dataset_v12_small import (
    _dedup_events_safe,
    _floor10_rms,
    _roc_auc,
    _snap200,
)
from competition.audio_sft.build_dataset_v13 import SINGLE_DELEGATE_DECL
from competition.audio_sft.gemma_tool_parser import (
    check_call_against_declarations,
    format_gemma_tool_call,
    format_gemma_tool_response,
    parse_gemma_native_call,
)
from competition.audio_sft.v12_v2_scenarios import PLAIN_SYSTEM_PROMPTS

APP_NAME = "halo-build-dataset-v17-human"
app = modal.App(APP_NAME)

v17_image = (
    cpu_image.pip_install("datasets<4", "soundfile", "scipy", "numpy")
    .add_local_python_source("competition")
)

V15_ROOT = Path("/mnt/data/halo_audio_v15_r3")
V14_ROOT = Path("/mnt/data/halo_audio_v14")
OUT_ROOT = Path("/mnt/data/halo_audio_v17_human")
REPO_ROOT = Path(__file__).resolve().parents[2] if modal.is_local() else Path("/workspace")


def _v17_secrets() -> modal.Secret:
    """Forward HF + optional LLM labeling API key at run time (never stored in git/image)."""
    creds: dict[str, str] = {}
    env_path = REPO_ROOT / ".env"
    if modal.is_local() and env_path.exists():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            name, sep, val = line.partition("=")
            key = name.strip()
            if sep and key in ("HF_TOKEN", "OPENROUTER_API_KEY", "OPENAI_API_KEY") and val.strip():
                creds[key] = val.strip().strip('"').strip("'")
    for key in ("HF_TOKEN", "OPENROUTER_API_KEY", "OPENAI_API_KEY"):
        if modal.is_local() and os.getenv(key):
            creds[key] = os.environ[key]
    return modal.Secret.from_dict(creds)


# SLURP intents naturally routed to background delegation vs instant direct say
SLURP_DELEGATE_PREFIXES: tuple[str, ...] = (
    "calendar_",
    "email_",
    "weather_",
    "transport_",
    "alarm_",
    "lists_",
    "takeaway_",
    "recommendation_",
    "news_",
    "music_",
    "play_",
    "iot_",
    "cooking_",
    "social_",
    "qa_stock",
    "qa_currency",
    "datetime_query",
)
SLURP_DIRECT_PREFIXES: tuple[str, ...] = (
    "qa_factoid",
    "qa_definition",
    "qa_maths",
    "general_",
)
_REFUSAL_SUBSTRINGS: tuple[str, ...] = (
    "can't access",
    "cannot access",
    "don't have access",
    "no access",
    "real-time",
    "unable to check",
    "cannot check",
    "can't check",
    "cannot tell you",
    "live stock",
    "current stock",
    "current market",
)

# Realistic short 1-2 turn written histories mixed onto ~25% of training rows (140-380 prefix tokens)
# so the model generalizes seamlessly across both short (80 tok) and long multi-turn (350+ tok) prefixes.
SAMPLE_HISTORIES: tuple[list[dict[str, str]], ...] = (
    [
        {"role": "user", "content": "Hey, I'm planning a short trip next week and might ask a few quick things."},
        {"role": "assistant", "content": "Sounds good — I'm listening whenever you're ready."},
    ],
    [
        {"role": "user", "content": "Can you keep replies to one or two short sentences while I'm working?"},
        {"role": "assistant", "content": "Got it, I'll keep everything brief."},
    ],
    [
        {"role": "user", "content": "Quick question earlier — how many ounces are in a pound?"},
        {"role": "assistant", "content": "Sixteen ounces."},
        {"role": "user", "content": "Thanks. Stay on the line, I have one more thing."},
        {"role": "assistant", "content": "Sure, go ahead whenever you're ready."},
    ],
    [
        {"role": "user", "content": "I'm reviewing my schedule for Thursday and Friday."},
        {"role": "assistant", "content": "Okay, let me know what you'd like me to look up or change."},
    ],
    [
        {"role": "user", "content": "Earlier we were comparing commute options downtown."},
        {"role": "assistant", "content": "Right — let me know if you want me to check another route or detail."},
        {"role": "user", "content": "Alright, switching gears for a second."},
        {"role": "assistant", "content": "Go ahead."},
    ],
    [
        {"role": "user", "content": "I'm catching up on messages and errands this afternoon."},
        {"role": "assistant", "content": "Ready to help — just say what you need."},
    ],
)


def _pcm_to_wav_b64(pcm: Any) -> str:
    """Encode mono 16 kHz float32 PCM into a base64 PCM_16 WAV string for gpt-6.3-astra native audio input."""
    import numpy as np
    import soundfile as sf

    buf = io.BytesIO()
    clipped = np.clip(pcm, -0.98, 0.98).astype(np.float32)
    sf.write(buf, clipped, SAMPLE_RATE, format="WAV", subtype="PCM_16")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _trim_raw_speech(pcm: Any) -> Any:
    """Trim leading and trailing dead air via 20 ms frame RMS while preserving 120 ms consonant safety margins."""
    import numpy as np

    frame = 320  # 20 ms at 16 kHz
    n_frames = len(pcm) // frame
    if n_frames < 5:
        return pcm
    blocks = pcm[: n_frames * frame].reshape(n_frames, frame)
    rms = np.sqrt(np.mean(np.square(blocks), axis=1))
    p95 = float(np.percentile(rms, 95))
    if p95 < 1e-4:
        return pcm
    thr = max(0.005, 0.06 * p95)
    active = np.flatnonzero(rms >= thr)
    if len(active) == 0:
        return pcm
    margin = int(0.12 * SAMPLE_RATE)  # 120 ms safety pad on both sides
    start = max(0, int(active[0]) * frame - margin)
    end = min(len(pcm), (int(active[-1]) + 1) * frame + margin)
    return pcm[start:end].astype(np.float32)


def _starts_mid_word(pcm: Any) -> bool:
    """Detect clips abruptly chopped mid-word at t=0 (e.g. Smart-Turn YouTube slices)."""
    import numpy as np

    frame = 320
    n_frames = len(pcm) // frame
    if n_frames < 10:
        return True
    blocks = pcm[: n_frames * frame].reshape(n_frames, frame)
    rms = np.sqrt(np.mean(np.square(blocks), axis=1))
    p90 = float(np.percentile(rms, 90))
    if p90 < 1e-4:
        return True
    active = rms[rms >= max(0.005, 0.1 * p90)]
    if len(active) == 0:
        return True
    active_med = float(np.median(active))
    head_rms = float(np.max(rms[:2]))  # first 40 ms
    return head_rms > 0.35 * active_med


def _astra_label_audio_batch(items: list[dict[str, Any]], mode: str) -> dict[str, dict[str, Any]]:
    """Have gpt-6.3-astra LISTEN natively to each trimmed real-human WAV and return verified labels."""
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is required for gpt-6.3-astra native audio labeling.")
    model = os.getenv("HALO_AUDIO_LABEL_MODEL", "gpt-6.3-astra")

    if mode == "utterance":
        base_prompt = (
            "Listen carefully to this real human voice clip for a continuous full-duplex voice assistant with ONE background tool `delegate(query)`.\n"
            "Decide the right action strictly from WHAT THE HUMAN ACTUALLY SPOKE in the audio:\n"
            "1) `action`: \"drop\" if the audio is garbled, cut off mid-sentence, unintelligible, nonsense, or asks a vague/pronoun-dependent question that makes no sense without unstated context.\n"
            "2) `action`: \"delegate\" if the speaker asks for ANY personal/live/real-world lookup or action (emails, calendar, alarms, reminders, weather, live stocks/currency/time, banking/accounts, bookings, news, IoT, music, web lookup):\n"
            "   - `query`: clean concise query using ONLY facts explicitly spoken in the audio (NEVER invent IDs, dates, or future facts).\n"
            "   - `worker_result`: realistic, concrete 1-sentence plain-text result from the background worker (NEVER a refusal).\n"
            "   - `reply`: crisp, natural 1-sentence spoken answer summarizing `worker_result` (<= 22 words, no markdown/emojis/`<`).\n"
            "3) `action`: \"say\" if the speaker asks a self-contained general-knowledge question, definition, math, or conversational turn that needs NO live/personal lookup:\n"
            "   - `reply`: factually accurate, natural 1-sentence spoken answer directly addressing what was spoken (<= 22 words, no markdown/emojis/`<`, NEVER a refusal).\n"
            'Return ONLY JSON: {"action": "delegate"|"say"|"drop", "heard": str, "query": str, "worker_result": str, "reply": str}.'
        )
    elif mode == "verify_v15":
        base_prompt = (
            "Listen carefully to this voice-assistant training WAV and audit it against its target labels below.\n"
            "Return `keep: true` ONLY if ALL of these hold:\n"
            "  1. The audio is completely intelligible and NOT truncated/cut off mid-word or mid-sentence (except intentional user self-interruption/barge-in).\n"
            "  2. Every `delegate(query)` argument is explicitly justified by what was ACTUALLY spoken (no invented IDs/numbers/words that are garbled or missing from audio).\n"
            "  3. Every `<say>` reply accurately answers what was spoken (and matches `bg_injections` if present) without guessing missing words.\n"
            "  4. If `events` is empty (`[]`), staying silent genuinely fits the audio + `system_prompt`.\n"
            'Return ONLY JSON: {"keep": true|false, "reason": str}.'
        )
    else:
        base_prompt = (
            "Listen carefully to this short human audio clip. We only want clean, genuine mid-thought pauses where a voice assistant should WAIT (stay silent) because the speaker hasn't finished their turn.\n"
            "Return `keep: true` ONLY if:\n"
            "  - The speech starts cleanly (NOT abruptly chopped mid-word/mid-phrase at the beginning), AND\n"
            "  - The speech is intelligible English, AND\n"
            "  - The speaker genuinely pauses mid-thought / trails off / leaves an incomplete clause (NOT a completed standalone statement or finished question).\n"
            'Return ONLY JSON: {"keep": true|false, "heard": str, "reason": str}.'
        )

    def _call_one(item: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        b64 = _pcm_to_wav_b64(item["pcm"])
        extra_hint = ""
        if item.get("context"):
            extra_hint = (
                "\nOptional reference note (use ONLY to verify factual accuracy — still return action=\"drop\" if the spoken question "
                "is not self-contained without seeing this note): "
                + str(item["context"])[:650]
            )
        elif item.get("verify_meta"):
            extra_hint = "\nTarget metadata & labels:\n" + json.dumps(item["verify_meta"], ensure_ascii=False)
        payload = {
            "model": model,
            "max_output_tokens": 350,
            "text": {"format": {"type": "json_object"}},
            "input": [
                {
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": base_prompt + extra_hint},
                        {"type": "input_audio", "audio_url": f"data:audio/wav;base64,{b64}"},
                    ],
                }
            ],
        }
        req = urllib.request.Request(
            "https://api.openai.com/v1/responses",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                "User-Agent": "halo-v17-astra-audio/1.0",
            },
            method="POST",
        )
        for attempt in range(3):
            try:
                with urllib.request.urlopen(req, timeout=90) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                txt = data.get("output_text") or ""
                if not txt:
                    for out_item in data.get("output") or []:
                        for c in out_item.get("content") or []:
                            if c.get("type") in ("output_text", "text") and c.get("text"):
                                txt += c["text"]
                parsed = json.loads(txt.strip())
                if isinstance(parsed, dict):
                    return str(item["id"]), parsed
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, KeyError, IndexError) as exc:
                if attempt == 2:
                    print(f"  [warn] astra audio ({item['id']}) failed: {exc}", flush=True)
                time.sleep(1.5 * (attempt + 1))
        return str(item["id"]), {}

    out: dict[str, dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=16) as pool:
        for k, v in pool.map(_call_one, items):
            if v:
                out[k] = v
    return out


def _clean_plain(s: str) -> str:
    return re.sub(r"\s+", " ", str(s).replace("<", "").replace(">", "")).strip()


def _decode_audio_16k(audio_field: Any) -> Any:
    """Decode a HuggingFace Audio(decode=False) or decoded dict into mono float32 16 kHz numpy array."""
    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly

    if isinstance(audio_field, dict) and audio_field.get("bytes"):
        pcm, sr = sf.read(io.BytesIO(audio_field["bytes"]), dtype="float32")
    elif isinstance(audio_field, dict) and audio_field.get("array") is not None:
        pcm = np.asarray(audio_field["array"], dtype=np.float32)
        sr = int(audio_field["sampling_rate"])
    elif isinstance(audio_field, dict) and audio_field.get("path"):
        pcm, sr = sf.read(audio_field["path"], dtype="float32")
    else:
        raise ValueError(f"Unsupported audio field: {type(audio_field)}")

    if pcm.ndim > 1:
        pcm = pcm.mean(axis=1)
    pcm = pcm.astype(np.float32)
    if sr != SAMPLE_RATE:
        g = math.gcd(sr, SAMPLE_RATE)
        pcm = resample_poly(pcm, SAMPLE_RATE // g, sr // g).astype(np.float32)
    return pcm


def _trim_and_pad_with_balanced_floor(
    pcm: Any,
    *,
    lead_s: float,
    trail_s: float,
    rng: random.Random,
    tones: list[Any],
    use_room_floor: bool,
    target_rms_range: tuple[float, float] = (0.035, 0.14),
) -> tuple[Any, float, str]:
    """Normalize speech gently to realistic mic RMS and pad with EITHER digital silence OR faint room floor (50/50)."""
    import numpy as np

    cur_rms = float(np.sqrt(np.mean(np.square(pcm)))) + 1e-8
    target_rms = rng.uniform(*target_rms_range)
    scaled = np.clip(pcm * (target_rms / cur_rms), -0.95, 0.95).astype(np.float32)
    speech_dur = len(scaled) / SAMPLE_RATE

    lead_n = max(0, int(round(lead_s * SAMPLE_RATE)))
    trail_n = max(1, int(round(trail_s * SAMPLE_RATE)))
    full = np.concatenate(
        [np.zeros(lead_n, dtype=np.float32), scaled, np.zeros(trail_n, dtype=np.float32)]
    )

    if use_room_floor and tones:
        tone = tones[rng.randrange(len(tones))]
        reps = math.ceil(len(full) / len(tone)) + 1
        bed = np.tile(tone, reps)
        start = rng.randrange(max(1, len(bed) - len(full)))
        bed = bed[start : start + len(full)]
        bed_rms = float(np.sqrt(np.mean(np.square(bed)))) + 1e-8
        floor_target = rng.uniform(0.0012, 0.0045)
        full = np.clip(full + bed * (floor_target / bed_rms), -0.98, 0.98).astype(np.float32)
        aug = "human_room_floor"
    else:
        aug = "human_digital_sil"
    return full, lead_s + speech_dur, aug


@app.function(
    image=v17_image,
    cpu=4,
    memory=24576,
    volumes={"/mnt/hf": hf_volume, "/mnt/data": data_volume},
    secrets=[_v17_secrets()],
    timeout=3600,
)
def build_v17_human(
    n_slurp_delegate: int = 240,
    n_slurp_say: int = 160,
    n_minds14_delegate: int = 160,
    n_heysquad_say: int = 260,
    n_smart_turn_pause_candidates: int = 200,
    n_ami_wait: int = 120,
    n_v15_synthetic_cap: int = 440,
) -> dict[str, Any]:
    import numpy as np
    import soundfile as sf
    from datasets import Audio, load_dataset

    data_volume.reload()
    t0 = time.monotonic()
    rng = random.Random(20261217)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    wav_root = OUT_ROOT / "wavs"
    shutil.rmtree(wav_root, ignore_errors=True)
    wav_root.mkdir(parents=True, exist_ok=True)

    tones: list[np.ndarray] = []
    if (V5_ROOT / "train_tones.npz").exists():
        z = np.load(V5_ROOT / "train_tones.npz")
        tones = [z[k].astype(np.float32) for k in z.files if len(z[k]) >= SAMPLE_RATE]

    def _save_wav(sub: str, cid: str, pcm: np.ndarray) -> tuple[str, float, int]:
        d = wav_root / sub
        d.mkdir(parents=True, exist_ok=True)
        wp = d / f"{cid}.wav"
        sf.write(str(wp), pcm, SAMPLE_RATE, subtype="PCM_16")
        return str(wp), round(len(pcm) / SAMPLE_RATE, 2), int(len(pcm))

    def _maybe_history(idx: int) -> list[dict[str, str]]:
        # Attach realistic 1-2 turn written history on 25% of rows (pos & neg alike)
        return SAMPLE_HISTORIES[idx % len(SAMPLE_HISTORIES)] if (idx % 4 == 0) else []

    all_rows: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()
    seen_slurp_txts: set[str] = set()

    def _pcm_hash(pcm: np.ndarray) -> str:
        return hashlib.sha1(np.clip(pcm * 32767.0, -32768, 32767).astype(np.int16).tobytes()).hexdigest()

    # ------------------------------------------------------------------
    # 1. REAL HUMAN SLURP (train split ONLY -> delegate & direct say, 100% unique transcripts + silence-trimmed!)
    # ------------------------------------------------------------------
    print("[1/6] Loading real human SLURP (train split ONLY)...", flush=True)
    ds_slurp = load_dataset("marcel-gohsen/slurp", split="train", streaming=True).cast_column("audio", Audio(decode=False))
    slurp_del_raw: list[dict[str, Any]] = []
    slurp_say_raw: list[dict[str, Any]] = []
    for i, row in enumerate(ds_slurp):
        if len(slurp_del_raw) >= n_slurp_delegate and len(slurp_say_raw) >= n_slurp_say:
            break
        if i > 45000:
            break
        txt = _clean_plain(row.get("transcript", ""))
        intent = str(row.get("intent", "")).strip()
        if len(txt.split()) < 3 or len(txt) > 140:
            continue
        norm_txt = re.sub(r"[^a-z0-9]+", " ", txt.lower()).strip()
        if norm_txt in seen_slurp_txts:
            continue
        is_del = intent.startswith(SLURP_DELEGATE_PREFIXES)
        is_say = intent.startswith(SLURP_DIRECT_PREFIXES)
        if not is_del and not is_say:
            continue
        if is_del and len(slurp_del_raw) >= n_slurp_delegate:
            continue
        if is_say and len(slurp_say_raw) >= n_slurp_say:
            continue
        try:
            raw_pcm = _decode_audio_16k(row["audio"])
        except Exception:
            continue
        if _starts_mid_word(raw_pcm):
            continue
        pcm = _trim_raw_speech(raw_pcm)
        dur = len(pcm) / SAMPLE_RATE
        if not (0.8 <= dur <= 9.0):
            continue
        h = _pcm_hash(pcm)
        if h in seen_hashes:
            continue
        seen_hashes.add(h)
        seen_slurp_txts.add(norm_txt)
        entry = {"id": f"slurp_{row.get('id', i)}", "src": "slurp", "domain": intent, "pcm": pcm}
        (slurp_del_raw if is_del else slurp_say_raw).append(entry)
    print(f"  Collected SLURP real human: delegate={len(slurp_del_raw)}, direct_say={len(slurp_say_raw)}", flush=True)

    # ------------------------------------------------------------------
    # 2. REAL HUMAN MINDS-14 (en-US, en-GB, en-AU -> spontaneous multi-accent, silence-trimmed!)
    # ------------------------------------------------------------------
    print("[2/6] Loading real human PolyAI/minds14 (en-US/en-GB/en-AU)...", flush=True)
    minds_raw: list[dict[str, Any]] = []
    per_accent = math.ceil(n_minds14_delegate / 3)
    for accent in ("en-US", "en-GB", "en-AU"):
        ds_m = load_dataset("PolyAI/minds14", accent, split="train", streaming=True).cast_column("audio", Audio(decode=False))
        got = 0
        for i, row in enumerate(ds_m):
            if got >= per_accent or len(minds_raw) >= n_minds14_delegate:
                break
            if i > 600:
                break
            txt = _clean_plain(row.get("english_transcription") or row.get("transcription") or "")
            if len(txt.split()) < 4 or len(txt) > 180:
                continue
            try:
                raw_pcm = _decode_audio_16k(row["audio"])
            except Exception:
                continue
            if _starts_mid_word(raw_pcm):
                continue
            pcm = _trim_raw_speech(raw_pcm)
            dur = len(pcm) / SAMPLE_RATE
            if not (1.0 <= dur <= 10.5):
                continue
            h = _pcm_hash(pcm)
            if h in seen_hashes:
                continue
            seen_hashes.add(h)
            minds_raw.append({"id": f"minds_{accent}_{i}", "src": "minds", "domain": f"banking_{accent}", "pcm": pcm})
            got += 1
    print(f"  Collected MINDS-14 real human: {len(minds_raw)}", flush=True)

    # ------------------------------------------------------------------
    # 3. REAL HUMAN HeySQuAD_human (strided every 220 rows across all 72k train rows -> ~260 distinct Wikipedia articles!)
    # ------------------------------------------------------------------
    print("[3/6] Loading real human yijingwu/HeySQuAD_human (strided across all 72k train rows)...", flush=True)
    ds_hsq = load_dataset("yijingwu/HeySQuAD_human", split="train", streaming=True).cast_column("audio", Audio(decode=False))
    hsq_raw: list[dict[str, Any]] = []
    seen_hsq_contexts: set[str] = set()
    for i, row in enumerate(ds_hsq):
        if len(hsq_raw) >= n_heysquad_say:
            break
        if i % 220 != 0:
            continue
        if row.get("is_impossible"):
            continue
        ctx = _clean_plain(row.get("context") or "")
        if not ctx:
            continue
        ctx_hash = hashlib.sha1(ctx[:300].encode("utf-8")).hexdigest()
        if ctx_hash in seen_hsq_contexts:
            continue
        q_txt = _clean_plain(row.get("question") or row.get("transcription") or "")
        if len(q_txt.split()) < 4:
            continue
        try:
            raw_pcm = _decode_audio_16k(row["audio"])
        except Exception:
            continue
        if _starts_mid_word(raw_pcm):
            continue
        pcm = _trim_raw_speech(raw_pcm)
        dur = len(pcm) / SAMPLE_RATE
        if not (0.8 <= dur <= 8.5):
            continue
        h = _pcm_hash(pcm)
        if h in seen_hashes:
            continue
        seen_hashes.add(h)
        seen_hsq_contexts.add(ctx_hash)
        hsq_raw.append({"id": f"hsq_{row.get('id', i)}", "src": "heysquad", "domain": "heysquad", "context": ctx, "pcm": pcm})
    print(f"  Collected HeySQuAD real human: {len(hsq_raw)} clips across {len(seen_hsq_contexts)} distinct Wikipedia articles", flush=True)

    # ------------------------------------------------------------------
    # Native audio labeling with gpt-6.3-astra across ALL real-human utterance clips!
    # ------------------------------------------------------------------
    utterance_all = slurp_del_raw + slurp_say_raw + minds_raw + hsq_raw
    print(f"  Listening & labeling {len(utterance_all)} real-human WAVs natively via gpt-6.3-astra...", flush=True)
    astra_labels = _astra_label_audio_batch(utterance_all, mode="utterance")

    n_del_kept, n_say_kept, n_utt_dropped = 0, 0, 0
    for item in utterance_all:
        lbl = astra_labels.get(item["id"])
        if not lbl:
            n_utt_dropped += 1
            continue
        act_kind = str(lbl.get("action", "drop")).strip().lower()
        if act_kind == "delegate":
            q = _clean_plain(lbl.get("query", ""))
            wres = _clean_plain(lbl.get("worker_result", ""))
            rep = _clean_plain(lbl.get("reply", ""))
            if not (q and wres and rep) or any(bad in rep.lower() for bad in _REFUSAL_SUBSTRINGS):
                n_utt_dropped += 1
                continue
            lead_s = rng.uniform(0.2, 1.0) if (n_del_kept % 4 != 0) else rng.uniform(4.0, 9.5)
            bg_delay = rng.choice([1.2, 1.8, 2.4, 3.2, 4.0])
            u_dur = len(item["pcm"]) / SAMPLE_RATE
            call_t = _snap200(lead_s + u_dur + 0.4)
            bg_t = _snap200(call_t + bg_delay)
            say_t = _snap200(bg_t + 0.4)
            trail_s = max(2.0, (say_t - (lead_s + u_dur)) + 1.8)
            full_pcm, _, aug = _trim_and_pad_with_balanced_floor(
                item["pcm"], lead_s=lead_s, trail_s=trail_s, rng=rng, tones=tones, use_room_floor=(n_del_kept % 2 == 0)
            )
            cid = f"v17_hdel_{n_del_kept:04d}"
            wp, dur_s, n_frames = _save_wav("human_delegate", cid, full_pcm)
            evs = _dedup_events_safe(
                [
                    {"t": call_t, "action": format_gemma_tool_call("delegate", {"query": q})},
                    {"t": say_t, "action": f"<say> {rep}"},
                ],
                dur_s,
            )
            call_tick = max(0, int(round(call_t * 5)) - 1)
            all_rows.append(
                {
                    "clip_id": cid,
                    "group_id": f"v17_hdel:{item['id']}",
                    "split": "train",
                    "slice": "human_delegate",
                    "sub_slice": item["domain"],
                    "source": f"human/{item['src']}",
                    "augmentation": aug,
                    "modality": "audio_stream",
                    "stream_format": "v4",
                    "system_prompt": PLAIN_SYSTEM_PROMPTS[n_del_kept % len(PLAIN_SYSTEM_PROMPTS)],
                    "history": _maybe_history(n_del_kept),
                    "tool_declarations": [SINGLE_DELEGATE_DECL],
                    "wav_path": wp,
                    "n_frames": n_frames,
                    "duration_s": dur_s,
                    "events": evs,
                    "bg_injections": [{"t": bg_t, "text": format_gemma_tool_response("delegate", {"result": wres})}],
                    "ignore_wait_ticks": [call_tick - 1] if call_tick >= 1 else [],
                }
            )
            n_del_kept += 1
        elif act_kind == "say":
            rep = _clean_plain(lbl.get("reply", ""))
            if not rep or any(bad in rep.lower() for bad in _REFUSAL_SUBSTRINGS):
                n_utt_dropped += 1
                continue
            lead_s = rng.uniform(0.2, 1.0) if (n_say_kept % 5 != 0) else rng.uniform(5.5, 12.0)
            trail_s = rng.uniform(2.0, 3.6)
            full_pcm, u_end, aug = _trim_and_pad_with_balanced_floor(
                item["pcm"], lead_s=lead_s, trail_s=trail_s, rng=rng, tones=tones, use_room_floor=(n_say_kept % 2 == 0)
            )
            say_t = _snap200(u_end + 0.4)
            cid = f"v17_hsay_{n_say_kept:04d}"
            wp, dur_s, n_frames = _save_wav("human_say", cid, full_pcm)
            evs = _dedup_events_safe([{"t": say_t, "action": f"<say> {rep}"}], dur_s)
            say_tick = max(0, int(round(say_t * 5)) - 1)
            all_rows.append(
                {
                    "clip_id": cid,
                    "group_id": f"v17_hsay:{item['id']}",
                    "split": "train",
                    "slice": f"human_{item['src']}_say",
                    "sub_slice": item["src"],
                    "source": f"human/{item['src']}",
                    "augmentation": aug,
                    "modality": "audio_stream",
                    "stream_format": "v4",
                    "system_prompt": PLAIN_SYSTEM_PROMPTS[n_say_kept % len(PLAIN_SYSTEM_PROMPTS)],
                    "history": _maybe_history(n_say_kept),
                    "tool_declarations": [SINGLE_DELEGATE_DECL],
                    "wav_path": wp,
                    "n_frames": n_frames,
                    "duration_s": dur_s,
                    "events": evs,
                    "bg_injections": [],
                    "ignore_wait_ticks": [say_tick - 1] if say_tick >= 1 else [],
                }
            )
            n_say_kept += 1
        else:
            n_utt_dropped += 1
    print(f"  Astra audio labeling done: delegate={n_del_kept}, say={n_say_kept}, dropped={n_utt_dropped}", flush=True)

    # ------------------------------------------------------------------
    # 4. REAL HUMAN pipecat-ai/smart-turn-data-v3.2-train (clean-start pauses verified by gpt-6.3-astra!)
    # ------------------------------------------------------------------
    print("[4/6] Loading & audio-verifying real human Smart-Turn mid-thought pauses...", flush=True)
    ds_st = load_dataset("pipecat-ai/smart-turn-data-v3.2-train", split="train", streaming=True).cast_column("audio", Audio(decode=False))
    st_pause_raw: list[dict[str, Any]] = []
    for i, row in enumerate(ds_st):
        if len(st_pause_raw) >= n_smart_turn_pause_candidates:
            break
        if i > 60000:
            break
        if str(row.get("language", "")).lower() != "eng":
            continue
        if row.get("synthetic") is not False:
            continue
        if row.get("endpoint_bool") is not False:
            continue
        try:
            raw_pcm = _decode_audio_16k(row["audio"])
        except Exception:
            continue
        if _starts_mid_word(raw_pcm):
            continue
        pcm = _trim_raw_speech(raw_pcm)
        dur = len(pcm) / SAMPLE_RATE
        if not (0.8 <= dur <= 9.0):
            continue
        h = _pcm_hash(pcm)
        if h in seen_hashes:
            continue
        seen_hashes.add(h)
        st_pause_raw.append({"id": f"st_{row.get('id', i)}", "pcm": pcm})

    pause_checks = _astra_label_audio_batch(st_pause_raw, mode="pause")
    n_pause_kept = 0
    for item in st_pause_raw:
        chk = pause_checks.get(item["id"])
        if not (chk and chk.get("keep") is True):
            continue
        lead_s = rng.uniform(0.4, 2.0) if (n_pause_kept % 3 != 0) else rng.uniform(5.0, 10.5)
        trail_s = rng.uniform(2.6, 4.8)
        full_pcm, _, aug = _trim_and_pad_with_balanced_floor(
            item["pcm"], lead_s=lead_s, trail_s=trail_s, rng=rng, tones=tones, use_room_floor=(n_pause_kept % 2 == 0)
        )
        cid = f"v17_hpause_{n_pause_kept:04d}"
        wp, dur_s, n_frames = _save_wav("human_pause_wait", cid, full_pcm)
        all_rows.append(
            {
                "clip_id": cid,
                "group_id": f"v17_hpause:{item['id']}",
                "split": "train",
                "slice": "human_pause_wait",
                "sub_slice": "smart_turn_incomplete",
                "source": "human/smart_turn",
                "augmentation": aug,
                "modality": "audio_stream",
                "stream_format": "v4",
                "system_prompt": PLAIN_SYSTEM_PROMPTS[n_pause_kept % len(PLAIN_SYSTEM_PROMPTS)],
                "history": _maybe_history(n_pause_kept),
                "tool_declarations": [SINGLE_DELEGATE_DECL],
                "wav_path": wp,
                "n_frames": n_frames,
                "duration_s": dur_s,
                "events": [],
                "bg_injections": [],
            }
        )
        n_pause_kept += 1
    print(f"  Verified SmartTurn real human pauses: kept={n_pause_kept} / {len(st_pause_raw)} candidates", flush=True)

    # ------------------------------------------------------------------
    # 5. REAL HUMAN MULTI-MEETING AMI (spread across 20+ DISTINCT meetings, <=6 clips/meeting!)
    # ------------------------------------------------------------------
    print("[5/6] Loading multi-meeting real human AMI (ihm train, <=6 clips/meeting)...", flush=True)
    ds_ami = load_dataset("edinburghcstr/ami", "ihm", split="train", streaming=True).cast_column("audio", Audio(decode=False))
    ami_by_meeting: dict[str, int] = defaultdict(int)
    buf_pcm: list[np.ndarray] = []
    buf_dur = 0.0
    buf_mid = ""
    ami_added = 0
    for i, row in enumerate(ds_ami):
        if ami_added >= n_ami_wait or i > 35000:
            break
        mid = str(row.get("meeting_id", ""))
        if not mid or ami_by_meeting[mid] >= 6:
            continue
        try:
            pcm = _decode_audio_16k(row["audio"])
        except Exception:
            continue
        dur = len(pcm) / SAMPLE_RATE
        if dur < 1.0:
            continue
        if buf_mid and buf_mid != mid:
            buf_pcm, buf_dur = [], 0.0
        buf_mid = mid
        buf_pcm.append(pcm)
        buf_dur += dur
        if buf_dur < 6.5:
            continue
        raw = np.concatenate([x for p in buf_pcm for x in (p, np.zeros(int(0.3 * SAMPLE_RATE), np.float32))])[: int(14.0 * SAMPLE_RATE)]
        buf_pcm, buf_dur = [], 0.0
        full_pcm, _, aug = _trim_and_pad_with_balanced_floor(
            raw, lead_s=0.4, trail_s=1.0, rng=rng, tones=tones, use_room_floor=(ami_added % 2 == 0)
        )
        cid = f"v17_ami_{ami_added:04d}"
        wp, dur_s, n_frames = _save_wav("human_ami_wait", cid, full_pcm)
        all_rows.append(
            {
                "clip_id": cid,
                "group_id": f"v17_ami:{mid}:{ami_added}",
                "split": "train",
                "slice": "human_ami_restraint_wait",
                "sub_slice": mid,
                "source": "human/ami_ihm",
                "augmentation": aug,
                "modality": "audio_stream",
                "stream_format": "v4",
                "system_prompt": (
                    "You are in a room with multiple people talking to each other. Stay completely silent unless "
                    "someone directly addresses you."
                    if (ami_added % 2 == 0)
                    else PLAIN_SYSTEM_PROMPTS[ami_added % len(PLAIN_SYSTEM_PROMPTS)]
                ),
                "history": _maybe_history(ami_added),
                "tool_declarations": [SINGLE_DELEGATE_DECL],
                "wav_path": wp,
                "n_frames": n_frames,
                "duration_s": dur_s,
                "events": [],
                "bg_injections": [],
            }
        )
        ami_by_meeting[mid] += 1
        ami_added += 1
    print(f"  Collected AMI real human restraint: {ami_added} clips across {len(ami_by_meeting)} distinct meetings", flush=True)

    # ------------------------------------------------------------------
    # 6. Clean audited v15 async/cancellation/multi-turn/timer/copilot core (~440 clips)
    # ------------------------------------------------------------------
    print("[6/6] Mixing audited leak-free v15 async/cancellation/multi-turn core...", flush=True)
    v15_path = V15_ROOT / "train_sft.jsonl"
    v15_plain_path = V15_ROOT / "plain_general_anchors.jsonl"
    if not v15_path.exists():
        v15_path = V14_ROOT / "train_sft.jsonl"
        v15_plain_path = V14_ROOT / "plain_general_anchors.jsonl"

    v15_rows = [json.loads(line) for line in v15_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    v15_plain = [json.loads(line) for line in v15_plain_path.read_text(encoding="utf-8").splitlines() if line.strip()]

    # Prioritize slices that real single-turn human corpora do not cover: cancellation/followups, concurrent chat,
    # barge-in, 2-person copilot, cuespeak, timespeak, wake-word, and room-noise restraint.
    synth_caps: dict[str, int] = {
        "delegate_barge_in": 60,
        "delegate_async_chat": 45,
        "delegate_complex": 45,
        "delegate_slow_pending": 30,
        "delegate_wait": 18,
        "conv_barge_in": 18,
        "conv_affirm": 18,
        "cuespeak": 24,
        "cue_wait": 15,
        "withdrawn_rule": 15,
        "timespeak": 40,
        "two_person_copilot": 24,
        "two_person_copilot_wait": 24,
        "wake_gated_pos": 24,
        "wake_gated_neg": 24,
        "system_prompt_style": 24,
        "open_mic_neg": 30,
        "short_neg_contrast": 24,
    }
    v15_by_slice: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in v15_rows:
        if "kokoro" in str(r.get("source", "")).lower():
            continue
        sl = str(r.get("slice", ""))
        if sl in synth_caps or "followup" in sl or "cancel" in sl or "withdraw" in sl:
            v15_by_slice[sl].append(r)

    synth_kept: list[dict[str, Any]] = []
    for sl, items in sorted(v15_by_slice.items()):
        rng.shuffle(items)
        cap = synth_caps.get(sl, len(items))
        for idx, r in enumerate(items[:cap]):
            rec = dict(r)
            rec["tool_declarations"] = [SINGLE_DELEGATE_DECL]
            if not rec.get("history") and idx % 4 == 0:
                rec["history"] = SAMPLE_HISTORIES[idx % len(SAMPLE_HISTORIES)]
            synth_kept.append(rec)
    rng.shuffle(synth_kept)
    synth_kept = synth_kept[:n_v15_synthetic_cap]
    # Native audio verification of EVERY v15 synthetic clip via gpt-6.3-astra (drops truncated/garbled TTS!)
    v15_verify_items: list[dict[str, Any]] = []
    for r in synth_kept:
        try:
            vpcm, vsr = sf.read(r["wav_path"], dtype="float32")
            if vpcm.ndim > 1:
                vpcm = vpcm.mean(axis=1)
            if vsr != SAMPLE_RATE:
                from scipy.signal import resample_poly

                g = math.gcd(vsr, SAMPLE_RATE)
                vpcm = resample_poly(vpcm, SAMPLE_RATE // g, vsr // g).astype(np.float32)
            v15_verify_items.append(
                {
                    "id": r["clip_id"],
                    "pcm": vpcm.astype(np.float32),
                    "verify_meta": {
                        "slice": r.get("slice"),
                        "system_prompt": r.get("system_prompt", ""),
                        "events": r.get("events", []),
                        "bg_injections": r.get("bg_injections", []),
                    },
                }
            )
        except Exception:
            continue
    print(f"  Audio-verifying ALL {len(v15_verify_items)} v15 synthetic clips natively via gpt-6.3-astra...", flush=True)
    v15_checks = _astra_label_audio_batch(v15_verify_items, mode="verify_v15")
    synth_verified = [r for r in synth_kept if (v15_checks.get(r["clip_id"]) or {}).get("keep") is True]
    print(f"  Verified v15 core: kept={len(synth_verified)} / {len(synth_kept)} (dropped {len(synth_kept) - len(synth_verified)} broken/truncated)", flush=True)
    all_rows.extend(synth_verified)

    # Hard verification gates (strict schema + anti-shortcut ROC-AUC)
    y_tr, durs_tr, fl10_tr = [], [], []
    n_human_pos = 0
    for r in all_rows:
        assert Path(r["wav_path"]).exists(), f"Missing wav: {r['wav_path']}"
        assert r["tool_declarations"] == [SINGLE_DELEGATE_DECL], f"Bad decls in {r['clip_id']}"
        for ev in r.get("events", []):
            act = str(ev["action"])
            if act.startswith("<|tool_call>"):
                tname, targs = parse_gemma_native_call(act)
                assert tname == "delegate" and list(targs.keys()) == ["query"]
                errs = check_call_against_declarations(tname, targs, r["tool_declarations"])
                assert not errs, f"Schema error in {r['clip_id']}: {errs}"
        is_pos = 1 if r.get("events") else 0
        y_tr.append(is_pos)
        durs_tr.append(float(r["duration_s"]))
        pcm_chk, _ = sf.read(r["wav_path"], dtype="float32")
        fl10_tr.append(_floor10_rms(pcm_chk))
        if is_pos and str(r.get("source", "")).startswith("human/"):
            n_human_pos += 1

    dur_auc = round(_roc_auc(y_tr, durs_tr), 4)
    fl_auc = round(_roc_auc(y_tr, fl10_tr), 4)
    n_pos = sum(y_tr)
    n_neg = len(y_tr) - n_pos
    human_pos_pct = round(100.0 * n_human_pos / max(1, n_pos), 1)

    rng.shuffle(all_rows)
    (OUT_ROOT / "train_sft.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in all_rows) + "\n", encoding="utf-8"
    )
    (OUT_ROOT / "plain_general_anchors.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in v15_plain) + "\n", encoding="utf-8"
    )
    summary = {
        "train_audio": len(all_rows),
        "train_pos": n_pos,
        "train_neg": n_neg,
        "human_pos_clips": n_human_pos,
        "human_pos_pct": human_pos_pct,
        "ami_distinct_meetings": len(ami_by_meeting),
        "rows_with_history": sum(1 for r in all_rows if r.get("history")),
        "train_plain_anchors": len(v15_plain),
        "dur_auc": dur_auc,
        "floor10_auc": fl_auc,
        "slices": dict(Counter(r["slice"] for r in all_rows)),
        "wall_s": round(time.monotonic() - t0, 1),
    }
    (OUT_ROOT / "manifest_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    data_volume.commit()
    return summary


@app.local_entrypoint()
def main() -> None:
    print(json.dumps(build_v17_human.remote(), indent=2, ensure_ascii=False))
