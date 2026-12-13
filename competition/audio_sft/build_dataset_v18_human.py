"""Build the real-human-first v18 audio-stream dataset (strictly 3 actions: wait / say / call:delegate{query}).

Key upgrades over v17 grounded in peer papers (Smart-Turn v3.2, AsyncVoiceBench, Full-Duplex-Bench v3, Moshi)
and live voice testing:
  1. ZERO brittle heuristic filters:
     - No word-count floor (<3 words kept!), no RMS mid-word cut heuristic, no refusal regex, no intent-prefix router.
     - gpt-6.3-astra listens natively to 100% of utterance, pause, and legacy async clips and decides holistically.
  2. Wide general acoustic & gain variety (no single-mic overfitting):
     - Log-uniform speech RMS across [0.008, 0.20] (covers far-field quiet speakers, normal desk mic, close loud mic).
     - 35% clean digital silence + 65% diverse real room-noise beds spanning 10-38 dB SNR (0.0004-0.012 floor).
  3. Asymmetric turn timing + fine-grained spoken replies:
     - Non-blocking `delegate` stays eager (+0.4s after EOT).
     - Spoken `say` is patient (+0.6s after EOT) with fine-grained natural phrasing (concise on greetings/facts,
       nuanced 1-2 sentences on open-ended questions).
  4. Paired real-human Smart-Turn contrast (`pipecat-ai/smart-turn-data-v3.2-train`, eng, synthetic==False):
     - ~240 real-human completed turns (`endpoint_bool=True`, natively audio-labeled by gpt-6.3-astra)
       paired acoustically with ~320 real-human mid-sentence pauses (`endpoint_bool=False`, audio-verified).
  5. 100% disjoint from all held-out holistic eval benchmarks (AsyncVoiceBench, Audio MultiChallenge,
     VoiceBench human splits, Smart-Turn test, AMI test, SLURP test).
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
from competition.audio_sft.build_dataset_v17_human import SAMPLE_HISTORIES
from competition.audio_sft.gemma_tool_parser import (
    check_call_against_declarations,
    format_gemma_tool_call,
    format_gemma_tool_response,
    parse_gemma_native_call,
)
from competition.audio_sft.v12_v2_scenarios import PLAIN_SYSTEM_PROMPTS

APP_NAME = "halo-build-dataset-v18-human"
app = modal.App(APP_NAME)

v18_image = (
    cpu_image.pip_install("datasets<4", "soundfile", "scipy", "numpy")
    .add_local_python_source("competition")
)

V15_ROOT = Path("/mnt/data/halo_audio_v15_r3")
V14_ROOT = Path("/mnt/data/halo_audio_v14")
OUT_ROOT = Path("/mnt/data/halo_audio_v18_human")
REPO_ROOT = Path(__file__).resolve().parents[2] if modal.is_local() else Path("/workspace")


def _v18_secrets() -> modal.Secret:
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


def _clean_plain(s: str) -> str:
    return re.sub(r"\s+", " ", str(s).replace("<", "").replace(">", "")).strip()


def _decode_audio_16k(audio_field: Any) -> Any:
    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly

    if isinstance(audio_field, dict) and audio_field.get("bytes"):
        pcm, sr = sf.read(io.BytesIO(audio_field["bytes"]), dtype="float32")
    elif isinstance(audio_field, dict) and audio_field.get("array") is not None:
        pcm = np.asarray(audio_field["array"], dtype="float32")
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


def _trim_raw_speech(pcm: Any) -> Any:
    """Trim dead air at start/end via 20 ms RMS (with 120 ms consonant margins) for accurate EOT timestamps."""
    import numpy as np

    frame = 320
    n_frames = len(pcm) // frame
    if n_frames < 4:
        return pcm
    blocks = pcm[: n_frames * frame].reshape(n_frames, frame)
    rms = np.sqrt(np.mean(np.square(blocks), axis=1))
    p95 = float(np.percentile(rms, 95))
    if p95 < 1e-4:
        return pcm
    active = np.flatnonzero(rms >= max(0.004, 0.05 * p95))
    if len(active) == 0:
        return pcm
    margin = int(0.12 * SAMPLE_RATE)
    start = max(0, int(active[0]) * frame - margin)
    end = min(len(pcm), (int(active[-1]) + 1) * frame + margin)
    return pcm[start:end].astype(np.float32)


def _pcm_to_wav_b64(pcm: Any) -> str:
    import numpy as np
    import soundfile as sf

    buf = io.BytesIO()
    sf.write(buf, np.clip(pcm, -0.98, 0.98).astype(np.float32), SAMPLE_RATE, format="WAV", subtype="PCM_16")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _augment_wide_variety(
    pcm: Any,
    *,
    lead_s: float,
    trail_s: float,
    rng: random.Random,
    tones: list[Any],
    use_room_floor: bool,
) -> tuple[Any, float, str]:
    """Wide log-uniform gain [0.008, 0.20] (far-field quiet to close loud) + diverse SNR room noise or silence."""
    import numpy as np

    cur_rms = float(np.sqrt(np.mean(np.square(pcm)))) + 1e-8
    # Log-uniform across far-field quiet (0.008) -> normal (0.04) -> close loud (0.20)
    target_rms = 10.0 ** rng.uniform(math.log10(0.008), math.log10(0.20))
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
        # Diverse SNR between 10 dB and 36 dB, clamped to realistic room-noise range [0.0004, 0.012]
        snr_db = rng.uniform(10.0, 36.0)
        floor_target = min(0.012, max(0.0004, target_rms / (10.0 ** (snr_db / 20.0))))
        full = np.clip(full + bed * (floor_target / bed_rms), -0.98, 0.98).astype(np.float32)
        aug = "human_room_wide"
    else:
        aug = "human_digital_sil"
    return full, lead_s + speech_dur, aug


def _astra_audio_batch(items: list[dict[str, Any]], mode: str) -> dict[str, dict[str, Any]]:
    """Have gpt-6.3-astra listen natively to every WAV and produce holistic labels with zero heuristic pre-filtering."""
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is required for gpt-6.3-astra native audio labeling.")
    model = os.getenv("HALO_AUDIO_LABEL_MODEL", "gpt-6.3-astra")

    if mode == "utterance":
        base_prompt = (
            "Listen carefully to this real human voice clip for a general-purpose full-duplex voice assistant with ONE background tool `delegate(query)`.\n"
            "Judge holistically from WHAT THE HUMAN ACTUALLY SPOKE in the audio:\n"
            "1) `action`: \"drop\" ONLY if the audio is unintelligible, abruptly cut off mid-word/mid-sentence, an incomplete fragment, or asks a pronoun-dependent question that makes no sense without missing hidden context.\n"
            "2) `action`: \"delegate\" if the speaker asks for ANY personal/live/real-world lookup or action (emails, calendar, alarms, reminders, weather, live stocks/currency/time, banking/accounts, bookings, news, IoT, music, shopping, web search):\n"
            "   - `query`: clean concise query using ONLY facts explicitly spoken in the audio (NEVER invent IDs, dates, or future facts).\n"
            "   - `worker_result`: realistic, concrete 1-sentence plain-text result from the background worker (never a refusal).\n"
            "   - `reply`: natural, fine-grained spoken answer summarizing `worker_result` in 1-2 crisp sentences (no markdown/emojis/`<`).\n"
            "3) `action`: \"say\" if the speaker greets you, asks who you are / what you can do, makes a conversational remark, or asks a self-contained knowledge/math/advice question that needs NO live lookup:\n"
            "   - `reply`: natural, fine-grained spoken answer matched to the utterance (warm & concise for greetings/identity/quick facts; helpful 1-2 nuanced sentences for open-ended questions; factually accurate, no markdown/emojis/`<`, never a refusal).\n"
            'Return ONLY JSON: {"action": "delegate"|"say"|"drop", "heard": str, "query": str, "worker_result": str, "reply": str}.'
        )
    elif mode == "verify_v15":
        base_prompt = (
            "Listen carefully to this voice-assistant training WAV and audit it against its target labels below.\n"
            "Return `keep: true` ONLY if ALL of these hold:\n"
            "  1. The audio is completely intelligible and NOT truncated/cut off mid-word or mid-sentence (except intentional user self-interruption/barge-in).\n"
            "  2. Every `delegate(query)` argument is explicitly justified by what was ACTUALLY spoken (no invented IDs/numbers/words missing from audio).\n"
            "  3. Every `<say>` reply accurately answers what was spoken (and matches `bg_injections` if present) without guessing missing words.\n"
            "  4. If `events` is empty (`[]`), staying silent genuinely fits the audio + `system_prompt`.\n"
            'Return ONLY JSON: {"keep": true|false, "reason": str}.'
        )
    else:
        base_prompt = (
            "Listen carefully to this real human audio clip. We want clean, genuine mid-thought pauses where a voice assistant should WAIT (stay silent) because the speaker has NOT finished their turn.\n"
            "Return `keep: true` ONLY if:\n"
            "  - The speech starts cleanly (not abruptly chopped mid-word at the beginning), AND\n"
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
            "max_output_tokens": 380,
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
                "User-Agent": "halo-v18-astra-audio/1.0",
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


@app.function(
    image=v18_image,
    cpu=4,
    memory=24576,
    volumes={"/mnt/hf": hf_volume, "/mnt/data": data_volume},
    secrets=[_v18_secrets()],
    timeout=3600,
)
def build_v18_human(
    n_slurp: int = 360,
    n_minds14: int = 160,
    n_heysquad: int = 220,
    n_smart_turn_eot: int = 240,
    n_smart_turn_pause_candidates: int = 340,
    n_ami_wait: int = 140,
    n_v15_synthetic_cap: int = 440,
) -> dict[str, Any]:
    import numpy as np
    import soundfile as sf
    from datasets import Audio, load_dataset

    data_volume.reload()
    t0 = time.monotonic()
    rng = random.Random(20261218)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    wav_root = OUT_ROOT / "wavs"
    shutil.rmtree(wav_root, ignore_errors=True)
    wav_root.mkdir(parents=True, exist_ok=True)

    tones: list[np.ndarray] = []
    if (V5_ROOT / "train_tones.npz").exists():
        z = np.load(V5_ROOT / "train_tones.npz")
        tones = [np.asarray(z[k], dtype=np.float32) for k in z.files]

    def _save_wav(subdir: str, clip_id: str, pcm: np.ndarray) -> tuple[str, float, int]:
        d = wav_root / subdir
        d.mkdir(parents=True, exist_ok=True)
        path = d / f"{clip_id}.wav"
        sf.write(str(path), np.clip(pcm, -0.99, 0.99).astype(np.float32), SAMPLE_RATE, subtype="PCM_16")
        dur = round(len(pcm) / SAMPLE_RATE, 2)
        return str(path), dur, int(len(pcm))

    def _maybe_history(idx: int) -> list[dict[str, str]]:
        return SAMPLE_HISTORIES[idx % len(SAMPLE_HISTORIES)] if (idx % 4 == 0) else []

    all_rows: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()

    def _pcm_hash(pcm: np.ndarray) -> str:
        return hashlib.sha1(np.clip(pcm * 32767.0, -32768, 32767).astype(np.int16).tobytes()).hexdigest()

    # ------------------------------------------------------------------
    # 1. REAL HUMAN SLURP (train split ONLY, unique transcripts, NO word-count or intent-routing heuristic!)
    # ------------------------------------------------------------------
    print("[1/6] Loading real human SLURP (train split ONLY, all intents incl. short turns)...", flush=True)
    ds_slurp = load_dataset("marcel-gohsen/slurp", split="train", streaming=True).cast_column("audio", Audio(decode=False))
    slurp_raw: list[dict[str, Any]] = []
    seen_slurp_txts: set[str] = set()
    intent_counts: Counter[str] = Counter()
    for i, row in enumerate(ds_slurp):
        if len(slurp_raw) >= n_slurp or i > 45000:
            break
        txt = _clean_plain(row.get("transcript", ""))
        if not txt:
            continue
        norm_txt = re.sub(r"[^a-z0-9]+", " ", txt.lower()).strip()
        if not norm_txt or norm_txt in seen_slurp_txts:
            continue
        intent = str(row.get("intent", "")).strip() or "unknown"
        if intent_counts[intent] >= 12:
            continue
        try:
            pcm = _trim_raw_speech(_decode_audio_16k(row["audio"]))
        except Exception:
            continue
        dur = len(pcm) / SAMPLE_RATE
        if not (0.35 <= dur <= 10.0):
            continue
        h = _pcm_hash(pcm)
        if h in seen_hashes:
            continue
        seen_hashes.add(h)
        seen_slurp_txts.add(norm_txt)
        intent_counts[intent] += 1
        slurp_raw.append({"id": f"slurp_{row.get('id', i)}", "src": "slurp", "domain": intent, "pcm": pcm})
    print(f"  Collected SLURP real human: {len(slurp_raw)} across {len(intent_counts)} intents", flush=True)

    # ------------------------------------------------------------------
    # 2. REAL HUMAN MINDS-14 (en-US, en-GB, en-AU -> spontaneous multi-accent human speech)
    # ------------------------------------------------------------------
    print("[2/6] Loading real human PolyAI/minds14 (en-US/en-GB/en-AU)...", flush=True)
    minds_raw: list[dict[str, Any]] = []
    per_accent = math.ceil(n_minds14 / 3)
    for accent in ("en-US", "en-GB", "en-AU"):
        ds_m = load_dataset("PolyAI/minds14", accent, split="train", streaming=True).cast_column("audio", Audio(decode=False))
        got = 0
        for i, row in enumerate(ds_m):
            if got >= per_accent or len(minds_raw) >= n_minds14 or i > 600:
                break
            try:
                pcm = _trim_raw_speech(_decode_audio_16k(row["audio"]))
            except Exception:
                continue
            dur = len(pcm) / SAMPLE_RATE
            if not (0.5 <= dur <= 11.0):
                continue
            h = _pcm_hash(pcm)
            if h in seen_hashes:
                continue
            seen_hashes.add(h)
            minds_raw.append({"id": f"minds_{accent}_{i}", "src": "minds", "domain": f"banking_{accent}", "pcm": pcm})
            got += 1
    print(f"  Collected MINDS-14 real human: {len(minds_raw)}", flush=True)

    # ------------------------------------------------------------------
    # 3. REAL HUMAN HeySQuAD_human (strided across all 72k train rows -> ~220 distinct Wikipedia articles)
    # ------------------------------------------------------------------
    print("[3/6] Loading real human yijingwu/HeySQuAD_human (strided across 72k train rows)...", flush=True)
    ds_hsq = load_dataset("yijingwu/HeySQuAD_human", split="train", streaming=True).cast_column("audio", Audio(decode=False))
    hsq_raw: list[dict[str, Any]] = []
    seen_hsq_contexts: set[str] = set()
    for i, row in enumerate(ds_hsq):
        if len(hsq_raw) >= n_heysquad:
            break
        if i % 240 != 0 or row.get("is_impossible"):
            continue
        ctx = _clean_plain(row.get("context") or "")
        if not ctx:
            continue
        ctx_hash = hashlib.sha1(ctx[:300].encode("utf-8")).hexdigest()
        if ctx_hash in seen_hsq_contexts:
            continue
        try:
            pcm = _trim_raw_speech(_decode_audio_16k(row["audio"]))
        except Exception:
            continue
        dur = len(pcm) / SAMPLE_RATE
        if not (0.5 <= dur <= 9.0):
            continue
        h = _pcm_hash(pcm)
        if h in seen_hashes:
            continue
        seen_hashes.add(h)
        seen_hsq_contexts.add(ctx_hash)
        hsq_raw.append({"id": f"hsq_{row.get('id', i)}", "src": "heysquad", "domain": "heysquad", "context": ctx, "pcm": pcm})
    print(f"  Collected HeySQuAD real human: {len(hsq_raw)} distinct Wikipedia articles", flush=True)

    # ------------------------------------------------------------------
    # 4. PAIRED REAL HUMAN pipecat-ai/smart-turn-data-v3.2-train (eng, synthetic==False):
    #    BOTH completed turns (`endpoint_bool=True` -> audio-labeled by gpt-6.3-astra!)
    #    AND mid-sentence pauses (`endpoint_bool=False` -> audio-verified `wait`!)
    # ------------------------------------------------------------------
    print("[4/6] Loading PAIRED real-human Smart-Turn (complete turns + mid-sentence pauses)...", flush=True)
    ds_st = load_dataset("pipecat-ai/smart-turn-data-v3.2-train", split="train", streaming=True).cast_column("audio", Audio(decode=False))
    st_eot_raw: list[dict[str, Any]] = []
    st_pause_raw: list[dict[str, Any]] = []
    for i, row in enumerate(ds_st):
        if len(st_eot_raw) >= n_smart_turn_eot and len(st_pause_raw) >= n_smart_turn_pause_candidates:
            break
        if i > 90000:
            break
        if str(row.get("language", "")).lower() != "eng" or row.get("synthetic") is not False:
            continue
        ep = row.get("endpoint_bool")
        if ep is True and len(st_eot_raw) >= n_smart_turn_eot:
            continue
        if ep is False and len(st_pause_raw) >= n_smart_turn_pause_candidates:
            continue
        try:
            pcm = _trim_raw_speech(_decode_audio_16k(row["audio"]))
        except Exception:
            continue
        dur = len(pcm) / SAMPLE_RATE
        if not (0.35 <= dur <= 9.5):
            continue
        h = _pcm_hash(pcm)
        if h in seen_hashes:
            continue
        seen_hashes.add(h)
        if ep is True:
            st_eot_raw.append({"id": f"steot_{row.get('id', i)}", "src": "smart_turn", "domain": "smart_turn_eot", "pcm": pcm})
        else:
            st_pause_raw.append({"id": f"stpause_{row.get('id', i)}", "pcm": pcm})
    print(f"  Collected Smart-Turn real human: eot={len(st_eot_raw)}, pause_candidates={len(st_pause_raw)}", flush=True)

    # Native audio labeling via gpt-6.3-astra across ALL real-human utterance clips (zero heuristics!)
    utterance_all = slurp_raw + minds_raw + hsq_raw + st_eot_raw
    print(f"  Listening & labeling {len(utterance_all)} real-human WAVs natively via gpt-6.3-astra...", flush=True)
    astra_labels = _astra_audio_batch(utterance_all, mode="utterance")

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
            if not (q and wres and rep):
                n_utt_dropped += 1
                continue
            lead_s = rng.uniform(0.2, 1.0) if (n_del_kept % 4 != 0) else rng.uniform(4.0, 9.5)
            bg_delay = rng.choice([1.2, 1.8, 2.4, 3.2, 4.0])
            u_dur = len(item["pcm"]) / SAMPLE_RATE
            # Non-blocking delegate stays eager (+0.4s)
            call_t = _snap200(lead_s + u_dur + 0.4)
            bg_t = _snap200(call_t + bg_delay)
            say_t = _snap200(bg_t + 0.4)
            trail_s = max(2.2, (say_t - (lead_s + u_dur)) + 1.8)
            full_pcm, _, aug = _augment_wide_variety(
                item["pcm"], lead_s=lead_s, trail_s=trail_s, rng=rng, tones=tones, use_room_floor=(n_del_kept % 3 != 0)
            )
            cid = f"v18_hdel_{n_del_kept:04d}"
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
                    "group_id": f"v18_hdel:{item['id']}",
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
            if not rep:
                n_utt_dropped += 1
                continue
            lead_s = rng.uniform(0.2, 1.0) if (n_say_kept % 5 != 0) else rng.uniform(5.0, 11.0)
            trail_s = rng.uniform(2.4, 3.8)
            full_pcm, u_end, aug = _augment_wide_variety(
                item["pcm"], lead_s=lead_s, trail_s=trail_s, rng=rng, tones=tones, use_room_floor=(n_say_kept % 3 != 0)
            )
            # Spoken turn-taking is patient (+0.6s after EOT) to prevent interrupting mid-sentence breaths
            say_t = _snap200(u_end + 0.6)
            cid = f"v18_hsay_{n_say_kept:04d}"
            wp, dur_s, n_frames = _save_wav("human_say", cid, full_pcm)
            evs = _dedup_events_safe([{"t": say_t, "action": f"<say> {rep}"}], dur_s)
            say_tick = max(0, int(round(say_t * 5)) - 1)
            all_rows.append(
                {
                    "clip_id": cid,
                    "group_id": f"v18_hsay:{item['id']}",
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
    print(f"  Astra utterance labeling done: delegate={n_del_kept}, say={n_say_kept}, dropped={n_utt_dropped}", flush=True)

    # Audio-verify Smart-Turn mid-sentence pauses natively via gpt-6.3-astra
    print(f"  Audio-verifying {len(st_pause_raw)} Smart-Turn real-human pauses via gpt-6.3-astra...", flush=True)
    pause_checks = _astra_audio_batch(st_pause_raw, mode="pause")
    n_pause_kept = 0
    for item in st_pause_raw:
        chk = pause_checks.get(item["id"])
        if not (chk and chk.get("keep") is True):
            continue
        lead_s = rng.uniform(0.4, 2.0) if (n_pause_kept % 3 != 0) else rng.uniform(5.0, 10.5)
        trail_s = rng.uniform(2.6, 4.8)
        full_pcm, _, aug = _augment_wide_variety(
            item["pcm"], lead_s=lead_s, trail_s=trail_s, rng=rng, tones=tones, use_room_floor=(n_pause_kept % 3 != 0)
        )
        cid = f"v18_hpause_{n_pause_kept:04d}"
        wp, dur_s, n_frames = _save_wav("human_pause_wait", cid, full_pcm)
        all_rows.append(
            {
                "clip_id": cid,
                "group_id": f"v18_hpause:{item['id']}",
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
    print(f"  Verified Smart-Turn real-human pauses: kept={n_pause_kept} / {len(st_pause_raw)}", flush=True)

    # ------------------------------------------------------------------
    # 5. REAL HUMAN MULTI-MEETING AMI (20+ distinct meetings, <=7 clips/meeting, wide gain/SNR variety)
    # ------------------------------------------------------------------
    print("[5/6] Loading multi-meeting real human AMI (ihm train)...", flush=True)
    ds_ami = load_dataset("edinburghcstr/ami", "ihm", split="train", streaming=True).cast_column("audio", Audio(decode=False))
    ami_by_meeting: dict[str, int] = defaultdict(int)
    buf_pcm: list[np.ndarray] = []
    buf_dur = 0.0
    buf_mid = ""
    ami_added = 0
    for i, row in enumerate(ds_ami):
        if ami_added >= n_ami_wait or i > 40000:
            break
        mid = str(row.get("meeting_id", ""))
        if not mid or ami_by_meeting[mid] >= 7:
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
        full_pcm, _, aug = _augment_wide_variety(
            raw, lead_s=0.4, trail_s=1.0, rng=rng, tones=tones, use_room_floor=(ami_added % 3 != 0)
        )
        cid = f"v18_ami_{ami_added:04d}"
        wp, dur_s, n_frames = _save_wav("human_ami_wait", cid, full_pcm)
        all_rows.append(
            {
                "clip_id": cid,
                "group_id": f"v18_ami:{mid}:{ami_added}",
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
    # 6. Audio-verified v15 async/cancellation/multi-turn/timer/copilot core (zero kokoro)
    # ------------------------------------------------------------------
    print("[6/6] Mixing audio-verified v15 async/cancellation/multi-turn core...", flush=True)
    v15_path = V15_ROOT / "train_sft.jsonl"
    v15_plain_path = V15_ROOT / "plain_general_anchors.jsonl"
    if not v15_path.exists():
        v15_path = V14_ROOT / "train_sft.jsonl"
        v15_plain_path = V14_ROOT / "plain_general_anchors.jsonl"

    v15_rows = [json.loads(line) for line in v15_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    v15_plain = [json.loads(line) for line in v15_plain_path.read_text(encoding="utf-8").splitlines() if line.strip()]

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
    v15_checks = _astra_audio_batch(v15_verify_items, mode="verify_v15")
    synth_verified = [r for r in synth_kept if (v15_checks.get(r["clip_id"]) or {}).get("keep") is True]
    print(f"  Verified v15 core: kept={len(synth_verified)} / {len(synth_kept)}", flush=True)
    all_rows.extend(synth_verified)

    # Hard verification gates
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


@app.function(
    image=v18_image,
    cpu=2,
    memory=4096,
    volumes={"/mnt/data": data_volume},
    timeout=300,
)
def repair_v18_nframes() -> dict[str, Any]:
    """Repair n_frames in train_sft.jsonl from exact WAV sample counts and verify zero tick collisions."""
    import wave

    data_volume.reload()
    p = OUT_ROOT / "train_sft.jsonl"
    rows = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
    fixed = 0
    for r in rows:
        with wave.open(r["wav_path"], "rb") as wf:
            nf = int(wf.getnframes())
        if r.get("n_frames") != nf:
            r["n_frames"] = nf
            r["duration_s"] = round(nf / SAMPLE_RATE, 2)
            fixed += 1
        n_ticks = math.ceil(nf / 3200)
        seen_ticks: set[int] = set()
        for ev in r.get("events", []):
            t_idx = min(max(0, math.ceil(float(ev["t"]) * 1000 / 200 - 1e-9) - 1), n_ticks - 1)
            assert t_idx not in seen_ticks, f"Tick collision in {r['clip_id']} on tick {t_idx}"
            seen_ticks.add(t_idx)
    p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    data_volume.commit()
    return {"total": len(rows), "fixed": fixed}


@app.local_entrypoint()
def main(repair_only: bool = False) -> None:
    if repair_only:
        print(json.dumps(repair_v18_nframes.remote(), indent=2))
    else:
        print(json.dumps(build_v18_human.remote(), indent=2, ensure_ascii=False))
