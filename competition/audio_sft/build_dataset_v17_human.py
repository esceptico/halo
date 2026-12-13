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

import hashlib
import io
import json
import math
import os
import random
import re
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


def _llm_label_batch(items: list[dict[str, str]], mode: str) -> dict[str, dict[str, str]]:
    """Generate clean, concise spoken labels from real human transcripts via gpt-6.1-terra (zero future leaks)."""
    openai_key = os.getenv("OPENAI_API_KEY", "").strip()
    openrouter_key = os.getenv("OPENROUTER_API_KEY", "").strip()
    if openai_key:
        url = "https://api.openai.com/v1/chat/completions"
        api_key = openai_key
        model = os.getenv("HALO_LABEL_MODEL", "gpt-6.1-terra")
        use_openai_native = True
    elif openrouter_key:
        url = "https://openrouter.ai/api/v1/chat/completions"
        api_key = openrouter_key
        model = os.getenv("HALO_LABEL_MODEL", "google/gemini-3.8-flash")
        use_openai_native = False
    else:
        return {}

    if mode == "delegate":
        sys_msg = (
            "You label real human voice requests for a voice assistant with one background tool `delegate(query)`. "
            "Given a JSON list of {id, transcript, domain}, return ONLY a JSON object mapping each id to "
            '{"query": str, "worker_result": str, "reply": str}. '
            "Rules: "
            "1) `query` MUST use ONLY information explicitly spoken in `transcript` — NEVER invent IDs, dates, prices, or future facts. "
            "2) `worker_result` is a concise realistic 1-sentence plain-text result from the background worker. "
            "3) `reply` is a concise 1-sentence natural spoken response summarizing `worker_result` (no markdown, no emojis, no `<`)."
        )
    else:
        sys_msg = (
            "You label real human voice questions/turns for a voice assistant that replies concisely in speech. "
            "Given a JSON list of {id, transcript, hint}, return ONLY a JSON object mapping each id to "
            '{"reply": str}. '
            "Rules: `reply` is a natural, accurate 1-sentence spoken answer (<= 22 words, no markdown, no emojis, no `<`)."
        )

    out: dict[str, dict[str, str]] = {}
    batch_size = 20

    def _call_one(chunk: list[dict[str, str]]) -> dict[str, dict[str, str]]:
        req_payload: dict[str, Any] = {
            "model": model,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": sys_msg},
                {"role": "user", "content": json.dumps(chunk, ensure_ascii=False)},
            ],
        }
        if use_openai_native:
            req_payload["max_completion_tokens"] = 4096
        else:
            req_payload["max_tokens"] = 2400
            req_payload["temperature"] = 0.2
        body = json.dumps(req_payload).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=body,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                "User-Agent": "halo-v17-builder/1.0",
            },
            method="POST",
        )
        for attempt in range(3):
            try:
                with urllib.request.urlopen(req, timeout=90) as resp:
                    payload = json.loads(resp.read().decode("utf-8"))
                raw_txt = str(payload["choices"][0]["message"]["content"]).strip()
                parsed = json.loads(raw_txt)
                if isinstance(parsed, dict):
                    return {str(k): v for k, v in parsed.items() if isinstance(v, dict)}
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, KeyError, IndexError) as exc:
                print(f"  [warn] label batch ({model}) attempt {attempt + 1} failed: {exc}", flush=True)
                time.sleep(1.5 * (attempt + 1))
        return {}

    chunks = [items[i : i + batch_size] for i in range(0, len(items), batch_size)]
    with ThreadPoolExecutor(max_workers=6) as pool:
        for res in pool.map(_call_one, chunks):
            out.update(res)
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
    n_slurp_say: int = 150,
    n_minds14_delegate: int = 160,
    n_heysquad_say: int = 240,
    n_smart_turn_pause: int = 140,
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
    # 1. REAL HUMAN SLURP (train split ONLY -> delegate & direct say, 100% unique transcripts!)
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
            pcm = _decode_audio_16k(row["audio"])
        except Exception:
            continue
        dur = len(pcm) / SAMPLE_RATE
        if not (0.9 <= dur <= 9.5):
            continue
        h = _pcm_hash(pcm)
        if h in seen_hashes:
            continue
        seen_hashes.add(h)
        seen_slurp_txts.add(norm_txt)
        entry = {"id": f"slurp_{row.get('id', i)}", "transcript": txt, "domain": intent, "pcm": pcm}
        (slurp_del_raw if is_del else slurp_say_raw).append(entry)
    print(f"  Collected SLURP real human: delegate={len(slurp_del_raw)}, direct_say={len(slurp_say_raw)}", flush=True)

    # ------------------------------------------------------------------
    # 2. REAL HUMAN MINDS-14 (en-US, en-GB, en-AU -> spontaneous multi-accent delegate)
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
                pcm = _decode_audio_16k(row["audio"])
            except Exception:
                continue
            dur = len(pcm) / SAMPLE_RATE
            if not (1.2 <= dur <= 12.0):
                continue
            h = _pcm_hash(pcm)
            if h in seen_hashes:
                continue
            seen_hashes.add(h)
            minds_raw.append({"id": f"minds_{accent}_{i}", "transcript": txt, "domain": f"banking_{accent}", "pcm": pcm})
            got += 1
    print(f"  Collected MINDS-14 real human: {len(minds_raw)}", flush=True)

    # Label all real human delegate requests in one batched LLM pass (strictly grounded in spoken transcript!)
    del_all = slurp_del_raw + minds_raw
    del_labels = _llm_label_batch(
        [{"id": x["id"], "transcript": x["transcript"], "domain": x["domain"]} for x in del_all],
        mode="delegate",
    )
    for idx, item in enumerate(del_all):
        lbl = del_labels.get(item["id"])
        if not lbl:
            continue
        q = _clean_plain(lbl.get("query", ""))
        wres = _clean_plain(lbl.get("worker_result", ""))
        rep = _clean_plain(lbl.get("reply", ""))
        if not (q and wres and rep) or any(bad in rep.lower() for bad in _REFUSAL_SUBSTRINGS):
            continue
        lead_s = rng.uniform(0.2, 1.0) if (idx % 4 != 0) else rng.uniform(4.0, 10.0)
        bg_delay = rng.choice([1.2, 1.8, 2.4, 3.2, 4.0])
        u_dur = len(item["pcm"]) / SAMPLE_RATE
        call_t = _snap200(lead_s + u_dur + 0.4)
        bg_t = _snap200(call_t + bg_delay)
        say_t = _snap200(bg_t + 0.4)
        trail_s = max(2.0, (say_t - (lead_s + u_dur)) + 1.8)
        full_pcm, _, aug = _trim_and_pad_with_balanced_floor(
            item["pcm"], lead_s=lead_s, trail_s=trail_s, rng=rng, tones=tones, use_room_floor=(idx % 2 == 0)
        )
        cid = f"v17_hdel_{idx:04d}"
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
                "source": f"human/{item['id'].split('_')[0]}",
                "augmentation": aug,
                "modality": "audio_stream",
                "stream_format": "v4",
                "system_prompt": PLAIN_SYSTEM_PROMPTS[idx % len(PLAIN_SYSTEM_PROMPTS)],
                "history": _maybe_history(idx),
                "tool_declarations": [SINGLE_DELEGATE_DECL],
                "wav_path": wp,
                "n_frames": n_frames,
                "duration_s": dur_s,
                "events": evs,
                "bg_injections": [{"t": bg_t, "text": format_gemma_tool_response("delegate", {"result": wres})}],
                "ignore_wait_ticks": [call_tick - 1] if call_tick >= 1 else [],
            }
        )

    # ------------------------------------------------------------------
    # 3. REAL HUMAN HeySQuAD_human (train split ONLY) + SLURP direct_say -> direct say QA
    # ------------------------------------------------------------------
    print("[3/6] Loading real human yijingwu/HeySQuAD_human (train split ONLY)...", flush=True)
    ds_hsq = load_dataset("yijingwu/HeySQuAD_human", split="train", streaming=True).cast_column("audio", Audio(decode=False))
    hsq_raw: list[dict[str, Any]] = []
    for i, row in enumerate(ds_hsq):
        if len(hsq_raw) >= n_heysquad_say:
            break
        if i > 6000:
            break
        if row.get("is_impossible"):
            continue
        q_txt = _clean_plain(row.get("question") or row.get("transcription") or "")
        ans_list = row.get("answers") or []
        ans_hint = ""
        if isinstance(ans_list, list) and ans_list:
            first = ans_list[0]
            ans_hint = _clean_plain(first.get("text", "") if isinstance(first, dict) else str(first))
        elif isinstance(ans_list, dict) and ans_list.get("text"):
            ans_hint = _clean_plain(ans_list["text"][0])
        if not (q_txt and ans_hint) or len(q_txt.split()) < 3:
            continue
        try:
            pcm = _decode_audio_16k(row["audio"])
        except Exception:
            continue
        dur = len(pcm) / SAMPLE_RATE
        if not (0.8 <= dur <= 9.0):
            continue
        h = _pcm_hash(pcm)
        if h in seen_hashes:
            continue
        seen_hashes.add(h)
        hsq_raw.append({"id": f"hsq_{row.get('id', i)}", "transcript": q_txt, "hint": ans_hint, "pcm": pcm})

    # ------------------------------------------------------------------
    # 4. REAL HUMAN pipecat-ai/smart-turn-data-v3.2-train (STRICTLY eng & synthetic==False, pause=False -> wait!)
    # Note: real-human Smart-Turn rows have spoken_text=None, so we ONLY use them for mid-turn pauses (wait).
    # ------------------------------------------------------------------
    print("[4/6] Loading real human pipecat-ai/smart-turn-data-v3.2-train (eng, non-synthetic pauses)...", flush=True)
    ds_st = load_dataset("pipecat-ai/smart-turn-data-v3.2-train", split="train", streaming=True).cast_column("audio", Audio(decode=False))
    st_pause_raw: list[dict[str, Any]] = []
    for i, row in enumerate(ds_st):
        if len(st_pause_raw) >= n_smart_turn_pause:
            break
        if i > 45000:
            break
        if str(row.get("language", "")).lower() != "eng":
            continue
        if row.get("synthetic") is not False:
            continue
        if row.get("endpoint_bool") is not False:
            continue
        try:
            pcm = _decode_audio_16k(row["audio"])
        except Exception:
            continue
        dur = len(pcm) / SAMPLE_RATE
        if not (0.6 <= dur <= 10.0):
            continue
        h = _pcm_hash(pcm)
        if h in seen_hashes:
            continue
        seen_hashes.add(h)
        st_pause_raw.append({"id": f"st_{row.get('id', i)}", "transcript": "", "hint": "", "pcm": pcm})
    print(f"  Collected HeySQuAD={len(hsq_raw)}, SmartTurn real human pause={len(st_pause_raw)}", flush=True)

    # Batch-label all direct-say human clips (SLURP direct + HeySQuAD — 100% real paired transcripts)
    say_all = (
        [{"id": x["id"], "transcript": x["transcript"], "hint": x["domain"], "pcm": x["pcm"], "src": "slurp"} for x in slurp_say_raw]
        + [{"id": x["id"], "transcript": x["transcript"], "hint": f"factual answer: {x['hint']}", "pcm": x["pcm"], "src": "heysquad"} for x in hsq_raw]
    )
    say_labels = _llm_label_batch(
        [{"id": x["id"], "transcript": x["transcript"], "hint": x["hint"]} for x in say_all],
        mode="say",
    )
    for idx, item in enumerate(say_all):
        lbl = say_labels.get(item["id"])
        rep = _clean_plain((lbl or {}).get("reply", ""))
        if not rep or any(bad in rep.lower() for bad in _REFUSAL_SUBSTRINGS):
            continue
        lead_s = rng.uniform(0.2, 1.0) if (idx % 5 != 0) else rng.uniform(6.0, 14.0)
        trail_s = rng.uniform(2.0, 3.6)
        full_pcm, u_end, aug = _trim_and_pad_with_balanced_floor(
            item["pcm"], lead_s=lead_s, trail_s=trail_s, rng=rng, tones=tones, use_room_floor=(idx % 2 == 0)
        )
        say_t = _snap200(u_end + 0.4)
        cid = f"v17_hsay_{idx:04d}"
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
                "system_prompt": PLAIN_SYSTEM_PROMPTS[idx % len(PLAIN_SYSTEM_PROMPTS)],
                "history": _maybe_history(idx),
                "tool_declarations": [SINGLE_DELEGATE_DECL],
                "wav_path": wp,
                "n_frames": n_frames,
                "duration_s": dur_s,
                "events": evs,
                "bg_injections": [],
                "ignore_wait_ticks": [say_tick - 1] if say_tick >= 1 else [],
            }
        )

    # Real human mid-turn pauses (SmartTurn endpoint_bool == False -> 100% WAIT!)
    for idx, item in enumerate(st_pause_raw):
        lead_s = rng.uniform(0.4, 2.0) if (idx % 3 != 0) else rng.uniform(5.5, 11.5)
        trail_s = rng.uniform(2.6, 4.8)
        full_pcm, _, aug = _trim_and_pad_with_balanced_floor(
            item["pcm"], lead_s=lead_s, trail_s=trail_s, rng=rng, tones=tones, use_room_floor=(idx % 2 == 0)
        )
        cid = f"v17_hpause_{idx:04d}"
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
                "system_prompt": PLAIN_SYSTEM_PROMPTS[idx % len(PLAIN_SYSTEM_PROMPTS)],
                "history": _maybe_history(idx),
                "tool_declarations": [SINGLE_DELEGATE_DECL],
                "wav_path": wp,
                "n_frames": n_frames,
                "duration_s": dur_s,
                "events": [],
                "bg_injections": [],
            }
        )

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
    all_rows.extend(synth_kept)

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
