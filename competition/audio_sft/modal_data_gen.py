"""Modal data-generation and aligner-verification pipeline for Halo 200 ms raw-audio SFT."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import modal

REPO_ROOT = "/Users/escept1co/src/halo-private"
DATA_ROOT = "/mnt/data/halo_audio_v1"

app = modal.App("halo-audio-data-gen")

data_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("ffmpeg", "espeak-ng", "sox", "libsndfile1", "git")
    .pip_install(
        "torch==2.6.0",
        "torchaudio==2.6.0",
        "numpy<2.3",
        "soundfile",
        "scipy",
        "qwen-asr==0.0.6",
        "kokoro==0.9.4",
        "openai",
        "huggingface_hub",
        "einops",
        "onnxruntime",
    )
    .run_commands("python -m pip install --no-deps qwen-tts==0.1.1")
    .env(
        {
            "PYTHONPATH": "/workspace",
            "HF_HOME": "/mnt/hf/huggingface",
            "TOKENIZERS_PARALLELISM": "false",
        }
    )
    .add_local_dir(
        f"{REPO_ROOT}/competition/audio_sft",
        remote_path="/workspace/competition/audio_sft",
    )
)

hf_volume = modal.Volume.from_name("interaction-gemma-hf")
data_volume = modal.Volume.from_name("halo-audio-data")


def _load_env_secrets() -> dict[str, str]:
    env_path = Path(REPO_ROOT) / ".env"
    keys = ("HF_TOKEN", "OPENAI_API_KEY", "OPENAI_COMPETITION_API_KEY")
    found: dict[str, str] = {}
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            if k in keys:
                found[k] = v.strip().strip('"').strip("'")
    # Prefer OPENAI_API_KEY, fallback to OPENAI_COMPETITION_API_KEY
    if not found.get("OPENAI_API_KEY") and found.get("OPENAI_COMPETITION_API_KEY"):
        found["OPENAI_API_KEY"] = found["OPENAI_COMPETITION_API_KEY"]
    return {k: v for k, v in found.items() if v}


api_secret = modal.Secret.from_dict(_load_env_secrets())


def _resample_to_16k(audio: Any, orig_sr: int) -> Any:
    import numpy as np
    from scipy.signal import resample_poly
    from math import gcd

    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=-1)
    if orig_sr != 16_000:
        g = gcd(orig_sr, 16_000)
        arr = resample_poly(arr, 16_000 // g, orig_sr // g).astype(np.float32)
    # Peak-normalize gently to avoid clipping while preserving natural dynamics
    peak = float(np.max(np.abs(arr))) if arr.size else 0.0
    if peak > 0.95:
        arr = arr * (0.92 / peak)
    return arr


def _float_to_pcm16_bytes(arr: Any) -> bytes:
    import numpy as np

    clipped = np.clip(arr, -1.0, 1.0)
    return np.round(clipped * 32767.0).astype("<i2").tobytes()


def _acoustic_speech_end_s(arr_16k: Any, sr: int = 16_000) -> float:
    """Estimate acoustic speech offset using 20 ms RMS frames (threshold 2% of peak RMS)."""
    import numpy as np

    win = sr // 50  # 20 ms
    n_frames = len(arr_16k) // win
    if n_frames == 0:
        return len(arr_16k) / sr
    frames = arr_16k[: n_frames * win].reshape(n_frames, win)
    rms = np.sqrt(np.mean(frames * frames, axis=1))
    peak = float(np.max(rms)) if rms.size else 0.0
    if peak < 1e-4:
        return len(arr_16k) / sr
    active = np.where(rms >= max(0.03 * peak, 0.005))[0]
    if len(active) == 0:
        return len(arr_16k) / sr
    return float((active[-1] + 1) * 0.02)


class _Synthesizer:
    """Unified Apache-2.0 TTS wrapper for Qwen3-TTS-0.6B-CustomVoice and Kokoro-82M."""

    def __init__(self) -> None:
        import torch
        from kokoro import KPipeline
        from qwen_tts import Qwen3TTSModel

        self.qwen = Qwen3TTSModel.from_pretrained(
            "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice",
            device_map="cuda:0",
            dtype=torch.bfloat16,
        )
        self.kokoro_us = KPipeline(lang_code="a")
        self.kokoro_uk = KPipeline(lang_code="b")

    def synth_16k(self, text: str, speaker: str) -> Any:
        import numpy as np

        engine, voice = speaker.split(":", 1)
        if engine == "qwen":
            wavs, sr = self.qwen.generate_custom_voice(
                text=text,
                language="English",
                speaker=voice,
            )
            return _resample_to_16k(wavs[0], int(sr))
        if engine == "kokoro":
            pipe = self.kokoro_uk if voice.startswith("b") else self.kokoro_us
            chunks = []
            for _, _, audio in pipe(text, voice=voice, speed=1.0):
                if audio is not None and len(audio) > 0:
                    chunks.append(np.asarray(audio, dtype=np.float32))
            if not chunks:
                return np.zeros(1600, dtype=np.float32)
            full = np.concatenate(chunks)
            return _resample_to_16k(full, 24_000)
        raise ValueError(f"Unknown TTS engine in speaker={speaker!r}")


class _Aligner:
    """Wrapper for Qwen/Qwen3-ForcedAligner-0.6B."""

    def __init__(self) -> None:
        import torch
        from qwen_asr import Qwen3ForcedAligner

        self.model = Qwen3ForcedAligner.from_pretrained(
            "Qwen/Qwen3-ForcedAligner-0.6B",
            dtype=torch.bfloat16,
            device_map="cuda:0",
        )

    def align_words(self, wav_path: str, text: str) -> list[dict[str, Any]]:
        results = self.model.align(audio=wav_path, text=text, language="English")
        words: list[dict[str, Any]] = []
        if results and len(results) > 0:
            for item in results[0]:
                words.append(
                    {
                        "word": str(item.text).strip(),
                        "start": round(float(item.start_time), 4),
                        "end": round(float(item.end_time), 4),
                    }
                )
        return words


@app.function(
    image=data_image,
    gpu="L40S",
    volumes={"/mnt/hf": hf_volume, "/mnt/data": data_volume},
    secrets=[api_secret],
    timeout=900,
)
def verify_aligner() -> dict[str, Any]:
    """Synthesize 5 representative clips, compare Qwen3-ForcedAligner-0.6B vs whisper-1."""
    import statistics
    import numpy as np
    from openai import OpenAI

    from competition.audio_sft.tick_compiler import write_wav_pcm16

    t0 = time.time()
    sample_dir = Path(DATA_ROOT) / "samples"
    sample_dir.mkdir(parents=True, exist_ok=True)

    synth = _Synthesizer()
    aligner = _Aligner()
    openai_key = os.environ.get("OPENAI_API_KEY", "")
    client = OpenAI(api_key=openai_key) if openai_key else None

    test_cases = [
        ("sample_01_qa_qwen_ryan.wav", "qwen:Ryan", "What is the capital of France?"),
        ("sample_02_cuespeak_qwen_aiden.wav", "qwen:Aiden", "Do not answer until I say go ahead. What is twelve times eight?"),
        ("sample_03_timespeak_kokoro_heart.wav", "kokoro:af_heart", "Wait two seconds after I finish, then tell me the capital of Japan."),
        ("sample_04_delegate_kokoro_emma.wav", "kokoro:bf_emma", "Can you check the weather in Tokyo right now?"),
        ("sample_05_restraint_qwen_serena.wav", "qwen:Serena", "Hold on a second, let me grab my keys."),
    ]

    comparisons = []
    sample_blobs: dict[str, bytes] = {}

    for fname, speaker, text in test_cases:
        arr = synth.synth_16k(text, speaker)
        # Add 0.4s trailing silence
        padded = np.concatenate([arr, np.zeros(int(0.4 * 16_000), dtype=np.float32)])
        wav_path = sample_dir / fname
        write_wav_pcm16(wav_path, _float_to_pcm16_bytes(padded), sample_rate=16_000)
        sample_blobs[fname] = wav_path.read_bytes()
        acoustic_end = _acoustic_speech_end_s(arr)

        t_q0 = time.time()
        q_words = aligner.align_words(str(wav_path), text)
        q_ms = (time.time() - t_q0) * 1000.0
        q_end = q_words[-1]["end"] if q_words else 0.0

        w_words = []
        w_ms = None
        w_end = None
        pair_diffs_ms = []
        if client is not None:
            t_w0 = time.time()
            with wav_path.open("rb") as f:
                resp = client.audio.transcriptions.create(
                    model="whisper-1",
                    file=f,
                    response_format="verbose_json",
                    timestamp_granularities=["word"],
                    language="en",
                )
            w_ms = (time.time() - t_w0) * 1000.0
            raw_w = getattr(resp, "words", None) or []
            for w in raw_w:
                w_words.append(
                    {
                        "word": str(getattr(w, "word", "")).strip(),
                        "start": round(float(getattr(w, "start", 0.0)), 4),
                        "end": round(float(getattr(w, "end", 0.0)), 4),
                    }
                )
            w_end = w_words[-1]["end"] if w_words else 0.0
            # Match by normalized word order
            n_match = min(len(q_words), len(w_words))
            for i in range(n_match):
                if q_words[i]["word"].lower().strip(".,?!") == w_words[i]["word"].lower().strip(".,?!"):
                    pair_diffs_ms.append(abs(q_words[i]["end"] - w_words[i]["end"]) * 1000.0)

        comparisons.append(
            {
                "file": fname,
                "speaker": speaker,
                "text": text,
                "acoustic_end_s": round(acoustic_end, 3),
                "qwen_word_count": len(q_words),
                "qwen_end_s": round(q_end, 3),
                "qwen_end_err_vs_acoustic_ms": round(abs(q_end - acoustic_end) * 1000.0, 1),
                "qwen_latency_ms": round(q_ms, 1),
                "whisper_word_count": len(w_words) if client else None,
                "whisper_end_s": round(w_end, 3) if w_end is not None else None,
                "whisper_end_err_vs_acoustic_ms": round(abs(w_end - acoustic_end) * 1000.0, 1) if w_end is not None else None,
                "whisper_latency_ms": round(w_ms, 1) if w_ms is not None else None,
                "qwen_vs_whisper_word_end_mae_ms": round(statistics.mean(pair_diffs_ms), 1) if pair_diffs_ms else None,
            }
        )

    report = {
        "wall_s": round(time.time() - t0, 1),
        "qwen_mean_end_err_vs_acoustic_ms": round(
            statistics.mean(c["qwen_end_err_vs_acoustic_ms"] for c in comparisons), 1
        ),
        "whisper_mean_end_err_vs_acoustic_ms": round(
            statistics.mean(c["whisper_end_err_vs_acoustic_ms"] for c in comparisons if c["whisper_end_err_vs_acoustic_ms"] is not None), 1
        )
        if any(c["whisper_end_err_vs_acoustic_ms"] is not None for c in comparisons)
        else None,
        "qwen_mean_latency_ms": round(statistics.mean(c["qwen_latency_ms"] for c in comparisons), 1),
        "whisper_mean_latency_ms": round(
            statistics.mean(c["whisper_latency_ms"] for c in comparisons if c["whisper_latency_ms"] is not None), 1
        )
        if any(c["whisper_latency_ms"] is not None for c in comparisons)
        else None,
        "clips": comparisons,
    }
    (sample_dir / "aligner_verification.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    hf_volume.commit()
    data_volume.commit()
    return {"report": report, "sample_blobs": sample_blobs}


def _pull_fdb_v15_eval(out_dir: Path, max_per_zip: int = 6) -> list[dict[str, Any]]:
    """Download a small public FDB v1.5 restraint slice (background_speech, talking_to_other, user_backchannel)."""
    import subprocess
    import zipfile
    from huggingface_hub import hf_hub_download

    from competition.audio_sft.scenarios import EVAL_SYSTEM_PROMPTS
    from competition.audio_sft.tick_compiler import slice_wav_to_ticks

    records: list[dict[str, Any]] = []
    zips = [
        ("v1.5/background_speech.zip", "bg_speech"),
        ("v1.5/talking_to_other.zip", "talking_to_other"),
        ("v1.5/user_backchannel.zip", "backchannel"),
    ]
    wav_dir = out_dir / "wavs_fdb"
    wav_dir.mkdir(parents=True, exist_ok=True)

    for zname, tag in zips:
        try:
            zpath = hf_hub_download(
                repo_id="zhaochenyang20/full-duplex-bench",
                filename=zname,
                repo_type="dataset",
            )
            with zipfile.ZipFile(zpath, "r") as zf:
                audio_members = sorted(
                    m for m in zf.namelist()
                    if m.lower().endswith((".wav", ".mp3", ".flac")) and not m.startswith("__MACOSX")
                )[:max_per_zip]
                for i, member in enumerate(audio_members):
                    raw_path = wav_dir / f"raw_{tag}_{i:02d}{Path(member).suffix}"
                    raw_path.write_bytes(zf.read(member))
                    cid = f"eval_fdb15_{tag}_{i:02d}"
                    wav16 = wav_dir / f"{cid}.wav"
                    # Convert to 16 kHz mono 16-bit PCM, cap at 6.0 s (30 ticks)
                    subprocess.run(
                        [
                            "ffmpeg", "-y", "-i", str(raw_path),
                            "-ac", "1", "-ar", "16000", "-sample_fmt", "s16",
                            "-t", "6.0", str(wav16),
                        ],
                        check=True,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
                    tick_dir = out_dir / "ticks" / cid
                    ticks = slice_wav_to_ticks(wav16, tick_dir, tick_ms=200, max_duration_s=6.0)
                    records.append(
                        {
                            "clip_id": cid,
                            "split": "eval",
                            "slice": "fdb_v15",
                            "sub_slice": tag,
                            "speaker": f"fdb_v15:{tag}_{i}",
                            "system_prompt": EVAL_SYSTEM_PROMPTS[len(records) % len(EVAL_SYSTEM_PROMPTS)],
                            "wav_path": str(wav16),
                            "tick_paths": ticks,
                            "duration_s": round(len(ticks) * 0.2, 2),
                            "words": [],
                            "events": [],
                            "bg_injections": [],
                        }
                    )
        except Exception as exc:
            print(f"WARN: Failed loading FDB v1.5 {zname}: {exc}")
    return records


def _pull_open_yap_train(out_dir: Path, max_clips: int = 15) -> list[dict[str, Any]]:
    """Pull a small CC-BY-4.0 real-speech restraint slice from TheAgenticDataCompany/open-yap-1k."""
    import subprocess
    from huggingface_hub import HfApi, hf_hub_download

    from competition.audio_sft.scenarios import TRAIN_SYSTEM_PROMPTS
    from competition.audio_sft.tick_compiler import slice_wav_to_ticks

    records: list[dict[str, Any]] = []
    wav_dir = out_dir / "wavs_openyap"
    wav_dir.mkdir(parents=True, exist_ok=True)
    try:
        api = HfApi()
        files = api.list_repo_files("TheAgenticDataCompany/open-yap-1k", repo_type="dataset")
        previews = sorted(f for f in files if f.startswith("preview/") and f.endswith(".mp3"))[:max_clips]
        for i, fname in enumerate(previews):
            mp3_path = hf_hub_download(
                repo_id="TheAgenticDataCompany/open-yap-1k",
                filename=fname,
                repo_type="dataset",
            )
            cid = f"train_openyap_{i:03d}"
            wav16 = wav_dir / f"{cid}.wav"
            # Take a 4.0s real human conversational clip as restraint (<wait> throughout)
            subprocess.run(
                [
                    "ffmpeg", "-y", "-ss", "2.0", "-i", str(mp3_path),
                    "-ac", "1", "-ar", "16000", "-sample_fmt", "s16",
                    "-t", "4.0", str(wav16),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            tick_dir = out_dir / "ticks" / cid
            ticks = slice_wav_to_ticks(wav16, tick_dir, tick_ms=200, max_duration_s=4.0)
            records.append(
                {
                    "clip_id": cid,
                    "split": "train",
                    "slice": "hard_neg",
                    "sub_slice": "open_yap_real",
                    "speaker": f"open_yap:{i}",
                    "system_prompt": TRAIN_SYSTEM_PROMPTS[i % len(TRAIN_SYSTEM_PROMPTS)],
                    "wav_path": str(wav16),
                    "tick_paths": ticks,
                    "duration_s": round(len(ticks) * 0.2, 2),
                    "words": [],
                    "events": [],
                    "bg_injections": [],
                }
            )
    except Exception as exc:
        print(f"WARN: Failed loading Open Yap preview clips: {exc}")
    return records


@app.function(
    image=data_image,
    gpu="L40S",
    volumes={"/mnt/hf": hf_volume, "/mnt/data": data_volume},
    secrets=[api_secret],
    timeout=3600,
)
def build_dataset() -> dict[str, Any]:
    """Synthesize, align with Qwen3-ForcedAligner-0.6B, slice to 200ms WAV ticks, and compile JSONL."""
    from collections import Counter
    import numpy as np

    from competition.audio_sft.scenarios import build_scenario_specs
    from competition.audio_sft.tick_compiler import (
        compile_clip_to_messages,
        slice_wav_to_ticks,
        write_wav_pcm16,
    )

    t0 = time.time()
    root = Path(DATA_ROOT)
    (root / "wavs").mkdir(parents=True, exist_ok=True)
    (root / "ticks").mkdir(parents=True, exist_ok=True)

    train_specs, eval_specs = build_scenario_specs()
    all_specs = train_specs + eval_specs
    print(f"Building {len(train_specs)} train + {len(eval_specs)} custom eval clips...")

    synth = _Synthesizer()
    aligner = _Aligner()

    train_meta: list[dict[str, Any]] = []
    eval_meta: list[dict[str, Any]] = []
    train_messages: list[dict[str, Any]] = []
    eval_messages: list[dict[str, Any]] = []

    for idx, spec in enumerate(all_specs):
        cid = spec["clip_id"]
        parts = []
        seg_offsets: list[tuple[float, float, str]] = []
        cursor_s = 0.0
        for seg in spec["segments"]:
            audio = synth.synth_16k(seg["text"], spec["speaker"])
            seg_start = cursor_s
            parts.append(audio)
            cursor_s += len(audio) / 16_000.0
            seg_end = cursor_s
            seg_offsets.append((seg_start, seg_end, seg["text"]))
            pause_s = float(seg.get("pause_after_s", 0.8))
            if pause_s > 0:
                parts.append(np.zeros(int(round(pause_s * 16_000)), dtype=np.float32))
                cursor_s += pause_s

        full_audio = np.concatenate(parts)
        wav_path = root / "wavs" / f"{cid}.wav"
        write_wav_pcm16(wav_path, _float_to_pcm16_bytes(full_audio), sample_rate=16_000)

        full_text = " ".join(s["text"] for s in spec["segments"])
        words = aligner.align_words(str(wav_path), full_text)

        # Anchor speech end from aligned last word (fallback to last segment acoustic end)
        last_word_end = words[-1]["end"] if words else seg_offsets[-1][1]
        total_dur_s = len(full_audio) / 16_000.0

        events: list[dict[str, Any]] = []
        bg_injections: list[dict[str, Any]] = []
        target_t: float | None = None
        window_min_t: float | None = None
        window_max_t: float | None = None

        sl = spec["slice"]
        if sl == "hard_neg":
            pass
        elif sl in ("restraint_pause", "general_qa"):
            target_t = min(last_word_end + 0.2, total_dur_s - 0.2)
            window_min_t = max(0.0, last_word_end - 0.15)
            window_max_t = min(total_dur_s, last_word_end + 1.4)
            events.append({"t": round(target_t, 3), "action": spec["answer"]})
        elif sl == "delegate_bg":
            if spec.get("needs_delegate", True):
                target_t = min(last_word_end + 0.2, total_dur_s - 0.8)
                window_min_t = max(0.0, last_word_end - 0.15)
                window_max_t = min(total_dur_s, last_word_end + 1.2)
                bg_t = min(target_t + 0.6, total_dur_s - 0.4)
                say_t = min(bg_t + 0.2, total_dur_s - 0.2)
                events.append({"t": round(target_t, 3), "action": spec["delegate_action"]})
                bg_injections.append({"t": round(bg_t, 3), "text": spec["bg_text"]})
                events.append({"t": round(say_t, 3), "action": spec["answer"]})
            else:
                target_t = min(last_word_end + 0.2, total_dur_s - 0.2)
                window_min_t = max(0.0, last_word_end - 0.15)
                window_max_t = min(total_dur_s, last_word_end + 1.4)
                events.append({"t": round(target_t, 3), "action": spec["answer"]})
        elif sl == "timespeak":
            delay_s = float(spec["delay_s"])
            target_t = min(last_word_end + delay_s, total_dur_s - 0.2)
            # Strict lower bound: cannot fire before 80% of delay has elapsed
            window_min_t = last_word_end + max(0.4, delay_s - 0.35)
            window_max_t = min(total_dur_s, last_word_end + delay_s + 1.0)
            events.append({"t": round(target_t, 3), "action": spec["answer"]})
        elif sl == "cuespeak":
            cue_word = spec["cue_word"].lower()
            cue_end = last_word_end
            for w in reversed(words):
                if cue_word in w["word"].lower():
                    cue_end = w["end"]
                    break
            target_t = min(cue_end + 0.2, total_dur_s - 0.2)
            # Strict lower bound: cannot fire before cue word starts/ends
            window_min_t = max(0.0, cue_end - 0.15)
            window_max_t = min(total_dur_s, cue_end + 1.2)
            events.append({"t": round(target_t, 3), "action": spec["answer"]})

        tick_paths = slice_wav_to_ticks(wav_path, root / "ticks" / cid, tick_ms=200)
        rec: dict[str, Any] = {
            "clip_id": cid,
            "split": spec["split"],
            "slice": sl,
            "speaker": spec["speaker"],
            "system_prompt": spec["system_prompt"],
            "full_text": full_text,
            "wav_path": str(wav_path),
            "tick_paths": tick_paths,
            "duration_s": round(len(tick_paths) * 0.2, 2),
            "words": words,
            "events": events,
            "bg_injections": bg_injections,
            "target_t": round(target_t, 3) if target_t is not None else None,
            "window_min_t": round(window_min_t, 3) if window_min_t is not None else None,
            "window_max_t": round(window_max_t, 3) if window_max_t is not None else None,
            "expected_keywords": spec.get("expected_keywords", []),
            "delegate_keywords": spec.get("delegate_keywords", []),
            "needs_delegate": spec.get("needs_delegate"),
        }
        compiled = compile_clip_to_messages(rec, tick_paths, tick_ms=200)
        if spec["split"] == "train":
            train_meta.append(rec)
            train_messages.append(compiled)
        else:
            eval_meta.append(rec)
            eval_messages.append(compiled)

        if (idx + 1) % 25 == 0 or (idx + 1) == len(all_specs):
            print(f"  progress: {idx + 1}/{len(all_specs)} ({time.time() - t0:.1f}s)")

    # Pull real-speech Open Yap clips for train and public FDB v1.5 clips for held-out eval
    openyap_recs = _pull_open_yap_train(root, max_clips=15)
    for rec in openyap_recs:
        train_meta.append(rec)
        train_messages.append(compile_clip_to_messages(rec, rec["tick_paths"], tick_ms=200))

    fdb_recs = _pull_fdb_v15_eval(root, max_per_zip=6)
    for rec in fdb_recs:
        eval_meta.append(rec)
        eval_messages.append(compile_clip_to_messages(rec, rec["tick_paths"], tick_ms=200))

    def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
        with path.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")

    _write_jsonl(root / "train_meta.jsonl", train_meta)
    _write_jsonl(root / "eval_meta.jsonl", eval_meta)
    # Halo SFT reads `messages` column cleanly when every row has identical schema
    _write_jsonl(root / "train.jsonl", [{"messages": m["messages"]} for m in train_messages])
    _write_jsonl(root / "eval_messages.jsonl", eval_messages)

    summary = {
        "wall_s": round(time.time() - t0, 1),
        "train_total": len(train_meta),
        "train_by_slice": dict(Counter(r["slice"] for r in train_meta)),
        "eval_total": len(eval_meta),
        "eval_by_slice": dict(Counter(r["slice"] for r in eval_meta)),
        "open_yap_added": len(openyap_recs),
        "fdb_v15_added": len(fdb_recs),
        "train_avg_ticks": round(sum(len(r["tick_paths"]) for r in train_meta) / max(1, len(train_meta)), 1),
        "eval_avg_ticks": round(sum(len(r["tick_paths"]) for r in eval_meta) / max(1, len(eval_meta)), 1),
        "data_root": DATA_ROOT,
    }
    (root / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    hf_volume.commit()
    data_volume.commit()
    print("DATASET SUMMARY:", json.dumps(summary, indent=2))
    return summary


@app.local_entrypoint()
def main(mode: str = "verify") -> None:
    if mode == "verify":
        res = verify_aligner.remote()
        sample_out = Path(REPO_ROOT) / ".arden-tmp" / "halo-tts-samples"
        sample_out.mkdir(parents=True, exist_ok=True)
        for fname, blob in res["sample_blobs"].items():
            (sample_out / fname).write_bytes(blob)
        (sample_out / "aligner_verification.json").write_text(
            json.dumps(res["report"], indent=2), encoding="utf-8"
        )
        print("ALIGNER VERIFICATION:", json.dumps(res["report"], indent=2))
        print(f"Saved {len(res['sample_blobs'])} ear-check WAVs to {sample_out}")
    elif mode == "build":
        res = build_dataset.remote()
        print("BUILD RESULT:", json.dumps(res, indent=2))
    else:
        raise ValueError(f"Unknown mode={mode!r}; expected 'verify' or 'build'")
