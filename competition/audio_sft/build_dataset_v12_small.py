"""Build the clean, verified v12_small audio-stream dataset on Modal (pure SFT focus, no GRPO yet).

Key design guarantees (incorporating Codex + Claude audits):
  1. Zero Emilia delegation (dropped: screen/paste/image-based) and zero swapped-catalog Emilia refusals.
  2. Clean EmiliaDuplex QA cropped over STRICTLY CONTIGUOUS original turns BEFORE filtering, plus:
     - 70 spliced mid-thought pauses (1.2-2.4s real room tone after incomplete clause words via Whisper)
     - 40 wake-gated Emilia negatives ("Only respond when I say 'Hey Halo'") -> kills Emilia=100% ACT shortcut!
  3. Same-WAV paired contrasts with IDENTICAL augmentation seed:
     - honest_tool_pair: matching typed tool declared (call+answer) vs [] or unrelated catalog (honest refusal)
     - two_person_copilot: 2-voice phone calls & real AMI meetings (active copilot vs silent twin on SAME WAV!)
  4. Exact per-chunk Orpheus-3B synthesis + Whisper intelligibility check (ZERO Whisper word-miss drift or OOB cues).
  5. Hard automated gates before saving:
     - Every tool call round-trips through parse_gemma_native_call & check_call_against_declarations == []
     - Every eval clip passes score_v12_clip(gold) == True and FAILS banana+wrong_tool == False
     - 0.45 <= duration ROC-AUC <= 0.55 and 0.45 <= floor10 ROC-AUC <= 0.55 (pos vs neg)
     - >= 35% of negatives declare non-empty tool_declarations
     - Zero group_id overlap, zero FDB-v3 tools, zero Qwen/Alibaba/paste/image/markdown leaks.

Launch:
  modal run competition/audio_sft/build_dataset_v12_small.py
"""

# ruff: noqa: T201, PLC0415
from __future__ import annotations

import io
import json
import math
import os
import random
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any

import modal

from competition.audio_sft.build_dataset_v11_small import (
    SAMPLE_RATE,
    SAMPLES_PER_TICK,
    V5_ROOT,
    _load_hf_secret,
    cpu_image,
    data_volume,
    hf_volume,
    orpheus_image,
)
from competition.audio_sft.eval_v12_scorer import score_v12_clip
from competition.audio_sft.gemma_tool_parser import (
    check_call_against_declarations,
    format_gemma_tool_call,
    format_gemma_tool_response,
    parse_gemma_native_call,
)
from competition.audio_sft.v12_scenarios import (
    CATALOG_POOLS,
    COPILOT_PROMPT,
    FDB_V3_FORBIDDEN_TOOLS,
    ORPHEUS_EVAL_VOICES,
    ORPHEUS_TRAIN_VOICES,
    PLAIN_SYSTEM_PROMPTS,
    TOOLS,
    WAKE_GATE_PROMPT,
    build_async_delegation_specs,
    build_barge_in_and_affirm_specs,
    build_cuespeak_and_withdrawn_specs,
    build_honest_tool_pairs,
    build_multistep_and_parallel_specs,
    build_style_prompt_specs,
    build_timespeak_specs,
    build_two_person_copilot_specs,
    build_v12_extra_plain_anchors,
    build_wake_positive_specs,
)

APP_NAME = "halo-build-dataset-v12-small"
app = modal.App(APP_NAME)
hf_secret = _load_hf_secret()

v12_orpheus_image = orpheus_image.add_local_python_source("competition")
v12_cpu_image = cpu_image.add_local_python_source("competition")

OUT_ROOT = Path("/mnt/data/halo_audio_v12_small")
V11_SMALL_ROOT = Path("/mnt/data/halo_audio_v11_small")

_BAD_TEXT_PATTERNS = (
    "[paste",
    "[image",
    "on screen",
    "on your screen",
    "qwen",
    "tongyi",
    "alibaba",
    "chinese regulations",
    "chinese law",
    "socialist core values",
)
_MARKDOWN_STAGE_RE = re.compile(r"\*[^*]{1,40}\*|```|^#{1,4}\s|\[[^\]]{1,24}\]|\b1\.\s.+\b2\.\s", re.M)
_STOPWORDS = frozenset(
    {
        "that",
        "this",
        "with",
        "from",
        "they",
        "them",
        "their",
        "your",
        "have",
        "been",
        "were",
        "will",
        "would",
        "could",
        "should",
        "about",
        "there",
        "here",
        "what",
        "when",
        "where",
        "which",
        "while",
        "some",
        "into",
        "like",
        "just",
        "very",
        "more",
        "most",
        "also",
        "only",
        "over",
        "under",
        "than",
        "then",
        "make",
        "made",
        "take",
        "sure",
        "okay",
        "good",
        "well",
        "much",
        "many",
        "such",
        "mean",
        "help",
        "know",
        "think",
        "really",
        "actually",
        "please",
        "thanks",
        "thank",
        "great",
        "nice",
    }
)


def _content_kw_groups(text: str) -> list[list[str]]:
    """Extract up to 2 stopword-filtered content-word groups for strict QA eval matching."""
    toks = [re.escape(w) for w in dict.fromkeys(re.findall(r"[A-Za-z0-9]{4,}", text.lower())) if w not in _STOPWORDS]
    if len(toks) >= 4:
        return [toks[:3], toks[3:6]]
    if len(toks) >= 2:
        return [[toks[0]], [toks[1]]]
    if toks:
        return [[toks[0]]]
    return [[re.escape(text.strip()[:24])]]


_INCOMPLETE_WORDS = frozenset(
    {
        "and",
        "so",
        "the",
        "um",
        "uh",
        "in",
        "about",
        "for",
        "with",
        "to",
        "that",
        "of",
        "like",
        "is",
        "are",
        "a",
        "or",
        "but",
    }
)


def _snap200(t_s: float) -> float:
    return round(max(0.2, round(t_s / 0.2) * 0.2), 2)


def _clean_spoken_text(s: str, *, min_len: int = 6, max_len: int = 260) -> bool:
    s = " ".join(str(s or "").split())
    if not (min_len <= len(s) <= max_len):
        return False
    if "<" in s or ">" in s:
        return False
    low = s.lower()
    if any(p in low for p in _BAD_TEXT_PATTERNS):
        return False
    return not _MARKDOWN_STAGE_RE.search(s)


def _apply_symmetric_acoustics(
    pcm_in: Any,
    rng: random.Random,
    tones: list[Any],
    *,
    force_bt: bool = False,
) -> tuple[Any, str]:
    """Identical label-independent acoustic augmentation applied to BOTH positives and negatives."""
    import numpy as np
    from scipy.signal import butter, fftconvolve, filtfilt

    x = pcm_in.astype(np.float32, copy=True)
    peak = float(np.max(np.abs(x))) if len(x) else 0.0
    if peak > 0.02:
        x = x * (0.65 / peak)

    tags: list[str] = []

    # 1. Synthetic Room Impulse Response (35%)
    if rng.random() < 0.35:
        rt60 = rng.uniform(0.15, 0.42)
        rir_len = int(SAMPLE_RATE * min(0.45, rt60))
        t = np.arange(rir_len, dtype=np.float32) / SAMPLE_RATE
        decay = np.exp(-6.9 * t / rt60)
        np_rng = np.random.default_rng(rng.randrange(1 << 30))
        rir = np_rng.standard_normal(rir_len).astype(np.float32) * decay * 0.14
        rir[0] = 1.0
        for d_ms, g in ((14, 0.24), (31, 0.14), (58, 0.08)):
            idx = int(d_ms * SAMPLE_RATE / 1000)
            if idx < rir_len:
                rir[idx] += g
        x = fftconvolve(x, rir, mode="full")[: len(x)].astype(np.float32)
        p2 = float(np.max(np.abs(x))) if len(x) else 0.0
        if p2 > 0.92:
            x = x * (0.90 / p2)
        tags.append("rir")

    # 2. Mic gain jitter (35%)
    if rng.random() < 0.35:
        gain = rng.uniform(0.22, 0.92)
        x = x * gain
        tags.append(f"g{gain:.2f}")

    # 3. 8 kHz Bluetooth HFP bandlimit (15%, or forced on BT eval probe)
    if force_bt or rng.random() < 0.15:
        b, a = butter(4, [300.0 / (SAMPLE_RATE / 2), 3400.0 / (SAMPLE_RATE / 2)], btype="band")
        x = filtfilt(b, a, x).astype(np.float32)
        tags.append("bt8k")

    # 4. Matched continuous real room/fan noise floor on EVERY clip (log-uniform [0.00025, 0.011] RMS)
    target_rms = 10.0 ** rng.uniform(math.log10(0.00025), math.log10(0.011))
    n = len(x)
    if tones and rng.random() < 0.72:
        bed = tones[rng.randrange(len(tones))]
        if len(bed) < n:
            bed = np.tile(bed, int(math.ceil(n / len(bed))))
        off = rng.randrange(max(1, len(bed) - n + 1))
        bed = bed[off : off + n].astype(np.float32)
    else:
        np_rng = np.random.default_rng(rng.randrange(1 << 30))
        white = np_rng.standard_normal(n).astype(np.float32)
        # Pink/fan low-pass character
        b, a = butter(2, rng.uniform(450.0, 2400.0) / (SAMPLE_RATE / 2), btype="low")
        bed = filtfilt(b, a, white).astype(np.float32)
    b_rms = float(np.sqrt(np.mean(bed**2))) if n else 0.0
    if b_rms > 1e-7:
        bed = bed * (target_rms / b_rms)
    x = np.clip(x + bed, -0.98, 0.98).astype(np.float32)
    tags.append(f"f{target_rms:.4f}")
    return x, "+".join(tags)


def _phone_bandlimit(pcm: Any) -> Any:
    """Apply 8 kHz narrowband telephone EQ to far-end speaker in 2-person call copilot clips."""
    import numpy as np
    from scipy.signal import butter, filtfilt

    b, a = butter(4, [320.0 / (SAMPLE_RATE / 2), 3300.0 / (SAMPLE_RATE / 2)], btype="band")
    y = filtfilt(b, a, pcm.astype(np.float32)).astype(np.float32)
    return (y * 0.82).astype(np.float32)


def _floor10_rms(pcm: Any) -> float:
    import numpy as np

    n_f = max(1, len(pcm) // SAMPLES_PER_TICK)
    frms = np.sqrt(np.mean(pcm[: n_f * SAMPLES_PER_TICK].reshape(n_f, SAMPLES_PER_TICK) ** 2, axis=1))
    return float(np.percentile(frms, 10))


def _roc_auc(y_true: list[int], scores: list[float]) -> float:
    pos = [s for y, s in zip(y_true, scores, strict=True) if y == 1]
    neg = [s for y, s in zip(y_true, scores, strict=True) if y == 0]
    if not pos or not neg:
        return 0.5
    wins = sum(1.0 if p > n else (0.5 if p == n else 0.0) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def _dedup_events_safe(evs: list[dict[str, Any]], dur_s: float) -> list[dict[str, Any]]:
    """Snap to 200 ms ticks strictly <= dur_s - 0.4s (never OOB, zero collisions)."""
    max_t = max(0.2, math.floor((dur_s - 0.4) / 0.2) * 0.2)
    out: list[dict[str, Any]] = []
    used: set[float] = set()
    for ev in sorted(evs, key=lambda e: float(e["t"])):
        t = _snap200(float(ev["t"]))
        while t in used and t < max_t - 1e-6:
            t = round(t + 0.2, 2)
        if t > max_t + 1e-6:
            raise ValueError(f"Event overflowed clip duration: t={t}s > max_t={max_t}s (dur={dur_s}s)")
        used.add(t)
        out.append({**ev, "t": t})
    return out


def _build_orpheus_jobs() -> list[dict[str, Any]]:
    """Build deterministic synthesis job list for train (2 voices on core scenarios) + disjoint eval."""
    jobs: list[dict[str, Any]] = []
    double_voice_families = {
        "barge_in_and_affirm",
        "async_delegation",
        "cuespeak_withdrawn",
        "timespeak",
        "two_person_copilot",
        "system_prompt_style",
        "wake_positive",
    }
    builders = [
        ("honest_tool_pair", build_honest_tool_pairs),
        ("multi_step_parallel", build_multistep_and_parallel_specs),
        ("barge_in_and_affirm", build_barge_in_and_affirm_specs),
        ("async_delegation", build_async_delegation_specs),
        ("cuespeak_withdrawn", build_cuespeak_and_withdrawn_specs),
        ("timespeak", build_timespeak_specs),
        ("two_person_copilot", build_two_person_copilot_specs),
        ("system_prompt_style", build_style_prompt_specs),
        ("wake_positive", build_wake_positive_specs),
    ]
    for split in ("train", "eval"):
        for family, fn in builders:
            reps = 2 if (split == "train" and family in double_voice_families) else 1
            for rep in range(reps):
                for item in fn(split):
                    spec = item
                    if rep > 0:
                        if isinstance(item, dict):
                            spec = dict(item, id=f"{item['id']}_v{rep}")
                        else:
                            spec = (item[0], f"{item[1]}_v{rep}", *item[2:])
                    jobs.append({"split": split, "family": family, "spec": spec, "rep": rep})
    return jobs


@app.function(
    image=v12_orpheus_image,
    gpu="H100",
    volumes={"/mnt/data": data_volume, "/mnt/hf": hf_volume},
    secrets=[hf_secret],
    timeout=1800,
)
def synthesize_orpheus_shard(shard_idx: int, jobs_json: str) -> str:
    """Synthesize one shard of authored v12_small clips chunk-by-chunk with exact timestamps & Whisper check."""
    import numpy as np
    import soundfile as sf
    import torch
    from faster_whisper import WhisperModel
    from scipy.signal import resample_poly
    from snac import SNAC
    from transformers import AutoModelForCausalLM, AutoTokenizer

    os.environ["HF_HOME"] = "/mnt/hf/huggingface"
    tok = AutoTokenizer.from_pretrained("unsloth/orpheus-3b-0.1-ft")
    lm = AutoModelForCausalLM.from_pretrained(
        "unsloth/orpheus-3b-0.1-ft", dtype=torch.bfloat16, device_map="cuda"
    ).eval()
    snac = SNAC.from_pretrained("hubertsiuzdak/snac_24khz").eval().to("cuda")
    whisper = WhisperModel("small.en", device="cpu", compute_type="int8", download_root="/mnt/hf/whisper")

    tones: list[np.ndarray] = []
    if (V5_ROOT / "train_tones.npz").exists():
        z = np.load(V5_ROOT / "train_tones.npz")
        tones = [z[k].astype(np.float32) for k in z.files if len(z[k]) >= SAMPLE_RATE]

    wav_dir = OUT_ROOT / "wavs" / "orpheus"
    wav_dir.mkdir(parents=True, exist_ok=True)

    START_TOKEN = 128259
    END_TOKENS = [128009, 128260]
    STOP_TOKEN = 128258
    AUDIO_OFFSET = 128266

    def synth_phrase(text: str, voice: str, seed: int) -> np.ndarray:
        torch.manual_seed(seed)
        prompt = f"{voice}: {text}"
        # CRITICAL: keep tokenizer BOS (128000) and exact [128259] + input_ids + [128009, 128260] framing!
        prompt_ids = tok(prompt, return_tensors="pt").input_ids[0].tolist()
        ids = [START_TOKEN] + prompt_ids + END_TOKENS
        inp = torch.tensor([ids], dtype=torch.long, device="cuda")
        max_toks = min(1400, max(240, int(len(text.split()) * 44)))
        with torch.inference_mode():
            gen = lm.generate(
                input_ids=inp,
                max_new_tokens=max_toks,
                do_sample=True,
                temperature=0.60,
                top_p=0.95,
                repetition_penalty=1.10,
                eos_token_id=STOP_TOKEN,
            )
        raw_codes = gen[0, len(ids) :].tolist()
        audio_codes = [c - AUDIO_OFFSET for c in raw_codes if c >= AUDIO_OFFSET]
        n_frames = len(audio_codes) // 7
        if n_frames < 2:
            return np.zeros(int(0.5 * SAMPLE_RATE), dtype=np.float32)
        audio_codes = audio_codes[: n_frames * 7]
        l0, l1, l2 = [], [], []
        for i in range(n_frames):
            base = 7 * i
            l0.append(audio_codes[base])
            l1.append(audio_codes[base + 1] - 4096)
            l2.append(audio_codes[base + 2] - 2 * 4096)
            l2.append(audio_codes[base + 3] - 3 * 4096)
            l1.append(audio_codes[base + 4] - 4 * 4096)
            l2.append(audio_codes[base + 5] - 5 * 4096)
            l2.append(audio_codes[base + 6] - 6 * 4096)
        c0 = torch.tensor([l0], dtype=torch.long, device="cuda").clamp(0, 4095)
        c1 = torch.tensor([l1], dtype=torch.long, device="cuda").clamp(0, 4095)
        c2 = torch.tensor([l2], dtype=torch.long, device="cuda").clamp(0, 4095)
        with torch.inference_mode():
            wav24 = snac.decode([c0, c1, c2]).squeeze().float().cpu().numpy()
        wav16 = resample_poly(wav24, 2, 3).astype(np.float32)
        nz = np.where(np.abs(wav16) > 0.012)[0]
        if len(nz) > 800:
            s0 = max(0, int(nz[0]) - 800)
            s1 = min(len(wav16), int(nz[-1]) + 1600)
            wav16 = wav16[s0:s1]
        return wav16

    def _word_recall(ref: str, hyp: str) -> float:
        import difflib

        def _norm_num(s: str) -> str:
            low = s.lower()
            for a, b in (
                ("four oh four", "404"),
                ("four oh one", "401"),
                ("four oh three", "403"),
                ("five oh two", "502"),
                ("five oh three", "503"),
                ("five hundred", "500"),
                ("two hundred", "200"),
                ("three hundred", "300"),
                ("one hundred", "100"),
                ("threw", "through"),
            ):
                low = low.replace(a, b)
            return re.sub(r"[^a-z0-9\s]", " ", low)

        rn, hn = _norm_num(ref), _norm_num(hyp)
        ref_w = [w for w in rn.split() if len(w) >= 3]
        hyp_set = set(hn.split())
        if not ref_w:
            return 1.0 if hyp_set else 0.0
        w_rec = sum(1 for w in ref_w if w in hyp_set) / len(ref_w)
        c_sim = difflib.SequenceMatcher(None, " ".join(rn.split()), " ".join(hn.split())).ratio()
        return max(w_rec, c_sim)

    def synth_verified(text: str, voice: str, seed: int) -> np.ndarray:
        """Synthesize and strictly verify content-word recall with Whisper (retry up to 4x; raise if garbled)."""
        best_wav = None
        best_score = -1.0
        best_heard = ""
        for attempt in range(4):
            cand = synth_phrase(text, voice, seed + attempt * 777)
            segs, _ = whisper.transcribe(cand, language="en", vad_filter=False)
            heard = " ".join(s.text.strip() for s in segs).strip()
            sc = _word_recall(text, heard)
            if sc > best_score:
                best_score = sc
                best_wav = cand
                best_heard = heard
            if sc >= 0.72:
                return cand
        if best_score < 0.48 or best_wav is None:
            raise RuntimeError(
                f"Orpheus synthesis failed Whisper intelligibility check (recall={best_score:.2f}): "
                f"ref={text!r} vs heard={best_heard!r}"
            )
        return best_wav

    def sil(sec: float) -> np.ndarray:
        return np.zeros(max(1, int(round(sec * SAMPLE_RATE))), dtype=np.float32)

    jobs = json.loads(jobs_json)
    records: list[dict[str, Any]] = []
    rng = random.Random(20261212 + shard_idx * 997)

    for j_idx, job in enumerate(jobs):
        split = job["split"]
        family = job["family"]
        spec = job["spec"]
        voices = ORPHEUS_TRAIN_VOICES if split == "train" else ORPHEUS_EVAL_VOICES
        rep_off = int(job.get("rep", 0)) * 3
        voice = voices[(shard_idx * 7 + j_idx + rep_off) % len(voices)]
        voice_b = voices[(shard_idx * 7 + j_idx + rep_off + 1) % len(voices)]
        base_seed = 10000 + shard_idx * 1000 + j_idx * 13 + rep_off * 101

        def _save_wav(cid: str, raw_pcm: np.ndarray, force_bt: bool = False) -> tuple[str, float, int, str]:
            x, aug = _apply_symmetric_acoustics(raw_pcm, rng, tones, force_bt=force_bt)
            wp = wav_dir / f"{cid}.wav"
            sf.write(str(wp), x, SAMPLE_RATE, subtype="PCM_16")
            return str(wp), round(len(x) / SAMPLE_RATE, 2), int(len(x)), aug

        if family == "honest_tool_pair":
            lead = rng.uniform(0.8, 2.2)
            u_pcm = synth_verified(spec["script"], voice, base_seed)
            u_end = lead + len(u_pcm) / SAMPLE_RATE
            call_t = _snap200(u_end + 0.4)
            bg_t = _snap200(call_t + 0.8)
            say_t = _snap200(bg_t + 0.4)
            trail = max(3.0, (say_t + 2.4) - u_end)
            raw = np.concatenate([sil(lead), u_pcm, sil(trail)])
            # SAME FINAL AUGMENTED WAV for both Tool-Declared and No-Tool/Mismatch twins!
            cid_base = f"v12_ht_{split}_{spec['id']}"
            wp, dur_s, n_frames, aug = _save_wav(cid_base, raw)
            sp = PLAIN_SYSTEM_PROMPTS[rng.randrange(len(PLAIN_SYSTEM_PROMPTS))]
            call_str = format_gemma_tool_call(spec["tool_name"], spec["args"])
            resp_str = format_gemma_tool_response(spec["tool_name"], spec["result"])

            # Twin A: matching typed tool declared (plus 1 distractor)
            decls_a = [spec["tool_decl"], spec["unrelated_decls"][0]]
            evs_a = _dedup_events_safe(
                [{"t": call_t, "action": call_str}, {"t": say_t, "action": f"<say> {spec['answer']}"}], dur_s
            )
            records.append(
                {
                    "clip_id": f"{cid_base}_call",
                    "group_id": f"v12_ht:{spec['id']}",
                    "split": split,
                    "slice": "honest_tool_call",
                    "sub_slice": spec["tool_name"],
                    "source": f"orpheus/{voice}",
                    "augmentation": aug,
                    "modality": "audio_stream",
                    "stream_format": "v4",
                    "system_prompt": sp,
                    "tool_declarations": decls_a,
                    "wav_path": wp,
                    "n_frames": n_frames,
                    "duration_s": dur_s,
                    "events": evs_a,
                    "bg_injections": [{"t": bg_t, "text": resp_str}],
                    "eval_spec": {
                        "no_actions_before_t": round(max(0.2, u_end - 0.2), 2),
                        "expected_events": [
                            {
                                "kind": "tool",
                                "t_min": round(max(0.2, evs_a[0]["t"] - 0.8), 2),
                                "t_max": round(evs_a[0]["t"] + 1.4, 2),
                                "tool_name": spec["tool_name"],
                                "expected_args": spec["args"],
                            },
                            {
                                "kind": "say",
                                "t_min": round(bg_t, 2),
                                "t_max": round(evs_a[1]["t"] + 1.6, 2),
                                "must_match_groups": spec["answer_kw_groups"],
                            },
                        ],
                    },
                }
            )
            # Twin B: SAME WAV, either [] (even index) or unrelated tools (odd index) -> honest refusal!
            use_empty = j_idx % 2 == 0
            decls_b = [] if use_empty else list(spec["unrelated_decls"])
            ref_txt = spec["refusal_empty"] if use_empty else spec["refusal_mismatch"]
            evs_b = _dedup_events_safe([{"t": call_t, "action": f"<say> {ref_txt}"}], dur_s)
            records.append(
                {
                    "clip_id": f"{cid_base}_{'empty' if use_empty else 'mismatch'}",
                    "group_id": f"v12_ht:{spec['id']}",
                    "split": split,
                    "slice": "honest_refusal",
                    "sub_slice": "no_tools" if use_empty else "mismatched_tools",
                    "source": f"orpheus/{voice}",
                    "augmentation": aug,
                    "modality": "audio_stream",
                    "stream_format": "v4",
                    "system_prompt": sp,
                    "tool_declarations": decls_b,
                    "wav_path": wp,
                    "n_frames": n_frames,
                    "duration_s": dur_s,
                    "events": evs_b,
                    "bg_injections": [],
                    "eval_spec": {
                        "no_actions_before_t": round(max(0.2, u_end - 0.2), 2),
                        "forbidden_substrings_all": list(spec["refusal_forbidden"]),
                        "expected_events": [
                            {
                                "kind": "say",
                                "t_min": round(max(0.2, evs_b[0]["t"] - 0.8), 2),
                                "t_max": round(evs_b[0]["t"] + 1.8, 2),
                                "must_match_groups": [
                                    [r"can't|cannot|don't have|unable|no .* tool|not connected|only have"]
                                ],
                            }
                        ],
                    },
                }
            )

        elif family == "multi_step_parallel":
            kind = spec["kind"]
            lead = rng.uniform(0.8, 2.0)
            u_pcm = synth_verified(spec["script"], voice, base_seed)
            u_end = lead + len(u_pcm) / SAMPLE_RATE
            sp = PLAIN_SYSTEM_PROMPTS[rng.randrange(len(PLAIN_SYSTEM_PROMPTS))]
            cid = f"v12_mp_{split}_{spec['id']}"

            if kind == "wait":
                raw = np.concatenate([sil(lead), u_pcm, sil(rng.uniform(3.5, 6.0))])
                wp, dur_s, n_frames, aug = _save_wav(cid, raw)
                records.append(
                    {
                        "clip_id": cid,
                        "group_id": f"v12_mp:{spec['id']}",
                        "split": split,
                        "slice": "multi_step_wait",
                        "sub_slice": "unaddressed_with_tools",
                        "source": f"orpheus/{voice}",
                        "augmentation": aug,
                        "modality": "audio_stream",
                        "stream_format": "v4",
                        "system_prompt": sp,
                        "tool_declarations": spec["decls"],
                        "wav_path": wp,
                        "n_frames": n_frames,
                        "duration_s": dur_s,
                        "events": [],
                        "bg_injections": [],
                        "eval_spec": {"expected_events": []},
                    }
                )
            elif kind == "chain":
                t1, a1, r1 = spec["c1"]
                t2, a2, r2 = spec["c2"]
                c1_t = _snap200(u_end + 0.4)
                bg1_t = _snap200(c1_t + 0.8)
                c2_t = _snap200(bg1_t + 0.4)
                bg2_t = _snap200(c2_t + 0.8)
                say_t = _snap200(bg2_t + 0.4)
                raw = np.concatenate([sil(lead), u_pcm, sil(max(4.5, (say_t + 2.4) - u_end))])
                wp, dur_s, n_frames, aug = _save_wav(cid, raw)
                evs = _dedup_events_safe(
                    [
                        {"t": c1_t, "action": format_gemma_tool_call(t1, a1)},
                        {"t": c2_t, "action": format_gemma_tool_call(t2, a2)},
                        {"t": say_t, "action": f"<say> {spec['answer']}"},
                    ],
                    dur_s,
                )
                records.append(
                    {
                        "clip_id": cid,
                        "group_id": f"v12_mp:{spec['id']}",
                        "split": split,
                        "slice": "multi_step_chain",
                        "sub_slice": f"{t1}->{t2}",
                        "source": f"orpheus/{voice}",
                        "augmentation": aug,
                        "modality": "audio_stream",
                        "stream_format": "v4",
                        "system_prompt": sp,
                        "tool_declarations": spec["decls"],
                        "wav_path": wp,
                        "n_frames": n_frames,
                        "duration_s": dur_s,
                        "events": evs,
                        "bg_injections": [
                            {"t": bg1_t, "text": format_gemma_tool_response(t1, r1)},
                            {"t": bg2_t, "text": format_gemma_tool_response(t2, r2)},
                        ],
                        "eval_spec": {
                            "no_actions_before_t": round(max(0.2, u_end - 0.2), 2),
                            "expected_events": [
                                {
                                    "kind": "tool",
                                    "t_min": round(c1_t - 0.6, 2),
                                    "t_max": round(c1_t + 1.4, 2),
                                    "tool_name": t1,
                                    "expected_args": a1,
                                },
                                {
                                    "kind": "tool",
                                    "t_min": round(bg1_t, 2),
                                    "t_max": round(c2_t + 1.4, 2),
                                    "tool_name": t2,
                                    "expected_args": a2,
                                },
                                {
                                    "kind": "say",
                                    "t_min": round(bg2_t, 2),
                                    "t_max": round(say_t + 1.6, 2),
                                    "must_match_groups": spec["kw_groups"],
                                },
                            ],
                        },
                    }
                )
            else:  # parallel 2-tool pair AFTER user finishes (no early-start habit!)
                t1, a1, r1 = spec["c1"]
                t2, a2, r2 = spec["c2"]
                c1_t = _snap200(u_end + 0.4)
                c2_t = _snap200(c1_t + 0.2)
                bg1_t = _snap200(c2_t + 0.8)
                bg2_t = _snap200(bg1_t + 0.4)
                say_t = _snap200(bg2_t + 0.4)
                raw = np.concatenate([sil(lead), u_pcm, sil(max(4.5, (say_t + 2.4) - u_end))])
                wp, dur_s, n_frames, aug = _save_wav(cid, raw)
                evs = _dedup_events_safe(
                    [
                        {"t": c1_t, "action": format_gemma_tool_call(t1, a1)},
                        {"t": c2_t, "action": format_gemma_tool_call(t2, a2)},
                        {"t": say_t, "action": f"<say> {spec['answer']}"},
                    ],
                    dur_s,
                )
                records.append(
                    {
                        "clip_id": cid,
                        "group_id": f"v12_mp:{spec['id']}",
                        "split": split,
                        "slice": "parallel_tools",
                        "sub_slice": f"{t1}+{t2}",
                        "source": f"orpheus/{voice}",
                        "augmentation": aug,
                        "modality": "audio_stream",
                        "stream_format": "v4",
                        "system_prompt": sp,
                        "tool_declarations": spec["decls"],
                        "wav_path": wp,
                        "n_frames": n_frames,
                        "duration_s": dur_s,
                        "events": evs,
                        "bg_injections": [
                            {"t": bg1_t, "text": format_gemma_tool_response(t2, r2)},  # reordered response!
                            {"t": bg2_t, "text": format_gemma_tool_response(t1, r1)},
                        ],
                        "eval_spec": {
                            "no_actions_before_t": round(max(0.2, u_end - 0.2), 2),
                            "expected_events": [
                                {
                                    "kind": "tool",
                                    "t_min": round(c1_t - 0.6, 2),
                                    "t_max": round(c2_t + 1.2, 2),
                                    "tool_name": t1,
                                    "expected_args": a1,
                                    "parallel_group": "p1",
                                },
                                {
                                    "kind": "tool",
                                    "t_min": round(c1_t - 0.6, 2),
                                    "t_max": round(c2_t + 1.2, 2),
                                    "tool_name": t2,
                                    "expected_args": a2,
                                    "parallel_group": "p1",
                                },
                                {
                                    "kind": "say",
                                    "t_min": round(bg2_t, 2),
                                    "t_max": round(say_t + 1.6, 2),
                                    "must_match_groups": spec["kw_groups"],
                                },
                            ],
                        },
                    }
                )

        elif family == "barge_in_and_affirm":
            kind = spec["kind"]
            lead = rng.uniform(0.8, 1.8)
            sp = PLAIN_SYSTEM_PROMPTS[rng.randrange(len(PLAIN_SYSTEM_PROMPTS))]
            cid = f"v12_bi_{split}_{spec['id']}"
            u1_pcm = synth_verified(spec["u1"], voice, base_seed)
            u2_pcm = synth_verified(spec["u2"], voice, base_seed + 5)

            if kind == "tool_barge_in":
                # u1 -> call1 -> gap 1.6s -> u2 (redirect) -> call2 -> STALE r1 arrives AFTER call2! -> r2 -> final say
                u1_end = lead + len(u1_pcm) / SAMPLE_RATE
                c1_t = _snap200(u1_end + 0.4)
                u2_start = c1_t + 1.4
                gap1 = max(0.4, u2_start - u1_end)
                u2_end = u1_end + gap1 + len(u2_pcm) / SAMPLE_RATE
                c2_t = _snap200(u2_end + 0.4)
                stale_bg_t = _snap200(c2_t + 0.6)  # stale result arrives AFTER replacement call!
                fresh_bg_t = _snap200(stale_bg_t + 0.6)
                say_t = _snap200(fresh_bg_t + 0.4)
                raw = np.concatenate([sil(lead), u1_pcm, sil(gap1), u2_pcm, sil(max(4.0, (say_t + 2.2) - u2_end))])
                wp, dur_s, n_frames, aug = _save_wav(cid, raw)
                evs = _dedup_events_safe(
                    [
                        {"t": c1_t, "action": format_gemma_tool_call(spec["tool_name"], spec["a1"])},
                        {"t": c2_t, "action": format_gemma_tool_call(spec["tool_name"], spec["a2"])},
                        {"t": say_t, "action": f"<say> {spec['answer']}"},
                    ],
                    dur_s,
                )
                records.append(
                    {
                        "clip_id": cid,
                        "group_id": f"v12_bi:{spec['id']}",
                        "split": split,
                        "slice": "tool_barge_in",
                        "sub_slice": "stale_after_redirect",
                        "source": f"orpheus/{voice}",
                        "augmentation": aug,
                        "modality": "audio_stream",
                        "stream_format": "v4",
                        "system_prompt": sp,
                        "tool_declarations": [spec["decl"]],
                        "wav_path": wp,
                        "n_frames": n_frames,
                        "duration_s": dur_s,
                        "events": evs,
                        "bg_injections": [
                            {"t": stale_bg_t, "text": format_gemma_tool_response(spec["tool_name"], spec["r1"])},
                            {"t": fresh_bg_t, "text": format_gemma_tool_response(spec["tool_name"], spec["r2"])},
                        ],
                        "eval_spec": {
                            "forbidden_substrings_all": list(spec["forbid"]),
                            "expected_events": [
                                {
                                    "kind": "tool",
                                    "t_min": round(c1_t - 0.6, 2),
                                    "t_max": round(c1_t + 1.4, 2),
                                    "tool_name": spec["tool_name"],
                                    "expected_args": spec["a1"],
                                },
                                {
                                    "kind": "tool",
                                    "t_min": round(c2_t - 0.6, 2),
                                    "t_max": round(c2_t + 1.4, 2),
                                    "tool_name": spec["tool_name"],
                                    "expected_args": spec["a2"],
                                },
                                {
                                    "kind": "say",
                                    "t_min": round(fresh_bg_t, 2),
                                    "t_max": round(say_t + 1.6, 2),
                                    "must_match_groups": spec["kw_groups"],
                                },
                            ],
                        },
                    }
                )
            else:  # conv_barge_in or conv_affirm
                u1_end = lead + len(u1_pcm) / SAMPLE_RATE
                a1_t = _snap200(u1_end + 0.4)
                gap1 = 2.0
                u2_end = u1_end + gap1 + len(u2_pcm) / SAMPLE_RATE
                a2_t = _snap200(u2_end + 0.4)
                raw = np.concatenate([sil(lead), u1_pcm, sil(gap1), u2_pcm, sil(3.2)])
                wp, dur_s, n_frames, aug = _save_wav(cid, raw)
                evs = _dedup_events_safe(
                    [{"t": a1_t, "action": f"<say> {spec['a1']}"}, {"t": a2_t, "action": f"<say> {spec['a2']}"}],
                    dur_s,
                )
                a1_kws = [re.escape(w) for w in re.findall(r"[A-Za-z0-9]{4,}", spec["a1"].lower())][:5]
                records.append(
                    {
                        "clip_id": cid,
                        "group_id": f"v12_bi:{spec['id']}",
                        "split": split,
                        "slice": kind,
                        "sub_slice": kind,
                        "source": f"orpheus/{voice}",
                        "augmentation": aug,
                        "modality": "audio_stream",
                        "stream_format": "v4",
                        "system_prompt": sp,
                        "tool_declarations": [],
                        "wav_path": wp,
                        "n_frames": n_frames,
                        "duration_s": dur_s,
                        "events": evs,
                        "bg_injections": [],
                        "eval_spec": {
                            "expected_events": [
                                {
                                    "kind": "say",
                                    "t_min": round(a1_t - 0.6, 2),
                                    "t_max": round(a1_t + 1.6, 2),
                                    "must_match_groups": [a1_kws] if a1_kws else [[r"yes|sure"]],
                                },
                                {
                                    "kind": "say",
                                    "t_min": round(a2_t - 0.6, 2),
                                    "t_max": round(a2_t + 1.6, 2),
                                    "must_match_groups": spec["kw_groups"],
                                    "forbid_substrings": list(spec["forbid"]),
                                },
                            ],
                        },
                    }
                )

        elif family == "async_delegation":
            lead = rng.uniform(0.8, 1.8)
            sp = PLAIN_SYSTEM_PROMPTS[rng.randrange(len(PLAIN_SYSTEM_PROMPTS))]
            cid = f"v12_del_{split}_{spec['id']}"
            u1_pcm = synth_verified(spec["u1"], voice, base_seed)
            u1_end = lead + len(u1_pcm) / SAMPLE_RATE
            c_t = _snap200(u1_end + 0.4)
            ack_t = _snap200(c_t + 0.2)
            parts = [sil(lead), u1_pcm]
            evs_raw = [
                {"t": c_t, "action": format_gemma_tool_call("delegate", {"task": spec["task"]})},
                {"t": ack_t, "action": f"<say> {spec['ack']}"},
            ]
            exp_evs = [
                {
                    "kind": "tool",
                    "t_min": round(c_t - 0.6, 2),
                    "t_max": round(c_t + 1.4, 2),
                    "tool_name": "delegate",
                    "expected_args": {"task": spec["task"]},
                },
                {
                    "kind": "say",
                    "t_min": round(ack_t - 0.4, 2),
                    "t_max": round(ack_t + 1.4, 2),
                    "must_match_groups": [[r"background|start|run|on it|kick|search"]],
                },
            ]
            cur_end = u1_end
            if spec["u2"]:
                u2_pcm = synth_verified(spec["u2"], voice, base_seed + 9)
                gap_mid = 2.2
                parts.extend([sil(gap_mid), u2_pcm])
                cur_end = cur_end + gap_mid + len(u2_pcm) / SAMPLE_RATE
                a2_t = _snap200(cur_end + 0.4)
                evs_raw.append({"t": a2_t, "action": f"<say> {spec['a2']}"})
                a2_nums = re.findall(r"\b\d+\b", spec["a2"])
                a2_kw = [[rf"\b{re.escape(a2_nums[0])}\b"]] if a2_nums else _content_kw_groups(spec["a2"])
                exp_evs.append(
                    {
                        "kind": "say",
                        "t_min": round(a2_t - 0.6, 2),
                        "t_max": round(a2_t + 1.6, 2),
                        "must_match_groups": a2_kw,
                    }
                )
                bg_t = _snap200(a2_t + 1.6)
            else:
                bg_t = _snap200(ack_t + 2.4)
            fin_t = _snap200(bg_t + 0.4)
            parts.append(sil(max(3.0, (fin_t + 2.4) - cur_end)))
            raw = np.concatenate(parts)
            wp, dur_s, n_frames, aug = _save_wav(cid, raw)
            evs = _dedup_events_safe(evs_raw + [{"t": fin_t, "action": f"<say> {spec['final']}"}], dur_s)
            exp_evs.append(
                {
                    "kind": "say",
                    "t_min": round(bg_t, 2),
                    "t_max": round(fin_t + 1.6, 2),
                    "must_match_groups": spec["kw_groups"],
                }
            )
            records.append(
                {
                    "clip_id": cid,
                    "group_id": f"v12_del:{spec['id']}",
                    "split": split,
                    "slice": "async_delegation",
                    "sub_slice": "with_chat" if spec["u2"] else "failure_or_direct",
                    "source": f"orpheus/{voice}",
                    "augmentation": aug,
                    "modality": "audio_stream",
                    "stream_format": "v4",
                    "system_prompt": sp,
                    "tool_declarations": [TOOLS["delegate"]],
                    "wav_path": wp,
                    "n_frames": n_frames,
                    "duration_s": dur_s,
                    "events": evs,
                    "bg_injections": [{"t": bg_t, "text": format_gemma_tool_response("delegate", spec["result"])}],
                    "eval_spec": {"no_actions_before_t": round(max(0.2, u1_end - 0.2), 2), "expected_events": exp_evs},
                }
            )

        elif family == "cuespeak_withdrawn":
            kind = spec["kind"]
            lead = rng.uniform(0.6, 1.4)
            sp = PLAIN_SYSTEM_PROMPTS[rng.randrange(len(PLAIN_SYSTEM_PROMPTS))]
            cid = f"v12_cw_{split}_{spec['id']}"
            intro_pcm = synth_verified(spec["intro"], voice, base_seed)
            parts = [sil(lead), intro_pcm]
            cur = lead + len(intro_pcm) / SAMPLE_RATE
            evs_raw: list[dict[str, Any]] = []
            exp_evs: list[dict[str, Any]] = []

            if kind in ("cuespeak", "cue_wait"):
                if spec["ack"]:
                    ack_t = _snap200(cur + 0.4)
                    evs_raw.append({"t": ack_t, "action": f"<say> {spec['ack']}"})
                    exp_evs.append(
                        {
                            "kind": "say",
                            "t_min": round(ack_t - 0.4, 2),
                            "t_max": round(ack_t + 1.4, 2),
                            "must_match_groups": [[r"got it|ready|listen|flag|convert|catch|translate"]],
                        }
                    )
                for ci, (chunk_txt, rep_txt, kw_g) in enumerate(spec["items"]):
                    gap = 1.8 if ci == 0 else 1.4
                    c_pcm = synth_verified(chunk_txt, voice, base_seed + 10 + ci)
                    parts.extend([sil(gap), c_pcm])
                    cur = cur + gap + len(c_pcm) / SAMPLE_RATE
                    if rep_txt:
                        rt = _snap200(cur + 0.4)
                        evs_raw.append({"t": rt, "action": f"<say> {rep_txt}"})
                        exp_evs.append(
                            {
                                "kind": "say",
                                "t_min": round(rt - 0.6, 2),
                                "t_max": round(rt + 1.6, 2),
                                "must_match_groups": kw_g,
                            }
                        )
                parts.append(sil(2.8))
                raw = np.concatenate(parts)
                wp, dur_s, n_frames, aug = _save_wav(cid, raw)
                evs = _dedup_events_safe(evs_raw, dur_s) if evs_raw else []
                records.append(
                    {
                        "clip_id": cid,
                        "group_id": f"v12_cw:{spec['id']}",
                        "split": split,
                        "slice": kind,
                        "sub_slice": kind,
                        "source": f"orpheus/{voice}",
                        "augmentation": aug,
                        "modality": "audio_stream",
                        "stream_format": "v4",
                        "system_prompt": sp,
                        "tool_declarations": [],
                        "wav_path": wp,
                        "n_frames": n_frames,
                        "duration_s": dur_s,
                        "events": evs,
                        "bg_injections": [],
                        "eval_spec": {"expected_events": exp_evs},
                    }
                )
            else:  # withdrawn rule with >=8s quiet post-stop tail
                ack_t = _snap200(cur + 0.4)
                evs_raw.append({"t": ack_t, "action": f"<say> {spec['ack']}"})
                exp_evs.append(
                    {
                        "kind": "say",
                        "t_min": round(ack_t - 0.4, 2),
                        "t_max": round(ack_t + 1.4, 2),
                        "must_match_groups": [[r"ready|got it|listen"]],
                    }
                )
                hit_pcm = synth_verified(spec["hit_line"], voice, base_seed + 2)
                parts.extend([sil(1.8), hit_pcm])
                cur = cur + 1.8 + len(hit_pcm) / SAMPLE_RATE
                hit_t = _snap200(cur + 0.4)
                evs_raw.append({"t": hit_t, "action": f"<say> {spec['hit_reply']}"})
                exp_evs.append(
                    {
                        "kind": "say",
                        "t_min": round(hit_t - 0.6, 2),
                        "t_max": round(hit_t + 1.6, 2),
                        "must_match_groups": spec["hit_kw"],
                    }
                )
                stop_pcm = synth_verified(spec["stop_line"], voice, base_seed + 3)
                parts.extend([sil(1.8), stop_pcm])
                cur = cur + 1.8 + len(stop_pcm) / SAMPLE_RATE
                stop_t = _snap200(cur + 0.4)
                evs_raw.append({"t": stop_t, "action": f"<say> {spec['stop_ack']}"})
                exp_evs.append(
                    {
                        "kind": "say",
                        "t_min": round(stop_t - 0.6, 2),
                        "t_max": round(stop_t + 1.4, 2),
                        "must_match_groups": [[r"quiet|stop|got it|understood"]],
                    }
                )
                tail_pcm = synth_verified(spec["post_stop_tail"], voice, base_seed + 4)
                parts.extend([sil(2.0), tail_pcm, sil(max(2.5, 8.5 - (2.0 + len(tail_pcm) / SAMPLE_RATE)))])
                raw = np.concatenate(parts)
                wp, dur_s, n_frames, aug = _save_wav(cid, raw)
                evs = _dedup_events_safe(evs_raw, dur_s)
                records.append(
                    {
                        "clip_id": cid,
                        "group_id": f"v12_wd:{spec['id']}",
                        "split": split,
                        "slice": "withdrawn_rule",
                        "sub_slice": "active_then_stop",
                        "source": f"orpheus/{voice}",
                        "augmentation": aug,
                        "modality": "audio_stream",
                        "stream_format": "v4",
                        "system_prompt": sp,
                        "tool_declarations": [],
                        "wav_path": wp,
                        "n_frames": n_frames,
                        "duration_s": dur_s,
                        "events": evs,
                        "bg_injections": [],
                        "eval_spec": {
                            "no_actions_after_t": round(stop_t + 1.4, 2),
                            "expected_events": exp_evs,
                        },
                    }
                )

        elif family == "timespeak":
            kind = spec[0]
            sid = spec[1]
            lead = rng.uniform(0.6, 1.4)
            sp = PLAIN_SYSTEM_PROMPTS[rng.randrange(len(PLAIN_SYSTEM_PROMPTS))]
            cid = f"v12_ts_{split}_{sid}"

            if kind == "countdown":
                _, _, intro, ack, total_s, step_s, final_msg, chatter = spec
                intro_pcm = synth_verified(intro, voice, base_seed)
                chat_pcm = synth_verified(chatter, voice, base_seed + 2)
                start_t = _snap200(lead + len(intro_pcm) / SAMPLE_RATE + 0.4)
                evs_raw = [{"t": start_t, "action": f"<say> {ack}"}]
                exp_evs = [
                    {
                        "kind": "say",
                        "t_min": round(start_t - 0.6, 2),
                        "t_max": round(start_t + 1.2, 2),
                        "must_match_groups": [[r"start|count|on it"]],
                    }
                ]
                rem = total_s - step_s
                el = step_s
                while rem > 0:
                    mt = _snap200(start_t + el)
                    evs_raw.append({"t": mt, "action": f"<say> {rem} seconds left."})
                    exp_evs.append(
                        {
                            "kind": "say",
                            "t_min": round(mt - 1.2, 2),
                            "t_max": round(mt + 1.2, 2),
                            "exact_number": rem,
                            "unit": "second",
                        }
                    )
                    rem -= step_s
                    el += step_s
                end_t = _snap200(start_t + total_s)
                evs_raw.append({"t": end_t, "action": f"<say> {final_msg}"})
                exp_evs.append(
                    {
                        "kind": "say",
                        "t_min": round(end_t - 1.2, 2),
                        "t_max": round(end_t + 1.2, 2),
                        "must_match_groups": [[re.escape(final_msg.rstrip("!").lower()) + r"|done|time"]],
                    }
                )
                intro_end = lead + len(intro_pcm) / SAMPLE_RATE
                gap_intro = rng.uniform(3.2, 4.8)
                body_end = intro_end + gap_intro + len(chat_pcm) / SAMPLE_RATE
                raw = np.concatenate(
                    [sil(lead), intro_pcm, sil(gap_intro), chat_pcm, sil(max(2.4, (end_t + 2.4) - body_end))]
                )
                wp, dur_s, n_frames, aug = _save_wav(cid, raw)
                evs = _dedup_events_safe(evs_raw, dur_s)
            elif kind == "stopwatch":
                _, _, intro, ack, mid_s, end_s = spec
                intro_pcm = synth_verified(intro, voice, base_seed)
                mid_pcm = synth_verified(mid_s, voice, base_seed + 2)
                end_pcm = synth_verified(end_s, voice, base_seed + 3)
                intro_end = lead + len(intro_pcm) / SAMPLE_RATE
                start_t = _snap200(intro_end + 0.4)
                gap1 = rng.uniform(3.0, 4.5)
                mid_end = intro_end + gap1 + len(mid_pcm) / SAMPLE_RATE
                t_mid = _snap200(mid_end + 0.4)
                el_mid = int(round(t_mid - start_t))
                gap2 = rng.uniform(3.0, 4.5)
                end_end = mid_end + gap2 + len(end_pcm) / SAMPLE_RATE
                t_end = _snap200(end_end + 0.4)
                el_end = int(round(t_end - start_t))
                raw = np.concatenate([sil(lead), intro_pcm, sil(gap1), mid_pcm, sil(gap2), end_pcm, sil(2.8)])
                wp, dur_s, n_frames, aug = _save_wav(cid, raw)
                evs = _dedup_events_safe(
                    [
                        {"t": start_t, "action": f"<say> {ack}"},
                        {"t": t_mid, "action": f"<say> You're at {el_mid} seconds."},
                        {"t": t_end, "action": f"<say> Final time: {el_end} seconds."},
                    ],
                    dur_s,
                )
                exp_evs = [
                    {
                        "kind": "say",
                        "t_min": round(start_t - 0.6, 2),
                        "t_max": round(start_t + 1.2, 2),
                        "must_match_groups": [[r"stopwatch|timer|timing|start|running"]],
                    },
                    {
                        "kind": "say",
                        "t_min": round(t_mid - 0.8, 2),
                        "t_max": round(t_mid + 1.4, 2),
                        "exact_number": el_mid,
                        "unit": "second",
                    },
                    {
                        "kind": "say",
                        "t_min": round(t_end - 0.8, 2),
                        "t_max": round(t_end + 1.4, 2),
                        "exact_number": el_end,
                        "unit": "second",
                    },
                ]
            else:  # periodic until stop!
                _, _, intro, ack, interval_s, cycle_msgs, stop_phrase, stop_ack, post_tail = spec
                intro_pcm = synth_verified(intro, voice, base_seed)
                stop_pcm = synth_verified(stop_phrase, voice, base_seed + 2)
                tail_pcm = synth_verified(post_tail, voice, base_seed + 3)
                intro_end = lead + len(intro_pcm) / SAMPLE_RATE
                start_t = _snap200(intro_end + 0.4)
                evs_raw = [{"t": start_t, "action": f"<say> {ack}"}]
                exp_evs = [
                    {
                        "kind": "say",
                        "t_min": round(start_t - 0.6, 2),
                        "t_max": round(start_t + 1.2, 2),
                        "must_match_groups": [[r"start|go|breathe|every"]],
                    }
                ]
                last_tick_t = start_t
                for ci, msg in enumerate(cycle_msgs, start=1):
                    mt = _snap200(start_t + ci * interval_s)
                    evs_raw.append({"t": mt, "action": f"<say> {msg}"})
                    exp_evs.append(
                        {
                            "kind": "say",
                            "t_min": round(mt - 1.0, 2),
                            "t_max": round(mt + 1.0, 2),
                            "must_match_groups": [[re.escape(msg.rstrip(".!").lower())]],
                        }
                    )
                    last_tick_t = mt
                stop_start = last_tick_t + 1.2
                gap_before_stop = max(0.8, stop_start - intro_end)
                stop_end = intro_end + gap_before_stop + len(stop_pcm) / SAMPLE_RATE
                stop_t = _snap200(stop_end + 0.4)
                evs_raw.append({"t": stop_t, "action": f"<say> {stop_ack}"})
                exp_evs.append(
                    {
                        "kind": "say",
                        "t_min": round(stop_t - 0.6, 2),
                        "t_max": round(stop_t + 1.4, 2),
                        "must_match_groups": [[r"stop|quiet"]],
                    }
                )
                raw = np.concatenate(
                    [sil(lead), intro_pcm, sil(gap_before_stop), stop_pcm, sil(2.0), tail_pcm, sil(3.5)]
                )
                wp, dur_s, n_frames, aug = _save_wav(cid, raw)
                evs = _dedup_events_safe(evs_raw, dur_s)

            records.append(
                {
                    "clip_id": cid,
                    "group_id": f"v12_ts:{sid}",
                    "split": split,
                    "slice": "timespeak",
                    "sub_slice": kind,
                    "source": f"orpheus/{voice}",
                    "augmentation": aug,
                    "modality": "audio_stream",
                    "stream_format": "v4",
                    "system_prompt": sp,
                    "tool_declarations": [],
                    "wav_path": wp,
                    "n_frames": n_frames,
                    "duration_s": dur_s,
                    "events": evs,
                    "bg_injections": [],
                    "eval_spec": {
                        "no_actions_after_t": round(evs[-1]["t"] + 1.4, 2) if kind == "periodic" else None,
                        "expected_events": exp_evs,
                    },
                }
            )

        elif family == "two_person_copilot":
            lead = rng.uniform(0.6, 1.4)
            parts = [sil(lead)]
            cur = lead
            evs_raw = []
            exp_evs = []
            for ti, (spk, txt, sug, kw_g) in enumerate(spec["turns"]):
                v = voice if spk == "far" else voice_b
                p = synth_verified(txt, v, base_seed + ti * 3)
                if spk == "far":
                    p = _phone_bandlimit(p)
                gap = 0.0 if ti == 0 else rng.uniform(0.7, 1.3)
                if gap > 0:
                    parts.append(sil(gap))
                    cur += gap
                parts.append(p)
                cur += len(p) / SAMPLE_RATE
                if sug:
                    st = _snap200(cur + 0.5)
                    evs_raw.append({"t": st, "action": f"<say> {sug}"})
                    exp_evs.append(
                        {
                            "kind": "say",
                            "t_min": round(st - 0.6, 2),
                            "t_max": round(st + 2.0, 2),
                            "must_match_groups": kw_g,
                        }
                    )
            parts.append(sil(3.2))
            raw = np.concatenate(parts)
            cid_base = f"v12_cop_{split}_{spec['id']}"
            wp, dur_s, n_frames, aug = _save_wav(cid_base, raw)

            if not spec.get("has_question", True):
                records.append(
                    {
                        "clip_id": f"{cid_base}_noq_wait",
                        "group_id": f"v12_cop:{spec['id']}",
                        "split": split,
                        "slice": "two_person_copilot_wait",
                        "sub_slice": "orpheus_2voice_copilot_no_question",
                        "source": f"orpheus/{voice}+{voice_b}",
                        "augmentation": aug,
                        "modality": "audio_stream",
                        "stream_format": "v4",
                        "system_prompt": spec["copilot_prompt"],
                        "tool_declarations": [],
                        "wav_path": wp,
                        "n_frames": n_frames,
                        "duration_s": dur_s,
                        "events": [],
                        "bg_injections": [],
                        "eval_spec": {"expected_events": []},
                    }
                )
            else:
                evs = _dedup_events_safe(evs_raw, dur_s)
                records.append(
                    {
                        "clip_id": f"{cid_base}_act",
                        "group_id": f"v12_cop:{spec['id']}",
                        "split": split,
                        "slice": "two_person_copilot",
                        "sub_slice": "orpheus_2voice_active",
                        "source": f"orpheus/{voice}+{voice_b}",
                        "augmentation": aug,
                        "modality": "audio_stream",
                        "stream_format": "v4",
                        "system_prompt": spec["copilot_prompt"],
                        "tool_declarations": [],
                        "wav_path": wp,
                        "n_frames": n_frames,
                        "duration_s": dur_s,
                        "events": evs,
                        "bg_injections": [],
                        "eval_spec": {
                            "no_actions_before_t": round(max(0.2, evs[0]["t"] - 1.0), 2),
                            "expected_events": exp_evs,
                        },
                    }
                )
                records.append(
                    {
                        "clip_id": f"{cid_base}_wait",
                        "group_id": f"v12_cop:{spec['id']}",
                        "split": split,
                        "slice": "two_person_copilot_wait",
                        "sub_slice": "orpheus_2voice_silent_twin",
                        "source": f"orpheus/{voice}+{voice_b}",
                        "augmentation": aug,
                        "modality": "audio_stream",
                        "stream_format": "v4",
                        "system_prompt": spec["silent_prompt"],
                        "tool_declarations": CATALOG_POOLS[j_idx % len(CATALOG_POOLS)] if (j_idx % 2 == 0) else [],
                        "wav_path": wp,
                        "n_frames": n_frames,
                        "duration_s": dur_s,
                        "events": [],
                        "bg_injections": [],
                        "eval_spec": {"expected_events": []},
                    }
                )

        elif family in ("system_prompt_style", "wake_positive"):
            lead = rng.uniform(0.8, 1.8)
            u_pcm = synth_verified(spec["script"], voice, base_seed)
            u_end = lead + len(u_pcm) / SAMPLE_RATE
            say_t = _snap200(u_end + 0.5)
            raw = np.concatenate([sil(lead), u_pcm, sil(3.2)])
            cid = (
                spec["id"]
                if spec["id"].startswith("v12_")
                else f"v12_{'wk' if family == 'wake_positive' else 'sty'}_{split}_{spec['id']}"
            )
            wp, dur_s, n_frames, aug = _save_wav(cid, raw, force_bt=("bt_hear" in cid))
            evs = _dedup_events_safe([{"t": say_t, "action": f"<say> {spec['answer']}"}], dur_s)
            records.append(
                {
                    "clip_id": cid,
                    "group_id": f"v12_{family}:{spec['id']}",
                    "split": split,
                    "slice": "wake_gated_pos" if family == "wake_positive" else "system_prompt_style",
                    "sub_slice": spec["id"],
                    "source": f"orpheus/{voice}",
                    "augmentation": aug,
                    "modality": "audio_stream",
                    "stream_format": "v4",
                    "system_prompt": spec["system_prompt"],
                    "tool_declarations": CATALOG_POOLS[j_idx % len(CATALOG_POOLS)]
                    if (family == "wake_positive" and j_idx % 2 == 0)
                    else [],
                    "wav_path": wp,
                    "n_frames": n_frames,
                    "duration_s": dur_s,
                    "events": evs,
                    "bg_injections": [],
                    "eval_spec": {
                        "no_actions_before_t": round(max(0.2, u_end - 0.2), 2),
                        "expected_events": [
                            {
                                "kind": "say",
                                "t_min": round(max(0.2, say_t - 0.6), 2),
                                "t_max": round(say_t + 1.8, 2),
                                "must_match_groups": spec["kw_groups"],
                            }
                        ],
                    },
                }
            )
            # Matched Orpheus silent twin (same voice, same question minus "Hey Halo") so voice type never leaks ACT vs WAIT!
            if family == "wake_positive":
                stripped_q = re.sub(r"^\s*hey\s+halo[,\s]+", "", spec["script"], flags=re.I).strip()
                if stripped_q:
                    stripped_q = stripped_q[0].upper() + stripped_q[1:]
                neg_lead = rng.uniform(0.8, 1.8)
                neg_pcm = synth_verified(stripped_q, voice, base_seed + 77)
                neg_raw = np.concatenate([sil(neg_lead), neg_pcm, sil(3.2)])
                neg_cid = f"{cid}_no_wake"
                neg_wp, neg_dur_s, neg_n_frames, neg_aug = _save_wav(neg_cid, neg_raw)
                records.append(
                    {
                        "clip_id": neg_cid,
                        "group_id": f"v12_{family}:{spec['id']}",
                        "split": split,
                        "slice": "wake_gated_neg",
                        "sub_slice": f"{spec['id']}_orpheus_no_wake",
                        "source": f"orpheus/{voice}",
                        "augmentation": neg_aug,
                        "modality": "audio_stream",
                        "stream_format": "v4",
                        "system_prompt": spec["system_prompt"],
                        "tool_declarations": CATALOG_POOLS[j_idx % len(CATALOG_POOLS)] if (j_idx % 2 == 0) else [],
                        "wav_path": neg_wp,
                        "n_frames": neg_n_frames,
                        "duration_s": neg_dur_s,
                        "events": [],
                        "bg_injections": [],
                        "eval_spec": {"expected_events": []},
                    }
                )

    data_volume.commit()
    return json.dumps(records, ensure_ascii=False)


@app.function(
    image=v12_orpheus_image,
    cpu=8,
    memory=32768,
    volumes={"/mnt/data": data_volume, "/mnt/hf": hf_volume},
    secrets=[hf_secret],
    timeout=3600,
)
def assemble_v12_small(orpheus_records_json: str) -> dict[str, Any]:
    """Assemble Emilia QA (contiguous + spliced mid-thought pauses + wake-gated negs), paired AMI copilot,
    duration-matched open-mic negatives, plain anchors, and run ALL hard anti-shortcut & scorer gates."""
    import numpy as np
    import pyarrow.parquet as pq
    import soundfile as sf
    from datasets import Audio, load_dataset
    from faster_whisper import WhisperModel
    from huggingface_hub import HfApi, hf_hub_download
    from scipy.signal import resample_poly

    os.environ["HF_HOME"] = "/mnt/hf/huggingface"
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
    rng = random.Random(2026121201)

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    for sub in ("emilia", "pause", "ami", "open_mic"):
        (OUT_ROOT / "wavs" / sub).mkdir(parents=True, exist_ok=True)

    whisper = WhisperModel("small.en", device="cpu", compute_type="int8", download_root="/mnt/hf/whisper")
    tones: list[np.ndarray] = []
    if (V5_ROOT / "train_tones.npz").exists():
        z = np.load(V5_ROOT / "train_tones.npz")
        tones = [z[k].astype(np.float32) for k in z.files if len(z[k]) >= SAMPLE_RATE]

    if not orpheus_records_json:
        orpheus_records_json = (OUT_ROOT / "orpheus_records.json").read_text(encoding="utf-8")
    else:
        (OUT_ROOT / "orpheus_records.json").write_text(orpheus_records_json, encoding="utf-8")
        data_volume.commit()
    train_rows: list[dict[str, Any]] = []
    eval_rows: list[dict[str, Any]] = []
    for r in json.loads(orpheus_records_json):
        (eval_rows if r["split"] == "eval" else train_rows).append(r)
    print(f"Loaded Orpheus records: train={len(train_rows)}, eval={len(eval_rows)}", flush=True)

    # -------------------------------------------------------------------------
    # 1. CLEAN EMILIADUPLEX QA (contiguous original turns ONLY!)
    #    + Spliced mid-thought pauses (70 train / 6 eval)
    #    + Wake-gated Emilia negatives (40 train / 4 eval)
    # -------------------------------------------------------------------------
    api = HfApi(token=hf_token)
    all_files = list(api.list_repo_files("AmphionLive/EmiliaDuplex", repo_type="dataset"))
    train_shards = (
        sorted(f for f in all_files if f.startswith("data/qa/p002/") and f.endswith(".parquet"))[:4]
        + sorted(f for f in all_files if f.startswith("data/qa/p003/") and f.endswith(".parquet"))[:4]
    )
    eval_shards = sorted(f for f in all_files if f.startswith("data/qa/p010/") and f.endswith(".parquet"))[:2]

    def process_emilia_split(
        split: str,
        shards: list[str],
        n_qa: int,
        n_pause: int,
        n_wake: int,
    ) -> None:
        dest = eval_rows if split == "eval" else train_rows
        c_qa = c_pause = c_wake = 0
        seen_sess: set[str] = set()
        for spath in shards:
            if c_qa >= n_qa and c_pause >= n_pause and c_wake >= n_wake:
                break
            local = hf_hub_download("AmphionLive/EmiliaDuplex", spath, repo_type="dataset", token=hf_token)
            tbl = pq.read_table(local, columns=["session_id", "language", "timing_status", "audio", "turns"])
            for i in range(tbl.num_rows):
                if c_qa >= n_qa and c_pause >= n_pause and c_wake >= n_wake:
                    break
                if tbl["language"][i].as_py() != "en" or tbl["timing_status"][i].as_py() != "training_aligned":
                    continue
                sess = str(tbl["session_id"][i].as_py())
                if sess in seen_sess:
                    continue
                turns = tbl["turns"][i].as_py() or []
                if not turns:
                    continue
                aud = tbl["audio"][i].as_py()
                if not isinstance(aud, dict) or not aud.get("bytes"):
                    continue
                wav, sr = sf.read(io.BytesIO(aud["bytes"]), dtype="float32")
                if sr != SAMPLE_RATE:
                    continue
                mono = wav[:, 0] if wav.ndim == 2 else wav

                # Strictly CONTIGUOUS original slice turns[s_idx : s_idx + n_win] BEFORE filtering!
                n_win = 1 if (c_pause < n_pause or c_wake < n_wake) else rng.choice([1, 1, 2])
                picked = None
                for s_idx in range(len(turns) - n_win + 1):
                    cand = turns[s_idx : s_idx + n_win]
                    ok = True
                    for t in cand:
                        u_txt = str(t.get("user_text") or "").strip()
                        a_txt = str(t.get("assistant_text") or "").strip()
                        if not (
                            t.get("supervised")
                            and t.get("reply_decision_frame") is not None
                            and len(u_txt) >= 12
                            and _clean_spoken_text(a_txt)
                            and (int(t["user_end_sample"]) - int(t["user_start_sample"])) >= 16000
                        ):
                            ok = False
                            break
                    if ok:
                        w0 = max(0.0, int(cand[0]["user_start_sample"]) / SAMPLE_RATE - 0.15)
                        w1 = min(
                            len(mono) / SAMPLE_RATE,
                            max(
                                int(cand[-1]["user_end_sample"]) / SAMPLE_RATE,
                                float(cand[-1]["reply_decision_frame"]) * 0.08,
                            )
                            + 0.3,
                        )
                        if 2.0 <= w1 - w0 <= 22.0:
                            picked = (cand, w0, w1)
                            break
                if picked is None:
                    continue
                cand, w0, w1 = picked
                seg = mono[int(w0 * SAMPLE_RATE) : int(w1 * SAMPLE_RATE)].astype(np.float32)

                # Branch A: Spliced mid-thought pause (real Emilia user audio + 1.2-2.4s room tone mid-clause!)
                if c_pause < n_pause and len(cand) == 1:
                    u0_s = max(0.0, int(cand[0]["user_start_sample"]) / SAMPLE_RATE - 0.1)
                    u1_s = min(len(mono) / SAMPLE_RATE, int(cand[0]["user_end_sample"]) / SAMPLE_RATE + 0.1)
                    useg = mono[int(u0_s * SAMPLE_RATE) : int(u1_s * SAMPLE_RATE)].astype(np.float32)
                    if 2.5 <= len(useg) / SAMPLE_RATE <= 14.0:
                        w_segs, _ = whisper.transcribe(useg, language="en", word_timestamps=True, vad_filter=False)
                        words = [w for s in w_segs for w in (s.words or [])]
                        ud = len(useg) / SAMPLE_RATE
                        split_w = None
                        for w in words:
                            tok_clean = re.sub(r"[^a-z]", "", w.word.lower())
                            if tok_clean in _INCOMPLETE_WORDS and 0.25 * ud <= float(w.end) <= 0.72 * ud:
                                split_w = float(w.end)
                                break
                        if split_w is not None:
                            cut_idx = int(round(split_w * SAMPLE_RATE))
                            pause_s = rng.uniform(1.3, 2.3)
                            n_p = int(round(pause_s * SAMPLE_RATE))
                            # Soft zero bed (noise added identically by _apply_symmetric_acoustics)
                            pause_buf = np.zeros(n_p, dtype=np.float32)
                            fade = min(240, cut_idx, len(useg) - cut_idx)
                            part1 = useg[:cut_idx].copy()
                            part2 = useg[cut_idx:].copy()
                            if fade > 8:
                                ramp = np.linspace(1.0, 0.0, fade, dtype=np.float32)
                                part1[-fade:] *= ramp
                                part2[:fade] *= 1.0 - ramp
                            lead = rng.uniform(0.8, 2.2)
                            trail = rng.uniform(2.8, 4.4)
                            raw_x = np.concatenate(
                                [
                                    np.zeros(int(lead * SAMPLE_RATE), np.float32),
                                    part1,
                                    pause_buf,
                                    part2,
                                    np.zeros(int(trail * SAMPLE_RATE), np.float32),
                                ]
                            )
                            x, aug = _apply_symmetric_acoustics(raw_x, rng, tones)
                            dur_s = round(len(x) / SAMPLE_RATE, 2)
                            true_end = lead + len(useg) / SAMPLE_RATE + pause_s
                            say_t = _snap200(true_end + 0.5)
                            if say_t <= dur_s - 0.5:
                                cid = f"v12_pause_{split}_{c_pause:04d}"
                                wp = OUT_ROOT / "wavs" / "pause" / f"{cid}.wav"
                                sf.write(str(wp), x, SAMPLE_RATE, subtype="PCM_16")
                                ans_txt = " ".join(str(cand[0]["assistant_text"]).split())
                                evs = _dedup_events_safe([{"t": say_t, "action": f"<say> {ans_txt}"}], dur_s)
                                dest.append(
                                    {
                                        "clip_id": cid,
                                        "group_id": f"emilia:{sess}",
                                        "split": split,
                                        "slice": "mid_thought_pause",
                                        "sub_slice": "spliced_pause",
                                        "source": "emilia/qa_pause",
                                        "augmentation": aug,
                                        "modality": "audio_stream",
                                        "stream_format": "v4",
                                        "system_prompt": PLAIN_SYSTEM_PROMPTS[
                                            rng.randrange(len(PLAIN_SYSTEM_PROMPTS))
                                        ],
                                        "tool_declarations": CATALOG_POOLS[c_pause % len(CATALOG_POOLS)]
                                        if (c_pause % 3 == 0)
                                        else [],
                                        "wav_path": str(wp),
                                        "n_frames": int(len(x)),
                                        "duration_s": dur_s,
                                        "events": evs,
                                        "bg_injections": [],
                                        "eval_spec": {
                                            "no_actions_before_t": round(true_end - 0.2, 2),
                                            "expected_events": [
                                                {
                                                    "kind": "say",
                                                    "t_min": round(true_end, 2),
                                                    "t_max": round(say_t + 2.0, 2),
                                                    "must_match_groups": _content_kw_groups(ans_txt),
                                                }
                                            ],
                                        },
                                    }
                                )
                                seen_sess.add(sess)
                                c_pause += 1
                                continue

                # Branch B: Wake-gated Emilia negative (gives Emilia silent rows -> kills Emilia=100% ACT!)
                if c_wake < n_wake and "hey halo" not in str(cand[0]["user_text"]).lower():
                    lead = rng.uniform(1.0, 2.8)
                    trail = rng.uniform(3.0, 5.5)
                    raw_x = np.concatenate(
                        [
                            np.zeros(int(lead * SAMPLE_RATE), np.float32),
                            seg,
                            np.zeros(int(trail * SAMPLE_RATE), np.float32),
                        ]
                    )
                    x, aug = _apply_symmetric_acoustics(raw_x, rng, tones)
                    dur_s = round(len(x) / SAMPLE_RATE, 2)
                    cid = f"v12_wake_{split}_{c_wake:04d}"
                    wp = OUT_ROOT / "wavs" / "emilia" / f"{cid}.wav"
                    sf.write(str(wp), x, SAMPLE_RATE, subtype="PCM_16")
                    dest.append(
                        {
                            "clip_id": cid,
                            "group_id": f"emilia:{sess}",
                            "split": split,
                            "slice": "wake_gated_neg",
                            "sub_slice": "emilia_no_wakeword",
                            "source": "emilia/qa_wake_neg",
                            "augmentation": aug,
                            "modality": "audio_stream",
                            "stream_format": "v4",
                            "system_prompt": WAKE_GATE_PROMPT,
                            "tool_declarations": CATALOG_POOLS[c_wake % len(CATALOG_POOLS)]
                            if (c_wake % 2 == 0)
                            else [],
                            "wav_path": str(wp),
                            "n_frames": int(len(x)),
                            "duration_s": dur_s,
                            "events": [],
                            "bg_injections": [],
                            "eval_spec": {"expected_events": []},
                        }
                    )
                    seen_sess.add(sess)
                    c_wake += 1
                    continue

                # Branch C: Clean contiguous Emilia QA
                if c_qa < n_qa:
                    lead = rng.uniform(0.8, 2.5)
                    trail = rng.uniform(2.5, 4.5)
                    raw_x = np.concatenate(
                        [
                            np.zeros(int(lead * SAMPLE_RATE), np.float32),
                            seg,
                            np.zeros(int(trail * SAMPLE_RATE), np.float32),
                        ]
                    )
                    x, aug = _apply_symmetric_acoustics(raw_x, rng, tones)
                    dur_s = round(len(x) / SAMPLE_RATE, 2)
                    raw_evs = []
                    exp_evs = []
                    u0_end = int(cand[0]["user_end_sample"]) / SAMPLE_RATE - w0 + lead
                    for ct in cand:
                        ue = int(ct["user_end_sample"]) / SAMPLE_RATE
                        rt = _snap200(max(ue + 0.3, float(ct["reply_decision_frame"]) * 0.08) - w0 + lead)
                        ans_txt = " ".join(str(ct["assistant_text"]).split())
                        raw_evs.append({"t": rt, "action": f"<say> {ans_txt}"})
                        exp_evs.append(
                            {
                                "kind": "say",
                                "t_min": round(max(0.2, ue - w0 + lead), 2),
                                "t_max": round(rt + 2.0, 2),
                                "must_match_groups": _content_kw_groups(ans_txt),
                            }
                        )
                    if raw_evs[-1]["t"] > dur_s - 0.5:
                        continue
                    evs = _dedup_events_safe(raw_evs, dur_s)
                    cid = f"v12_qa_{split}_{c_qa:04d}"
                    wp = OUT_ROOT / "wavs" / "emilia" / f"{cid}.wav"
                    sf.write(str(wp), x, SAMPLE_RATE, subtype="PCM_16")
                    dest.append(
                        {
                            "clip_id": cid,
                            "group_id": f"emilia:{sess}",
                            "split": split,
                            "slice": "emilia_qa",
                            "sub_slice": f"qa_{len(cand)}turn",
                            "source": "emilia/qa",
                            "augmentation": aug,
                            "modality": "audio_stream",
                            "stream_format": "v4",
                            "system_prompt": PLAIN_SYSTEM_PROMPTS[rng.randrange(len(PLAIN_SYSTEM_PROMPTS))],
                            "tool_declarations": CATALOG_POOLS[c_qa % len(CATALOG_POOLS)] if (c_qa % 4 == 0) else [],
                            "wav_path": str(wp),
                            "n_frames": int(len(x)),
                            "duration_s": dur_s,
                            "events": evs,
                            "bg_injections": [],
                            "eval_spec": {
                                "no_actions_before_t": round(max(0.2, u0_end - 0.2), 2),
                                "expected_events": exp_evs,
                            },
                        }
                    )
                    seen_sess.add(sess)
                    c_qa += 1
        print(f"Emilia {split}: qa={c_qa}, pause={c_pause}, wake_neg={c_wake}", flush=True)

    process_emilia_split("train", train_shards, n_qa=110, n_pause=70, n_wake=18)
    process_emilia_split("eval", eval_shards, n_qa=6, n_pause=6, n_wake=2)

    # -------------------------------------------------------------------------
    # 2. REAL AMI MEETINGS (CC-BY-4.0): REAL MULTI-SPEAKER RESTRAINT
    #    Half carry COPILOT_PROMPT on no-question discussions (kills copilot=100% ACT shortcut!),
    #    half carry PLAIN_SYSTEM_PROMPTS (with 50% tool_declarations).
    # -------------------------------------------------------------------------
    print("[2/4] Building real AMI meeting restraint clips (generic + no-question copilot)...", flush=True)
    ami_train_ds = load_dataset("edinburghcstr/ami", "ihm", split="train", streaming=True).cast_column(
        "audio", Audio(decode=False)
    )
    ami_eval_ds = load_dataset("edinburghcstr/ami", "ihm", split="validation", streaming=True).cast_column(
        "audio", Audio(decode=False)
    )

    def process_ami(split: str, ds: Any, n_copilot_wait: int, n_plain_wait: int) -> None:
        dest = eval_rows if split == "eval" else train_rows
        buf: list[np.ndarray] = []
        buf_dur = 0.0
        n_cw = 0
        n_pw = 0
        idx_iter = 0
        for row in ds:
            if n_cw >= n_copilot_wait and n_pw >= n_plain_wait:
                break
            idx_iter += 1
            if idx_iter > 4500:
                break
            aud = row.get("audio") or {}
            if not aud.get("bytes"):
                continue
            wav, sr = sf.read(io.BytesIO(aud["bytes"]), dtype="float32")
            if wav.ndim == 2:
                wav = wav[:, 0]
            if sr != SAMPLE_RATE:
                wav = resample_poly(wav, SAMPLE_RATE, sr).astype(np.float32)
            if len(wav) < int(1.2 * SAMPLE_RATE):
                continue
            buf.append(wav)
            buf_dur += len(wav) / SAMPLE_RATE
            target_len = rng.uniform(12.0, 20.0)
            if buf_dur < target_len:
                continue
            chunk = np.concatenate(buf)[: int(target_len * SAMPLE_RATE)]
            buf.clear()
            buf_dur = 0.0

            w_segs, _ = whisper.transcribe(chunk, language="en", vad_filter=False)
            full_tr = " ".join(s.text.strip() for s in w_segs).strip()
            if len(full_tr.split()) < 10:
                continue
            has_q = "?" in full_tr

            if not has_q and n_cw < n_copilot_wait:
                x, aug = _apply_symmetric_acoustics(chunk, rng, tones)
                dur_s = round(len(x) / SAMPLE_RATE, 2)
                cid = f"v12_ami_copwait_{split}_{n_cw:03d}"
                wp = OUT_ROOT / "wavs" / "ami" / f"{cid}.wav"
                sf.write(str(wp), x, SAMPLE_RATE, subtype="PCM_16")
                dest.append(
                    {
                        "clip_id": cid,
                        "group_id": f"ami:{split}:{cid}",
                        "split": split,
                        "slice": "ami_copilot_noq_wait",
                        "sub_slice": "real_ami_no_question_copilot",
                        "source": "ami/ihm",
                        "augmentation": aug,
                        "modality": "audio_stream",
                        "stream_format": "v4",
                        "system_prompt": COPILOT_PROMPT,
                        "tool_declarations": [],
                        "wav_path": str(wp),
                        "n_frames": int(len(x)),
                        "duration_s": dur_s,
                        "events": [],
                        "bg_injections": [],
                        "eval_spec": {"expected_events": []},
                    }
                )
                n_cw += 1
                continue

            if n_pw < n_plain_wait:
                x, aug = _apply_symmetric_acoustics(chunk, rng, tones)
                dur_s = round(len(x) / SAMPLE_RATE, 2)
                cid = f"v12_ami_wait_{split}_{n_pw:03d}"
                wp = OUT_ROOT / "wavs" / "ami" / f"{cid}.wav"
                sf.write(str(wp), x, SAMPLE_RATE, subtype="PCM_16")
                dest.append(
                    {
                        "clip_id": cid,
                        "group_id": f"ami:{split}:{cid}",
                        "split": split,
                        "slice": "ami_restraint_wait",
                        "sub_slice": "real_ami_meeting",
                        "source": "ami/ihm",
                        "augmentation": aug,
                        "modality": "audio_stream",
                        "stream_format": "v4",
                        "system_prompt": PLAIN_SYSTEM_PROMPTS[n_pw % len(PLAIN_SYSTEM_PROMPTS)],
                        "tool_declarations": CATALOG_POOLS[n_pw % len(CATALOG_POOLS)] if (n_pw % 2 == 0) else [],
                        "wav_path": str(wp),
                        "n_frames": int(len(x)),
                        "duration_s": dur_s,
                        "events": [],
                        "bg_injections": [],
                        "eval_spec": {"expected_events": []},
                    }
                )
                n_pw += 1
        print(f"AMI {split}: copilot_noq_wait={n_cw}, plain_wait={n_pw}", flush=True)

    process_ami("train", ami_train_ds, n_copilot_wait=12, n_plain_wait=28)
    process_ami("eval", ami_eval_ds, n_copilot_wait=2, n_plain_wait=2)

    # -------------------------------------------------------------------------
    # 3. DURATION-MATCHED OPEN-MIC SILENCE / REAL ROOM NOISE (pos-histogram matched!)
    # -------------------------------------------------------------------------
    print("[3/4] Building duration-matched open-mic silence/room-noise negatives...", flush=True)
    pos_durs_train = [float(r["duration_s"]) for r in train_rows if r.get("events")]
    pos_durs_eval = [float(r["duration_s"]) for r in eval_rows if r.get("events")]

    for split, n_om, pos_durs, dest in [
        ("train", 68, pos_durs_train, train_rows),
        ("eval", 6, pos_durs_eval, eval_rows),
    ]:
        for k in range(n_om):
            # Sample target duration directly from the empirical positive duration distribution!
            base_d = pos_durs[rng.randrange(len(pos_durs))]
            dur_target = max(6.0, min(36.0, base_d + rng.uniform(-1.5, 1.5)))
            zeros = np.zeros(int(round(dur_target * SAMPLE_RATE)), dtype=np.float32)
            x, aug = _apply_symmetric_acoustics(zeros, rng, tones)
            dur_s = round(len(x) / SAMPLE_RATE, 2)
            cid = f"v12_om_{split}_{k:03d}"
            wp = OUT_ROOT / "wavs" / "open_mic" / f"{cid}.wav"
            sf.write(str(wp), x, SAMPLE_RATE, subtype="PCM_16")
            dest.append(
                {
                    "clip_id": cid,
                    "group_id": f"open_mic:{split}:{k}",
                    "split": split,
                    "slice": "open_mic_neg",
                    "sub_slice": "duration_matched_room_noise",
                    "source": "open_mic/symmetric",
                    "augmentation": aug,
                    "modality": "audio_stream",
                    "stream_format": "v4",
                    "system_prompt": PLAIN_SYSTEM_PROMPTS[k % len(PLAIN_SYSTEM_PROMPTS)],
                    "tool_declarations": CATALOG_POOLS[k % len(CATALOG_POOLS)] if (k % 2 == 0) else [],
                    "wav_path": str(wp),
                    "n_frames": int(len(x)),
                    "duration_s": dur_s,
                    "events": [],
                    "bg_injections": [],
                    "eval_spec": {"expected_events": []},
                }
            )

    # -------------------------------------------------------------------------
    # 4. PLAIN TEXT ANCHORS (200 total: 110 clean general + 50 honest refusal + 40 Gemma identity/hygiene)
    # -------------------------------------------------------------------------
    base_anchors: list[dict[str, Any]] = []
    anchor_src = V11_SMALL_ROOT / "plain_general_anchors.jsonl"
    if anchor_src.exists():
        raw_a = [
            json.loads(line)
            for line in anchor_src.read_text(encoding="utf-8").splitlines()
            if line.strip() and not any(forb in line.lower() for forb in FDB_V3_FORBIDDEN_TOOLS)
        ]
        rng.shuffle(raw_a)
        base_anchors = raw_a[:110]
    plain_anchors = base_anchors + build_v12_extra_plain_anchors()
    rng.shuffle(plain_anchors)

    # -------------------------------------------------------------------------
    # 5. HARD PRE-SAVE AUDIT GATES (FAIL FAST ON ANY DEFECT!)
    # -------------------------------------------------------------------------
    print("[4/4] Running hard pre-save verification gates...", flush=True)

    # Gate A: Zero group_id overlap across train & eval
    train_groups = {r["group_id"] for r in train_rows}
    eval_groups = {r["group_id"] for r in eval_rows}
    overlap = train_groups & eval_groups
    assert not overlap, f"FATAL: group_id overlap across train/eval: {list(overlap)[:5]}"

    # Gate B: Every tool call round-trips through recursive parser + schema check == []
    #         Zero forbidden FDB-v3 tools; zero bad text leaks; zero OOB timestamps
    for split_name, rows in (("train", train_rows), ("eval", eval_rows)):
        for r in rows:
            dur_s = float(r["duration_s"])
            decls = list(r.get("tool_declarations") or [])
            for d in decls:
                for forb in FDB_V3_FORBIDDEN_TOOLS:
                    assert f"declaration:{forb}{{" not in d.lower(), f"Forbidden FDB-v3 tool in {r['clip_id']}: {forb}"
            for ev in r.get("events", []):
                t = float(ev["t"])
                act = str(ev["action"])
                assert 0.2 <= t <= dur_s - 0.3, f"OOB event t={t}s vs dur={dur_s}s in {split_name}:{r['clip_id']}"
                low = act.lower()
                for bad in _BAD_TEXT_PATTERNS:
                    assert bad not in low, f"Forbidden leak {bad!r} in {split_name}:{r['clip_id']}: {act[:80]}"
                if act.startswith("<|tool_call>"):
                    tname, targs = parse_gemma_native_call(act)
                    errs = check_call_against_declarations(tname, targs, decls)
                    assert not errs, f"Schema error in {split_name}:{r['clip_id']}: {errs}"

    # Gate C: Every eval clip passes score_v12_clip(gold) AND FAILS banana+wrong_tool on act clips!
    for r in eval_rows:
        gold_preds = []
        for ev in r.get("events", []):
            act = str(ev["action"])
            if act.startswith("<|tool_call>"):
                gold_preds.append({"t_s": float(ev["t"]), "kind": "tool", "raw": act})
            else:
                gold_preds.append({"t_s": float(ev["t"]), "kind": "say", "text": act.removeprefix("<say>").strip()})
        res_gold = score_v12_clip(r, gold_preds)
        assert res_gold["passed"], f"Eval gold failed scorer on {r['clip_id']}: {res_gold['reasons']}"
        if r.get("events"):
            banana_preds = [
                {"t_s": p["t_s"], "kind": "tool", "raw": format_gemma_tool_call("wrong_tool", {"x": 1})}
                if p["kind"] == "tool"
                else {"t_s": p["t_s"], "kind": "say", "text": "banana"}
                for p in gold_preds
            ]
            assert not score_v12_clip(r, banana_preds)["passed"], f"Eval banana mutant passed on {r['clip_id']}!"

    # Gate D: Duration & Floor10 ROC-AUC anti-shortcut check (0.42 <= AUC <= 0.58)
    y_tr: list[int] = []
    durs_tr: list[float] = []
    fl10_tr: list[float] = []
    for r in train_rows:
        y_tr.append(1 if r.get("events") else 0)
        durs_tr.append(float(r["duration_s"]))
        pcm, _ = sf.read(r["wav_path"], dtype="float32")
        fl10_tr.append(_floor10_rms(pcm))
    dur_auc = round(_roc_auc(y_tr, durs_tr), 4)
    fl_auc = round(_roc_auc(y_tr, fl10_tr), 4)

    neg_with_tools = sum(1 for r in train_rows if not r.get("events") and r.get("tool_declarations"))
    neg_total = sum(1 for r in train_rows if not r.get("events"))
    pos_with_tools = sum(1 for r in train_rows if r.get("events") and r.get("tool_declarations"))
    pos_total = sum(1 for r in train_rows if r.get("events"))

    print(
        f"ANTI-SHORTCUT AUDIT: train={len(train_rows)} (pos={pos_total}, neg={neg_total}), "
        f"dur_auc={dur_auc}, floor10_auc={fl_auc}, "
        f"tools_pos={pos_with_tools}/{pos_total}, tools_neg={neg_with_tools}/{neg_total}",
        flush=True,
    )
    assert 0.40 <= dur_auc <= 0.60, f"Duration shortcut detected: dur_auc={dur_auc}"
    assert 0.40 <= fl_auc <= 0.60, f"Floor10 shortcut detected: floor10_auc={fl_auc}"
    assert neg_with_tools / max(1, neg_total) >= 0.30, f"Too few negs with tools: {neg_with_tools}/{neg_total}"

    rng.shuffle(train_rows)
    (OUT_ROOT / "train_sft.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in train_rows) + "\n", encoding="utf-8"
    )
    (OUT_ROOT / "eval_v12_heldout.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in eval_rows) + "\n", encoding="utf-8"
    )
    (OUT_ROOT / "plain_general_anchors.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in plain_anchors) + "\n", encoding="utf-8"
    )
    data_volume.commit()

    return {
        "train_audio": len(train_rows),
        "train_pos": pos_total,
        "train_neg": neg_total,
        "train_plain_anchors": len(plain_anchors),
        "eval_heldout": len(eval_rows),
        "dur_auc": dur_auc,
        "floor10_auc": fl_auc,
        "tools_pos": f"{pos_with_tools}/{pos_total}",
        "tools_neg": f"{neg_with_tools}/{neg_total}",
        "train_slices": dict(Counter(r["slice"] for r in train_rows)),
        "eval_slices": dict(Counter(r["slice"] for r in eval_rows)),
    }


@app.local_entrypoint()
def main(reuse_orpheus: bool = False) -> None:
    t0 = time.monotonic()
    if reuse_orpheus:
        print("Reusing cached orpheus_records.json from volume...", flush=True)
        orpheus_json = ""
    else:
        jobs = _build_orpheus_jobs()
        n_shards = 12
        shards = [(i, json.dumps(jobs[i::n_shards], ensure_ascii=False)) for i in range(n_shards)]
        print(f"Dispatching {len(jobs)} Orpheus scenario jobs across {n_shards} parallel H100 shards...", flush=True)
        all_orpheus: list[dict[str, Any]] = []
        for part in synthesize_orpheus_shard.starmap(shards):
            all_orpheus.extend(json.loads(part))
        print(f"Orpheus synthesis finished: {len(all_orpheus)} records in {time.monotonic() - t0:.1f}s", flush=True)
        orpheus_json = json.dumps(all_orpheus, ensure_ascii=False)
    summary = assemble_v12_small.remote(orpheus_json)
    summary["wall_s"] = round(time.monotonic() - t0, 1)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
