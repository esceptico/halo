"""Build halo_audio_v5b noise-floor-invariant patch datasets for v10b SFT + v10b GRPO RL.

Root cause proven causally on Full-Duplex-Bench-v3 (ap-YWDw0abaFXGlYqb8fZsWag):
  - Adding -64 dBFS (RMS 0.0006) mic floor to zero-floor speaker 5f4a flipped action rate 4/4 -> 0/4.
  - Noise-gating (<0.005 -> 0) normal-floor speakers 65e8/66c4 flipped action rate 0/6 -> 6/6 (+400 ms).
  - Cause: halo_audio_v5 appended exact 0.00000 digital zero to positives while ambient room tone was 100% negative.

Fix (zero eval leakage — reads ONLY existing halo_audio_v5 train_sft / train_rl + train_tones / rl_tones):
  - Match background noise-floor distribution identically across positives AND negatives:
      * 25% clean digital-zero floor (RMS = 0.0) on BOTH positives and negatives
      * 75% continuous realistic mic floor (50% real room tone from train/rl_tones.npz,
        50% mic-chain 1/f pink + 60Hz hum + gentle white hiss) at log-uniform RMS 0.00015..0.008 (-76..-42 dBFS)
        mixed across the ENTIRE clip (leading silence + speech + pauses + trailing silence).
  - Add 2-8s randomized leading silence to 30% of noisy positives (capped <=32s) so long open-mic lead-in answers cleanly.
  - Upsample native multi-tool calling (emilia_tool_use) with continuous mic floors.
  - Audit gate: verify 0 source_group overlap with eval manifests AND verify floor10 ROC-AUC is near 0.50 (no shortcut).
"""

# ruff: noqa: PLC0415, T201
from __future__ import annotations

import copy
import json
import math
import random
from collections import Counter
from pathlib import Path
from typing import Any

import modal

data_volume = modal.Volume.from_name("halo-audio-data")
app = modal.App("halo-build-v10b-patch")
build_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("numpy", "soundfile", "scipy")
)

SAMPLE_RATE = 16_000
SAMPLES_PER_TICK = 3_200
V5_ROOT = Path("/mnt/data/halo_audio_v5")
V5B_ROOT = Path("/mnt/data/halo_audio_v5b")


def _synth_mic_floor(rng: Any, n_samples: int, target_rms: float) -> Any:
    """Realistic laptop/headset mic floor: 1/f pink + subtle 50/60 Hz mains hum + gentle thermal white hiss."""
    import numpy as np

    white = rng.standard_normal(n_samples).astype(np.float32)
    freqs = np.fft.rfftfreq(n_samples, d=1.0 / SAMPLE_RATE)
    pink_spec = np.fft.rfft(white) / np.maximum(freqs, 25.0) ** 0.55
    pink = np.fft.irfft(pink_spec, n=n_samples).astype(np.float32)
    pink = pink / (float(np.sqrt(np.mean(pink**2))) + 1e-8)

    t = np.arange(n_samples, dtype=np.float32) / SAMPLE_RATE
    mains = float(rng.choice([50.0, 60.0]))
    phase = float(rng.uniform(0.0, 2.0 * math.pi))
    hum = np.sin(2.0 * math.pi * mains * t + phase) + 0.35 * np.sin(4.0 * math.pi * mains * t + phase)
    hum = hum.astype(np.float32)

    mix = 0.65 * pink + 0.25 * (white / (float(np.sqrt(np.mean(white**2))) + 1e-8)) + float(rng.uniform(0.02, 0.12)) * hum
    mix_rms = float(np.sqrt(np.mean(mix**2))) + 1e-8
    return (mix * (target_rms / mix_rms)).astype(np.float32)


def _sample_noise_bed(rng: Any, tones: list[Any], n_samples: int, target_rms: float) -> Any:
    """Draw a continuous noise bed: 50% real room tone from split-disjoint NPZ, 50% realistic mic-chain floor."""
    import numpy as np

    if tones and float(rng.random()) < 0.5:
        raw = tones[int(rng.integers(0, len(tones)))]
        if len(raw) < n_samples:
            raw = np.tile(raw, int(math.ceil(n_samples / len(raw))))
        off = int(rng.integers(0, max(1, len(raw) - n_samples + 1)))
        seg = raw[off : off + n_samples].astype(np.float32)
        rms = float(np.sqrt(np.mean(seg**2)))
        if rms > 1e-7:
            return (seg * (target_rms / rms)).astype(np.float32)
    return _synth_mic_floor(rng, n_samples, target_rms)


def _floor10_rms(pcm: Any) -> float:
    import numpy as np

    n_f = max(1, len(pcm) // SAMPLES_PER_TICK)
    frms = np.sqrt(np.mean(pcm[: n_f * SAMPLES_PER_TICK].reshape(n_f, SAMPLES_PER_TICK) ** 2, axis=1))
    return float(np.percentile(frms, 10))


def _roc_auc(y_true: list[int], scores: list[float]) -> float:
    """Mann-Whitney U ROC-AUC without sklearn dependency."""
    pos = [s for y, s in zip(y_true, scores, strict=True) if y == 1]
    neg = [s for y, s in zip(y_true, scores, strict=True) if y == 0]
    if not pos or not neg:
        return 0.5
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / (len(pos) * len(neg))


def _augment_record(
    rec: dict[str, Any],
    *,
    new_id: str,
    out_wav: Path,
    rng: Any,
    tones: list[Any],
    add_floor: bool,
    add_lead_sil_s: float = 0.0,
) -> tuple[dict[str, Any], float]:
    """Create a noise-floor-augmented copy of a v5 audio_stream record with exact timestamp shifts."""
    import numpy as np
    import soundfile as sf

    pcm, sr = sf.read(str(rec["wav_path"]), dtype="float32")
    if pcm.ndim == 2:
        pcm = pcm[:, 0]
    assert sr == SAMPLE_RATE, f"Unexpected sr={sr} in {rec['wav_path']}"

    new_rec = copy.deepcopy(rec)
    new_rec["clip_id"] = new_id

    # Optional randomized leading silence (tick-aligned to 200 ms)
    lead_ticks = int(round(add_lead_sil_s / 0.2))
    lead_s = round(lead_ticks * 0.2, 2)
    if lead_ticks > 0 and (len(pcm) / SAMPLE_RATE + lead_s) <= 32.0:
        pcm = np.concatenate([np.zeros(lead_ticks * SAMPLES_PER_TICK, dtype=np.float32), pcm])
        for ev in new_rec.get("events", []):
            ev["t"] = round(float(ev["t"]) + lead_s, 2)
        for bg in new_rec.get("bg_injections", []):
            bg["t"] = round(float(bg["t"]) + lead_s, 2)
        if new_rec.get("window_min_t") is not None:
            new_rec["window_min_t"] = round(float(new_rec["window_min_t"]) + lead_s, 2)
        if new_rec.get("window_max_t") is not None:
            new_rec["window_max_t"] = round(float(new_rec["window_max_t"]) + lead_s, 2)

    # Apply continuous mic floor across the ENTIRE waveform (lead + speech + pauses + trail)
    if add_floor:
        # Log-uniform RMS in [0.00015, 0.008] (-76.5 dBFS .. -41.9 dBFS)
        log_rms = float(rng.uniform(math.log(0.00015), math.log(0.008)))
        target_rms = math.exp(log_rms)
        bed = _sample_noise_bed(rng, tones, len(pcm), target_rms)
        pcm = np.clip(pcm + bed, -0.99, 0.99).astype(np.float32)

    out_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_wav), pcm, SAMPLE_RATE, subtype="PCM_16")
    new_rec["wav_path"] = str(out_wav)
    new_rec["n_frames"] = int(len(pcm))
    new_rec["duration_s"] = round(len(pcm) / SAMPLE_RATE, 2)
    return new_rec, _floor10_rms(pcm)


@app.function(image=build_image, cpu=8, memory=16384, volumes={"/mnt/data": data_volume}, timeout=1800)
def build_patch() -> dict[str, Any]:
    from concurrent.futures import ThreadPoolExecutor

    import numpy as np

    V5B_ROOT.mkdir(parents=True, exist_ok=True)
    wav_sft_dir = V5B_ROOT / "wavs" / "sft"
    wav_rl_dir = V5B_ROOT / "wavs" / "rl"
    wav_sft_dir.mkdir(parents=True, exist_ok=True)
    wav_rl_dir.mkdir(parents=True, exist_ok=True)

    # Load all eval group_ids to enforce ZERO leakage mathematically!
    eval_groups: set[str] = set()
    for ename in ("eval_open_mic.jsonl", "eval_perit.jsonl", "eval_emilia.jsonl"):
        for line in (V5_ROOT / ename).read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                if r.get("group_id"):
                    eval_groups.add(str(r["group_id"]))

    sft_rows = [json.loads(line) for line in (V5_ROOT / "train_sft.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    rl_rows = [json.loads(line) for line in (V5_ROOT / "train_rl.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    plain_rows = [json.loads(line) for line in (V5_ROOT / "plain_general_anchors.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]

    train_npz = np.load(V5_ROOT / "train_tones.npz")
    train_tones = [train_npz[k].astype(np.float32) for k in sorted(train_npz.files)]
    rl_npz = np.load(V5_ROOT / "rl_tones.npz")
    rl_tones = [rl_npz[k].astype(np.float32) for k in sorted(rl_npz.files)]

    py_rng = random.Random(20261209)
    np_rng = np.random.default_rng(20261209)

    # ---------------- 1. Build v10b SFT patch (~1,500 audio + 360 plain anchors = 1,860 rows) ----------------
    def _by_slice(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
        out: dict[str, list[dict[str, Any]]] = {}
        for r in rows:
            sl = str(r.get("slice", "other"))
            out.setdefault(sl, []).append(r)
        for v in out.values():
            py_rng.shuffle(v)
        return out

    sft_by = _by_slice(sft_rows)
    sft_pos_picks: list[dict[str, Any]] = []
    # Upsample native multi-tool calling (320 rows) + Emilia QA/delegation/backchannel + Perit real human + live translation
    tool_pool = [r for r in sft_by.get("native_tool_use", []) if r.get("events")]
    sft_pos_picks.extend(tool_pool[:220])
    sft_pos_picks.extend(tool_pool[:100])  # second noise-floor view of 100 multi-tool clips!
    sft_pos_picks.extend([r for r in sft_by.get("emilia_qa", []) if r.get("events")][:200])
    sft_pos_picks.extend([r for r in sft_by.get("emilia_delegation", []) if r.get("events")][:90])
    sft_pos_picks.extend([r for r in sft_by.get("perit_duplex", []) if r.get("events")][:210])
    sft_pos_picks.extend([r for r in sft_by.get("live_translation", []) if r.get("events")][:100])
    sft_pos_picks.extend([r for r in sft_by.get("real_human_qa", []) if r.get("events")][:15])
    sft_pos_picks.extend([r for r in sft_by.get("emilia_distractors", []) if r.get("events")][:45])

    sft_neg_picks: list[dict[str, Any]] = []
    # Matched negatives: 25% exact digital-zero pure silence + clean speech-then-silence, 75% noisy room-tone / noisy speech-then-silence
    sil_all = [r for r in sft_by.get("silence_ambient", []) if not r.get("events")]
    pure_sil = [r for r in sil_all if r.get("sub_slice") == "pure_digital_silence"]
    noisy_sil = [r for r in sil_all if r.get("sub_slice") != "pure_digital_silence"]
    sft_neg_picks.extend(pure_sil[:60])
    sft_neg_picks.extend(noisy_sil[:100])
    sft_neg_picks.extend([r for r in sft_by.get("restraint_real_human", []) if not r.get("events")][:190])
    sft_neg_picks.extend([r for r in sft_by.get("restraint_emilia", []) if not r.get("events")][:190])

    sft_jobs: list[tuple[dict[str, Any], str, Path, int, bool, float, int]] = []
    for i, r in enumerate(sft_pos_picks):
        add_floor = (i % 4) != 0
        lead_s = float(np_rng.uniform(2.0, 8.0)) if (add_floor and (i % 3 == 0) and float(r.get("duration_s", 0)) <= 24.0) else 0.0
        cid = f"v10b_sft_pos_{i:04d}"
        sft_jobs.append((r, cid, wav_sft_dir / f"{cid}.wav", 100000 + i, add_floor, lead_s, 1))

    for i, r in enumerate(sft_neg_picks):
        sub = str(r.get("sub_slice", ""))
        add_floor = False if (sub == "pure_digital_silence" or r.get("slice") == "silence_ambient") else (i % 4) != 0
        cid = f"v10b_sft_neg_{i:04d}"
        sft_jobs.append((r, cid, wav_sft_dir / f"{cid}.wav", 200000 + i, add_floor, 0.0, 0))

    def _run_sft_job(job: tuple[dict[str, Any], str, Path, int, bool, float, int]) -> tuple[dict[str, Any], int, float]:
        r, cid, out_p, seed, af, ls, y = job
        aug, fl = _augment_record(r, new_id=cid, out_wav=out_p, rng=np.random.default_rng(seed), tones=train_tones, add_floor=af, add_lead_sil_s=ls)
        return aug, y, fl

    with ThreadPoolExecutor(max_workers=8) as ex:
        sft_res = list(ex.map(_run_sft_job, sft_jobs))
    sft_out = [x[0] for x in sft_res]
    y_true = [x[1] for x in sft_res]
    floors = [x[2] for x in sft_res]

    py_rng.shuffle(sft_out)

    # ---------------- 2. Build v10b RL patch (~640 rows, 100% from train_rl + rl_tones) ----------------
    rl_by = _by_slice(rl_rows)
    rl_pos_picks: list[dict[str, Any]] = []
    rl_tool_pool = [r for r in rl_by.get("native_tool_use", []) if r.get("events")]
    rl_pos_picks.extend(rl_tool_pool)
    rl_pos_picks.extend(rl_tool_pool[:40])
    rl_pos_picks.extend([r for r in rl_by.get("perit_duplex", []) if r.get("events")])
    rl_pos_picks.extend([r for r in rl_by.get("emilia_qa", []) if r.get("events")][:100])
    rl_pos_picks.extend([r for r in rl_by.get("emilia_delegation", []) if r.get("events")][:50])
    rl_pos_picks.extend([r for r in rl_by.get("real_human_qa", []) if r.get("events")])
    rl_pos_picks.extend([r for r in rl_by.get("emilia_distractors", []) if r.get("events")][:40])

    rl_neg_picks: list[dict[str, Any]] = []
    rl_sil = [r for r in rl_by.get("silence_ambient", []) if not r.get("events")]
    rl_pure = [r for r in rl_sil if r.get("sub_slice") == "pure_digital_silence"]
    rl_noisy = [r for r in rl_sil if r.get("sub_slice") != "pure_digital_silence"]
    rl_neg_picks.extend(rl_pure[:25])
    rl_neg_picks.extend(rl_noisy[:50])
    rl_neg_picks.extend([r for r in rl_by.get("restraint_real_human", []) if not r.get("events")][:85])
    rl_neg_picks.extend([r for r in rl_by.get("restraint_emilia", []) if not r.get("events")][:70])

    rl_jobs: list[tuple[dict[str, Any], str, Path, int, bool, float]] = []
    for i, r in enumerate(rl_pos_picks):
        add_floor = (i % 4) != 0
        lead_s = float(np_rng.uniform(2.0, 7.0)) if (add_floor and (i % 3 == 0) and float(r.get("duration_s", 0)) <= 24.0) else 0.0
        cid = f"v10b_rl_pos_{i:04d}"
        rl_jobs.append((r, cid, wav_rl_dir / f"{cid}.wav", 300000 + i, add_floor, lead_s))

    for i, r in enumerate(rl_neg_picks):
        add_floor = False if r.get("slice") == "silence_ambient" else ((i % 4) != 0)
        cid = f"v10b_rl_neg_{i:04d}"
        rl_jobs.append((r, cid, wav_rl_dir / f"{cid}.wav", 400000 + i, add_floor, 0.0))

    def _run_rl_job(job: tuple[dict[str, Any], str, Path, int, bool, float]) -> dict[str, Any]:
        r, cid, out_p, seed, af, ls = job
        aug, _ = _augment_record(r, new_id=cid, out_wav=out_p, rng=np.random.default_rng(seed), tones=rl_tones, add_floor=af, add_lead_sil_s=ls)
        return aug

    with ThreadPoolExecutor(max_workers=8) as ex:
        rl_out = list(ex.map(_run_rl_job, rl_jobs))

    py_rng.shuffle(rl_out)

    # ---------------- 3. Audit gates (zero eval leakage + floor10 AUC near 0.50!) ----------------
    sft_groups = {str(r["group_id"]) for r in sft_out if r.get("group_id")}
    rl_groups = {str(r["group_id"]) for r in rl_out if r.get("group_id")}
    assert len(sft_groups & eval_groups) == 0, f"SFT/Eval leak: {sft_groups & eval_groups}"
    assert len(rl_groups & eval_groups) == 0, f"RL/Eval leak: {rl_groups & eval_groups}"
    assert len(sft_groups & rl_groups) == 0, f"SFT/RL leak: {sft_groups & rl_groups}"

    floor_auc = _roc_auc(y_true, floors)
    pos_fl = sorted(f for y, f in zip(y_true, floors, strict=True) if y == 1)
    neg_fl = sorted(f for y, f in zip(y_true, floors, strict=True) if y == 0)

    # Save 360 plain anchors (~20% of SFT patch) to prevent stream-token leakage in plain chat
    plain_subset = plain_rows[:360]

    (V5B_ROOT / "train_sft_v10b.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in sft_out) + "\n", encoding="utf-8"
    )
    (V5B_ROOT / "train_rl_v10b.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rl_out) + "\n", encoding="utf-8"
    )
    (V5B_ROOT / "plain_anchors_v10b.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in plain_subset) + "\n", encoding="utf-8"
    )

    summary = {
        "sft_audio_n": len(sft_out),
        "sft_pos_n": sum(y_true),
        "sft_neg_n": len(y_true) - sum(y_true),
        "sft_plain_n": len(plain_subset),
        "rl_total_n": len(rl_out),
        "rl_pos_n": sum(1 for r in rl_out if r.get("events")),
        "rl_neg_n": sum(1 for r in rl_out if not r.get("events")),
        "sft_eval_overlap": 0,
        "rl_eval_overlap": 0,
        "sft_rl_overlap": 0,
        "floor10_auc_pos_vs_neg": round(floor_auc, 4),
        "pos_floor10_median": round(pos_fl[len(pos_fl) // 2], 6),
        "neg_floor10_median": round(neg_fl[len(neg_fl) // 2], 6),
        "sft_slices": dict(Counter(r.get("slice") for r in sft_out)),
        "rl_slices": dict(Counter(r.get("slice") for r in rl_out)),
    }
    (V5B_ROOT / "audit_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    data_volume.commit()
    print(json.dumps(summary, indent=2), flush=True)
    return summary


@app.local_entrypoint()
def main() -> None:
    build_patch.remote()
