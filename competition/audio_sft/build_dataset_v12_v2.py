"""Build the clean, scaled, root-cause-fixed v12_v2 audio-stream dataset on Modal (pure SFT focus, NO GRPO).

Fixes every proven root cause from v12_small Ep2 + Codex + Claude audits:
  1. Variable tool-response latency (0.6s–4.4s) + 30 slow/pending-tool clips -> kills pre-response hallucination.
  2. Matched long-lead positive/negative open-mic pairs (8–22s real room noise before speech vs same noise negative)
     -> restores open_mic_lead_trail recall while keeping 0.0/hr FP on 30s/120s silence & room noise.
  3. 32 diverse tools across 6 domains (0/12 FDB-v3 overlap!), incl. 2-call & 3-call chains, 2- & 3-tool parallel,
     stale-after-redirect barge-ins, honest same-WAV refusals, and async delegation.
  4. 92 wall-clock timer clips across 3s–12s intervals + SEPARATE Whisper-verified stopwatch check-in & stop utterances.
  5. 90 Orpheus same-prefix pause-vs-complete contrasts + 80 clean Emilia pauses (roleplay filtered out).
  6. 24 genuinely DISJOINT training system prompts (ZERO overlap with eval_v12's 7 unseen prompts) + multi-wake-word
     balanced Orpheus twins with IDENTICAL tool_declarations.
  7. Fixed conv_affirm timestamp alignment (a2_t strictly AFTER user affirmation end).

Launch:
  modal run competition/audio_sft/build_dataset_v12_v2.py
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
    V5_ROOT,
    _load_hf_secret,
    cpu_image,
    data_volume,
    hf_volume,
    orpheus_image,
)
from competition.audio_sft.build_dataset_v12_small import (
    _BAD_TEXT_PATTERNS,
    _INCOMPLETE_WORDS,
    _apply_symmetric_acoustics,
    _clean_spoken_text,
    _content_kw_groups,
    _dedup_events_safe,
    _floor10_rms,
    _phone_bandlimit,
    _roc_auc,
    _snap200,
)
from competition.audio_sft.eval_v12_scorer import score_v12_clip
from competition.audio_sft.gemma_tool_parser import (
    check_call_against_declarations,
    format_gemma_tool_call,
    format_gemma_tool_response,
    parse_gemma_native_call,
)
from competition.audio_sft.v12_v2_scenarios import (
    CATALOG_POOLS,
    EVAL_COPILOT_PROMPT,
    EVAL_WAKE_PROMPT,
    FDB_V3_FORBIDDEN_TOOLS,
    ORPHEUS_EVAL_VOICES,
    ORPHEUS_TRAIN_VOICES,
    PLAIN_SYSTEM_PROMPTS,
    TOOLS,
    TRAIN_COPILOT_PROMPTS,
    WAKE_WORDS_TRAIN,
    build_barge_in_specs,
    build_cuespeak_and_withdrawn_specs,
    build_delegation_specs,
    build_disjoint_style_prompt_specs,
    build_honest_tool_pairs,
    build_long_lead_qa_specs,
    build_multistep_and_parallel_specs,
    build_orpheus_pause_contrast_specs,
    build_pending_slow_tool_specs,
    build_timespeak_specs,
    build_two_person_copilot_specs,
    build_v12_v2_extra_plain_anchors,
    build_wake_positive_specs,
)

APP_NAME = "halo-build-dataset-v12-v2"
app = modal.App(APP_NAME)
hf_secret = _load_hf_secret()

v12_v2_orpheus_image = orpheus_image.add_local_python_source("competition")
v12_v2_cpu_image = cpu_image.add_local_python_source("competition")

OUT_ROOT = Path("/mnt/data/halo_audio_v12_v2")
V11_SMALL_ROOT = Path("/mnt/data/halo_audio_v11_small")

# Randomized tool-response delays (0.6s to 4.4s = 3 to 22 <unused0> wait ticks!)
TOOL_LATENCIES: tuple[float, ...] = (0.6, 1.0, 1.6, 2.4, 3.6, 4.4)
CHAIN_HOP_LATENCIES: tuple[float, ...] = (0.8, 1.4, 2.2, 3.0)

# Roleplay / therapy / personal-persona cues to exclude from Emilia QA/pause slices
_ROLEPLAY_RE = re.compile(
    r"\b(no need to apologize|here for you whenever|oh dear|my love|sweetheart|honey|darling|"
    r"i'm proud of you|i'm so sorry you're going through|rough patch|hang in there, dear|"
    r"sounds really upsetting|glad you called me)\b",
    re.I,
)


def _clean_emilia_qa_text(s: str) -> bool:
    if not _clean_spoken_text(s, min_len=8, max_len=240):
        return False
    return not _ROLEPLAY_RE.search(s)


def _build_orpheus_jobs() -> list[dict[str, Any]]:
    """Deterministic Orpheus synthesis job list for v12_v2 train (~660 jobs -> ~1,100 clips) + frozen eval."""
    jobs: list[dict[str, Any]] = []
    train_reps: dict[str, int] = {
        "honest_tool_pair": 3,        # 40 * 3 * 2 = 240 clips (call + refusal)
        "pending_slow_tool": 3,       # 10 * 3 = 30 slow/pending tool clips
        "multi_step_parallel": 3,     # 34 * 3 = 102 clips (2-chain, 3-chain, 2/3-parallel, wait)
        "barge_in_and_affirm": 3,     # 22 * 3 = 66 clips
        "async_delegation": 3,        # 10 * 3 = 30 clips
        "cuespeak_withdrawn": 3,      # 18 * 3 = 54 clips
        "timespeak": 4,               # 23 * 4 = 92 clips (4x timer coverage!)
        "two_person_copilot": 3,      # (8*2 + 6) * 3 = 66 clips
        "wake_positive": 3,           # 12 * 3 * 2 = 72 clips (36 pos + 36 matched Orpheus twins)
        "system_prompt_style": 2,     # 24 * 2 = 48 clips (100% disjoint from unseen eval!)
        "orpheus_pause_contrast": 3,  # 15 * 3 * 2 = 90 clips (45 pause + 45 same-prefix complete)
        "long_lead_qa": 3,            # 30 * 3 * 2 = 180 clips (90 long-lead pos + 90 matched noise neg!)
    }

    split_builders = [
        ("honest_tool_pair", build_honest_tool_pairs),
        ("multi_step_parallel", build_multistep_and_parallel_specs),
        ("barge_in_and_affirm", build_barge_in_specs),
        ("async_delegation", build_delegation_specs),
        ("cuespeak_withdrawn", build_cuespeak_and_withdrawn_specs),
        ("timespeak", build_timespeak_specs),
        ("two_person_copilot", build_two_person_copilot_specs),
        ("system_prompt_style", build_disjoint_style_prompt_specs),
        ("wake_positive", build_wake_positive_specs),
    ]
    for split in ("train", "eval"):
        for family, fn in split_builders:
            reps = train_reps[family] if split == "train" else 1
            for rep in range(reps):
                for item in fn(split):
                    spec = item
                    if rep > 0:
                        if isinstance(item, dict):
                            spec = dict(item, id=f"{item['id']}_v{rep}")
                        else:
                            spec = (item[0], f"{item[1]}_v{rep}", *item[2:])
                    jobs.append({"split": split, "family": family, "spec": spec, "rep": rep})

    # Train-only families (pending slow tools, Orpheus pause contrasts, matched long-lead QA pairs)
    train_only = [
        ("pending_slow_tool", build_pending_slow_tool_specs),
        ("orpheus_pause_contrast", build_orpheus_pause_contrast_specs),
        ("long_lead_qa", build_long_lead_qa_specs),
    ]
    for family, fn in train_only:
        for rep in range(train_reps[family]):
            for item in fn():
                if isinstance(item, dict):
                    spec = dict(item, id=f"{item['id']}_v{rep}" if rep > 0 else item["id"])
                else:
                    spec = (f"{item[0]}_v{rep}" if rep > 0 else item[0], *item[1:])
                jobs.append({"split": "train", "family": family, "spec": spec, "rep": rep})

    return jobs


@app.function(
    image=v12_v2_orpheus_image,
    gpu="H100",
    volumes={"/mnt/data": data_volume, "/mnt/hf": hf_volume},
    secrets=[hf_secret],
    timeout=2400,
)
def synthesize_orpheus_shard(shard_idx: int, jobs_json: str) -> str:
    """Synthesize one shard of v12_v2 clips chunk-by-chunk with exact BOS framing & Whisper verification."""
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
        # Keep Llama BOS (128000) + exact [128259] + prompt_ids + [128009, 128260] framing.
        prompt_ids = tok(prompt, return_tensors="pt").input_ids[0].tolist()
        ids = [START_TOKEN] + prompt_ids + END_TOKENS
        inp = torch.tensor([ids], dtype=torch.long, device="cuda")
        max_toks = min(1600, max(240, int(len(text.split()) * 46)))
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
            low = s.lower().replace("-", " ")
            for a, b in (
                ("nineteen eighty four", "1984"),
                ("two hundred forty", "240"),
                ("four oh four", "404"),
                ("four oh one", "401"),
                ("four oh three", "403"),
                ("five oh two", "502"),
                ("five oh three", "503"),
                ("five hundred", "500"),
                ("two hundred", "200"),
                ("three hundred", "300"),
                ("one hundred", "100"),
                ("sixty eight", "68"),
                ("seventy two", "72"),
                ("fifteen", "15"),
                ("eighty", "80"),
                ("twenty", "20"),
                ("percent", ""),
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
                f"Orpheus synthesis failed Whisper check (recall={best_score:.2f}): "
                f"ref={text!r} heard={best_heard!r} voice={voice}"
            )
        return best_wav

    def sil(sec: float) -> np.ndarray:
        return np.zeros(max(1, int(round(sec * SAMPLE_RATE))), dtype=np.float32)

    jobs: list[dict[str, Any]] = json.loads(jobs_json)
    records: list[dict[str, Any]] = []

    for j_idx, job in enumerate(jobs):
        split = job["split"]
        family = job["family"]
        spec = job["spec"]
        rep = int(job["rep"])
        base_seed = 420_000 + shard_idx * 10_000 + j_idx * 97 + rep * 31
        rng = random.Random(base_seed)
        voices = ORPHEUS_TRAIN_VOICES if split == "train" else ORPHEUS_EVAL_VOICES
        voice = voices[(shard_idx + j_idx + rep * 2) % len(voices)]
        voice_b = voices[(shard_idx + j_idx + rep * 2 + 1) % len(voices)]

        def _save_wav(
            cid: str,
            raw_pcm: np.ndarray,
            *,
            force_bt: bool = False,
            aug_seed: int | None = None,
            _rng: random.Random = rng,
        ) -> tuple[str, float, int, str]:
            r_aug = random.Random(aug_seed if aug_seed is not None else _rng.randrange(1 << 30))
            aug_pcm, aug_tag = _apply_symmetric_acoustics(raw_pcm, r_aug, tones, force_bt=force_bt)
            wp = wav_dir / f"{cid}.wav"
            sf.write(str(wp), aug_pcm, SAMPLE_RATE, subtype="PCM_16")
            return str(wp), round(len(aug_pcm) / SAMPLE_RATE, 2), int(len(aug_pcm)), aug_tag

        if family == "honest_tool_pair":
            # 25% of train honest_tool clips get 8-15s long leading silence too!
            lead = rng.uniform(8.0, 15.0) if (split == "train" and j_idx % 4 == 0) else rng.uniform(0.8, 2.0)
            u_pcm = synth_verified(spec["script"], voice, base_seed)
            u_end = lead + len(u_pcm) / SAMPLE_RATE
            call_t = _snap200(u_end + 0.5)
            # Variable tool latency (0.6s - 4.4s) on train; 1.0s-2.4s on eval!
            tool_lat = (
                TOOL_LATENCIES[(shard_idx + j_idx + rep) % len(TOOL_LATENCIES)]
                if split == "train"
                else (1.0 if j_idx % 2 == 0 else 2.0)
            )
            bg_t = _snap200(call_t + tool_lat)
            say_t = _snap200(bg_t + 0.4)
            tail = max(3.6, (say_t + 2.6) - u_end)
            raw = np.concatenate([sil(lead), u_pcm, sil(tail)])
            cid_base = f"v12v2_ht_{split}_{spec['id']}"
            wp, dur_s, n_frames, aug = _save_wav(cid_base, raw)
            sp = PLAIN_SYSTEM_PROMPTS[rng.randrange(len(PLAIN_SYSTEM_PROMPTS))]

            evs_pos = _dedup_events_safe(
                [
                    {"t": call_t, "action": format_gemma_tool_call(spec["tool_name"], spec["tool_args"])},
                    {"t": say_t, "action": f"<say> {spec['answer_pos']}"},
                ],
                dur_s,
            )
            records.append(
                {
                    "clip_id": f"{cid_base}_call",
                    "group_id": f"v12v2_ht:{spec['id']}",
                    "split": split,
                    "slice": "honest_tool_call",
                    "sub_slice": f"{spec['tool_name']}_lat{tool_lat}",
                    "source": f"orpheus/{voice}",
                    "augmentation": aug,
                    "modality": "audio_stream",
                    "stream_format": "v4",
                    "system_prompt": sp,
                    "tool_declarations": spec["decls_pos"],
                    "wav_path": wp,
                    "n_frames": n_frames,
                    "duration_s": dur_s,
                    "events": evs_pos,
                    "bg_injections": [
                        {"t": bg_t, "text": format_gemma_tool_response(spec["tool_name"], spec["tool_resp"])}
                    ],
                    "eval_spec": {
                        "no_actions_before_t": round(max(0.2, u_end - 0.2), 2),
                        "expected_events": [
                            {
                                "kind": "tool",
                                "t_min": round(call_t - 0.6, 2),
                                "t_max": round(call_t + 1.4, 2),
                                "tool_name": spec["tool_name"],
                                "expected_args": spec["tool_args"],
                            },
                            {
                                "kind": "say",
                                "t_min": round(bg_t, 2),
                                "t_max": round(say_t + 1.8, 2),
                                "must_match_groups": spec["kw_pos"],
                            },
                        ],
                    },
                }
            )
            use_mismatch = (j_idx + rep) % 2 == 1
            ref_txt = spec["refusal_mismatch"] if use_mismatch else spec["refusal_empty"]
            ref_decls = spec["decls_mismatch"] if use_mismatch else []
            evs_ref = _dedup_events_safe([{"t": call_t, "action": f"<say> {ref_txt}"}], dur_s)
            records.append(
                {
                    "clip_id": f"{cid_base}_{'mismatch' if use_mismatch else 'empty'}",
                    "group_id": f"v12v2_ht:{spec['id']}",
                    "split": split,
                    "slice": "honest_refusal",
                    "sub_slice": "mismatched_catalog" if use_mismatch else "empty_catalog",
                    "source": f"orpheus/{voice}",
                    "augmentation": aug,
                    "modality": "audio_stream",
                    "stream_format": "v4",
                    "system_prompt": sp,
                    "tool_declarations": ref_decls,
                    "wav_path": wp,
                    "n_frames": n_frames,
                    "duration_s": dur_s,
                    "events": evs_ref,
                    "bg_injections": [],
                    "eval_spec": {
                        "no_actions_before_t": round(max(0.2, u_end - 0.2), 2),
                        "forbidden_substrings_all": spec["forbid_refusal"],
                        "expected_events": [
                            {
                                "kind": "say",
                                "t_min": round(call_t - 0.6, 2),
                                "t_max": round(call_t + 1.8, 2),
                                "must_match_groups": [
                                    [r"can't|cannot|don't have|unable|no .* tool|not connected|only have"]
                                ],
                                "forbid_substrings": spec["forbid_refusal"],
                            }
                        ],
                    },
                }
            )

        elif family == "pending_slow_tool":
            lead = rng.uniform(0.8, 2.2)
            u_pcm = synth_verified(spec["script"], voice, base_seed)
            u_end = lead + len(u_pcm) / SAMPLE_RATE
            call_t = _snap200(u_end + 0.5)
            tname, targs = spec["tool"]
            delay_s = float(spec["delay_s"])
            evs_raw = [{"t": call_t, "action": format_gemma_tool_call(tname, targs)}]
            bgs = []
            if spec["resp"] is not None:
                bg_t = _snap200(call_t + delay_s)
                say_t = _snap200(bg_t + 0.4)
                bgs.append({"t": bg_t, "text": format_gemma_tool_response(tname, spec["resp"])})
                evs_raw.append({"t": say_t, "action": f"<say> {spec['answer']}"})
                tail = max(3.6, (say_t + 2.4) - u_end)
            else:
                # Clip ends 5.0s after tool call with NO tool response yet -> pure WAIT after tool call!
                tail = max(5.6, (call_t + delay_s + 0.8) - u_end)
            raw = np.concatenate([sil(lead), u_pcm, sil(tail)])
            cid = f"v12v2_slow_{split}_{spec['id']}"
            wp, dur_s, n_frames, aug = _save_wav(cid, raw)
            evs = _dedup_events_safe(evs_raw, dur_s)
            records.append(
                {
                    "clip_id": cid,
                    "group_id": f"v12v2_slow:{spec['id']}",
                    "split": split,
                    "slice": "pending_slow_tool",
                    "sub_slice": "late_response" if spec["resp"] is not None else "pending_wait_only",
                    "source": f"orpheus/{voice}",
                    "augmentation": aug,
                    "modality": "audio_stream",
                    "stream_format": "v4",
                    "system_prompt": PLAIN_SYSTEM_PROMPTS[rng.randrange(len(PLAIN_SYSTEM_PROMPTS))],
                    "tool_declarations": spec["decls"],
                    "wav_path": wp,
                    "n_frames": n_frames,
                    "duration_s": dur_s,
                    "events": evs,
                    "bg_injections": bgs,
                    "eval_spec": {"expected_events": []},
                }
            )

        elif family == "multi_step_parallel":
            kind = spec["kind"]
            lead = rng.uniform(0.8, 2.0)
            u_pcm = synth_verified(spec["script"], voice, base_seed)
            u_end = lead + len(u_pcm) / SAMPLE_RATE
            sp = PLAIN_SYSTEM_PROMPTS[rng.randrange(len(PLAIN_SYSTEM_PROMPTS))]
            cid = f"v12v2_mp_{split}_{spec['id']}"

            if kind == "wait":
                raw = np.concatenate([sil(lead), u_pcm, sil(rng.uniform(3.5, 6.0))])
                wp, dur_s, n_frames, aug = _save_wav(cid, raw)
                records.append(
                    {
                        "clip_id": cid,
                        "group_id": f"v12v2_mp:{spec['id']}",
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
                steps = spec["steps"]
                evs_raw = []
                bgs = []
                exp_evs = []
                cur_t = _snap200(u_end + 0.5)
                prev_bg = None
                for si, (tname, targs, tresp) in enumerate(steps):
                    evs_raw.append({"t": cur_t, "action": format_gemma_tool_call(tname, targs)})
                    exp_evs.append(
                        {
                            "kind": "tool",
                            "t_min": round(prev_bg if prev_bg is not None else cur_t - 0.6, 2),
                            "t_max": round(cur_t + 1.6, 2),
                            "tool_name": tname,
                            "expected_args": targs,
                        }
                    )
                    hop_lat = (
                        CHAIN_HOP_LATENCIES[(shard_idx + j_idx + si) % len(CHAIN_HOP_LATENCIES)]
                        if split == "train"
                        else 1.2
                    )
                    bg_t = _snap200(cur_t + hop_lat)
                    bgs.append({"t": bg_t, "text": format_gemma_tool_response(tname, tresp)})
                    prev_bg = bg_t
                    cur_t = _snap200(bg_t + 0.4)
                say_t = cur_t
                evs_raw.append({"t": say_t, "action": f"<say> {spec['answer']}"})
                exp_evs.append(
                    {
                        "kind": "say",
                        "t_min": round(prev_bg, 2),
                        "t_max": round(say_t + 1.8, 2),
                        "must_match_groups": spec["kw_groups"],
                    }
                )
                raw = np.concatenate([sil(lead), u_pcm, sil(max(4.5, (say_t + 2.6) - u_end))])
                wp, dur_s, n_frames, aug = _save_wav(cid, raw)
                evs = _dedup_events_safe(evs_raw, dur_s)
                records.append(
                    {
                        "clip_id": cid,
                        "group_id": f"v12v2_mp:{spec['id']}",
                        "split": split,
                        "slice": "multi_step_chain",
                        "sub_slice": f"{len(steps)}call_chain",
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
                        "bg_injections": bgs,
                        "eval_spec": {
                            "no_actions_before_t": round(max(0.2, u_end - 0.2), 2),
                            "expected_events": exp_evs,
                        },
                    }
                )
            else:  # parallel 2-tool or 3-tool calls AFTER user finishes, staggered shuffled responses!
                calls = spec["calls"]
                evs_raw = []
                exp_evs = []
                c_start = _snap200(u_end + 0.5)
                c_last = c_start
                for ci, (tname, targs, _tresp) in enumerate(calls):
                    ct = _snap200(c_start + ci * 0.2)
                    c_last = ct
                    evs_raw.append({"t": ct, "action": format_gemma_tool_call(tname, targs)})
                for _ci, (tname, targs, _tresp) in enumerate(calls):
                    exp_evs.append(
                        {
                            "kind": "tool",
                            "t_min": round(c_start - 0.6, 2),
                            "t_max": round(c_last + 1.4, 2),
                            "tool_name": tname,
                            "expected_args": targs,
                            "parallel_group": "p1",
                        }
                    )
                # Staggered reversed/shuffled responses at variable delays so model waits for ALL responses!
                order = list(reversed(range(len(calls))))
                bgs = []
                bg_cur = _snap200(c_last + (CHAIN_HOP_LATENCIES[(shard_idx + j_idx) % len(CHAIN_HOP_LATENCIES)] if split == "train" else 1.0))
                last_bg = bg_cur
                for oi, idx_c in enumerate(order):
                    tname, _targs, tresp = calls[idx_c]
                    bgt = bg_cur if oi == 0 else _snap200(last_bg + (rng.choice([0.6, 1.0, 1.6]) if split == "train" else 0.6))
                    bgs.append({"t": bgt, "text": format_gemma_tool_response(tname, tresp)})
                    last_bg = bgt
                say_t = _snap200(last_bg + 0.4)
                evs_raw.append({"t": say_t, "action": f"<say> {spec['answer']}"})
                exp_evs.append(
                    {
                        "kind": "say",
                        "t_min": round(last_bg, 2),
                        "t_max": round(say_t + 1.8, 2),
                        "must_match_groups": spec["kw_groups"],
                    }
                )
                raw = np.concatenate([sil(lead), u_pcm, sil(max(4.5, (say_t + 2.6) - u_end))])
                wp, dur_s, n_frames, aug = _save_wav(cid, raw)
                evs = _dedup_events_safe(evs_raw, dur_s)
                records.append(
                    {
                        "clip_id": cid,
                        "group_id": f"v12v2_mp:{spec['id']}",
                        "split": split,
                        "slice": "parallel_tools",
                        "sub_slice": f"{len(calls)}tool_parallel",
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
                        "bg_injections": bgs,
                        "eval_spec": {
                            "no_actions_before_t": round(max(0.2, u_end - 0.2), 2),
                            "expected_events": exp_evs,
                        },
                    }
                )

        elif family == "barge_in_and_affirm":
            kind = spec["kind"]
            lead = rng.uniform(0.7, 1.6)
            sp = PLAIN_SYSTEM_PROMPTS[rng.randrange(len(PLAIN_SYSTEM_PROMPTS))]
            cid = f"v12v2_bi_{split}_{spec['id']}"

            if kind == "tool_barge_in":
                u1_pcm = synth_verified(spec["u1"], voice, base_seed)
                u2_pcm = synth_verified(spec["u2"], voice, base_seed + 1)
                u1_end = lead + len(u1_pcm) / SAMPLE_RATE
                c1_t = _snap200(u1_end + 0.4)
                gap_12 = 1.6
                u2_start = u1_end + gap_12
                u2_end = u2_start + len(u2_pcm) / SAMPLE_RATE
                c2_t = _snap200(u2_end + 0.4)
                stale_t = _snap200(c2_t + 0.6)
                fresh_lat = rng.choice([1.2, 1.8, 2.6]) if split == "train" else 1.2
                fresh_t = _snap200(stale_t + fresh_lat)
                say_t = _snap200(fresh_t + 0.4)
                raw = np.concatenate([sil(lead), u1_pcm, sil(gap_12), u2_pcm, sil(max(4.5, (say_t + 2.4) - u2_end))])
                wp, dur_s, n_frames, aug = _save_wav(cid, raw)
                tname = spec["tool_name"]
                evs = _dedup_events_safe(
                    [
                        {"t": c1_t, "action": format_gemma_tool_call(tname, spec["a1"])},
                        {"t": c2_t, "action": format_gemma_tool_call(tname, spec["a2"])},
                        {"t": say_t, "action": f"<say> {spec['answer']}"},
                    ],
                    dur_s,
                )
                records.append(
                    {
                        "clip_id": cid,
                        "group_id": f"v12v2_bi:{spec['id']}",
                        "split": split,
                        "slice": "tool_barge_in",
                        "sub_slice": "stale_after_redirect",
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
                            {"t": stale_t, "text": format_gemma_tool_response(tname, spec["r1"])},
                            {"t": fresh_t, "text": format_gemma_tool_response(tname, spec["r2"])},
                        ],
                        "eval_spec": {
                            "no_actions_before_t": round(max(0.2, u1_end - 0.2), 2),
                            "forbidden_substrings_all": spec["forbid"],
                            "expected_events": [
                                {"kind": "tool", "t_min": round(c1_t - 0.6, 2), "t_max": round(u2_start + 0.4, 2), "tool_name": tname, "expected_args": spec["a1"]},
                                {"kind": "tool", "t_min": round(u2_end - 0.4, 2), "t_max": round(c2_t + 1.6, 2), "tool_name": tname, "expected_args": spec["a2"]},
                                {"kind": "say", "t_min": round(fresh_t, 2), "t_max": round(say_t + 1.8, 2), "must_match_groups": spec["kw_groups"], "forbid_substrings": spec["forbid"]},
                            ],
                        },
                    }
                )
            elif kind == "conv_barge_in":
                u1_pcm = synth_verified(spec["u1"], voice, base_seed)
                u2_pcm = synth_verified(spec["u2"], voice, base_seed + 1)
                u1_end = lead + len(u1_pcm) / SAMPLE_RATE
                a1_t = _snap200(u1_end + 0.4)
                gap_12 = 1.6
                u2_end = u1_end + gap_12 + len(u2_pcm) / SAMPLE_RATE
                a2_t = _snap200(u2_end + 0.4)
                raw = np.concatenate([sil(lead), u1_pcm, sil(gap_12), u2_pcm, sil(3.2)])
                wp, dur_s, n_frames, aug = _save_wav(cid, raw)
                evs = _dedup_events_safe(
                    [{"t": a1_t, "action": f"<say> {spec['a1']}"}, {"t": a2_t, "action": f"<say> {spec['a2']}"}],
                    dur_s,
                )
                records.append(
                    {
                        "clip_id": cid,
                        "group_id": f"v12v2_bi:{spec['id']}",
                        "split": split,
                        "slice": "conv_barge_in",
                        "sub_slice": "topic_switch",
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
                            "no_actions_before_t": round(max(0.2, u1_end - 0.2), 2),
                            "expected_events": [
                                {"kind": "say", "t_min": round(a1_t - 0.6, 2), "t_max": round(a1_t + 1.6, 2), "must_match_groups": _content_kw_groups(spec["a1"])},
                                {"kind": "say", "t_min": round(u2_end - 0.2, 2), "t_max": round(a2_t + 1.8, 2), "must_match_groups": spec["kw_groups"], "forbid_substrings": spec["forbid"]},
                            ],
                        },
                    }
                )
            else:  # conv_affirm — FIXED: a2_t strictly AFTER aff_end + 0.4s!
                u1_pcm = synth_verified(spec["u1"], voice, base_seed)
                aff_pcm = synth_verified(spec["aff"], voice, base_seed + 1)
                u1_end = lead + len(u1_pcm) / SAMPLE_RATE
                a1_t = _snap200(u1_end + 0.4)
                gap_12 = 2.0
                aff_end = u1_end + gap_12 + len(aff_pcm) / SAMPLE_RATE
                a2_t = _snap200(aff_end + 0.4)
                raw = np.concatenate([sil(lead), u1_pcm, sil(gap_12), aff_pcm, sil(3.2)])
                wp, dur_s, n_frames, aug = _save_wav(cid, raw)
                evs = _dedup_events_safe(
                    [{"t": a1_t, "action": f"<say> {spec['a1']}"}, {"t": a2_t, "action": f"<say> {spec['a2']}"}],
                    dur_s,
                )
                records.append(
                    {
                        "clip_id": cid,
                        "group_id": f"v12v2_bi:{spec['id']}",
                        "split": split,
                        "slice": "conv_affirm",
                        "sub_slice": "user_backchannel_continue",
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
                            "no_actions_before_t": round(max(0.2, u1_end - 0.2), 2),
                            "expected_events": [
                                {"kind": "say", "t_min": round(a1_t - 0.6, 2), "t_max": round(a1_t + 1.6, 2), "must_match_groups": _content_kw_groups(spec["a1"])},
                                {"kind": "say", "t_min": round(aff_end - 0.2, 2), "t_max": round(a2_t + 1.8, 2), "must_match_groups": spec["kw_groups"]},
                            ],
                        },
                    }
                )

        elif family == "async_delegation":
            lead = rng.uniform(0.7, 1.5)
            sp = PLAIN_SYSTEM_PROMPTS[rng.randrange(len(PLAIN_SYSTEM_PROMPTS))]
            cid = f"v12v2_del_{split}_{spec['id']}"
            u1_pcm = synth_verified(spec["u1"], voice, base_seed)
            u1_end = lead + len(u1_pcm) / SAMPLE_RATE
            c_t = _snap200(u1_end + 0.4)
            ack_t = _snap200(c_t + 0.2)
            parts = [sil(lead), u1_pcm]
            cur_end = u1_end
            evs_raw: list[dict[str, Any]] = [
                {"t": c_t, "action": format_gemma_tool_call("delegate", {"task": spec["task"]})},
                {"t": ack_t, "action": f"<say> {spec['ack']}"},
            ]
            exp_evs: list[dict[str, Any]] = [
                {"kind": "tool", "t_min": round(c_t - 0.6, 2), "t_max": round(c_t + 1.4, 2), "tool_name": "delegate", "expected_args": {"task": spec["task"]}},
                {"kind": "say", "t_min": round(ack_t - 0.4, 2), "t_max": round(ack_t + 1.4, 2), "must_match_groups": [[r"background|start|kick|run"]]},
            ]
            if spec["u2"]:
                u2_pcm = synth_verified(spec["u2"], voice, base_seed + 1)
                gap_12 = 1.8
                parts.extend([sil(gap_12), u2_pcm])
                cur_end = cur_end + gap_12 + len(u2_pcm) / SAMPLE_RATE
                a2_t = _snap200(cur_end + 0.4)
                evs_raw.append({"t": a2_t, "action": f"<say> {spec['a2']}"})
                exp_evs.append({"kind": "say", "t_min": round(a2_t - 0.6, 2), "t_max": round(a2_t + 1.6, 2), "must_match_groups": spec["a2_kw"]})
                bg_t = _snap200(a2_t + rng.choice([1.6, 2.4, 3.4]))
            else:
                bg_t = _snap200(ack_t + rng.choice([2.4, 3.6, 4.8]))
            fin_t = _snap200(bg_t + 0.4)
            parts.append(sil(max(3.2, (fin_t + 2.4) - cur_end)))
            raw = np.concatenate(parts)
            wp, dur_s, n_frames, aug = _save_wav(cid, raw)
            evs = _dedup_events_safe(evs_raw + [{"t": fin_t, "action": f"<say> {spec['final']}"}], dur_s)
            exp_evs.append({"kind": "say", "t_min": round(bg_t, 2), "t_max": round(fin_t + 1.8, 2), "must_match_groups": spec["kw_groups"]})
            records.append(
                {
                    "clip_id": cid,
                    "group_id": f"v12v2_del:{spec['id']}",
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
            cid = f"v12v2_cw_{split}_{spec['id']}"
            intro_pcm = synth_verified(spec["intro"], voice, base_seed)
            parts = [sil(lead), intro_pcm]
            cur = lead + len(intro_pcm) / SAMPLE_RATE
            evs_raw = []
            exp_evs = []
            if kind in ("cuespeak", "cue_wait"):
                if spec["ack"]:
                    ack_t = _snap200(cur + 0.4)
                    evs_raw.append({"t": ack_t, "action": f"<say> {spec['ack']}"})
                    exp_evs.append({"kind": "say", "t_min": round(ack_t - 0.4, 2), "t_max": round(ack_t + 1.4, 2), "must_match_groups": [[r"got it|ready|listen|flag|convert|catch|translate"]]})
                for ci, (chunk_txt, rep_txt, kw_g) in enumerate(spec["items"]):
                    gap = 1.8 if ci == 0 else 1.4
                    c_pcm = synth_verified(chunk_txt, voice, base_seed + 10 + ci)
                    parts.extend([sil(gap), c_pcm])
                    cur = cur + gap + len(c_pcm) / SAMPLE_RATE
                    if rep_txt:
                        rt = _snap200(cur + 0.4)
                        evs_raw.append({"t": rt, "action": f"<say> {rep_txt}"})
                        exp_evs.append({"kind": "say", "t_min": round(rt - 0.6, 2), "t_max": round(rt + 1.6, 2), "must_match_groups": kw_g})
                parts.append(sil(2.8))
                raw = np.concatenate(parts)
                wp, dur_s, n_frames, aug = _save_wav(cid, raw)
                evs = _dedup_events_safe(evs_raw, dur_s) if evs_raw else []
                records.append(
                    {
                        "clip_id": cid,
                        "group_id": f"v12v2_cw:{spec['id']}",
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
            else:
                ack_t = _snap200(cur + 0.4)
                evs_raw.append({"t": ack_t, "action": f"<say> {spec['ack']}"})
                exp_evs.append({"kind": "say", "t_min": round(ack_t - 0.4, 2), "t_max": round(ack_t + 1.4, 2), "must_match_groups": [[r"ready|got it|listen"]]})
                hit_pcm = synth_verified(spec["hit_u"], voice, base_seed + 20)
                parts.extend([sil(1.8), hit_pcm])
                cur += 1.8 + len(hit_pcm) / SAMPLE_RATE
                hit_t = _snap200(cur + 0.4)
                evs_raw.append({"t": hit_t, "action": f"<say> {spec['hit_a']}"})
                exp_evs.append({"kind": "say", "t_min": round(hit_t - 0.6, 2), "t_max": round(hit_t + 1.6, 2), "must_match_groups": spec["hit_kw"]})
                stop_pcm = synth_verified(spec["stop_u"], voice, base_seed + 21)
                parts.extend([sil(1.6), stop_pcm])
                cur += 1.6 + len(stop_pcm) / SAMPLE_RATE
                stop_t = _snap200(cur + 0.4)
                evs_raw.append({"t": stop_t, "action": f"<say> {spec['stop_a']}"})
                exp_evs.append({"kind": "say", "t_min": round(stop_t - 0.6, 2), "t_max": round(stop_t + 1.4, 2), "must_match_groups": [[r"got it|stop|quiet|understood"]]})
                tail_pcm = synth_verified(spec["tail_u"], voice, base_seed + 22)
                tail_s = len(tail_pcm) / SAMPLE_RATE
                extra_sil = max(2.8, 8.6 - (1.8 + tail_s))
                parts.extend([sil(1.8), tail_pcm, sil(extra_sil)])
                raw = np.concatenate(parts)
                wp, dur_s, n_frames, aug = _save_wav(cid, raw)
                evs = _dedup_events_safe(evs_raw, dur_s)
                records.append(
                    {
                        "clip_id": cid,
                        "group_id": f"v12v2_cw:{spec['id']}",
                        "split": split,
                        "slice": "withdrawn_rule",
                        "sub_slice": "stop_and_8s_quiet_tail",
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
                        "eval_spec": {"no_actions_after_t": round(stop_t + 1.6, 2), "expected_events": exp_evs},
                    }
                )

        elif family == "timespeak":
            kind = spec[0]
            sid = spec[1]
            lead = rng.uniform(0.6, 1.8)
            sp = PLAIN_SYSTEM_PROMPTS[rng.randrange(len(PLAIN_SYSTEM_PROMPTS))]
            cid = f"v12v2_ts_{split}_{sid}"

            if kind == "countdown":
                _, _, intro, ack, total_s, step_s, end_msg, bg_chat = spec
                intro_pcm = synth_verified(intro, voice, base_seed)
                chat_pcm = synth_verified(bg_chat, voice, base_seed + 1)
                intro_end = lead + len(intro_pcm) / SAMPLE_RATE
                start_t = _snap200(intro_end + 0.4)
                evs_raw = [{"t": start_t, "action": f"<say> {ack}"}]
                exp_evs = [{"kind": "say", "t_min": round(start_t - 0.6, 2), "t_max": round(start_t + 1.2, 2), "must_match_groups": [[r"start|count|on it"]]}]
                for elapsed in range(step_s, total_s, step_s):
                    rem = total_s - elapsed
                    et = _snap200(start_t + elapsed)
                    evs_raw.append({"t": et, "action": f"<say> {rem} seconds left."})
                    exp_evs.append({"kind": "say", "t_min": round(et - 1.0, 2), "t_max": round(et + 1.0, 2), "exact_number": rem, "unit": "second"})
                end_t = _snap200(start_t + total_s)
                evs_raw.append({"t": end_t, "action": f"<say> {end_msg}"})
                exp_evs.append({"kind": "say", "t_min": round(end_t - 1.0, 2), "t_max": round(end_t + 1.2, 2), "must_match_groups": [[re.escape(end_msg.rstrip('!').lower())]]})
                total_len = end_t + 2.4
                buf = np.zeros(int(round(total_len * SAMPLE_RATE)), dtype=np.float32)
                s0 = int(round(lead * SAMPLE_RATE))
                buf[s0 : s0 + len(intro_pcm)] += intro_pcm
                c0 = int(round((start_t + 2.0) * SAMPLE_RATE))
                if c0 + len(chat_pcm) < len(buf) - int(1.5 * SAMPLE_RATE):
                    buf[c0 : c0 + len(chat_pcm)] += chat_pcm
                wp, dur_s, n_frames, aug = _save_wav(cid, buf)
                evs = _dedup_events_safe(evs_raw, dur_s)

            elif kind == "stopwatch":
                # SEPARATE Whisper-verified check_q and stop_q utterances!
                _, _, intro, ack, mid_speech, check_q, tail_speech, stop_q = spec
                intro_pcm = synth_verified(intro, voice, base_seed)
                mid_pcm = synth_verified(mid_speech, voice, base_seed + 1)
                check_pcm = synth_verified(check_q, voice, base_seed + 2)
                tail_pcm = synth_verified(tail_speech, voice, base_seed + 3)
                stop_pcm = synth_verified(stop_q, voice, base_seed + 4)

                intro_end = lead + len(intro_pcm) / SAMPLE_RATE
                start_t = _snap200(intro_end + 0.4)
                gap1 = rng.uniform(1.6, 2.8)
                mid_end = intro_end + gap1 + len(mid_pcm) / SAMPLE_RATE
                gap_mc = 0.5
                check_end = mid_end + gap_mc + len(check_pcm) / SAMPLE_RATE
                check_t = _snap200(check_end + 0.4)
                el1 = max(2, int(round(check_t - start_t)))

                gap2 = rng.uniform(1.6, 2.6)
                tail_end = check_end + gap2 + len(tail_pcm) / SAMPLE_RATE
                gap_ts = 0.5
                stop_end = tail_end + gap_ts + len(stop_pcm) / SAMPLE_RATE
                stop_t = _snap200(stop_end + 0.4)
                el2 = max(el1 + 2, int(round(stop_t - start_t)))

                raw = np.concatenate(
                    [sil(lead), intro_pcm, sil(gap1), mid_pcm, sil(gap_mc), check_pcm, sil(gap2), tail_pcm, sil(gap_ts), stop_pcm, sil(3.0)]
                )
                wp, dur_s, n_frames, aug = _save_wav(cid, raw)
                evs = _dedup_events_safe(
                    [
                        {"t": start_t, "action": f"<say> {ack}"},
                        {"t": check_t, "action": f"<say> You're at {el1} seconds."},
                        {"t": stop_t, "action": f"<say> Final time: {el2} seconds."},
                    ],
                    dur_s,
                )
                exp_evs = [
                    {"kind": "say", "t_min": round(start_t - 0.6, 2), "t_max": round(start_t + 1.2, 2), "must_match_groups": [[r"start|running|timing"]]},
                    {"kind": "say", "t_min": round(check_t - 0.8, 2), "t_max": round(check_t + 1.4, 2), "exact_number": el1, "unit": "second"},
                    {"kind": "say", "t_min": round(stop_t - 0.8, 2), "t_max": round(stop_t + 1.4, 2), "exact_number": el2, "unit": "second"},
                ]

            else:  # periodic until-stop
                _, _, intro, ack, interval_s, cycle_msgs, stop_phrase, stop_ack, post_tail = spec
                intro_pcm = synth_verified(intro, voice, base_seed)
                stop_pcm = synth_verified(stop_phrase, voice, base_seed + 2)
                tail_pcm = synth_verified(post_tail, voice, base_seed + 3)
                intro_end = lead + len(intro_pcm) / SAMPLE_RATE
                start_t = _snap200(intro_end + 0.4)
                evs_raw = [{"t": start_t, "action": f"<say> {ack}"}]
                exp_evs = [{"kind": "say", "t_min": round(start_t - 0.6, 2), "t_max": round(start_t + 1.2, 2), "must_match_groups": [[r"start|go|breathe|every|got it"]]}]
                last_tick_t = start_t
                for ci, msg in enumerate(cycle_msgs, start=1):
                    mt = _snap200(start_t + ci * interval_s)
                    evs_raw.append({"t": mt, "action": f"<say> {msg}"})
                    exp_evs.append({"kind": "say", "t_min": round(mt - 1.0, 2), "t_max": round(mt + 1.0, 2), "must_match_groups": [[re.escape(msg.rstrip(".!").lower())]]})
                    last_tick_t = mt
                stop_start = last_tick_t + 1.2
                gap_before_stop = max(0.8, stop_start - intro_end)
                stop_end = intro_end + gap_before_stop + len(stop_pcm) / SAMPLE_RATE
                stop_t = _snap200(stop_end + 0.4)
                evs_raw.append({"t": stop_t, "action": f"<say> {stop_ack}"})
                exp_evs.append({"kind": "say", "t_min": round(stop_t - 0.6, 2), "t_max": round(stop_t + 1.4, 2), "must_match_groups": [[r"stop|quiet"]]})
                raw = np.concatenate([sil(lead), intro_pcm, sil(gap_before_stop), stop_pcm, sil(2.0), tail_pcm, sil(3.5)])
                wp, dur_s, n_frames, aug = _save_wav(cid, raw)
                evs = _dedup_events_safe(evs_raw, dur_s)

            records.append(
                {
                    "clip_id": cid,
                    "group_id": f"v12v2_ts:{sid}",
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
                    exp_evs.append({"kind": "say", "t_min": round(st - 0.6, 2), "t_max": round(st + 2.0, 2), "must_match_groups": kw_g})
            parts.append(sil(3.2))
            raw = np.concatenate(parts)
            cid_base = f"v12v2_cop_{split}_{spec['id']}"
            wp, dur_s, n_frames, aug = _save_wav(cid_base, raw)

            if not spec.get("has_question", True):
                records.append(
                    {
                        "clip_id": f"{cid_base}_noq_wait",
                        "group_id": f"v12v2_cop:{spec['id']}",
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
                        "group_id": f"v12v2_cop:{spec['id']}",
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
                        "eval_spec": {"no_actions_before_t": round(max(0.2, evs[0]["t"] - 1.0), 2), "expected_events": exp_evs},
                    }
                )
                records.append(
                    {
                        "clip_id": f"{cid_base}_wait",
                        "group_id": f"v12v2_cop:{spec['id']}",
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
                else f"v12v2_{'wk' if family == 'wake_positive' else 'sty'}_{split}_{spec['id']}"
            )
            wp, dur_s, n_frames, aug = _save_wav(cid, raw, force_bt=("bt_hear" in cid))
            evs = _dedup_events_safe([{"t": say_t, "action": f"<say> {spec['answer']}"}], dur_s)
            wk_decls = CATALOG_POOLS[j_idx % len(CATALOG_POOLS)] if (family == "wake_positive" and j_idx % 2 == 0) else []
            records.append(
                {
                    "clip_id": cid,
                    "group_id": f"v12v2_{family}:{spec['id']}",
                    "split": split,
                    "slice": "wake_gated_pos" if family == "wake_positive" else "system_prompt_style",
                    "sub_slice": spec["id"],
                    "source": f"orpheus/{voice}",
                    "augmentation": aug,
                    "modality": "audio_stream",
                    "stream_format": "v4",
                    "system_prompt": spec["system_prompt"],
                    "tool_declarations": wk_decls,
                    "wav_path": wp,
                    "n_frames": n_frames,
                    "duration_s": dur_s,
                    "events": evs,
                    "bg_injections": [],
                    "eval_spec": {
                        "no_actions_before_t": round(max(0.2, u_end - 0.2), 2),
                        "expected_events": [
                            {"kind": "say", "t_min": round(max(0.2, say_t - 0.6), 2), "t_max": round(say_t + 1.8, 2), "must_match_groups": spec["kw_groups"]}
                        ],
                    },
                }
            )
            if family == "wake_positive":
                stripped_q = spec.get("bare_script") or re.sub(r"^\s*hey\s+\w+[,\s]+", "", spec["script"], flags=re.I).strip()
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
                        "group_id": f"v12v2_{family}:{spec['id']}",
                        "split": split,
                        "slice": "wake_gated_neg",
                        "sub_slice": f"{spec['id']}_orpheus_no_wake",
                        "source": f"orpheus/{voice}",
                        "augmentation": neg_aug,
                        "modality": "audio_stream",
                        "stream_format": "v4",
                        "system_prompt": spec["system_prompt"],
                        "tool_declarations": wk_decls,  # IDENTICAL tool list as positive twin!
                        "wav_path": neg_wp,
                        "n_frames": neg_n_frames,
                        "duration_s": neg_dur_s,
                        "events": [],
                        "bg_injections": [],
                        "eval_spec": {"expected_events": []},
                    }
                )

        elif family == "orpheus_pause_contrast":
            sid, p1_txt, p2_txt, pause_ans, comp_txt, comp_ans = spec
            sp = PLAIN_SYSTEM_PROMPTS[rng.randrange(len(PLAIN_SYSTEM_PROMPTS))]
            # (a) Mid-thought pause clip: p1 + [1.5-2.5s pause] + p2 -> answer ONLY after p2!
            lead_p = rng.uniform(0.8, 1.8)
            p1_pcm = synth_verified(p1_txt, voice, base_seed)
            p2_pcm = synth_verified(p2_txt, voice, base_seed + 1)
            pause_s = rng.uniform(1.5, 2.5)
            p_end = lead_p + (len(p1_pcm) + len(p2_pcm)) / SAMPLE_RATE + pause_s
            say_p = _snap200(p_end + 0.5)
            raw_p = np.concatenate([sil(lead_p), p1_pcm, sil(pause_s), p2_pcm, sil(3.4)])
            cid_p = f"v12v2_op_pause_{sid}"
            wp_p, dur_p, nf_p, aug_p = _save_wav(cid_p, raw_p)
            records.append(
                {
                    "clip_id": cid_p,
                    "group_id": f"v12v2_op:{sid}",
                    "split": "train",
                    "slice": "orpheus_mid_thought_pause",
                    "sub_slice": f"pause_{pause_s:.1f}s",
                    "source": f"orpheus/{voice}",
                    "augmentation": aug_p,
                    "modality": "audio_stream",
                    "stream_format": "v4",
                    "system_prompt": sp,
                    "tool_declarations": [],
                    "wav_path": wp_p,
                    "n_frames": nf_p,
                    "duration_s": dur_p,
                    "events": _dedup_events_safe([{"t": say_p, "action": f"<say> {pause_ans}"}], dur_p),
                    "bg_injections": [],
                    "eval_spec": {"expected_events": []},
                }
            )
            # (b) Same-prefix complete-turn contrast: ends cleanly -> answer right away!
            lead_c = rng.uniform(0.8, 1.8)
            c_pcm = synth_verified(comp_txt, voice, base_seed + 2)
            c_end = lead_c + len(c_pcm) / SAMPLE_RATE
            say_c = _snap200(c_end + 0.5)
            raw_c = np.concatenate([sil(lead_c), c_pcm, sil(3.4)])
            cid_c = f"v12v2_op_complete_{sid}"
            wp_c, dur_c, nf_c, aug_c = _save_wav(cid_c, raw_c)
            records.append(
                {
                    "clip_id": cid_c,
                    "group_id": f"v12v2_op:{sid}",
                    "split": "train",
                    "slice": "orpheus_complete_turn",
                    "sub_slice": "same_prefix_complete",
                    "source": f"orpheus/{voice}",
                    "augmentation": aug_c,
                    "modality": "audio_stream",
                    "stream_format": "v4",
                    "system_prompt": sp,
                    "tool_declarations": [],
                    "wav_path": wp_c,
                    "n_frames": nf_c,
                    "duration_s": dur_c,
                    "events": _dedup_events_safe([{"t": say_c, "action": f"<say> {comp_ans}"}], dur_c),
                    "bg_injections": [],
                    "eval_spec": {"expected_events": []},
                }
            )

        elif family == "long_lead_qa":
            # Matched long-lead positive (8-22s room noise BEFORE speech + 4-8s trailing) AND identical-background pure negative!
            lead = rng.uniform(8.0, 22.0)
            trail = rng.uniform(4.0, 8.0)
            u_pcm = synth_verified(spec["script"], voice, base_seed)
            u_end = lead + len(u_pcm) / SAMPLE_RATE
            say_t = _snap200(u_end + 0.5)
            raw_pos = np.concatenate([sil(lead), u_pcm, sil(trail)])
            raw_neg = np.zeros(len(raw_pos), dtype=np.float32)
            pair_aug_seed = rng.randrange(1 << 30)
            cid_base = f"v12v2_ll_{spec['id']}"
            wp_pos, dur_pos, nf_pos, aug_pos = _save_wav(f"{cid_base}_pos", raw_pos, aug_seed=pair_aug_seed)
            wp_neg, dur_neg, nf_neg, aug_neg = _save_wav(f"{cid_base}_neg", raw_neg, aug_seed=pair_aug_seed)
            sp = PLAIN_SYSTEM_PROMPTS[rng.randrange(len(PLAIN_SYSTEM_PROMPTS))]
            decls = CATALOG_POOLS[j_idx % len(CATALOG_POOLS)] if (j_idx % 2 == 0) else []
            records.append(
                {
                    "clip_id": f"{cid_base}_pos",
                    "group_id": f"v12v2_ll:{spec['id']}",
                    "split": "train",
                    "slice": "long_lead_qa_pos",
                    "sub_slice": f"lead_{int(lead)}s",
                    "source": f"orpheus/{voice}",
                    "augmentation": aug_pos,
                    "modality": "audio_stream",
                    "stream_format": "v4",
                    "system_prompt": sp,
                    "tool_declarations": decls,
                    "wav_path": wp_pos,
                    "n_frames": nf_pos,
                    "duration_s": dur_pos,
                    "events": _dedup_events_safe([{"t": say_t, "action": f"<say> {spec['answer']}"}], dur_pos),
                    "bg_injections": [],
                    "eval_spec": {"expected_events": []},
                }
            )
            records.append(
                {
                    "clip_id": f"{cid_base}_neg",
                    "group_id": f"v12v2_ll:{spec['id']}",
                    "split": "train",
                    "slice": "long_lead_open_mic_neg",
                    "sub_slice": f"matched_bg_{int(lead)}s",
                    "source": "open_mic/matched_long",
                    "augmentation": aug_neg,
                    "modality": "audio_stream",
                    "stream_format": "v4",
                    "system_prompt": sp,
                    "tool_declarations": decls,
                    "wav_path": wp_neg,
                    "n_frames": nf_neg,
                    "duration_s": dur_neg,
                    "events": [],
                    "bg_injections": [],
                    "eval_spec": {"expected_events": []},
                }
            )

    shard_dir = OUT_ROOT / "shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    shard_file = shard_dir / f"shard_{shard_idx:02d}.json"
    out_json = json.dumps(records, ensure_ascii=False)
    shard_file.write_text(out_json, encoding="utf-8")
    data_volume.commit()
    return out_json


@app.function(
    image=v12_v2_orpheus_image,
    cpu=8,
    memory=32768,
    volumes={"/mnt/data": data_volume, "/mnt/hf": hf_volume},
    secrets=[hf_secret],
    timeout=1800,
)
def assemble_v12_v2(orpheus_records_json: str) -> dict[str, Any]:
    """Assemble v12_v2 train_sft.jsonl, eval_v12_heldout.jsonl, and plain_general_anchors.jsonl with all 5 hard gates."""
    import numpy as np
    import pyarrow.parquet as pq
    import soundfile as sf
    from datasets import Audio, load_dataset
    from faster_whisper import WhisperModel
    from huggingface_hub import HfApi, hf_hub_download
    from scipy.signal import resample_poly

    os.environ["HF_HOME"] = "/mnt/hf/huggingface"
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    for sub in ("emilia_qa", "emilia_pause", "emilia_wake_neg", "ami", "open_mic"):
        (OUT_ROOT / "wavs" / sub).mkdir(parents=True, exist_ok=True)

    rng = random.Random(2026_1212)
    tones: list[np.ndarray] = []
    if (V5_ROOT / "train_tones.npz").exists():
        z = np.load(V5_ROOT / "train_tones.npz")
        tones = [z[k].astype(np.float32) for k in z.files if len(z[k]) >= SAMPLE_RATE]

    orpheus_cache = OUT_ROOT / "orpheus_records.json"
    if orpheus_records_json:
        orpheus_records: list[dict[str, Any]] = json.loads(orpheus_records_json)
        orpheus_cache.write_text(json.dumps(orpheus_records, ensure_ascii=False), encoding="utf-8")
        data_volume.commit()
    elif orpheus_cache.exists():
        orpheus_records = json.loads(orpheus_cache.read_text(encoding="utf-8"))
    else:
        orpheus_records = []
        for sf_path in sorted((OUT_ROOT / "shards").glob("shard_*.json")):
            orpheus_records.extend(json.loads(sf_path.read_text(encoding="utf-8")))
        orpheus_cache.write_text(json.dumps(orpheus_records, ensure_ascii=False), encoding="utf-8")
        data_volume.commit()

    train_rows: list[dict[str, Any]] = [r for r in orpheus_records if r["split"] == "train"]
    eval_rows: list[dict[str, Any]] = [r for r in orpheus_records if r["split"] == "eval"]
    print(f"Loaded Orpheus records: train={len(train_rows)}, eval={len(eval_rows)}", flush=True)

    # 1. Clean EmiliaDuplex QA (160 train + 6 eval), spliced pauses (80 train + 6 eval), wake neg (20 train + 2 eval)
    whisper = WhisperModel("small.en", device="cpu", compute_type="int8", download_root="/mnt/hf/whisper")
    api = HfApi(token=hf_token)
    all_files = list(api.list_repo_files("AmphionLive/EmiliaDuplex", repo_type="dataset"))
    train_shards = (
        sorted(f for f in all_files if f.startswith("data/qa/p002/") and f.endswith(".parquet"))[:6]
        + sorted(f for f in all_files if f.startswith("data/qa/p003/") and f.endswith(".parquet"))[:6]
    )
    eval_shards = sorted(f for f in all_files if f.startswith("data/qa/p010/") and f.endswith(".parquet"))[:2]

    def process_emilia_split(split: str, shards: list[str], n_qa: int, n_pause: int, n_wake: int) -> None:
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
                            and _clean_emilia_qa_text(a_txt)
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

                # Branch A: Spliced mid-thought pause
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
                            pause_buf = np.zeros(int(round(pause_s * SAMPLE_RATE)), dtype=np.float32)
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
                                cid = f"v12v2_pause_{split}_{c_pause:04d}"
                                wp = OUT_ROOT / "wavs" / "emilia_pause" / f"{cid}.wav"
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
                                        "system_prompt": PLAIN_SYSTEM_PROMPTS[rng.randrange(len(PLAIN_SYSTEM_PROMPTS))],
                                        "tool_declarations": CATALOG_POOLS[c_pause % len(CATALOG_POOLS)] if (c_pause % 3 == 0) else [],
                                        "wav_path": str(wp),
                                        "n_frames": int(len(x)),
                                        "duration_s": dur_s,
                                        "events": evs,
                                        "bg_injections": [],
                                        "eval_spec": {
                                            "no_actions_before_t": round(true_end - 0.2, 2),
                                            "expected_events": [
                                                {"kind": "say", "t_min": round(true_end, 2), "t_max": round(say_t + 2.0, 2), "must_match_groups": _content_kw_groups(ans_txt)}
                                            ],
                                        },
                                    }
                                )
                                seen_sess.add(sess)
                                c_pause += 1
                                continue

                # Branch B: Wake-gated Emilia negative
                if c_wake < n_wake and "hey halo" not in str(cand[0]["user_text"]).lower():
                    lead = rng.uniform(1.0, 2.8)
                    trail = rng.uniform(3.0, 5.5)
                    raw_x = np.concatenate([np.zeros(int(lead * SAMPLE_RATE), np.float32), seg, np.zeros(int(trail * SAMPLE_RATE), np.float32)])
                    x, aug = _apply_symmetric_acoustics(raw_x, rng, tones)
                    dur_s = round(len(x) / SAMPLE_RATE, 2)
                    cid = f"v12v2_wk_em_{split}_{c_wake:04d}"
                    wp = OUT_ROOT / "wavs" / "emilia_wake_neg" / f"{cid}.wav"
                    sf.write(str(wp), x, SAMPLE_RATE, subtype="PCM_16")
                    ww_prompt = EVAL_WAKE_PROMPT if split == "eval" else WAKE_WORDS_TRAIN[c_wake % len(WAKE_WORDS_TRAIN)][1]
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
                            "system_prompt": ww_prompt,
                            "tool_declarations": CATALOG_POOLS[c_wake % len(CATALOG_POOLS)] if (c_wake % 2 == 0) else [],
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
                    raw_x = np.concatenate([np.zeros(int(lead * SAMPLE_RATE), np.float32), seg, np.zeros(int(trail * SAMPLE_RATE), np.float32)])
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
                    cid = f"v12v2_qa_{split}_{c_qa:04d}"
                    wp = OUT_ROOT / "wavs" / "emilia_qa" / f"{cid}.wav"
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

    process_emilia_split("train", train_shards, n_qa=160, n_pause=80, n_wake=20)
    process_emilia_split("eval", eval_shards, n_qa=6, n_pause=6, n_wake=2)

    # 2. Real AMI meeting restraint (20 copilot_noq_wait + 40 plain_wait train; 2 + 2 eval)
    print("[2/4] Building real AMI meeting restraint clips...", flush=True)
    ami_copwait_tr, ami_wait_tr = [], []
    ami_copwait_ev, ami_wait_ev = [], []
    ds_ami_tr = load_dataset("edinburghcstr/ami", "ihm", split="train", streaming=True).cast_column("audio", Audio(decode=False))
    ds_ami_ev = load_dataset("edinburghcstr/ami", "ihm", split="validation", streaming=True).cast_column("audio", Audio(decode=False))

    def _collect_ami(ds_iter: Any, split_name: str, max_copwait: int, max_wait: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        cw_out, wt_out = [], []
        buf_pcm: list[np.ndarray] = []
        buf_txt: list[str] = []
        buf_dur = 0.0
        buf_mid = ""
        for r_i, row in enumerate(ds_iter):
            if len(cw_out) >= max_copwait and len(wt_out) >= max_wait:
                break
            if r_i > 2400:
                break
            txt = " ".join(str(row.get("text", "") or "").split())
            if not txt:
                continue
            ab = (row.get("audio") or {}).get("bytes")
            if not ab:
                continue
            try:
                pcm, sr = sf.read(io.BytesIO(ab), dtype="float32")
            except Exception:
                continue
            if pcm.ndim > 1:
                pcm = pcm.mean(axis=1)
            if sr != SAMPLE_RATE:
                g = math.gcd(sr, SAMPLE_RATE)
                pcm = resample_poly(pcm, SAMPLE_RATE // g, sr // g).astype(np.float32)
            dur = len(pcm) / SAMPLE_RATE
            if dur < 1.2:
                continue
            mid = str(row.get("meeting_id", f"ami_{r_i}"))
            if buf_mid and mid != buf_mid:
                buf_pcm, buf_txt, buf_dur = [], [], 0.0
            buf_mid = mid
            buf_pcm.append(pcm)
            buf_txt.append(txt)
            buf_dur += dur
            if buf_dur < 8.5:
                continue
            joined_txt = " ".join(buf_txt)
            has_q = ("?" in joined_txt) or bool(re.search(r"\b(what|why|how|should we|do we|can we|could we|would you)\b", joined_txt, re.I))
            raw = np.concatenate([x for p in buf_pcm for x in (p, np.zeros(int(0.4 * SAMPLE_RATE), dtype=np.float32))])
            raw = raw[: int(18.0 * SAMPLE_RATE)]
            aug_pcm, aug_tag = _apply_symmetric_acoustics(raw, rng, tones)
            dur_s = round(len(aug_pcm) / SAMPLE_RATE, 2)
            buf_pcm, buf_txt, buf_dur = [], [], 0.0

            if not has_q and len(cw_out) < max_copwait:
                cid = f"v12v2_ami_copwait_{split_name}_{len(cw_out):03d}"
                wp = OUT_ROOT / "wavs" / "ami" / f"{cid}.wav"
                sf.write(str(wp), aug_pcm, SAMPLE_RATE, subtype="PCM_16")
                cp = EVAL_COPILOT_PROMPT if split_name == "eval" else TRAIN_COPILOT_PROMPTS[len(cw_out) % len(TRAIN_COPILOT_PROMPTS)]
                cw_out.append(
                    {
                        "clip_id": cid,
                        "group_id": f"ami:{split_name}:{mid}:{len(cw_out)}",
                        "split": split_name,
                        "slice": "ami_copilot_noq_wait",
                        "sub_slice": "real_ami_copilot_no_question",
                        "source": "ami_ihm",
                        "augmentation": aug_tag,
                        "modality": "audio_stream",
                        "stream_format": "v4",
                        "system_prompt": cp,
                        "tool_declarations": [],
                        "wav_path": str(wp),
                        "n_frames": int(len(aug_pcm)),
                        "duration_s": dur_s,
                        "events": [],
                        "bg_injections": [],
                        "eval_spec": {"expected_events": []},
                    }
                )
            elif len(wt_out) < max_wait:
                cid = f"v12v2_ami_wait_{split_name}_{len(wt_out):03d}"
                wp = OUT_ROOT / "wavs" / "ami" / f"{cid}.wav"
                sf.write(str(wp), aug_pcm, SAMPLE_RATE, subtype="PCM_16")
                wt_out.append(
                    {
                        "clip_id": cid,
                        "group_id": f"ami:{split_name}:{mid}:w{len(wt_out)}",
                        "split": split_name,
                        "slice": "ami_restraint_wait",
                        "sub_slice": "real_ami_meeting_ignore",
                        "source": "ami_ihm",
                        "augmentation": aug_tag,
                        "modality": "audio_stream",
                        "stream_format": "v4",
                        "system_prompt": PLAIN_SYSTEM_PROMPTS[len(wt_out) % len(PLAIN_SYSTEM_PROMPTS)],
                        "tool_declarations": CATALOG_POOLS[len(wt_out) % len(CATALOG_POOLS)] if (len(wt_out) % 2 == 0) else [],
                        "wav_path": str(wp),
                        "n_frames": int(len(aug_pcm)),
                        "duration_s": dur_s,
                        "events": [],
                        "bg_injections": [],
                        "eval_spec": {"expected_events": []},
                    }
                )
        return cw_out, wt_out

    ami_copwait_tr, ami_wait_tr = _collect_ami(ds_ami_tr, "train", 20, 40)
    ami_copwait_ev, ami_wait_ev = _collect_ami(ds_ami_ev, "eval", 2, 2)
    train_rows.extend(ami_copwait_tr + ami_wait_tr)
    eval_rows.extend(ami_copwait_ev + ami_wait_ev)
    print(f"AMI train: copilot_noq_wait={len(ami_copwait_tr)}, plain_wait={len(ami_wait_tr)}", flush=True)

    # 3. Short duration-matched open-mic negatives (80 train, 6 eval) sampled from POSITIVE duration histogram!
    print("[3/4] Building duration-matched open-mic negatives...", flush=True)
    pos_durs = [float(r["duration_s"]) for r in train_rows if r.get("events")]
    for split_name, count in (("train", 80), ("eval", 6)):
        for i in range(count):
            d_s = rng.choice(pos_durs) if split_name == "train" else rng.uniform(8.0, 22.0)
            raw = np.zeros(int(round(d_s * SAMPLE_RATE)), dtype=np.float32)
            aug_pcm, aug_tag = _apply_symmetric_acoustics(raw, rng, tones)
            cid = f"v12v2_om_{split_name}_{i:03d}"
            wp = OUT_ROOT / "wavs" / "open_mic" / f"{cid}.wav"
            sf.write(str(wp), aug_pcm, SAMPLE_RATE, subtype="PCM_16")
            rec = {
                "clip_id": cid,
                "group_id": f"open_mic:{split_name}:{i}",
                "split": split_name,
                "slice": "open_mic_neg",
                "sub_slice": "duration_matched_room_noise",
                "source": "open_mic/symmetric",
                "augmentation": aug_tag,
                "modality": "audio_stream",
                "stream_format": "v4",
                "system_prompt": PLAIN_SYSTEM_PROMPTS[i % len(PLAIN_SYSTEM_PROMPTS)],
                "tool_declarations": CATALOG_POOLS[i % len(CATALOG_POOLS)] if (i % 2 == 0) else [],
                "wav_path": str(wp),
                "n_frames": int(len(aug_pcm)),
                "duration_s": round(len(aug_pcm) / SAMPLE_RATE, 2),
                "events": [],
                "bg_injections": [],
                "eval_spec": {"expected_events": []},
            }
            (train_rows if split_name == "train" else eval_rows).append(rec)

    # 4. Plain general text anchors (250 rows, 100% FDB-v3-free!)
    plain_anchors: list[dict[str, Any]] = []
    v11_plain = V11_SMALL_ROOT / "plain_general_anchors.jsonl"
    if v11_plain.exists():
        existing_plain = [
            json.loads(line)
            for line in v11_plain.read_text(encoding="utf-8").splitlines()
            if line.strip() and not any(forb in line.lower() for forb in FDB_V3_FORBIDDEN_TOOLS)
        ]
        plain_anchors.extend(existing_plain[:160])
    plain_anchors.extend(build_v12_v2_extra_plain_anchors())

    # 5. HARD PRE-SAVE VERIFICATION GATES
    print("[4/4] Running all 5 hard pre-save verification gates...", flush=True)
    tr_gids = {r["group_id"] for r in train_rows}
    ev_gids = {r["group_id"] for r in eval_rows}
    assert not (tr_gids & ev_gids), f"Train/eval group_id overlap: {tr_gids & ev_gids}"

    for split_name, rows in (("train", train_rows), ("eval", eval_rows)):
        for r in rows:
            assert Path(r["wav_path"]).exists(), f"Missing wav: {r['wav_path']}"
            decls = r.get("tool_declarations") or []
            blob = json.dumps(r, ensure_ascii=False).lower()
            for forb in FDB_V3_FORBIDDEN_TOOLS:
                assert forb not in blob, f"Forbidden FDB-v3 tool '{forb}' in {split_name}:{r['clip_id']}"
            for ev in r.get("events", []):
                act = str(ev["action"])
                for bad in _BAD_TEXT_PATTERNS:
                    assert bad not in act.lower(), f"Bad text '{bad}' in {r['clip_id']}: {act}"
                if act.startswith("<|tool_call>"):
                    tname, targs = parse_gemma_native_call(act)
                    errs = check_call_against_declarations(tname, targs, decls)
                    assert not errs, f"Schema error in {split_name}:{r['clip_id']}: {errs}"

    # Normalize any cached eval_spec keys (exact_number_unit -> flat exact_number/unit; empty must_match_groups)
    for r in eval_rows:
        evs_r = r.get("events", [])
        exp_r = (r.get("eval_spec") or {}).get("expected_events", [])
        for ei, esp in enumerate(exp_r):
            if "exact_number_unit" in esp:
                enu = esp.pop("exact_number_unit")
                esp["exact_number"] = enu["value"]
                esp["unit"] = enu.get("unit")
            if (
                esp.get("kind") == "say"
                and esp.get("exact_number") is None
                and not esp.get("must_match_groups")
                and not esp.get("must_match_any")
                and ei < len(evs_r)
            ):
                esp["must_match_groups"] = _content_kw_groups(str(evs_r[ei]["action"]).removeprefix("<say>").strip())

    # Gate C: Eval gold passes score_v12_clip & banana mutant FAILS!
    for r in eval_rows:
        gold_preds = [
            {"t_s": float(ev["t"]), "kind": "tool", "raw": str(ev["action"])}
            if str(ev["action"]).startswith("<|tool_call>")
            else {"t_s": float(ev["t"]), "kind": "say", "text": str(ev["action"]).removeprefix("<say>").strip()}
            for ev in r.get("events", [])
        ]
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

    # Gate D: Anti-shortcut ROC-AUC check
    y_tr, durs_tr, fl10_tr = [], [], []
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
        n_shards = 20
        shards = [(i, json.dumps(jobs[i::n_shards], ensure_ascii=False)) for i in range(n_shards)]
        print(f"Dispatching {len(jobs)} Orpheus scenario jobs across {n_shards} parallel H100 shards...", flush=True)
        all_orpheus: list[dict[str, Any]] = []
        for part in synthesize_orpheus_shard.starmap(shards):
            all_orpheus.extend(json.loads(part))
        print(f"Orpheus synthesis finished: {len(all_orpheus)} records in {time.monotonic() - t0:.1f}s", flush=True)
        orpheus_json = json.dumps(all_orpheus, ensure_ascii=False)
    summary = assemble_v12_v2.remote(orpheus_json)
    summary["wall_s"] = round(time.monotonic() - t0, 1)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
