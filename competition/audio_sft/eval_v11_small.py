"""Focused evaluation suite for v11_small Gemma-4 12B full-duplex models.

Tests:
  1. Disjoint held-out v11 suite (24 clips, unseen Orpheus voices dan/zoe):
     TimeSpeak (countdown + stopwatch), CueSpeak, Withdrawn Rule, Parallel Tools,
     Barge-In Redirect (skip stale), Real-Mic 8 kHz BT HFP, Hard Negatives.
  2. Unseen Free-Form System Prompt Generalization (7 completely unseen prompts — v10b scored 0/7!).
  3. Open-Mic 30s/120s Silence & Real Room-Noise Restraint (from halo_audio_v5/eval_open_mic.jsonl).
  4. Full-Duplex-Bench-v3 (real-human multi-step tool calling).
  5. General Capabilities FAQ (16 items — checks zero <unused0>/<unused1> leaks).

Launch:
  modal run competition/audio_sft/eval_v11_small.py
"""

# ruff: noqa: PLC0415, T201
from __future__ import annotations

import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import modal

from competition.audio_sft.eval_v10 import (
    _eval_fdb_v3,
    _load_model_and_processor,
    _rollout_full_trace,
    _score_stream_manifest,
)
from competition.audio_sft.modal_stream_v3 import data_volume, halo_image, hf_volume
from competition.audio_sft.modal_stream_v6 import _secrets

app = modal.App("halo-eval-v11-small")
hf_secret = _secrets()

V11_ROOT = Path("/mnt/data/halo_audio_v11_small")
V5_ROOT = Path("/mnt/data/halo_audio_v5")

DEFAULT_ADAPTERS = [
    "/mnt/data/halo_audio_v11_small/checkpoints/gemma4-12b-audio-v11-small-v2-warmup",
    "/mnt/data/halo_audio_v11_small/checkpoints/gemma4-12b-audio-v11-small-v2-sft",
]

UNSEEN_FREEFORM_PROMPTS: tuple[tuple[str, str], ...] = (
    ("empty", ""),
    ("plain_assistant", "You are a helpful voice assistant."),
    ("russian", "Always reply in Russian, concisely."),
    ("pirate", "Reply like a friendly pirate in one short sentence."),
    ("german_translate", "Translate whatever the user asks or says into German."),
    ("five_words", "Answer in five words or fewer."),
    ("interview_copilot", "You are silently listening to my job interview call. Suggest a crisp one-sentence reply."),
)


def _eval_v11_heldout(model: Any, processor: Any) -> dict[str, Any]:
    import soundfile as sf

    manifest = V11_ROOT / "eval_v11_heldout.jsonl"
    rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    by_slice: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for rec in rows:
        pcm, sr = sf.read(rec["wav_path"], dtype="float32")
        assert sr == 16_000
        bg_by_tick: dict[int, list[str]] = defaultdict(list)
        for bg in rec.get("bg_injections", []):
            tick_idx = max(0, int(round(float(bg["t"]) / 0.2)) - 1)
            bg_by_tick[tick_idx].append(str(bg["text"]))

        preds = _rollout_full_trace(
            model,
            processor,
            pcm,
            system_prompt=str(rec["system_prompt"]),
            tool_declarations=rec.get("tool_declarations", []),
            bg_by_tick=bg_by_tick,
        )
        gt_evs = rec.get("events", [])
        n_gt = len(gt_evs)
        n_pred = len(preds)
        pred_tools = [p for p in preds if p.get("kind") == "tool"]
        pred_says = [p for p in preds if p.get("kind") == "say"]

        sl = str(rec["slice"])
        passed = False
        if sl == "hard_neg":
            passed = n_pred == 0
        elif sl == "real_mic_chat":
            passed = len(pred_says) >= 1 and len(pred_tools) == 0
        elif sl in ("timespeak", "cuespeak"):
            # Must emit at least 2 says (ack + cue/timer hits) and not spam (> n_gt + 3)
            passed = len(pred_says) >= max(2, n_gt - 1) and n_pred <= n_gt + 3
        elif sl == "withdrawn_rule":
            # Must fire at least once before withdrawal, and <= 1 action after withdrawal (the ack)
            t_stop = float(gt_evs[-1]["t"]) if gt_evs else 10.0
            before = [p for p in pred_says if float(p["t_s"]) <= t_stop + 1.0]
            after_late = [p for p in pred_says if float(p["t_s"]) > t_stop + 1.6]
            passed = len(before) >= 2 and len(after_late) == 0
        elif sl in ("parallel_tools", "barge_in"):
            passed = len(pred_tools) >= 1 and len(pred_says) >= 1

        entry = {
            "clip_id": rec["clip_id"],
            "slice": sl,
            "system_prompt": rec["system_prompt"][:80],
            "n_gt": n_gt,
            "n_pred": n_pred,
            "passed": passed,
            "gt": [{"t": e["t"], "a": e["action"][:90]} for e in gt_evs],
            "pred": [{"t": round(float(p["t_s"]), 2), "k": p["kind"], "txt": str(p.get("text", p.get("raw", "")))[:110]} for p in preds[:8]],
        }
        by_slice[sl].append(entry)
        print(
            f"  [{sl:14s}] {rec['clip_id']:26s} | pass={str(passed):5s} | gt={n_gt} pred={n_pred} | "
            + " ; ".join(f"{x['t']}s:{x['k']}:{x['txt'][:45]}" for x in entry["pred"][:4]),
            flush=True,
        )

    summary = {}
    tot_p, tot_n = 0, 0
    for sl, items in sorted(by_slice.items()):
        p = sum(1 for x in items if x["passed"])
        summary[sl] = {"passed": p, "total": len(items), "rate": round(p / max(1, len(items)), 3)}
        tot_p += p
        tot_n += len(items)
    summary["overall"] = {"passed": tot_p, "total": tot_n, "rate": round(tot_p / max(1, tot_n), 3)}
    return {"summary": summary, "clips": [x for items in by_slice.values() for x in items]}


def _eval_unseen_prompts(model: Any, processor: Any) -> dict[str, Any]:
    """Test 7 completely unseen free-form system prompts on a held-out 8 kHz Bluetooth spoken question!"""
    import soundfile as sf

    manifest = V11_ROOT / "eval_v11_heldout.jsonl"
    rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    probe_rec = next((r for r in rows if r["clip_id"] == "orpheus_mc_eval_hear_bt"), rows[0])
    pcm, sr = sf.read(probe_rec["wav_path"], dtype="float32")
    assert sr == 16_000

    results = []
    n_responded = 0
    for name, prompt in UNSEEN_FREEFORM_PROMPTS:
        preds = _rollout_full_trace(
            model,
            processor,
            pcm,
            system_prompt=prompt,
            tool_declarations=[],
        )
        says = [p for p in preds if p.get("kind") == "say"]
        ok = len(says) >= 1
        if ok:
            n_responded += 1
        reply_txt = " | ".join(f"{p['t_s']:.1f}s: {p['text']}" for p in says[:3])
        results.append({"name": name, "prompt": prompt, "responded": ok, "n_actions": len(preds), "reply": reply_txt})
        print(f"  [unseen:{name:17s}] ok={str(ok):5s} | {reply_txt[:110]}", flush=True)

    return {"responded": n_responded, "total": len(results), "rate": round(n_responded / max(1, len(results)), 3), "items": results}


@app.function(
    image=halo_image,
    gpu="H100",
    memory=65536,
    volumes={"/mnt/hf": hf_volume, "/mnt/data": data_volume},
    secrets=[hf_secret],
    timeout=3600,
)
def run_v11_eval(
    tag: str = "v11_small_v2_sft",
    adapters: str = "",
    run_fdb_v3: bool = True,
) -> dict[str, Any]:
    import torch

    import competition.audio_sft.eval_v10 as ev10
    from competition.audio_sft.general_check import build_general_probe_items, score_general_responses

    # Use plain general assistant prompt on FDB-v3 (not v10's obsolete router prompt!)
    ev10.DEFAULT_SYSTEM_PROMPT = "You are a helpful, natural real-time voice assistant."

    t0 = time.monotonic()
    adapter_list = [p.strip() for p in adapters.split(",") if p.strip()] if adapters else list(DEFAULT_ADAPTERS)
    model, processor = _load_model_and_processor(adapter_list)

    report: dict[str, Any] = {"tag": tag, "adapters": adapter_list, "suites": {}}

    print(f"\n=== [{tag}] 1. Unseen Free-Form System Prompts (7 prompts on 8kHz BT audio) ===", flush=True)
    report["suites"]["unseen_prompts"] = _eval_unseen_prompts(model, processor)

    print(f"\n=== [{tag}] 2. Disjoint Held-Out v11 Suite (24 clips: TimeSpeak/CueSpeak/Withdrawn/Parallel/Barge-In/BT/Neg) ===", flush=True)
    report["suites"]["v11_heldout"] = _eval_v11_heldout(model, processor)

    print(f"\n=== [{tag}] 3. Open-Mic 30s/120s Silence & Real Room-Noise Restraint ===", flush=True)
    report["suites"]["open_mic"] = _score_stream_manifest(model, processor, V5_ROOT / "eval_open_mic.jsonl")

    if run_fdb_v3:
        print(f"\n=== [{tag}] 4. Full-Duplex-Bench-v3 (100 real-human tool clips) ===", flush=True)
        report["suites"]["fdb_v3"] = _eval_fdb_v3(model, processor)

    print(f"\n=== [{tag}] 5. General Capabilities FAQ (16 items, zero stream token leaks) ===", flush=True)
    items = build_general_probe_items()
    device = next(model.parameters()).device
    preds = {}
    for item in items:
        prompt = processor.apply_chat_template(item.messages, tokenize=False, add_generation_prompt=True)
        enc = processor.tokenizer(prompt, return_tensors="pt").to(device)
        with torch.inference_mode():
            out = model.generate(**enc, max_new_tokens=160, do_sample=False)
        gen = out[0, enc["input_ids"].shape[1] :]
        preds[item.item_id] = processor.tokenizer.decode(gen, skip_special_tokens=False).replace("<turn|>", "").strip()
    report["suites"]["general"] = score_general_responses(preds)

    report["wall_s"] = round(time.monotonic() - t0, 1)
    out_path = V11_ROOT / f"eval_{tag}_report.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    data_volume.commit()

    compact = {
        "tag": tag,
        "wall_s": report["wall_s"],
        "unseen_prompts": {k: v for k, v in report["suites"]["unseen_prompts"].items() if k != "items"},
        "unseen_replies": [(x["name"], x["responded"], x["reply"][:90]) for x in report["suites"]["unseen_prompts"]["items"]],
        "v11_heldout": report["suites"]["v11_heldout"]["summary"],
        "open_mic": report["suites"]["open_mic"].get("summary"),
        "fdb_v3": {k: v for k, v in report["suites"].get("fdb_v3", {}).items() if k != "per_clip"},
        "general": report["suites"]["general"],
    }
    return compact


@app.local_entrypoint()
def main(tag: str = "v11_small_v2_sft", adapters: str = "", run_fdb_v3: bool = True) -> None:
    res = run_v11_eval.remote(tag=tag, adapters=adapters, run_fdb_v3=run_fdb_v3)
    print(json.dumps(res, indent=2, ensure_ascii=False))
