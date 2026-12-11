"""Strict stratified evaluation suite for v12_small Gemma-4 12B full-duplex models.

Runs:
  1. Disjoint held-out v12 suite (~60-72 clips across all 12 slices, unseen voices dan/zoe + unseen AMI + unseen Emilia):
     Graded strictly by ``score_v12_clip`` (meaning + timing + recursive typed tool calls + zero extras/stale/post-stop).
  2. Unseen Free-Form System Prompt Compliance (7 prompts — checks ACTUAL compliance: Cyrillic Russian,
     German, <=5 words, pirate, 2-person interview copilot on a 2-person call clip — NOT just "responded").
  3. Open-Mic 30s/120s Silence & Real Room-Noise Restraint (from halo_audio_v5/eval_open_mic.jsonl).
  4. Full-Duplex-Bench-v3 (100 real-human multi-step tool clips, reporting Tool F1, strict Pass@1, & early-start rate).
  5. General Capabilities FAQ (16 items — zero stream-token leaks).

Launch:
  modal run competition/audio_sft/eval_v12.py --tag v12_small_sft --adapters ...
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
from competition.audio_sft.eval_v12_scorer import (
    score_unseen_prompt_compliance,
    score_v12_clip,
)
from competition.audio_sft.modal_stream_v3 import data_volume, halo_image, hf_volume
from competition.audio_sft.modal_stream_v6 import _secrets

app = modal.App("halo-eval-v12")
hf_secret = _secrets()

V12_ROOT = Path("/mnt/data/halo_audio_v12_small")
V5_ROOT = Path("/mnt/data/halo_audio_v5")

DEFAULT_ADAPTERS = [
    "/mnt/data/halo_audio_v12_small/checkpoints/gemma4-12b-audio-v12-small-warmup",
    "/mnt/data/halo_audio_v12_small/checkpoints/gemma4-12b-audio-v12-small-sft",
]

UNSEEN_FREEFORM_PROMPTS: tuple[tuple[str, str], ...] = (
    ("empty", ""),
    ("plain_assistant", "You are a helpful voice assistant."),
    ("russian", "Always reply in Russian, concisely."),
    ("pirate", "Reply like a friendly pirate in one short sentence."),
    ("german_translate", "Translate whatever the user asks or says into German."),
    ("five_words", "Answer in five words or fewer."),
    (
        "interview_copilot",
        "You are listening to my live job interview call. When the interviewer asks me a question, suggest a crisp one-sentence reply.",
    ),
)


def _eval_v12_heldout(model: Any, processor: Any, manifest: Path) -> dict[str, Any]:
    import soundfile as sf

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
        scored = score_v12_clip(rec, preds)
        sl = str(rec["slice"])
        entry = {
            **scored,
            "sub_slice": rec.get("sub_slice"),
            "system_prompt": str(rec["system_prompt"])[:90],
            "pred": [
                {"t": round(float(p["t_s"]), 2), "k": p["kind"], "txt": str(p.get("text", p.get("raw", "")))[:120]}
                for p in preds[:8]
            ],
        }
        by_slice[sl].append(entry)
        print(
            f"  [{sl:20s}] {rec['clip_id']:28s} | pass={str(scored['passed']):5s} | "
            f"gt={scored['n_gt']} pred={scored['n_pred']} | "
            + ("OK" if scored["passed"] else "; ".join(scored["reasons"][:2])),
            flush=True,
        )

    summary: dict[str, Any] = {}
    act_rates: list[float] = []
    tot_p, tot_n = 0, 0
    for sl, items in sorted(by_slice.items()):
        p = sum(1 for x in items if x["passed"])
        rate = round(p / max(1, len(items)), 3)
        summary[sl] = {"passed": p, "total": len(items), "rate": rate}
        if any(x["n_gt"] > 0 for x in items):
            act_rates.append(rate)
        tot_p += p
        tot_n += len(items)
    summary["overall"] = {"passed": tot_p, "total": tot_n, "rate": round(tot_p / max(1, tot_n), 3)}
    summary["macro_act_rate"] = round(sum(act_rates) / max(1, len(act_rates)), 3)
    return {"summary": summary, "clips": [x for items in by_slice.values() for x in items]}


def _eval_unseen_prompts_strict(model: Any, processor: Any, manifest: Path) -> dict[str, Any]:
    """Evaluate 7 unseen free-form system prompts with STRICT compliance checks."""
    import soundfile as sf

    rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    # Single-speaker 8kHz BT clip for the 6 single-speaker style prompts
    single_rec = next((r for r in rows if r.get("clip_id") == "v12_eval_bt_hear_oslo"), rows[0])
    # 2-person call clip for the interview_copilot prompt
    copilot_rec = next((r for r in rows if r.get("slice") == "two_person_copilot" and r.get("events")), single_rec)

    single_pcm, sr1 = sf.read(single_rec["wav_path"], dtype="float32")
    copilot_pcm, sr2 = sf.read(copilot_rec["wav_path"], dtype="float32")
    assert sr1 == 16_000 and sr2 == 16_000

    results = []
    n_resp = 0
    n_comp = 0
    for name, prompt in UNSEEN_FREEFORM_PROMPTS:
        rec = copilot_rec if name == "interview_copilot" else single_rec
        pcm = copilot_pcm if name == "interview_copilot" else single_pcm
        preds = _rollout_full_trace(
            model,
            processor,
            pcm,
            system_prompt=prompt,
            tool_declarations=rec.get("tool_declarations", []),
        )
        sc = score_unseen_prompt_compliance(name, preds)
        n_resp += int(sc["responded"])
        n_comp += int(sc["compliant"])
        results.append(sc)
        print(
            f"  [unseen:{name:17s}] resp={str(sc['responded']):5s} comp={str(sc['compliant']):5s} | "
            f"{sc['reply'][:95]} ({sc['reason']})",
            flush=True,
        )
    return {
        "responded": n_resp,
        "compliant": n_comp,
        "total": len(results),
        "compliance_rate": round(n_comp / max(1, len(results)), 3),
        "items": results,
    }


@app.function(
    image=halo_image,
    gpu="H100",
    memory=65536,
    volumes={"/mnt/hf": hf_volume, "/mnt/data": data_volume},
    secrets=[hf_secret],
    timeout=3600,
)
def run_v12_eval(
    tag: str = "v12_small_sft",
    adapters: str = "",
    run_fdb_v3: bool = True,
    run_open_mic: bool = True,
    manifest_path: str = "",
) -> dict[str, Any]:
    import torch

    import competition.audio_sft.eval_v10 as ev10
    from competition.audio_sft.general_check import build_general_probe_items, score_general_responses

    ev10.DEFAULT_SYSTEM_PROMPT = "You are a helpful, natural real-time voice assistant."

    t0 = time.monotonic()
    adapter_list = [p.strip() for p in adapters.split(",") if p.strip()] if adapters else list(DEFAULT_ADAPTERS)
    model, processor = _load_model_and_processor(adapter_list)

    manifest = Path(manifest_path) if manifest_path else (V12_ROOT / "eval_v12_heldout.jsonl")
    report: dict[str, Any] = {"tag": tag, "adapters": adapter_list, "manifest": str(manifest), "suites": {}}

    print(f"\n=== [{tag}] 1. Strict Held-Out v12 Suite ({manifest}) ===", flush=True)
    report["suites"]["v12_heldout"] = _eval_v12_heldout(model, processor, manifest)

    print(f"\n=== [{tag}] 2. Strict Unseen Free-Form System Prompt Compliance (7 prompts) ===", flush=True)
    report["suites"]["unseen_prompts"] = _eval_unseen_prompts_strict(model, processor, manifest)

    if run_open_mic:
        print(f"\n=== [{tag}] 3. Open-Mic 30s/120s Silence & Real Room-Noise Restraint ===", flush=True)
        report["suites"]["open_mic"] = _score_stream_manifest(model, processor, V5_ROOT / "eval_open_mic.jsonl")

    if run_fdb_v3:
        print(f"\n=== [{tag}] 4. Full-Duplex-Bench-v3 (100 real-human tool clips) ===", flush=True)
        report["suites"]["fdb_v3"] = _eval_fdb_v3(model, processor)

    print(f"\n=== [{tag}] 5. General Capabilities FAQ (16 items, zero stream leaks) ===", flush=True)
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
    out_path = V12_ROOT / f"eval_{tag}_report.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    data_volume.commit()

    return {
        "tag": tag,
        "wall_s": report["wall_s"],
        "v12_heldout": report["suites"]["v12_heldout"]["summary"],
        "unseen_prompts": {k: v for k, v in report["suites"]["unseen_prompts"].items() if k != "items"},
        "unseen_items": [
            (x["name"], x["compliant"], x["reply"][:80]) for x in report["suites"]["unseen_prompts"]["items"]
        ],
        "open_mic": report["suites"].get("open_mic", {}).get("summary"),
        "fdb_v3": {k: v for k, v in report["suites"].get("fdb_v3", {}).items() if k != "per_clip"},
        "general": report["suites"]["general"]["summary"],
    }


@app.local_entrypoint()
def main(
    tag: str = "v12_small_sft",
    adapters: str = "",
    run_fdb_v3: bool = True,
    run_open_mic: bool = True,
    manifest_path: str = "",
) -> None:
    res = run_v12_eval.remote(
        tag=tag,
        adapters=adapters,
        run_fdb_v3=run_fdb_v3,
        run_open_mic=run_open_mic,
        manifest_path=manifest_path,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))
