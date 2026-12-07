"""Modal training and deterministic streaming evaluation for Halo 200 ms raw-audio SFT."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import modal

REPO_ROOT = "/Users/escept1co/src/halo-private"
MODEL_ID = "google/gemma-4-12B-it"
DATA_ROOT = "/mnt/data/halo_audio_v1"
CHECKPOINT_DIR = f"{DATA_ROOT}/checkpoints/gemma4-12b-audio-sft-v1"

app = modal.App("halo-audio-train-eval")

# Stock Halo image — zero changes to pyproject.toml or uv.lock
halo_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .env(
        {
            "PYTHONPATH": "/workspace",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": "/mnt/hf/huggingface",
            "HF_DATASETS_CACHE": "/tmp/hf_datasets",
            "TMPDIR": "/tmp/halo_tmp",
            "HALO_DATA_ROOT": "/tmp/halo_data",
            "TOKENIZERS_PARALLELISM": "false",
        }
    )
    .add_local_dir(
        REPO_ROOT,
        remote_path="/workspace",
        ignore=[
            ".git",
            ".git/**",
            ".env",
            ".env.*",
            ".arden-tmp",
            ".arden-tmp/**",
            "checkpoints",
            "checkpoints/**",
            "**/__pycache__",
            "**/*.pyc",
            ".pytest_cache",
            ".pytest_cache/**",
        ],
    )
)

hf_volume = modal.Volume.from_name("interaction-gemma-hf")
data_volume = modal.Volume.from_name("halo-audio-data")


def _load_hf_secret() -> dict[str, str]:
    env_path = Path(REPO_ROOT) / ".env"
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            if line.startswith("HF_TOKEN="):
                val = line.split("=", 1)[1].strip().strip('"').strip("'")
                if val:
                    return {"HF_TOKEN": val}
    return {}


hf_secret = modal.Secret.from_dict(_load_hf_secret())


def _load_audio_16k(path: str) -> Any:
    import wave
    import numpy as np

    with wave.open(path, "rb") as wf:
        raw = wf.readframes(wf.getnframes())
    return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0


def _rollout_clip(
    model: Any,
    processor: Any,
    rec: dict[str, Any],
    max_new_tokens: int = 36,
) -> list[dict[str, Any]]:
    """Closed-loop tick-by-tick greedy streaming rollout for one held-out clip."""
    import torch

    from competition.audio_sft.eval_metrics import parse_action
    from competition.audio_sft.tick_compiler import time_to_tick

    tick_paths: list[str] = rec["tick_paths"]
    n_ticks = len(tick_paths)

    bg_by_tick: dict[int, list[str]] = {}
    for bg in rec.get("bg_injections", []):
        k = min(max(0, time_to_tick(float(bg["t"]), tick_ms=200)), n_ticks - 1)
        bg_by_tick.setdefault(k, []).append(str(bg["text"]).strip())

    # If the model delegates on a delegate_bg clip, schedule [bg] 3 ticks later if not already passed
    pending_bg_text = None
    if rec.get("slice") == "delegate_bg" and rec.get("needs_delegate") and rec.get("bg_injections"):
        pending_bg_text = rec["bg_injections"][0]["text"]
    dynamic_bg_tick: int | None = None

    messages: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": [{"type": "text", "text": str(rec["system_prompt"])}],
        }
    ]
    audios: list[Any] = []
    preds: list[dict[str, Any]] = []
    has_delegated = False

    for idx, wav_path in enumerate(tick_paths):
        audios.append(_load_audio_16k(wav_path))
        user_content: list[dict[str, Any]] = [{"type": "audio"}]

        bg_lines = list(bg_by_tick.get(idx, [])) if has_delegated else []
        if dynamic_bg_tick is not None and idx == dynamic_bg_tick and pending_bg_text:
            if pending_bg_text not in bg_lines:
                bg_lines.append(pending_bg_text)
        if bg_lines:
            user_content.append({"type": "text", "text": "\n".join(bg_lines)})

        messages.append({"role": "user", "content": user_content})

        prompt_text = processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = processor(
            text=prompt_text,
            audio=audios,
            return_tensors="pt",
            add_special_tokens=False,
        )
        inputs = {k: (v.to(model.device) if isinstance(v, torch.Tensor) else v) for k, v in inputs.items()}
        in_len = inputs["input_ids"].shape[1]

        eos_ids = model.generation_config.eos_token_id or processor.tokenizer.eos_token_id
        with torch.inference_mode():
            out_ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=processor.tokenizer.pad_token_id,
                eos_token_id=eos_ids,
            )
        gen_text = processor.tokenizer.decode(out_ids[0][in_len:], skip_special_tokens=True).strip()
        # Keep only first line / concise action
        first_line = gen_text.splitlines()[0].strip() if gen_text else ""
        preds.append({"tick": idx, "text": first_line})

        messages.append(
            {
                "role": "assistant",
                "content": [{"type": "text", "text": first_line or "<wait>"}],
            }
        )

        kind, _ = parse_action(first_line)
        if kind == "delegate":
            has_delegated = True
            if dynamic_bg_tick is None and pending_bg_text is not None:
                dynamic_bg_tick = min(idx + 2, n_ticks - 1)
            # For hard_neg / fdb_v15 / non-delegate clips, a false delegate already decides outcome
            if rec.get("slice") in ("hard_neg", "fdb_v15"):
                break
        elif kind == "say":
            # Single-turn clips finish once <say> is emitted
            break

    return preds


@app.function(
    image=halo_image,
    gpu="H100",
    volumes={"/mnt/hf": hf_volume, "/mnt/data": data_volume},
    secrets=[hf_secret],
    timeout=1800,
)
def eval_shard(
    adapter_path: str | None = None,
    tag: str = "base",
    shard_idx: int = 0,
    num_shards: int = 1,
) -> dict[str, list[dict[str, Any]]]:
    """Run deterministic streaming rollout on one shard of held-out eval_meta.jsonl."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor

    t0 = time.time()
    os.chdir("/workspace")
    data_volume.reload()

    eval_meta_path = Path(DATA_ROOT) / "eval_meta.jsonl"
    all_records = [
        json.loads(line)
        for line in eval_meta_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    eval_records = [r for i, r in enumerate(all_records) if i % num_shards == shard_idx]
    print(f"=== EVAL [{tag}] shard {shard_idx}/{num_shards}: {len(eval_records)} clips ===")

    processor = AutoProcessor.from_pretrained(MODEL_ID)
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID,
        dtype=torch.bfloat16,
        device_map="cuda:0",
        attn_implementation="sdpa",
    )
    if adapter_path:
        ap = Path(adapter_path)
        if not (ap / "adapter_config.json").exists():
            ckpts = sorted(
                (p for p in ap.glob("checkpoint-*") if (p / "adapter_config.json").exists()),
                key=lambda p: int(p.name.split("-")[-1]) if p.name.split("-")[-1].isdigit() else 0,
            )
            if ckpts:
                ap = ckpts[-1]
        print(f"Loading and merging LoRA adapter from {ap}")
        model = PeftModel.from_pretrained(model, str(ap)).merge_and_unload()
    model.eval()
    print(f"[{tag} s{shard_idx}] Model ready in {time.time() - t0:.1f}s")

    predictions_by_id: dict[str, list[dict[str, Any]]] = {}
    for i, rec in enumerate(eval_records):
        preds = _rollout_clip(model, processor, rec)
        predictions_by_id[rec["clip_id"]] = preds
        if (i + 1) % 5 == 0 or (i + 1) == len(eval_records):
            print(f"  [{tag} s{shard_idx}] {i + 1}/{len(eval_records)} clips ({time.time() - t0:.1f}s)", flush=True)
    return predictions_by_id


@app.function(
    image=halo_image,
    volumes={"/mnt/data": data_volume},
    timeout=300,
)
def score_and_save_eval(
    predictions_by_id: dict[str, list[dict[str, Any]]],
    adapter_path: str | None,
    tag: str,
    wall_s: float,
) -> dict[str, Any]:
    """Deterministically score merged shard predictions and persist to halo-audio-data."""
    from competition.audio_sft.eval_metrics import score_predictions

    os.chdir("/workspace")
    data_volume.reload()
    eval_meta_path = Path(DATA_ROOT) / "eval_meta.jsonl"
    eval_records = [
        json.loads(line)
        for line in eval_meta_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    scored = score_predictions(eval_records, predictions_by_id, tick_ms=200)
    scored["summary"]["tag"] = tag
    scored["summary"]["adapter_path"] = adapter_path
    scored["summary"]["wall_s"] = round(wall_s, 1)

    eval_out_dir = Path(DATA_ROOT) / "eval"
    eval_out_dir.mkdir(parents=True, exist_ok=True)
    (eval_out_dir / f"{tag}_summary.json").write_text(json.dumps(scored, indent=2), encoding="utf-8")
    with (eval_out_dir / f"{tag}_preds.jsonl").open("w", encoding="utf-8") as f:
        for cid, plist in predictions_by_id.items():
            f.write(json.dumps({"clip_id": cid, "preds": plist}) + "\n")
    data_volume.commit()
    print(f"=== EVAL [{tag}] SUMMARY ===\n{json.dumps(scored['summary'], indent=2)}")
    return scored


def _run_sharded_eval(adapter_path: str | None, tag: str, num_shards: int = 4) -> dict[str, Any]:
    t0 = time.time()
    handles = [
        eval_shard.spawn(adapter_path=adapter_path, tag=tag, shard_idx=s, num_shards=num_shards)
        for s in range(num_shards)
    ]
    merged: dict[str, list[dict[str, Any]]] = {}
    for h in handles:
        merged.update(h.get())
    return score_and_save_eval.remote(merged, adapter_path, tag, time.time() - t0)


@app.function(
    image=halo_image,
    gpu="H100",
    volumes={"/mnt/hf": hf_volume, "/mnt/data": data_volume},
    secrets=[hf_secret],
    timeout=3600,
)
def train_sft(balanced: bool = False) -> dict[str, Any]:
    """Run Halo SFT LoRA training on google/gemma-4-12B-it using the stock Halo image."""
    import subprocess

    t0 = time.time()
    os.chdir("/workspace")
    data_volume.reload()
    ckpt_dir = f"{DATA_ROOT}/checkpoints/gemma4-12b-audio-sft-{'v2-bal' if balanced else 'v1'}"
    for d in ("/tmp/hf_datasets", "/tmp/halo_tmp", "/tmp/halo_data", ckpt_dir):
        Path(d).mkdir(parents=True, exist_ok=True)

    if balanced:
        script = "competition/audio_sft/train_sft_balanced.py"
        cfg_path = "/workspace/competition/audio_sft/gemma4_12b_audio_sft_v2.yaml"
    else:
        script = "scripts/training/sft.py"
        cfg_path = "/workspace/competition/audio_sft/gemma4_12b_audio_sft.yaml"

    print(f"=== STARTING HALO SFT (balanced={balanced}) === script={script} config={cfg_path}")
    res = subprocess.run(
        ["torchrun", "--nproc_per_node=1", script, cfg_path],
        cwd="/workspace",
        text=True,
    )
    wall_s = round(time.time() - t0, 1)
    if res.returncode != 0:
        raise RuntimeError(f"Halo SFT failed with rc={res.returncode} after {wall_s}s")

    ckpt = Path(ckpt_dir)
    saved_files = sorted(p.name for p in ckpt.glob("*")) if ckpt.exists() else []
    print(f"=== SFT COMPLETE === wall_s={wall_s}s saved={saved_files}")
    hf_volume.commit()
    data_volume.commit()
    return {"wall_s": wall_s, "checkpoint_dir": ckpt_dir, "saved_files": saved_files}


@app.local_entrypoint()
def main(mode: str = "all", num_shards: int = 4) -> None:
    out_dir = Path(REPO_ROOT) / ".arden-tmp" / "halo-eval-results"
    out_dir.mkdir(parents=True, exist_ok=True)

    if mode == "base_eval":
        base_res = _run_sharded_eval(adapter_path=None, tag="base", num_shards=num_shards)
        (out_dir / "base_summary.json").write_text(json.dumps(base_res, indent=2), encoding="utf-8")
        print("BASE SUMMARY:", json.dumps(base_res["summary"], indent=2))
    elif mode == "train":
        tr = train_sft.remote()
        (out_dir / "train_result.json").write_text(json.dumps(tr, indent=2), encoding="utf-8")
        print("TRAIN RESULT:", json.dumps(tr, indent=2))
    elif mode == "sft_eval":
        sft_res = _run_sharded_eval(adapter_path=CHECKPOINT_DIR, tag="sft", num_shards=num_shards)
        (out_dir / "sft_summary.json").write_text(json.dumps(sft_res, indent=2), encoding="utf-8")
        print("SFT SUMMARY:", json.dumps(sft_res["summary"], indent=2))
    elif mode == "eval_both":
        t0 = time.time()
        base_handles = [
            eval_shard.spawn(adapter_path=None, tag="base", shard_idx=s, num_shards=num_shards)
            for s in range(num_shards)
        ]
        sft_handles = [
            eval_shard.spawn(adapter_path=CHECKPOINT_DIR, tag="sft", shard_idx=s, num_shards=num_shards)
            for s in range(num_shards)
        ]
        base_merged: dict[str, list[dict[str, Any]]] = {}
        for h in base_handles:
            base_merged.update(h.get())
        base_res = score_and_save_eval.remote(base_merged, None, "base", time.time() - t0)
        (out_dir / "base_summary.json").write_text(json.dumps(base_res, indent=2), encoding="utf-8")
        print("BASE SUMMARY:", json.dumps(base_res["summary"], indent=2))

        sft_merged: dict[str, list[dict[str, Any]]] = {}
        for h in sft_handles:
            sft_merged.update(h.get())
        sft_res = score_and_save_eval.remote(sft_merged, CHECKPOINT_DIR, "sft", time.time() - t0)
        (out_dir / "sft_summary.json").write_text(json.dumps(sft_res, indent=2), encoding="utf-8")
        print("SFT SUMMARY:", json.dumps(sft_res["summary"], indent=2))
    elif mode == "v2_all":
        tr = train_sft.remote(balanced=True)
        (out_dir / "train_v2_result.json").write_text(json.dumps(tr, indent=2), encoding="utf-8")
        print("TRAIN V2 RESULT:", json.dumps(tr, indent=2))

        v2_ckpt = tr["checkpoint_dir"]
        sft_res = _run_sharded_eval(adapter_path=v2_ckpt, tag="sft_v2", num_shards=num_shards)
        (out_dir / "sft_v2_summary.json").write_text(json.dumps(sft_res, indent=2), encoding="utf-8")
        print("SFT V2 SUMMARY:", json.dumps(sft_res["summary"], indent=2))
    elif mode == "all":
        tr = train_sft.remote()
        (out_dir / "train_result.json").write_text(json.dumps(tr, indent=2), encoding="utf-8")
        print("TRAIN RESULT:", json.dumps(tr, indent=2))

        base_res = _run_sharded_eval(adapter_path=None, tag="base", num_shards=num_shards)
        (out_dir / "base_summary.json").write_text(json.dumps(base_res, indent=2), encoding="utf-8")
        print("BASE SUMMARY:", json.dumps(base_res["summary"], indent=2))

        sft_res = _run_sharded_eval(adapter_path=CHECKPOINT_DIR, tag="sft", num_shards=num_shards)
        (out_dir / "sft_summary.json").write_text(json.dumps(sft_res, indent=2), encoding="utf-8")
        print("SFT SUMMARY:", json.dumps(sft_res["summary"], indent=2))
    else:
        raise ValueError(f"Unknown mode={mode!r}")
