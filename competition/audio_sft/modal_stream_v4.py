"""H100 training and streaming evaluation for halo_audio_v2 on the stock Halo image."""

# ruff: noqa: PLC0415, T201
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import modal

from competition.audio_sft.modal_stream_v3 import MODEL_ID, data_volume, halo_image, hf_secret, hf_volume

DATA_V2 = Path("/mnt/data/halo_audio_v2")
DATA_V1 = Path("/mnt/data/halo_audio_v1")
CHECKPOINT_DIR = DATA_V2 / "checkpoints/gemma4-12b-audio-sft-v4-stream"
OUT_DIR = DATA_V2 / "eval"
LOCAL_OUT = Path(".arden-tmp/halo-eval-results")
app = modal.App("halo-audio-stream-v4")


def _metadata(split: str) -> tuple[Path, list[dict[str, Any]]]:
    manifest = json.loads((DATA_V2 / "manifest.json").read_text())
    delta = manifest["delta"]
    if split == "eval_v1":
        path = DATA_V1 / "eval_meta.jsonl"
        checksum = delta["frozen_eval"]["meta_sha256"]
        count = delta["frozen_eval"]["clips"]
    else:
        path = DATA_V2 / f"{split}_meta.jsonl"
        checksum = delta["checksums"][path.name]
        count = manifest["counts"]["train_clips" if split == "train" else "eval_clips"]
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != checksum:
        raise ValueError(f"Dataset checksum mismatch: {path}")
    records = [json.loads(line) for line in raw.splitlines() if line.strip()]
    if len(records) != count or len({r["clip_id"] for r in records}) != count:
        raise ValueError(f"Expected {count} distinct clips in {path}")
    return path, records


def _prepare() -> None:
    os.chdir("/workspace")
    data_volume.reload()
    for path in ("/tmp/hf_datasets", "/tmp/halo_tmp"):
        Path(path).mkdir(parents=True, exist_ok=True)


@app.function(
    image=halo_image,
    gpu="H100",
    volumes={"/mnt/hf": hf_volume, "/mnt/data": data_volume},
    secrets=[hf_secret],
    timeout=14_400,
)
def train_stream_v4() -> dict[str, Any]:
    from competition.audio_sft.train_sft_stream import train

    _prepare()
    path, _ = _metadata("train")
    if (CHECKPOINT_DIR / "adapter_config.json").exists():
        raise FileExistsError(f"Refusing to overwrite {CHECKPOINT_DIR}")
    metrics = train(
        argparse.Namespace(
            model_id=MODEL_ID,
            train_meta=str(path),
            output_dir=str(CHECKPOINT_DIR),
            epochs=3,
            grad_accum=8,
            lr=1.5e-4,
            weight_decay=0.01,
            warmup_ratio=0.05,
            max_grad_norm=1.0,
            wait_weight=0.4,
            action_weight=1.0,
            lora_r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            seed=42,
        )
    )
    metrics["modal_function_call_id"] = modal.current_function_call_id()
    metrics["dataset_version"] = "halo_audio_v2"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "train_v4_stream_result.json").write_text(json.dumps(metrics, indent=2, allow_nan=False))
    data_volume.commit()
    return metrics


@app.function(
    image=halo_image,
    gpu="H100",
    volumes={"/mnt/hf": hf_volume, "/mnt/data": data_volume},
    secrets=[hf_secret],
    timeout=7_200,
)
def evaluate_stream_v4(base: bool = False) -> None:
    import time

    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor

    from competition.audio_sft import eval_metrics, eval_metrics_v2
    from competition.audio_sft.modal_stream_v3 import _rollout_clip_kv_stream, _verify_kv_cache_equivalence
    from competition.audio_sft.stream_compiler import build_stream_prefix_ids, resolve_stream_special_ids

    _prepare()
    if not base and not (CHECKPOINT_DIR / "train_metrics.json").exists():
        raise FileNotFoundError(f"Completed training not found at {CHECKPOINT_DIR}")
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID,
        dtype=torch.bfloat16,
        device_map="cuda:0",
        attn_implementation="sdpa",
    )
    if not base:
        model = PeftModel.from_pretrained(model, str(CHECKPOINT_DIR)).merge_and_unload()
    model.eval()
    wait_id, nl_id = resolve_stream_special_ids(processor.tokenizer)
    raw_eos = model.generation_config.eos_token_id or processor.tokenizer.eos_token_id
    eos_ids = set(raw_eos) if isinstance(raw_eos, (list, tuple, set)) else {int(raw_eos)}
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    for split in ("eval_v2",) if base else ("eval_v1", "eval_v2"):
        path, records = _metadata(split)
        prefix_cache = {}
        predictions = {}
        tag = f"{'base' if base else 'sft_v4_stream'}_{split}"
        print(f"[{tag}] {len(records)} clips", flush=True)
        kv_diff = _verify_kv_cache_equivalence(model, processor, records[0], wait_id)
        t0 = time.monotonic()
        for i, rec in enumerate(records, start=1):
            prompt = rec["system_prompt"]
            if prompt not in prefix_cache:
                prefix_cache[prompt] = build_stream_prefix_ids(processor, prompt)
            predictions[rec["clip_id"]] = _rollout_clip_kv_stream(
                model,
                processor,
                rec,
                prefix_cache[prompt],
                wait_id,
                nl_id,
                eos_ids,
            )
            if i % 10 == 0 or i == len(records):
                print(f"[{tag}] {i}/{len(records)} clips ({time.monotonic() - t0:.1f}s)", flush=True)
        scorer = eval_metrics if split == "eval_v1" else eval_metrics_v2
        scored = scorer.score_predictions(records, predictions)
        scored["summary"].update(
            tag=tag,
            eval_only_s=round(time.monotonic() - t0, 1),
            kv_cache_max_abs_diff=kv_diff,
            modal_function_call_id=modal.current_function_call_id(),
            metadata_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        )
        (OUT_DIR / f"{tag}_summary.json").write_text(json.dumps(scored, indent=2, allow_nan=False))
        with (OUT_DIR / f"{tag}_preds.jsonl").open("w") as handle:
            for cid, preds in predictions.items():
                handle.write(json.dumps({"clip_id": cid, "preds": preds}) + "\n")
        data_volume.commit()


@app.function(image=halo_image, cpu=2, timeout=300, volumes={"/mnt/hf": hf_volume})
def check_stream_v4() -> None:
    import subprocess

    subprocess.run(
        [
            "python",
            "-m",
            "pytest",
            "-q",
            "competition/audio_sft/test_stream_v3.py",
            "competition/audio_sft/test_stream_v4.py",
            "competition/audio_sft/test_audio_sft_pipeline.py",
            "competition/audio_sft/test_versioning.py",
        ],
        cwd="/workspace",
        check=True,
    )


@app.local_entrypoint()
def main(mode: str = "train") -> None:
    if mode == "train":
        metrics = train_stream_v4.remote()
        LOCAL_OUT.mkdir(parents=True, exist_ok=True)
        (LOCAL_OUT / "train_v4_stream_result.json").write_text(json.dumps(metrics, indent=2, allow_nan=False))
    elif mode in {"base", "adapter"}:
        evaluate_stream_v4.remote(base=mode == "base")
    else:
        raise ValueError(f"Unknown mode: {mode}")
