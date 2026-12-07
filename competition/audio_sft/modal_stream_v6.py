"""Train and evaluate single-tool sft_v6_stream (1×H100) on the stock Halo image."""

# ruff: noqa: PLC0415, T201
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

import modal

from competition.audio_sft.modal_stream_v3 import (
    MODEL_ID,
    _load_hf_secret,
    data_volume,
    halo_image,
    hf_volume,
)
from competition.audio_sft.stream_compiler import GEMMA4_REVISION

DATA = Path("/mnt/data/halo_audio_v4")
CHECKPOINT = DATA / "checkpoints/gemma4-12b-audio-sft-v6-stream"
OUT = DATA / "eval"
SPACE_ID = "esceptico/halo-interaction-trackio"
ROOT = Path(__file__).resolve().parents[2] if modal.is_local() else Path("/workspace")
app = modal.App("halo-audio-stream-v6")


def _secrets() -> modal.Secret:
    credentials = _load_hf_secret()
    env_path = ROOT / ".env"
    if modal.is_local() and env_path.exists():
        for line in env_path.read_text().splitlines():
            name, sep, val = line.partition("=")
            if sep and name.strip() == "HF_WRITE_TOKEN" and val.strip():
                credentials["HF_WRITE_TOKEN"] = val.strip().strip('"').strip("'")
                break
    for name in ("HF_TOKEN", "HF_WRITE_TOKEN"):
        if modal.is_local() and os.getenv(name):
            credentials[name] = os.environ[name]
    return modal.Secret.from_dict(credentials)


hf_secret = _secrets()


def _metadata(split: str) -> tuple[Path, list[dict[str, Any]]]:
    manifest = json.loads((DATA / "manifest.json").read_text())
    if manifest["version"] != "halo_audio_v4" or manifest["parent"] != "halo_audio_v3":
        raise ValueError("Incorrect dataset lineage for v6")
    if split == "eval_v1":
        frozen = manifest["delta"]["frozen_eval"]
        path, sha, count = Path(frozen["path"]), frozen["meta_sha256"], frozen["clips"]
    elif split == "eval_v3":
        held = manifest["delta"]["held_out_eval_v3"]
        path, sha, count = Path(held["path"]), held["meta_sha256"], held["clips"]
    elif split == "train":
        path = DATA / "train_meta.jsonl"
        sha = manifest["delta"]["checksums"][path.name]
        count = manifest["counts"]["train_rows"]
    else:
        raise ValueError(f"Unknown split {split!r}")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != sha:
        raise ValueError(f"Dataset checksum mismatch: {path}")
    records = [json.loads(line) for line in raw.splitlines() if line.strip()]
    if len(records) != count or len({r["clip_id"] for r in records}) != count:
        raise ValueError(f"Expected {count} distinct clips/rows in {path}")
    return path, records


def _prepare() -> None:
    os.chdir("/workspace")
    data_volume.reload()
    for path in ("/tmp/hf_datasets", "/tmp/halo_tmp"):
        Path(path).mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)


@app.function(
    image=halo_image,
    gpu="H100",
    memory=32768,
    volumes={"/mnt/hf": hf_volume, "/mnt/data": data_volume},
    secrets=[hf_secret],
    timeout=21600,
)
def train_stream_v6(report_to: str, trackio_space_id: str) -> dict[str, Any]:
    from competition.audio_sft.train_sft_stream import train

    _prepare()
    meta, _ = _metadata("train")
    if (CHECKPOINT / "adapter_config.json").exists():
        raise FileExistsError(f"Refusing to overwrite {CHECKPOINT}")
    if report_to not in ("none", "trackio") or (report_to == "trackio" and trackio_space_id != SPACE_ID):
        raise ValueError("Use report_to=none or the verified private Trackio space")
    if report_to == "trackio":
        from huggingface_hub import HfApi

        token = os.getenv("HF_WRITE_TOKEN") or os.getenv("HF_TOKEN")
        if not token or HfApi(token=token).space_info(trackio_space_id).private is not True:
            raise ValueError("Trackio Space must be verified private before training")
    metrics = train(
        argparse.Namespace(
            model_id=MODEL_ID,
            model_revision=GEMMA4_REVISION,
            train_meta=str(meta),
            output_dir=str(CHECKPOINT),
            epochs=1,
            grad_accum=8,
            lr=1e-4,
            weight_decay=0.01,
            warmup_ratio=0.05,
            max_grad_norm=1.0,
            wait_weight=0.25,
            action_weight=1.0,
            lora_r=32,
            lora_alpha=64,
            lora_dropout=0.05,
            seed=42,
            report_to=report_to,
            trackio_space_id=trackio_space_id,
            trackio_run_name="sft_v6_stream",
        )
    )
    metrics.update(
        modal_function_call_id=modal.current_function_call_id(),
        model_revision=GEMMA4_REVISION,
        dataset_version="halo_audio_v4",
        single_tool_only=True,
    )
    (OUT / "train_v6_stream_result.json").write_text(json.dumps(metrics, indent=2, allow_nan=False))
    data_volume.commit()
    return metrics


@app.function(
    image=halo_image,
    gpu="H100",
    memory=32768,
    volumes={"/mnt/hf": hf_volume, "/mnt/data": data_volume},
    secrets=[hf_secret],
    timeout=7200,
)
def evaluate_stream_v6(split: str) -> dict[str, Any]:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor

    from competition.audio_sft import eval_metrics, eval_metrics_v2
    from competition.audio_sft.modal_stream_v3 import _rollout_clip_kv_stream, _verify_kv_cache_equivalence
    from competition.audio_sft.stream_compiler import (
        build_stream_prefix_ids,
        resolve_stream_special_ids,
        verify_native_tool_tokenizer,
    )
    from competition.audio_sft.stream_eval_v6 import eval_v3_v6_input, frozen_v6_input, project_v6_reference

    _prepare()
    if split not in ("eval_v1", "eval_v3"):
        raise ValueError(f"Not an eval split: {split}")
    if not (CHECKPOINT / "train_metrics.json").exists():
        raise FileNotFoundError(f"Completed training not found at {CHECKPOINT}")
    path, originals = _metadata(split)
    frozen = split == "eval_v1"
    records = [frozen_v6_input(r) for r in originals] if frozen else [eval_v3_v6_input(r) for r in originals]
    processor = AutoProcessor.from_pretrained(MODEL_ID, revision=GEMMA4_REVISION)
    token_ids = verify_native_tool_tokenizer(processor.tokenizer)
    print(f"Native Gemma 4 tool tokenizer (single-tool v6): {token_ids}", flush=True)
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID,
        revision=GEMMA4_REVISION,
        dtype=torch.bfloat16,
        device_map="cuda:0",
        attn_implementation="sdpa",
    )
    model = PeftModel.from_pretrained(model, str(CHECKPOINT)).merge_and_unload()
    model.eval()
    wait_id, nl_id = resolve_stream_special_ids(processor.tokenizer)
    raw_eos = model.generation_config.eos_token_id or processor.tokenizer.eos_token_id
    eos_ids = set(raw_eos) if isinstance(raw_eos, (list, tuple, set)) else {int(raw_eos)}
    kv_diff = _verify_kv_cache_equivalence(model, processor, records[0], wait_id, native=True, single_tool=True)
    prefix_cache: dict[str, list[int]] = {}
    preds = {}
    tag = f"sft_v6_stream_{split}"
    start = time.monotonic()
    for i, rec in enumerate(records, start=1):
        prompt = rec["system_prompt"]
        if prompt not in prefix_cache:
            prefix_cache[prompt] = build_stream_prefix_ids(processor, prompt, native=True, single_tool=True)
        preds[rec["clip_id"]] = _rollout_clip_kv_stream(
            model,
            processor,
            rec,
            prefix_cache[prompt],
            wait_id,
            nl_id,
            eos_ids,
            native=True,
            single_tool=True,
        )
        if i % 10 == 0 or i == len(records):
            print(f"[{tag}] {i}/{len(records)} clips ({time.monotonic() - start:.1f}s)", flush=True)
    scorer = eval_metrics if frozen else eval_metrics_v2
    refs = originals if frozen else [project_v6_reference(r) for r in originals]
    scored = scorer.score_predictions(refs, preds)
    if not frozen:
        cancellations = scored["by_subtype"]["cancel"]
        scored["summary"].update(cancel_pass_rate=cancellations["pass_rate"], cancel_count=cancellations["n_clips"])
    scored["summary"].update(
        tag=tag,
        eval_only_s=round(time.monotonic() - start, 1),
        kv_cache_max_abs_diff=kv_diff,
        modal_function_call_id=modal.current_function_call_id(),
        metadata_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        tokenizer_revision=GEMMA4_REVISION,
        native_token_ids=token_ids,
        single_tool_only=True,
    )
    (OUT / f"{tag}_summary.json").write_text(json.dumps(scored, indent=2, allow_nan=False))
    with (OUT / f"{tag}_preds.jsonl").open("w") as f:
        for cid, values in preds.items():
            f.write(json.dumps({"clip_id": cid, "preds": values}, ensure_ascii=False) + "\n")
    data_volume.commit()
    return scored["summary"]


@app.function(image=halo_image, cpu=1, timeout=28800)
def train_eval_v6(report_to: str, trackio_space_id: str) -> dict[str, Any]:
    """Keep the chain server-side so evaluation starts even if the client disconnects."""
    metrics = train_stream_v6.remote(report_to, trackio_space_id)
    print(json.dumps({k: v for k, v in metrics.items() if k != "history"}, sort_keys=True), flush=True)
    results = {}
    for split in ("eval_v1", "eval_v3"):
        results[split] = evaluate_stream_v6.remote(split)
        print(json.dumps(results[split], sort_keys=True), flush=True)
    return results


@app.local_entrypoint()
def main(mode: str = "train-eval", report_to: str = "none", trackio_space_id: str = "") -> None:
    if mode not in ("train-eval", "train", "eval", "eval_v1", "eval_v3"):
        raise ValueError(f"Unknown mode: {mode}")
    if mode == "train-eval":
        train_eval_v6.remote(report_to, trackio_space_id)
    elif mode == "train":
        metrics = train_stream_v6.remote(report_to, trackio_space_id)
        print(json.dumps({k: v for k, v in metrics.items() if k != "history"}, sort_keys=True))
    else:
        splits = ("eval_v1", "eval_v3") if mode == "eval" else (mode,)
        for split in splits:
            summary = evaluate_stream_v6.remote(split)
            print(json.dumps(summary, sort_keys=True))
