"""Run tick-boundary DPO calibration (`dpo_v7_stream`) and evals on Modal (1×H100)."""

# ruff: noqa: PLC0415, T201
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from typing import Any

import modal

from competition.audio_sft.modal_stream_v3 import (
    MODEL_ID,
    data_volume,
    halo_image,
    hf_volume,
)
from competition.audio_sft.modal_stream_v6 import (
    DATA,
    OUT,
    SPACE_ID,
    _metadata,
    _prepare,
    _secrets,
)
from competition.audio_sft.stream_compiler import GEMMA4_REVISION

BASE_ADAPTER = DATA / "checkpoints/gemma4-12b-audio-sft-v6-stream"
CHECKPOINT = DATA / "checkpoints/gemma4-12b-audio-dpo-v7-stream"
app = modal.App("halo-audio-dpo-v7")
hf_secret = _secrets()


@app.function(
    image=halo_image,
    gpu="H100",
    memory=32768,
    volumes={"/mnt/hf": hf_volume, "/mnt/data": data_volume},
    secrets=[hf_secret],
    timeout=14400,
)
def dpo_stream_v7(report_to: str, trackio_space_id: str) -> dict[str, Any]:
    from competition.audio_sft.train_dpo_stream import train_dpo

    _prepare()
    meta, _ = _metadata("train")
    if not (BASE_ADAPTER / "adapter_config.json").exists():
        raise FileNotFoundError(f"Base v6 adapter not found at {BASE_ADAPTER}")
    if (CHECKPOINT / "adapter_config.json").exists():
        raise FileExistsError(f"Refusing to overwrite {CHECKPOINT}")
    if report_to not in ("none", "trackio") or (report_to == "trackio" and trackio_space_id != SPACE_ID):
        raise ValueError("Use report_to=none or the verified private Trackio space")
    if report_to == "trackio":
        from huggingface_hub import HfApi

        token = os.getenv("HF_WRITE_TOKEN") or os.getenv("HF_TOKEN")
        if not token or HfApi(token=token).space_info(trackio_space_id).private is not True:
            raise ValueError("Trackio Space must be verified private before training")

    metrics = train_dpo(
        argparse.Namespace(
            model_id=MODEL_ID,
            model_revision=GEMMA4_REVISION,
            base_adapter=str(BASE_ADAPTER),
            train_meta=str(meta),
            output_dir=str(CHECKPOINT),
            epochs=1,
            grad_accum=8,
            lr=1.5e-5,
            weight_decay=0.01,
            warmup_ratio=0.1,
            max_grad_norm=1.0,
            beta=0.5,
            sft_anchor_weight=0.25,
            wait_weight=0.35,
            action_weight=1.0,
            lora_r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            seed=42,
            report_to=report_to,
            trackio_space_id=trackio_space_id,
            trackio_run_name="dpo_v7_stream",
        )
    )
    metrics.update(
        modal_function_call_id=modal.current_function_call_id(),
        model_revision=GEMMA4_REVISION,
        dataset_version="halo_audio_v4",
        single_tool_only=True,
    )
    (OUT / "train_v7_dpo_result.json").write_text(json.dumps(metrics, indent=2, allow_nan=False))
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
def evaluate_dpo_v7(split: str) -> dict[str, Any]:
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
        raise FileNotFoundError(f"Completed DPO training not found at {CHECKPOINT}")
    path, originals = _metadata(split)
    frozen = split == "eval_v1"
    records = [frozen_v6_input(r) for r in originals] if frozen else [eval_v3_v6_input(r) for r in originals]
    processor = AutoProcessor.from_pretrained(MODEL_ID, revision=GEMMA4_REVISION)
    token_ids = verify_native_tool_tokenizer(processor.tokenizer)
    print(f"Native Gemma 4 tool tokenizer (DPO v7): {token_ids}", flush=True)

    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID,
        revision=GEMMA4_REVISION,
        dtype=torch.bfloat16,
        device_map="cuda:0",
        attn_implementation="sdpa",
    )
    model = PeftModel.from_pretrained(model, str(BASE_ADAPTER)).merge_and_unload()
    model = PeftModel.from_pretrained(model, str(CHECKPOINT)).merge_and_unload()
    model.eval()

    wait_id, nl_id = resolve_stream_special_ids(processor.tokenizer)
    raw_eos = model.generation_config.eos_token_id or processor.tokenizer.eos_token_id
    eos_ids = set(raw_eos) if isinstance(raw_eos, (list, tuple, set)) else {int(raw_eos)}
    kv_diff = _verify_kv_cache_equivalence(model, processor, records[0], wait_id, native=True, single_tool=True)
    prefix_cache: dict[str, list[int]] = {}
    preds = {}
    tag = f"dpo_v7_stream_{split}"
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
def train_eval_v7(report_to: str, trackio_space_id: str) -> dict[str, Any]:
    """Keep the DPO -> eval_v1 -> eval_v3 chain server-side."""
    metrics = dpo_stream_v7.remote(report_to, trackio_space_id)
    print(json.dumps({k: v for k, v in metrics.items() if k != "history"}, sort_keys=True), flush=True)
    results = {}
    for split in ("eval_v1", "eval_v3"):
        results[split] = evaluate_dpo_v7.remote(split)
        print(json.dumps(results[split], sort_keys=True), flush=True)
    return results


@app.local_entrypoint()
def main(mode: str = "train-eval", report_to: str = "none", trackio_space_id: str = "") -> None:
    if mode not in ("train-eval", "train", "eval", "eval_v1", "eval_v3"):
        raise ValueError(f"Unknown mode: {mode}")
    if mode == "train-eval":
        train_eval_v7.remote(report_to, trackio_space_id)
    elif mode == "train":
        metrics = dpo_stream_v7.remote(report_to, trackio_space_id)
        print(json.dumps({k: v for k, v in metrics.items() if k != "history"}, sort_keys=True))
    else:
        splits = ("eval_v1", "eval_v3") if mode == "eval" else (mode,)
        for split in splits:
            summary = evaluate_dpo_v7.remote(split)
            print(json.dumps(summary, sort_keys=True))
