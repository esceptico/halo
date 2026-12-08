"""Run native Halo CPU verification, SFT, and tick-boundary DPO on Modal with stock halo:hopper-1.3.0."""

# ruff: noqa: PLC0415, T201
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any

import modal

from competition.audio_sft.modal_stream_v3 import MODEL_ID, data_volume, halo_image, hf_volume
from competition.audio_sft.modal_stream_v6 import OUT, SPACE_ID, _metadata, _prepare, _secrets
from competition.audio_sft.stream_compiler import GEMMA4_REVISION

SFT_CONFIG = "examples/sft/gemma4/gemma4-12b-audio-stream-sft.yaml"
DPO_CONFIG = "examples/sft/gemma4/gemma4-12b-audio-stream-dpo.yaml"

app = modal.App("halo-audio-native")
hf_secret = _secrets()


def _run_cmd(cmd: list[str], *, extra_env: dict[str, str] | None = None) -> None:
    env = dict(os.environ)
    env["PYTHONPATH"] = "/workspace"
    if extra_env:
        env.update(extra_env)
    print(f"$ {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd="/workspace", env=env, check=True)


@app.function(image=halo_image, cpu=4, memory=8192, timeout=900)
def verify_cpu() -> dict[str, Any]:
    """Run Halo CPU unit tests and strict YAML config parsing inside stock halo:hopper-1.3.0."""
    t0 = time.time()
    _run_cmd(
        [
            "pytest",
            "-q",
            "tests/cpu/data/test_audio_stream_collator.py",
            "tests/cpu/trainers/test_loss_kwargs_contract.py",
            "tests/cpu/conventions/test_import_layering.py",
            "tests/cpu/conventions/test_hosted_conventions_are_stdlib.py",
        ]
    )
    _run_cmd(
        [
            "python",
            "-c",
            (
                "import sys; from trl import SFTConfig; "
                "from halo.configs.parser import HaloArgumentParser; "
                "from halo.configs.parallelism_arguments import ParallelismArguments; "
                "from halo.configs.preference import AudioStreamDPOScriptArguments; "
                "from halo.configs.script_arguments import ModelArguments; "
                "from halo.configs.sft import SFTScriptArguments; "
                "sys.argv = ['sft.py', 'examples/sft/gemma4/gemma4-12b-audio-stream-sft.yaml', '--use_cpu=true', '--bf16=false']; "
                "p = HaloArgumentParser((SFTScriptArguments, SFTConfig, ModelArguments, ParallelismArguments)); "
                "p.parse_dict(p.load_values()); "
                "sys.argv = ['audio_stream_dpo.py', 'examples/sft/gemma4/gemma4-12b-audio-stream-dpo.yaml', '--use_cpu=true', '--bf16=false']; "
                "p2 = HaloArgumentParser((AudioStreamDPOScriptArguments, SFTConfig, ModelArguments, ParallelismArguments)); "
                "p2.parse_dict(p2.load_values()); "
                "print('Strict Halo YAML parse OK for both Gemma 4 audio-stream configs!')"
            ),
        ]
    )
    return {"status": "ok", "wall_s": round(time.time() - t0, 1)}


def _check_trackio_private(report_to: str, trackio_space_id: str) -> dict[str, str]:
    if report_to not in ("none", "trackio"):
        raise ValueError(f"Unsupported report_to={report_to!r}")
    if report_to == "none":
        return {}
    if trackio_space_id != SPACE_ID:
        raise ValueError(f"Trackio space must be verified private space {SPACE_ID!r}")
    from huggingface_hub import HfApi

    token = os.getenv("HF_WRITE_TOKEN") or os.getenv("HF_TOKEN")
    if not token or HfApi(token=token).space_info(trackio_space_id).private is not True:
        raise ValueError("Trackio Space must be verified private before training")
    return {"TRACKIO_SPACE_ID": trackio_space_id}


@app.function(
    image=halo_image,
    gpu="H100",
    memory=65536,
    volumes={"/mnt/hf": hf_volume, "/mnt/data": data_volume},
    secrets=[hf_secret],
    timeout=18000,
)
def train_sft(
    config: str = SFT_CONFIG,
    output_dir: str = "/mnt/data/halo_audio_v4/checkpoints/gemma4-12b-audio-sft-halo",
    max_steps: int = -1,
    report_to: str = "none",
    trackio_space_id: str = SPACE_ID,
    overwrite_output_dir: bool = False,
) -> dict[str, Any]:
    """Run native Halo Stage-1 SFT (`scripts/training/sft.py`) on 1x H100."""
    t0 = time.time()
    extra_env = _check_trackio_private(report_to, trackio_space_id)
    Path("/tmp/hf_datasets").mkdir(parents=True, exist_ok=True)
    Path("/tmp/halo_tmp").mkdir(parents=True, exist_ok=True)
    cmd = [
        "python",
        "scripts/training/sft.py",
        config,
        f"--output_dir={output_dir}",
        f"--report_to={report_to}",
    ]
    if max_steps > 0:
        cmd.append(f"--max_steps={max_steps}")
    if overwrite_output_dir:
        cmd.append("--overwrite_output_dir=true")
    _run_cmd(cmd, extra_env=extra_env)
    data_volume.commit()
    return {"stage": "sft", "output_dir": output_dir, "wall_s": round(time.time() - t0, 1)}


@app.function(
    image=halo_image,
    gpu="H100",
    memory=65536,
    volumes={"/mnt/hf": hf_volume, "/mnt/data": data_volume},
    secrets=[hf_secret],
    timeout=14400,
)
def train_dpo(
    config: str = DPO_CONFIG,
    base_adapter_path: str = "/mnt/data/halo_audio_v4/checkpoints/gemma4-12b-audio-sft-halo",
    output_dir: str = "/mnt/data/halo_audio_v4/checkpoints/gemma4-12b-audio-dpo-halo",
    max_steps: int = -1,
    report_to: str = "none",
    trackio_space_id: str = SPACE_ID,
    overwrite_output_dir: bool = False,
) -> dict[str, Any]:
    """Run native Halo Stage-2 tick-boundary DPO (`scripts/training/preference/audio_stream_dpo.py`) on 1x H100."""
    t0 = time.time()
    extra_env = _check_trackio_private(report_to, trackio_space_id)
    Path("/tmp/hf_datasets").mkdir(parents=True, exist_ok=True)
    Path("/tmp/halo_tmp").mkdir(parents=True, exist_ok=True)
    cmd = [
        "python",
        "scripts/training/preference/audio_stream_dpo.py",
        config,
        f"--base_adapter_path={base_adapter_path}",
        f"--output_dir={output_dir}",
        f"--report_to={report_to}",
    ]
    if max_steps > 0:
        cmd.append(f"--max_steps={max_steps}")
    if overwrite_output_dir:
        cmd.append("--overwrite_output_dir=true")
    _run_cmd(cmd, extra_env=extra_env)
    data_volume.commit()
    return {"stage": "dpo", "output_dir": output_dir, "wall_s": round(time.time() - t0, 1)}


def _resolve_adapter_dir(raw_path: str) -> str:
    root = Path(raw_path)
    if (root / "adapter_config.json").is_file():
        return str(root)
    candidates = sorted(
        (p for p in root.glob("checkpoint-*") if (p / "adapter_config.json").is_file()),
        key=lambda p: int(p.name.split("-", 1)[1]) if p.name.split("-", 1)[1].isdigit() else -1,
    )
    if not candidates:
        raise FileNotFoundError(f"No adapter_config.json found in {root} or its checkpoint-* subdirs")
    return str(candidates[-1])


def _load_merged_model(adapter_paths: list[str]):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor

    processor = AutoProcessor.from_pretrained(MODEL_ID, revision=GEMMA4_REVISION)
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID,
        revision=GEMMA4_REVISION,
        dtype=torch.bfloat16,
        device_map="cuda:0",
        attn_implementation="sdpa",
    )
    for raw in adapter_paths:
        resolved = _resolve_adapter_dir(raw)
        print(f"Merging adapter: {resolved}", flush=True)
        model = PeftModel.from_pretrained(model, resolved).merge_and_unload()
    model.eval()
    return model, processor


@app.function(
    image=halo_image,
    gpu="H100",
    memory=65536,
    volumes={"/mnt/hf": hf_volume, "/mnt/data": data_volume},
    secrets=[hf_secret],
    timeout=7200,
)
def eval_stream(split: str, tag: str, adapter_paths: list[str]) -> dict[str, Any]:
    """Run incremental KV-cache streaming eval (`eval_v1` or `eval_v3`) on merged native Halo adapters."""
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
    path, originals = _metadata(split)
    frozen = split == "eval_v1"
    records = [frozen_v6_input(r) for r in originals] if frozen else [eval_v3_v6_input(r) for r in originals]
    model, processor = _load_merged_model(adapter_paths)
    token_ids = verify_native_tool_tokenizer(processor.tokenizer)
    wait_id, nl_id = resolve_stream_special_ids(processor.tokenizer)
    raw_eos = model.generation_config.eos_token_id or processor.tokenizer.eos_token_id
    eos_ids = set(raw_eos) if isinstance(raw_eos, (list, tuple, set)) else {int(raw_eos)}
    kv_diff = _verify_kv_cache_equivalence(model, processor, records[0], wait_id, native=True, single_tool=True)

    prefix_cache: dict[str, list[int]] = {}
    preds = {}
    run_tag = f"{tag}_{split}"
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
            print(f"[{run_tag}] {i}/{len(records)} clips ({time.monotonic() - start:.1f}s)", flush=True)

    scorer = eval_metrics if frozen else eval_metrics_v2
    refs = originals if frozen else [project_v6_reference(r) for r in originals]
    scored = scorer.score_predictions(refs, preds)
    if not frozen:
        cancellations = scored["by_subtype"]["cancel"]
        scored["summary"].update(cancel_pass_rate=cancellations["pass_rate"], cancel_count=cancellations["n_clips"])
    scored["summary"].update(
        tag=run_tag,
        eval_only_s=round(time.monotonic() - start, 1),
        kv_cache_max_abs_diff=kv_diff,
        modal_function_call_id=modal.current_function_call_id(),
        metadata_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        tokenizer_revision=GEMMA4_REVISION,
        native_token_ids=token_ids,
        single_tool_only=True,
        adapter_paths=adapter_paths,
    )
    (OUT / f"{run_tag}_summary.json").write_text(json.dumps(scored, indent=2, allow_nan=False))
    with (OUT / f"{run_tag}_preds.jsonl").open("w") as f:
        for cid, values in preds.items():
            f.write(json.dumps({"clip_id": cid, "preds": values}, ensure_ascii=False) + "\n")
    data_volume.commit()
    return scored["summary"]


@app.function(
    image=halo_image,
    gpu="H100",
    memory=65536,
    volumes={"/mnt/hf": hf_volume, "/mnt/data": data_volume},
    secrets=[hf_secret],
    timeout=1800,
)
def eval_general(tag: str, adapter_paths: list[str]) -> dict[str, Any]:
    """Run the 16-item general-capabilities regression probe on base (empty adapter_paths) or merged adapters."""
    import torch

    from competition.audio_sft.general_check import build_general_probe_items, score_general_responses

    _prepare()
    model, processor = _load_merged_model(adapter_paths)
    tokenizer = processor.tokenizer
    responses: dict[str, str] = {}
    t0 = time.monotonic()

    for item in build_general_probe_items():
        prompt = processor.apply_chat_template(item.messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to("cuda:0")
        with torch.no_grad():
            out_ids = model.generate(
                **inputs,
                max_new_tokens=160,
                do_sample=False,
            )
        gen_ids = out_ids[0, inputs["input_ids"].shape[1] :]
        reply = tokenizer.decode(gen_ids, skip_special_tokens=False)
        reply = reply.split("<turn|>")[0].split("<eos>")[0].strip()
        responses[item.item_id] = reply
        print(f"[general:{tag}] {item.item_id} ({item.domain}): {reply!r}", flush=True)

    scored = score_general_responses(responses)
    scored["summary"]["tag"] = tag
    scored["summary"]["adapter_paths"] = adapter_paths
    scored["summary"]["wall_s"] = round(time.monotonic() - t0, 1)
    (OUT / f"{tag}_general_check.json").write_text(json.dumps(scored, indent=2), encoding="utf-8")
    data_volume.commit()
    return scored["summary"]


@app.local_entrypoint()
def main(
    action: str = "verify",
    output_dir: str = "",
    base_adapter_path: str = "",
    adapters: str = "",
    split: str = "eval_v1",
    tag: str = "halo_native",
    max_steps: int = -1,
    report_to: str = "none",
    overwrite_output_dir: bool = False,
) -> None:
    if action == "verify":
        print(verify_cpu.remote(), flush=True)
    elif action == "sft":
        kwargs: dict[str, Any] = {
            "max_steps": max_steps,
            "report_to": report_to,
            "overwrite_output_dir": overwrite_output_dir,
        }
        if output_dir:
            kwargs["output_dir"] = output_dir
        print(train_sft.remote(**kwargs), flush=True)
    elif action == "dpo":
        kwargs = {
            "max_steps": max_steps,
            "report_to": report_to,
            "overwrite_output_dir": overwrite_output_dir,
        }
        if output_dir:
            kwargs["output_dir"] = output_dir
        if base_adapter_path:
            kwargs["base_adapter_path"] = base_adapter_path
        print(train_dpo.remote(**kwargs), flush=True)
    elif action == "eval_stream":
        adapter_list = [p.strip() for p in adapters.split(",") if p.strip()]
        print(eval_stream.remote(split=split, tag=tag, adapter_paths=adapter_list), flush=True)
    elif action == "eval_general":
        adapter_list = [p.strip() for p in adapters.split(",") if p.strip()]
        print(eval_general.remote(tag=tag, adapter_paths=adapter_list), flush=True)
    else:
        raise ValueError(f"Unknown action: {action!r}")
