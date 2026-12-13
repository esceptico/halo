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

from competition.audio_sft.modal_stream_v3 import (
    MODEL_ID,
    data_volume,
    halo_image,
    hf_volume,
    mount_source,
    voice_image,
)
from competition.audio_sft.modal_stream_v6 import OUT, SPACE_ID, _metadata, _prepare, _secrets
from competition.audio_sft.stream_compiler import GEMMA4_REVISION

SFT_CONFIG = "examples/sft/gemma4/gemma4-12b-audio-stream-sft.yaml"
DPO_CONFIG = "examples/sft/gemma4/gemma4-12b-audio-stream-dpo.yaml"
V9_WARMUP_CONFIG = "examples/sft/gemma4/gemma4-12b-audio-stream-v9-warmup.yaml"
V9_SFT_CONFIG = "examples/sft/gemma4/gemma4-12b-audio-stream-v9-sft.yaml"
V9_DPO_CONFIG = "examples/sft/gemma4/gemma4-12b-audio-stream-v9-dpo.yaml"
V10_WARMUP_CONFIG = "examples/sft/gemma4/gemma4-12b-audio-stream-v10-warmup.yaml"
V10_SFT_CONFIG = "examples/sft/gemma4/gemma4-12b-audio-stream-v10-sft.yaml"
V10_GRPO_CONFIG = "examples/grpo/gemma4/gemma4-12b-audio-stream-v10-grpo.yaml"
V10B_SFT_CONFIG = "examples/sft/gemma4/gemma4-12b-audio-stream-v10b-sft.yaml"
V10B_GRPO_CONFIG = "examples/grpo/gemma4/gemma4-12b-audio-stream-v10b-grpo.yaml"
V11_SMALL_WARMUP_CONFIG = "examples/sft/gemma4/gemma4-12b-audio-stream-v11-small-warmup.yaml"
V11_SMALL_SFT_CONFIG = "examples/sft/gemma4/gemma4-12b-audio-stream-v11-small-sft.yaml"
V11_WARMUP_CONFIG = "examples/sft/gemma4/gemma4-12b-audio-stream-v11-warmup.yaml"
V11_SFT_CONFIG = "examples/sft/gemma4/gemma4-12b-audio-stream-v11-sft.yaml"
V11_GRPO_CONFIG = "examples/grpo/gemma4/gemma4-12b-audio-stream-v11-grpo.yaml"
V12_SMALL_WARMUP_CONFIG = "examples/sft/gemma4/gemma4-12b-audio-stream-v12-small-warmup.yaml"
V12_SMALL_SFT_CONFIG = "examples/sft/gemma4/gemma4-12b-audio-stream-v12-small-sft.yaml"
V12_V2_WARMUP_CONFIG = "examples/sft/gemma4/gemma4-12b-audio-stream-v12-v2-warmup.yaml"
V12_V2_SFT_CONFIG = "examples/sft/gemma4/gemma4-12b-audio-stream-v12-v2-sft.yaml"
V13_WARMUP_CONFIG = "examples/sft/gemma4/gemma4-12b-audio-stream-v13-warmup.yaml"
V13_SFT_CONFIG = "examples/sft/gemma4/gemma4-12b-audio-stream-v13-sft.yaml"
V14_WARMUP_CONFIG = "examples/sft/gemma4/gemma4-12b-audio-stream-v14-warmup.yaml"
V14_SFT_CONFIG = "examples/sft/gemma4/gemma4-12b-audio-stream-v14-sft.yaml"
V15_WARMUP_CONFIG = "examples/sft/gemma4/gemma4-12b-audio-stream-v15-warmup.yaml"
V15_SFT_CONFIG = "examples/sft/gemma4/gemma4-12b-audio-stream-v15-sft.yaml"
V17_WARMUP_CONFIG = "examples/sft/gemma4/gemma4-12b-audio-stream-v17-warmup.yaml"
V17_SFT_CONFIG = "examples/sft/gemma4/gemma4-12b-audio-stream-v17-sft.yaml"
V18_WARMUP_CONFIG = "examples/sft/gemma4/gemma4-12b-audio-stream-v18-warmup.yaml"
V18_SFT_CONFIG = "examples/sft/gemma4/gemma4-12b-audio-stream-v18-sft.yaml"
PLAIN_ANCHORS_PATH = "/mnt/data/halo_audio_v4/plain_general_anchors.jsonl"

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
            "tests/cpu/data/test_voice_session.py",
            "tests/cpu/data/test_audio_stream_v15.py",
            "tests/cpu/data/test_eval_v12_scorer.py",
            "tests/cpu/grpo/test_audio_stream_grpo.py",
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
                "import sys\n"
                "from trl import SFTConfig\n"
                "from halo.configs.grpo_audio_stream import AudioStreamGRPOScriptArguments\n"
                "from halo.configs.parser import HaloArgumentParser\n"
                "from halo.configs.parallelism_arguments import ParallelismArguments\n"
                "from halo.configs.preference import AudioStreamDPOScriptArguments\n"
                "from halo.configs.script_arguments import ModelArguments\n"
                "from halo.configs.sft import SFTScriptArguments\n"
                "for cfg in (\n"
                "    'examples/sft/gemma4/gemma4-12b-audio-stream-sft.yaml',\n"
                "    'examples/sft/gemma4/gemma4-12b-audio-stream-v9-warmup.yaml',\n"
                "    'examples/sft/gemma4/gemma4-12b-audio-stream-v9-sft.yaml',\n"
                "    'examples/sft/gemma4/gemma4-12b-audio-stream-v10-warmup.yaml',\n"
                "    'examples/sft/gemma4/gemma4-12b-audio-stream-v10-sft.yaml',\n"
                "    'examples/sft/gemma4/gemma4-12b-audio-stream-v12-small-warmup.yaml',\n"
                "    'examples/sft/gemma4/gemma4-12b-audio-stream-v12-small-sft.yaml',\n"
                "    'examples/sft/gemma4/gemma4-12b-audio-stream-v12-v2-warmup.yaml',\n"
                "    'examples/sft/gemma4/gemma4-12b-audio-stream-v12-v2-sft.yaml',\n"
                "    'examples/sft/gemma4/gemma4-12b-audio-stream-v13-warmup.yaml',\n"
                "    'examples/sft/gemma4/gemma4-12b-audio-stream-v13-sft.yaml',\n"
                f"    '{V14_WARMUP_CONFIG}', '{V14_SFT_CONFIG}',\n"
                f"    '{V15_WARMUP_CONFIG}', '{V15_SFT_CONFIG}',\n"
                f"    '{V17_WARMUP_CONFIG}', '{V17_SFT_CONFIG}',\n"
                "):\n"
                "    sys.argv = ['sft.py', cfg, '--use_cpu=true', '--bf16=false']\n"
                "    p = HaloArgumentParser((SFTScriptArguments, SFTConfig, ModelArguments, ParallelismArguments))\n"
                "    p.parse_dict(p.load_values())\n"
                "for cfg in (\n"
                "    'examples/sft/gemma4/gemma4-12b-audio-stream-dpo.yaml',\n"
                "    'examples/sft/gemma4/gemma4-12b-audio-stream-v9-dpo.yaml',\n"
                "):\n"
                "    sys.argv = ['audio_stream_dpo.py', cfg, '--use_cpu=true', '--bf16=false']\n"
                "    p = HaloArgumentParser((AudioStreamDPOScriptArguments, SFTConfig, ModelArguments, ParallelismArguments))\n"
                "    p.parse_dict(p.load_values())\n"
                "for cfg in (\n"
                "    'examples/grpo/gemma4/gemma4-12b-audio-stream-v10-grpo.yaml',\n"
                "):\n"
                "    sys.argv = ['audio_stream_grpo.py', cfg, '--use_cpu=true', '--bf16=false']\n"
                "    p = HaloArgumentParser((AudioStreamGRPOScriptArguments, SFTConfig, ModelArguments, ParallelismArguments))\n"
                "    p.parse_dict(p.load_values())\n"
                "print('Parsed the Gemma 4 audio stream configs.')\n"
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
    timeout=21600,
)
def train_v9_pipeline(smoke: bool = False) -> dict[str, Any]:
    """Run v9 end-to-end on 1x H100: write 400 plain anchors -> Stage 0 token warmup -> Stage 1 SFT -> Stage 2 DPO."""
    from competition.audio_sft.build_plain_anchors import write_plain_anchors

    t0 = time.time()
    Path("/tmp/hf_datasets").mkdir(parents=True, exist_ok=True)
    Path("/tmp/halo_tmp").mkdir(parents=True, exist_ok=True)
    n_anchors = write_plain_anchors(Path(PLAIN_ANCHORS_PATH))
    print(f"Wrote {n_anchors} plain general anchor rows to {PLAIN_ANCHORS_PATH}", flush=True)
    data_volume.commit()

    prefix = "_smoke_v9b" if smoke else "gemma4-12b-audio-v9b"
    warmup_dir = f"/mnt/data/halo_audio_v4/checkpoints/{prefix}-warmup"
    sft_dir = f"/mnt/data/halo_audio_v4/checkpoints/{prefix}-sft"
    dpo_dir = f"/mnt/data/halo_audio_v4/checkpoints/{prefix}-dpo"

    # Stage 0: reserved token (<unused0>, <unused1>) embedding warmup (7,680 params only)
    cmd0 = ["python", "scripts/training/sft.py", V9_WARMUP_CONFIG, f"--output_dir={warmup_dir}"]
    if smoke:
        cmd0 += ["--max_steps=2", "--save_steps=2", "--overwrite_output_dir=true"]
    t_s0 = time.time()
    _run_cmd(cmd0)
    data_volume.commit()
    s0_s = round(time.time() - t_s0, 1)

    # Stage 1: full 1-epoch SFT (LoRA r=32 + trainable_token_indices=[6, 7] + plain anchors)
    cmd1 = [
        "python",
        "scripts/training/sft.py",
        V9_SFT_CONFIG,
        f"--audio_stream_base_adapter_path={warmup_dir}",
        f"--output_dir={sft_dir}",
    ]
    if smoke:
        cmd1 += ["--max_steps=2", "--overwrite_output_dir=true"]
    t_s1 = time.time()
    _run_cmd(cmd1)
    data_volume.commit()
    s1_s = round(time.time() - t_s1, 1)

    # Stage 2: full 1-epoch tick-boundary DPO (<unused0> vs <unused1> vs <|tool_call>) + plain anchors
    cmd2 = [
        "python",
        "scripts/training/preference/audio_stream_dpo.py",
        V9_DPO_CONFIG,
        f"--base_adapter_path={warmup_dir},{sft_dir}",
        f"--output_dir={dpo_dir}",
    ]
    if smoke:
        cmd2 += ["--max_steps=2", "--overwrite_output_dir=true"]
    t_s2 = time.time()
    _run_cmd(cmd2)
    data_volume.commit()
    s2_s = round(time.time() - t_s2, 1)

    return {
        "pipeline": "v9_smoke" if smoke else "v9_full",
        "n_anchors": n_anchors,
        "warmup_dir": warmup_dir,
        "sft_dir": sft_dir,
        "dpo_dir": dpo_dir,
        "stage0_s": s0_s,
        "stage1_s": s1_s,
        "stage2_s": s2_s,
        "total_wall_s": round(time.time() - t0, 1),
    }


@app.function(
    image=halo_image,
    gpu="H100",
    memory=65536,
    volumes={"/mnt/hf": hf_volume, "/mnt/data": data_volume},
    secrets=[hf_secret],
    timeout=7200,
)
def eval_stream(
    split: str,
    tag: str,
    adapter_paths: list[str],
    wait_token: str = ".",
    say_token: str = "<say>",
) -> dict[str, Any]:
    """Run incremental KV-cache streaming eval (`eval_v1` or `eval_v3`) on merged native Halo adapters."""
    from competition.audio_sft import eval_metrics, eval_metrics_v2
    from competition.audio_sft.modal_stream_v3 import _rollout_clip_kv_stream, _verify_kv_cache_equivalence
    from competition.audio_sft.stream_eval_v6 import eval_v3_v6_input, frozen_v6_input, project_v6_reference
    from halo.data.audio_stream import (
        build_stream_prefix_ids,
        resolve_stream_special_ids,
        verify_native_tool_tokenizer,
    )

    _prepare()
    if split not in ("eval_v1", "eval_v3"):
        raise ValueError(f"Not an eval split: {split}")
    path, originals = _metadata(split)
    frozen = split == "eval_v1"
    records = [frozen_v6_input(r) for r in originals] if frozen else [eval_v3_v6_input(r) for r in originals]
    model, processor = _load_merged_model(adapter_paths)
    token_ids = verify_native_tool_tokenizer(processor.tokenizer)
    wait_id, nl_id = resolve_stream_special_ids(processor.tokenizer, wait_token=wait_token)
    raw_eos = model.generation_config.eos_token_id or processor.tokenizer.eos_token_id
    eos_ids = set(raw_eos) if isinstance(raw_eos, (list, tuple, set)) else {int(raw_eos)}
    kv_diff = (
        _verify_kv_cache_equivalence(model, processor, records[0], wait_id, native=True, single_tool=True)
        if wait_token == "." and say_token == "<say>"
        else 0.0
    )

    prefix_cache: dict[str, list[int]] = {}
    preds = {}
    run_tag = f"{tag}_{split}"
    start = time.monotonic()
    for i, rec in enumerate(records, start=1):
        prompt = rec["system_prompt"]
        if prompt not in prefix_cache:
            prefix_cache[prompt] = build_stream_prefix_ids(
                processor,
                prompt,
                native=True,
                single_tool=True,
                wait_token=wait_token,
                say_token=say_token,
            )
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
            say_token=say_token,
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


@app.function(
    image=halo_image,
    gpu="H100",
    memory=65536,
    volumes={"/mnt/hf": hf_volume, "/mnt/data": data_volume},
    secrets=[hf_secret],
    timeout=600,
)
def probe_tokens() -> dict[str, Any]:
    """Verify <unused0>/<unused1> IDs, tied embeddings, gradients, and merge fidelity on Gemma 4 in Halo 1.3.0."""
    import tempfile

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForImageTextToText, AutoProcessor

    from halo.models.peft_adapters import adapted_tied_embeddings

    processor = AutoProcessor.from_pretrained(MODEL_ID, revision=GEMMA4_REVISION)
    tok = processor.tokenizer
    u0_id = tok.convert_tokens_to_ids("<unused0>")
    u1_id = tok.convert_tokens_to_ids("<unused1>")
    u0_tok, u1_tok = tok.convert_ids_to_tokens([u0_id, u1_id])
    print(f"Unused slots: ({u0_id}, {u0_tok!r}), ({u1_id}, {u1_tok!r})", flush=True)
    assert (u0_id, u1_id) == (6, 7)

    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID,
        revision=GEMMA4_REVISION,
        dtype=torch.bfloat16,
        device_map="cuda:0",
        attn_implementation="sdpa",
    )
    in_emb = model.get_input_embeddings()
    out_emb = model.get_output_embeddings()
    tied = in_emb.weight is out_emb.weight
    wait_ref_id = tok.encode("wait", add_special_tokens=False)[0]
    orig_u0 = in_emb.weight[u0_id].detach().clone()
    orig_u1 = in_emb.weight[u1_id].detach().clone()
    print(
        f"Tied={tied}, norms: u0={orig_u0.float().norm().item():.4f}, "
        f"u1={orig_u1.float().norm().item():.4f}, wait={in_emb.weight[wait_ref_id].float().norm().item():.4f}",
        flush=True,
    )

    lora_cfg = LoraConfig(
        r=8,
        lora_alpha=16,
        target_modules=["q_proj", "v_proj"],
        trainable_token_indices=[u0_id, u1_id],
        task_type="CAUSAL_LM",
    )
    peft_model = get_peft_model(model, lora_cfg)
    adapted_tied = adapted_tied_embeddings(peft_model)

    # Test 1: Does lm_head logit for u0_id get gradient when u0_id is ONLY in labels (not input_ids)?
    plain_ids = torch.tensor([[2, wait_ref_id, wait_ref_id]], device="cuda:0")
    target_u0_labels = torch.tensor([[-100, u0_id, u1_id]], device="cuda:0")
    before_plain_logits = peft_model(input_ids=plain_ids, use_cache=False).logits[:, :, u0_id].detach().clone()
    peft_model(input_ids=plain_ids, labels=target_u0_labels, use_cache=False).loss.backward()
    lm_head_only_grad = {}
    for name, param in peft_model.named_parameters():
        if param.requires_grad and "trainable_tokens" in name:
            lm_head_only_grad[name] = None if param.grad is None else float(param.grad.float().norm().item())
    print(f"Grad when u0/u1 ONLY in labels (tests tied lm_head flow): {lm_head_only_grad}", flush=True)

    # Test 2: Perturb trainable_tokens_delta by +0.5 and verify BOTH live lm_head logits AND merged weights change!
    with torch.no_grad():
        for name, param in peft_model.named_parameters():
            if param.requires_grad and "trainable_tokens" in name:
                param.add_(0.5)
        perturbed_plain_logits = peft_model(input_ids=plain_ids, use_cache=False).logits[:, :, u0_id].detach().clone()
        live_lm_head_logit_shift = float((perturbed_plain_logits - before_plain_logits).abs().max().item())
        input_with_u0 = torch.tensor([[2, u0_id, u1_id]], device="cuda:0")
        before_merge_logits = peft_model(input_ids=input_with_u0, use_cache=False).logits.detach().clone()

    with tempfile.TemporaryDirectory() as tmp:
        peft_model.save_pretrained(tmp)
        merged = peft_model.merge_and_unload()
        after_merge_logits = merged(input_ids=input_with_u0, use_cache=False).logits.detach().clone()
        max_merge_diff = float((before_merge_logits - after_merge_logits).abs().max().item())
        merged_tied = merged.get_input_embeddings().weight is merged.get_output_embeddings().weight
        in_delta = float((merged.get_input_embeddings().weight[u0_id] - orig_u0).abs().max().item())
        out_delta = float((merged.get_output_embeddings().weight[u0_id] - orig_u0).abs().max().item())
        print(
            f"live_lm_head_logit_shift={live_lm_head_logit_shift:.4f}, max_merge_diff={max_merge_diff:.6f}, "
            f"merged_tied={merged_tied}, in_delta={in_delta:.4f}, out_delta={out_delta:.4f}",
            flush=True,
        )

    return {
        "u0": (u0_id, u0_tok),
        "u1": (u1_id, u1_tok),
        "tied": tied,
        "adapted_tied": adapted_tied,
        "lm_head_only_grad": lm_head_only_grad,
        "live_lm_head_logit_shift": live_lm_head_logit_shift,
        "max_merge_diff": max_merge_diff,
        "merged_tied": merged_tied,
        "in_delta": in_delta,
        "out_delta": out_delta,
    }


@app.function(
    image=halo_image,
    gpu="H100",
    memory=65536,
    volumes={"/mnt/hf": hf_volume, "/mnt/data": data_volume},
    secrets=[hf_secret],
    timeout=21600,
)
def train_v10_sft(
    smoke: bool = False,
    warmup_out: str = "/mnt/data/halo_audio_v5/checkpoints/gemma4-12b-audio-v10-warmup",
    sft_out: str = "/mnt/data/halo_audio_v5/checkpoints/gemma4-12b-audio-v10-sft",
) -> dict[str, Any]:
    """Run v10 Stage 0 (orthogonal <unused0>/<unused1> warmup) + Stage 1 (real-audio SFT) on 1x H100."""
    t0 = time.time()
    Path("/tmp/hf_datasets").mkdir(parents=True, exist_ok=True)
    Path("/tmp/halo_tmp").mkdir(parents=True, exist_ok=True)
    if smoke:
        warmup_out = "/mnt/data/halo_audio_v5/checkpoints/gemma4-12b-audio-v10-smoke-warmup"
        sft_out = "/mnt/data/halo_audio_v5/checkpoints/gemma4-12b-audio-v10-smoke-sft"

    if smoke or not (Path(warmup_out) / "checkpoint-80" / "adapter_config.json").is_file():
        cmd_w = [
            "python",
            "scripts/training/sft.py",
            V10_WARMUP_CONFIG,
            f"--output_dir={warmup_out}",
            "--overwrite_output_dir=true",
        ]
        if smoke:
            cmd_w += ["--max_steps=4", "--save_steps=4", "--logging_steps=1"]
        _run_cmd(cmd_w)
        data_volume.commit()
    else:
        print(f"Reusing existing completed Stage 0 warmup at {warmup_out}", flush=True)

    # Pre-validate every single record through build_stream_sequence (cached prefixes, ~3s total!)
    _run_cmd(
        [
            "python",
            "-c",
            (
                "from transformers import AutoProcessor\n"
                "from halo.data.audio_stream import build_stream_prefix_ids, build_stream_sequence, load_audio_stream_records, resolve_dpo_decision_ids\n"
                "proc = AutoProcessor.from_pretrained('google/gemma-4-12B-it', revision='43c9d014b231474fa7212dbb48a762566c2b255d')\n"
                "w_id, nl_id, s_id, _ = resolve_dpo_decision_ids(proc.tokenizer, wait_token='<unused0>', say_token='<unused1>')\n"
                "recs = load_audio_stream_records(['/mnt/data/halo_audio_v5/train_sft.jsonl', '/mnt/data/halo_audio_v5/train_rl.jsonl'])\n"
                "pref_cache = {}\n"
                "max_len = 0\n"
                "for r in recs:\n"
                "    if r.get('modality') == 'plain_text': continue\n"
                "    decls = r.get('tool_declarations')\n"
                "    key = (r['system_prompt'], tuple(decls) if decls is not None else None)\n"
                "    pref = pref_cache.get(key)\n"
                "    if pref is None:\n"
                "        pref = build_stream_prefix_ids(proc, r['system_prompt'], native=True, single_tool=True, tool_declarations=decls, wait_token='<unused0>', say_token='<unused1>')\n"
                "        pref_cache[key] = pref\n"
                "    seq = build_stream_sequence(r, proc.tokenizer, pref, w_id, nl_id, say_token_id=s_id)\n"
                "    max_len = max(max_len, len(seq['input_ids']))\n"
                "assert max_len <= 4096, f'max_len={max_len} > 4096'\n"
                "print(f'Pre-validated {len(recs)} SFT+RL records cleanly! unique_prefixes={len(pref_cache)}, max_len={max_len}', flush=True)\n"
            ),
        ]
    )

    cmd_s = [
        "python",
        "scripts/training/sft.py",
        V10_SFT_CONFIG,
        f"--audio_stream_base_adapter_path={warmup_out}",
        f"--output_dir={sft_out}",
        "--overwrite_output_dir=true",
    ]
    if smoke:
        cmd_s += ["--max_steps=4", "--save_strategy=steps", "--save_steps=4", "--logging_steps=1"]
    _run_cmd(cmd_s)
    data_volume.commit()
    return {"status": "ok", "warmup_out": warmup_out, "sft_out": sft_out, "wall_s": round(time.time() - t0, 1)}


@app.function(
    image=halo_image,
    gpu="H100",
    memory=65536,
    volumes={"/mnt/hf": hf_volume, "/mnt/data": data_volume},
    secrets=[hf_secret],
    timeout=21600,
)
def train_v10_grpo(
    smoke: bool = False,
    base_adapter_path: str = "",
    output_dir: str = "/mnt/data/halo_audio_v5/checkpoints/gemma4-12b-audio-v10-grpo",
    max_steps: int = -1,
    learning_rate: float = 0.0,
) -> dict[str, Any]:
    """Run native Halo on-policy Audio-Stream GRPO RL (`scripts/training/grpo/audio_stream_grpo.py`) on 1x H100."""
    t0 = time.time()
    Path("/tmp/hf_datasets").mkdir(parents=True, exist_ok=True)
    Path("/tmp/halo_tmp").mkdir(parents=True, exist_ok=True)
    if smoke:
        output_dir = "/mnt/data/halo_audio_v5/checkpoints/gemma4-12b-audio-v10-smoke-grpo"
    cmd = [
        "python",
        "scripts/training/grpo/audio_stream_grpo.py",
        V10_GRPO_CONFIG,
        f"--output_dir={output_dir}",
        "--overwrite_output_dir=true",
    ]
    if base_adapter_path:
        cmd.append(f"--base_adapter_path={base_adapter_path}")
    if smoke:
        cmd += ["--max_steps=3", "--save_steps=3", "--logging_steps=1", "--gradient_accumulation_steps=2"]
    elif max_steps > 0:
        cmd.append(f"--max_steps={max_steps}")
    if learning_rate > 0:
        cmd.append(f"--learning_rate={learning_rate}")
    _run_cmd(cmd)
    data_volume.commit()
    return {"status": "ok", "output_dir": output_dir, "wall_s": round(time.time() - t0, 1)}


@app.function(
    image=halo_image,
    gpu="H100",
    memory=65536,
    volumes={"/mnt/hf": hf_volume, "/mnt/data": data_volume},
    secrets=[hf_secret],
    timeout=14400,
)
def train_v10b_sft(
    output_dir: str = "/mnt/data/halo_audio_v5b/checkpoints/gemma4-12b-audio-v10b-sft",
    max_steps: int = -1,
) -> dict[str, Any]:
    """Run v10b noise-floor-invariant SFT continuation on top of v10-warmup + v10-sft."""
    t0 = time.time()
    Path("/tmp/hf_datasets").mkdir(parents=True, exist_ok=True)
    Path("/tmp/halo_tmp").mkdir(parents=True, exist_ok=True)
    cmd = [
        "python",
        "scripts/training/sft.py",
        V10B_SFT_CONFIG,
        f"--output_dir={output_dir}",
        "--overwrite_output_dir=true",
    ]
    if max_steps > 0:
        cmd.append(f"--max_steps={max_steps}")
    _run_cmd(cmd)
    data_volume.commit()
    return {"status": "ok", "output_dir": output_dir, "wall_s": round(time.time() - t0, 1)}


@app.function(
    image=halo_image,
    gpu="H100",
    memory=65536,
    volumes={"/mnt/hf": hf_volume, "/mnt/data": data_volume},
    secrets=[hf_secret],
    timeout=21600,
)
def train_v10b_grpo(
    output_dir: str = "/mnt/data/halo_audio_v5b/checkpoints/gemma4-12b-audio-v10b-grpo",
    max_steps: int = -1,
) -> dict[str, Any]:
    """Run v10b native Halo on-policy Audio-Stream GRPO RL on top of v10b-sft (NO DPO!)."""
    t0 = time.time()
    Path("/tmp/hf_datasets").mkdir(parents=True, exist_ok=True)
    Path("/tmp/halo_tmp").mkdir(parents=True, exist_ok=True)
    cmd = [
        "python",
        "scripts/training/grpo/audio_stream_grpo.py",
        V10B_GRPO_CONFIG,
        f"--output_dir={output_dir}",
        "--overwrite_output_dir=true",
    ]
    if max_steps > 0:
        cmd.append(f"--max_steps={max_steps}")
    _run_cmd(cmd)
    data_volume.commit()
    return {"status": "ok", "output_dir": output_dir, "wall_s": round(time.time() - t0, 1)}


@app.function(
    image=halo_image,
    gpu="H100",
    memory=65536,
    volumes={"/mnt/hf": hf_volume, "/mnt/data": data_volume},
    secrets=[hf_secret],
    timeout=14400,
)
def train_v11_small_sft(
    warmup_dir: str = "/mnt/data/halo_audio_v11_small/checkpoints/gemma4-12b-audio-v11-small-v2-warmup",
    output_dir: str = "/mnt/data/halo_audio_v11_small/checkpoints/gemma4-12b-audio-v11-small-v2-sft",
    max_steps: int = -1,
    skip_warmup: bool = False,
) -> dict[str, Any]:
    """Run clean v11_small Stage 0 warmup + Stage 1 LoRA SFT on Base Gemma-4 12B inside stock halo:hopper-1.3.0."""
    t0 = time.time()
    Path("/tmp/hf_datasets").mkdir(parents=True, exist_ok=True)
    Path("/tmp/halo_tmp").mkdir(parents=True, exist_ok=True)
    if not skip_warmup:
        _run_cmd(
            [
                "python",
                "scripts/training/sft.py",
                V11_SMALL_WARMUP_CONFIG,
                f"--output_dir={warmup_dir}",
                "--overwrite_output_dir=true",
            ]
        )
        data_volume.commit()
    cmd = [
        "python",
        "scripts/training/sft.py",
        V11_SMALL_SFT_CONFIG,
        f"--audio_stream_base_adapter_path={warmup_dir}",
        f"--output_dir={output_dir}",
        "--overwrite_output_dir=true",
    ]
    if max_steps > 0:
        cmd.append(f"--max_steps={max_steps}")
    _run_cmd(cmd)
    data_volume.commit()
    return {"status": "ok", "warmup_dir": warmup_dir, "output_dir": output_dir, "wall_s": round(time.time() - t0, 1)}


@app.function(
    image=halo_image,
    gpu="H100",
    memory=65536,
    volumes={"/mnt/hf": hf_volume, "/mnt/data": data_volume},
    secrets=[hf_secret],
    timeout=18000,
)
def train_v11_sft(
    warmup_dir: str = "/mnt/data/halo_audio_v11/checkpoints/gemma4-12b-audio-v11-warmup",
    output_dir: str = "/mnt/data/halo_audio_v11/checkpoints/gemma4-12b-audio-v11-sft",
    max_steps: int = -1,
    skip_warmup: bool = False,
) -> dict[str, Any]:
    """Run full generalized v11 Stage 0 warmup + Stage 1 LoRA SFT inside stock halo:hopper-1.3.0."""
    t0 = time.time()
    Path("/tmp/hf_datasets").mkdir(parents=True, exist_ok=True)
    Path("/tmp/halo_tmp").mkdir(parents=True, exist_ok=True)
    if not skip_warmup:
        _run_cmd(
            [
                "python",
                "scripts/training/sft.py",
                V11_WARMUP_CONFIG,
                f"--output_dir={warmup_dir}",
                "--overwrite_output_dir=true",
            ]
        )
        data_volume.commit()
    cmd = [
        "python",
        "scripts/training/sft.py",
        V11_SFT_CONFIG,
        f"--audio_stream_base_adapter_path={warmup_dir}",
        f"--output_dir={output_dir}",
        "--overwrite_output_dir=true",
    ]
    if max_steps > 0:
        cmd.append(f"--max_steps={max_steps}")
    _run_cmd(cmd)
    data_volume.commit()
    return {"status": "ok", "warmup_dir": warmup_dir, "output_dir": output_dir, "wall_s": round(time.time() - t0, 1)}


@app.function(
    image=halo_image,
    gpu="H100",
    memory=65536,
    volumes={"/mnt/hf": hf_volume, "/mnt/data": data_volume},
    secrets=[hf_secret],
    timeout=21600,
)
def train_v11_grpo(
    output_dir: str = "/mnt/data/halo_audio_v11/checkpoints/gemma4-12b-audio-v11-grpo",
    max_steps: int = -1,
) -> dict[str, Any]:
    """Run full v11 Stage 2 native Halo on-policy Audio-Stream GRPO RL (NO DPO!)."""
    t0 = time.time()
    Path("/tmp/hf_datasets").mkdir(parents=True, exist_ok=True)
    Path("/tmp/halo_tmp").mkdir(parents=True, exist_ok=True)
    cmd = [
        "python",
        "scripts/training/grpo/audio_stream_grpo.py",
        V11_GRPO_CONFIG,
        f"--output_dir={output_dir}",
        "--overwrite_output_dir=true",
    ]
    if max_steps > 0:
        cmd.append(f"--max_steps={max_steps}")
    _run_cmd(cmd)
    data_volume.commit()
    return {"status": "ok", "output_dir": output_dir, "wall_s": round(time.time() - t0, 1)}


@app.function(
    image=halo_image,
    gpu="H100",
    memory=65536,
    volumes={"/mnt/hf": hf_volume, "/mnt/data": data_volume},
    secrets=[hf_secret],
    timeout=14400,
)
def train_v12_small_sft(
    warmup_dir: str = "/mnt/data/halo_audio_v12_small/checkpoints/gemma4-12b-audio-v12-small-warmup",
    output_dir: str = "/mnt/data/halo_audio_v12_small/checkpoints/gemma4-12b-audio-v12-small-sft",
    max_steps: int = -1,
    skip_warmup: bool = False,
) -> dict[str, Any]:
    """Run clean verified v12_small Stage 0 warmup + Stage 1 pure native Halo SFT (NO GRPO)."""
    t0 = time.time()
    Path("/tmp/hf_datasets").mkdir(parents=True, exist_ok=True)
    Path("/tmp/halo_tmp").mkdir(parents=True, exist_ok=True)
    if not skip_warmup:
        _run_cmd(
            [
                "python",
                "scripts/training/sft.py",
                V12_SMALL_WARMUP_CONFIG,
                f"--output_dir={warmup_dir}",
                "--overwrite_output_dir=true",
            ]
        )
        data_volume.commit()
    cmd = [
        "python",
        "scripts/training/sft.py",
        V12_SMALL_SFT_CONFIG,
        f"--audio_stream_base_adapter_path={warmup_dir}",
        f"--output_dir={output_dir}",
        "--overwrite_output_dir=true",
    ]
    if max_steps > 0:
        cmd.append(f"--max_steps={max_steps}")
    _run_cmd(cmd)
    data_volume.commit()
    return {"status": "ok", "warmup_dir": warmup_dir, "output_dir": output_dir, "wall_s": round(time.time() - t0, 1)}


@app.function(
    image=halo_image,
    gpu="H100",
    memory=65536,
    volumes={"/mnt/hf": hf_volume, "/mnt/data": data_volume},
    secrets=[hf_secret],
    timeout=14400,
)
def train_v12_v2_sft(
    warmup_dir: str = "/mnt/data/halo_audio_v12_v2/checkpoints/gemma4-12b-audio-v12-v2-warmup",
    output_dir: str = "/mnt/data/halo_audio_v12_v2/checkpoints/gemma4-12b-audio-v12-v2-sft",
    max_steps: int = -1,
    skip_warmup: bool = False,
) -> dict[str, Any]:
    """Run v12_v2 Stage 0 warmup + Stage 1 pure native Halo SFT (NO GRPO, trainable special tokens)."""
    t0 = time.time()
    Path("/tmp/hf_datasets").mkdir(parents=True, exist_ok=True)
    Path("/tmp/halo_tmp").mkdir(parents=True, exist_ok=True)
    if not skip_warmup:
        _run_cmd(
            [
                "python",
                "scripts/training/sft.py",
                V12_V2_WARMUP_CONFIG,
                f"--output_dir={warmup_dir}",
                "--overwrite_output_dir=true",
            ]
        )
        data_volume.commit()
    cmd = [
        "python",
        "scripts/training/sft.py",
        V12_V2_SFT_CONFIG,
        f"--audio_stream_base_adapter_path={warmup_dir}",
        f"--output_dir={output_dir}",
        "--overwrite_output_dir=true",
    ]
    if max_steps > 0:
        cmd.append(f"--max_steps={max_steps}")
    _run_cmd(cmd)
    data_volume.commit()
    return {"status": "ok", "warmup_dir": warmup_dir, "output_dir": output_dir, "wall_s": round(time.time() - t0, 1)}


@app.function(
    image=halo_image,
    gpu="H100",
    memory=65536,
    volumes={"/mnt/hf": hf_volume, "/mnt/data": data_volume},
    secrets=[hf_secret],
    timeout=14400,
)
def train_v13_sft(
    warmup_dir: str = "/mnt/data/halo_audio_v13/checkpoints/gemma4-12b-audio-v13-warmup",
    output_dir: str = "/mnt/data/halo_audio_v13/checkpoints/gemma4-12b-audio-v13-sft",
    max_steps: int = -1,
    skip_warmup: bool = False,
) -> dict[str, Any]:
    """Run v13 Stage 0 warmup + Stage 1 pure native Halo SFT (NO GRPO; strictly wait/say/call:delegate{query})."""
    t0 = time.time()
    Path("/tmp/hf_datasets").mkdir(parents=True, exist_ok=True)
    Path("/tmp/halo_tmp").mkdir(parents=True, exist_ok=True)
    if not skip_warmup:
        _run_cmd(
            [
                "python",
                "scripts/training/sft.py",
                V13_WARMUP_CONFIG,
                f"--output_dir={warmup_dir}",
                "--overwrite_output_dir=true",
            ]
        )
        data_volume.commit()
    cmd = [
        "python",
        "scripts/training/sft.py",
        V13_SFT_CONFIG,
        f"--audio_stream_base_adapter_path={warmup_dir}",
        f"--output_dir={output_dir}",
        "--overwrite_output_dir=true",
    ]
    if max_steps > 0:
        cmd.append(f"--max_steps={max_steps}")
    _run_cmd(cmd)
    data_volume.commit()
    return {"status": "ok", "warmup_dir": warmup_dir, "output_dir": output_dir, "wall_s": round(time.time() - t0, 1)}


@app.function(
    image=halo_image,
    gpu=["H100", "H200"],
    memory=65536,
    volumes={"/mnt/hf": hf_volume, "/mnt/data": data_volume},
    secrets=[hf_secret],
    timeout=14400,
)
def train_v14_sft(
    warmup_dir: str = "/mnt/data/halo_audio_v14/checkpoints/gemma4-12b-audio-v14-warmup",
    output_dir: str = "/mnt/data/halo_audio_v14/checkpoints/gemma4-12b-audio-v14-sft",
    max_steps: int = -1,
    skip_warmup: bool = False,
) -> dict[str, Any]:
    """Run v14 Stage 0 warmup + Stage 1 pure native Halo SFT (rebalanced short turns + casual delegate)."""
    t0 = time.time()
    Path("/tmp/hf_datasets").mkdir(parents=True, exist_ok=True)
    Path("/tmp/halo_tmp").mkdir(parents=True, exist_ok=True)
    if not skip_warmup:
        _run_cmd(
            [
                "python",
                "scripts/training/sft.py",
                V14_WARMUP_CONFIG,
                f"--output_dir={warmup_dir}",
                "--overwrite_output_dir=true",
            ]
        )
        data_volume.commit()
    cmd = [
        "python",
        "scripts/training/sft.py",
        V14_SFT_CONFIG,
        f"--audio_stream_base_adapter_path={warmup_dir}",
        f"--output_dir={output_dir}",
        "--overwrite_output_dir=true",
    ]
    if max_steps > 0:
        cmd.append(f"--max_steps={max_steps}")
    _run_cmd(cmd)
    data_volume.commit()
    return {"status": "ok", "warmup_dir": warmup_dir, "output_dir": output_dir, "wall_s": round(time.time() - t0, 1)}


@app.function(image=mount_source(voice_image), cpu=2, memory=8192, volumes={"/mnt/data": data_volume}, timeout=1800)
def prepare_v15() -> dict[str, Any]:
    """Build the reviewed training set without allocating a GPU."""
    from competition.audio_sft.build_dataset_v15 import build_v15
    from competition.audio_sft.voice_activity import new_detector

    counts = build_v15(new_detector=new_detector)
    data_volume.commit()
    return counts


@app.function(
    image=halo_image,
    gpu=["H100", "H200"],
    memory=65536,
    volumes={"/mnt/hf": hf_volume, "/mnt/data": data_volume},
    secrets=[hf_secret],
    timeout=14400,
)
def train_v15_sft(max_steps: int = -1, resume_warmup: bool = False) -> dict[str, Any]:
    """Keep short checks ephemeral and never overwrite either stage of a full run."""
    from tempfile import TemporaryDirectory

    import yaml

    from competition.audio_sft.build_dataset_v15 import V15, verify_v15

    if max_steps < -1 or max_steps == 0 or (resume_warmup and max_steps > 0):
        raise ValueError("Use -1 for a full run or a positive number for a fresh temporary check.")
    verify_v15()
    configs = [V15_WARMUP_CONFIG, V15_SFT_CONFIG]
    warm, sft = [yaml.safe_load((Path("/workspace") / f).read_text(encoding="utf-8")) for f in configs]
    warmup, output = Path(warm["output_dir"]), Path(sft["output_dir"])
    if not (warmup.parent == output.parent == V15 / "checkpoints" and warmup != output):
        raise ValueError("Expected separate v15 checkpoints")
    datasets = [str(V15 / name) for name in ("train_sft.jsonl", "plain_general_anchors.jsonl")]
    if Path(sft["audio_stream_base_adapter_path"]) != warmup or not warm["dataset"] == sft["dataset"] == datasets:
        raise ValueError("The v15 stages must share a dataset and warmup")
    Path("/tmp/hf_datasets").mkdir(parents=True, exist_ok=True)
    Path("/tmp/halo_tmp").mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir="/tmp/halo_tmp") as tmp:
        if max_steps > 0:
            warmup, output = Path(tmp) / "warmup", Path(tmp) / "sft"
        if not resume_warmup and warmup.exists():
            raise FileExistsError(f"Refusing to overwrite {warmup}")
        if output.exists():
            raise FileExistsError(f"Refusing to overwrite {output}")
        for config, target in zip(configs, (warmup, output), strict=True):
            if config == V15_WARMUP_CONFIG and resume_warmup:
                continue
            cmd = ["python", "scripts/training/sft.py", config, f"--output_dir={target}"]
            if max_steps > 0:
                cmd.extend([f"--max_steps={max_steps}", f"--save_steps={max_steps}"])
            if config == V15_SFT_CONFIG:
                steps = max_steps if max_steps > 0 else warm["max_steps"]
                adapter = warmup / f"checkpoint-{steps}"
                for filename in ("adapter_config.json", "adapter_model.safetensors", "trainer_state.json"):
                    if not (adapter / filename).is_file():
                        raise FileNotFoundError(f"Incomplete v15 warmup at {adapter}, missing {filename}")
                state = json.loads((adapter / "trainer_state.json").read_text(encoding="utf-8"))
                if state["global_step"] != steps or state["max_steps"] != steps:
                    raise ValueError(f"Expected a completed {steps}-step warmup at {adapter}")
                cmd.append(f"--audio_stream_base_adapter_path={adapter}")
            _run_cmd(cmd)
            if max_steps <= 0:
                data_volume.commit()
    return {"status": "ok", "configs": configs, "ephemeral": max_steps > 0}


@app.function(
    image=halo_image,
    gpu=["H100", "H200"],
    memory=65536,
    volumes={"/mnt/hf": hf_volume, "/mnt/data": data_volume},
    secrets=[hf_secret],
    timeout=14400,
)
def train_v17_sft(
    warmup_dir: str = "/mnt/data/halo_audio_v17_human/checkpoints/gemma4-12b-audio-v17-warmup",
    output_dir: str = "/mnt/data/halo_audio_v17_human/checkpoints/gemma4-12b-audio-v17-sft",
    max_steps: int = -1,
    seed: int = 42,
    skip_warmup: bool = False,
) -> dict[str, Any]:
    """Run v17 Real-Human Stage 0 warmup + Stage 1 LoRA SFT with fixed uncancelled loss + decision weighting."""
    t0 = time.time()
    Path("/tmp/hf_datasets").mkdir(parents=True, exist_ok=True)
    Path("/tmp/halo_tmp").mkdir(parents=True, exist_ok=True)
    if not skip_warmup:
        _run_cmd(
            [
                "python",
                "scripts/training/sft.py",
                V17_WARMUP_CONFIG,
                f"--output_dir={warmup_dir}",
                f"--seed={seed}",
                "--overwrite_output_dir=true",
            ]
        )
        data_volume.commit()
    cmd = [
        "python",
        "scripts/training/sft.py",
        V17_SFT_CONFIG,
        f"--audio_stream_base_adapter_path={warmup_dir}",
        f"--output_dir={output_dir}",
        f"--seed={seed}",
        "--overwrite_output_dir=true",
    ]
    if max_steps > 0:
        cmd.append(f"--max_steps={max_steps}")
    _run_cmd(cmd)
    data_volume.commit()
    return {"status": "ok", "warmup_dir": warmup_dir, "output_dir": output_dir, "seed": seed, "wall_s": round(time.time() - t0, 1)}


@app.function(
    image=halo_image,
    gpu=["H100", "H200"],
    memory=65536,
    volumes={"/mnt/hf": hf_volume, "/mnt/data": data_volume},
    secrets=[hf_secret],
    timeout=14400,
)
def train_v18_sft(
    warmup_dir: str = "/mnt/data/halo_audio_v18_human/checkpoints/gemma4-12b-audio-v18-warmup",
    output_dir: str = "/mnt/data/halo_audio_v18_human/checkpoints/gemma4-12b-audio-v18-sft",
    max_steps: int = -1,
    seed: int = 42,
    skip_warmup: bool = False,
) -> dict[str, Any]:
    """Run v18 Real-Human Stage 0 warmup + Stage 1 LoRA SFT (1.5 ep, wide gain/SNR, paired Smart-Turn)."""
    t0 = time.time()
    Path("/tmp/hf_datasets").mkdir(parents=True, exist_ok=True)
    Path("/tmp/halo_tmp").mkdir(parents=True, exist_ok=True)
    if not skip_warmup:
        _run_cmd(
            [
                "python",
                "scripts/training/sft.py",
                V18_WARMUP_CONFIG,
                f"--output_dir={warmup_dir}",
                f"--seed={seed}",
                "--overwrite_output_dir=true",
            ]
        )
        data_volume.commit()
    cmd = [
        "python",
        "scripts/training/sft.py",
        V18_SFT_CONFIG,
        f"--audio_stream_base_adapter_path={warmup_dir}",
        f"--output_dir={output_dir}",
        f"--seed={seed}",
        "--overwrite_output_dir=true",
    ]
    if max_steps > 0:
        cmd.append(f"--max_steps={max_steps}")
    _run_cmd(cmd)
    data_volume.commit()
    return {"status": "ok", "warmup_dir": warmup_dir, "output_dir": output_dir, "seed": seed, "wall_s": round(time.time() - t0, 1)}


@app.local_entrypoint()
def main(
    action: str = "verify",
    output_dir: str = "",
    base_adapter_path: str = "",
    adapters: str = "",
    split: str = "eval_v1",
    tag: str = "halo_native",
    wait_token: str = ".",
    say_token: str = "<say>",
    max_steps: int = -1,
    report_to: str = "none",
    overwrite_output_dir: bool = False,
    smoke: bool = False,
    resume_warmup: bool = False,
) -> None:
    if action == "verify":
        print(verify_cpu.remote(), flush=True)
    elif action == "probe_tokens":
        print(probe_tokens.remote(), flush=True)
    elif action == "v9":
        print(train_v9_pipeline.remote(smoke=smoke), flush=True)
    elif action == "v10_sft":
        print(train_v10_sft.remote(smoke=smoke), flush=True)
    elif action == "v10_grpo":
        grpo_kw: dict[str, Any] = {"smoke": smoke, "max_steps": max_steps}
        if base_adapter_path:
            grpo_kw["base_adapter_path"] = base_adapter_path
        if output_dir:
            grpo_kw["output_dir"] = output_dir
        print(train_v10_grpo.remote(**grpo_kw), flush=True)
    elif action == "v10b_sft":
        kw_s: dict[str, Any] = {"max_steps": max_steps}
        if output_dir:
            kw_s["output_dir"] = output_dir
        print(train_v10b_sft.remote(**kw_s), flush=True)
    elif action == "v10b_grpo":
        kw_g: dict[str, Any] = {"max_steps": max_steps}
        if output_dir:
            kw_g["output_dir"] = output_dir
        print(train_v10b_grpo.remote(**kw_g), flush=True)
    elif action == "v11_small_sft":
        kw_11: dict[str, Any] = {"max_steps": max_steps}
        if output_dir:
            kw_11["output_dir"] = output_dir
        print(train_v11_small_sft.remote(**kw_11), flush=True)
    elif action == "v11_sft":
        kw_11f: dict[str, Any] = {"max_steps": max_steps}
        if output_dir:
            kw_11f["output_dir"] = output_dir
        print(train_v11_sft.remote(**kw_11f), flush=True)
    elif action == "v11_grpo":
        kw_11g: dict[str, Any] = {"max_steps": max_steps}
        if output_dir:
            kw_11g["output_dir"] = output_dir
        print(train_v11_grpo.remote(**kw_11g), flush=True)
    elif action == "v12_small_sft":
        kw_12s: dict[str, Any] = {"max_steps": max_steps}
        if output_dir:
            kw_12s["output_dir"] = output_dir
        print(train_v12_small_sft.remote(**kw_12s), flush=True)
    elif action == "v12_v2_sft":
        kw_12v2: dict[str, Any] = {"max_steps": max_steps}
        if output_dir:
            kw_12v2["output_dir"] = output_dir
        print(train_v12_v2_sft.remote(**kw_12v2), flush=True)
    elif action == "v13_sft":
        kw_13: dict[str, Any] = {"max_steps": max_steps}
        if output_dir:
            kw_13["output_dir"] = output_dir
        print(train_v13_sft.remote(**kw_13), flush=True)
    elif action == "prepare_v15":
        print(prepare_v15.remote(), flush=True)
    elif action == "v15_sft":
        if output_dir or base_adapter_path or overwrite_output_dir or (resume_warmup and (smoke or max_steps > 0)):
            raise ValueError("v15_sft uses fixed checkpoint paths. Short checks always use a fresh temporary warmup.")
        print(train_v15_sft.remote(max_steps=2 if smoke else max_steps, resume_warmup=resume_warmup), flush=True)
    elif action == "v14_sft":
        kw_14: dict[str, Any] = {"max_steps": max_steps}
        if output_dir:
            kw_14["output_dir"] = output_dir
        print(train_v14_sft.remote(**kw_14), flush=True)
    elif action == "v17_sft":
        kw_17: dict[str, Any] = {"max_steps": max_steps}
        if output_dir:
            kw_17["output_dir"] = output_dir
        print(train_v17_sft.remote(**kw_17), flush=True)
    elif action == "v18_sft":
        kw_18: dict[str, Any] = {"max_steps": max_steps}
        if output_dir:
            kw_18["output_dir"] = output_dir
        print(train_v18_sft.remote(**kw_18), flush=True)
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
        print(
            eval_stream.remote(
                split=split,
                tag=tag,
                adapter_paths=adapter_list,
                wait_token=wait_token,
                say_token=say_token,
            ),
            flush=True,
        )
    elif action == "eval_general":
        adapter_list = [p.strip() for p in adapters.split(",") if p.strip()]
        print(eval_general.remote(tag=tag, adapter_paths=adapter_list), flush=True)
    else:
        raise ValueError(f"Unknown action: {action!r}")
