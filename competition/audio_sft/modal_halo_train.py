"""Run native Halo CPU verification, SFT, and tick-boundary DPO on Modal with stock halo:hopper-1.3.0."""

# ruff: noqa: PLC0415, T201
from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path
from typing import Any

import modal

from competition.audio_sft.modal_stream_v3 import data_volume, halo_image, hf_volume
from competition.audio_sft.modal_stream_v6 import SPACE_ID, _secrets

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


@app.local_entrypoint()
def main(
    action: str = "verify",
    output_dir: str = "",
    base_adapter_path: str = "",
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
    else:
        raise ValueError(f"Unknown action: {action!r}")
