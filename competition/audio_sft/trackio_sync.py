"""Sync Halo audio SFT dataset/model registries and run metrics to a PRIVATE Trackio HF Space.

Run via `uvx` or an isolated temp venv (e.g. `.arden-tmp/trackio-venv`) so `pyproject.toml` and
`uv.lock` stay untouched:

    PYTHONPATH=. .arden-tmp/trackio-venv/bin/python competition/audio_sft/trackio_sync.py

Reads:
- `competition/audio_sft/registry/datasets.jsonl`
- `competition/audio_sft/registry/models.jsonl`
- Optional per-run training curves (`metrics.jsonl` or `train_*_result.json` with `history`)
- Optional per-run eval summary JSONs

Enforces `private=True` on the Hugging Face Space and verifies `space_info.private is True`.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from competition.audio_sft.versioning import (
    DATASETS_REGISTRY_PATH,
    MODELS_REGISTRY_PATH,
    DatasetManifest,
    ModelRunMeta,
    load_datasets_registry,
    load_models_registry,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PROJECT = "halo-interaction-audio-sft"
DEFAULT_SPACE_NAME = "halo-interaction-trackio"

# Mapping from eval summary keys -> Trackio metric names
EVAL_METRIC_MAP: dict[str, str] = {
    "overall_clip_pass_rate": "eval/overall_pass",
    "general_qa_joint_acc": "eval/general_qa_acc",
    "delegate_acc": "eval/delegate_acc",
    "delegate_bg_weave_acc": "eval/bg_weave_acc",
    "unnecessary_delegate_rate": "eval/unnecessary_delegate_rate",
    "cuespeak_joint_acc": "eval/cuespeak_acc",
    "timespeak_joint_acc": "eval/timespeak_acc",
    "hard_neg_false_trigger_rate": "eval/hard_neg_fpr",
    "fdb_v15_false_trigger_rate": "eval/fdb_v15_fpr",
    "trigger_f1": "eval/trigger_f1",
    "trigger_precision": "eval/trigger_precision",
    "trigger_recall": "eval/trigger_recall",
    "trigger_latency_mean_ms": "eval/latency_mean_ms",
    "trigger_within_600ms_rate": "eval/latency_le_600ms",
    "format_valid_tick_rate": "eval/format_valid_rate",
    "wall_s": "eval/wall_time_s",
}


def load_hf_token(env_path: Path = REPO_ROOT / ".env") -> str:
    """Resolve HF_WRITE_TOKEN or HF_TOKEN from environment or `.env` without printing it."""
    for env_key in ("HF_WRITE_TOKEN", "HF_TOKEN"):
        token = os.environ.get(env_key, "").strip()
        if token:
            os.environ["HF_TOKEN"] = token
            return token
    if env_path.exists():
        found: dict[str, str] = {}
        for line in env_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            if k in ("HF_WRITE_TOKEN", "HF_TOKEN"):
                val = v.strip().strip('"').strip("'")
                if val:
                    found[k] = val
        for env_key in ("HF_WRITE_TOKEN", "HF_TOKEN"):
            if found.get(env_key):
                os.environ["HF_TOKEN"] = found[env_key]
                return found[env_key]
    raise RuntimeError("HF_WRITE_TOKEN / HF_TOKEN not found in environment or .env")


def check_hf_write_permissions(api: Any, namespace: str) -> None:
    """Fail fast with a clear message if the HF token lacks repo write permissions."""
    info = api.whoami()
    auth = (info.get("auth") or {}).get("accessToken") or {}
    role = auth.get("role")
    if role == "write":
        return
    if role == "fineGrained":
        fg = auth.get("fineGrained") or {}
        perms: set[str] = set(fg.get("global") or [])
        for scoped in fg.get("scoped") or []:
            entity = scoped.get("entity") or {}
            if entity.get("name") == namespace:
                perms.update(scoped.get("permissions") or [])
        if any("repo.write" in p for p in perms):
            return
        raise PermissionError(
            f"HF token '{auth.get('displayName', 'unknown')}' (role={role}) lacks 'repo.write' "
            f"for namespace '{namespace}' (current permissions: {sorted(perms)}). "
            "Add 'Write access to contents/settings of all repos under your personal namespace' "
            "or set HF_WRITE_TOKEN in .env, then re-run trackio_sync.py."
        )


def resolve_space_id(space_id: str | None, hf_token: str) -> str:
    """Resolve full `<username>/<space_name>` using Hugging Face Hub whoami."""
    from huggingface_hub import HfApi

    if space_id and "/" in space_id:
        return space_id
    api = HfApi(token=hf_token)
    username = api.whoami()["name"]
    repo_name = space_id or DEFAULT_SPACE_NAME
    return f"{username}/{repo_name}"


def load_training_curve(path: Path | None) -> list[dict[str, Any]]:
    """Load training curve steps from `metrics.jsonl` or a `train_*_result.json` file."""
    if path is None:
        return []
    resolved = path if path.is_absolute() else (REPO_ROOT / path)
    if not resolved.exists():
        return []

    if resolved.suffix == ".jsonl":
        rows = [
            json.loads(line)
            for line in resolved.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    else:
        payload = json.loads(resolved.read_text(encoding="utf-8"))
        if isinstance(payload, dict) and isinstance(payload.get("history"), list):
            rows = payload["history"]
        elif isinstance(payload, list):
            rows = payload
        else:
            rows = []

    curve: list[dict[str, Any]] = []
    for idx, row in enumerate(rows, start=1):
        if not isinstance(row, dict):
            continue
        step = int(row.get("step", idx))
        metrics: dict[str, float] = {}
        for src_keys, dst_key in (
            (("loss", "train/loss"), "train/loss"),
            (("wait_loss", "train/wait_loss"), "train/wait_loss"),
            (("action_loss", "act_loss", "train/act_loss"), "train/act_loss"),
            (("grad_norm", "train/grad_norm"), "train/grad_norm"),
            (("lr", "learning_rate", "train/lr"), "train/lr"),
        ):
            for sk in src_keys:
                val = row.get(sk)
                if isinstance(val, (int, float)) and val == val:  # numeric & non-NaN
                    metrics[dst_key] = float(val)
                    break
        if metrics:
            curve.append({"step": step, "metrics": metrics})
    return curve


def extract_eval_metrics(raw_eval: dict[str, Any]) -> dict[str, float]:
    """Map raw eval summary fields to canonical Trackio `eval/*` metrics."""
    if any(split in raw_eval for split in ("eval_v1", "eval_v2", "eval_v3", "semantic_eval_v3")):
        out = extract_eval_metrics(raw_eval.get("eval_v1", {}))
        for split in ("eval_v2", "eval_v3", "semantic_eval_v3"):
            suite = raw_eval.get(split, {})
            groups = {"": suite.get("summary", {})}
            for name in ("by_slice", "by_subtype"):
                groups.update({f"{name}/{key}/": values for key, values in suite.get(name, {}).items()})
            for prefix, group in groups.items():
                for key, val in group.items():
                    if not isinstance(val, bool) and isinstance(val, (int, float)) and val == val:
                        out[f"{split}/{prefix}{key}"] = float(val)
        return out

    summary = raw_eval.get("summary") if isinstance(raw_eval.get("summary"), dict) else raw_eval
    out: dict[str, float] = {}
    for src_key, dst_key in EVAL_METRIC_MAP.items():
        val = summary.get(src_key)
        if isinstance(val, (int, float)) and val == val:
            out[dst_key] = float(val)
    return out


def build_run_config(model: ModelRunMeta, dataset: DatasetManifest | None) -> dict[str, Any]:
    """Build flat Trackio run config combining model hyperparams and dataset lineage."""
    hp = model.hyperparams or {}
    ds_counts = (dataset.counts if dataset else {}) or {}
    ds_delta = (dataset.delta if dataset else {}) or {}

    return {
        "model_version": model.model_version,
        "parent_model": model.parent_model or "none",
        "base_model": model.base_model,
        "git_sha": model.git_sha,
        "dataset_version": model.dataset_version,
        "dataset_parent": model.dataset_parent or (dataset.parent if dataset else None) or "none",
        "dataset_delta": ds_delta.get("summary", ""),
        "wait_weight": hp.get("wait_weight"),
        "lora_r": hp.get("lora_r"),
        "lr": hp.get("lr"),
        "num_train_clips": hp.get("num_train_clips", ds_counts.get("train_clips")),
        "tts_engines": ", ".join(ds_counts.get("tts_engines") or []),
        "real_speech_sources": ", ".join(ds_counts.get("real_speech_sources") or []),
        "modal_run_id": model.modal_run_id or "",
        "created_at": model.created_at,
    }


def sync_registry_to_trackio(
    *,
    project: str = DEFAULT_PROJECT,
    space_id: str | None = None,
    datasets_path: Path = DATASETS_REGISTRY_PATH,
    models_path: Path = MODELS_REGISTRY_PATH,
    only_models: list[str] | None = None,
    rebuild_local: bool = True,
    local_only: bool = False,
) -> dict[str, Any]:
    """Log all registered model runs (plus training curves & eval metrics) to Trackio and sync privately."""
    import trackio

    datasets = load_datasets_registry(datasets_path)
    models = load_models_registry(models_path)
    if only_models:
        missing = [m for m in only_models if m not in models]
        if missing:
            raise KeyError(f"Requested models not found in {models_path}: {missing}")
        selected = [models[m] for m in only_models]
    else:
        selected = list(models.values())

    if rebuild_local:
        try:
            trackio.delete_project(project, force=True)
        except Exception:
            pass

    logged_summary: list[dict[str, Any]] = []
    for model in selected:
        ds = datasets.get(model.dataset_version)
        config = build_run_config(model, ds)
        eval_metrics = extract_eval_metrics(model.eval_metrics)
        if not eval_metrics and model.eval_summary_path:
            p = Path(model.eval_summary_path)
            resolved = p if p.is_absolute() else (REPO_ROOT / p)
            if resolved.exists():
                eval_metrics = extract_eval_metrics(json.loads(resolved.read_text(encoding="utf-8")))

        curve = load_training_curve(Path(model.train_result_path) if model.train_result_path else None)

        run = trackio.init(
            project=project,
            name=model.model_version,
            group=model.dataset_version,
            config=config,
            resume="never",
            embed=False,
            auto_log_gpu=False,
            auto_log_cpu=False,
        )
        try:
            last_step = 0
            for pt in curve:
                last_step = pt["step"]
                trackio.log(pt["metrics"], step=last_step)
            if eval_metrics:
                trackio.log(eval_metrics, step=last_step)
        finally:
            trackio.finish()

        logged_summary.append(
            {
                "model_version": model.model_version,
                "dataset_version": model.dataset_version,
                "train_steps_logged": len(curve),
                "eval_metrics_logged": sorted(eval_metrics.keys()),
                "eval_overall_pass": eval_metrics.get("eval/overall_pass"),
            }
        )

    result: dict[str, Any] = {
        "project": project,
        "runs": logged_summary,
        "space_id": None,
        "space_url": None,
        "private": None,
    }

    if not local_only:
        from huggingface_hub import HfApi

        hf_token = load_hf_token()
        full_space_id = resolve_space_id(space_id, hf_token)
        backing_dataset_id = f"{full_space_id}-dataset"

        api = HfApi(token=hf_token)
        namespace = full_space_id.split("/", 1)[0]
        check_hf_write_permissions(api, namespace)
        # Pre-create the backing dataset strictly as private=True (avoids HF Bucket 403 on standard tokens)
        api.create_repo(
            repo_id=backing_dataset_id,
            repo_type="dataset",
            private=True,
            exist_ok=True,
        )

        # Explicitly sync with private=True and sdk="gradio" (static Spaces cannot be private)
        synced_space_id = trackio.sync(
            project=project,
            space_id=full_space_id,
            dataset_id=backing_dataset_id,
            private=True,
            force=True,
            sdk="gradio",
        )

        # Verify BOTH the Space and its backing Dataset exist and are strictly private
        space_info = api.space_info(synced_space_id)
        ds_info = api.dataset_info(backing_dataset_id)
        if not bool(space_info.private):
            raise RuntimeError(
                f"SAFETY VIOLATION: Space '{synced_space_id}' is NOT private (private={space_info.private})!"
            )
        if not bool(ds_info.private):
            raise RuntimeError(
                f"SAFETY VIOLATION: Backing dataset '{backing_dataset_id}' is NOT private (private={ds_info.private})!"
            )

        result["space_id"] = synced_space_id
        result["space_url"] = f"https://huggingface.co/spaces/{synced_space_id}"
        result["private"] = bool(space_info.private)
        result["dataset_id"] = backing_dataset_id
        result["dataset_private"] = bool(ds_info.private)

    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Sync Halo audio SFT registries and run metrics to a PRIVATE Trackio HF Space."
    )
    parser.add_argument("--project", default=DEFAULT_PROJECT)
    parser.add_argument("--space-id", default=DEFAULT_SPACE_NAME)
    parser.add_argument("--datasets-registry", type=Path, default=DATASETS_REGISTRY_PATH)
    parser.add_argument("--models-registry", type=Path, default=MODELS_REGISTRY_PATH)
    parser.add_argument("--models", nargs="*", default=None, help="Optional subset of model_versions to sync.")
    parser.add_argument("--no-rebuild-local", action="store_true")
    parser.add_argument("--local-only", action="store_true", help="Log locally without syncing to HF Space.")
    args = parser.parse_args(argv)

    res = sync_registry_to_trackio(
        project=args.project,
        space_id=args.space_id,
        datasets_path=args.datasets_registry,
        models_path=args.models_registry,
        only_models=args.models,
        rebuild_local=not args.no_rebuild_local,
        local_only=args.local_only,
    )
    print(json.dumps(res, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
