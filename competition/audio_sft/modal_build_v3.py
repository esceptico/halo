"""Build the halo_audio_v3 dataset on the existing Modal data volume."""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import time
import uuid
from collections import defaultdict
from pathlib import Path

import modal

from competition.audio_sft import build_dataset_v2 as v2
from competition.audio_sft import build_dataset_v3 as dataset
from competition.audio_sft import modal_build_v2 as base
from competition.audio_sft import versioning

app = modal.App("halo-audio-build-v3").include(base.app)


def _verified_rows(root: Path, name: str, sha: str) -> list[dict]:
    path = root / name
    if v2.digest(path.read_bytes()) != sha:
        raise ValueError(f"Input metadata differs from registered checksum: {path}")
    return v2.load_rows(path)


@app.function(image=base.cpu_image, cpu=2, memory=3072, timeout=3600, volumes={str(base.MOUNT): base.volume})
def build_v3(*, smoke: bool, git_sha: str, code_hashes: dict) -> dict:
    started = time.monotonic()
    base.volume.reload()
    stage_id = ".halo_audio_v3_stage_" + uuid.uuid4().hex[:12]
    stage = base.MOUNT / stage_id
    target = base.MOUNT / dataset.VERSION
    source = base.MOUNT / dataset.PARENT
    frozen_root = base.MOUNT / "halo_audio_v1"
    if target.exists():
        raise FileExistsError(f"Refusing to overwrite {target}")
    base.inspect_licenses()
    registry_path = base.REMOTE_CODE / "registry/datasets.jsonl"
    parent = versioning.load_datasets_registry(registry_path)[dataset.PARENT].to_dict()
    checksums = parent["delta"]["checksums"]
    parent_rows = [
        r for name in ("train_meta.jsonl", "eval_v2_meta.jsonl") for r in _verified_rows(source, name, checksums[name])
    ]
    if len(parent_rows) != parent["counts"]["total_clips"]:
        raise ValueError("Parent inventory differs from registered count")
    if (
        versioning.canonical_sha256({r["clip_id"]: r["wav_sha256"] for r in parent_rows})
        != checksums["wav_checksums_sha256"]
    ):
        raise ValueError("Parent audio hash index mismatch")
    frozen_ref = parent["delta"]["frozen_eval"]
    frozen = _verified_rows(frozen_root, "eval_meta.jsonl", frozen_ref["meta_sha256"])
    for row in frozen:
        path = frozen_root / Path(row["wav_path"]).relative_to(frozen_root)
        row["wav_sha256"] = v2.digest(path.read_bytes())
    if (
        versioning.canonical_sha256({r["clip_id"]: r["wav_sha256"] for r in frozen})
        != frozen_ref["wav_checksums_sha256"]
    ):
        raise ValueError("Frozen eval_v1 audio mismatch")
    specs = [
        *dataset.synthetic_replacements("train"),
        *dataset.synthetic_replacements("eval"),
        *dataset.side_negative_specs(),
    ]
    if smoke:
        sample = {(r["split"], r["slice"], r["source"]): r for r in specs}
        specs = list(sample.values())
    (stage / "wavs").mkdir(parents=True)
    retained = []
    if not smoke:
        for row in parent_rows:
            if dataset.is_reusable(row):
                wav = source / "wavs" / (row["clip_id"] + ".wav")
                name = wav.name.replace("_v2_", "_v3_", 1)
                shutil.copyfile(wav, stage / "wavs" / name)
                retained.append(
                    {
                        **row,
                        "clip_id": name.removesuffix(".wav"),
                        "parent_clip_id": row["clip_id"],
                        "system_prompt": dataset.SYSTEM[row["split"]],
                    }
                )
    base.volume.commit()
    groups: dict[str, list[dict]] = defaultdict(list)
    for spec in specs:
        groups[spec["source"]].append(spec)
    batches = [(stage_id, group[i : i + 8]) for group in groups.values() for i in range(0, len(group), 8)]
    built = [row for block in base.SpeechWorker().generate.map(batches, order_outputs=False) for row in block]
    base.volume.reload()
    rows = [{**r, "wav_path": str(target / "wavs" / (r["clip_id"] + ".wav"))} for r in retained + built]
    run = {
        "app_id": os.environ.get("MODAL_APP_ID") or app.app_id,
        "function_call_id": modal.current_function_call_id(),
        "wall_seconds": round(time.monotonic() - started, 1),
        "source_revisions": base.REVISIONS,
        "builder_sha256": code_hashes,
    }
    if smoke:
        for row in rows:
            path = stage / "wavs" / (row["clip_id"] + ".wav")
            if v2.verify_wav(path) != row["n_frames"] or v2.digest(path.read_bytes()) != row["wav_sha256"]:
                raise ValueError(f"Smoke synthesis integrity failed: {path}")
        return {"smoke_clips": len(rows), "stage": stage_id, **run}
    # Checkpoint render metadata before final validation; failures need not discard evidence.
    v2.save_rows(stage / "rendered_inventory.jsonl", rows)
    base.volume.commit()
    with tempfile.TemporaryDirectory() as temp:
        registry = Path(temp) / "datasets.jsonl"
        shutil.copyfile(registry_path, registry)
        manifest = dataset.finalize(stage, rows, frozen, registry, parent, git_sha, run)
    if target.exists():
        raise FileExistsError(f"Refusing to overwrite {target}")
    stage.rename(target)
    base.volume.commit()
    return manifest


@app.local_entrypoint()
def main_v3(smoke: bool = False) -> None:
    root = base.ROOT
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    files = (
        Path(__file__),
        Path(dataset.__file__),
        Path(v2.__file__),
        Path(base.__file__),
        Path(__file__).with_name("stream_compiler.py"),
        Path(__file__).with_name("qa_bank_v3.py"),
    )
    hashes = {p.name: v2.digest(p.read_bytes()) for p in files}
    manifest = build_v3.remote(smoke=smoke, git_sha=sha, code_hashes=hashes)
    print(v2.json.dumps(manifest, sort_keys=True))  # noqa: T201
