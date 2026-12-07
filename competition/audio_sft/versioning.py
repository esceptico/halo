"""Immutable dataset & model versioning with parent/delta lineage and permissive-license gating.

Maintains compact, append-only JSONL registries under `competition/audio_sft/registry/`:
- `datasets.jsonl`: immutable dataset manifests with `parent`, structured `delta`, and license audit
- `models.jsonl`: immutable model run metadata linked to `dataset_version`, `parent_model`, and eval metrics

Uses only the Python standard library so it works inside stock `halo:hopper-1.3.0` without touching
`pyproject.toml` or `uv.lock`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REGISTRY_DIR = Path(__file__).resolve().parent / "registry"
DATASETS_REGISTRY_PATH = REGISTRY_DIR / "datasets.jsonl"
MODELS_REGISTRY_PATH = REGISTRY_DIR / "models.jsonl"

ALLOWED_LICENSES: frozenset[str] = frozenset(
    {
        "Apache-2.0",
        "MIT",
        "CC-BY-4.0",
        "CC-BY-3.0",
        "CC0-1.0",
        "BSD-3-Clause",
    }
)

# Case-insensitive patterns that are always rejected regardless of claimed SPDX tag.
FORBIDDEN_SOURCE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bkokoro\b", re.IGNORECASE),
    re.compile(r"\bfisher\b", re.IGNORECASE),
    re.compile(r"\bcandor\b", re.IGNORECASE),
    re.compile(r"\bldc\b", re.IGNORECASE),
    re.compile(r"non[-_\s]?commercial", re.IGNORECASE),
    re.compile(r"\bproprietary\b", re.IGNORECASE),
    re.compile(r"all[-_\s]?rights[-_\s]?reserved", re.IGNORECASE),
)

FORBIDDEN_LICENSE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(^|[-_\s])nc([-_\s]|$)", re.IGNORECASE),
    re.compile(r"non[-_\s]?commercial", re.IGNORECASE),
    re.compile(r"\bproprietary\b", re.IGNORECASE),
    re.compile(r"\bkokoro\b", re.IGNORECASE),
    re.compile(r"\bfisher\b", re.IGNORECASE),
    re.compile(r"\bcandor\b", re.IGNORECASE),
    re.compile(r"\bldc\b", re.IGNORECASE),
    re.compile(r"\bunknown\b", re.IGNORECASE),
    re.compile(r"\bcustom\b", re.IGNORECASE),
    re.compile(r"all[-_\s]?rights[-_\s]?reserved", re.IGNORECASE),
)


class VersioningError(ValueError):
    """Base error for dataset/model versioning invariants."""


class LicenseValidationError(VersioningError):
    """Raised when a dataset includes a non-permissive or forbidden source/license."""


class DuplicateVersionError(VersioningError):
    """Raised when attempting to overwrite an existing immutable version."""


class ParentNotFoundError(VersioningError):
    """Raised when a declared parent version does not exist in the registry."""


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def current_git_sha(repo_root: Path | None = None) -> str:
    cwd = repo_root or Path(__file__).resolve().parents[2]
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short=12", "HEAD"],
            cwd=str(cwd),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


def canonical_sha256(payload: Any) -> str:
    """Compute deterministic SHA-256 hex digest of a JSON-serializable object."""
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def file_sha256(paths: list[Path]) -> str:
    """Compute combined SHA-256 hex digest over a sorted list of files."""
    h = hashlib.sha256()
    for p in sorted(paths, key=lambda x: str(x)):
        h.update(str(p.name).encode("utf-8"))
        h.update(b"\0")
        with p.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        h.update(b"\0")
    return h.hexdigest()


@dataclass(frozen=True)
class LicenseAuditResult:
    ok: bool
    violations: list[str] = field(default_factory=list)
    checked: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {"ok": self.ok, "violations": list(self.violations), "checked": self.checked}


def normalize_licenses(licenses: list[dict[str, Any]] | dict[str, str]) -> list[dict[str, str]]:
    """Normalize license specs into a list of `{source, license, kind}` dicts."""
    if isinstance(licenses, dict):
        return [
            {"source": str(src), "license": str(lic), "kind": "source"}
            for src, lic in sorted(licenses.items())
        ]
    normalized: list[dict[str, str]] = []
    for item in licenses:
        entry: dict[str, str] = {
            "source": str(item.get("source", "")).strip(),
            "license": str(item.get("license", "")).strip(),
            "kind": str(item.get("kind", "source")).strip() or "source",
        }
        if item.get("notes"):
            entry["notes"] = str(item["notes"]).strip()
        normalized.append(entry)
    return normalized


def validate_licenses(licenses: list[dict[str, Any]] | dict[str, str]) -> LicenseAuditResult:
    """Validate that every dataset source uses an explicitly allowed permissive license.

    Allowed SPDX licenses:
        Apache-2.0, MIT, CC-BY-4.0, CC-BY-3.0, CC0-1.0, BSD-3-Clause

    Rejects Kokoro, Fisher, CANDOR, LDC, NC (non-commercial), proprietary, or unknown licenses.
    """
    entries = normalize_licenses(licenses)
    violations: list[str] = []

    if not entries:
        violations.append("No license entries declared; at least one source license is required.")
        return LicenseAuditResult(ok=False, violations=violations, checked=0)

    for entry in entries:
        source = entry["source"]
        lic = entry["license"]
        if not source:
            violations.append(f"Missing source name for license entry: {entry}")
            continue
        for pat in FORBIDDEN_SOURCE_PATTERNS:
            if pat.search(source):
                violations.append(
                    f"Forbidden source '{source}' matched restricted pattern '{pat.pattern}'."
                )
        for pat in FORBIDDEN_LICENSE_PATTERNS:
            if pat.search(lic):
                violations.append(
                    f"Forbidden license '{lic}' on source '{source}' matched '{pat.pattern}'."
                )
        if lic not in ALLOWED_LICENSES:
            violations.append(
                f"License '{lic}' on source '{source}' is not in allowed permissive set "
                f"{sorted(ALLOWED_LICENSES)}."
            )

    # Deduplicate preserving order
    deduped = list(dict.fromkeys(violations))
    return LicenseAuditResult(ok=len(deduped) == 0, violations=deduped, checked=len(entries))


def assert_permissive_licenses(licenses: list[dict[str, Any]] | dict[str, str]) -> LicenseAuditResult:
    result = validate_licenses(licenses)
    if not result.ok:
        raise LicenseValidationError("License validation failed:\n- " + "\n- ".join(result.violations))
    return result


def _extract_slice_map(counts: dict[str, Any]) -> dict[str, int]:
    """Flatten train_by_slice / eval_by_slice (or by_slice) into `{split/slice: count}`."""
    out: dict[str, int] = {}
    if isinstance(counts.get("train_by_slice"), dict):
        for k, v in counts["train_by_slice"].items():
            out[f"train/{k}"] = int(v)
    if isinstance(counts.get("eval_by_slice"), dict):
        for k, v in counts["eval_by_slice"].items():
            out[f"eval/{k}"] = int(v)
    if not out and isinstance(counts.get("by_slice"), dict):
        for k, v in counts["by_slice"].items():
            out[str(k)] = int(v)
    return out


def _extract_total_clips(counts: dict[str, Any]) -> int:
    if "total_clips" in counts and counts["total_clips"] is not None:
        return int(counts["total_clips"])
    train_n = int(counts.get("train_clips", 0))
    eval_n = int(counts.get("eval_clips", 0))
    if train_n or eval_n:
        return train_n + eval_n
    return sum(_extract_slice_map(counts).values())


def _extract_sources(manifest_dict: dict[str, Any]) -> set[str]:
    sources: set[str] = set()
    for entry in normalize_licenses(manifest_dict.get("licenses", [])):
        if entry["source"]:
            sources.add(entry["source"])
    counts = manifest_dict.get("counts") or {}
    for src in counts.get("real_speech_sources") or []:
        sources.add(str(src))
    return sources


def _extract_tts_engines(manifest_dict: dict[str, Any]) -> set[str]:
    engines: set[str] = set()
    counts = manifest_dict.get("counts") or {}
    for eng in counts.get("tts_engines") or []:
        engines.add(str(eng))
    for entry in normalize_licenses(manifest_dict.get("licenses", [])):
        if entry.get("kind") == "tts" and entry["source"]:
            engines.add(entry["source"])
    return engines


def compute_dataset_delta(
    current: dict[str, Any],
    parent: dict[str, Any] | None,
    *,
    summary: str | None = None,
) -> dict[str, Any]:
    """Compute a structured diff (`delta`) between `current` dataset manifest and its `parent`."""
    cur_counts = current.get("counts") or {}
    cur_slices = _extract_slice_map(cur_counts)
    cur_sources = _extract_sources(current)
    cur_tts = _extract_tts_engines(current)

    if parent is None:
        total = _extract_total_clips(cur_counts)
        auto_summary = summary or (
            f"Initial dataset ({total} clips, {len(cur_sources)} sources, "
            f"{len(cur_tts)} TTS engines)."
        )
        return {
            "added_clips": total,
            "removed_clips": 0,
            "by_slice_delta": dict(sorted(cur_slices.items())),
            "sources_added": sorted(cur_sources),
            "sources_removed": [],
            "tts_changes": {
                "added": sorted(cur_tts),
                "removed": [],
            },
            "summary": auto_summary,
        }

    par_counts = parent.get("counts") or {}
    par_slices = _extract_slice_map(par_counts)
    par_sources = _extract_sources(parent)
    par_tts = _extract_tts_engines(parent)

    all_slice_keys = sorted(set(cur_slices) | set(par_slices))
    by_slice_delta: dict[str, int] = {}
    added_clips = 0
    removed_clips = 0

    if all_slice_keys:
        for key in all_slice_keys:
            diff = cur_slices.get(key, 0) - par_slices.get(key, 0)
            if diff != 0:
                by_slice_delta[key] = diff
            if diff > 0:
                added_clips += diff
            elif diff < 0:
                removed_clips += -diff
    else:
        diff = _extract_total_clips(cur_counts) - _extract_total_clips(par_counts)
        if diff > 0:
            added_clips = diff
        elif diff < 0:
            removed_clips = -diff

    sources_added = sorted(cur_sources - par_sources)
    sources_removed = sorted(par_sources - cur_sources)
    tts_added = sorted(cur_tts - par_tts)
    tts_removed = sorted(par_tts - cur_tts)

    if summary:
        final_summary = summary
    else:
        parts = [f"+{added_clips}/-{removed_clips} clips vs {parent.get('version', 'parent')}"]
        if sources_added:
            parts.append(f"added sources: {', '.join(sources_added)}")
        if sources_removed:
            parts.append(f"removed sources: {', '.join(sources_removed)}")
        if tts_added or tts_removed:
            parts.append(f"TTS +{tts_added or 'none'} / -{tts_removed or 'none'}")
        final_summary = "; ".join(parts)

    return {
        "added_clips": added_clips,
        "removed_clips": removed_clips,
        "by_slice_delta": by_slice_delta,
        "sources_added": sources_added,
        "sources_removed": sources_removed,
        "tts_changes": {
            "added": tts_added,
            "removed": tts_removed,
        },
        "summary": final_summary,
    }


@dataclass
class DatasetManifest:
    version: str
    parent: str | None
    delta: dict[str, Any]
    created_at: str
    git_sha: str
    licenses: list[dict[str, str]]
    counts: dict[str, Any]
    eval_disjoint_ok: bool
    sha256: str
    license_audit: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DatasetManifest:
        return cls(
            version=str(data["version"]),
            parent=data.get("parent"),
            delta=dict(data.get("delta") or {}),
            created_at=str(data["created_at"]),
            git_sha=str(data["git_sha"]),
            licenses=normalize_licenses(data.get("licenses") or []),
            counts=dict(data.get("counts") or {}),
            eval_disjoint_ok=bool(data["eval_disjoint_ok"]),
            sha256=str(data["sha256"]),
            license_audit=dict(data.get("license_audit") or {}),
        )


@dataclass
class ModelRunMeta:
    model_version: str
    parent_model: str | None
    base_model: str
    dataset_version: str
    dataset_parent: str | None
    git_sha: str
    hyperparams: dict[str, Any]
    modal_run_id: str | None
    eval_metrics: dict[str, Any]
    created_at: str
    checkpoint_path: str | None = None
    eval_summary_path: str | None = None
    train_result_path: str | None = None
    notes: str | None = None
    delta: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        if result["delta"] is None:
            del result["delta"]
        return result

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ModelRunMeta:
        return cls(
            model_version=str(data["model_version"]),
            parent_model=data.get("parent_model"),
            base_model=str(data["base_model"]),
            dataset_version=str(data["dataset_version"]),
            dataset_parent=data.get("dataset_parent"),
            git_sha=str(data["git_sha"]),
            hyperparams=dict(data.get("hyperparams") or {}),
            modal_run_id=data.get("modal_run_id"),
            eval_metrics=dict(data.get("eval_metrics") or {}),
            created_at=str(data["created_at"]),
            checkpoint_path=data.get("checkpoint_path"),
            eval_summary_path=data.get("eval_summary_path"),
            train_result_path=data.get("train_result_path"),
            notes=data.get("notes"),
            delta=dict(data["delta"]) if data.get("delta") is not None else None,
        )


def read_jsonl_registry(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            rows.append(json.loads(stripped))
        except json.JSONDecodeError as exc:
            raise VersioningError(f"Malformed JSONL at {path}:{lineno}: {exc}") from exc
    return rows


def append_jsonl_record(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, sort_keys=True, ensure_ascii=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def load_datasets_registry(path: Path = DATASETS_REGISTRY_PATH) -> dict[str, DatasetManifest]:
    return {row["version"]: DatasetManifest.from_dict(row) for row in read_jsonl_registry(path)}


def load_models_registry(path: Path = MODELS_REGISTRY_PATH) -> dict[str, ModelRunMeta]:
    return {row["model_version"]: ModelRunMeta.from_dict(row) for row in read_jsonl_registry(path)}


def register_dataset(
    *,
    version: str,
    parent: str | None,
    licenses: list[dict[str, Any]] | dict[str, str],
    counts: dict[str, Any],
    eval_disjoint_ok: bool,
    git_sha: str | None = None,
    created_at: str | None = None,
    sha256: str | None = None,
    delta_summary: str | None = None,
    delta_override: dict[str, Any] | None = None,
    registry_path: Path = DATASETS_REGISTRY_PATH,
    manifest_out_path: Path | None = None,
    allow_legacy_violations: bool = False,
) -> DatasetManifest:
    """Validate and append an immutable dataset manifest to `datasets.jsonl`."""
    if not version or not version.strip():
        raise VersioningError("Dataset version must be non-empty.")

    existing = load_datasets_registry(registry_path)
    if version in existing:
        raise DuplicateVersionError(f"Dataset version '{version}' already exists in {registry_path}.")

    parent_dict: dict[str, Any] | None = None
    if parent is not None:
        if parent not in existing:
            raise ParentNotFoundError(
                f"Parent dataset '{parent}' not found in {registry_path}. "
                f"Known versions: {sorted(existing)}."
            )
        parent_dict = existing[parent].to_dict()

    norm_licenses = normalize_licenses(licenses)
    audit = validate_licenses(norm_licenses)
    if not audit.ok and not allow_legacy_violations:
        raise LicenseValidationError(
            f"Dataset '{version}' failed permissive-license gate:\n- "
            + "\n- ".join(audit.violations)
        )

    draft = {
        "version": version,
        "parent": parent,
        "licenses": norm_licenses,
        "counts": counts,
        "eval_disjoint_ok": bool(eval_disjoint_ok),
    }
    delta = (
        dict(delta_override)
        if delta_override is not None
        else compute_dataset_delta(draft, parent_dict, summary=delta_summary)
    )

    resolved_git_sha = git_sha or current_git_sha()
    resolved_created_at = created_at or utc_now_iso()
    resolved_sha256 = sha256 or canonical_sha256(
        {
            "version": version,
            "parent": parent,
            "counts": counts,
            "licenses": norm_licenses,
            "eval_disjoint_ok": bool(eval_disjoint_ok),
            "git_sha": resolved_git_sha,
        }
    )

    manifest = DatasetManifest(
        version=version,
        parent=parent,
        delta=delta,
        created_at=resolved_created_at,
        git_sha=resolved_git_sha,
        licenses=norm_licenses,
        counts=counts,
        eval_disjoint_ok=bool(eval_disjoint_ok),
        sha256=resolved_sha256,
        license_audit=audit.to_dict(),
    )

    append_jsonl_record(registry_path, manifest.to_dict())
    if manifest_out_path is not None:
        manifest_out_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_out_path.write_text(
            json.dumps(manifest.to_dict(), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    return manifest


def register_model(
    *,
    model_version: str,
    parent_model: str | None,
    base_model: str,
    dataset_version: str,
    hyperparams: dict[str, Any],
    eval_metrics: dict[str, Any],
    modal_run_id: str | None = None,
    dataset_parent: str | None = None,
    git_sha: str | None = None,
    created_at: str | None = None,
    checkpoint_path: str | None = None,
    eval_summary_path: str | None = None,
    train_result_path: str | None = None,
    notes: str | None = None,
    delta: dict[str, Any] | None = None,
    registry_path: Path = MODELS_REGISTRY_PATH,
    datasets_registry_path: Path = DATASETS_REGISTRY_PATH,
    run_meta_out_path: Path | None = None,
) -> ModelRunMeta:
    """Validate and append an immutable model run record to `models.jsonl`."""
    if not model_version or not model_version.strip():
        raise VersioningError("model_version must be non-empty.")

    existing_models = load_models_registry(registry_path)
    if model_version in existing_models:
        raise DuplicateVersionError(
            f"Model version '{model_version}' already exists in {registry_path}."
        )

    if parent_model is not None and parent_model not in existing_models:
        raise ParentNotFoundError(
            f"Parent model '{parent_model}' not found in {registry_path}. "
            f"Known models: {sorted(existing_models)}."
        )

    datasets = load_datasets_registry(datasets_registry_path)
    if datasets and dataset_version not in datasets:
        raise ParentNotFoundError(
            f"Dataset version '{dataset_version}' not found in {datasets_registry_path}. "
            f"Known datasets: {sorted(datasets)}."
        )
    resolved_dataset_parent = (
        dataset_parent
        if dataset_parent is not None
        else (datasets[dataset_version].parent if dataset_version in datasets else None)
    )

    meta = ModelRunMeta(
        model_version=model_version,
        parent_model=parent_model,
        base_model=base_model,
        dataset_version=dataset_version,
        dataset_parent=resolved_dataset_parent,
        git_sha=git_sha or current_git_sha(),
        hyperparams=dict(hyperparams),
        modal_run_id=modal_run_id,
        eval_metrics=dict(eval_metrics),
        created_at=created_at or utc_now_iso(),
        checkpoint_path=checkpoint_path,
        eval_summary_path=eval_summary_path,
        train_result_path=train_result_path,
        notes=notes,
        delta=dict(delta) if delta is not None else None,
    )

    append_jsonl_record(registry_path, meta.to_dict())
    if run_meta_out_path is not None:
        run_meta_out_path.parent.mkdir(parents=True, exist_ok=True)
        run_meta_out_path.write_text(
            json.dumps(meta.to_dict(), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    return meta


def _build_cli() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Immutable dataset & model versioning helper for Halo audio SFT."
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_show = sub.add_parser("show", help="Print registered datasets and/or models.")
    p_show.add_argument("--datasets", action="store_true")
    p_show.add_argument("--models", action="store_true")
    p_show.add_argument("--registry-dir", type=Path, default=REGISTRY_DIR)

    p_val = sub.add_parser("validate-licenses", help="Run permissive-license gate on a manifest JSON.")
    p_val.add_argument("manifest_json", type=Path)

    p_diff = sub.add_parser("diff", help="Compute structured delta between two dataset versions.")
    p_diff.add_argument("parent_version")
    p_diff.add_argument("child_version")
    p_diff.add_argument("--registry-dir", type=Path, default=REGISTRY_DIR)

    p_reg_ds = sub.add_parser("register-dataset", help="Register a dataset from a manifest JSON file.")
    p_reg_ds.add_argument("manifest_json", type=Path)
    p_reg_ds.add_argument("--registry-dir", type=Path, default=REGISTRY_DIR)
    p_reg_ds.add_argument("--write-manifest", type=Path, default=None)
    p_reg_ds.add_argument("--allow-legacy-violations", action="store_true")

    p_reg_m = sub.add_parser("register-model", help="Register a model run from a run_meta JSON file.")
    p_reg_m.add_argument("run_meta_json", type=Path)
    p_reg_m.add_argument("--registry-dir", type=Path, default=REGISTRY_DIR)
    p_reg_m.add_argument("--write-meta", type=Path, default=None)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_cli().parse_args(argv)

    if args.cmd == "show":
        show_all = not args.datasets and not args.models
        out: dict[str, Any] = {}
        if show_all or args.datasets:
            out["datasets"] = [
                m.to_dict() for m in load_datasets_registry(args.registry_dir / "datasets.jsonl").values()
            ]
        if show_all or args.models:
            out["models"] = [
                m.to_dict() for m in load_models_registry(args.registry_dir / "models.jsonl").values()
            ]
        print(json.dumps(out, indent=2, sort_keys=True))
        return 0

    if args.cmd == "validate-licenses":
        data = json.loads(args.manifest_json.read_text(encoding="utf-8"))
        res = validate_licenses(data.get("licenses", data))
        print(json.dumps(res.to_dict(), indent=2))
        return 0 if res.ok else 1

    if args.cmd == "diff":
        ds = load_datasets_registry(args.registry_dir / "datasets.jsonl")
        if args.parent_version not in ds or args.child_version not in ds:
            raise ParentNotFoundError(
                f"Both versions must exist in registry. Known: {sorted(ds)}"
            )
        delta = compute_dataset_delta(
            ds[args.child_version].to_dict(), ds[args.parent_version].to_dict()
        )
        print(json.dumps(delta, indent=2, sort_keys=True))
        return 0

    if args.cmd == "register-dataset":
        data = json.loads(args.manifest_json.read_text(encoding="utf-8"))
        manifest = register_dataset(
            version=data["version"],
            parent=data.get("parent"),
            licenses=data["licenses"],
            counts=data["counts"],
            eval_disjoint_ok=bool(data["eval_disjoint_ok"]),
            git_sha=data.get("git_sha"),
            created_at=data.get("created_at"),
            sha256=data.get("sha256"),
            delta_summary=(data.get("delta") or {}).get("summary"),
            registry_path=args.registry_dir / "datasets.jsonl",
            manifest_out_path=args.write_manifest,
            allow_legacy_violations=args.allow_legacy_violations,
        )
        print(json.dumps(manifest.to_dict(), indent=2, sort_keys=True))
        return 0

    if args.cmd == "register-model":
        data = json.loads(args.run_meta_json.read_text(encoding="utf-8"))
        meta = register_model(
            model_version=data["model_version"],
            parent_model=data.get("parent_model"),
            base_model=data["base_model"],
            dataset_version=data["dataset_version"],
            dataset_parent=data.get("dataset_parent"),
            git_sha=data.get("git_sha"),
            hyperparams=data.get("hyperparams") or {},
            modal_run_id=data.get("modal_run_id"),
            eval_metrics=data.get("eval_metrics") or {},
            created_at=data.get("created_at"),
            checkpoint_path=data.get("checkpoint_path"),
            eval_summary_path=data.get("eval_summary_path"),
            train_result_path=data.get("train_result_path"),
            notes=data.get("notes"),
            delta=data.get("delta"),
            registry_path=args.registry_dir / "models.jsonl",
            datasets_registry_path=args.registry_dir / "datasets.jsonl",
            run_meta_out_path=args.write_meta,
        )
        print(json.dumps(meta.to_dict(), indent=2, sort_keys=True))
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
