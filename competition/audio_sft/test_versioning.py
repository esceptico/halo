"""Unit tests for immutable dataset & model versioning and permissive-license gating."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from competition.audio_sft.versioning import (
    ALLOWED_LICENSES,
    DuplicateVersionError,
    LicenseValidationError,
    ParentNotFoundError,
    assert_permissive_licenses,
    compute_dataset_delta,
    load_datasets_registry,
    load_models_registry,
    main,
    register_dataset,
    register_model,
    validate_licenses,
)


def _permissive_licenses() -> list[dict[str, str]]:
    return [
        {"source": "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice", "license": "Apache-2.0", "kind": "tts"},
        {"source": "TheAgenticDataCompany/open-yap-1k", "license": "CC-BY-4.0", "kind": "speech"},
        {"source": "Full-Duplex-Bench-v1.5", "license": "MIT", "kind": "eval"},
    ]


def test_permissive_license_gate_accepts_all_allowed():
    entries = [
        {"source": f"clean_source_{i}", "license": lic, "kind": "speech"}
        for i, lic in enumerate(sorted(ALLOWED_LICENSES))
    ]
    res = assert_permissive_licenses(entries)
    assert res.ok is True
    assert res.violations == []
    assert res.checked == len(ALLOWED_LICENSES)


@pytest.mark.parametrize(
    "source,lic",
    [
        ("hexgrad/Kokoro-82M", "Apache-2.0"),
        ("kokoro-tts", "MIT"),
        ("LDC-Fisher-English", "CC-BY-4.0"),
        ("CANDOR-corpus", "CC-BY-4.0"),
        ("some-speech-ds", "CC-BY-NC-4.0"),
        ("some-speech-ds", "CC-BY-NC-SA-4.0"),
        ("vendor-audio", "proprietary"),
        ("mystery-ds", "unknown"),
        ("copyleft-ds", "GPL-3.0"),
    ],
)
def test_permissive_license_gate_rejects_restricted(source: str, lic: str):
    res = validate_licenses([{"source": source, "license": lic, "kind": "speech"}])
    assert res.ok is False
    assert len(res.violations) >= 1
    with pytest.raises(LicenseValidationError):
        assert_permissive_licenses([{"source": source, "license": lic, "kind": "speech"}])


def test_permissive_license_gate_rejects_empty():
    res = validate_licenses([])
    assert res.ok is False
    assert "No license entries" in res.violations[0]


def test_dataset_parent_delta_and_immutability(tmp_path: Path):
    ds_reg = tmp_path / "datasets.jsonl"

    v1_counts = {
        "train_clips": 200,
        "eval_clips": 78,
        "total_clips": 278,
        "train_by_slice": {
            "hard_neg": 50,
            "restraint_pause": 20,
            "general_qa": 45,
            "delegate_bg": 45,
            "timespeak": 20,
            "cuespeak": 20,
        },
        "eval_by_slice": {
            "hard_neg": 12,
            "general_qa": 12,
            "delegate_bg": 12,
            "timespeak": 12,
            "cuespeak": 12,
            "fdb_v15": 18,
        },
        "tts_engines": ["Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice", "hexgrad/Kokoro-82M"],
        "real_speech_sources": ["TheAgenticDataCompany/open-yap-1k", "Full-Duplex-Bench-v1.5"],
    }
    v1_licenses = [
        {"source": "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice", "license": "Apache-2.0", "kind": "tts"},
        {"source": "hexgrad/Kokoro-82M", "license": "Apache-2.0", "kind": "tts"},
        {"source": "TheAgenticDataCompany/open-yap-1k", "license": "CC-BY-4.0", "kind": "speech"},
        {"source": "Full-Duplex-Bench-v1.5", "license": "MIT", "kind": "eval"},
    ]

    # Without allow_legacy_violations, Kokoro is rejected.
    with pytest.raises(LicenseValidationError):
        register_dataset(
            version="halo_audio_v1",
            parent=None,
            licenses=v1_licenses,
            counts=v1_counts,
            eval_disjoint_ok=True,
            git_sha="d6ea225c",
            registry_path=ds_reg,
        )

    # With allow_legacy_violations=True, historical v1 can be backfilled with audit flagged.
    v1_manifest_file = tmp_path / "v1" / "manifest.json"
    v1 = register_dataset(
        version="halo_audio_v1",
        parent=None,
        licenses=v1_licenses,
        counts=v1_counts,
        eval_disjoint_ok=True,
        git_sha="d6ea225c",
        registry_path=ds_reg,
        manifest_out_path=v1_manifest_file,
        allow_legacy_violations=True,
    )
    assert v1.parent is None
    assert v1.delta["added_clips"] == 278
    assert v1.delta["removed_clips"] == 0
    assert v1.license_audit["ok"] is False
    assert v1_manifest_file.exists()

    # Immutability: cannot re-register halo_audio_v1
    with pytest.raises(DuplicateVersionError):
        register_dataset(
            version="halo_audio_v1",
            parent=None,
            licenses=_permissive_licenses(),
            counts=v1_counts,
            eval_disjoint_ok=True,
            registry_path=ds_reg,
        )

    # Unknown parent rejected
    with pytest.raises(ParentNotFoundError):
        register_dataset(
            version="halo_audio_v99",
            parent="halo_audio_missing",
            licenses=_permissive_licenses(),
            counts=v1_counts,
            eval_disjoint_ok=True,
            registry_path=ds_reg,
        )

    # Register clean v2 with parent=halo_audio_v1
    v2_counts = {
        "train_clips": 520,
        "eval_clips": 78,
        "total_clips": 598,
        "train_by_slice": {
            "hard_neg": 150,
            "restraint_pause": 60,
            "general_qa": 90,
            "delegate_bg": 90,
            "timespeak": 70,
            "cuespeak": 60,
        },
        "eval_by_slice": {
            "hard_neg": 12,
            "general_qa": 12,
            "delegate_bg": 12,
            "timespeak": 12,
            "cuespeak": 12,
            "fdb_v15": 18,
        },
        "tts_engines": ["Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice", "chatterbox-turbo-apache"],
        "real_speech_sources": [
            "TheAgenticDataCompany/open-yap-1k",
            "Full-Duplex-Bench-v1.5",
            "openslr/librispeech_asr",
        ],
    }
    v2_licenses = _permissive_licenses() + [
        {"source": "chatterbox-turbo-apache", "license": "MIT", "kind": "tts"},
        {"source": "openslr/librispeech_asr", "license": "CC-BY-4.0", "kind": "speech"},
    ]

    v2 = register_dataset(
        version="halo_audio_v2",
        parent="halo_audio_v1",
        licenses=v2_licenses,
        counts=v2_counts,
        eval_disjoint_ok=True,
        git_sha="abcdef123456",
        registry_path=ds_reg,
    )
    assert v2.parent == "halo_audio_v1"
    assert v2.license_audit["ok"] is True
    assert v2.delta["added_clips"] == 320
    assert v2.delta["removed_clips"] == 0
    assert v2.delta["by_slice_delta"] == {
        "train/cuespeak": 40,
        "train/delegate_bg": 45,
        "train/general_qa": 45,
        "train/hard_neg": 100,
        "train/restraint_pause": 40,
        "train/timespeak": 50,
    }
    assert "openslr/librispeech_asr" in v2.delta["sources_added"]
    assert "hexgrad/Kokoro-82M" in v2.delta["sources_removed"]
    assert v2.delta["tts_changes"] == {
        "added": ["chatterbox-turbo-apache"],
        "removed": ["hexgrad/Kokoro-82M"],
    }

    # Verify round-trip reload from JSONL
    loaded = load_datasets_registry(ds_reg)
    assert set(loaded.keys()) == {"halo_audio_v1", "halo_audio_v2"}
    assert loaded["halo_audio_v2"].sha256 == v2.sha256
    assert compute_dataset_delta(loaded["halo_audio_v2"].to_dict(), loaded["halo_audio_v1"].to_dict()) == v2.delta


def test_model_registry_lineage_and_serialization(tmp_path: Path):
    ds_reg = tmp_path / "datasets.jsonl"
    m_reg = tmp_path / "models.jsonl"

    register_dataset(
        version="halo_audio_v1",
        parent=None,
        licenses=_permissive_licenses(),
        counts={"train_clips": 200, "eval_clips": 78, "total_clips": 278},
        eval_disjoint_ok=True,
        git_sha="d6ea225c",
        registry_path=ds_reg,
    )
    register_dataset(
        version="halo_audio_v2",
        parent="halo_audio_v1",
        licenses=_permissive_licenses(),
        counts={"train_clips": 400, "eval_clips": 78, "total_clips": 478},
        eval_disjoint_ok=True,
        git_sha="c320e45f",
        registry_path=ds_reg,
    )

    base = register_model(
        model_version="base",
        parent_model=None,
        base_model="google/gemma-4-12B-it",
        dataset_version="halo_audio_v1",
        hyperparams={"mode": "zero_shot"},
        eval_metrics={"overall_clip_pass_rate": 0.3718},
        git_sha="d6ea225c",
        registry_path=m_reg,
        datasets_registry_path=ds_reg,
    )
    assert base.dataset_parent is None

    sft = register_model(
        model_version="sft_v4",
        parent_model="base",
        base_model="google/gemma-4-12B-it",
        dataset_version="halo_audio_v2",
        hyperparams={"wait_weight": 0.2, "lora_r": 16, "lr": 1.5e-4},
        eval_metrics={"overall_clip_pass_rate": 0.80},
        modal_run_id="ap-test123",
        git_sha="c320e45f",
        registry_path=m_reg,
        datasets_registry_path=ds_reg,
        run_meta_out_path=tmp_path / "run_meta.json",
    )
    assert sft.dataset_parent == "halo_audio_v1"
    assert (tmp_path / "run_meta.json").exists()

    # Duplicate model rejected
    with pytest.raises(DuplicateVersionError):
        register_model(
            model_version="sft_v4",
            parent_model="base",
            base_model="google/gemma-4-12B-it",
            dataset_version="halo_audio_v2",
            hyperparams={},
            eval_metrics={},
            registry_path=m_reg,
            datasets_registry_path=ds_reg,
        )

    # Missing parent_model rejected
    with pytest.raises(ParentNotFoundError):
        register_model(
            model_version="sft_v5",
            parent_model="nonexistent",
            base_model="google/gemma-4-12B-it",
            dataset_version="halo_audio_v2",
            hyperparams={},
            eval_metrics={},
            registry_path=m_reg,
            datasets_registry_path=ds_reg,
        )

    # Missing dataset_version rejected
    with pytest.raises(ParentNotFoundError):
        register_model(
            model_version="sft_v5",
            parent_model="base",
            base_model="google/gemma-4-12B-it",
            dataset_version="halo_audio_v999",
            hyperparams={},
            eval_metrics={},
            registry_path=m_reg,
            datasets_registry_path=ds_reg,
        )

    loaded = load_models_registry(m_reg)
    assert set(loaded.keys()) == {"base", "sft_v4"}
    assert loaded["sft_v4"].modal_run_id == "ap-test123"


def test_cli_show_and_validate(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    ds_reg = tmp_path / "datasets.jsonl"
    register_dataset(
        version="halo_audio_v1",
        parent=None,
        licenses=_permissive_licenses(),
        counts={"train_clips": 200, "eval_clips": 78, "total_clips": 278},
        eval_disjoint_ok=True,
        registry_path=ds_reg,
    )
    rc = main(["show", "--datasets", "--registry-dir", str(tmp_path)])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert len(out["datasets"]) == 1
    assert out["datasets"][0]["version"] == "halo_audio_v1"

    bad_manifest = tmp_path / "bad.json"
    bad_manifest.write_text(
        json.dumps({"licenses": [{"source": "CANDOR", "license": "CC-BY-NC-4.0"}]}),
        encoding="utf-8",
    )
    rc_bad = main(["validate-licenses", str(bad_manifest)])
    assert rc_bad == 1


def test_trackio_sync_helpers(tmp_path: Path):
    from competition.audio_sft.trackio_sync import (
        build_run_config,
        extract_eval_metrics,
        load_training_curve,
    )

    eval_out = extract_eval_metrics(
        {
            "summary": {
                "overall_clip_pass_rate": 0.6282,
                "general_qa_joint_acc": 0.75,
                "delegate_acc": 0.75,
                "delegate_bg_weave_acc": 0.75,
                "unnecessary_delegate_rate": 0.0,
                "cuespeak_joint_acc": 0.6667,
                "timespeak_joint_acc": 0.0833,
                "hard_neg_false_trigger_rate": 0.0,
                "fdb_v15_false_trigger_rate": 0.3333,
                "trigger_f1": 0.675,
                "trigger_precision": 0.5625,
                "trigger_recall": 0.8438,
                "trigger_latency_mean_ms": 43.1,
                "trigger_within_600ms_rate": 1.0,
                "format_valid_tick_rate": 0.9994,
                "wall_s": 113.7,
            }
        }
    )
    assert len(eval_out) == 16
    assert eval_out["eval/overall_pass"] == pytest.approx(0.6282)
    assert eval_out["eval/latency_mean_ms"] == pytest.approx(43.1)

    train_json = tmp_path / "train_result.json"
    train_json.write_text(
        json.dumps(
            {
                "history": [
                    {"step": 1, "loss": 8.5, "wait_loss": 8.2, "action_loss": 9.7, "grad_norm": 200.0, "lr": 1e-5},
                    {"step": 2, "loss": 4.2, "wait_loss": 3.1, "action_loss": 5.0, "grad_norm": 80.0, "lr": 2e-5},
                ]
            }
        ),
        encoding="utf-8",
    )
    curve = load_training_curve(train_json)
    assert len(curve) == 2
    assert curve[0]["step"] == 1
    assert set(curve[0]["metrics"].keys()) == {
        "train/loss",
        "train/wait_loss",
        "train/act_loss",
        "train/grad_norm",
        "train/lr",
    }

    ds_reg = tmp_path / "datasets.jsonl"
    m_reg = tmp_path / "models.jsonl"
    ds = register_dataset(
        version="halo_audio_v1",
        parent=None,
        licenses=_permissive_licenses(),
        counts={
            "train_clips": 200,
            "eval_clips": 78,
            "tts_engines": ["Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice"],
            "real_speech_sources": ["TheAgenticDataCompany/open-yap-1k"],
        },
        eval_disjoint_ok=True,
        registry_path=ds_reg,
    )
    m = register_model(
        model_version="sft_v3_stream",
        parent_model=None,
        base_model="google/gemma-4-12B-it",
        dataset_version="halo_audio_v1",
        hyperparams={"wait_weight": 0.2, "lora_r": 16, "lr": 1.5e-4, "num_train_clips": 200},
        eval_metrics=eval_out,
        registry_path=m_reg,
        datasets_registry_path=ds_reg,
    )
    cfg = build_run_config(m, ds)
    assert cfg["dataset_version"] == "halo_audio_v1"
    assert cfg["wait_weight"] == 0.2
    assert cfg["lora_r"] == 16
    assert "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice" in cfg["tts_engines"]

