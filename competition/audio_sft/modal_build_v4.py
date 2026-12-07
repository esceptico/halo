"""Build the 10k-clip single-tool halo_audio_v4 dataset in parallel on Modal."""

# ruff: noqa: T201
from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import subprocess
import tarfile
import tempfile
import time
import uuid
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import modal

from competition.audio_sft import build_dataset_v2 as v2
from competition.audio_sft import build_dataset_v4 as dataset
from competition.audio_sft import modal_build_v2 as base
from competition.audio_sft import versioning
from competition.audio_sft.stream_eval_v6 import add_single_tool_trace
from competition.audio_sft.tick_compiler import write_wav_pcm16

app = modal.App("halo-audio-build-v4")
RATE = v2.RATE


def _commit_with_retry(attempts: int = 5) -> None:
    for i in range(attempts):
        try:
            base.volume.commit()
            return
        except Exception:
            if i == attempts - 1:
                raise
            time.sleep(1.5 * (i + 1))


def _verified_rows(root: Path, name: str, sha: str) -> list[dict[str, Any]]:
    path = root / name
    if v2.digest(path.read_bytes()) != sha:
        raise ValueError(f"Input metadata differs from registered checksum: {path}")
    return v2.load_rows(path)


def _save_stem_wav(path: Path, audio) -> int:
    import numpy as np  # noqa: PLC0415

    pcm = np.rint(audio.clip(-1, 1) * 32767).astype("<i2").tobytes()
    write_wav_pcm16(path, pcm)
    return len(audio)


def _load_stem_wav(path: Path):
    import numpy as np  # noqa: PLC0415
    import soundfile as sf  # noqa: PLC0415

    audio, sr = sf.read(str(path), dtype="float32")
    if sr != RATE:
        audio = base.resample(audio, sr)
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    return np.asarray(audio, dtype=np.float32)


def _write_clip_v4(stage: Path, row: dict[str, Any], audio) -> dict[str, Any]:
    return dataset.write_clip_v4(
        stage,
        row,
        audio,
        wav_root=base.MOUNT / dataset.VERSION,
        source_revision=base.REVISIONS[row["source"]],
    )


def render_aligned_v4(
    spec: dict[str, Any],
    tts_waves: list,
    tts_words: list,
    stage: Path,
    stem_meta: dict[str, Any] | None = None,
    stem_audio=None,
) -> dict[str, Any]:
    return dataset.render_aligned_v4(
        spec,
        tts_waves,
        tts_words,
        stage,
        stem_meta,
        stem_audio,
        wav_root=base.MOUNT / dataset.VERSION,
        source_revision=base.REVISIONS[spec["source"]],
    )


@app.function(image=base.cpu_image, cpu=4, memory=6144, timeout=1800, volumes={str(base.MOUNT): base.volume})
def harvest_open_yap_v4(
    stage_id: str,
    hard_neg_quota: int,
    stem_quota: int,
    excluded_source_ids: list[str],
    excluded_texts: list[str],
    excluded_intervals: dict[str, list[tuple[float, float]]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    import numpy as np  # noqa: PLC0415
    import soundfile as sf  # noqa: PLC0415
    from huggingface_hub import HfApi  # noqa: PLC0415

    source = v2.OPEN_YAP
    names = HfApi().list_repo_files(source, repo_type="dataset", revision=base.REVISIONS[source])
    shards = sorted(name for name in names if name.startswith("shard-") and name.endswith(".tar"))
    stage = base.MOUNT / stage_id
    stem_dir = stage / "real_stems"
    stem_dir.mkdir(parents=True, exist_ok=True)

    seen_ids = set(excluded_source_ids)
    seen_texts = set(excluded_texts)
    hard_negs: list[dict[str, Any]] = []
    stems: list[dict[str, Any]] = []
    total_needed = hard_neg_quota + stem_quota
    max_per_conv = max(4, (total_needed // 12) + 8)

    for shard in shards:
        if len(hard_negs) >= hard_neg_quota and len(stems) >= stem_quota:
            break
        with tarfile.open(base.download(source, shard)) as archive:
            members = {m.name: m for m in archive.getmembers() if m.isfile()}
            entries = sorted(n for n in members if n.endswith(".json"))
            for name in entries:
                if len(hard_negs) >= hard_neg_quota and len(stems) >= stem_quota:
                    break
                extracted = archive.extractfile(members[name])
                if extracted is None:
                    continue
                meta = json.load(extracted)
                conv_id = str(meta["conversation_id"])
                duration = float(meta["duration_seconds"])
                if duration < 18:
                    continue
                words_all = sorted(
                    [
                        (float(w["start"]), float(w["end"]), w["word"], ch, w.get("type"))
                        for ch in ("a", "b")
                        for w in meta["transcripts"][ch]["words"]
                        if w.get("word") and w.get("end", 0) > w.get("start", 0)
                    ]
                )
                if len(words_all) < 20:
                    continue
                stem_name = name.removesuffix(".json")
                with tempfile.TemporaryDirectory() as work:
                    files = []
                    ok_tracks = True
                    for ch in ("a", "b"):
                        tr = archive.extractfile(members.get(f"{stem_name}.{ch}.flac"))
                        if tr is None:
                            ok_tracks = False
                            break
                        p = Path(work) / f"{ch}.flac"
                        with p.open("wb") as out:
                            shutil.copyfileobj(tr, out)
                        files.append(p)
                    if not ok_tracks:
                        continue

                    speakers = sorted(f"{source}:{meta['speakers'][ch]['speaker_id']}" for ch in ("a", "b"))
                    blocked = list(excluded_intervals.get(conv_id, ()))
                    taken_here = 0
                    j = 0
                    cursor = 1.5
                    step_idx = 0
                    while (
                        cursor < duration - 4.0
                        and taken_here < max_per_conv
                        and (len(hard_negs) < hard_neg_quota or len(stems) < stem_quota)
                    ):
                        need_neg = len(hard_negs) < hard_neg_quota
                        win_len = (4.0 + (step_idx % 3)) if need_neg else (1.8 + 0.4 * (step_idx % 4))
                        start = cursor
                        end = min(duration - 0.8, start + win_len)
                        step_idx += 1
                        if end - start < 1.5:
                            break
                        if any(not (end + 0.5 <= b0 or start >= b1 + 0.5) for b0, b1 in blocked):
                            cursor += 2.0
                            continue
                        while j < len(words_all) and words_all[j][0] < start:
                            j += 1
                        k = j
                        while k < len(words_all) and words_all[k][0] < end:
                            k += 1
                        selected = [w for w in words_all[j:k] if w[1] <= end]
                        if len(selected) < 4:
                            cursor += 2.0
                            continue
                        text = " ".join(w[2] for w in selected).strip()
                        norm_text = v2.normalize(text)
                        src_audio_id = f"{source}:{conv_id}:v4_{start:.2f}_{end:.2f}"
                        if not norm_text or norm_text in seen_texts or src_audio_id in seen_ids:
                            cursor += 2.0
                            continue
                        parts = []
                        for p in files:
                            with sf.SoundFile(p) as handle:
                                handle.seek(round(start * handle.samplerate))
                                s = handle.read(round((end - start) * handle.samplerate), dtype="float32")
                                parts.append(base.resample(s, handle.samplerate))
                        min_len = min(len(x) for x in parts)
                        if min_len < int(1.5 * RATE):
                            cursor = end + 1.0
                            continue
                        samples = np.mean([x[:min_len] for x in parts], axis=0)
                        if float(np.max(np.abs(samples))) < 0.012:
                            cursor = end + 1.0
                            continue
                        seen_ids.add(src_audio_id)
                        seen_texts.add(norm_text)
                        blocked.append((start, end))
                        taken_here += 1
                        cursor = end + 1.2

                        if need_neg:
                            channels = {w[3] for w in selected}
                            sub = (
                                "two_party_side_conversation"
                                if len(channels) > 1
                                else "hesitation"
                                if any(w[4] == "filler" for w in selected)
                                else "non_addressed_speech"
                            )
                            words = [
                                {
                                    "word": w[2],
                                    "start": round(w[0] - start, 4),
                                    "end": round(w[1] - start, 4),
                                    "speaker_channel": w[3],
                                }
                                for w in selected
                            ]
                            row = {
                                "clip_id": f"train_v4_real_open_yap_1k_{len(hard_negs):04d}",
                                "split": "train",
                                "slice": "hard_neg",
                                "sub_slice": sub,
                                "speaker": "+".join(speakers),
                                "speaker_ids": speakers,
                                "source": source,
                                "source_audio_id": src_audio_id,
                                "system_prompt": dataset.SYSTEM["train"],
                                "full_text": text,
                                "words": words,
                                "events": [],
                                "bg_injections": [],
                                "target_t": None,
                                "window_min_t": None,
                                "window_max_t": None,
                                "source_start_s": start,
                                "source_end_s": end,
                                "alignment": "publisher_word_timestamps",
                            }
                            hard_negs.append(_write_clip_v4(stage, row, samples))
                        elif len(stems) < stem_quota:
                            stem_id = f"stem_open_yap_{len(stems):04d}"
                            stem_path = stem_dir / f"{stem_id}.wav"
                            n_frames = _save_stem_wav(stem_path, samples)
                            stems.append(
                                {
                                    "stem_id": stem_id,
                                    "rel_path": f"real_stems/{stem_id}.wav",
                                    "source": source,
                                    "source_audio_id": src_audio_id,
                                    "speaker_ids": speakers,
                                    "text": text,
                                    "n_frames": n_frames,
                                }
                            )

    if len(hard_negs) != hard_neg_quota or len(stems) != stem_quota:
        raise ValueError(
            f"open-yap shortfall: hard_neg {len(hard_negs)}/{hard_neg_quota}, stems {len(stems)}/{stem_quota} (total {total_needed})"
        )
    _commit_with_retry()
    return hard_negs, stems


@app.function(image=base.cpu_image, cpu=4, memory=8192, timeout=1800, volumes={str(base.MOUNT): base.volume})
def harvest_parquet_v4(
    source: str,
    stage_id: str,
    hard_neg_quota: int,
    stem_quota: int,
    excluded_speakers: list[str],
    excluded_source_ids: list[str],
    excluded_texts: list[str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    import pyarrow.parquet as pq  # noqa: PLC0415
    import soundfile as sf  # noqa: PLC0415
    from huggingface_hub import HfApi  # noqa: PLC0415

    stage = base.MOUNT / stage_id
    stem_dir = stage / "real_stems"
    stem_dir.mkdir(parents=True, exist_ok=True)
    short = source.split("/")[-1].replace("-", "_")
    prefix = "ihm/train-" if source == v2.AMI else "all/train.clean.100/"
    files = sorted(
        p
        for p in HfApi().list_repo_files(source, repo_type="dataset", revision=base.REVISIONS[source])
        if p.startswith(prefix) and p.endswith(".parquet")
    )

    excl_spk = set(excluded_speakers)
    seen_ids = set(excluded_source_ids)
    seen_texts = set(excluded_texts)
    per_speaker_count: dict[str, int] = defaultdict(int)
    max_per_speaker = 120

    hard_negs: list[dict[str, Any]] = []
    stems: list[dict[str, Any]] = []

    columns = ["audio", "text", "speaker_id", "audio_id" if source == v2.AMI else "id"]
    if source == v2.AMI:
        columns.extend(["meeting_id", "begin_time", "end_time"])

    for pq_path in files:
        if len(hard_negs) >= hard_neg_quota and len(stems) >= stem_quota:
            break
        parquet = pq.ParquetFile(base.download(source, pq_path))
        for batch in parquet.iter_batches(batch_size=128, columns=columns):
            if len(hard_negs) >= hard_neg_quota and len(stems) >= stem_quota:
                break
            for item in batch.to_pylist():
                if len(hard_negs) >= hard_neg_quota and len(stems) >= stem_quota:
                    break
                spk = str(item["speaker_id"])
                full_spk = f"{source}:{spk}"
                if not spk or spk in excl_spk or full_spk.casefold() in excl_spk or per_speaker_count[spk] >= max_per_speaker:
                    continue
                key = str(item.get("audio_id", item.get("id")))
                src_audio_id = f"{source}:{key}"
                text = (item["text"] or "").strip()
                norm_text = v2.normalize(text)
                n_words = len(norm_text.split())
                if n_words < 4 or n_words > 32 or src_audio_id in seen_ids or norm_text in seen_texts:
                    continue
                raw_bytes = item["audio"]["bytes"]
                if not raw_bytes:
                    continue
                wav, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
                audio = base.resample(wav, sr)
                dur = len(audio) / RATE
                if float(abs(audio).max()) < 0.01:
                    continue

                if len(hard_negs) < hard_neg_quota and 2.0 <= dur <= 9.5:
                    row = {
                        "clip_id": f"train_v4_real_{short}_{len(hard_negs):04d}",
                        "split": "train",
                        "slice": "hard_neg",
                        "sub_slice": "meeting_side_speech" if source == v2.AMI else "non_addressed_read_speech",
                        "speaker": full_spk,
                        "speaker_ids": [full_spk],
                        "source": source,
                        "source_audio_id": src_audio_id,
                        "system_prompt": dataset.SYSTEM["train"],
                        "full_text": text,
                        "words": [],
                        "events": [],
                        "bg_injections": [],
                        "target_t": None,
                        "window_min_t": None,
                        "window_max_t": None,
                        "source_start_s": item.get("begin_time", 0.0),
                        "source_end_s": item.get("end_time", dur),
                        "source_meeting_id": item.get("meeting_id"),
                        "alignment": "unavailable_source_segment_only",
                    }
                    hard_negs.append(_write_clip_v4(stage, row, audio))
                    seen_ids.add(src_audio_id)
                    seen_texts.add(norm_text)
                    per_speaker_count[spk] += 1
                elif len(stems) < stem_quota and 1.4 <= dur <= 3.9:
                    stem_id = f"stem_{short}_{len(stems):04d}"
                    stem_path = stem_dir / f"{stem_id}.wav"
                    n_frames = _save_stem_wav(stem_path, audio)
                    stems.append(
                        {
                            "stem_id": stem_id,
                            "rel_path": f"real_stems/{stem_id}.wav",
                            "source": source,
                            "source_audio_id": src_audio_id,
                            "speaker_ids": [full_spk],
                            "text": text,
                            "n_frames": n_frames,
                        }
                    )
                    seen_ids.add(src_audio_id)
                    seen_texts.add(norm_text)
                    per_speaker_count[spk] += 1

    if len(hard_negs) != hard_neg_quota or len(stems) != stem_quota:
        raise ValueError(
            f"{source} shortfall: hard_neg {len(hard_negs)}/{hard_neg_quota}, stems {len(stems)}/{stem_quota}"
        )
    _commit_with_retry()
    return hard_negs, stems


@app.cls(
    image=base.gpu_image,
    gpu="L40S",
    cpu=4,
    memory=12288,
    max_containers=20,
    timeout=3600,
    volumes={str(base.MOUNT): base.volume},
    retries=2,
)
class SpeechWorkerV4:
    @modal.enter()
    def load(self) -> None:
        import torch  # noqa: PLC0415
        from qwen_asr import Qwen3ForcedAligner  # noqa: PLC0415
        from qwen_tts import Qwen3TTSModel  # noqa: PLC0415

        subprocess.run(["nvidia-smi", "--query-gpu=name,memory.free", "--format=csv,noheader"], check=True)
        self.aligner = Qwen3ForcedAligner.from_pretrained(
            v2.ALIGNER,
            revision=base.REVISIONS[v2.ALIGNER],
            dtype=torch.bfloat16,
            device_map="cuda:0",
        )
        self.tts = {
            name: Qwen3TTSModel.from_pretrained(
                name, revision=base.REVISIONS[name], dtype=torch.bfloat16, device_map="cuda:0", attn_implementation="sdpa"
            )
            for name in (v2.DESIGN, v2.CUSTOM)
        }

    def _synth_and_align(self, model: str, texts: list[str], specs_for_seg: list[dict[str, Any]], seed: int):
        import torch  # noqa: PLC0415

        torch.manual_seed(seed)
        if model == v2.DESIGN:
            wavs, sr = self.tts[model].generate_voice_design(
                text=texts,
                language="English",
                instruct=[s["instruction"] for s in specs_for_seg],
                max_new_tokens=384,
            )
        else:
            wavs, sr = self.tts[model].generate_custom_voice(
                text=texts,
                language="English",
                speaker=[s["speaker"].split(":", 1)[1] for s in specs_for_seg],
                max_new_tokens=384,
            )
        waves = [base.resample(w, sr) for w in wavs]
        aligned = self.aligner.align(audio=[(w, RATE) for w in waves], text=texts, language="English")
        words = [
            [{"word": item.text, "start": float(item.start_time), "end": float(item.end_time)} for item in line]
            for line in aligned
        ]
        if len(words) != len(texts) or len(waves) != len(texts):
            raise ValueError("Synthesis or alignment did not return one result per segment")
        return waves, words

    @modal.method()
    def generate_batch(self, job: tuple) -> list[dict[str, Any]]:
        stage_id, items = job  # items: list of (spec, stem_meta_or_None)
        base.volume.reload()
        stage = base.MOUNT / stage_id
        model = items[0][0]["source"]

        texts: list[str] = []
        seg_specs: list[dict[str, Any]] = []
        counts_per_item: list[int] = []
        for spec, _ in items:
            role = spec.get("real_stem_role")
            n_seg = 0
            for seg_i, text in enumerate(spec["segments"]):
                if role == "middle_distractor" and seg_i == 1:
                    continue
                texts.append(text)
                seg_specs.append(spec)
                n_seg += 1
            counts_per_item.append(n_seg)

        seed = int.from_bytes(hashlib.sha256(items[0][0]["clip_id"].encode()).digest()[:4], "big")
        waves, words = self._synth_and_align(model, texts, seg_specs, seed)

        cursor = 0
        rows: list[dict[str, Any]] = []
        for (spec, stem_meta), n_seg in zip(items, counts_per_item, strict=True):
            clip_waves = waves[cursor : cursor + n_seg]
            clip_words = words[cursor : cursor + n_seg]
            cursor += n_seg
            stem_audio = _load_stem_wav(stage / stem_meta["rel_path"]) if stem_meta else None
            rendered = None
            last_err: Exception | None = None
            for attempt in range(3):
                try:
                    rendered = render_aligned_v4(spec, clip_waves, clip_words, stage, stem_meta, stem_audio)
                    break
                except ValueError as exc:
                    last_err = exc
                    if attempt == 2:
                        break
                    # Retry just this single clip with a fresh deterministic seed
                    role = spec.get("real_stem_role")
                    solo_texts = [
                        t for i, t in enumerate(spec["segments"]) if not (role == "middle_distractor" and i == 1)
                    ]
                    solo_seed = seed + 1009 * (attempt + 1) + len(rows)
                    clip_waves, clip_words = self._synth_and_align(
                        model, solo_texts, [spec] * len(solo_texts), solo_seed
                    )
            if rendered is None:
                assert last_err is not None
                raise last_err
            rows.append(rendered)

        _commit_with_retry()
        return rows


@app.function(image=base.cpu_image, cpu=4, memory=8192, timeout=7200, volumes={str(base.MOUNT): base.volume})
def build_v4(*, smoke: bool, git_sha: str, code_hashes: dict[str, str]) -> dict[str, Any]:
    started = time.monotonic()
    base.volume.reload()
    stage_id = ".halo_audio_v4_stage_" + uuid.uuid4().hex[:12]
    stage = base.MOUNT / stage_id
    target = base.MOUNT / dataset.VERSION
    source_v3 = base.MOUNT / dataset.PARENT
    frozen_root = base.MOUNT / "halo_audio_v1"
    if not smoke and target.exists():
        raise FileExistsError(f"Refusing to overwrite {target}")

    base.inspect_licenses()
    registry_path = base.REMOTE_CODE / "registry/datasets.jsonl"
    parent = versioning.load_datasets_registry(registry_path)[dataset.PARENT].to_dict()
    checksums = parent["delta"]["checksums"]

    # Verify v3 train + held-out eval_v3 + frozen eval_v1 checksums
    v3_train_all = _verified_rows(source_v3, "train_meta.jsonl", checksums["train_meta.jsonl"])
    v3_train_audio = [r for r in v3_train_all if r.get("modality") != "text"]
    eval_v3_rows = _verified_rows(source_v3, "eval_v3_meta.jsonl", checksums["eval_v3_meta.jsonl"])
    if len(v3_train_audio) != parent["counts"]["train_clips"] or len(eval_v3_rows) != parent["counts"]["eval_clips"]:
        raise ValueError("Parent v3 inventory count mismatch")

    frozen_ref = parent["delta"]["frozen_eval"]
    frozen_v1 = _verified_rows(frozen_root, "eval_meta.jsonl", frozen_ref["meta_sha256"])
    for row in frozen_v1:
        p = frozen_root / Path(row["wav_path"]).relative_to(frozen_root)
        row["wav_sha256"] = v2.digest(p.read_bytes())
    if (
        versioning.canonical_sha256({r["clip_id"]: r["wav_sha256"] for r in frozen_v1})
        != frozen_ref["wav_checksums_sha256"]
    ):
        raise ValueError("Frozen eval_v1 audio mismatch")

    # Gather exclusions so new real speech is 100% disjoint from eval_v1, eval_v3, and v3 train
    eval_speakers = sorted(
        {
            s.casefold()
            for r in eval_v3_rows + frozen_v1
            for s in r.get("speaker_ids", [r.get("speaker", "")])
            if s
        }
        | {
            s.split(":", 1)[1]
            for r in eval_v3_rows + frozen_v1
            for s in r.get("speaker_ids", [])
            if ":" in s
        }
    )
    used_source_ids = sorted(
        {r["source_audio_id"] for r in v3_train_audio + eval_v3_rows + frozen_v1 if r.get("source_audio_id")}
    )
    used_texts = sorted(
        {v2.normalize(r["full_text"]) for r in v3_train_audio + eval_v3_rows + frozen_v1 if r.get("full_text")}
    )

    (stage / "wavs").mkdir(parents=True)
    (stage / "real_stems").mkdir(parents=True)
    _commit_with_retry()

    # Phase A: Harvest real CC-BY-4.0 hard_neg clips + real speech stems in parallel on CPU
    if smoke:
        yap_q, ami_q, lib_q = (2, 3), (2, 5), (2, 3)
    else:
        yap_q = (dataset.NEW_REAL_HARD_NEG[v2.OPEN_YAP], dataset.REAL_STEM_POOL_COUNTS[v2.OPEN_YAP])
        ami_q = (dataset.NEW_REAL_HARD_NEG[v2.AMI], dataset.REAL_STEM_POOL_COUNTS[v2.AMI])
        lib_q = (dataset.NEW_REAL_HARD_NEG[v2.LIBRI], dataset.REAL_STEM_POOL_COUNTS[v2.LIBRI])

    yap_intervals: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for r in v3_train_audio:
        if r.get("source") == v2.OPEN_YAP and r.get("source_audio_id"):
            cid = r["source_audio_id"].split(":", 1)[1].split(":", 1)[0]
            yap_intervals[cid].append((float(r.get("source_start_s", 0.0)), float(r.get("source_end_s", 0.0))))

    real_jobs = [
        harvest_open_yap_v4.spawn(stage_id, yap_q[0], yap_q[1], used_source_ids, used_texts, dict(yap_intervals)),
        harvest_parquet_v4.spawn(v2.AMI, stage_id, ami_q[0], ami_q[1], eval_speakers, used_source_ids, used_texts),
        harvest_parquet_v4.spawn(v2.LIBRI, stage_id, lib_q[0], lib_q[1], eval_speakers, used_source_ids, used_texts),
    ]

    # Copy & migrate all 2,525 verified v3 audio train clips in parallel while real harvesters run
    retained: list[dict[str, Any]] = []
    if not smoke:
        def _copy_and_migrate(row: dict[str, Any]) -> dict[str, Any]:
            src_wav = source_v3 / "wavs" / (row["clip_id"] + ".wav")
            new_cid = row["clip_id"].replace("_v3_", "_v4_r_", 1)
            if new_cid == row["clip_id"]:
                new_cid = "train_v4_r_" + row["clip_id"]
            shutil.copyfile(src_wav, stage / "wavs" / (new_cid + ".wav"))
            return add_single_tool_trace(
                {
                    **row,
                    "clip_id": new_cid,
                    "parent_clip_id": row["clip_id"],
                    "system_prompt": dataset.SYSTEM["train"],
                    "wav_path": str(target / "wavs" / (new_cid + ".wav")),
                }
            )

        with ThreadPoolExecutor(max_workers=16) as pool:
            retained = list(pool.map(_copy_and_migrate, v3_train_audio))
        _commit_with_retry()
        print(f"Retained and migrated {len(retained)} verified v3 train audio clips ({time.monotonic() - started:.1f}s)", flush=True)

    new_real_negs: list[dict[str, Any]] = []
    real_stems: list[dict[str, Any]] = []
    for job in real_jobs:
        negs, stems = job.get()
        new_real_negs.extend(negs)
        real_stems.extend(stems)
    base.volume.reload()
    print(
        f"Harvested {len(new_real_negs)} pure-real hard_neg + {len(real_stems)} real stems ({time.monotonic() - started:.1f}s)",
        flush=True,
    )

    # Interleave real stems across sources (AMI, LibriSpeech, open-yap) deterministically
    by_src: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for st in real_stems:
        by_src[st["source"]].append(st)
    ordered_stems: list[dict[str, Any]] = []
    max_len = max((len(v) for v in by_src.values()), default=0)
    for idx in range(max_len):
        for src in (v2.AMI, v2.LIBRI, v2.OPEN_YAP):
            if idx < len(by_src[src]):
                ordered_stems.append(by_src[src][idx])

    # Build new TTS specs and attach real stems
    all_specs = dataset.build_new_tts_specs()
    if smoke:
        picked = []
        seen_keys = set()
        for sp in all_specs:
            k = (sp["slice"], sp["source"], bool(sp["real_stem_role"]))
            if k not in seen_keys:
                picked.append(sp)
                seen_keys.add(k)
        all_specs = picked

    stem_iter = iter(ordered_stems)
    paired_by_model: dict[str, list[tuple[dict[str, Any], dict[str, Any] | None]]] = defaultdict(list)
    for sp in all_specs:
        st = next(stem_iter) if sp.get("real_stem_role") else None
        paired_by_model[sp["source"]].append((sp, st))

    batch_size = 8 if smoke else 24
    batches = [
        (stage_id, group[i : i + batch_size])
        for group in paired_by_model.values()
        for i in range(0, len(group), batch_size)
    ]
    print(f"Dispatching {len(all_specs)} TTS clips in {len(batches)} GPU batches...", flush=True)

    built_tts: list[dict[str, Any]] = []
    worker = SpeechWorkerV4()
    for done_batches, block in enumerate(worker.generate_batch.map(batches, order_outputs=False), start=1):
        built_tts.extend(block)
        if done_batches % 20 == 0 or done_batches == len(batches):
            print(
                f"  [TTS] {done_batches}/{len(batches)} batches ({len(built_tts)}/{len(all_specs)} clips, {time.monotonic() - started:.1f}s)",
                flush=True,
            )

    base.volume.reload()
    all_train = [
        {**r, "wav_path": str(target / "wavs" / (r["clip_id"] + ".wav"))}
        for r in retained + new_real_negs + built_tts
    ]
    run = {
        "app_id": os.environ.get("MODAL_APP_ID") or app.app_id,
        "function_call_id": modal.current_function_call_id(),
        "wall_seconds": round(time.monotonic() - started, 1),
        "source_revisions": base.REVISIONS,
        "builder_sha256": code_hashes,
    }

    if smoke:
        for row in all_train:
            wav = stage / "wavs" / (row["clip_id"] + ".wav")
            if v2.verify_wav(wav) != row["n_frames"] or v2.digest(wav.read_bytes()) != row["wav_sha256"]:
                raise ValueError(f"Smoke audio integrity failed: {wav}")
            migrated_row = add_single_tool_trace(row)
            if dataset.FORBIDDEN_CANCEL_CALL.search(v2.json.dumps(migrated_row)):
                raise ValueError(f"call:cancel in smoke row: {row['clip_id']}")
        shutil.rmtree(stage, ignore_errors=True)
        _commit_with_retry()
        return {"smoke_clips": len(all_train), "smoke_hybrid": sum(bool(r.get("real_stem_source")) for r in all_train), **run}

    # Remove temporary real_stems directory before atomic rename (all stems are embedded into final WAVs)
    shutil.rmtree(stage / "real_stems", ignore_errors=True)
    v2.save_rows(stage / "rendered_inventory.jsonl", all_train)
    _commit_with_retry()

    eval_v3_ref = {
        "path": str(source_v3 / "eval_v3_meta.jsonl"),
        "clips": len(eval_v3_rows),
        "meta_sha256": checksums["eval_v3_meta.jsonl"],
        "hours": parent["counts"]["eval_hours"],
    }
    with tempfile.TemporaryDirectory() as temp:
        registry = Path(temp) / "datasets.jsonl"
        shutil.copyfile(registry_path, registry)
        manifest = dataset.finalize_v4(
            stage,
            all_train,
            eval_v3_rows,
            eval_v3_ref,
            frozen_v1,
            registry,
            parent,
            git_sha,
            run,
        )

    if target.exists():
        raise FileExistsError(f"Refusing to overwrite {target}")
    stage.rename(target)
    _commit_with_retry()
    return manifest


@app.local_entrypoint()
def main_v4(smoke: bool = False) -> None:
    root = base.ROOT
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    files = (
        Path(__file__),
        Path(dataset.__file__),
        Path(v2.__file__),
        Path(base.__file__),
        Path(__file__).with_name("stream_compiler.py"),
        Path(__file__).with_name("stream_eval_v6.py"),
        Path(__file__).with_name("qa_bank_v4.py"),
    )
    hashes = {p.name: v2.digest(p.read_bytes()) for p in files}
    manifest = build_v4.remote(smoke=smoke, git_sha=sha, code_hashes=hashes)
    print(v2.json.dumps(manifest, sort_keys=True))  # noqa: T201
