"""Generate and publish verified Halo audio v2 artifacts on Modal."""

from __future__ import annotations

import hashlib
import io
import math
import os
import shutil
import subprocess
import tarfile
import tempfile
import time
import uuid
from collections import defaultdict
from pathlib import Path

import modal

from competition.audio_sft import build_dataset_v2 as dataset
from competition.audio_sft import versioning
from competition.audio_sft.tick_compiler import write_wav_pcm16

ROOT = Path(__file__).resolve().parent.parent.parent
REMOTE_CODE = Path("/workspace/competition/audio_sft")
MOUNT = Path("/mnt/data")
RATE = dataset.RATE
REVISIONS = {
    dataset.OPEN_YAP: "b4b4a69af6ede56b387487bfc1404216e21a1748",
    dataset.AMI: "46f28f2503e2ec48f8867a84eef356c70476beab",
    dataset.LIBRI: "71cacbfb7e2354c4226d01e70d77d5fca3d04ba1",
    dataset.DESIGN: "5ecdb67327fd37bb2e042aab12ff7391903235d3",
    dataset.CUSTOM: "85e237c12c027371202489a0ec509ded67b5e4b5",
    dataset.ALIGNER: "c7cbfc2048c462b0d63a45797104fc9db3ad62b7",
}
REAL_COUNTS = {dataset.OPEN_YAP: (200, 0), dataset.AMI: (210, 24), dataset.LIBRI: (140, 16)}
app = modal.App("halo-audio-build-v2")
volume = modal.Volume.from_name("halo-audio-data")
base = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("ffmpeg", "libsndfile1", "sox")
    .pip_install("numpy<2.3", "soundfile==0.13.1", "scipy", "huggingface-hub<1", "pyarrow", "ruff")
    .env({"PYTHONPATH": "/workspace", "TOKENIZERS_PARALLELISM": "false", "HF_HUB_DISABLE_XET": "1"})
)
gpu_base = base.pip_install(
    "torch==2.6.0", "torchaudio==2.6.0", "qwen-asr==0.0.6", "einops", "onnxruntime"
).run_commands("python -m pip install --no-deps qwen-tts==0.1.1")


def attach(image: modal.Image) -> modal.Image:
    source = ROOT / "competition/audio_sft" if modal.is_local() else REMOTE_CODE
    return image.add_local_dir(
        source,
        remote_path="/workspace/competition/audio_sft",
        ignore=["**/__pycache__/**"],
    )


cpu_image = attach(base)
gpu_image = attach(gpu_base)


def download(source: str, filename: str) -> str:
    from huggingface_hub import hf_hub_download  # noqa: PLC0415

    return hf_hub_download(source, filename, repo_type="dataset", revision=REVISIONS[source])


def inspect_licenses() -> None:
    from huggingface_hub import HfApi  # noqa: PLC0415

    api = HfApi()
    for item in dataset.LICENSES:
        source = item["source"]
        fn = api.dataset_info if item["kind"] == "speech" else api.model_info
        card = fn(source, revision=REVISIONS[source]).card_data
        license_id = card.get("license") if card else None
        declared = license_id if isinstance(license_id, list) else [license_id]
        if [str(value).lower() for value in declared] != [item["license"].lower()]:
            raise ValueError(f"License mismatch for pinned revision of {source}")
    versioning.assert_permissive_licenses(dataset.LICENSES)


def resample(audio, sample_rate: int):
    import numpy as np  # noqa: PLC0415
    from scipy.signal import resample_poly  # noqa: PLC0415

    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    factor = math.gcd(RATE, sample_rate)
    return resample_poly(audio, RATE // factor, sample_rate // factor) if sample_rate != RATE else audio


def write_clip(stage: Path, row: dict, audio) -> dict:
    import numpy as np  # noqa: PLC0415

    if not len(audio) or not np.isfinite(audio).all() or float(np.max(np.abs(audio))) < 0.008:
        raise ValueError(f"Silent or invalid audio for {row['clip_id']}")
    path = stage / "wavs" / (row["clip_id"] + ".wav")
    pcm = np.rint(audio.clip(-1, 1) * 32767).astype("<i2").tobytes()
    write_wav_pcm16(path, pcm)
    return {
        **row,
        "n_frames": len(audio),
        "wav_sha256": dataset.digest(path.read_bytes()),
        "duration_s": len(audio) / RATE,
        "wav_path": str(MOUNT / dataset.VERSION / "wavs" / path.name),
        "source_revision": REVISIONS[row["source"]],
    }


def real_row(
    source: str, split: str, index: int, source_id: str, speakers: list[str], text: str, words: list[dict], **extra
) -> dict:
    short = source.split("/")[-1].replace("-", "_")
    ids = sorted(f"{source}:{speaker}" for speaker in speakers)
    return {
        "clip_id": f"{split}_v2_real_{short}_{index:04d}",
        "split": split,
        "slice": "hard_neg",
        "speaker": "+".join(ids),
        "speaker_ids": ids,
        "source": source,
        "source_audio_id": f"{source}:{source_id}",
        "system_prompt": dataset.SYSTEM[split],
        "full_text": text,
        "words": words,
        "events": [],
        "bg_injections": [],
        "target_t": None,
        "window_min_t": None,
        "window_max_t": None,
        **extra,
    }


def yap_windows(meta: dict, quota: int) -> list[tuple]:
    words = sorted(
        [
            (float(word["start"]), float(word["end"]), word["word"], channel, word.get("type"))
            for channel in ("a", "b")
            for word in meta["transcripts"][channel]["words"]
            if word.get("word") and word.get("end", 0) > word.get("start", 0)
        ]
    )
    windows = []
    duration = float(meta["duration_seconds"])
    j = 0
    for i in range(quota * 12):
        start = (i + 1) * (duration - 12) / (quota * 12 + 1)
        end = start + 4 + i % 4
        while j < len(words) and words[j][0] < start:
            j += 1
        k = j
        while k < len(words) and words[k][0] < end:
            k += 1
        selected = [w for w in words[j:k] if w[1] <= end]
        if len(selected) < 4 or (windows and start < windows[-1][1] + 0.4):
            continue
        channels = {w[3] for w in selected}
        pause = any(right[0] - left[1] > 0.35 for left, right in zip(selected, selected[1:], strict=False))
        sub = (
            "two_party_side_conversation"
            if len(channels) > 1
            else "hesitation"
            if any(w[4] == "filler" for w in selected)
            else "natural_pause"
            if pause
            else "non_addressed_speech"
        )
        windows.append((start, end, selected, sub))
        if len(windows) == quota:
            return windows
    raise ValueError(f"Not enough Open Yap windows in {meta['conversation_id']}")


@app.function(image=cpu_image, cpu=4, memory=4096, timeout=1100, volumes={str(MOUNT): volume})
def open_yap(stage_id: str, smoke: bool) -> list[dict]:
    import numpy as np  # noqa: PLC0415
    import soundfile as sf  # noqa: PLC0415
    from huggingface_hub import HfApi  # noqa: PLC0415

    source = dataset.OPEN_YAP
    names = HfApi().list_repo_files(source, repo_type="dataset", revision=REVISIONS[source])
    shards = sorted(name for name in names if name.startswith("shard-") and name.endswith(".tar"))
    quota = 4 if smoke else REAL_COUNTS[source][0]
    audio_rows = []
    stages = MOUNT / stage_id
    for shard in shards[:1] if smoke else shards:
        with tarfile.open(download(source, shard)) as archive:
            members = {member.name: member for member in archive.getmembers() if member.isfile()}
            entries = sorted(name for name in members if name.endswith(".json"))
            shard_quota = quota if smoke else quota // len(shards) + int(shards.index(shard) < quota % len(shards))
            for j, name in enumerate(entries[:1] if smoke else entries):
                extracted = archive.extractfile(members[name])
                if extracted is None:
                    raise ValueError(f"Unreadable Open Yap metadata: {name}")
                meta = dataset.json.load(extracted)
                stem = name.removesuffix(".json")
                with tempfile.TemporaryDirectory() as work:
                    files = []
                    for channel in ("a", "b"):
                        track = archive.extractfile(members[f"{stem}.{channel}.flac"])
                        if track is None:
                            raise ValueError(f"Missing Open Yap track: {stem}.{channel}")
                        path = Path(work) / f"{channel}.flac"
                        with path.open("wb") as output:
                            shutil.copyfileobj(track, output)
                        files.append(path)
                    n = shard_quota if smoke else shard_quota // len(entries) + int(j < shard_quota % len(entries))
                    for start, end, entries_in_window, sub in yap_windows(meta, n):
                        parts = []
                        for path in files:
                            with sf.SoundFile(path) as handle:
                                handle.seek(round(start * handle.samplerate))
                                samples = handle.read(round((end - start) * handle.samplerate), dtype="float32")
                                parts.append(resample(samples, handle.samplerate))
                        samples = np.mean(parts, axis=0)
                        if float(np.max(np.abs(samples))) < 0.008:
                            raise ValueError(f"Quiet Open Yap window at {start:.3f} in {stem}")
                        words = [
                            {
                                "word": w[2],
                                "start": round(w[0] - start, 4),
                                "end": round(w[1] - start, 4),
                                "speaker_channel": w[3],
                            }
                            for w in entries_in_window
                        ]
                        row = real_row(
                            source,
                            "train",
                            len(audio_rows),
                            meta["conversation_id"],
                            [meta["speakers"][ch]["speaker_id"] for ch in ("a", "b")],
                            " ".join(w["word"] for w in words),
                            words,
                            sub_slice=sub,
                            source_start_s=start,
                            source_end_s=end,
                            alignment="publisher_word_timestamps",
                        )
                        audio_rows.append(write_clip(stages, row, samples))
    if len(audio_rows) != quota:
        raise ValueError(f"Expected {quota} Open Yap windows, got {len(audio_rows)}")
    volume.commit()
    return audio_rows


def load_parquet_candidates(source: str, path: str, max_candidates: int, excluded: set[str]) -> list[dict]:
    import pyarrow.parquet as pq  # noqa: PLC0415

    cells = defaultdict(list)
    parquet = pq.ParquetFile(download(source, path))
    columns = ["audio", "text", "speaker_id", "audio_id" if source == dataset.AMI else "id"]
    if source == dataset.AMI:
        columns.extend(["meeting_id", "begin_time", "end_time"])
    for batch in parquet.iter_batches(batch_size=128, columns=columns):
        for row in batch.to_pylist():
            speaker = str(row["speaker_id"])
            text = dataset.normalize(row["text"] or "")
            if not speaker or speaker in excluded or len(text.split()) < 5 or len(text.split()) > 34:
                continue
            if not row["audio"]["bytes"]:
                raise ValueError(f"Unexpected nonembedded audio in {source} {path}")
            if len(cells[speaker]) < max_candidates:
                cells[speaker].append(row)
        if len(cells) >= 8 and sum(map(len, cells.values())) >= max_candidates * 6:
            break
    result = []
    for i in range(max(map(len, cells.values()), default=0)):
        for rows in cells.values():
            if i < len(rows):
                result.append(rows[i])
    return result


@app.function(image=cpu_image, cpu=4, memory=6144, timeout=1100, volumes={str(MOUNT): volume})
def parquet_speech(source: str, stage_id: str, smoke: bool) -> list[dict]:
    import soundfile as sf  # noqa: PLC0415
    from huggingface_hub import HfApi  # noqa: PLC0415

    stages = MOUNT / stage_id
    files = HfApi().list_repo_files(source, repo_type="dataset", revision=REVISIONS[source])
    prefixes = ("ihm/test-", "ihm/train-") if source == dataset.AMI else ("all/test.clean/", "all/train.clean.100/")
    held_out = set()
    rows = []
    seen = set()
    for split, prefix, quota in zip(("eval", "train"), prefixes, REAL_COUNTS[source][::-1], strict=True):
        limit = 3 if smoke else quota
        chosen = []
        paths = sorted(p for p in files if p.startswith(prefix) and p.endswith(".parquet"))
        for path in paths:
            candidates = load_parquet_candidates(source, path, max(16, limit // 2), held_out)
            for item in candidates:
                key = item.get("audio_id", item.get("id"))
                text = item["text"].strip()
                if key in seen or dataset.normalize(text) in seen:
                    continue
                wav, sr = sf.read(io.BytesIO(item["audio"]["bytes"]), dtype="float32")
                audio = resample(wav, sr)
                if not 2 * RATE <= len(audio) <= 10 * RATE or float(abs(audio).max()) < 0.008:
                    continue
                index = len(chosen)
                row = real_row(
                    source,
                    split,
                    index,
                    key,
                    [str(item["speaker_id"])],
                    text,
                    [],
                    sub_slice="meeting_side_speech" if source == dataset.AMI else "non_addressed_read_speech",
                    source_start_s=item.get("begin_time", 0.0),
                    source_end_s=item.get("end_time", len(audio) / RATE),
                    source_meeting_id=item.get("meeting_id"),
                    alignment="unavailable_source_segment_only",
                )
                chosen.append(write_clip(stages, row, audio))
                seen.update((key, dataset.normalize(text)))
                if len(chosen) == limit:
                    break
            if len(chosen) == limit:
                break
        if len(chosen) != limit:
            raise ValueError(f"{source} {split}: expected {limit}, got {len(chosen)}")
        if split == "eval":
            held_out.update(s.removeprefix(source + ":") for row in chosen for s in row["speaker_ids"])
        rows.extend(chosen)
    volume.commit()
    return rows


def render_aligned(spec: dict, segments: list, words_by_segment: list, stage: Path) -> dict:
    import numpy as np  # noqa: PLC0415

    parts = []
    ends = []
    words = []
    total = 0
    for i, (audio, alignment) in enumerate(zip(segments, words_by_segment, strict=True)):
        if not alignment or alignment[-1]["end"] <= 0 or alignment[-1]["end"] > len(audio) / RATE + 0.025:
            raise ValueError(f"Missing or invalid alignment on {spec['clip_id']} segment {i}")
        end = round(alignment[-1]["end"] * RATE)
        # Retain a short fade after the aligned word to avoid a discontinuity at synthetic joins.
        audio = audio[: end + 480].copy()
        fade = min(320, len(audio) - end)
        if fade > 0:
            audio[-fade:] *= np.linspace(1, 0, fade, dtype=np.float32)
        ends.append((total + end) / RATE)
        words.extend(
            {
                "word": w["word"],
                "start": round(w["start"] + total / RATE, 5),
                "end": round(w["end"] + total / RATE, 5),
                "segment": i,
            }
            for w in alignment
        )
        parts.append(audio)
        total += len(audio)
        if i < len(spec["pauses"]):
            pads = round(spec["pauses"][i] * RATE)
            parts.append(np.zeros(pads, dtype=np.float32))
            total += pads
    leading = 0
    requested = None
    if spec["delay_s"] is not None:
        # The trainer emits after consuming the last sample of the tick, not at its start.
        requested = ends[-1] + spec["delay_s"]
        leading = (-(round(requested * RATE) + 1)) % (RATE // 5)
        if leading:
            parts.insert(0, np.zeros(leading, dtype=np.float32))
            total += leading
            ends = [t + leading / RATE for t in ends]
            for w in words:
                for key in ("start", "end"):
                    w[key] = round(w[key] + leading / RATE, 6)
    actions = [{"t": round(ends[i] + offset, 6), "action": action} for i, offset, action in spec["actions"]]
    injections = [{"t": round(ends[i] + offset, 6), "text": payload} for i, offset, payload in spec["background"]]
    if (
        spec["slice"] == "cuespeak"
        and actions
        and not dataset.normalize(" ".join(w["word"] for w in words if w["segment"] == len(segments) - 1))
        == dataset.normalize(spec["cue"])
    ):
        raise ValueError(f"Cue alignment mismatch on {spec['clip_id']}")
    target = actions[0]["t"] if actions else None
    expected = [e["action"].removeprefix("<say> ") for e in actions if e["action"].startswith("<say> ")]
    delegates = [e["action"].removeprefix("<delegate> ") for e in actions if e["action"].startswith("<delegate> ")]
    if requested is not None:
        boundary = (math.floor(target * 5 + 1e-7) + 1) / 5
        if boundary < target or boundary - target > 0.1:
            raise ValueError(f"TimeSpeak emission quantization error on {spec['clip_id']}")
        if abs(target - ends[-1] - spec["delay_s"]) > 1 / RATE:
            raise ValueError(f"TimeSpeak delay mismatch on {spec['clip_id']}")
    tail = max(max((e["t"] for e in actions + injections), default=0) + 0.55, ends[-1] + 0.9)
    parts.append(np.zeros(max(0, math.ceil(tail * RATE) - total), dtype=np.float32))
    text = " ".join(spec["segments"])
    source_id = dataset.digest((spec["speaker"] + "\0" + text + "\0" + spec["clip_id"]).encode())
    row = {
        k: spec[k]
        for k in ("clip_id", "split", "slice", "sub_slice", "speaker", "source", "system_prompt", "delay_s", "cue")
    }
    row.update(
        {
            "speaker_ids": [spec["speaker"]],
            "source_audio_id": f"{spec['source']}:{source_id}",
            "full_text": text,
            "speech_end_s": round(ends[-1], 6),
            "segments": spec["segments"],
            "events": actions,
            "bg_injections": injections,
            "words": words,
            "target_t": target,
            "window_min_t": max(0.0, target - (0.001 if requested is not None else 0.25))
            if target is not None
            else None,
            "window_max_t": target + (0.1 if requested is not None else 0.9) if target is not None else None,
            "expected_keywords": expected,
            "delegate_keywords": delegates,
            "needs_delegate": bool(delegates),
            "alignment": dataset.ALIGNER,
        }
    )
    return write_clip(stage, row, np.concatenate(parts))


@app.cls(
    image=gpu_image,
    gpu="L40S",
    cpu=4,
    memory=10240,
    max_containers=8,
    timeout=2500,
    volumes={str(MOUNT): volume},
    retries=1,
)
class SpeechWorker:
    @modal.enter()
    def load(self) -> None:
        import torch  # noqa: PLC0415
        from qwen_asr import Qwen3ForcedAligner  # noqa: PLC0415
        from qwen_tts import Qwen3TTSModel  # noqa: PLC0415

        subprocess.run(["nvidia-smi", "--query-gpu=name,memory.free", "--format=csv,noheader"], check=True)
        self.aligner = Qwen3ForcedAligner.from_pretrained(
            dataset.ALIGNER,
            revision=REVISIONS[dataset.ALIGNER],
            dtype=torch.bfloat16,
            device_map="cuda:0",
        )
        self.tts = {
            name: Qwen3TTSModel.from_pretrained(
                name, revision=REVISIONS[name], dtype=torch.bfloat16, device_map="cuda:0", attn_implementation="sdpa"
            )
            for name in (dataset.DESIGN, dataset.CUSTOM)
        }

    @modal.method()
    def generate(self, job: tuple) -> list[dict]:
        import torch  # noqa: PLC0415

        stage_id, specs = job
        stage = MOUNT / stage_id
        model = specs[0]["source"]
        texts = [text for spec in specs for text in spec["segments"]]
        voices = [spec for spec in specs for _ in spec["segments"]]
        seed = int.from_bytes(hashlib.sha256(specs[0]["clip_id"].encode()).digest()[:4], "big")
        torch.manual_seed(seed)
        if model == dataset.DESIGN:
            wavs, sr = self.tts[model].generate_voice_design(
                text=texts, language="English", instruct=[spec["instruction"] for spec in voices], max_new_tokens=384
            )
        else:
            wavs, sr = self.tts[model].generate_custom_voice(
                text=texts,
                language="English",
                speaker=[spec["speaker"].split(":", 1)[1] for spec in voices],
                max_new_tokens=384,
            )
        waves = [resample(w, sr) for w in wavs]
        aligned = self.aligner.align(audio=[(w, RATE) for w in waves], text=texts, language="English")
        words = [
            [{"word": item.text, "start": float(item.start_time), "end": float(item.end_time)} for item in line]
            for line in aligned
        ]
        if len(words) != len(texts) or len(waves) != len(texts):
            raise ValueError("Synthesis or alignment did not return one result per input segment")
        cursor = 0
        rows = []
        for spec in specs:
            end = cursor + len(spec["segments"])
            rows.append(render_aligned(spec, waves[cursor:end], words[cursor:end], stage))
            cursor = end
        volume.commit()
        return rows


@app.function(image=cpu_image, cpu=2, memory=2048, timeout=3600, volumes={str(MOUNT): volume})
def build(*, smoke: bool, git_sha: str, code_hashes: dict) -> dict:
    started = time.monotonic()
    stage_id = ".halo_audio_v2_stage_" + uuid.uuid4().hex[:12]
    stage = MOUNT / stage_id
    target = MOUNT / dataset.VERSION
    parent = MOUNT / dataset.PARENT
    if target.exists():
        raise FileExistsError(f"Refusing to overwrite {target}")
    if len(dataset.load_rows(parent / "eval_meta.jsonl")) != 78:
        raise ValueError("Frozen eval_v1 missing or changed")
    if shutil.disk_usage(MOUNT).free < 5 * 1024**3:
        raise OSError("Insufficient free space for audio dataset")
    inspect_licenses()
    stage.mkdir()
    (stage / "wavs").mkdir()
    volume.commit()
    jobs = [
        open_yap.spawn(stage_id, smoke),
        parquet_speech.spawn(dataset.AMI, stage_id, smoke),
        parquet_speech.spawn(dataset.LIBRI, stage_id, smoke),
    ]
    synthetic = defaultdict(list)
    for split in dataset.COUNTS:
        specs = dataset.build_synthetic(split)
        seen = set()
        for spec in specs:
            key = (spec["slice"], spec["source"])
            if not smoke or key not in seen:
                synthetic[spec["source"]].append(spec)
                seen.add(key)
    batches = [(stage_id, group[i : i + 8]) for group in synthetic.values() for i in range(0, len(group), 8)]
    rows = [row for block in SpeechWorker().generate.map(batches, order_outputs=False) for row in block]
    rows.extend(row for job in jobs for row in job.get())
    volume.reload()
    app_id = os.environ.get("MODAL_APP_ID") or app.app_id
    run = {
        "app_id": app_id,
        "wall_seconds": round(time.monotonic() - started, 1),
        "source_revisions": REVISIONS,
        "builder_sha256": code_hashes,
    }
    if smoke:
        for row in rows:
            dataset.verify_wav(stage / "wavs" / (row["clip_id"] + ".wav"))
        result = {"smoke_clips": len(rows), "stage": stage_id, **run}
        dataset.save_rows(stage / "smoke_meta.jsonl", rows)
        volume.commit()
        return result
    with tempfile.TemporaryDirectory() as directory:
        local_registry = Path(directory) / "datasets.jsonl"
        shutil.copyfile(REMOTE_CODE / "registry/datasets.jsonl", local_registry)
        manifest = dataset.finalize(stage, parent, rows, local_registry, git_sha, run)
    dataset.save_rows(stage / "samples.jsonl", dataset.sample_rows(rows))
    if target.exists():
        raise FileExistsError(f"Refusing to overwrite {target}")
    stage.rename(target)
    volume.commit()
    return manifest


@app.local_entrypoint()
def main(smoke: bool = True) -> None:
    git_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    sources = (Path(__file__), Path(dataset.__file__))
    code_hashes = {p.name: dataset.digest(p.read_bytes()) for p in sources}
    result = build.remote(smoke=smoke, git_sha=git_sha, code_hashes=code_hashes)
    print(dataset.json.dumps(result, sort_keys=True))  # noqa: T201
