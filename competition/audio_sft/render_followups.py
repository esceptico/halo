"""Render the v15 training utterances on CPU. Keep these source WAVs separate from the assembled examples."""

import argparse
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from huggingface_hub import snapshot_download
from kokoro import KModel, KPipeline
from scipy.signal import resample_poly

from competition.audio_sft.followups import scenarios
from competition.audio_sft.tick_compiler import write_wav_pcm16

KOKORO = "hexgrad/Kokoro-82M"
REVISION = "f3ff3571791e39611d31c381e3a41a3af07b4987"


def render(output: Path) -> None:
    if output.exists():
        raise FileExistsError(f"Choose an empty destination. {output} already exists.")
    torch.set_num_threads(1)
    cases = list(scenarios())
    files = ["config.json", "kokoro-v1_0.pth", *sorted({f"voices/{c.voice}.pt" for c in cases})]
    root = Path(snapshot_download(KOKORO, revision=REVISION, allow_patterns=files))
    model = KModel(repo_id=KOKORO, config=str(root / files[0]), model=str(root / files[1])).eval()
    pipes = {lang: KPipeline(lang_code=lang, model=model, repo_id=KOKORO) for lang in "ab"}
    with TemporaryDirectory(dir=output.parent) as tmp:
        for case in cases:
            voice = str(root / "voices" / f"{case.voice}.pt")
            for turn in ("request", *case.turns()):
                name = case.recording(turn)
                seed = int.from_bytes(hashlib.sha256(name.encode()).digest()[:4])
                torch.manual_seed(seed)
                speed = 0.94 + (seed % 15) / 100
                (utterance,) = pipes[case.voice[0]](getattr(case, turn), voice=voice, speed=speed)
                samples = resample_poly(utterance.audio.numpy(), 2, 3)
                peak = np.max(np.abs(samples))
                if not np.isfinite(peak) or peak < 0.01:
                    raise ValueError(f"Invalid recording for {name}")
                pcm = np.rint(samples * (31000 / max(peak, 1.0))).astype("<i2")
                write_wav_pcm16(Path(tmp) / name, pcm.tobytes())
        Path(tmp).rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    render(parser.parse_args().output)
