"""CPU speech detection for data preparation and the live demo."""

from copy import deepcopy
from functools import cache
from typing import Any

import numpy as np
import torch
from silero_vad import load_silero_vad

from competition.audio_sft.tick_compiler import SAMPLE_RATE
from competition.audio_sft.voice_session import SpeechDetector


@cache
def _warm_model() -> Any:
    model = load_silero_vad()
    with torch.inference_mode():
        model(torch.zeros(512), SAMPLE_RATE)
        model.reset_states()
    return model


def new_detector() -> SpeechDetector:
    """Allocate independent recurrent state for each recording or connection."""
    model = deepcopy(_warm_model())

    @torch.inference_mode()
    def score(frame: bytes) -> float:
        samples = np.frombuffer(frame, dtype="<i2").astype(np.float32) / 32768.0
        return float(model(torch.from_numpy(samples), SAMPLE_RATE))

    return SpeechDetector(score)
