"""Run Halo's stock scripts/training/sft.py with deterministic <wait>-turn label subsampling.

Masks 85% of non-boundary `<wait>` assistant turns (`labels = -100`) at collation time so
`<say>` and `<delegate>` turns are not drowned out by the 25:1 `<wait>` class imbalance,
without modifying Halo's core package or adding dependencies.
"""

from __future__ import annotations

import hashlib
import os
import runpy
import sys
from pathlib import Path

# Ensure repo root is importable
REPO_ROOT = str(Path(__file__).resolve().parents[2])
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from halo.data.collators.vlm import VLMDataCollator  # noqa: E402

WAIT_KEEP_PROB = float(os.environ.get("HALO_WAIT_KEEP_PROB", "0.10"))
HARD_NEG_KEEP_PROB = float(os.environ.get("HALO_HARD_NEG_KEEP_PROB", "0.20"))

_orig_call = VLMDataCollator.__call__


def _find_supervised_spans(label_row: list[int]) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    start = None
    for idx, val in enumerate(label_row):
        if val != -100 and start is None:
            start = idx
        elif val == -100 and start is not None:
            spans.append((start, idx))
            start = None
    if start is not None:
        spans.append((start, len(label_row)))
    return spans


def _balanced_call(self, examples):
    batch = _orig_call(self, examples)
    labels = batch.get("labels")
    input_ids = batch.get("input_ids")
    if labels is None or input_ids is None:
        return batch

    tok = self.tokenizer
    for row_idx in range(labels.shape[0]):
        row_labels = labels[row_idx].tolist()
        spans = _find_supervised_spans(row_labels)
        if not spans:
            continue

        span_texts = [
            tok.decode(input_ids[row_idx, s:e].tolist(), skip_special_tokens=True).strip()
            for s, e in spans
        ]
        is_action = [("<say>" in t or "<delegate>" in t) for t in span_texts]
        is_wait = [("<wait>" in t and not act) for t, act in zip(span_texts, is_action)]
        has_action = any(is_action)
        keep_prob = WAIT_KEEP_PROB if has_action else HARD_NEG_KEEP_PROB

        # Always keep action turns and the <wait> turn immediately preceding an action turn
        keep_indices: set[int] = set()
        for i, act in enumerate(is_action):
            if act:
                keep_indices.add(i)
                if i > 0:
                    keep_indices.add(i - 1)

        # Deterministic hash-based subsampling of remaining <wait> turns
        row_seed = int(input_ids[row_idx, :32].sum().item())
        for i, w in enumerate(is_wait):
            if i in keep_indices:
                continue
            if w:
                h = int(hashlib.md5(f"{row_seed}:{i}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
                if h >= keep_prob:
                    s, e = spans[i]
                    labels[row_idx, s:e] = -100

        # Safety: never mask out every supervised token in a row
        if (labels[row_idx] != -100).sum().item() == 0:
            s, e = spans[-1]
            labels[row_idx, s:e] = input_ids[row_idx, s:e]

    return batch


VLMDataCollator.__call__ = _balanced_call


if __name__ == "__main__":
    sft_script = str(Path(REPO_ROOT) / "scripts" / "training" / "sft.py")
    sys.argv[0] = sft_script
    runpy.run_path(sft_script, run_name="__main__")
