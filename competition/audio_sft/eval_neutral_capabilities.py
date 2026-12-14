"""Zero-truncation neutral capability preservation eval (MMLU-200 + GSM8K-100, enable_thinking=False).

Runs inside stock Halo Docker (`public.ecr.aws/whitecircle/halo:hopper-1.3.0`) on 1 GPU with zero API tokens.

Usage:
  # Base Gemma-4 12B
  python competition/audio_sft/eval_neutral_capabilities.py --tag base_gemma4 --out /tmp/neutral_base.json

  # Fine-tuned adapter (public HuggingFace repo ID or local path)
  python competition/audio_sft/eval_neutral_capabilities.py \
    --tag v17_sft \
    --adapter esceptico/gemma-4-12b-halo-interaction-v17 \
    --out /tmp/neutral_v17.json
"""

# ruff: noqa: PLC0415, T201
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

MODEL_ID = "google/gemma-4-12B-it"
GEMMA4_REVISION = "43c9d014b231474fa7212dbb48a762566c2b255d"
STREAM_TOKENS = ("<unused0>", "<unused1>", "<|tool_call>")
LETTERS = ("A", "B", "C", "D")


def load_neutral_sets(n_mmlu: int = 200, n_gsm8k: int = 100) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    from datasets import load_dataset

    ds_mmlu = load_dataset("cais/mmlu", "all", split="test")
    stride = max(1, len(ds_mmlu) // max(1, n_mmlu))
    mmlu_items = [dict(ds_mmlu[i]) for i in range(0, len(ds_mmlu), stride)][:n_mmlu]

    ds_gsm = load_dataset("openai/gsm8k", "main", split="test")
    gsm_items = [dict(ds_gsm[i]) for i in range(min(n_gsm8k, len(ds_gsm)))]
    return mmlu_items, gsm_items


def _normalize_num(raw: str) -> str | None:
    s = raw.replace(",", "").replace("$", "").strip().rstrip(".")
    try:
        v = float(s)
        if v.is_integer():
            return str(int(v))
        return f"{v:.6g}"
    except ValueError:
        return None


def _extract_gsm_num(text: str) -> str | None:
    m = re.search(r"####\s*\$?\s*(-?[\d,]+(?:\.\d+)?)", text)
    if m:
        return _normalize_num(m.group(1))
    m = re.search(r"\\boxed\{\s*\$?\s*(-?[\d,]+(?:\.\d+)?)\s*\}", text)
    if m:
        return _normalize_num(m.group(1))
    nums = re.findall(r"-?[\d,]+(?:\.\d+)?", text)
    return _normalize_num(nums[-1]) if nums else None


def _extract_mmlu_letter(text: str) -> str | None:
    clean = re.sub(r"<unused\d+>", "", text).strip()
    m = re.search(r"(?:answer|choice)\s*(?:is|:)\s*(?:\*\*|\()?([A-D])(?:\*\*|\)|\.|\b)", clean, re.IGNORECASE)
    if m:
        return m.group(1).upper()
    m = re.match(r"^\s*(?:\*\*|\()?([A-D])(?:\*\*|\)|\.|:|\s|$)", clean)
    if m:
        return m.group(1).upper()
    found = re.findall(r"\b([A-D])\b", clean)
    return found[-1] if found else None


def batched_generate(
    model: Any,
    tok: Any,
    prompts: list[str],
    *,
    max_new_tokens: int,
    batch_size: int,
) -> list[dict[str, Any]]:
    import torch

    device = next(model.parameters()).device
    orig_padding = tok.padding_side
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    eos_ids = model.generation_config.eos_token_id
    eos_set = {eos_ids} if isinstance(eos_ids, int) else set(eos_ids or [tok.eos_token_id])

    outputs: list[dict[str, Any]] = []
    try:
        with torch.inference_mode():
            for start in range(0, len(prompts), batch_size):
                batch_prompts = prompts[start : start + batch_size]
                enc = tok(batch_prompts, return_tensors="pt", padding=True).to(device)
                in_len = enc["input_ids"].shape[1]
                gen = model.generate(
                    **enc,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=tok.pad_token_id,
                )
                for row_idx in range(gen.shape[0]):
                    gen_ids = gen[row_idx, in_len:]
                    non_pad = (gen_ids != tok.pad_token_id).nonzero(as_tuple=False)
                    if len(non_pad) > 0:
                        gen_ids = gen_ids[: int(non_pad[-1].item()) + 1]
                    n_tok = int(gen_ids.shape[0])
                    hit_eos = n_tok > 0 and int(gen_ids[-1].item()) in eos_set
                    truncated = (n_tok >= max_new_tokens) and (not hit_eos)
                    raw_text = tok.decode(gen_ids, skip_special_tokens=False)
                    clean_text = tok.decode(gen_ids, skip_special_tokens=True).strip()
                    leak = any(st in raw_text for st in STREAM_TOKENS)
                    outputs.append(
                        {
                            "raw": raw_text,
                            "clean": clean_text,
                            "n_tokens": n_tok,
                            "truncated": truncated,
                            "leak": leak,
                        }
                    )
    finally:
        tok.padding_side = orig_padding
    return outputs


def eval_mmlu(model: Any, processor: Any, items: list[dict[str, Any]]) -> dict[str, Any]:
    tok = processor.tokenizer
    prompts = [
        tok.apply_chat_template(
            [
                {
                    "role": "user",
                    "content": (
                        f"Question: {row['question']}\n"
                        f"A. {row['choices'][0]}\nB. {row['choices'][1]}\n"
                        f"C. {row['choices'][2]}\nD. {row['choices'][3]}\n\n"
                        "Reply with only the single letter of the correct answer (A, B, C, or D)."
                    ),
                }
            ],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        for row in items
    ]
    outs = batched_generate(model, tok, prompts, max_new_tokens=32, batch_size=40)
    correct = sum(1 for row, out in zip(items, outs, strict=True) if _extract_mmlu_letter(out["clean"]) == LETTERS[int(row["answer"])])
    leaks = sum(1 for out in outs if out["leak"])
    truncated = sum(1 for out in outs if out["truncated"])
    return {
        "n": len(items),
        "correct": correct,
        "accuracy": round(correct / max(1, len(items)), 4),
        "stream_leaks": leaks,
        "truncated": truncated,
        "avg_tokens": round(sum(o["n_tokens"] for o in outs) / max(1, len(outs)), 1),
    }


def eval_gsm8k(model: Any, processor: Any, items: list[dict[str, Any]]) -> dict[str, Any]:
    tok = processor.tokenizer
    prompts = [
        tok.apply_chat_template(
            [
                {
                    "role": "user",
                    "content": (
                        "Solve this math problem step by step. "
                        "End your response with '#### <final number>'.\n\n"
                        f"{row['question']}"
                    ),
                }
            ],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        for row in items
    ]
    outs = batched_generate(model, tok, prompts, max_new_tokens=1024, batch_size=25)
    correct = 0
    for row, out in zip(items, outs, strict=True):
        gold = _extract_gsm_num(row["answer"])
        pred = _extract_gsm_num(out["clean"])
        if gold is not None and pred is not None and gold == pred:
            correct += 1
    return {
        "n": len(items),
        "correct": correct,
        "accuracy": round(correct / max(1, len(items)), 4),
        "stream_leaks": sum(1 for out in outs if out["leak"]),
        "truncated": sum(1 for out in outs if out["truncated"]),
        "avg_tokens": round(sum(o["n_tokens"] for o in outs) / max(1, len(outs)), 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Neutral MMLU-200 + GSM8K-100 capability preservation eval.")
    parser.add_argument("--tag", default="v17_sft")
    parser.add_argument("--adapter", default="", help="HF repo ID or comma-separated local adapter paths (empty = Base Gemma-4)")
    parser.add_argument("--n_mmlu", type=int, default=200)
    parser.add_argument("--n_gsm8k", type=int, default=100)
    parser.add_argument("--out", default="", help="Optional path outside repo to write JSON report")
    args = parser.parse_args()

    from competition.audio_sft.eval_holistic_local import _load_model_and_processor, _resolve_adapter_paths

    t0 = time.monotonic()
    mmlu_items, gsm_items = load_neutral_sets(n_mmlu=args.n_mmlu, n_gsm8k=args.n_gsm8k)
    adapter_paths = _resolve_adapter_paths(args.adapter)
    model, processor = _load_model_and_processor(adapter_paths)

    report = {
        "tag": args.tag,
        "adapter": args.adapter,
        "resolved_adapters": adapter_paths,
        "mmlu": eval_mmlu(model, processor, mmlu_items),
        "gsm8k": eval_gsm8k(model, processor, gsm_items),
        "wall_s": round(time.monotonic() - t0, 1),
    }
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
