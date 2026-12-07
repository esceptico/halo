"""Weighted-loss stripped-wrapper 200 ms streaming SFT trainer for Gemma 4 12B.

Trains LoRA adapters on `google/gemma-4-12B-it` directly over continuous 200 ms raw-audio
streams compiled by `stream_compiler.py`, keeping every tick supervised with per-token
loss weights (`wait_weight` on `.` wait ticks vs `1.0` on `<say>` / `<delegate>` actions).
"""

# ruff: noqa: T201
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForImageTextToText, AutoProcessor, get_cosine_schedule_with_warmup

from competition.audio_sft.stream_compiler import (
    AUDIO_TOKEN_ID,
    NATIVE_STREAM_FORMAT,
    SINGLE_TOOL_STREAM_FORMAT,
    build_stream_prefix_ids,
    build_stream_sequence,
    build_text_replay_sequence,
    iter_stream_audio,
    resolve_stream_special_ids,
    verify_native_tool_tokenizer,
)
from competition.audio_sft.trackio_live import DEFAULT_PROJECT, METRIC_NAMES, LiveTrackioLogger


def compute_weighted_lm_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    loss_weights: torch.Tensor,
    is_wait_mask: torch.Tensor | None = None,
    is_action_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, float, float]:
    """Compute per-token weighted causal LM cross-entropy loss plus wait/action diagnostics."""
    shift_logits = logits[..., :-1, :].contiguous()
    shift_labels = labels[..., 1:].contiguous()
    shift_weights = loss_weights[..., 1:].contiguous()

    per_tok = F.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)).float(),
        shift_labels.view(-1),
        ignore_index=-100,
        reduction="none",
    ).view_as(shift_labels)

    valid = (shift_labels != -100)
    active_w = shift_weights.float() * valid.float()
    denom = active_w.sum().clamp_min(1e-6)
    loss = (per_tok * active_w).sum() / denom

    wait_loss_val = float("nan")
    action_loss_val = float("nan")
    with torch.no_grad():
        if is_wait_mask is not None:
            wm = is_wait_mask[..., 1:] & valid
            if wm.any():
                wait_loss_val = float(per_tok[wm].mean().item())
        if is_action_mask is not None:
            am = is_action_mask[..., 1:] & valid
            if am.any():
                action_loss_val = float(per_tok[am].mean().item())

    return loss, wait_loss_val, action_loss_val


def prepare_dataset(
    meta_path: Path,
    processor: Any,
    wait_weight: float,
    action_weight: float,
) -> list[dict[str, Any]]:
    """Pre-compile all training clips and verify 1:1 audio-token to feature-frame alignment."""
    records = [
        json.loads(line)
        for line in meta_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    fe = processor.feature_extractor
    wait_id, nl_id = resolve_stream_special_ids(processor.tokenizer)
    native_formats = (NATIVE_STREAM_FORMAT, SINGLE_TOOL_STREAM_FORMAT)
    if any(rec.get("stream_format") in native_formats for rec in records):
        print(f"Native Gemma 4 tool tokenizer: {verify_native_tool_tokenizer(processor.tokenizer)}", flush=True)
    prefix_cache: dict[tuple[str, bool, bool], list[int]] = {}
    examples: list[dict[str, Any]] = []
    t_prep = time.time()

    for idx, rec in enumerate(records, start=1):
        sys_prompt = str(rec["system_prompt"])
        fmt = rec.get("stream_format")
        single_tool = fmt == SINGLE_TOOL_STREAM_FORMAT
        native = fmt in native_formats
        audio_args = {}
        if rec.get("modality") == "text":
            if not native:
                raise ValueError("Text replay requires native stream format")
            seq = build_text_replay_sequence(rec, processor, action_weight=action_weight)
        else:
            cache_key = (sys_prompt, native, single_tool)
            if cache_key not in prefix_cache:
                prefix_cache[cache_key] = build_stream_prefix_ids(
                    processor, sys_prompt, native=native, single_tool=single_tool
                )
            seq = build_stream_sequence(
                rec,
                processor.tokenizer,
                prefix_ids=prefix_cache[cache_key],
                wait_token_id=wait_id,
                newline_token_id=nl_id,
                audio_token_id=AUDIO_TOKEN_ID,
                wait_weight=wait_weight,
                action_weight=action_weight,
            )
            pcm = np.asarray(list(iter_stream_audio(rec)), dtype=np.float32).reshape(-1)
            fe_out = fe([pcm], sampling_rate=16_000, return_tensors="pt")
            audio_args = {k: fe_out[k] for k in ("input_features", "input_features_mask")}
            n_frames = int(audio_args["input_features_mask"].sum().item())
            if n_frames != seq["n_audio_tokens"]:
                raise AssertionError(
                    f"Clip {rec['clip_id']}: audio tokens ({seq['n_audio_tokens']}) != "
                    f"input_features valid frames ({n_frames})"
                )

        examples.append(
            {
                "clip_id": rec["clip_id"],
                "slice": rec["slice"],
                "input_ids": torch.tensor([seq["input_ids"]], dtype=torch.long),
                "labels": torch.tensor([seq["labels"]], dtype=torch.long),
                "loss_weights": torch.tensor([seq["loss_weights"]], dtype=torch.float32),
                "mm_token_type_ids": torch.tensor([seq["mm_token_type_ids"]], dtype=torch.long),
                "is_wait_mask": torch.tensor([seq["is_wait_mask"]], dtype=torch.bool),
                "is_action_mask": torch.tensor([seq["is_action_mask"]], dtype=torch.bool),
                "audio_args": audio_args,
                "n_wait_tokens": seq["n_wait_tokens"],
                "n_action_tokens": seq["n_action_tokens"],
            }
        )
        if idx % 1000 == 0 or idx == len(records):
            print(f"  [prepare] {idx}/{len(records)} rows ({time.time() - t_prep:.1f}s)", flush=True)

    return examples


def configure_trackio(args: argparse.Namespace) -> LiveTrackioLogger | None:
    """Create a logger only for explicitly opted-in training runs."""
    if getattr(args, "report_to", "none") != "trackio":
        return None
    space_id = getattr(args, "trackio_space_id", None) or os.getenv("TRACKIO_SPACE_ID")
    token = os.getenv("HF_WRITE_TOKEN") or os.getenv("HF_TOKEN")
    if not space_id or not token:
        raise ValueError("Trackio reporting requires a Space ID and HF_TOKEN or HF_WRITE_TOKEN")
    return LiveTrackioLogger(
        space_id,
        DEFAULT_PROJECT,
        getattr(args, "trackio_run_name", None) or Path(args.output_dir).name,
        {
            "model_id": args.model_id,
            "epochs": args.epochs,
            "grad_accum": args.grad_accum,
            "wait_weight": args.wait_weight,
            "lora_r": args.lora_r,
            "lr": args.lr,
        },
        token=token,
    )


def train(args: argparse.Namespace) -> dict[str, Any]:
    trackio = configure_trackio(args)
    t0 = time.time()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    revision = getattr(args, "model_revision", None)
    processor = AutoProcessor.from_pretrained(args.model_id, revision=revision)
    examples = prepare_dataset(
        Path(args.train_meta),
        processor,
        wait_weight=args.wait_weight,
        action_weight=args.action_weight,
    )
    avg_len = sum(ex["input_ids"].shape[1] for ex in examples) / max(1, len(examples))
    tot_waits = sum(ex["n_wait_tokens"] for ex in examples)
    tot_actions = sum(ex["n_action_tokens"] for ex in examples)
    print(
        f"Prepared {len(examples)} streaming train clips: avg_seq_len={avg_len:.1f}, "
        f"total_wait_toks={tot_waits}, total_action_toks={tot_actions}, "
        f"wait_weight={args.wait_weight}",
        flush=True,
    )

    model = AutoModelForImageTextToText.from_pretrained(
        args.model_id,
        revision=revision,
        dtype=torch.bfloat16,
        device_map="cuda:0",
        attn_implementation="sdpa",
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()
    model.train()

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    steps_per_epoch = math.ceil(len(examples) / args.grad_accum)
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = max(1, int(round(total_steps * args.warmup_ratio)))
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
    )
    print(
        f"Training for {args.epochs} epochs ({total_steps} opt steps, warmup={warmup_steps}, "
        f"grad_accum={args.grad_accum}, lr={args.lr})",
        flush=True,
    )

    device = torch.device("cuda:0")
    global_step = 0
    history: list[dict[str, Any]] = []
    optimizer.zero_grad(set_to_none=True)

    for epoch in range(1, args.epochs + 1):
        rng = random.Random(args.seed + epoch)
        order = list(range(len(examples)))
        rng.shuffle(order)

        ep_losses: list[float] = []
        ep_wait_losses: list[float] = []
        ep_action_losses: list[float] = []

        accum_loss = 0.0
        accum_wait: list[float] = []
        accum_act: list[float] = []
        micro_in_step = 0

        for idx_in_ep, ex_idx in enumerate(order, start=1):
            ex = examples[ex_idx]
            input_ids = ex["input_ids"].to(device)
            labels = ex["labels"].to(device)
            loss_weights = ex["loss_weights"].to(device)
            mm_token_type_ids = ex["mm_token_type_ids"].to(device)
            is_wait_mask = ex["is_wait_mask"].to(device)
            is_action_mask = ex["is_action_mask"].to(device)
            audio_args = {
                key: value.to(device, dtype=torch.bfloat16) if key == "input_features" else value.to(device)
                for key, value in ex["audio_args"].items()
            }
            attention_mask = torch.ones_like(input_ids)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                mm_token_type_ids=mm_token_type_ids,
                **audio_args,
                use_cache=False,
            )
            loss, w_loss, a_loss = compute_weighted_lm_loss(
                outputs.logits,
                labels,
                loss_weights,
                is_wait_mask=is_wait_mask,
                is_action_mask=is_action_mask,
            )

            is_last_micro = idx_in_ep == len(order)
            group_start = ((idx_in_ep - 1) // args.grad_accum) * args.grad_accum
            denom_accum = min(args.grad_accum, len(order) - group_start)
            (loss / denom_accum).backward()

            lv = float(loss.item())
            accum_loss += lv
            ep_losses.append(lv)
            if not math.isnan(w_loss):
                accum_wait.append(w_loss)
                ep_wait_losses.append(w_loss)
            if not math.isnan(a_loss):
                accum_act.append(a_loss)
                ep_action_losses.append(a_loss)
            micro_in_step += 1

            if micro_in_step == args.grad_accum or is_last_micro:
                grad_norm = float(
                    torch.nn.utils.clip_grad_norm_(
                        [p for p in model.parameters() if p.requires_grad], args.max_grad_norm
                    ).item()
                )
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                step_loss = accum_loss / micro_in_step
                step_wait = sum(accum_wait) / len(accum_wait) if accum_wait else float("nan")
                step_act = sum(accum_act) / len(accum_act) if accum_act else float("nan")
                cur_lr = float(scheduler.get_last_lr()[0])

                rec_log = {
                    "step": global_step,
                    "epoch": epoch,
                    "loss": round(step_loss, 4),
                    "wait_loss": round(step_wait, 4) if not math.isnan(step_wait) else None,
                    "action_loss": round(step_act, 4) if not math.isnan(step_act) else None,
                    "grad_norm": round(grad_norm, 4),
                    "lr": round(cur_lr, 7),
                    "elapsed_s": round(time.time() - t0, 1),
                }
                rec_log.update({
                    "train/loss": step_loss,
                    "train/wait_loss": step_wait if math.isfinite(step_wait) else None,
                    "train/act_loss": step_act if math.isfinite(step_act) else None,
                    "train/grad_norm": grad_norm,
                    "train/lr": cur_lr,
                })
                history.append(rec_log)
                if trackio is not None:
                    trackio.log(global_step, {key: rec_log[key] for key in METRIC_NAMES})
                if global_step == 1 or global_step % 5 == 0 or global_step == total_steps:
                    print(
                        f"  step {global_step:3d}/{total_steps} (ep {epoch}) | "
                        f"loss={rec_log['loss']:.4f} wait={rec_log['wait_loss']} "
                        f"act={rec_log['action_loss']} gnorm={rec_log['grad_norm']:.3f} "
                        f"lr={rec_log['lr']:.2e} ({rec_log['elapsed_s']}s)",
                        flush=True,
                    )
                accum_loss = 0.0
                accum_wait = []
                accum_act = []
                micro_in_step = 0

        print(
            f"=== Epoch {epoch}/{args.epochs} complete: "
            f"mean_loss={sum(ep_losses)/len(ep_losses):.4f} "
            f"mean_wait={sum(ep_wait_losses)/len(ep_wait_losses):.4f} "
            f"mean_act={sum(ep_action_losses)/len(ep_action_losses):.4f} "
            f"({time.time() - t0:.1f}s) ===",
            flush=True,
        )

    if trackio is not None:
        trackio.flush(force=True)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_dir))
    metrics = {
        "model_id": args.model_id,
        "output_dir": str(out_dir),
        "wall_s": round(time.time() - t0, 1),
        "epochs": args.epochs,
        "total_steps": global_step,
        "lr": args.lr,
        "wait_weight": args.wait_weight,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "n_train_clips": sum(bool(ex["audio_args"]) for ex in examples),
        "n_train_text_rows": sum(not ex["audio_args"] for ex in examples),
        "initial_loss": history[0]["loss"] if history else None,
        "final_loss": history[-1]["loss"] if history else None,
        "final_wait_loss": history[-1]["wait_loss"] if history else None,
        "final_action_loss": history[-1]["action_loss"] if history else None,
        "trackio": (
            {"space_id": trackio.space_id, "steps_acknowledged": trackio.sent} if trackio is not None else None
        ),
        "history": history,
    }
    (out_dir / "train_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(
        f"Saved LoRA adapter to {out_dir} in {metrics['wall_s']}s "
        f"(loss {metrics['initial_loss']} -> {metrics['final_loss']})",
        flush=True,
    )
    return metrics


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stripped-wrapper 200 ms streaming SFT trainer.")
    p.add_argument("--model-id", default="google/gemma-4-12B-it")
    p.add_argument("--model-revision")
    p.add_argument("--train-meta", default="/mnt/data/halo_audio_v1/train_meta.jsonl")
    p.add_argument(
        "--output-dir", default="/mnt/data/halo_audio_v1/checkpoints/gemma4-12b-audio-sft-v3-stream"
    )
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--lr", type=float, default=1.5e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--warmup-ratio", type=float, default=0.08)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--wait-weight", type=float, default=0.2)
    p.add_argument("--action-weight", type=float, default=1.0)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--report_to", choices=("none", "trackio"), default="none")
    p.add_argument("--trackio-space-id", help="Private owner/space ID (defaults to TRACKIO_SPACE_ID)")
    p.add_argument("--trackio-run-name", help="Trackio run name (defaults to the output directory name)")
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
