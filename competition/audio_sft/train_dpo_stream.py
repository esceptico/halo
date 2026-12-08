"""Tick-boundary Streaming DPO + SFT-anchor calibrator for Gemma 4 12B (`dpo_v7_stream`).

Starts from the merged `sft_v6_stream` checkpoint (which acts as the exact frozen reference
policy pi_ref via `model.disable_adapter()`) and trains a compact LoRA adapter on top using:
1. Exact 1-token tick-boundary DPO loss on TimeSpeak pre-target countdown ticks, online-mined
   hard-negative conversational ticks, and positive trigger ticks.
2. Weighted SFT NLL anchor over audio + text replay rows to preserve factual QA & single-tool syntax.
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
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForImageTextToText, AutoProcessor, get_cosine_schedule_with_warmup

from competition.audio_sft.dpo_pairs import (
    DEFAULT_DPO_QUOTAS,
    TickPreference,
    build_static_tick_preferences,
    mine_hard_wait_preferences,
    select_stratified_dpo_records,
)
from competition.audio_sft.stream_compiler import (
    AUDIO_TOKEN_ID,
    CALL_OPEN,
    SINGLE_TOOL_STREAM_FORMAT,
    build_stream_prefix_ids,
    build_stream_sequence,
    build_text_replay_sequence,
    iter_stream_audio,
    resolve_stream_special_ids,
    verify_native_tool_tokenizer,
)
from competition.audio_sft.trackio_live import DEFAULT_PROJECT, LiveTrackioLogger
from competition.audio_sft.train_sft_stream import compute_weighted_lm_loss


def resolve_dpo_action_ids(tokenizer: Any) -> tuple[int, int, int, int]:
    """Resolve and verify pairwise-distinct (wait_id, nl_id, say_start_id, call_open_id)."""
    wait_id, nl_id = resolve_stream_special_ids(tokenizer)
    say_ids = tokenizer.encode("<say> Hello", add_special_tokens=False)
    say_ids_alt = tokenizer.encode("<say> 42", add_special_tokens=False)
    call_ids = tokenizer.encode(CALL_OPEN, add_special_tokens=False)
    if not say_ids or say_ids[0] != say_ids_alt[0]:
        raise ValueError(f"Unstable <say> opening token ID: {say_ids[:3]} vs {say_ids_alt[:3]}")
    if len(call_ids) != 1:
        raise ValueError(f"Expected single token for {CALL_OPEN}, got {call_ids}")
    say_start_id = int(say_ids[0])
    call_open_id = int(call_ids[0])
    if len({wait_id, nl_id, say_start_id, call_open_id}) != 4:
        raise ValueError(
            f"Decision token IDs must be distinct: wait={wait_id}, nl={nl_id}, say={say_start_id}, call={call_open_id}"
        )
    return wait_id, nl_id, say_start_id, call_open_id


def compute_tick_dpo_loss(
    policy_logits: torch.Tensor,
    ref_logits: torch.Tensor,
    prefs: list[TickPreference],
    *,
    beta: float,
) -> tuple[torch.Tensor, float, float]:
    """Compute weighted exact tick-boundary DPO loss, mean reward margin, and pref accuracy.

    At a single token decision step, log pi(y_w|x) - log pi(y_l|x) equals z[y_w] - z[y_l]
    identically because log Z cancels.
    """
    if not prefs:
        zero = policy_logits.new_zeros((), dtype=torch.float32)
        return zero, float("nan"), float("nan")

    device = policy_logits.device
    l_idx = torch.tensor([p.logit_idx for p in prefs], dtype=torch.long, device=device)
    chosen = torch.tensor([p.chosen_id for p in prefs], dtype=torch.long, device=device)
    rejected = torch.tensor([p.rejected_id for p in prefs], dtype=torch.long, device=device)
    weights = torch.tensor([p.weight for p in prefs], dtype=torch.float32, device=device)

    pol_w = policy_logits[0, l_idx, chosen].float()
    pol_l = policy_logits[0, l_idx, rejected].float()
    ref_w = ref_logits[0, l_idx, chosen].float()
    ref_l = ref_logits[0, l_idx, rejected].float()

    delta_pol = pol_w - pol_l
    delta_ref = ref_w - ref_l
    margins = beta * (delta_pol - delta_ref)
    per_pair = -F.logsigmoid(margins)
    loss = (per_pair * weights).sum() / weights.sum().clamp_min(1e-6)

    with torch.no_grad():
        mean_margin = float((delta_pol - delta_ref).mean().item())
        pref_acc = float((delta_pol > 0.0).float().mean().item())
    return loss, mean_margin, pref_acc


def prepare_dpo_dataset(
    meta_path: Path,
    processor: Any,
    *,
    wait_weight: float,
    action_weight: float,
    quotas: dict[str, int] | None = None,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], tuple[int, int, int, int]]:
    """Sample stratified v4 train rows and compile streaming sequences + static tick prefs."""
    all_records = [
        json.loads(line)
        for line in meta_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    selected = select_stratified_dpo_records(all_records, quotas=quotas or DEFAULT_DPO_QUOTAS, seed=seed)
    token_ids = verify_native_tool_tokenizer(processor.tokenizer)
    print(f"Native Gemma 4 tool tokenizer (DPO v7): {token_ids}", flush=True)
    wait_id, nl_id, say_start_id, call_open_id = resolve_dpo_action_ids(processor.tokenizer)
    print(
        f"DPO decision IDs: wait={wait_id}, nl={nl_id}, say_start={say_start_id}, call_open={call_open_id}",
        flush=True,
    )

    fe = processor.feature_extractor
    prefix_cache: dict[str, list[int]] = {}
    examples: list[dict[str, Any]] = []
    t_prep = time.time()

    for idx, rec in enumerate(selected, start=1):
        if rec.get("stream_format") != SINGLE_TOOL_STREAM_FORMAT:
            raise ValueError(f"Expected single-tool v4 format, got {rec.get('stream_format')!r} on {rec['clip_id']}")
        sys_prompt = str(rec["system_prompt"])
        if rec.get("modality") == "text":
            seq = build_text_replay_sequence(rec, processor, action_weight=action_weight)
            examples.append(
                {
                    "clip_id": rec["clip_id"],
                    "slice": rec["slice"],
                    "modality": "text",
                    "input_ids": torch.tensor([seq["input_ids"]], dtype=torch.long),
                    "labels": torch.tensor([seq["labels"]], dtype=torch.long),
                    "loss_weights": torch.tensor([seq["loss_weights"]], dtype=torch.float32),
                    "mm_token_type_ids": torch.tensor([seq["mm_token_type_ids"]], dtype=torch.long),
                    "is_wait_mask": torch.tensor([seq["is_wait_mask"]], dtype=torch.bool),
                    "is_action_mask": torch.tensor([seq["is_action_mask"]], dtype=torch.bool),
                    "audio_args": {},
                    "tick_positions": [],
                    "static_prefs": [],
                    "mine_wait_ticks": [],
                }
            )
        else:
            if sys_prompt not in prefix_cache:
                prefix_cache[sys_prompt] = build_stream_prefix_ids(
                    processor, sys_prompt, native=True, single_tool=True
                )
            seq = build_stream_sequence(
                rec,
                processor.tokenizer,
                prefix_ids=prefix_cache[sys_prompt],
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
                    f"Clip {rec['clip_id']}: audio tokens ({seq['n_audio_tokens']}) != frames ({n_frames})"
                )
            static_prefs, mine_wait_ticks = build_static_tick_preferences(
                rec,
                seq["tick_positions"],
                wait_id=wait_id,
                say_start_id=say_start_id,
                call_open_id=call_open_id,
            )
            examples.append(
                {
                    "clip_id": rec["clip_id"],
                    "slice": rec["slice"],
                    "modality": "audio",
                    "input_ids": torch.tensor([seq["input_ids"]], dtype=torch.long),
                    "labels": torch.tensor([seq["labels"]], dtype=torch.long),
                    "loss_weights": torch.tensor([seq["loss_weights"]], dtype=torch.float32),
                    "mm_token_type_ids": torch.tensor([seq["mm_token_type_ids"]], dtype=torch.long),
                    "is_wait_mask": torch.tensor([seq["is_wait_mask"]], dtype=torch.bool),
                    "is_action_mask": torch.tensor([seq["is_action_mask"]], dtype=torch.bool),
                    "audio_args": audio_args,
                    "tick_positions": seq["tick_positions"],
                    "static_prefs": static_prefs,
                    "mine_wait_ticks": mine_wait_ticks,
                }
            )
        if idx % 500 == 0 or idx == len(selected):
            print(f"  [dpo prepare] {idx}/{len(selected)} rows ({time.time() - t_prep:.1f}s)", flush=True)

    return examples, (wait_id, nl_id, say_start_id, call_open_id)


def train_dpo(args: argparse.Namespace) -> dict[str, Any]:
    """Run tick-boundary DPO + SFT anchor calibration on top of merged `base_adapter`."""
    t0 = time.time()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    trackio = None
    if getattr(args, "report_to", "none") == "trackio":
        space_id = args.trackio_space_id
        token = os.getenv("HF_WRITE_TOKEN") or os.getenv("HF_TOKEN")
        if not space_id or not token:
            raise ValueError("Trackio reporting requires trackio_space_id and HF token")
        trackio = LiveTrackioLogger(
            space_id,
            DEFAULT_PROJECT,
            args.trackio_run_name,
            {
                "model_id": args.model_id,
                "base_adapter": str(args.base_adapter),
                "epochs": args.epochs,
                "grad_accum": args.grad_accum,
                "lr": args.lr,
                "beta": args.beta,
                "sft_anchor_weight": args.sft_anchor_weight,
                "wait_weight": args.wait_weight,
                "lora_r": args.lora_r,
            },
            token=token,
        )

    processor = AutoProcessor.from_pretrained(args.model_id, revision=args.model_revision)
    examples, (wait_id, _nl_id, say_start_id, call_open_id) = prepare_dpo_dataset(
        Path(args.train_meta),
        processor,
        wait_weight=args.wait_weight,
        action_weight=args.action_weight,
        seed=args.seed,
    )
    n_audio = sum(ex["modality"] == "audio" for ex in examples)
    n_text = sum(ex["modality"] == "text" for ex in examples)
    print(
        f"Prepared {len(examples)} DPO rows ({n_audio} audio, {n_text} text replay), "
        f"beta={args.beta}, sft_anchor={args.sft_anchor_weight}, wait_weight={args.wait_weight}",
        flush=True,
    )

    # Load base Gemma 4 and merge sft_v6_stream -> exact frozen reference policy pi_ref!
    model = AutoModelForImageTextToText.from_pretrained(
        args.model_id,
        revision=args.model_revision,
        dtype=torch.bfloat16,
        device_map="cuda:0",
        attn_implementation="sdpa",
    )
    print(f"Merging reference adapter {args.base_adapter} into base weights as pi_ref...", flush=True)
    model = PeftModel.from_pretrained(model, str(args.base_adapter)).merge_and_unload()
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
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
        f"DPO calibration for {args.epochs} epoch(s) ({total_steps} opt steps, warmup={warmup_steps}, "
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

        accum_total = 0.0
        accum_dpo: list[float] = []
        accum_sft: list[float] = []
        accum_margin: list[float] = []
        accum_acc: list[float] = []
        micro_in_step = 0

        for idx_in_ep, ex_idx in enumerate(order, start=1):
            ex = examples[ex_idx]
            input_ids = ex["input_ids"].to(device)
            labels = ex["labels"].to(device)
            loss_weights = ex["loss_weights"].to(device)
            mm_token_type_ids = ex["mm_token_type_ids"].to(device)
            is_wait_mask = ex["is_wait_mask"].to(device)
            is_action_mask = ex["is_action_mask"].to(device)

            fwd_kwargs: dict[str, Any] = {
                "input_ids": input_ids,
                "mm_token_type_ids": mm_token_type_ids,
                "use_cache": False,
            }
            for k, v in ex["audio_args"].items():
                fwd_kwargs[k] = v.to(device)

            if ex["modality"] == "audio":
                # 1. Frozen reference logits (exact sft_v6_stream via disable_adapter)
                with torch.no_grad(), model.disable_adapter():
                    ref_logits = model(**fwd_kwargs).logits

                # 2. Online hard-negative mining on wait ticks using reference logits
                mined = []
                if ex["mine_wait_ticks"]:
                    ref_w = ref_logits[0, :, wait_id].float().tolist()
                    ref_s = ref_logits[0, :, say_start_id].float().tolist()
                    ref_c = ref_logits[0, :, call_open_id].float().tolist()
                    mined = mine_hard_wait_preferences(
                        ex["slice"],
                        ex["mine_wait_ticks"],
                        ex["tick_positions"],
                        ref_w,
                        ref_s,
                        ref_c,
                        wait_id=wait_id,
                        say_start_id=say_start_id,
                        call_open_id=call_open_id,
                    )
                prefs = list(ex["static_prefs"]) + mined

                # 3. Policy forward + exact tick DPO loss + SFT anchor
                pol_logits = model(**fwd_kwargs).logits
                dpo_loss, margin, acc = compute_tick_dpo_loss(pol_logits, ref_logits, prefs, beta=args.beta)
                sft_loss, _, _ = compute_weighted_lm_loss(
                    pol_logits, labels, loss_weights, is_wait_mask, is_action_mask
                )
                total_loss = dpo_loss + args.sft_anchor_weight * sft_loss
                accum_dpo.append(float(dpo_loss.item()))
                accum_sft.append(float(sft_loss.item()))
                if not math.isnan(margin):
                    accum_margin.append(margin)
                if not math.isnan(acc):
                    accum_acc.append(acc)
            else:
                # Text-only QA replay: pure SFT anchor to keep factual QA sharp
                pol_logits = model(**fwd_kwargs).logits
                sft_loss, _, _ = compute_weighted_lm_loss(
                    pol_logits, labels, loss_weights, is_wait_mask, is_action_mask
                )
                total_loss = (args.sft_anchor_weight * 2.0) * sft_loss
                accum_sft.append(float(sft_loss.item()))

            micro_in_step += 1
            remaining_in_ep = len(order) - idx_in_ep
            is_step_end = (micro_in_step == args.grad_accum) or (remaining_in_ep == 0)
            denom = args.grad_accum if (remaining_in_ep + micro_in_step) >= args.grad_accum else micro_in_step
            (total_loss / denom).backward()
            accum_total += float(total_loss.item()) / denom

            if is_step_end:
                grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm).item())
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                cur_lr = float(scheduler.get_last_lr()[0])
                mean_dpo = float(np.mean(accum_dpo)) if accum_dpo else float("nan")
                mean_sft = float(np.mean(accum_sft)) if accum_sft else float("nan")
                mean_margin = float(np.mean(accum_margin)) if accum_margin else float("nan")
                mean_acc = float(np.mean(accum_acc)) if accum_acc else float("nan")

                rec_row = {
                    "step": global_step,
                    "epoch": epoch,
                    "train/loss": round(accum_total, 5),
                    "train/dpo_loss": round(mean_dpo, 5) if not math.isnan(mean_dpo) else None,
                    "train/sft_loss": round(mean_sft, 5) if not math.isnan(mean_sft) else None,
                    "train/pref_margin": round(mean_margin, 5) if not math.isnan(mean_margin) else None,
                    "train/pref_acc": round(mean_acc, 5) if not math.isnan(mean_acc) else None,
                    "train/grad_norm": round(grad_norm, 4),
                    "train/lr": cur_lr,
                }
                history.append(rec_row)

                if trackio is not None:
                    trackio.log(
                        global_step,
                        {
                            "train/loss": accum_total,
                            "train/wait_loss": mean_dpo if not math.isnan(mean_dpo) else 0.0,
                            "train/action_loss": mean_sft if not math.isnan(mean_sft) else 0.0,
                            "train/grad_norm": grad_norm,
                            "train/lr": cur_lr,
                        },
                    )

                if global_step == 1 or global_step % 10 == 0 or global_step == total_steps:
                    print(
                        f"  step {global_step:3d}/{total_steps} (ep {epoch}) | total={accum_total:.4f} "
                        f"dpo={mean_dpo:.4f} sft={mean_sft:.4f} margin={mean_margin:+.3f} "
                        f"acc={mean_acc:.3f} gnorm={grad_norm:.2f} lr={cur_lr:.2e} ({time.time() - t0:.1f}s)",
                        flush=True,
                    )

                accum_total = 0.0
                accum_dpo = []
                accum_sft = []
                accum_margin = []
                accum_acc = []
                micro_in_step = 0

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_dir))
    processor.save_pretrained(str(out_dir))

    trackio_info = None
    if trackio is not None:
        trackio.flush(force=True)
        trackio_info = {"space_id": trackio.space_id, "steps_acknowledged": trackio.sent}

    metrics = {
        "model_id": args.model_id,
        "base_adapter_path": str(args.base_adapter),
        "output_dir": str(out_dir),
        "wall_s": round(time.time() - t0, 1),
        "epochs": args.epochs,
        "total_steps": global_step,
        "lr": args.lr,
        "beta": args.beta,
        "sft_anchor_weight": args.sft_anchor_weight,
        "wait_weight": args.wait_weight,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "n_train_clips": n_audio,
        "n_train_text_rows": n_text,
        "initial_loss": history[0]["train/loss"] if history else None,
        "final_loss": history[-1]["train/loss"] if history else None,
        "final_dpo_loss": history[-1]["train/dpo_loss"] if history else None,
        "final_sft_loss": history[-1]["train/sft_loss"] if history else None,
        "final_pref_margin": history[-1]["train/pref_margin"] if history else None,
        "final_pref_acc": history[-1]["train/pref_acc"] if history else None,
        "trackio": trackio_info,
        "history": history,
    }
    (out_dir / "train_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics
