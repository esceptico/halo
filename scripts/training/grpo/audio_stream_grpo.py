#!/usr/bin/env python
# ruff: noqa: E402
"""Native Halo on-policy Audio-Stream GRPO training entrypoint."""

import logging
import sys
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import torch
from peft import PeftModel
from trl import SFTConfig

from halo.configs.grpo_audio_stream import AudioStreamGRPOScriptArguments
from halo.configs.parallelism_arguments import ParallelismArguments
from halo.configs.script_arguments import ModelArguments
from halo.data.audio_stream import AudioStreamDataset, load_audio_stream_records
from halo.entrypoints.data_setup import disable_trl_dataset_prep
from halo.entrypoints.model_setup import (
    apply_max_length,
    apply_text_path_padding_side,
    install_resolved_tokenizer,
    load_policy_model,
    log_model_info,
)
from halo.entrypoints.script import (
    configure_balancing_and_build_callbacks,
    distributed_trainer_kwargs,
    init_training_script,
    parse_script_args,
    run_trainer,
    with_distributed_teardown,
)
from halo.model_loading.parallel.peft_setup import configure_adapter_training
from halo.runtime.collectives import barrier
from halo.runtime.ranks import is_global_main_process
from halo.trainers.grpo.audio_stream_grpo import AudioStreamGRPOTrainer

logger = logging.getLogger(__name__)


def _resolve_adapter_dir(raw_path: str) -> str:
    root = Path(raw_path)
    if (root / "adapter_config.json").is_file():
        return str(root)
    candidates = sorted(
        (p for p in root.glob("checkpoint-*") if (p / "adapter_config.json").is_file()),
        key=lambda p: int(p.name.split("-", 1)[1]) if p.name.split("-", 1)[1].isdigit() else -1,
    )
    if not candidates:
        raise FileNotFoundError(f"No adapter_config.json found in {root} or its checkpoint-* subdirectories.")
    return str(candidates[-1])


def _collate_record_index(examples: list[dict[str, int]]) -> dict[str, torch.Tensor]:
    return {"record_index": torch.tensor([int(ex["record_index"]) for ex in examples], dtype=torch.long)}


def _reject_unsupported_options(args, sft_config, model_config, dist_args) -> None:
    requirements = {
        "use_peft: true (disable_adapter recovers the frozen SFT reference policy)": model_config.use_peft,
        "per_device_train_batch_size: 1 (streaming GRPO rolls out one clip group per micro-step)": (
            sft_config.per_device_train_batch_size == 1
        ),
        "packing off": not sft_config.packing,
        "padding_free off": not sft_config.padding_free,
        "use_liger_kernel off": not sft_config.use_liger_kernel,
        "context_parallel_size: 1": dist_args.context_parallel_size == 1,
        "pipeline_parallel_size: 1": dist_args.pipeline_parallel_size == 1,
        "text_only_model off": not args.text_only_model,
    }
    unmet = [req for req, met in requirements.items() if not met]
    if unmet:
        raise ValueError("audio_stream_grpo needs: " + "; ".join(unmet) + ".")


def main():
    args, sft_config, model_config, dist_args = parse_script_args(
        AudioStreamGRPOScriptArguments, SFTConfig, ModelArguments, ParallelismArguments
    )
    _reject_unsupported_options(args, sft_config, model_config, dist_args)

    context = init_training_script(
        args,
        sft_config,
        model_config,
        dist_args,
        script_prefix="audio-stream-grpo",
        trainer_cls=AudioStreamGRPOTrainer,
    )
    parallelism_config = context.parallelism_config

    rl_records = load_audio_stream_records(args.dataset)
    audio_rl_records = [r for r in rl_records if r.get("modality") != "plain_text"]
    if not audio_rl_records:
        raise ValueError("audio_stream_grpo dataset contains no audio-stream RL records.")
    plain_anchors = load_audio_stream_records(args.plain_anchor_dataset) if args.plain_anchor_dataset else []
    train_dataset = AudioStreamDataset(audio_rl_records)
    if is_global_main_process():
        logger.info(
            "Loaded %d RL audio clips and %d plain-text anchors for native Halo AudioStreamGRPO.",
            len(train_dataset),
            len(plain_anchors),
        )

    policy = load_policy_model(
        context,
        sft_config,
        model_config,
        args,
        vlm_run=True,
        attn_default="sdpa",
    )
    model = policy.model
    if args.base_adapter_path:
        for raw_adapter in [p.strip() for p in args.base_adapter_path.split(",") if p.strip()]:
            adapter_dir = _resolve_adapter_dir(raw_adapter)
            if is_global_main_process():
                logger.info("Merging SFT reference adapter %s into base weights as pi_ref.", adapter_dir)
            model = PeftModel.from_pretrained(model, adapter_dir).merge_and_unload()

    tokenizer = apply_max_length(sft_config, args, model, policy.tokenizer)
    processing_class = install_resolved_tokenizer(policy.processing_class, tokenizer)
    apply_text_path_padding_side(tokenizer, vlm_run=True)

    peft_config = configure_adapter_training(args, model, model_config, "CAUSAL_LM")
    log_model_info(model, tokenizer)

    callbacks = configure_balancing_and_build_callbacks(
        args, sft_config, model, context, multimodal_rows=True
    )
    disable_trl_dataset_prep(sft_config)
    barrier()

    trainer = AudioStreamGRPOTrainer(
        model=model,
        args=sft_config,
        train_dataset=train_dataset,
        eval_dataset=None,
        processing_class=processing_class,
        peft_config=peft_config,
        data_collator=_collate_record_index,
        callbacks=callbacks,
        records=train_dataset.records,
        plain_anchor_records=plain_anchors,
        num_generations=args.num_generations,
        rollout_temperature=args.rollout_temperature,
        neg_rollout_temperature=args.neg_rollout_temperature,
        action_projected=args.action_projected,
        use_semantic_judge=args.use_semantic_judge,
        max_new_tokens_per_tick=args.max_new_tokens_per_tick,
        clip_epsilon=args.clip_epsilon,
        clip_epsilon_high=args.clip_epsilon_high,
        kl_beta=args.kl_beta,
        advantage_std_floor=args.advantage_std_floor,
        wait_token_weight=args.wait_token_weight,
        sft_anchor_weight=args.sft_anchor_weight,
        anchor_interval=args.anchor_interval,
        max_resample_attempts=args.max_resample_attempts,
        parity_check_on_start=args.parity_check_on_start,
        wait_token=args.audio_stream_wait_token,
        say_token=args.audio_stream_say_token,
        **distributed_trainer_kwargs(args, parallelism_config, dataset_presharded=False),
    )
    run_trainer(trainer, context, method_name="AudioStreamGRPO", extra_start_log=["modality: audio_stream"])


if __name__ == "__main__":
    with_distributed_teardown(main)()
