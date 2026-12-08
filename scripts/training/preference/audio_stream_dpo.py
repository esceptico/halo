#!/usr/bin/env python
"""Tick-boundary audio-stream DPO calibration through Halo's training spine and AudioStreamDPOTrainer."""

import logging

from peft import PeftModel
from trl import SFTConfig

from halo.configs.parallelism_arguments import ParallelismArguments
from halo.configs.preference import AudioStreamDPOScriptArguments
from halo.configs.script_arguments import ModelArguments
from halo.data.audio_stream import (
    AudioStreamDataset,
    load_audio_stream_records,
    select_stratified_dpo_records,
)
from halo.data.collators.audio_stream import AudioStreamDataCollator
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
from halo.trainers.preference.audio_stream_dpo import AudioStreamDPOTrainer

logger = logging.getLogger(__name__)


def _reject_unsupported_options(args, sft_config, model_config, dist_args) -> None:
    requirements = {
        "use_peft: true (disable_adapter recovers the frozen reference policy)": model_config.use_peft,
        "per_device_train_batch_size: 1 (tick DPO indexes one sequence per micro-batch)": (
            sft_config.per_device_train_batch_size == 1
        ),
        "packing off (audio stream rows cannot be packed)": not sft_config.packing,
        "padding_free off (audio stream rows use padded batches)": not sft_config.padding_free,
        "use_liger_kernel off (tick DPO reads policy and reference logits)": not sft_config.use_liger_kernel,
        "context_parallel_size: 1": dist_args.context_parallel_size == 1,
        "pipeline_parallel_size: 1": dist_args.pipeline_parallel_size == 1,
        "text_only_model off": not args.text_only_model,
    }
    unmet = [requirement for requirement, met in requirements.items() if not met]
    if unmet:
        raise ValueError("audio_stream_dpo needs: " + "; ".join(unmet) + ".")


def main():
    args, sft_config, model_config, dist_args = parse_script_args(
        AudioStreamDPOScriptArguments, SFTConfig, ModelArguments, ParallelismArguments
    )
    _reject_unsupported_options(args, sft_config, model_config, dist_args)

    context = init_training_script(
        args,
        sft_config,
        model_config,
        dist_args,
        script_prefix="audio-stream-dpo",
        trainer_cls=AudioStreamDPOTrainer,
    )
    parallelism_config = context.parallelism_config

    all_records = load_audio_stream_records(args.dataset)
    selected_records = select_stratified_dpo_records(all_records, quotas=args.dpo_quotas, seed=sft_config.seed)
    train_dataset = AudioStreamDataset(selected_records)
    if is_global_main_process():
        logger.info("Selected %d stratified rows for tick-boundary audio-stream DPO.", len(train_dataset))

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
        if is_global_main_process():
            logger.info("Merging reference adapter %s into base weights as pi_ref.", args.base_adapter_path)
        model = PeftModel.from_pretrained(model, args.base_adapter_path).merge_and_unload()

    tokenizer = apply_max_length(sft_config, args, model, policy.tokenizer)
    processing_class = install_resolved_tokenizer(policy.processing_class, tokenizer)
    apply_text_path_padding_side(tokenizer, vlm_run=True)

    peft_config = configure_adapter_training(args, model, model_config, "CAUSAL_LM")
    log_model_info(model, tokenizer)

    collator = AudioStreamDataCollator(
        processing_class,
        records=train_dataset.records,
        max_length=sft_config.max_length,
        include_tick_preferences=True,
        require_single_tool=True,
    )
    callbacks = configure_balancing_and_build_callbacks(
        args, sft_config, model, context, multimodal_rows=True
    )
    disable_trl_dataset_prep(sft_config)
    barrier()

    trainer = AudioStreamDPOTrainer(
        model=model,
        args=sft_config,
        train_dataset=train_dataset,
        eval_dataset=None,
        processing_class=processing_class,
        peft_config=peft_config,
        data_collator=collator,
        callbacks=callbacks,
        dpo_beta=args.dpo_beta,
        sft_anchor_weight=args.sft_anchor_weight,
        wait_weight=args.audio_stream_wait_weight,
        action_weight=args.audio_stream_action_weight,
        **distributed_trainer_kwargs(args, parallelism_config, dataset_presharded=False),
    )
    run_trainer(trainer, context, method_name="AudioStreamDPO", extra_start_log=["modality: audio_stream"])


if __name__ == "__main__":
    with_distributed_teardown(main)()
