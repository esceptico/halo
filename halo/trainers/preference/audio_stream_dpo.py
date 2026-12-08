"""Tick-boundary audio-stream DPO trainer built on :class:`DistributedSFTTrainer` with PEFT reference toggle."""

import math
from typing import ClassVar

import torch

from halo.data.audio_stream import (
    STREAM_SAY_TOKEN,
    STREAM_WAIT_TOKEN,
    compute_audio_stream_weighted_loss,
    compute_tick_dpo_loss,
    mine_hard_wait_preferences,
    resolve_dpo_decision_ids,
)
from halo.data.collators.audio_stream import AudioStreamDpoMeta
from halo.model_loading.tokenizer_setup import resolve_tokenizer
from halo.models.introspection.unwrapping import find_peft_model
from halo.trainers.sft import DistributedSFTTrainer


class AudioStreamDPOTrainer(DistributedSFTTrainer):
    """Exact 1-token tick-boundary DPO with online reference hard-negative mining and a weighted SFT anchor."""

    SUPPORTS_CP = False
    SUPPORTS_HYBRID_CP = False
    PP_REFUSAL = "AudioStreamDPOTrainer requires full-sequence tick logits on a single stage."
    LOSS_IS_OWN_MEAN: ClassVar[bool] = True
    LOSS_READS_LOGITS: ClassVar[bool] = True
    RECORDS_LOSS_METRICS: ClassVar[bool] = False

    def __init__(
        self,
        *args,
        dpo_beta: float = 0.7,
        sft_anchor_weight: float = 0.15,
        wait_weight: float = 0.35,
        action_weight: float = 1.0,
        wait_token: str = STREAM_WAIT_TOKEN,
        say_token: str = STREAM_SAY_TOKEN,
        **kwargs,
    ):
        self.dpo_beta = dpo_beta
        self.sft_anchor_weight = sft_anchor_weight
        self.wait_weight = wait_weight
        self.action_weight = action_weight
        super().__init__(*args, **kwargs)
        tokenizer = resolve_tokenizer(self.processing_class)
        self._wait_id, _, self._say_start_id, self._call_open_id = resolve_dpo_decision_ids(
            tokenizer, wait_token=wait_token, say_token=say_token
        )
        if find_peft_model(self.model) is None:
            raise ValueError(
                "AudioStreamDPOTrainer requires a PEFT adapter model so disable_adapter() recovers the frozen reference."
            )

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        del num_items_in_batch
        inputs = dict(inputs)
        inputs.pop("_prediction_loss_only", None)
        meta: AudioStreamDpoMeta | None = inputs.pop("audio_stream_dpo_meta", None)
        if meta is None:
            raise ValueError("AudioStreamDPOTrainer requires audio_stream_dpo_meta from AudioStreamDataCollator.")
        labels = inputs.pop("labels")
        inputs["use_cache"] = False

        mode = "train" if model.training else "eval"
        if meta.is_audio:
            peft_model = find_peft_model(model)
            with torch.no_grad(), peft_model.disable_adapter():
                ref_logits = model(**inputs).logits

            mined = []
            if meta.mine_wait_ticks:
                ref_wait = ref_logits[0, :, self._wait_id].float().tolist()
                ref_say = ref_logits[0, :, self._say_start_id].float().tolist()
                ref_call = ref_logits[0, :, self._call_open_id].float().tolist()
                mined = mine_hard_wait_preferences(
                    meta.slice_name,
                    meta.mine_wait_ticks,
                    meta.tick_positions,
                    ref_wait,
                    ref_say,
                    ref_call,
                    wait_id=self._wait_id,
                    say_start_id=self._say_start_id,
                    call_open_id=self._call_open_id,
                )
            prefs = [*meta.static_prefs, *mined]

            outputs = model(**inputs)
            pol_logits = outputs.logits
            dpo_loss, margin, acc = compute_tick_dpo_loss(pol_logits, ref_logits, prefs, beta=self.dpo_beta)
            sft_loss = compute_audio_stream_weighted_loss(
                pol_logits,
                labels,
                wait_id=self._wait_id,
                wait_weight=self.wait_weight,
                action_weight=self.action_weight,
            )
            total_loss = dpo_loss + self.sft_anchor_weight * sft_loss
            self._metrics[mode]["dpo_loss"].append(float(dpo_loss.detach().item()))
            self._metrics[mode]["sft_anchor_loss"].append(float(sft_loss.detach().item()))
            if not math.isnan(margin):
                self._metrics[mode]["pref_margin"].append(margin)
            if not math.isnan(acc):
                self._metrics[mode]["pref_acc"].append(acc)
        else:
            outputs = model(**inputs)
            sft_loss = compute_audio_stream_weighted_loss(
                outputs.logits,
                labels,
                wait_id=self._wait_id,
                wait_weight=self.wait_weight,
                action_weight=self.action_weight,
            )
            total_loss = (self.sft_anchor_weight * 2.0) * sft_loss
            self._metrics[mode]["sft_anchor_loss"].append(float(sft_loss.detach().item()))

        return (total_loss, outputs) if return_outputs else total_loss
