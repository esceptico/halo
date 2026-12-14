"""Native Halo on-policy Audio-Stream GRPO trainer for 200 ms raw-audio interaction.

Reuses Halo's ``group_relative_advantages``, ``degenerate_group_mask``, ``clamp_ref_logps``,
``token_logprobs``, and ``DistributedSFTTrainer`` spine without modifying ``halo/trainers/sft.py``.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, ClassVar

import numpy as np
import torch
import torch.nn.functional as F

from halo.data.audio_stream import (
    AUDIO_TOKEN_ID,
    AUDIO_TOKENS_PER_TICK,
    NATIVE_STREAM_FORMAT,
    SINGLE_TOOL_STREAM_FORMAT,
    STREAM_SAY_TOKEN,
    STREAM_WAIT_TOKEN,
    build_plain_text_anchor_sequence,
    build_stream_prefix_ids,
    iter_stream_audio,
    resolve_dpo_decision_ids,
    stream_event_tick,
)
from halo.data.audio_stream_rewards import (
    ParsedStreamAction,
    judge_rollout_group_semantic,
    parse_stream_actions,
    score_audio_stream_rollout,
)
from halo.kernels.logprobs import LABEL_IGNORE_INDEX, token_logprobs
from halo.models.introspection.unwrapping import find_peft_model
from halo.trainers.grpo.objective.advantages import degenerate_group_mask, group_relative_advantages
from halo.trainers.grpo.objective.logratio import clamp_ref_logps
from halo.trainers.sft import DistributedSFTTrainer

logger = logging.getLogger(__name__)


@dataclass
class StreamRolloutTrajectory:
    """One complete on-policy 200 ms streaming rollout over an audio clip."""

    input_ids: list[int]
    mm_token_type_ids: list[int]
    policy_mask: list[bool]
    token_weights: list[float]
    rollout_logps: list[float]
    actions: list[ParsedStreamAction]
    reward: float
    reward_metrics: dict[str, float]
    temperature: float = 0.85


def compute_audio_stream_grpo_token_loss(
    pol_logps: torch.Tensor,
    old_logps: torch.Tensor,
    ref_logps: torch.Tensor | None,
    advantage: torch.Tensor,
    token_weights: torch.Tensor,
    *,
    clip_epsilon: float = 0.2,
    clip_epsilon_high: float = 0.28,
    kl_beta: float = 0.04,
    group_weight_normalizer: float | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Pure GRPO/DAPO clipped surrogate + k3 KL objective over one trajectory's active policy tokens.

    When ``group_weight_normalizer`` is passed (sum of active token weights across all G rollouts in
    the group), each trajectory contributes its exact DAPO share so ``wait_token_weight`` never cancels
    out on all-wait trajectories and identical prefix waits cancel cleanly across opposite advantages.
    """
    active = token_weights > 0
    if not bool(active.any()):
        zero = pol_logps.sum() * 0.0
        return zero, {"kl": 0.0, "ratio_mean": 1.0, "clip_frac": 0.0, "weight_sum": 0.0}

    pol_a = pol_logps[active].float()
    old_a = old_logps[active].float().detach()
    w_a = token_weights[active].float()
    adv = advantage.float()

    log_ratio = (pol_a - old_a).clamp(min=-10.0, max=10.0)
    ratio = torch.exp(log_ratio)
    clipped = torch.clamp(ratio, 1.0 - clip_epsilon, 1.0 + clip_epsilon_high)
    surr1 = ratio * adv
    surr2 = clipped * adv
    pg_loss = -torch.minimum(surr1, surr2)

    if kl_beta > 0.0 and ref_logps is not None:
        ref_a = ref_logps[active].float().detach()
        ref_clamped, _ = clamp_ref_logps(ref_a, pol_a.detach())
        kl_per_tok = torch.exp(ref_clamped - pol_a) - (ref_clamped - pol_a) - 1.0
        total_per_tok = pg_loss + kl_beta * kl_per_tok
        kl_mean = float(((kl_per_tok * w_a).sum() / w_a.sum().clamp_min(1e-6)).detach().item())
    else:
        total_per_tok = pg_loss
        kl_mean = 0.0

    local_weight_sum = w_a.sum().clamp_min(1e-6)
    denom = max(float(group_weight_normalizer), 1e-6) if group_weight_normalizer is not None else local_weight_sum
    loss = (total_per_tok * w_a).sum() / denom
    is_clipped = ((adv > 0) & (ratio > 1.0 + clip_epsilon_high)) | ((adv < 0) & (ratio < 1.0 - clip_epsilon))
    stats = {
        "kl": kl_mean,
        "ratio_mean": float(((ratio * w_a).sum() / local_weight_sum).detach().item()),
        "clip_frac": float(is_clipped.float().mean().detach().item()),
        "weight_sum": float(local_weight_sum.detach().item()),
    }
    return loss, stats


def _matching_bg_injections(
    record: Mapping[str, Any],
    tick_idx: int,
    emitted_tools: Sequence[ParsedStreamAction],
    tick_ms: int = 200,
) -> list[str]:
    """Return tool responses scheduled at ``tick_idx`` only when a matching tool name was actually called."""
    lines: list[str] = []
    emitted_names = {t.tool_name for t in emitted_tools if t.tool_name}
    for bg in record.get("bg_injections", []):
        if stream_event_tick(record, float(bg["t"]), tick_ms) != tick_idx:
            continue
        text = str(bg["text"]).strip()
        if not text:
            continue
        # Extract response:<tool_name>{...} and require that exact tool to have been called
        if "response:" in text:
            after = text.split("response:", 1)[1]
            resp_tool = after.split("{", 1)[0].strip()
            if resp_tool in emitted_names:
                lines.append(text)
        elif emitted_tools:
            lines.append(text)
    return lines


class AudioStreamGRPOTrainer(DistributedSFTTrainer):
    """On-policy streaming GRPO trainer with per-200ms audio encoding and frozen PEFT reference KL."""

    SUPPORTS_CP = False
    SUPPORTS_HYBRID_CP = False
    PP_REFUSAL = "AudioStreamGRPOTrainer runs autoregressive 200 ms rollouts on a single stage."
    LOSS_IS_OWN_MEAN: ClassVar[bool] = True
    LOSS_READS_LOGITS: ClassVar[bool] = True
    RECORDS_LOSS_METRICS: ClassVar[bool] = False

    def __init__(
        self,
        *args,
        records: Sequence[Mapping[str, Any]],
        plain_anchor_records: Sequence[Mapping[str, Any]] = (),
        num_generations: int = 4,
        rollout_temperature: float = 0.90,
        neg_rollout_temperature: float = 1.45,
        action_projected: bool = True,
        use_semantic_judge: bool = True,
        max_new_tokens_per_tick: int = 64,
        clip_epsilon: float = 0.2,
        clip_epsilon_high: float = 0.28,
        kl_beta: float = 0.04,
        advantage_std_floor: float = 0.15,
        wait_token_weight: float = 0.25,
        sft_anchor_weight: float = 0.10,
        anchor_interval: int = 4,
        max_resample_attempts: int = 4,
        parity_check_on_start: bool = True,
        wait_token: str = STREAM_WAIT_TOKEN,
        say_token: str = STREAM_SAY_TOKEN,
        **kwargs,
    ):
        self._records = list(records)
        self._plain_anchors = list(plain_anchor_records)
        self._anchor_cursor = 0
        self._rl_step_counter = 0
        self._resample_cursor = 0
        self._parity_checked = not parity_check_on_start

        self.num_generations = num_generations
        self.rollout_temperature = rollout_temperature
        self.neg_rollout_temperature = neg_rollout_temperature
        self.action_projected = action_projected
        self.use_semantic_judge = use_semantic_judge
        self.max_new_tokens_per_tick = max_new_tokens_per_tick
        self.clip_epsilon = clip_epsilon
        self.clip_epsilon_high = clip_epsilon_high
        self.kl_beta = kl_beta
        self.advantage_std_floor = advantage_std_floor
        self.wait_token_weight = wait_token_weight
        self.sft_anchor_weight = sft_anchor_weight
        self.anchor_interval = anchor_interval
        self.max_resample_attempts = max_resample_attempts
        self.wait_token = wait_token
        self.say_token = say_token

        super().__init__(*args, **kwargs)
        tok = self.processing_class.tokenizer
        self._wait_id, self._nl_id, self._say_id, self._call_id = resolve_dpo_decision_ids(
            tok, wait_token=wait_token, say_token=say_token
        )
        raw_eos = getattr(self.model.generation_config, "eos_token_id", None) or tok.eos_token_id
        self._eos_ids = set(raw_eos) if isinstance(raw_eos, (list, tuple, set)) else {int(raw_eos)}
        self._prefix_cache: dict[tuple[Any, ...], list[int]] = {}
        if find_peft_model(self.model) is None:
            raise ValueError(
                "AudioStreamGRPOTrainer requires a PEFT adapter so disable_adapter() recovers the frozen reference."
            )

    def _prefix_ids(self, record: Mapping[str, Any]) -> list[int]:
        stream_fmt = record.get("stream_format", SINGLE_TOOL_STREAM_FORMAT)
        single_tool = stream_fmt == SINGLE_TOOL_STREAM_FORMAT
        native = stream_fmt in (NATIVE_STREAM_FORMAT, SINGLE_TOOL_STREAM_FORMAT)
        raw_decls = record.get("tool_declarations")
        decl_key = tuple(raw_decls) if raw_decls is not None else None
        raw_hist = record.get("history")
        hist_key = tuple((str(m.get("role", "")), str(m.get("content", ""))) for m in raw_hist) if raw_hist else None
        key = (str(record["system_prompt"]), native, single_tool, decl_key, hist_key)
        cached = self._prefix_cache.get(key)
        if cached is None:
            cached = build_stream_prefix_ids(
                self.processing_class,
                str(record["system_prompt"]),
                native=native,
                single_tool=single_tool,
                tool_declarations=raw_decls if raw_decls is not None else None,
                history=raw_hist,
                wait_token=self.wait_token,
                say_token=self.say_token,
            )
            self._prefix_cache[key] = cached
        return cached

    def _extract_tick_features(self, record: Mapping[str, Any], device: torch.device) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        """Encode each 200 ms chunk independently (exact serving parity, zero future-audio leakage)."""
        fe = self.processing_class.feature_extractor
        feats: list[torch.Tensor] = []
        masks: list[torch.Tensor] = []
        for frame in iter_stream_audio(record):
            pcm = np.asarray(frame, dtype=np.float32)
            out = fe([pcm], sampling_rate=16_000, return_tensors="pt")
            feats.append(out["input_features"].to(device, dtype=torch.bfloat16))
            masks.append(out["input_features_mask"].to(device))
        return feats, masks

    def _sample_next_token(
        self,
        logits_1d: torch.Tensor,
        *,
        temperature: float | None = None,
        decision_only: bool = False,
    ) -> tuple[int, float]:
        temp = self.rollout_temperature if temperature is None else temperature
        scaled = logits_1d.float() / temp
        log_probs = F.log_softmax(scaled, dim=-1)
        if decision_only and self.action_projected:
            cand = torch.tensor([self._wait_id, self._say_id, self._call_id], device=logits_1d.device, dtype=torch.long)
            sub_probs = torch.softmax(scaled[cand], dim=-1)
            pick = int(torch.multinomial(sub_probs, num_samples=1).item())
            tok_id = int(cand[pick].item())
            return tok_id, float(log_probs[tok_id].item())
        probs = torch.exp(log_probs)
        tok_id = int(torch.multinomial(probs, num_samples=1).item())
        return tok_id, float(log_probs[tok_id].item())

    def _rollout_group(
        self,
        model: Any,
        record: Mapping[str, Any],
        tick_feats: list[torch.Tensor],
        tick_masks: list[torch.Tensor],
        device: torch.device,
    ) -> list[StreamRolloutTrajectory]:
        """Generate G on-policy streaming rollouts with lockstep batching while all wait, forking cleanly on divergence."""
        tok = self.processing_class.tokenizer
        prefix_ids = self._prefix_ids(record)
        n_ticks = len(tick_feats)
        g_size = self.num_generations
        is_neg = not bool(record.get("events"))
        eff_temp = self.neg_rollout_temperature if is_neg else self.rollout_temperature

        # Per-trajectory mutable buffers
        all_ids: list[list[int]] = [list(prefix_ids) for _ in range(g_size)]
        all_mm: list[list[int]] = [[0] * len(prefix_ids) for _ in range(g_size)]
        all_pmask: list[list[bool]] = [[False] * len(prefix_ids) for _ in range(g_size)]
        all_weights: list[list[float]] = [[0.0] * len(prefix_ids) for _ in range(g_size)]
        all_roll_lp: list[list[float]] = [[0.0] * len(prefix_ids) for _ in range(g_size)]
        all_actions: list[list[ParsedStreamAction]] = [[] for _ in range(g_size)]
        emitted_tools: list[list[ParsedStreamAction]] = [[] for _ in range(g_size)]
        pending: list[list[int]] = [list(prefix_ids) for _ in range(g_size)]

        was_training = model.training
        model.eval()
        try:
            with torch.inference_mode():
                # Phase A: Lockstep batched KV cache while all G trajectories share identical token length (all waiting!)
                lockstep_kv = None
                diverged_tick = n_ticks
                for t_idx in range(n_ticks):
                    # Any scheduled tool injection cannot occur before a tool call, so none exist while all wait.
                    step_ids = pending[0] + [AUDIO_TOKEN_ID] * AUDIO_TOKENS_PER_TICK
                    b_ids = torch.tensor([step_ids] * g_size, dtype=torch.long, device=device)
                    b_feats = tick_feats[t_idx].expand(g_size, -1, -1).contiguous()
                    b_masks = tick_masks[t_idx].expand(g_size, -1).contiguous()
                    kw: dict[str, Any] = {
                        "input_ids": b_ids,
                        "input_features": b_feats,
                        "input_features_mask": b_masks,
                        "past_key_values": lockstep_kv,
                        "use_cache": True,
                    }
                    if lockstep_kv is None:
                        mm_row = [3 if tid == AUDIO_TOKEN_ID else 0 for tid in step_ids]
                        kw["mm_token_type_ids"] = torch.tensor([mm_row] * g_size, dtype=torch.long, device=device)

                    out = model(**kw)
                    lockstep_kv = out.past_key_values
                    logits_g = out.logits[:, -1, :]  # [G, V]

                    # Record audio tokens consumed on this tick
                    for g in range(g_size):
                        all_ids[g].extend([AUDIO_TOKEN_ID] * AUDIO_TOKENS_PER_TICK)
                        all_mm[g].extend([3] * AUDIO_TOKENS_PER_TICK)
                        all_pmask[g].extend([False] * AUDIO_TOKENS_PER_TICK)
                        all_weights[g].extend([0.0] * AUDIO_TOKENS_PER_TICK)
                        all_roll_lp[g].extend([0.0] * AUDIO_TOKENS_PER_TICK)

                    sampled_toks: list[int] = []
                    sampled_lps: list[float] = []
                    for g in range(g_size):
                        tid, lp = self._sample_next_token(logits_g[g], temperature=eff_temp, decision_only=True)
                        sampled_toks.append(tid)
                        sampled_lps.append(lp)

                    if all(tid == self._wait_id for tid in sampled_toks):
                        for g in range(g_size):
                            all_ids[g].append(self._wait_id)
                            all_mm[g].append(0)
                            all_pmask[g].append(True)
                            all_weights[g].append(self.wait_token_weight)
                            all_roll_lp[g].append(sampled_lps[g])
                            pending[g] = [self._wait_id]
                        continue

                    # At least one trajectory emitted a non-wait token! Fork cleanly into unpadded B=1 rollouts.
                    diverged_tick = t_idx
                    # Save per-row sampled first token at diverged_tick and release batched KV & outputs cleanly
                    first_toks = sampled_toks
                    first_lps = sampled_lps
                    del out, logits_g, lockstep_kv
                    break

                # Phase B: Finish each trajectory individually (unpadded B=1 KV cache, zero ragged sliding-window bugs!)
                if diverged_tick < n_ticks:
                    for g in range(g_size):
                        # Re-prefill trajectory g up to diverged_tick (audio tokens already in all_ids[g])
                        # Fast exact unpadded prefill using all_ids[g] and tick_feats[:diverged_tick+1]
                        cat_f = torch.cat(tick_feats[: diverged_tick + 1], dim=0)
                        cat_m = torch.cat(tick_masks[: diverged_tick + 1], dim=0)
                        pre_out = model(
                            input_ids=torch.tensor([all_ids[g]], dtype=torch.long, device=device),
                            input_features=cat_f,
                            input_features_mask=cat_m,
                            mm_token_type_ids=torch.tensor([all_mm[g]], dtype=torch.long, device=device),
                            use_cache=True,
                        )
                        kv = pre_out.past_key_values
                        pending_g: list[int] = []

                        # Finish diverged_tick first with its already-sampled decision token
                        self._finish_tick_emission(
                            model,
                            tok,
                            kv_holder := [kv],
                            first_toks[g],
                            first_lps[g],
                            diverged_tick,
                            all_ids[g],
                            all_mm[g],
                            all_pmask[g],
                            all_weights[g],
                            all_roll_lp[g],
                            all_actions[g],
                            emitted_tools[g],
                            pending_g,
                            device,
                        )
                        kv = kv_holder[0]

                        # Continue remaining ticks [diverged_tick + 1 .. n_ticks - 1]
                        max_len = getattr(self.args, "max_length", None) or 4096
                        for t_idx in range(diverged_tick + 1, n_ticks):
                            if len(all_ids[g]) + AUDIO_TOKENS_PER_TICK + self.max_new_tokens_per_tick + 16 >= max_len:
                                break
                            step_ids = list(pending_g) + [AUDIO_TOKEN_ID] * AUDIO_TOKENS_PER_TICK
                            pending_g = []
                            all_ids[g].extend([AUDIO_TOKEN_ID] * AUDIO_TOKENS_PER_TICK)
                            all_mm[g].extend([3] * AUDIO_TOKENS_PER_TICK)
                            all_pmask[g].extend([False] * AUDIO_TOKENS_PER_TICK)
                            all_weights[g].extend([0.0] * AUDIO_TOKENS_PER_TICK)
                            all_roll_lp[g].extend([0.0] * AUDIO_TOKENS_PER_TICK)

                            bg_lines = _matching_bg_injections(record, t_idx, emitted_tools[g])
                            if bg_lines:
                                bg_text = "\n" + "\n".join(bg_lines) + "\n"
                                bg_ids = tok.encode(bg_text, add_special_tokens=False)
                                step_ids.extend(bg_ids)
                                all_ids[g].extend(bg_ids)
                                all_mm[g].extend([0] * len(bg_ids))
                                all_pmask[g].extend([False] * len(bg_ids))
                                all_weights[g].extend([0.0] * len(bg_ids))
                                all_roll_lp[g].extend([0.0] * len(bg_ids))

                            out_t = model(
                                input_ids=torch.tensor([step_ids], dtype=torch.long, device=device),
                                input_features=tick_feats[t_idx],
                                input_features_mask=tick_masks[t_idx],
                                past_key_values=kv,
                                use_cache=True,
                            )
                            kv = out_t.past_key_values
                            tid, lp = self._sample_next_token(
                                out_t.logits[0, -1], temperature=eff_temp, decision_only=True
                            )
                            # Guard against runaway babbling rollouts (>8 actions in one <=30s clip)
                            if len(all_actions[g]) >= 8 and tid != self._wait_id:
                                tid = self._wait_id
                                all_ids[g].append(self._wait_id)
                                all_mm[g].append(0)
                                all_pmask[g].append(False)
                                all_weights[g].append(0.0)
                                all_roll_lp[g].append(0.0)
                                pending_g.append(self._wait_id)
                                continue
                            self._finish_tick_emission(
                                model,
                                tok,
                                kv_holder := [kv],
                                tid,
                                lp,
                                t_idx,
                                all_ids[g],
                                all_mm[g],
                                all_pmask[g],
                                all_weights[g],
                                all_roll_lp[g],
                                all_actions[g],
                                emitted_tools[g],
                                pending_g,
                                device,
                            )
                            kv = kv_holder[0]
        finally:
            if was_training:
                model.train()

        sem_scores = (
            judge_rollout_group_semantic(
                record,
                all_actions,
                say_token=self.say_token,
                wait_token=self.wait_token,
            )
            if self.use_semantic_judge
            else [0.0] * g_size
        )
        trajs: list[StreamRolloutTrajectory] = []
        for g in range(g_size):
            reward, r_metrics = score_audio_stream_rollout(
                record,
                all_actions[g],
                say_token=self.say_token,
                wait_token=self.wait_token,
                semantic_score=sem_scores[g],
            )
            trajs.append(
                StreamRolloutTrajectory(
                    input_ids=all_ids[g],
                    mm_token_type_ids=all_mm[g],
                    policy_mask=all_pmask[g],
                    token_weights=all_weights[g],
                    rollout_logps=all_roll_lp[g],
                    actions=all_actions[g],
                    reward=reward,
                    reward_metrics=r_metrics,
                    temperature=eff_temp,
                )
            )
        return trajs

    def _finish_tick_emission(
        self,
        model: Any,
        tok: Any,
        kv_holder: list[Any],
        first_tok: int,
        first_lp: float,
        tick_idx: int,
        seq_ids: list[int],
        seq_mm: list[int],
        seq_pmask: list[bool],
        seq_weights: list[float],
        seq_rlp: list[float],
        actions: list[ParsedStreamAction],
        emitted_tools: list[ParsedStreamAction],
        pending_out: list[int],
        device: torch.device,
    ) -> None:
        if first_tok == self._wait_id:
            seq_ids.append(self._wait_id)
            seq_mm.append(0)
            seq_pmask.append(True)
            seq_weights.append(self.wait_token_weight)
            seq_rlp.append(first_lp)
            pending_out.append(self._wait_id)
            return

        gen_ids = [first_tok]
        seq_ids.append(first_tok)
        seq_mm.append(0)
        seq_pmask.append(True)
        seq_weights.append(1.0)
        seq_rlp.append(first_lp)

        cur_tok = first_tok
        stop_tok: int | None = None
        if cur_tok == self._nl_id or cur_tok in self._eos_ids:
            stop_tok = cur_tok
        else:
            for _ in range(self.max_new_tokens_per_tick - 1):
                step_out = model(
                    input_ids=torch.tensor([[cur_tok]], dtype=torch.long, device=device),
                    past_key_values=kv_holder[0],
                    use_cache=True,
                )
                kv_holder[0] = step_out.past_key_values
                if self.action_projected:
                    cur_tok = int(step_out.logits[0, -1].argmax().item())
                    cur_lp = 0.0
                    keep_grad = False
                else:
                    cur_tok, cur_lp = self._sample_next_token(step_out.logits[0, -1])
                    keep_grad = True
                seq_ids.append(cur_tok)
                seq_mm.append(0)
                seq_pmask.append(keep_grad)
                seq_weights.append(1.0 if keep_grad else 0.0)
                seq_rlp.append(cur_lp)
                if cur_tok == self._nl_id or cur_tok in self._eos_ids:
                    stop_tok = cur_tok
                    break
                gen_ids.append(cur_tok)

        if stop_tok is not None:
            pending_out.append(stop_tok)
        else:
            # Forced closing newline to keep stream grammar intact — masked out (weight=0.0) so we don't penalize forced token
            seq_ids.append(self._nl_id)
            seq_mm.append(0)
            seq_pmask.append(False)
            seq_weights.append(0.0)
            seq_rlp.append(0.0)
            pending_out.extend([gen_ids[-1], self._nl_id])

        raw_text = tok.decode(gen_ids, skip_special_tokens=False)
        for parsed in parse_stream_actions(
            raw_text,
            tick=tick_idx,
            wait_token=self.wait_token,
            say_token=self.say_token,
        ):
            actions.append(parsed)
            if parsed.kind == "tool":
                emitted_tools.append(parsed)

    def _teacher_forced_logps(
        self,
        model: Any,
        traj: StreamRolloutTrajectory,
        cat_feats: torch.Tensor,
        cat_masks: torch.Tensor,
        device: torch.device,
        *,
        with_grad: bool,
    ) -> torch.Tensor:
        """Compute shifted per-token log-probs at unified ``rollout_temperature`` via Halo's chunked kernel."""
        # Enforce max_length cap to prevent OOM on long generated replies
        max_len = getattr(self.args, "max_length", None) or 4096
        if len(traj.input_ids) > max_len:
            raise ValueError(f"Rollout sequence length {len(traj.input_ids)} exceeded max_length={max_len}")
        # Align cat_feats / cat_masks to the exact number of audio ticks present in traj.input_ids
        n_audio_toks = sum(1 for tid in traj.input_ids if tid == AUDIO_TOKEN_ID)
        n_audio_ticks = n_audio_toks // AUDIO_TOKENS_PER_TICK
        feats_used = cat_feats[:n_audio_ticks]
        masks_used = cat_masks[:n_audio_ticks]
        ids = torch.tensor([traj.input_ids], dtype=torch.long, device=device)
        mm = torch.tensor([traj.mm_token_type_ids], dtype=torch.long, device=device)
        attn = torch.ones_like(ids)
        ctx = torch.enable_grad() if with_grad else torch.no_grad()
        with ctx:
            logits = model(
                input_ids=ids,
                attention_mask=attn,
                input_features=feats_used,
                input_features_mask=masks_used,
                mm_token_type_ids=mm,
                use_cache=False,
            ).logits
            labels = ids.clone()
            mask_full = torch.tensor([traj.policy_mask], dtype=torch.bool, device=device)
            labels = labels.masked_fill(~mask_full, LABEL_IGNORE_INDEX)
            # Match rollout's FP32 temperature scaling inside chunked kernel via fp32-scaled logits when temp != 1
            eff_temp = traj.temperature
            scaled_logits = logits if abs(eff_temp - 1.0) < 1e-6 else (logits / eff_temp)
            lp, _ = token_logprobs(scaled_logits, labels)
            return lp[0]

    def _plain_anchor_loss(self, model: Any, device: torch.device) -> torch.Tensor | None:
        if not self._plain_anchors or self.sft_anchor_weight <= 0.0:
            return None
        rec = self._plain_anchors[self._anchor_cursor % len(self._plain_anchors)]
        self._anchor_cursor += 1
        seq = build_plain_text_anchor_sequence(rec, self.processing_class, action_weight=1.0)
        ids = torch.tensor([seq["input_ids"]], dtype=torch.long, device=device)
        labels = torch.tensor([seq["labels"]], dtype=torch.long, device=device)
        mm = torch.tensor([seq["mm_token_type_ids"]], dtype=torch.long, device=device)
        logits = model(input_ids=ids, attention_mask=torch.ones_like(ids), mm_token_type_ids=mm, use_cache=False).logits
        lp, mask = token_logprobs(logits, labels)
        denom = mask.sum().clamp_min(1)
        return -(lp * mask).sum() / denom

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        del num_items_in_batch
        device = next(model.parameters()).device
        rec_indices = inputs["record_index"].tolist()
        if len(rec_indices) != 1:
            raise ValueError(f"AudioStreamGRPOTrainer requires per_device_train_batch_size=1, got {len(rec_indices)}.")

        mode = "train" if model.training else "eval"
        peft_model = find_peft_model(model)

        # Dynamic sampling: try up to max_resample_attempts clips to find a non-degenerate GRPO group
        chosen_record: Mapping[str, Any] | None = None
        chosen_trajs: list[StreamRolloutTrajectory] = []
        chosen_feats: torch.Tensor | None = None
        chosen_masks: torch.Tensor | None = None
        degenerate = True

        for attempt in range(self.max_resample_attempts):
            if attempt == 0:
                r_idx = int(rec_indices[0])
            else:
                r_idx = (int(rec_indices[0]) + self._resample_cursor + attempt) % len(self._records)
                self._resample_cursor += 1
            record = self._records[r_idx]
            tick_feats, tick_masks = self._extract_tick_features(record, device)
            trajs = self._rollout_group(model, record, tick_feats, tick_masks, device)
            rewards_t = torch.tensor([t.reward for t in trajs], dtype=torch.float32, device=device)
            deg_mask = degenerate_group_mask(rewards_t, self.num_generations)
            chosen_record = record
            chosen_trajs = trajs
            chosen_feats = torch.cat(tick_feats, dim=0)
            chosen_masks = torch.cat(tick_masks, dim=0)
            if not bool(deg_mask.all()):
                degenerate = False
                break

        assert chosen_record is not None and chosen_feats is not None and chosen_masks is not None
        rewards_t = torch.tensor([t.reward for t in chosen_trajs], dtype=torch.float32, device=device)
        self._metrics[mode]["reward_mean"].append(float(rewards_t.mean().item()))
        self._metrics[mode]["reward_std"].append(float(rewards_t.std().item()))
        self._metrics[mode]["useful_group"].append(0.0 if degenerate else 1.0)

        if degenerate:
            # Zero gradient on degenerate group while keeping autograd graph live for FSDP/Trainer
            anchor = self._plain_anchor_loss(model, device)
            if anchor is not None:
                loss = self.sft_anchor_weight * anchor
                self._metrics[mode]["anchor_loss"].append(float(anchor.detach().item()))
            else:
                # Minimal zero-loss forward touching trainable params cleanly
                dummy = torch.tensor([[self._wait_id, self._wait_id]], dtype=torch.long, device=device)
                loss = model(input_ids=dummy, use_cache=False).logits.sum() * 0.0
            return (loss, None) if return_outputs else loss

        # Halo's own group_relative_advantages with std_floor
        advantages = group_relative_advantages(
            rewards_t,
            self.num_generations,
            scale_rewards="group",
            std_floor=self.advantage_std_floor,
        )

        # Compute exact old_logps (no-grad replay) and ref_logps (disable_adapter) BEFORE policy grad pass
        old_logps_list: list[torch.Tensor] = []
        ref_logps_list: list[torch.Tensor | None] = []
        for traj in chosen_trajs:
            old_lp = self._teacher_forced_logps(model, traj, chosen_feats, chosen_masks, device, with_grad=False)
            old_logps_list.append(old_lp)
            if not self._parity_checked:
                # Parity gate: verify rollout log-probs match teacher-forced replay log-probs
                roll_lp = torch.tensor(traj.rollout_logps[1:], dtype=torch.float32, device=device)
                active_m = torch.tensor(traj.policy_mask[1:], dtype=torch.bool, device=device)
                if bool(active_m.any()):
                    max_diff = float((old_lp[active_m].float() - roll_lp[active_m]).abs().max().item())
                    mean_diff = float((old_lp[active_m].float() - roll_lp[active_m]).abs().mean().item())
                    logger.info(
                        "AudioStreamGRPO parity check (clip=%s): mean_abs_logp_diff=%.4f, max_abs_logp_diff=%.4f",
                        chosen_record.get("clip_id"),
                        mean_diff,
                        max_diff,
                    )
                    self._metrics[mode]["parity_max_diff"].append(max_diff)
                    if mean_diff > 0.25:
                        raise RuntimeError(
                            f"Rollout vs replay log-prob parity failed on {chosen_record.get('clip_id')}: "
                            f"mean_abs_diff={mean_diff:.4f} > 0.25 (max={max_diff:.4f})."
                        )
                self._parity_checked = True
            if self.kl_beta > 0.0:
                with peft_model.disable_adapter():
                    ref_lp = self._teacher_forced_logps(model, traj, chosen_feats, chosen_masks, device, with_grad=False)
                ref_logps_list.append(ref_lp)
            else:
                ref_logps_list.append(None)

        # Group-level DAPO normalizer: sum of active token weights across all G rollouts in the group
        # Prevents wait_token_weight from cancelling on all-wait trajectories and balances prefix waits across signs.
        group_weight_sum = sum(sum(w for w in traj.token_weights[1:] if w > 0.0) for traj in chosen_trajs)
        group_weight_sum = max(group_weight_sum, 1e-6)

        # Policy gradient pass over all G trajectories using exact group-level DAPO normalizer
        total_loss = torch.zeros((), dtype=torch.float32, device=device)
        kl_vals: list[float] = []
        ratio_vals: list[float] = []
        clip_vals: list[float] = []
        for g_idx, traj in enumerate(chosen_trajs):
            pol_lp = self._teacher_forced_logps(model, traj, chosen_feats, chosen_masks, device, with_grad=True)
            w_shift = torch.tensor(traj.token_weights[1:], dtype=torch.float32, device=device)
            traj_loss, stats = compute_audio_stream_grpo_token_loss(
                pol_lp,
                old_logps_list[g_idx],
                ref_logps_list[g_idx],
                advantages[g_idx],
                w_shift,
                clip_epsilon=self.clip_epsilon,
                clip_epsilon_high=self.clip_epsilon_high,
                kl_beta=self.kl_beta,
                group_weight_normalizer=group_weight_sum,
            )
            total_loss = total_loss + traj_loss
            kl_vals.append(stats["kl"])
            ratio_vals.append(stats["ratio_mean"])
            clip_vals.append(stats["clip_frac"])

        self._rl_step_counter += 1
        if self._plain_anchors and self.sft_anchor_weight > 0.0 and (self._rl_step_counter % self.anchor_interval == 0):
            anchor = self._plain_anchor_loss(model, device)
            if anchor is not None:
                total_loss = total_loss + self.sft_anchor_weight * anchor
                self._metrics[mode]["anchor_loss"].append(float(anchor.detach().item()))

        self._metrics[mode]["grpo_loss"].append(float(total_loss.detach().item()))
        self._metrics[mode]["kl"].append(float(sum(kl_vals) / max(1, len(kl_vals))))
        self._metrics[mode]["ratio_mean"].append(float(sum(ratio_vals) / max(1, len(ratio_vals))))
        self._metrics[mode]["clip_frac"].append(float(sum(clip_vals) / max(1, len(clip_vals))))
        return (total_loss, None) if return_outputs else total_loss
