"""Configuration arguments for native Halo on-policy Audio-Stream GRPO training."""

from dataclasses import dataclass, field
from typing import ClassVar

from halo.config_validation import require_finite, require_int
from halo.configs.script_arguments import CommonScriptArguments, VisionTrainingArguments
from halo.data.audio_stream import STREAM_SAY_TOKEN, STREAM_WAIT_TOKEN


@dataclass
class AudioStreamGRPOScriptArguments(VisionTrainingArguments, CommonScriptArguments):
    """Script arguments for ``scripts/training/grpo/audio_stream_grpo.py``."""

    PROJECT_NAME: ClassVar[str] = "audio-stream-grpo"

    base_adapter_path: str | None = field(
        default=None,
        metadata={
            "help": "Comma-separated LoRA adapter path(s) merged into base weights as the frozen SFT reference "
            "policy before attaching the fresh RL LoRA adapter."
        },
    )
    plain_anchor_dataset: str | None = field(
        default=None,
        metadata={
            "help": "Optional JSONL of plain non-streaming general-capabilities anchors mixed in as a lightweight "
            "SFT preservation term every anchor_interval steps."
        },
    )
    num_generations: int = field(
        default=4,
        metadata={"help": "GRPO group size G: on-policy streaming rollouts sampled per audio clip."},
    )
    rollout_temperature: float = field(
        default=0.90,
        metadata={"help": "Decision-token sampling temperature on positive clips."},
    )
    neg_rollout_temperature: float = field(
        default=1.45,
        metadata={"help": "Higher decision-token sampling temperature on negative/pause clips to prevent std=0 skips."},
    )
    action_projected: bool = field(
        default=True,
        metadata={"help": "ASPIRin/DuplexPO mode: apply GRPO gradients only to the 1 decision token per tick; decode text greedily."},
    )
    use_semantic_judge: bool = field(
        default=True,
        metadata={"help": "Add holistic LLM semantic score in [-0.40, +0.40] for positive rollouts (zero regex/stopwords)."},
    )
    max_new_tokens_per_tick: int = field(
        default=64,
        metadata={"help": "Maximum tokens generated when an action triggers on one 200 ms tick."},
    )
    clip_epsilon: float = field(
        default=0.2,
        metadata={"help": "Lower PPO/GRPO clipping epsilon (ratio clipped below 1 - clip_epsilon)."},
    )
    clip_epsilon_high: float = field(
        default=0.28,
        metadata={"help": "Upper DAPO clip-higher epsilon (ratio clipped above 1 + clip_epsilon_high)."},
    )
    kl_beta: float = field(
        default=0.04,
        metadata={"help": "Coefficient for Schulman k3 KL penalty against frozen disable_adapter() reference."},
    )
    advantage_std_floor: float = field(
        default=0.15,
        metadata={"help": "Minimum std floor in Halo group_relative_advantages to avoid amplifying reward noise."},
    )
    wait_token_weight: float = field(
        default=0.25,
        metadata={"help": "Relative policy-gradient weight on wait tokens vs 1.0 on action/text tokens."},
    )
    sft_anchor_weight: float = field(
        default=0.10,
        metadata={"help": "Loss weight for periodic plain-text general-capabilities preservation steps."},
    )
    anchor_interval: int = field(
        default=4,
        metadata={"help": "Run one plain-text anchor preservation step every N non-degenerate RL clips."},
    )
    max_resample_attempts: int = field(
        default=4,
        metadata={"help": "Dynamic sampling cap: retry next RL clips when a group is degenerate before zero-step."},
    )
    parity_check_on_start: bool = field(
        default=True,
        metadata={"help": "Verify rollout vs teacher-forced log-prob parity (ratio ~ 1.0) on step 0."},
    )
    audio_stream_wait_token: str = field(
        default=STREAM_WAIT_TOKEN,
        metadata={"help": "Single-token wait marker (e.g. '<unused0>')."},
    )
    audio_stream_say_token: str = field(
        default=STREAM_SAY_TOKEN,
        metadata={"help": "Single-token say marker (e.g. '<unused1>')."},
    )

    def _validate_fields(self) -> None:
        super()._validate_fields()
        owner = type(self).__name__
        require_int(
            owner,
            ge=2,
            num_generations=self.num_generations,
        )
        require_int(
            owner,
            ge=1,
            max_new_tokens_per_tick=self.max_new_tokens_per_tick,
            anchor_interval=self.anchor_interval,
            max_resample_attempts=self.max_resample_attempts,
        )
        require_finite(
            owner,
            gt=0.0,
            rollout_temperature=self.rollout_temperature,
            clip_epsilon=self.clip_epsilon,
            clip_epsilon_high=self.clip_epsilon_high,
            wait_token_weight=self.wait_token_weight,
        )
        require_finite(
            owner,
            ge=0.0,
            kl_beta=self.kl_beta,
            advantage_std_floor=self.advantage_std_floor,
            sft_anchor_weight=self.sft_anchor_weight,
        )
