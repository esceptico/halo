# Submission

## Track

- Track: `ft-gemma`
- Model: `google/gemma-4-12B-it` (`43c9d014b231474fa7212dbb48a762566c2b255d`)
- Best-use tracks: `modal`, `openrouter`
- Team lead: `@esceptico`
- Public fork branch: `work`
- Writeup and interactive demo: https://huggingface.co/spaces/esceptico/gemma-4-voice-interaction
- Model weights: https://huggingface.co/esceptico/gemma-4-12b-voice-interaction
- Dataset: https://huggingface.co/datasets/esceptico/voice-interaction-audio

## What changed and why

Post-trained `google/gemma-4-12B-it` with Halo into a continuous 200 ms voice-to-text interaction model with three native actions: `wait` (`<unused0>`), `say` (`<unused1>`), and non-blocking `call:delegate{query:"..."}`.

- Streaming collator and loss fixes (`halo/data/audio_stream.py`, `halo/data/collators/audio_stream.py`, `halo/configs/sft.py`, `scripts/training/sft.py`): packs alternating 200 ms audio frames and action tokens with multi-turn written history in the chat prefix, fixes `batch_size=1` wait-weight cancellation in `compute_audio_stream_weighted_loss`, adds opening decision-token weighting (`3.0`) and 1-tick turn-boundary grace masking, and resolves `hf://` dataset URIs with relative WAV paths.
- Real-human dataset (`competition/audio_sft/build_dataset_v17_human.py`): 1,355 audio clips (72.8% real-human positives from SLURP, MINDS-14, and strided HeySQuAD; 71.4% real-human negatives from Smart-Turn v3.2 pauses and AMI meetings; 374 async/cancellation traces; 144 plain text anchors), with `gpt-6.3-astra` listening natively to every clip.
- GRPO ablation (`halo/trainers/grpo/audio_stream_grpo.py`, `halo/data/audio_stream_rewards.py`): reduced Smart-Turn interruptions (`52.5%` to `22.5%`) but made follow-ups too quiet, so we ship the SFT checkpoint (`v17`).

## Result

Measured on 6 held-out real-human benchmarks (`gpt-6.2-sol` judge where applicable) plus neutral no-thinking MMLU-200 and GSM8K-100 (JSON logs in `competition/audio_sft/results/`):

- AsyncVoiceBench (24 episodes): tool start recall `0.0%` to `100.0%`, cancel recall `0.0%` to `33.3%`, follow-up answers `0.0%` to `46.6%`, response quality `0.0` to `31.3`, naturalness `0.0` to `50.0`.
- VoiceBench Human (60 clips): take-turn rate `0.0%` to `100.0%`, holistic quality `0.0` to `35.0`.
- Audio MultiChallenge (24 chats): take-turn rate `0.0%` to `54.2%`, atomic rubric pass `0.0%` to `28.0`.
- Smart-Turn Human (80 clips): EOT ROC-AUC `50.0` to `74.3`, take-turn rate `0.0%` to `67.5%`, false interruption rate `52.5%`.
- AMI unseen meetings (30 clips): `100.0%` quiet (`0.0` false actions/hr).
- Neutral capabilities (no-thinking): MMLU-200 `72.0%` to `75.5%`, GSM8K-100 `98.0%` to `98.0%`, general text probes `93.75%` to `93.75%`.

## How to reproduce

Inside stock Halo Docker (`public.ecr.aws/whitecircle/halo:hopper-1.3.0`, 1 H100/H200, no API tokens required for deterministic suites):

```bash
python competition/audio_sft/eval_holistic_local.py --tag base_gemma4 --out /tmp/eval_base.json
python competition/audio_sft/eval_holistic_local.py --tag v17_sft --adapter esceptico/gemma-4-12b-voice-interaction --out /tmp/eval_v17.json
python competition/audio_sft/eval_neutral_capabilities.py --tag v17_sft --adapter esceptico/gemma-4-12b-voice-interaction --out /tmp/neutral_v17.json
```

Training (downloads `esceptico/voice-interaction-audio` automatically):

```bash
python scripts/training/sft.py examples/sft/gemma4/gemma4-12b-audio-stream-v17-warmup.yaml --seed=42
python scripts/training/sft.py examples/sft/gemma4/gemma4-12b-audio-stream-v17-sft.yaml --seed=42
```

## What it builds on

`google/gemma-4-12B-it`, `SLURP` (CC-BY-NC-4.0), `MINDS-14`, `HeySQuAD_human`, `Smart-Turn v3.2`, `AMI`, `AsyncVoiceBench`, `Audio MultiChallenge`, `VoiceBench`, `cais/mmlu`, `openai/gsm8k`, `Silero VAD 6.3`, and `gpt-6.3-astra` / `gpt-6.2-sol`.

## Limits

Mid-sentence false interruption rate on Smart-Turn pauses is `52.5%`; mic volume affects far-field triggering; no explicit time awareness (timers) or image/video inputs; LLM-labelled data and limited dataset diversity. `SLURP` is CC-BY-NC-4.0.

## Acknowledgment

- Rules read and accepted by: @esceptico, 2026-12-07
