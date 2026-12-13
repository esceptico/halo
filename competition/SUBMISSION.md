# Submission

## Track

- Track: `ft-gemma`
- Model: `google/gemma-4-12B-it` (`43c9d014b231474fa7212dbb48a762566c2b255d`)
- Best-use tracks: `modal`, `openrouter`
- Team lead: `@esceptico`
- Public fork branch: `work`

## What changed and why

We fine-tuned `google/gemma-4-12B-it` with Halo into a continuous 200 ms full-duplex voice interaction model with strictly three native actions: `wait` (`<unused0>`), `say` (`<unused1>`), and non-blocking `call:delegate{query:"..."}`.

Core changes in Halo and the training pipeline:
- **Loss & collator fixes (`halo/data/audio_stream.py`, `halo/data/collators/audio_stream.py`, `halo/configs/sft.py`, `scripts/training/sft.py`):** fixed `batch_size=1` wait-weight cancellation in `compute_audio_stream_weighted_loss` (dividing by valid token count instead of `weights.sum()`), added boundary `audio_stream_decision_weight` (`3.0`), 1-tick grace masking (`ignore_wait_ticks`), and multi-turn written `history` conditioning.
- **100% audio-verified real-human dataset (`competition/audio_sft/build_dataset_v17_human.py`):** 1,355 audio clips (72.8% real-human positives from `SLURP`, `MINDS-14`, strided `HeySQuAD_human`; 71.4% real-human negatives from `Smart-Turn v3.2` pauses and 20 unseen `AMI` meetings; 374 verified async/cancel/copilot clips; 144 plain text anchors), with `gpt-6.3-astra` listening natively to every clip (`dur_auc=0.431`, `floor10_auc=0.478`).
- **Live web-search voice demo (`competition/audio_sft/modal_voice_demo.py`):** per-session mic buffers, 48 kHz AudioWorklet resampler, job-ID cancellation, Silero VAD quiet-window delivery, and OpenRouter/Exa live web search behind `delegate`.

## Result

Measured on 6 held-out real-human benchmarks (zero regex; `gpt-6.2-sol` structured JSON judge; full JSON logs in `competition/audio_sft/results/`):

- **AsyncVoiceBench (24 real-human async episodes):** tool start recall `0.0% → 100.0%`, cancel recall `0.0% → 33.3%`, follow-up answers `0.0% → 46.6%`, response quality `0.0 → 31.3`, naturalness `0.0 → 50.0`.
- **VoiceBench human-only (60 clips):** take-turn rate `0.0% → 100.0%`, holistic quality `0.0 → 35.0`.
- **Audio MultiChallenge (24 multi-turn dialogues):** take-turn rate `0.0% → 54.2%`, atomic rubric pass `0.0% → 28.0%`.
- **Smart-Turn human (80 clips):** EOT ROC-AUC `50.0 → 74.3`, take-turn rate `0.0% → 67.5%`, false interruption rate `52.5%` (median latency `220 ms`).
- **AMI unseen meetings (30 clips):** `100.0%` quiet (`0.0` false actions/hr).
- **General text (16 probes):** `93.75%` (`15/16`, matching base Gemma-4 `15/16`).

## How to reproduce

Inside stock Halo Docker (`halo:hopper-1.3.0`, 1× H100/H200, zero API tokens needed for deterministic suites):

```bash
python competition/audio_sft/eval_holistic_local.py --tag base_gemma4 --out /tmp/eval_base.json
python competition/audio_sft/eval_holistic_local.py --tag v17_sft --adapter esceptico/gemma-4-12b-halo-interaction-v17 --out /tmp/eval_v17.json
```

Training: `examples/sft/gemma4/gemma4-12b-audio-stream-v17-warmup.yaml` followed by `examples/sft/gemma4/gemma4-12b-audio-stream-v17-sft.yaml`.

## What it builds on

`google/gemma-4-12B-it`, `SLURP` (CC-BY-NC-4.0), `MINDS-14`, `HeySQuAD_human`, `Smart-Turn v3.2`, `AMI`, `AsyncVoiceBench`, `Audio MultiChallenge`, `VoiceBench`, `Silero VAD 6.3`, and `gpt-6.3-astra` / `gpt-6.2-sol`.

## Limits

Mid-sentence false interruption rate on `v17` ep2 is `52.5%` (`37.5%` on ep1); quiet far-field speech below training RMS can reduce trigger confidence; Gemma-4's 200 ms encoder occasionally mishears rare accented proper nouns. `SLURP` is CC-BY-NC-4.0.

## Acknowledgment

- Rules read and accepted by: @esceptico, 2026-12-07
