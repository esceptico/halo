# Halo 200 ms Raw-Audio SFT Pipeline (`ft-gemma`)

## Live replies and v15 data

The [demo](modal_voice_demo.py) uses v14. Gemma can wait, speak or call `delegate`. The app labels worker replies separately. The worker has no live tools or account access.

Select a job and click **Cancel request** to close the local HTTP request and discard any queued answer. The provider may keep computing. Gemma can miss a spoken cancellation. **Hold worker replies** keeps finished answers queued until you release the hold and the conversation is quiet.

In a native query, `cancel previous request` withdraws the last job. Append a semicolon and a query to replace it. The [session](voice_session.py) also accepts `update previous request: …`. Ordinary queries leave other jobs running.

To prepare v15, keep the v12_v2 recordings and v14 training files on the private `halo-audio-data` volume. From the checkout, run the CPU job.

```bash
modal run competition/audio_sft/modal_halo_train.py --action prepare_v15
```

The [builder](build_dataset_v15.py) checks source hashes and writes `/mnt/data/halo_audio_v15_r2`. It reuses unchanged WAVs, removes future facts from handoffs, restores conditions and cuts some corrections after the stop phrase. Multi-step and parallel results carry their original operation and arguments, even when calls finished out of order. See `review.json` for exclusions, worker completion times and file hashes.

The builder and demo use [Silero VAD 6.3](https://pypi.org/project/silero-vad/6.3/). A worker reply needs five quiet ticks in a row, or one second. Speech, another action, playback or an audio backlog restarts the count. In training, Halo masks the worker receipt and trains the answer on the same tick. In the demo, the app displays the worker's own words and records them in Gemma's context.

Use the old v14 holdout for diagnostics only. The [open microphone generator](build_dataset_v12_v2.py) and [short noise generator](build_dataset_v14.py) used the same room recordings in both splits. Reserve separate speakers, tasks and room recordings before building a new evaluation.

Training requires a separate GPU job. Use `--action v15_sft` for a fresh warmup and adapter. Add `--smoke` for two temporary steps per stage or `--resume-warmup` to reuse a completed warmup. A full run refuses to overwrite checkpoints.

## Earlier training pipeline

Reproducible end-to-end pipeline for fine-tuning and deterministically evaluating `google/gemma-4-12B-it` (`gemma4_unified`) on 200 ms raw 16 kHz mono PCM WAV ticks with 3 streaming actions (`<wait>`, `<say>`, `<delegate>`) and `[bg] ...` async background injections.

### Files

- `scenarios.py`: Strictly disjoint train (185 custom + 15 real Open Yap = 200 clips) and held-out eval (60 custom + 18 public FDB v1.5 = 78 clips) specs with programmatic disjointness assertions across speakers, system prompts, clip IDs, and utterance texts.
- `tick_compiler.py`: 200 ms 16 kHz PCM WAV slicer and Arrow-safe Halo `messages` JSONL compiler.
- `eval_metrics.py`: Pure-Python deterministic scorer for false-trigger rate (custom hard negatives + FDB v1.5), trigger F1 & latency (ms), delegation accuracy & unnecessary delegation rate, `[bg]` weaving, TimeSpeak/CueSpeak joint window+content accuracy, and general Q&A.
- `modal_data_gen.py`: Modal app (separate data-gen image) for aligner verification (`Qwen/Qwen3-ForcedAligner-0.6B` vs `whisper-1`) and dataset generation with Apache-2.0 TTS (`Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice` + `hexgrad/Kokoro-82M`).
- `gemma4_12b_audio_sft.yaml`: Halo SFT LoRA config for `google/gemma-4-12B-it` (`q/k/v/o/gate/up/down_proj`, `r=16`, `alpha=32`, `max_length=4096`).
- `modal_train_eval.py`: Modal app running on the stock `public.ecr.aws/whitecircle/halo:hopper-1.3.0` image (zero changes to `pyproject.toml` or `uv.lock`) for base eval, Halo SFT training, and LoRA checkpoint eval.
- `test_audio_sft_pipeline.py`: Local unit tests for disjointness, Arrow-safe compilation, and deterministic scoring.

### Reproduce

```bash
# 1. Verify aligner accuracy and generate 5 ear-check TTS samples
modal run competition/audio_sft/modal_data_gen.py --mode verify

# 2. Build 200 ms WAV tick dataset on Modal volume `halo-audio-data`
modal run competition/audio_sft/modal_data_gen.py --mode build

# 3. Run base eval, Halo LoRA SFT training, and SFT checkpoint eval on H100
modal run competition/audio_sft/modal_train_eval.py --mode all
```

## Live training metrics

The streaming trainer defaults to `--report_to=none`, even when `TRACKIO_SPACE_ID` is set.
To stream optimizer steps, set `HF_TOKEN` to a Hugging Face token with write access and pass
`--report_to=trackio --trackio-space-id OWNER/SPACE --trackio-run-name RUN` to
`train_sft_stream.py`. If `TRACKIO_SPACE_ID` is set, omit `--trackio-space-id`.
The logger checks that the Space is private and batches every five steps without installing Trackio.

For a run that has already started, set `HF_TOKEN` and `TRACKIO_SPACE_ID` and tail its log:

```bash
python competition/audio_sft/trackio_live.py --tail-log /path/to/train.log --run-name RUN --follow
```

Use `--once` to upload one snapshot. The tailer uses only the steps printed in the log.
