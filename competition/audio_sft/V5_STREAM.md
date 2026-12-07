# `halo_audio_v3` and `sft_v5_stream`

The v3 build copies checksummed v2 audio for unchanged examples. It re-synthesizes Q&A with an original question bank, including cues and delays, using Qwen3-TTS CustomVoice, VoiceDesign, and Qwen3-ForcedAligner. It adds short wait-only room-device and side conversations, and mixes separate text-only Q&A into roughly 10% of training rows. The generated manifest records licenses, source revisions, counts, timing checks, and hashes.

```sh
modal run --detach competition/audio_sft/modal_build_v3.py::main_v3
modal run --detach competition/audio_sft/modal_stream_v5.py::main \
  --mode train-eval --report-to trackio --trackio-space-id esceptico/halo-interaction-trackio
```

The training/evaluation app uses one H100 at a time on `public.ecr.aws/whitecircle/halo:hopper-1.3.0`. Training starts from pinned base weights, not the previous LoRA. The registry's parent names experiment lineage. The recipe is one epoch at `1e-4` with cosine decay, 5% warm-up, LoRA rank 16 / alpha 32, and wait weight 0.4. Omitting Trackio options disables logging. Train metrics, adapter, and both incremental KV-cache evaluation suites are under `/mnt/data/halo_audio_v3` on Modal's `halo-audio-data` volume.

The 78-clip `eval_v1` metadata and WAVs stay in v1 and are checked against the registered hashes. Only model-facing prompt/tool wrappers are adapted in memory; the files, timestamps, thresholds, and original scorer do not change. `eval_v3` keeps native references on disk; the runner projects successfully parsed tool calls for the ordered action/timing scorer. The deterministic answer matcher and semantic judge are reported separately.

The original Q&A and new negative dialogue text are made available under CC0 1.0. Source audio and source models retain their upstream licenses. Open Yap audio is from the CC BY 4.0 Hub sample, not the separately licensed full corpus.
