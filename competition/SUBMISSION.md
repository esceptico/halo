# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: `ft-gemma`
- Model: `google/gemma-4-12B-it`
- Category (optimization tracks): <!-- data-processing | tokenization | sft-step-time | async-rl | weight-sync | other -->
- Reference row (optimization tracks): <!-- the row ID, the same value as extra.reference_row in submission.yaml -->
- Best-use tracks: Modal is planned. The manifest lists none yet.
- Team lead: @esceptico
- Planned public branch: `work`

## What changed and why

Gemma can speak, wait or delegate. The [voice demo](audio_sft/modal_voice_demo.py) drops cancelled replies and waits for a pause before delivering a result. The [training labels](audio_sft/build_dataset_v15.py) keep later facts out of the initial request. They also distinguish stopping a job from replacing it.

## Result

The revised labels have no training result yet.

## How to reproduce

The [private preparation instructions](audio_sft/README.md) cover data and training. The public evaluation command remains open.

## What it builds on

[Silero VAD](https://pypi.org/project/silero-vad/6.3/) detects speech in the demo and the data builder. [FireRedVAD](https://github.com/FireRedTeam/FireRedVAD/tree/c30ec49e8cc69642b0ee65362eba11b9d11c6e54) provided an independent timing check. Earlier credits remain open.

## Limits

The demo worker has no live tools. The current adapter can miss spoken cancellations.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @esceptico, 2026-12-07
