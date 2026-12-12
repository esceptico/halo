"""Modal training and incremental KV-cache streaming evaluation for `sft_v3_stream`."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import modal

REPO_ROOT = str(Path(__file__).resolve().parents[2])
_LOCAL_DIRS = (".git", ".audit", ".arden-tmp", ".aws", ".codex", ".venv", ".ruff_cache", ".pytest_cache", "checkpoints")
SOURCE_EXCLUDES = [
    *[pattern for folder in _LOCAL_DIRS for pattern in (folder, f"{folder}/**")],
    "**/.env",
    "**/.env.*",
    "**/.DS_Store",
    "**/__pycache__",
    "**/__pycache__/**",
    "**/*.pyc",
    "**/*.pem",
    "**/*.key",
]
MODEL_ID = "google/gemma-4-12B-it"
DATA_ROOT = "/mnt/data/halo_audio_v1"
CHECKPOINT_DIR = f"{DATA_ROOT}/checkpoints/gemma4-12b-audio-sft-v3-stream"

app = modal.App("halo-audio-stream-v3")

# Stock Halo image — zero changes to pyproject.toml or uv.lock
_base_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .env(
        {
            "PYTHONPATH": "/workspace",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": "/mnt/hf/huggingface",
            "HF_DATASETS_CACHE": "/tmp/hf_datasets",
            "TMPDIR": "/tmp/halo_tmp",
            "TOKENIZERS_PARALLELISM": "false",
        }
    )
)
voice_image = _base_image.pip_install("silero-vad==6.3", extra_options="--no-deps")


def mount_source(image: modal.Image) -> modal.Image:
    return image.add_local_dir(REPO_ROOT, remote_path="/workspace", ignore=SOURCE_EXCLUDES)


halo_image = mount_source(_base_image)
hf_volume = modal.Volume.from_name("interaction-gemma-hf")
data_volume = modal.Volume.from_name("halo-audio-data")


def _load_hf_secret() -> dict[str, str]:
    env_path = Path(REPO_ROOT) / ".env"
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            if line.startswith("HF_TOKEN="):
                val = line.split("=", 1)[1].strip().strip('"').strip("'")
                if val:
                    return {"HF_TOKEN": val}
    return {}


hf_secret = modal.Secret.from_dict(_load_hf_secret())


def _verify_kv_cache_equivalence(
    model: Any,
    processor: Any,
    rec: dict[str, Any],
    wait_id: int,
    *,
    native: bool = False,
    single_tool: bool = False,
) -> float:
    """Verify incremental `past_key_values` forward matches full-sequence forward on 2 ticks."""
    from itertools import islice

    import numpy as np
    import torch

    from competition.audio_sft.stream_compiler import (
        AUDIO_TOKEN_ID,
        AUDIO_TOKENS_PER_TICK,
        build_stream_prefix_ids,
        iter_stream_audio,
    )

    native = native or single_tool
    device = next(model.parameters()).device
    fe = processor.feature_extractor
    prefix_ids = build_stream_prefix_ids(
        processor, str(rec["system_prompt"]), native=native, single_tool=single_tool
    )
    with_audio = iter_stream_audio(rec)
    frames = list(islice(with_audio, 2))
    with_audio.close()
    assert len(frames) == 2

    pcm_full = np.asarray(frames, dtype=np.float32).reshape(-1)
    fe_full = fe([pcm_full], sampling_rate=16_000, return_tensors="pt")
    full_ids = (
        prefix_ids
        + [AUDIO_TOKEN_ID] * AUDIO_TOKENS_PER_TICK
        + [wait_id]
        + [AUDIO_TOKEN_ID] * AUDIO_TOKENS_PER_TICK
    )
    full_mm = (
        [0] * len(prefix_ids)
        + [3] * AUDIO_TOKENS_PER_TICK
        + [0]
        + [3] * AUDIO_TOKENS_PER_TICK
    )

    with torch.inference_mode():
        out_full = model(
            input_ids=torch.tensor([full_ids], dtype=torch.long, device=device),
            attention_mask=torch.ones((1, len(full_ids)), dtype=torch.long, device=device),
            mm_token_type_ids=torch.tensor([full_mm], dtype=torch.long, device=device),
            input_features=fe_full["input_features"].to(device, dtype=torch.bfloat16),
            input_features_mask=fe_full["input_features_mask"].to(device),
            use_cache=False,
        )
        logits_full = out_full.logits[0, -1].float()

        # Incremental tick 0 -> tick 1
        pcm0 = np.asarray(frames[0], dtype=np.float32)
        fe0 = fe([pcm0], sampling_rate=16_000, return_tensors="pt")
        ids0 = prefix_ids + [AUDIO_TOKEN_ID] * AUDIO_TOKENS_PER_TICK
        mm0 = [0] * len(prefix_ids) + [3] * AUDIO_TOKENS_PER_TICK
        out0 = model(
            input_ids=torch.tensor([ids0], dtype=torch.long, device=device),
            mm_token_type_ids=torch.tensor([mm0], dtype=torch.long, device=device),
            input_features=fe0["input_features"].to(device, dtype=torch.bfloat16),
            input_features_mask=fe0["input_features_mask"].to(device),
            use_cache=True,
        )
        past_kv = out0.past_key_values

        pcm1 = np.asarray(frames[1], dtype=np.float32)
        fe1 = fe([pcm1], sampling_rate=16_000, return_tensors="pt")
        ids1 = [wait_id] + [AUDIO_TOKEN_ID] * AUDIO_TOKENS_PER_TICK
        out1 = model(
            input_ids=torch.tensor([ids1], dtype=torch.long, device=device),
            input_features=fe1["input_features"].to(device, dtype=torch.bfloat16),
            input_features_mask=fe1["input_features_mask"].to(device),
            past_key_values=past_kv,
            use_cache=True,
        )
        logits_inc = out1.logits[0, -1].float()

    max_diff = float((logits_full - logits_inc).abs().max().item())
    top1_match = int(logits_full.argmax().item()) == int(logits_inc.argmax().item())
    print(
        f"KV-cache equivalence check: max_abs_diff={max_diff:.5f}, top1_match={top1_match}",
        flush=True,
    )
    return max_diff


def _rollout_clip_kv_stream(
    model: Any,
    processor: Any,
    rec: dict[str, Any],
    prefix_ids: list[int],
    wait_id: int,
    nl_id: int,
    eos_ids: set[int],
    max_new_tokens: int = 48,
    *,
    native: bool = False,
    single_tool: bool = False,
    say_token: str = "<say>",
) -> list[dict[str, Any]]:
    """True incremental `past_key_values` 200 ms streaming rollout for one held-out clip."""
    import numpy as np
    import torch

    from competition.audio_sft.eval_metrics import parse_action
    from competition.audio_sft.stream_compiler import (
        AUDIO_TOKEN_ID,
        AUDIO_TOKENS_PER_TICK,
        iter_stream_audio,
        normalize_stream_action_for_eval,
        stream_bg_by_tick,
        stream_tick_count,
    )

    device = next(model.parameters()).device
    fe = processor.feature_extractor
    tok = processor.tokenizer

    native = native or single_tool
    if single_tool:
        from competition.audio_sft.stream_eval_v5 import normalize_native_action as gold_norm
        from competition.audio_sft.stream_eval_v6 import normalize_single_tool_action as pred_norm
    elif native:
        from competition.audio_sft.stream_eval_v5 import normalize_native_action as gold_norm

        pred_norm = gold_norm
    else:
        gold_norm = pred_norm = normalize_stream_action_for_eval
    n_ticks = stream_tick_count(rec)
    legacy = bool(rec.get("tick_paths"))
    bg_by_tick = stream_bg_by_tick(rec)
    if not legacy:
        from competition.audio_sft.eval_metrics_v2 import delegation_matches
        from competition.audio_sft.stream_compiler import stream_event_tick

        # Associate each live tool result with the preceding reference request (not a cancel).
        # Explicit stale/late results are environmental events independent of the model output.
        dispatched = [
            (e["t"], payload) for e in rec.get("events", [])
            for kind, payload in [parse_action(gold_norm(e["action"]))]
            if kind == "delegate" and not payload.lower().startswith("cancel ")
        ]
        requests_by_bg_tick: dict[int, list[tuple[str, str | None]]] = {}
        for bg in rec.get("bg_injections", []):
            idx = stream_event_tick(rec, bg["t"])
            text = bg["text"].strip()
            stale = (
                bool(bg.get("stale")) if native else
                rec.get("sub_slice") == "stale_bg" or text.startswith("[bg] Late result for canceled request:")
            )
            prior = [payload for t, payload in dispatched if t <= bg["t"]]
            request = None if stale else prior[-1]
            requests_by_bg_tick.setdefault(idx, []).append((text, request))
        live_requests: list[str] = []

    pending_bg_text = None
    if legacy and rec.get("slice") == "delegate_bg" and rec.get("needs_delegate") and rec.get("bg_injections"):
        pending_bg_text = rec["bg_injections"][0]["text"]
    dynamic_bg_tick: int | None = None

    has_delegated = False
    preds: list[dict[str, Any]] = []
    past_kv = None
    pending_tokens: list[int] = list(prefix_ids)

    with torch.inference_mode():
        for idx, frame in enumerate(iter_stream_audio(rec)):
            pcm = np.asarray(frame, dtype=np.float32)
            fe_out = fe([pcm], sampling_rate=16_000, return_tensors="pt")
            if not legacy and int(fe_out["input_features_mask"].sum()) != AUDIO_TOKENS_PER_TICK:
                raise ValueError(f"Clip {rec['clip_id']} tick {idx}: audio feature/token mismatch")
            input_features = fe_out["input_features"].to(device, dtype=torch.bfloat16)
            input_features_mask = fe_out["input_features_mask"].to(device)

            step_ids = list(pending_tokens) + [AUDIO_TOKEN_ID] * AUDIO_TOKENS_PER_TICK
            pending_tokens = []

            # Optional [bg] injection on tick `idx`
            if legacy:
                bg_lines = list(bg_by_tick.get(idx, [])) if has_delegated else []
                if dynamic_bg_tick is not None and idx == dynamic_bg_tick and pending_bg_text:
                    if pending_bg_text not in bg_lines:
                        bg_lines.append(pending_bg_text)
            else:
                bg_lines = [
                    text for text, request in requests_by_bg_tick.get(idx, [])
                    if request is None or any(delegation_matches(p, request) for p in live_requests)
                ]
            if bg_lines:
                bg_text = "\n" + "\n".join(bg_lines) + "\n"
                step_ids.extend(tok.encode(bg_text, add_special_tokens=False))

            kwargs: dict[str, Any] = {
                "input_ids": torch.tensor([step_ids], dtype=torch.long, device=device),
                "input_features": input_features,
                "input_features_mask": input_features_mask,
                "past_key_values": past_kv,
                "use_cache": True,
            }
            if past_kv is None:
                mm_ids = [3 if t == AUDIO_TOKEN_ID else 0 for t in step_ids]
                kwargs["mm_token_type_ids"] = torch.tensor([mm_ids], dtype=torch.long, device=device)

            out = model(**kwargs)
            past_kv = out.past_key_values
            next_tok = int(out.logits[0, -1].argmax().item())

            if next_tok == wait_id:
                pred = {"tick": idx, "text": "<wait>"}
                if not legacy or native:
                    pred.update(raw_text=".", bg=bg_lines)
                preds.append(pred)
                pending_tokens = [wait_id]
                continue

            # Autoregressively decode action until newline / EOS, keeping KV cache in sync
            gen_ids: list[int] = [next_tok]
            stop_tok_for_cache: int | None = None
            cur_tok = next_tok
            for _ in range(max_new_tokens - 1):
                if cur_tok == nl_id or cur_tok in eos_ids:
                    stop_tok_for_cache = cur_tok
                    break
                step_out = model(
                    input_ids=torch.tensor([[cur_tok]], dtype=torch.long, device=device),
                    past_key_values=past_kv,
                    use_cache=True,
                )
                past_kv = step_out.past_key_values
                cur_tok = int(step_out.logits[0, -1].argmax().item())
                if cur_tok == nl_id or cur_tok in eos_ids:
                    stop_tok_for_cache = cur_tok
                    break
                gen_ids.append(cur_tok)

            # Queue the final emitted token (usually `\n`) so the next tick sees exact training format
            if stop_tok_for_cache is not None:
                pending_tokens = [stop_tok_for_cache]
            else:
                pending_tokens = [gen_ids[-1], nl_id]

            raw_text = tok.decode(gen_ids, skip_special_tokens=not native)
            norm_input = raw_text
            if say_token != "<say>" and norm_input.startswith(say_token):
                norm_input = "<say> " + norm_input[len(say_token) :].lstrip()
            norm_text = pred_norm(norm_input)
            pred = {"tick": idx, "text": norm_text}
            if not legacy or native:
                pred.update(raw_text=raw_text, bg=bg_lines)
            preds.append(pred)

            kind, payload = parse_action(norm_text)
            if kind == "delegate":
                if not legacy:
                    cancel, sep, question = payload.partition(" ")
                    if cancel.lower() == "cancel" and sep:
                        live_requests = [p for p in live_requests if not delegation_matches(p, question)]
                    else:
                        live_requests.append(payload)
                has_delegated = True
                if dynamic_bg_tick is None and pending_bg_text is not None:
                    dynamic_bg_tick = min(idx + 2, n_ticks - 1)
                if rec.get("slice") in ("hard_neg", "fdb_v15"):
                    break
            elif kind == "say":
                break

    return preds


@app.function(
    image=halo_image,
    gpu="H100",
    volumes={"/mnt/hf": hf_volume, "/mnt/data": data_volume},
    secrets=[hf_secret],
    timeout=3600,
)
def train_stream_v3(
    epochs: int = 4,
    lr: float = 1.5e-4,
    wait_weight: float = 0.2,
    grad_accum: int = 8,
    lora_r: int = 16,
    lora_alpha: int = 32,
) -> dict[str, Any]:
    """Run stripped-wrapper weighted-loss streaming LoRA SFT on 1x H100."""
    import argparse

    from competition.audio_sft.train_sft_stream import train

    os.chdir("/workspace")
    data_volume.reload()
    for d in ("/tmp/hf_datasets", "/tmp/halo_tmp", CHECKPOINT_DIR):
        Path(d).mkdir(parents=True, exist_ok=True)

    args = argparse.Namespace(
        model_id=MODEL_ID,
        train_meta=f"{DATA_ROOT}/train_meta.jsonl",
        output_dir=CHECKPOINT_DIR,
        epochs=epochs,
        grad_accum=grad_accum,
        lr=lr,
        weight_decay=0.01,
        warmup_ratio=0.08,
        max_grad_norm=1.0,
        wait_weight=wait_weight,
        action_weight=1.0,
        lora_r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=0.05,
        seed=42,
    )
    metrics = train(args)
    hf_volume.commit()
    data_volume.commit()
    return metrics


@app.function(
    image=halo_image,
    gpu="H100",
    volumes={"/mnt/hf": hf_volume, "/mnt/data": data_volume},
    secrets=[hf_secret],
    timeout=1800,
)
def eval_stream_v3(
    adapter_path: str | None = CHECKPOINT_DIR,
    tag: str = "sft_v3_stream",
) -> dict[str, Any]:
    """Run incremental KV-cache streaming eval on all 78 disjoint eval clips on 1x H100."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor

    from competition.audio_sft.eval_metrics import score_predictions
    from competition.audio_sft.stream_compiler import (
        build_stream_prefix_ids,
        resolve_stream_special_ids,
    )

    t0 = time.time()
    os.chdir("/workspace")
    data_volume.reload()

    eval_meta_path = Path(DATA_ROOT) / "eval_meta.jsonl"
    eval_records = [
        json.loads(line)
        for line in eval_meta_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    print(f"=== STREAM KV-CACHE EVAL [{tag}]: {len(eval_records)} clips ===", flush=True)

    processor = AutoProcessor.from_pretrained(MODEL_ID)
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID,
        dtype=torch.bfloat16,
        device_map="cuda:0",
        attn_implementation="sdpa",
    )
    if adapter_path:
        print(f"Loading and merging LoRA adapter from {adapter_path}", flush=True)
        model = PeftModel.from_pretrained(model, str(adapter_path)).merge_and_unload()
    model.eval()
    load_s = round(time.time() - t0, 1)
    print(f"[{tag}] Model ready in {load_s}s", flush=True)

    wait_id, nl_id = resolve_stream_special_ids(processor.tokenizer)
    raw_eos = model.generation_config.eos_token_id or processor.tokenizer.eos_token_id
    eos_ids = set(raw_eos) if isinstance(raw_eos, (list, tuple, set)) else {int(raw_eos)}

    # Verify incremental KV-cache matches full forward pass before running all 78 clips
    kv_max_diff = _verify_kv_cache_equivalence(model, processor, eval_records[0], wait_id)

    prefix_cache: dict[str, list[int]] = {}
    predictions_by_id: dict[str, list[dict[str, Any]]] = {}
    t_eval0 = time.time()

    for i, rec in enumerate(eval_records):
        sp = str(rec["system_prompt"])
        if sp not in prefix_cache:
            prefix_cache[sp] = build_stream_prefix_ids(processor, sp)
        preds = _rollout_clip_kv_stream(
            model,
            processor,
            rec,
            prefix_ids=prefix_cache[sp],
            wait_id=wait_id,
            nl_id=nl_id,
            eos_ids=eos_ids,
        )
        predictions_by_id[rec["clip_id"]] = preds
        if (i + 1) % 10 == 0 or (i + 1) == len(eval_records):
            print(
                f"  [{tag}] {i + 1}/{len(eval_records)} clips "
                f"(eval_s={time.time() - t_eval0:.1f}s)",
                flush=True,
            )

    eval_only_s = round(time.time() - t_eval0, 1)
    total_wall_s = round(time.time() - t0, 1)

    scored = score_predictions(eval_records, predictions_by_id, tick_ms=200)
    scored["summary"]["tag"] = tag
    scored["summary"]["adapter_path"] = adapter_path
    scored["summary"]["wall_s"] = total_wall_s
    scored["summary"]["eval_only_s"] = eval_only_s
    scored["summary"]["load_s"] = load_s
    scored["summary"]["kv_cache_max_abs_diff"] = round(kv_max_diff, 5)

    eval_out_dir = Path(DATA_ROOT) / "eval"
    eval_out_dir.mkdir(parents=True, exist_ok=True)
    (eval_out_dir / f"{tag}_summary.json").write_text(json.dumps(scored, indent=2), encoding="utf-8")
    with (eval_out_dir / f"{tag}_preds.jsonl").open("w", encoding="utf-8") as f:
        for cid, plist in predictions_by_id.items():
            f.write(json.dumps({"clip_id": cid, "preds": plist}) + "\n")
    data_volume.commit()

    print(f"=== EVAL [{tag}] SUMMARY ===\n{json.dumps(scored['summary'], indent=2)}", flush=True)
    return {"scored": scored, "predictions_by_id": predictions_by_id}


@app.local_entrypoint()
def main(
    mode: str = "all",
    epochs: int = 4,
    lr: float = 1.5e-4,
    wait_weight: float = 0.2,
) -> None:
    out_dir = Path(REPO_ROOT) / ".arden-tmp" / "halo-eval-results"
    out_dir.mkdir(parents=True, exist_ok=True)

    if mode in ("train", "all"):
        tr = train_stream_v3.remote(epochs=epochs, lr=lr, wait_weight=wait_weight)
        (out_dir / "train_v3_stream_result.json").write_text(
            json.dumps(tr, indent=2), encoding="utf-8"
        )
        print(
            f"TRAIN V3 STREAM: wall_s={tr['wall_s']}s "
            f"loss={tr['initial_loss']}->{tr['final_loss']} "
            f"(wait={tr['final_wait_loss']}, act={tr['final_action_loss']})"
        )

    if mode in ("eval", "all"):
        res = eval_stream_v3.remote(adapter_path=CHECKPOINT_DIR, tag="sft_v3_stream")
        scored = res["scored"]
        preds = res["predictions_by_id"]
        (out_dir / "sft_v3_stream_summary.json").write_text(
            json.dumps(scored, indent=2), encoding="utf-8"
        )
        with (out_dir / "sft_v3_stream_preds.jsonl").open("w", encoding="utf-8") as f:
            for cid, plist in preds.items():
                f.write(json.dumps({"clip_id": cid, "preds": plist}) + "\n")
        print("SFT V3 STREAM SUMMARY:", json.dumps(scored["summary"], indent=2))
