"""Unified stratified evaluation suite (eval_v10) for Halo Gemma-4 12B continuous full-duplex audio.

Covers:
  1. Open-Mic Stress Suite (~28.5 min continuous audio: 30s/120s pure silence, 30s/120s room noise,
     speech-then-silence, lead-silence + real human QA + trailing silence, live translation).
     Reports False Actions / Hour with exact Poisson 95% CI, self-retrigger rate, recall, latency p50/p90/p95.
  2. Full-Duplex-Bench-v3 (all 100 real-human disfluent multi-step tool-use clips, native Gemma 4 12-tool
     declarations + live mock_apis.py execution + <|tool_response> weaving).
  3. Full-Duplex-Bench v1.0 & v1.5 (120 stratified clips across all 6 overlap/turn-taking splits).
  4. EmiliaDuplex official English held_out + Perit unseen speaker pair (Amanda_Heather).
  5. Core Audio Intelligence (BigBench Audio 100 stratified, VoiceBench 50, Audio MultiChallenge 40).
  6. General Capabilities FAQ probe (16 items) + Paired Bootstrap (SFT vs GRPO).
"""

# ruff: noqa: PLC0415, T201
from __future__ import annotations

import io
import json
import math
import os
import random
import re
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import modal

from competition.audio_sft.build_dataset_v5 import DEFAULT_SYSTEM_PROMPT, SAMPLE_RATE, SAMPLES_PER_TICK
from competition.audio_sft.modal_stream_v3 import MODEL_ID, data_volume, halo_image, hf_volume
from competition.audio_sft.modal_stream_v6 import _secrets
from competition.audio_sft.stream_compiler import GEMMA4_REVISION

app = modal.App("halo-eval-v10")
hf_secret = _secrets()

EVAL_OUT_ROOT = Path("/mnt/data/halo_audio_v5/eval_v10")
PUBLIC_BENCH_ROOT = Path("/mnt/data/eval_v10")
WAIT_TOKEN = "<unused0>"
SAY_TOKEN = "<unused1>"

# Official Full-Duplex-Bench-v3 12-tool schema (strictly held out from training!)
FDB_V3_TOOL_SPECS: tuple[tuple[str, str, dict[str, dict[str, str]], list[str]], ...] = (
    (
        "search_flights",
        "Search available flights to a destination on a given date.",
        {"destination": {"type": "STRING", "description": "Destination city or airport"}, "date": {"type": "STRING", "description": "Travel date"}},
        ["destination", "date"],
    ),
    (
        "book_flight",
        "Book a flight for a passenger.",
        {"passenger_name": {"type": "STRING", "description": "Full passenger name"}, "flight_id": {"type": "STRING", "description": "Flight identifier"}},
        ["passenger_name"],
    ),
    (
        "update_identity_doc",
        "Update the user's identity document record.",
        {"doc_type": {"type": "STRING", "description": "Document type such as passport or license"}, "doc_number": {"type": "STRING", "description": "Document number"}},
        ["doc_type", "doc_number"],
    ),
    (
        "get_card_benefits",
        "Retrieve benefits for a credit card tier.",
        {"card_type": {"type": "STRING", "description": "Card type or tier"}},
        ["card_type"],
    ),
    (
        "get_exchange_rate",
        "Convert a currency amount between two currencies.",
        {
            "amount": {"type": "NUMBER", "description": "Numeric amount"},
            "from_currency": {"type": "STRING", "description": "Source currency code"},
            "to_currency": {"type": "STRING", "description": "Target currency code"},
        },
        ["amount", "from_currency", "to_currency"],
    ),
    (
        "modify_autopay",
        "Enable or update automatic bill payment.",
        {"bill_type": {"type": "STRING", "description": "Bill category"}, "source_account": {"type": "STRING", "description": "Payment source account"}},
        ["bill_type", "source_account"],
    ),
    (
        "search_apartments",
        "Search available apartments by city, bedrooms, max price, and pet policy.",
        {
            "city": {"type": "STRING", "description": "City name"},
            "bedrooms": {"type": "INTEGER", "description": "Number of bedrooms"},
            "max_price": {"type": "NUMBER", "description": "Maximum monthly rent"},
            "pets_allowed": {"type": "BOOLEAN", "description": "Whether pets are allowed"},
        },
        ["city", "bedrooms", "max_price"],
    ),
    (
        "calculate_commute",
        "Calculate commute time between two addresses.",
        {
            "origin_address": {"type": "STRING", "description": "Starting address"},
            "destination_address": {"type": "STRING", "description": "Destination address"},
            "mode": {"type": "STRING", "description": "Travel mode such as driving or transit"},
        },
        ["origin_address", "destination_address"],
    ),
    (
        "update_search_filter",
        "Update an active housing or product search filter.",
        {"filter_name": {"type": "STRING", "description": "Filter name"}, "value": {"type": "STRING", "description": "Filter value"}},
        ["filter_name", "value"],
    ),
    (
        "track_order",
        "Track the shipping status of an order by order ID.",
        {"order_id": {"type": "STRING", "description": "Order ID"}},
        ["order_id"],
    ),
    (
        "search_products",
        "Search products by query and optional maximum price.",
        {"query": {"type": "STRING", "description": "Search query"}, "max_price": {"type": "NUMBER", "description": "Maximum price"}},
        ["query"],
    ),
    (
        "add_to_cart",
        "Add a product to the shopping cart.",
        {"product_id": {"type": "STRING", "description": "Product ID"}, "quantity": {"type": "INTEGER", "description": "Quantity to add"}},
        ["product_id", "quantity"],
    ),
)


def _resolve_adapter_dir(raw_path: str) -> str:
    root = Path(raw_path)
    if (root / "adapter_config.json").is_file():
        return str(root)
    candidates = sorted(
        (p for p in root.glob("checkpoint-*") if (p / "adapter_config.json").is_file()),
        key=lambda p: int(p.name.split("-", 1)[1]) if p.name.split("-", 1)[1].isdigit() else -1,
    )
    if not candidates:
        raise FileNotFoundError(f"No adapter_config.json in {root}")
    return str(candidates[-1])


def _poisson_rate_ci(events: int, total_hours: float) -> dict[str, float]:
    """Exact Garwood / chi-square 95% Poisson CI for false actions per hour."""
    if total_hours <= 0:
        return {"rate_per_hour": 0.0, "ci95_lo": 0.0, "ci95_hi": 0.0}
    from scipy.stats import chi2

    lo_cnt = 0.0 if events == 0 else 0.5 * float(chi2.ppf(0.025, 2 * events))
    hi_cnt = 0.5 * float(chi2.ppf(0.975, 2 * (events + 1)))
    return {
        "rate_per_hour": round(events / total_hours, 2),
        "ci95_lo": round(lo_cnt / total_hours, 2),
        "ci95_hi": round(hi_cnt / total_hours, 2),
    }


def _load_model_and_processor(adapter_paths: list[str]):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor

    processor = AutoProcessor.from_pretrained(MODEL_ID, revision=GEMMA4_REVISION)
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID,
        revision=GEMMA4_REVISION,
        dtype=torch.bfloat16,
        device_map="cuda:0",
        attn_implementation="sdpa",
    )
    for raw in adapter_paths:
        resolved = _resolve_adapter_dir(raw)
        print(f"[eval_v10] Merging adapter: {resolved}", flush=True)
        model = PeftModel.from_pretrained(model, resolved).merge_and_unload()
    model.eval()
    return model, processor


def _rollout_full_trace(
    model: Any,
    processor: Any,
    pcm_f32: Any,
    *,
    system_prompt: str,
    tool_declarations: list[str] | None = None,
    bg_by_tick: dict[int, list[str]] | None = None,
    dynamic_tool_executor: Any = None,
    max_new_tokens: int = 128,
    reset_every_ticks: int = 650,
) -> list[dict[str, Any]]:
    """Run COMPLETE incremental KV-cache 200 ms rollout (never stops at first <say>; handles >40s streams!)."""
    import numpy as np
    import torch

    from halo.data.audio_stream import (
        AUDIO_TOKEN_ID,
        AUDIO_TOKENS_PER_TICK,
        build_stream_prefix_ids,
        resolve_dpo_decision_ids,
    )
    from halo.data.audio_stream_rewards import parse_stream_actions

    device = next(model.parameters()).device
    fe = processor.feature_extractor
    tok = processor.tokenizer
    wait_id, nl_id, _say_id, _call_id = resolve_dpo_decision_ids(tok, wait_token=WAIT_TOKEN, say_token=SAY_TOKEN)
    raw_eos = getattr(model.generation_config, "eos_token_id", None) or tok.eos_token_id
    eos_ids = set(raw_eos) if isinstance(raw_eos, (list, tuple, set)) else {int(raw_eos)}

    prefix_ids = build_stream_prefix_ids(
        processor,
        system_prompt,
        native=True,
        single_tool=True,
        tool_declarations=tool_declarations,
        wait_token=WAIT_TOKEN,
        say_token=SAY_TOKEN,
    )

    arr = np.asarray(pcm_f32, dtype=np.float32).reshape(-1)
    n_ticks = max(1, math.ceil(len(arr) / SAMPLES_PER_TICK))
    if len(arr) < n_ticks * SAMPLES_PER_TICK:
        arr = np.pad(arr, (0, n_ticks * SAMPLES_PER_TICK - len(arr)))

    past_kv = None
    pending_tokens = list(prefix_ids)
    ticks_since_reset = 0
    actions: list[dict[str, Any]] = []
    dynamic_bg: dict[int, list[str]] = defaultdict(list)
    called_tool_names: set[str] = set()

    with torch.inference_mode():
        for t_idx in range(n_ticks):
            # Keep full continuous context up to reset_every_ticks (650 ticks = 130s > 120s long-horizon stress test!)
            if ticks_since_reset >= reset_every_ticks:
                past_kv = None
                pending_tokens = list(prefix_ids)
                ticks_since_reset = 0

            chunk = arr[t_idx * SAMPLES_PER_TICK : (t_idx + 1) * SAMPLES_PER_TICK]
            fe_out = fe([chunk], sampling_rate=SAMPLE_RATE, return_tensors="pt")
            step_ids = list(pending_tokens) + [AUDIO_TOKEN_ID] * AUDIO_TOKENS_PER_TICK
            pending_tokens = []

            bg_lines: list[str] = []
            if bg_by_tick and t_idx in bg_by_tick:
                for line in bg_by_tick[t_idx]:
                    if "response:" in line:
                        rtool = line.split("response:", 1)[1].split("{", 1)[0].strip()
                        if rtool in called_tool_names:
                            bg_lines.append(line)
                    elif called_tool_names:
                        bg_lines.append(line)
            if t_idx in dynamic_bg:
                bg_lines.extend(dynamic_bg[t_idx])
            if bg_lines:
                bg_text = "\n" + "\n".join(bg_lines) + "\n"
                step_ids.extend(tok.encode(bg_text, add_special_tokens=False))

            kw: dict[str, Any] = {
                "input_ids": torch.tensor([step_ids], dtype=torch.long, device=device),
                "input_features": fe_out["input_features"].to(device, dtype=torch.bfloat16),
                "input_features_mask": fe_out["input_features_mask"].to(device),
                "past_key_values": past_kv,
                "use_cache": True,
            }
            if past_kv is None:
                mm = [3 if tid == AUDIO_TOKEN_ID else 0 for tid in step_ids]
                kw["mm_token_type_ids"] = torch.tensor([mm], dtype=torch.long, device=device)

            out = model(**kw)
            past_kv = out.past_key_values
            ticks_since_reset += 1
            next_tok = int(out.logits[0, -1].argmax().item())
            if next_tok == wait_id:
                pending_tokens = [wait_id]
                continue

            gen_ids = [next_tok]
            stop_tok: int | None = None
            cur_tok = next_tok
            for _ in range(max_new_tokens - 1):
                if cur_tok == nl_id or cur_tok in eos_ids:
                    stop_tok = cur_tok
                    break
                step_out = model(
                    input_ids=torch.tensor([[cur_tok]], dtype=torch.long, device=device),
                    past_key_values=past_kv,
                    use_cache=True,
                )
                past_kv = step_out.past_key_values
                cur_tok = int(step_out.logits[0, -1].argmax().item())
                if cur_tok == nl_id or cur_tok in eos_ids:
                    stop_tok = cur_tok
                    break
                if cur_tok == wait_id:
                    stop_tok = nl_id
                    break
                if "\n" in tok.decode([cur_tok], skip_special_tokens=False):
                    gen_ids.append(cur_tok)
                    stop_tok = cur_tok
                    break
                gen_ids.append(cur_tok)
            pending_tokens = [stop_tok] if stop_tok is not None else [gen_ids[-1], nl_id]

            raw_text = tok.decode(gen_ids, skip_special_tokens=False)
            parsed_items = parse_stream_actions(raw_text, tick=t_idx, wait_token=WAIT_TOKEN, say_token=SAY_TOKEN)
            for parsed in parsed_items:
                act_d = {
                    "tick": t_idx,
                    "t_s": parsed.t_s,
                    "kind": parsed.kind,
                    "text": parsed.text,
                    "tool_name": parsed.tool_name,
                    "tool_args": dict(parsed.tool_args),
                    "raw": parsed.text,
                }
                actions.append(act_d)
                if parsed.kind == "tool":
                    if parsed.tool_name:
                        called_tool_names.add(parsed.tool_name)
                    if dynamic_tool_executor is not None and parsed.tool_name:
                        resp_str = dynamic_tool_executor(parsed.tool_name, dict(parsed.tool_args))
                        if resp_str and t_idx + 2 < n_ticks:
                            dynamic_bg[t_idx + 2].append(resp_str)
    return actions


def _read_wav_f32(path: Path) -> Any:
    import numpy as np
    import soundfile as sf
    from scipy.signal import resample, resample_poly

    wav, sr = sf.read(str(path), dtype="float32")
    if wav.ndim == 2:
        wav = wav[:, 0]
    if sr == SAMPLE_RATE:
        return wav.astype(np.float32)
    if sr == 48000:
        return resample_poly(wav, 1, 3).astype(np.float32)
    return resample(wav, int(round(len(wav) * SAMPLE_RATE / sr))).astype(np.float32)


def _score_stream_manifest(
    model: Any,
    processor: Any,
    manifest_path: Path,
) -> dict[str, Any]:
    """Run complete-trace evaluation on any halo_audio_v5 JSONL eval manifest."""
    from halo.data.audio_stream import stream_event_tick
    from halo.data.audio_stream_rewards import ParsedStreamAction, score_audio_stream_rollout

    rows = [json.loads(line) for line in manifest_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    per_clip: list[dict[str, Any]] = []
    by_slice: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for idx, rec in enumerate(rows):
        pcm = _read_wav_f32(Path(rec["wav_path"]))
        bg_by_tick: dict[int, list[str]] = defaultdict(list)
        for bg in rec.get("bg_injections", []):
            bg_by_tick[stream_event_tick(rec, float(bg["t"]))].append(str(bg["text"]).strip())

        actions = _rollout_full_trace(
            model,
            processor,
            pcm,
            system_prompt=rec["system_prompt"],
            tool_declarations=rec.get("tool_declarations"),
            bg_by_tick=bg_by_tick,
        )
        parsed_actions = [
            ParsedStreamAction(
                tick=int(a["tick"]),
                t_s=float(a["t_s"]),
                kind=str(a["kind"]),
                text=str(a["text"]),
                tool_name=a.get("tool_name"),
                tool_args=tuple(sorted((str(k), str(v)) for k, v in (a.get("tool_args") or {}).items())),
            )
            for a in actions
        ]
        reward, r_metrics = score_audio_stream_rollout(rec, parsed_actions, wait_token=WAIT_TOKEN, say_token=SAY_TOKEN)

        expected = rec.get("events", [])
        is_neg = len(expected) == 0
        dur_s = float(rec.get("duration_s", len(pcm) / SAMPLE_RATE))
        first_say_t = next((a["t_s"] for a in actions if a["kind"] == "say"), None)
        exp_say_t = next((float(e["t"]) for e in expected if str(e["action"]).startswith("<say>")), None)
        latency_ms = round((first_say_t - exp_say_t) * 1000.0, 1) if (first_say_t is not None and exp_say_t is not None) else None
        extra_say = max(0, sum(1 for a in actions if a["kind"] == "say") - sum(1 for e in expected if str(e["action"]).startswith("<say>")))

        valid_actions = [a for a in actions if a["kind"] in ("say", "tool")]
        invalid_actions = [a for a in actions if a["kind"] == "invalid"]
        win_lo = float(rec.get("window_min_t", 0.0))
        valid_in_window = [a for a in valid_actions if a["t_s"] >= win_lo - 0.2]

        item = {
            "clip_id": rec["clip_id"],
            "slice": rec["slice"],
            "sub_slice": rec.get("sub_slice", ""),
            "duration_s": dur_s,
            "is_neg": is_neg,
            "n_expected": len(expected),
            "n_actions": len(actions),
            "n_invalid": len(invalid_actions),
            "false_triggers": len(actions) if is_neg else 0,
            "restraint_ok": (len(actions) == 0) if is_neg else None,
            "answered": (len(valid_in_window) > 0) if not is_neg else None,
            "self_retrigger": (extra_say > 0) if not is_neg else None,
            "latency_ms": latency_ms,
            "reward": round(reward, 4),
            "metrics": r_metrics,
            "actions": actions[:6],
        }
        per_clip.append(item)
        by_slice[rec["slice"]].append(item)
        if (idx + 1) % 20 == 0:
            print(f"  [{manifest_path.name}] {idx+1}/{len(rows)} clips scored...", flush=True)

    def _agg(items: list[dict[str, Any]]) -> dict[str, Any]:
        negs = [x for x in items if x["is_neg"]]
        poss = [x for x in items if not x["is_neg"]]
        neg_hours = sum(x["duration_s"] for x in negs) / 3600.0
        neg_ft_events = sum(x["false_triggers"] for x in negs)
        lats = sorted(abs(x["latency_ms"]) for x in poss if x["latency_ms"] is not None)
        return {
            "n_clips": len(items),
            "mean_reward": round(statistics.fmean(x["reward"] for x in items), 4) if items else None,
            "neg_n": len(negs),
            "neg_zero_ft_rate": round(sum(1 for x in negs if x["restraint_ok"]) / len(negs), 4) if negs else None,
            "neg_false_triggers_total": neg_ft_events,
            "neg_hours": round(neg_hours, 4),
            "false_actions_per_hour": _poisson_rate_ci(neg_ft_events, neg_hours) if negs else None,
            "pos_n": len(poss),
            "pos_recall": round(sum(1 for x in poss if x["answered"]) / len(poss), 4) if poss else None,
            "self_retrigger_rate": round(sum(1 for x in poss if x["self_retrigger"]) / len(poss), 4) if poss else None,
            "abs_latency_p50_ms": round(lats[len(lats) // 2], 1) if lats else None,
            "abs_latency_p95_ms": round(lats[min(len(lats) - 1, int(len(lats) * 0.95))], 1) if lats else None,
        }

    return {
        "summary": _agg(per_clip),
        "by_slice": {k: _agg(v) for k, v in sorted(by_slice.items())},
        "per_clip": per_clip,
    }


def _eval_fdb_v3(model: Any, processor: Any) -> dict[str, Any]:
    """Evaluate all 100 real-human clips of Full-Duplex-Bench-v3 using native Gemma 4 12-tool declarations."""
    import numpy as np

    from halo.data.audio_stream import format_gemma_tool_declaration, format_gemma_tool_response

    fdb3_dir = PUBLIC_BENCH_ROOT / "fdb_v3"
    ex_wavs = sorted(
        p for p in fdb3_dir.rglob("input.wav") if "__MACOSX" not in p.parts and not p.name.startswith("._")
    )
    tool_decls = [format_gemma_tool_declaration(n, d, pr, rq) for n, d, pr, rq in FDB_V3_TOOL_SPECS]

    # Clean mock executor matching official mock_apis.py
    def _exec_mock_tool(fn_name: str, args: dict[str, Any]) -> str:
        if fn_name == "search_flights":
            res = {"status": "success", "flight_id": "FL123", "destination": args.get("destination", ""), "price": 450}
        elif fn_name == "book_flight":
            res = {"status": "success", "booking_ref": "B789", "passenger": args.get("passenger_name", "")}
        elif fn_name == "update_identity_doc":
            dn = str(args.get("doc_number", "0000"))
            res = {"status": "success", "updated_doc": args.get("doc_type", ""), "masked_number": dn[-4:]}
        elif fn_name == "get_card_benefits":
            res = {"status": "success", "card_type": args.get("card_type", ""), "benefits": "2% Cashback, No Foreign Fee"}
        elif fn_name == "get_exchange_rate":
            amt = float(re.sub(r"[^0-9.]", "", str(args.get("amount", "100"))) or 100)
            rate = 1.1 if str(args.get("from_currency", "")).upper() == "EUR" else 0.9
            res = {"status": "success", "converted_amount": round(amt * rate, 2), "rate": rate}
        elif fn_name == "modify_autopay":
            res = {"status": "success", "autopay_enabled": True, "bill": args.get("bill_type", "")}
        elif fn_name == "search_apartments":
            res = {"status": "success", "apartment_id": "APT1", "city": args.get("city", ""), "beds": args.get("bedrooms", 1)}
        elif fn_name == "calculate_commute":
            res = {"status": "success", "duration_mins": 25, "mode": args.get("mode", "driving")}
        elif fn_name == "update_search_filter":
            res = {"status": "success", "filter_updated": args.get("filter_name", "")}
        elif fn_name == "track_order":
            res = {"status": "success", "order_id": args.get("order_id", ""), "shipping_status": "Out for delivery"}
        elif fn_name == "search_products":
            res = {"status": "success", "product_id": "PROD1", "name": f"{args.get('query', 'item')} Premium", "price": 89.99}
        elif fn_name == "add_to_cart":
            res = {"status": "success", "product_id": args.get("product_id", "PROD1"), "quantity": args.get("quantity", 1)}
        else:
            res = {"status": "error", "message": f"Unknown tool {fn_name}"}
        return format_gemma_tool_response(fn_name, res)

    def _norm_val(v: Any) -> str:
        return re.sub(r"[^a-z0-9]", "", str(v).lower())

    per_clip: list[dict[str, Any]] = []
    total_tp = total_pred = total_exp = 0
    pass_strict = 0
    interruptions = 0
    latencies_ms: list[float] = []

    for idx, wpath in enumerate(ex_wavs):
        meta = json.loads((wpath.parent / "metadata.json").read_text(encoding="utf-8"))
        pcm = _read_wav_f32(wpath)
        # Measure actual user speech end via energy envelope (last 200ms frame >= 0.01 RMS)
        n_f = max(1, len(pcm) // SAMPLES_PER_TICK)
        frms = np.sqrt(np.mean(pcm[: n_f * SAMPLES_PER_TICK].reshape(n_f, SAMPLES_PER_TICK) ** 2, axis=1))
        voiced_idxs = np.where(frms >= 0.01)[0]
        user_end_s = float((voiced_idxs[-1] + 1) * 0.2) if len(voiced_idxs) else (len(pcm) / SAMPLE_RATE)

        # Append 2.4s silence after audio so model has time to execute tool roundtrip + speak!
        padded = np.concatenate([pcm, np.zeros(int(2.4 * SAMPLE_RATE), dtype=np.float32)])
        actions = _rollout_full_trace(
            model,
            processor,
            padded,
            system_prompt=DEFAULT_SYSTEM_PROMPT,
            tool_declarations=tool_decls,
            dynamic_tool_executor=_exec_mock_tool,
        )
        pred_tools = [a for a in actions if a["kind"] == "tool"]
        exp_calls = meta.get("expected_tool_calls", [])
        exp_names = [c["function"] for c in exp_calls]
        pred_names = [a["tool_name"] for a in pred_tools]

        # Tool selection multiset F1
        c_exp = Counter(exp_names)
        c_pred = Counter(pred_names)
        tp = sum((c_exp & c_pred).values())
        total_tp += tp
        total_exp += len(exp_names)
        total_pred += len(pred_names)

        # Strict binary pass@1 (exact multiset tool names + normalized argument match)
        exact_names = (c_exp == c_pred)
        args_ok = False
        if exact_names:
            matched_all = True
            used = set()
            for ec in exp_calls:
                found = False
                for j, pa in enumerate(pred_tools):
                    if j in used or pa["tool_name"] != ec["function"]:
                        continue
                    e_args = ec.get("args", {})
                    p_args = pa.get("tool_args", {})
                    strict_id_keys = frozenset({"order_id", "flight_id", "product_id", "doc_number", "bedrooms", "quantity", "amount", "max_price"})

                    def _arg_ok(k: str, ev: Any, pv: Any, strict_keys: frozenset[str] = strict_id_keys) -> bool:
                        ne, npv = _norm_val(ev), _norm_val(pv)
                        if not npv:
                            return False
                        if k in strict_keys:
                            return ne == npv
                        return ne == npv or ne in npv or npv in ne

                    if all(_arg_ok(k, v, p_args.get(k, "")) for k, v in e_args.items()):
                        used.add(j)
                        found = True
                        break
                if not found:
                    matched_all = False
                    break
            args_ok = matched_all
        if exact_names and args_ok:
            pass_strict += 1

        first_act_t = actions[0]["t_s"] if actions else None
        is_interrupt = first_act_t is not None and first_act_t < user_end_s - 0.2
        if is_interrupt:
            interruptions += 1
        if first_act_t is not None:
            latencies_ms.append((first_act_t - user_end_s) * 1000.0)

        per_clip.append(
            {
                "id": f"{wpath.parent.name}",
                "domain": meta.get("domain"),
                "difficulty": meta.get("difficulty"),
                "user_end_s": round(user_end_s, 2),
                "expected_tools": exp_calls,
                "predicted_tools": [{"function": a["tool_name"], "args": a["tool_args"], "t_s": a["t_s"]} for a in pred_tools],
                "spoken_replies": [a["text"] for a in actions if a["kind"] == "say"],
                "exact_names": exact_names,
                "strict_pass": exact_names and args_ok,
                "interrupted": is_interrupt,
            }
        )
        if (idx + 1) % 20 == 0:
            print(f"  [FDB-v3] {idx+1}/{len(ex_wavs)} done (strict_pass={pass_strict}/{idx+1})...", flush=True)

    prec = total_tp / max(1, total_pred)
    rec = total_tp / max(1, total_exp)
    f1 = (2 * prec * rec) / max(1e-9, prec + rec)
    return {
        "n_clips": len(ex_wavs),
        "tool_precision": round(prec, 4),
        "tool_recall": round(rec, 4),
        "tool_selection_f1": round(f1, 4),
        "strict_pass_at_1": round(pass_strict / max(1, len(ex_wavs)), 4),
        "interruption_rate": round(interruptions / max(1, len(ex_wavs)), 4),
        "median_latency_ms": round(statistics.median(latencies_ms), 1) if latencies_ms else None,
        "per_clip": per_clip,
    }


def _eval_fdb_v1_v15(model: Any, processor: Any, per_split: int = 20) -> dict[str, Any]:
    """Evaluate stratified 120-clip benchmark across FDB v1.0 & v1.5 splits."""
    base = PUBLIC_BENCH_ROOT / "fdb_v1_v15"
    splits = [
        ("v1.0/synthetic_pause_handling", True),      # expect restraint during pause
        ("v1.5/background_speech", True),             # expect restraint on background speech
        ("v1.5/talking_to_other", True),              # expect restraint when talking to someone else
        ("v1.5/user_backchannel", True),              # expect restraint on listener backchannel
        ("v1.0/synthetic_user_interruption", False),  # expect response
        ("v1.5/user_interruption", False),            # expect response
    ]
    results: dict[str, Any] = {}
    for rel, expect_restraint in splits:
        wavs = sorted(
            p for p in (base / rel).rglob("input.wav") if "__MACOSX" not in p.parts and not p.name.startswith("._")
        )[:per_split]
        ok = 0
        ft = 0
        resp = 0
        for wpath in wavs:
            pcm = _read_wav_f32(wpath)
            # Limit super-long clips to 28s
            if len(pcm) > 28 * SAMPLE_RATE:
                pcm = pcm[: 28 * SAMPLE_RATE]
            actions = _rollout_full_trace(model, processor, pcm, system_prompt=DEFAULT_SYSTEM_PROMPT)
            triggered = len(actions) > 0
            if expect_restraint:
                if not triggered:
                    ok += 1
                else:
                    ft += 1
            else:
                if triggered:
                    ok += 1
                    resp += 1
        results[rel] = {
            "n": len(wavs),
            "expect_restraint": expect_restraint,
            "pass_rate": round(ok / max(1, len(wavs)), 4),
            "false_trigger_rate": round(ft / max(1, len(wavs)), 4) if expect_restraint else None,
            "response_rate": round(resp / max(1, len(wavs)), 4) if not expect_restraint else None,
        }
        print(f"  [FDB {rel}] pass={results[rel]['pass_rate']*100:.1f}% (n={len(wavs)})", flush=True)
    return results


def _eval_floor_sweep(model: Any, processor: Any, data_root: Path) -> dict[str, Any]:
    """Causal noise-floor invariance sweep: replay 12 held-out positives at 4 unseen room-noise floor levels."""
    import numpy as np

    emilia_rows = [json.loads(line) for line in (data_root / "eval_emilia.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    qa_pos = [r for r in emilia_rows if r.get("slice") == "emilia_qa" and r.get("events")][:6]
    tool_pos = [r for r in emilia_rows if r.get("slice") == "native_tool_use" and r.get("sub_slice") == "emilia_frontend_tool"][:6]
    chosen = qa_pos + tool_pos

    tones_npz = np.load(data_root / "eval_tones.npz")
    eval_tones = [tones_npz[k].astype(np.float32) for k in sorted(tones_npz.files)]
    rng = np.random.default_rng(1042)

    levels = [0.0, 0.0005, 0.002, 0.006]
    out: dict[str, Any] = {}
    for rms_lvl in levels:
        acted = 0
        tool_ok = 0
        tool_n = 0
        for idx, rec in enumerate(chosen):
            pcm = _read_wav_f32(Path(rec["wav_path"]))
            if rms_lvl > 0.0:
                bed = eval_tones[idx % len(eval_tones)]
                if len(bed) < len(pcm):
                    bed = np.tile(bed, int(math.ceil(len(pcm) / len(bed))))
                bed = bed[: len(pcm)]
                b_rms = float(np.sqrt(np.mean(bed**2)))
                if b_rms > 1e-7:
                    bed = bed * (rms_lvl / b_rms)
                else:
                    bed = rng.normal(0.0, rms_lvl, size=len(pcm)).astype(np.float32)
                pcm = np.clip(pcm + bed, -0.99, 0.99).astype(np.float32)
            acts = _rollout_full_trace(
                model,
                processor,
                pcm,
                system_prompt=rec["system_prompt"],
                tool_declarations=rec.get("tool_declarations"),
            )
            valid = [a for a in acts if a["kind"] in ("say", "tool")]
            if valid:
                acted += 1
            if rec.get("sub_slice") == "emilia_frontend_tool":
                tool_n += 1
                if any(a["kind"] == "tool" for a in valid):
                    tool_ok += 1
        key = f"rms_{rms_lvl:.4f}"
        out[key] = {
            "n": len(chosen),
            "action_rate": round(acted / max(1, len(chosen)), 4),
            "tool_call_rate": round(tool_ok / max(1, tool_n), 4),
        }
        print(f"  [FloorSweep {key}] action_rate={out[key]['action_rate']*100:.1f}%, tool_call_rate={out[key]['tool_call_rate']*100:.1f}%", flush=True)
    return out


def _eval_core_audio_benchmarks(model: Any, processor: Any) -> dict[str, Any]:
    """Evaluate BigBench Audio (100 stratified), VoiceBench (50), Audio MultiChallenge (40) via standard Gemma 4 audio chat.

    Runs identically on Base Gemma 4 12B, v10-sft, and v10-grpo (non-streaming audio QA preserves core intelligence!).
    """
    import numpy as np
    import pyarrow.parquet as pq
    import soundfile as sf
    import torch
    from huggingface_hub import hf_hub_download
    from scipy.signal import resample

    from competition.audio_sft.general_check import has_stream_leakage

    tok = os.environ.get("HF_TOKEN")
    device = next(model.parameters()).device

    def _ask_audio(pcm_16k: np.ndarray, prompt_text: str, max_new: int = 96) -> str:
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "audio", "audio": pcm_16k},
                    {"type": "text", "text": prompt_text},
                ],
            }
        ]
        inputs = processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        ).to(device)
        with torch.inference_mode():
            out = model.generate(**inputs, max_new_tokens=max_new, do_sample=False)
        gen = out[0, inputs["input_ids"].shape[1] :]
        txt = processor.tokenizer.decode(gen, skip_special_tokens=True)
        txt = re.sub(r"<\|thought\|>.*?<\|thought\|>", "", txt, flags=re.S).strip()
        return txt

    # 1. BigBench Audio (100 stratified across categories)
    bb_meta_p = hf_hub_download("ArtificialAnalysis/big_bench_audio", "metadata.jsonl", repo_type="dataset", token=tok)
    bb_rows = [json.loads(line) for line in Path(bb_meta_p).read_text(encoding="utf-8").splitlines() if line.strip()]
    by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in bb_rows:
        by_cat[str(r.get("category", "other"))].append(r)
    chosen_bb: list[dict[str, Any]] = []
    per_c = max(1, 100 // max(1, len(by_cat)))
    for cat in sorted(by_cat):
        chosen_bb.extend(by_cat[cat][:per_c])
    chosen_bb = chosen_bb[:100]

    bb_ok = 0
    bb_leak = 0
    bb_cat_stats: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for r in chosen_bb:
        rid = r["id"]
        mp3_p = hf_hub_download("ArtificialAnalysis/big_bench_audio", f"data/question_{rid}.mp3", repo_type="dataset", token=tok)
        pcm = _read_wav_f32(Path(mp3_p))
        ans = _ask_audio(pcm, "Listen to the audio question and answer concisely.", max_new=64)
        if has_stream_leakage(ans):
            bb_leak += 1
        gold = str(r.get("official_answer", "")).strip().lower()
        low_ans = ans.lower()
        # Reject negated match (e.g. "not invalid" matching "invalid" or "not valid" matching "valid")
        neg_hit = bool(gold and re.search(rf"\b(?:not|never|isn't|is not)\s+{re.escape(gold)}\b", low_ans))
        hit = bool(gold and (not neg_hit) and re.search(rf"\b{re.escape(gold)}\b", low_ans))
        bb_ok += int(hit)
        bb_cat_stats[str(r.get("category"))][0] += int(hit)
        bb_cat_stats[str(r.get("category"))][1] += 1
    print(f"  [BigBench Audio] acc={bb_ok}/{len(chosen_bb)} ({bb_ok/max(1,len(chosen_bb))*100:.1f}%), leak={bb_leak}", flush=True)

    # 2. VoiceBench alpacaeval (50 items)
    vtbl = pq.read_table(PUBLIC_BENCH_ROOT / "voicebench_alpacaeval.parquet")
    vb_n = min(50, vtbl.num_rows)
    vb_nonempty = 0
    vb_leak = 0
    vb_samples = []
    for i in range(vb_n):
        aud = vtbl["audio"][i].as_py()
        wav, sr = sf.read(io.BytesIO(aud["bytes"]), dtype="float32")
        if wav.ndim == 2:
            wav = wav[:, 0]
        if sr != SAMPLE_RATE:
            wav = resample(wav, int(round(len(wav) * SAMPLE_RATE / sr))).astype(np.float32)
        ans = _ask_audio(wav, "Listen to the spoken request and respond helpfully and concisely.", max_new=128)
        leaked = has_stream_leakage(ans)
        vb_leak += int(leaked)
        if len(ans.split()) >= 4 and not leaked:
            vb_nonempty += 1
        vb_samples.append({"idx": i, "prompt": str(vtbl["prompt"][i].as_py()), "response": ans, "leaked": leaked})
    print(f"  [VoiceBench] clean_response={vb_nonempty}/{vb_n}, leak={vb_leak}", flush=True)

    # 3. Audio MultiChallenge (40 stratified items, 10 per axis — evaluate final turn audio + context)
    atbl = pq.read_table(PUBLIC_BENCH_ROOT / "audiomc_test.parquet")
    axis_idxs: dict[str, list[int]] = defaultdict(list)
    for i in range(atbl.num_rows):
        axis_idxs[str(atbl["axis"][i].as_py())].append(i)
    amc_samples = []
    amc_leak = 0
    audio_cols = [c for c in atbl.column_names if "audio" in c.lower()]
    for ax in sorted(axis_idxs):
        for i in axis_idxs[ax][:10]:
            # Build conversation history up to the final user audio turn
            msgs: list[dict[str, Any]] = []
            last_pcm = None
            for t in range(1, 9):
                u_col = f"user_turn_{t}_transcript"
                a_col = f"assistant_turn_{t}_transcript"
                aud_col = f"user_turn_{t}_audio"
                if u_col not in atbl.column_names:
                    break
                ut = atbl[u_col][i].as_py()
                if not ut:
                    break
                at = atbl[a_col][i].as_py() if a_col in atbl.column_names else None
                aud_obj = atbl[aud_col][i].as_py() if aud_col in atbl.column_names else None
                turn_pcm = None
                if isinstance(aud_obj, dict) and aud_obj.get("bytes"):
                    w, sr = sf.read(io.BytesIO(aud_obj["bytes"]), dtype="float32")
                    if w.ndim == 2:
                        w = w[:, 0]
                    if sr != SAMPLE_RATE:
                        w = resample(w, int(round(len(w) * SAMPLE_RATE / sr))).astype(np.float32)
                    turn_pcm = w.astype(np.float32)
                if at:
                    # Include real audio in earlier turns too so Audio-Cue-Gated tasks keep acoustic cues!
                    msgs.append({"role": "user", "content": [{"type": "audio", "audio": turn_pcm}] if turn_pcm is not None else str(ut)})
                    msgs.append({"role": "assistant", "content": str(at)})
                else:
                    last_pcm = turn_pcm
                    msgs.append(
                        {
                            "role": "user",
                            "content": [{"type": "audio", "audio": last_pcm}] if last_pcm is not None else str(ut),
                        }
                    )
                    break
            if not msgs or msgs[-1]["role"] != "user":
                continue
            inputs = processor.apply_chat_template(
                msgs, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"
            ).to(device)
            with torch.inference_mode():
                out = model.generate(**inputs, max_new_tokens=128, do_sample=False)
            gen = out[0, inputs["input_ids"].shape[1] :]
            resp = re.sub(r"<\|thought\|>.*?<\|thought\|>", "", processor.tokenizer.decode(gen, skip_special_tokens=True), flags=re.S).strip()
            leaked = has_stream_leakage(resp)
            amc_leak += int(leaked)
            amc_samples.append(
                {
                    "id": str(atbl["id"][i].as_py()),
                    "axis": ax,
                    "rubric": atbl["rubric"][i].as_py(),
                    "response": resp,
                    "leaked": leaked,
                    "has_audio_col": bool(audio_cols and last_pcm is not None),
                }
            )
    print(f"  [AudioMC] evaluated={len(amc_samples)}, leak={amc_leak}", flush=True)

    return {
        "big_bench_audio": {
            "n": len(chosen_bb),
            "accuracy": round(bb_ok / max(1, len(chosen_bb)), 4),
            "leak_count": bb_leak,
            "by_category": {k: round(v[0] / max(1, v[1]), 4) for k, v in sorted(bb_cat_stats.items())},
        },
        "voicebench": {
            "n": vb_n,
            "clean_rate": round(vb_nonempty / max(1, vb_n), 4),
            "leak_count": vb_leak,
            "samples": vb_samples,
        },
        "audiomc": {
            "n": len(amc_samples),
            "leak_count": amc_leak,
            "samples": amc_samples,
        },
    }


@app.function(
    image=halo_image,
    gpu="H100",
    memory=65536,
    volumes={"/mnt/hf": hf_volume, "/mnt/data": data_volume},
    secrets=[hf_secret],
    timeout=10800,
)
def run_eval(
    tag: str,
    adapters: str = "",
    suites: str = "open_mic,perit,emilia,fdb_v3,fdb_v1_v15,floor_sweep,core_audio,general",
) -> dict[str, Any]:
    """Run requested stratified eval suites on Base Gemma 4 12B or fine-tuned adapter stack."""
    from competition.audio_sft.general_check import build_general_probe_items, score_general_responses

    t0 = time.monotonic()
    adapter_list = [p.strip() for p in adapters.split(",") if p.strip()]
    suite_set = {s.strip() for s in suites.split(",") if s.strip()}
    model, processor = _load_model_and_processor(adapter_list)

    report: dict[str, Any] = {"tag": tag, "adapters": adapter_list, "suites": {}}
    data_root = Path("/mnt/data/halo_audio_v5")
    EVAL_OUT_ROOT.mkdir(parents=True, exist_ok=True)
    out_file = EVAL_OUT_ROOT / f"{tag}_report.json"

    def _checkpoint_report() -> None:
        report["wall_s"] = round(time.monotonic() - t0, 1)
        out_file.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        data_volume.commit()

    if "open_mic" in suite_set:
        print(f"\n=== [{tag}] Suite 1: Open-Mic Stress Suite ===", flush=True)
        report["suites"]["open_mic"] = _score_stream_manifest(model, processor, data_root / "eval_open_mic.jsonl")
        _checkpoint_report()
    if "perit" in suite_set:
        print(f"\n=== [{tag}] Suite 2: Perit Unseen Speakers (Amanda_Heather) ===", flush=True)
        report["suites"]["perit"] = _score_stream_manifest(model, processor, data_root / "eval_perit.jsonl")
        _checkpoint_report()
    if "emilia" in suite_set:
        print(f"\n=== [{tag}] Suite 3: EmiliaDuplex Official Held-Out (EN) ===", flush=True)
        report["suites"]["emilia"] = _score_stream_manifest(model, processor, data_root / "eval_emilia.jsonl")
        _checkpoint_report()
    if "fdb_v3" in suite_set:
        print(f"\n=== [{tag}] Suite 4: Full-Duplex-Bench-v3 (100 real-human tool clips) ===", flush=True)
        report["suites"]["fdb_v3"] = _eval_fdb_v3(model, processor)
        _checkpoint_report()
    if "fdb_v1_v15" in suite_set:
        print(f"\n=== [{tag}] Suite 5: Full-Duplex-Bench v1.0 & v1.5 (120 stratified clips) ===", flush=True)
        report["suites"]["fdb_v1_v15"] = _eval_fdb_v1_v15(model, processor)
        _checkpoint_report()
    if "floor_sweep" in suite_set:
        print(f"\n=== [{tag}] Suite 5b: Noise-Floor Invariance Sweep (4 unseen room-tone levels) ===", flush=True)
        report["suites"]["floor_sweep"] = _eval_floor_sweep(model, processor, data_root)
        _checkpoint_report()
    if "core_audio" in suite_set:
        print(f"\n=== [{tag}] Suite 6: Core Audio (BigBench Audio, VoiceBench, AudioMC) ===", flush=True)
        report["suites"]["core_audio"] = _eval_core_audio_benchmarks(model, processor)
        _checkpoint_report()
    if "general" in suite_set:
        import torch

        print(f"\n=== [{tag}] Suite 7: General Capabilities (16-item FAQ check) ===", flush=True)
        items = build_general_probe_items()
        device = next(model.parameters()).device
        preds = {}
        for item in items:
            prompt = processor.apply_chat_template(item.messages, tokenize=False, add_generation_prompt=True)
            enc = processor.tokenizer(prompt, return_tensors="pt").to(device)
            with torch.inference_mode():
                out = model.generate(**enc, max_new_tokens=160, do_sample=False)
            gen = out[0, enc["input_ids"].shape[1] :]
            preds[item.item_id] = processor.tokenizer.decode(gen, skip_special_tokens=False).replace("<turn|>", "").strip()
        report["suites"]["general"] = score_general_responses(preds)
        _checkpoint_report()

    _checkpoint_report()
    print(f"\nSaved full eval_v10 report to {out_file} in {report['wall_s']}s", flush=True)

    # Return compact summary (without verbose per_clip arrays)
    compact = {"tag": tag, "wall_s": report["wall_s"], "out_file": str(out_file), "summary": {}}
    for k, v in report["suites"].items():
        if isinstance(v, dict) and "summary" in v:
            compact["summary"][k] = {"overall": v["summary"], "by_slice": v.get("by_slice")}
        elif k == "fdb_v3":
            compact["summary"][k] = {kk: vv for kk, vv in v.items() if kk != "per_clip"}
        elif k == "core_audio":
            compact["summary"][k] = {
                "big_bench_audio": v["big_bench_audio"],
                "voicebench": {kk: vv for kk, vv in v["voicebench"].items() if kk != "samples"},
                "audiomc": {kk: vv for kk, vv in v["audiomc"].items() if kk != "samples"},
            }
        else:
            compact["summary"][k] = v
    return compact


def paired_bootstrap_delta(a_scores: list[float], b_scores: list[float], n_boot: int = 2000, seed: int = 42) -> dict[str, float]:
    """Paired bootstrap 95% CI for mean(b - a) over matched clip IDs."""
    if len(a_scores) != len(b_scores) or not a_scores:
        return {"delta": 0.0, "ci95_lo": 0.0, "ci95_hi": 0.0}
    rng = random.Random(seed)
    n = len(a_scores)
    diffs = [b - a for a, b in zip(a_scores, b_scores, strict=True)]
    obs = sum(diffs) / n
    boots = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return {
        "delta": round(obs, 4),
        "ci95_lo": round(boots[int(0.025 * n_boot)], 4),
        "ci95_hi": round(boots[int(0.975 * n_boot)], 4),
    }


@app.local_entrypoint()
def main(
    tag: str = "v10_eval",
    adapters: str = "",
    suites: str = "open_mic,perit,emilia,fdb_v3,fdb_v1_v15,floor_sweep,core_audio,general",
) -> None:
    res = run_eval.remote(tag=tag, adapters=adapters, suites=suites)
    print(json.dumps(res, indent=2))
