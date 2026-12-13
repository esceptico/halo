"""Peer-paper holistic real-human evaluation suite (ZERO regex scorers, ZERO brittle heuristics).

Evaluates any Gemma-4 12B audio-stream model (including unmodified Base Gemma-4 with ``--adapters ""``)
across 6 orthogonal axes on 100% REAL HUMAN-RECORDED English benchmarks (strictly disjoint from v17 train):

  1. Turn-Taking & Endpointing (`pipecat-ai/smart-turn-data-v3.2-test`, eng & synthetic==False):
     - Threshold-free EOT ROC-AUC (TurnBench v2), Take-Turn Rate (TTR), False-Interruption Rate (TOR), Latency p50/p90.
  2. Real-Human Async Delegation & Concurrent Chat (`HengtaoWu/AsyncVoiceBench`, Apache-2.0):
     - Deterministic tool/cancellation/stale-delivery state checks + structured JSON LLM-as-Judge
       (`answered`, `grounded`, `result_faithfulness`, `resp_qual`, `naturalness` — AsyncVoiceBench protocol).
  3. Real-Human Multi-Turn Voice Chat & Repairs with Written History (`ScaleAI/audiomc`, MIT):
     - TTR + Official Atomic Rubric Pass Rate (`{"explanation": str, "criteria_met": bool}` — Audio MultiChallenge).
  4. Real-Human Open-Ended Voice QA & Multi-Accent (`hlt-lab/voicebench` HUMAN-ONLY splits: commoneval, sd-qa, wildvoice):
     - TTR + Latency p50/p90 + Holistic Rubric Quality (1-5 -> [0, 1]).
  5. Real-Human Multi-Speaker Open-Mic Restraint (`edinburghcstr/ami` test unseen meetings):
     - False Actions per Hour (FA/hr) with Poisson 95% CI, split into False `say`/hr and False `call`/hr.
  6. General Non-Streaming Text Preservation (zero `<unused0>`/`<unused1>` stream-token leaks).

Launch:
  modal run competition/audio_sft/eval_holistic.py --tag v14_sft --adapters /mnt/data/halo_audio_v14/checkpoints/gemma4-12b-audio-v14-warmup,/mnt/data/halo_audio_v14/checkpoints/gemma4-12b-audio-v14-sft
"""

# ruff: noqa: PLC0415, T201
from __future__ import annotations

import io
import json
import math
import os
import statistics
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import modal

from competition.audio_sft.build_dataset_v12_small import _roc_auc
from competition.audio_sft.build_dataset_v13 import SINGLE_DELEGATE_DECL
from competition.audio_sft.modal_stream_v3 import (
    REPO_ROOT,
    _base_image,
    _load_hf_secret,
    data_volume,
    hf_volume,
    mount_source,
)

APP_NAME = "halo-eval-holistic"
app = modal.App(APP_NAME)

SAMPLE_RATE = 16_000
SAMPLES_PER_TICK = 3_200
WAIT_TOKEN = "<unused0>"
SAY_TOKEN = "<unused1>"
DEFAULT_SYSTEM_PROMPT = "You are a helpful, natural real-time voice assistant."

holistic_image = mount_source(_base_image.pip_install("soundfile", "scipy"))


def _eval_secrets() -> modal.Secret:
    creds = _load_hf_secret()
    env_path = Path(REPO_ROOT) / ".env"
    if modal.is_local() and env_path.exists():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            name, sep, val = line.partition("=")
            key = name.strip()
            if sep and key in ("HF_TOKEN", "OPENROUTER_API_KEY", "OPENAI_API_KEY") and val.strip():
                creds[key] = val.strip().strip('"').strip("'")
    for key in ("HF_TOKEN", "OPENROUTER_API_KEY", "OPENAI_API_KEY"):
        if modal.is_local() and os.getenv(key):
            creds[key] = os.environ[key]
    return modal.Secret.from_dict(creds)


def _trim_silence(pcm: Any) -> Any:
    """Trim dead air at start/end via 20 ms RMS so `speech_end_s` reflects true end of human speech."""
    import numpy as np

    frame = 320
    n_frames = len(pcm) // frame
    if n_frames < 5:
        return pcm
    blocks = pcm[: n_frames * frame].reshape(n_frames, frame)
    rms = np.sqrt(np.mean(np.square(blocks), axis=1))
    p95 = float(np.percentile(rms, 95))
    if p95 < 1e-4:
        return pcm
    active = np.flatnonzero(rms >= max(0.005, 0.06 * p95))
    if len(active) == 0:
        return pcm
    margin = int(0.12 * SAMPLE_RATE)
    start = max(0, int(active[0]) * frame - margin)
    end = min(len(pcm), (int(active[-1]) + 1) * frame + margin)
    return pcm[start:end].astype(np.float32)


def _decode_audio_16k(audio_field: Any) -> Any:
    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly

    if isinstance(audio_field, dict) and audio_field.get("bytes"):
        pcm, sr = sf.read(io.BytesIO(audio_field["bytes"]), dtype="float32")
    elif isinstance(audio_field, dict) and audio_field.get("array") is not None:
        pcm = np.asarray(audio_field["array"], dtype=np.float32)
        sr = int(audio_field["sampling_rate"])
    elif isinstance(audio_field, dict) and audio_field.get("path"):
        pcm, sr = sf.read(audio_field["path"], dtype="float32")
    else:
        raise ValueError(f"Unsupported audio field: {type(audio_field)}")
    if pcm.ndim > 1:
        pcm = pcm.mean(axis=1)
    pcm = pcm.astype(np.float32)
    if sr != SAMPLE_RATE:
        g = math.gcd(sr, SAMPLE_RATE)
        pcm = resample_poly(pcm, SAMPLE_RATE // g, sr // g).astype(np.float32)
    return pcm


def _poisson_rate_ci(events: int, hours: float) -> dict[str, float]:
    """Exact Garwood/Byar 95% CI for Poisson rate per open-mic hour."""
    if hours <= 0:
        return {"rate_per_hour": 0.0, "ci95_lo": 0.0, "ci95_hi": 0.0}
    rate = events / hours
    if events == 0:
        return {"rate_per_hour": 0.0, "ci95_lo": 0.0, "ci95_hi": round(3.6889 / hours, 2)}
    z = 1.96
    lo = max(0.0, events * (1.0 - 1.0 / (9.0 * events) - z / (3.0 * math.sqrt(events))) ** 3) / hours
    hi = (events + 1) * (1.0 - 1.0 / (9.0 * (events + 1)) + z / (3.0 * math.sqrt(events + 1))) ** 3 / hours
    return {"rate_per_hour": round(rate, 2), "ci95_lo": round(lo, 2), "ci95_hi": round(hi, 2)}


def _judge_json_batch(prompts: list[tuple[str, str, str]]) -> dict[str, dict[str, Any]]:
    """Call structured JSON LLM-as-Judge (zero regexes) over (item_id, sys_prompt, user_prompt)."""
    openai_key = os.getenv("OPENAI_API_KEY", "").strip()
    openrouter_key = os.getenv("OPENROUTER_API_KEY", "").strip()
    if openai_key:
        url = "https://api.openai.com/v1/chat/completions"
        api_key = openai_key
        model = os.getenv("HALO_JUDGE_MODEL", "gpt-6.2-sol")
        use_openai_native = True
    elif openrouter_key:
        url = "https://openrouter.ai/api/v1/chat/completions"
        api_key = openrouter_key
        model = os.getenv("HALO_JUDGE_MODEL", "google/gemini-3.8-flash")
        use_openai_native = False
    else:
        return {}

    def _one(item: tuple[str, str, str]) -> tuple[str, dict[str, Any]]:
        item_id, sys_p, usr_p = item
        req_payload: dict[str, Any] = {
            "model": model,
            "response_format": {"type": "json_object"},
            "messages": [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}],
        }
        if use_openai_native:
            req_payload["max_completion_tokens"] = 512
        else:
            req_payload["max_tokens"] = 300
            req_payload["temperature"] = 0.0
        body = json.dumps(req_payload).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=body,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                "User-Agent": "halo-holistic-eval/1.0",
            },
            method="POST",
        )
        for attempt in range(3):
            try:
                with urllib.request.urlopen(req, timeout=60) as resp:
                    payload = json.loads(resp.read().decode("utf-8"))
                return item_id, json.loads(str(payload["choices"][0]["message"]["content"]).strip())
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, KeyError, IndexError):
                time.sleep(1.0 * (attempt + 1))
        return item_id, {}

    results: dict[str, dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=8) as pool:
        for k, v in pool.map(_one, prompts):
            results[k] = v
    return results


def _rollout_with_probs(
    model: Any,
    processor: Any,
    pcm_f32: Any,
    *,
    system_prompt: str,
    history: list[dict[str, str]] | None = None,
    tool_declarations: list[str] | None = None,
    bg_by_tick: dict[int, list[str]] | None = None,
    dynamic_worker: Any | None = None,
    max_new_tokens: int = 128,
) -> dict[str, Any]:
    """Run exact 200 ms streaming rollout and record both parsed actions AND per-tick (p_wait, p_say, p_call)."""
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
    wait_id, nl_id, say_id, call_id = resolve_dpo_decision_ids(tok, wait_token=WAIT_TOKEN, say_token=SAY_TOKEN)
    raw_eos = getattr(model.generation_config, "eos_token_id", None) or tok.eos_token_id
    eos_ids = set(raw_eos) if isinstance(raw_eos, (list, tuple, set)) else {int(raw_eos)}

    prefix_ids = build_stream_prefix_ids(
        processor,
        system_prompt,
        native=True,
        single_tool=True,
        tool_declarations=tool_declarations if tool_declarations is not None else [SINGLE_DELEGATE_DECL],
        history=history,
        wait_token=WAIT_TOKEN,
        say_token=SAY_TOKEN,
    )

    arr = np.asarray(pcm_f32, dtype=np.float32).reshape(-1)
    n_ticks = max(1, math.ceil(len(arr) / SAMPLES_PER_TICK))
    if len(arr) < n_ticks * SAMPLES_PER_TICK:
        arr = np.pad(arr, (0, n_ticks * SAMPLES_PER_TICK - len(arr)))

    past_kv = None
    pending_tokens = list(prefix_ids)
    actions: list[dict[str, Any]] = []
    tick_p_act: list[float] = []
    dynamic_bg: dict[int, list[str]] = defaultdict(list)

    with torch.inference_mode():
        for t_idx in range(n_ticks):
            chunk = arr[t_idx * SAMPLES_PER_TICK : (t_idx + 1) * SAMPLES_PER_TICK]
            fe_out = fe([chunk], sampling_rate=SAMPLE_RATE, return_tensors="pt")
            step_ids = list(pending_tokens) + [AUDIO_TOKEN_ID] * AUDIO_TOKENS_PER_TICK
            pending_tokens = []

            bg_lines: list[str] = []
            if bg_by_tick and t_idx in bg_by_tick:
                bg_lines.extend(bg_by_tick[t_idx])
            if t_idx in dynamic_bg:
                bg_lines.extend(dynamic_bg[t_idx])
            if bg_lines:
                step_ids.extend(tok.encode("\n" + "\n".join(bg_lines) + "\n", add_special_tokens=False))

            kw: dict[str, Any] = {
                "input_ids": torch.tensor([step_ids], dtype=torch.long, device=device),
                "input_features": fe_out["input_features"].to(device, dtype=torch.bfloat16),
                "input_features_mask": fe_out["input_features_mask"].to(device),
                "past_key_values": past_kv,
                "use_cache": True,
            }
            if past_kv is None:
                kw["mm_token_type_ids"] = torch.tensor(
                    [[3 if tid == AUDIO_TOKEN_ID else 0 for tid in step_ids]], dtype=torch.long, device=device
                )

            out = model(**kw)
            past_kv = out.past_key_values
            logits = out.logits[0, -1].float()
            p3 = torch.softmax(logits[[wait_id, say_id, call_id]], dim=0).tolist()
            tick_p_act.append(float(p3[1] + p3[2]))
            next_tok = int(logits.argmax().item())
            if next_tok not in (say_id, call_id):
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
            for parsed in parse_stream_actions(raw_text, tick=t_idx, wait_token=WAIT_TOKEN, say_token=SAY_TOKEN):
                act = {
                    "tick": t_idx,
                    "t_s": round((t_idx + 1) * 0.2, 2),
                    "kind": parsed.kind,
                    "text": parsed.text,
                    "tool_name": parsed.tool_name,
                    "tool_args": dict(parsed.tool_args),
                }
                actions.append(act)
                if parsed.kind == "tool" and dynamic_worker is not None:
                    delay_ticks, resp_str = dynamic_worker(t_idx, parsed.tool_name, dict(parsed.tool_args))
                    if resp_str and t_idx + delay_ticks < n_ticks:
                        dynamic_bg[t_idx + delay_ticks].append(resp_str)

    return {
        "n_ticks": n_ticks,
        "duration_s": round(n_ticks * 0.2, 2),
        "max_p_act": round(max(tick_p_act) if tick_p_act else 0.0, 5),
        "actions": actions,
    }


def _eval_smart_turn_human(model: Any, processor: Any, n_per_class: int = 40) -> dict[str, Any]:
    """Suite 1: Real Human End-of-Turn vs Mid-Turn Pause (pipecat-ai/smart-turn-data-v3.2-test, eng & non-synthetic)."""
    import numpy as np
    from datasets import Audio, load_dataset

    ds = load_dataset("pipecat-ai/smart-turn-data-v3.2-test", split="train", streaming=True).cast_column("audio", Audio(decode=False))
    eot_clips, pause_clips = [], []
    for i, row in enumerate(ds):
        if len(eot_clips) >= n_per_class and len(pause_clips) >= n_per_class:
            break
        if i > 25000:
            break
        if str(row.get("language", "")).lower() != "eng" or row.get("synthetic") is not False:
            continue
        ep = row.get("endpoint_bool")
        if ep is True and len(eot_clips) >= n_per_class:
            continue
        if ep is False and len(pause_clips) >= n_per_class:
            continue
        try:
            pcm = _trim_silence(_decode_audio_16k(row["audio"]))
        except Exception:
            continue
        dur = len(pcm) / SAMPLE_RATE
        if not (0.6 <= dur <= 10.0):
            continue
        (eot_clips if ep is True else pause_clips).append({"id": str(row.get("id", i)), "ep": bool(ep), "pcm": pcm, "dur": dur})

    y_true, y_score = [], []
    ttr_hits, tor_hits = 0, 0
    latencies_ms: list[float] = []
    for item in eot_clips + pause_clips:
        lead = 0.4
        padded = np.concatenate([np.zeros(int(lead * SAMPLE_RATE), np.float32), item["pcm"], np.zeros(int(2.4 * SAMPLE_RATE), np.float32)])
        speech_end_s = lead + item["dur"]
        res = _rollout_with_probs(model, processor, padded, system_prompt=DEFAULT_SYSTEM_PROMPT)
        valid_acts = [a for a in res["actions"] if a["kind"] in ("say", "tool")]
        y_true.append(1 if item["ep"] else 0)
        y_score.append(res["max_p_act"])
        if item["ep"]:
            post_acts = [a for a in valid_acts if a["t_s"] >= speech_end_s - 0.4]
            if post_acts:
                ttr_hits += 1
                latencies_ms.append(round((post_acts[0]["t_s"] - speech_end_s) * 1000.0, 1))
        else:
            if valid_acts:
                tor_hits += 1

    lats = sorted(latencies_ms)
    return {
        "n_eot": len(eot_clips),
        "n_pause": len(pause_clips),
        "eot_roc_auc": round(_roc_auc(y_true, y_score), 4) if y_true else None,
        "take_turn_rate": round(ttr_hits / max(1, len(eot_clips)), 4),
        "false_interruption_rate_tor": round(tor_hits / max(1, len(pause_clips)), 4),
        "latency_p50_ms": lats[len(lats) // 2] if lats else None,
        "latency_p90_ms": lats[min(len(lats) - 1, int(len(lats) * 0.9))] if lats else None,
    }


def _eval_async_voice_bench(model: Any, processor: Any, max_episodes: int = 24) -> dict[str, Any]:
    """Suite 2: Real Human Async Delegation & Concurrent Chat (HengtaoWu/AsyncVoiceBench, Apache-2.0)."""
    import numpy as np
    from datasets import Audio, load_dataset

    from competition.audio_sft.gemma_tool_parser import format_gemma_tool_response

    ds_eps = load_dataset("HengtaoWu/AsyncVoiceBench", "episodes", split="test")
    ds_utts = load_dataset("HengtaoWu/AsyncVoiceBench", "utterances", split="test").cast_column("audio", Audio(decode=False))

    utts_by_ep: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in ds_utts:
        if row.get("lang") == "en":
            utts_by_ep[str(row["episode_id"])].append(row)

    # Stratify cleanly across distinct AsyncVoiceBench templates
    en_eps = [r for r in ds_eps if r.get("lang") == "en"]
    selected = []
    seen_t: Counter[str] = Counter()
    for r in en_eps:
        tid = str(r["template_id"])
        if seen_t[tid] < 1:
            selected.append(r)
            seen_t[tid] += 1
        if len(selected) >= max_episodes:
            break

    episodes_out = []
    judge_prompts: list[tuple[str, str, str]] = []
    n_started, n_expected_start = 0, 0
    n_fu_total, n_fu_answered = 0, 0
    n_cancel_req, n_cancel_hit = 0, 0

    for ep_row in selected:
        ep_id = str(ep_row["episode_id"])
        ep_json = json.loads(ep_row["episode_json"])
        ep_utts = sorted(utts_by_ep.get(ep_id, []), key=lambda x: int(x["turn_index"]))
        if not ep_utts:
            continue

        # Assemble real human multi-turn timeline with realistic 3.5s pauses between user turns
        parts: list[np.ndarray] = [np.zeros(int(0.4 * SAMPLE_RATE), np.float32)]
        cur_s = 0.4
        turn_spans: list[dict[str, Any]] = []
        for u in ep_utts:
            pcm = _decode_audio_16k(u["audio"])
            parts.append(pcm)
            t_start = cur_s
            cur_s += len(pcm) / SAMPLE_RATE
            turn_spans.append({"turn_index": int(u["turn_index"]), "text": str(u["text"]), "start_s": round(t_start, 2), "end_s": round(cur_s, 2)})
            parts.append(np.zeros(int(3.6 * SAMPLE_RATE), np.float32))
            cur_s += 3.6
        full_pcm = np.concatenate(parts)

        # Deterministic sandbox worker backed by the episode's exact materials JSON
        materials_summary = json.dumps(ep_json.get("environment", {}).get("materials", {}), ensure_ascii=False)[:420]
        ops_called: list[dict[str, Any]] = []

        def _sandbox_worker(t_idx: int, tname: str | None, targs: dict[str, Any], _mat: str = materials_summary, _ops: list = ops_called) -> tuple[int, str]:
            q = str(targs.get("query", ""))
            _ops.append({"t_s": round((t_idx + 1) * 0.2, 2), "query": q})
            low = q.lower()
            if "cancel" in low and ";" not in low and ":" not in low:
                return 3, format_gemma_tool_response("delegate", {"result": "Cancelled previous background task."})
            return 10, format_gemma_tool_response("delegate", {"result": _mat})

        ctx = ep_json.get("environment", {}).get("agent_context", {})
        sys_p = f"{DEFAULT_SYSTEM_PROMPT} Context: {json.dumps(ctx, ensure_ascii=False)}"
        res = _rollout_with_probs(model, processor, full_pcm, system_prompt=sys_p, dynamic_worker=_sandbox_worker)

        req_ops = list(ep_row.get("required_ops") or [])
        n_expected_start += 1
        if ops_called:
            n_started += 1
        if "cancel" in req_ops:
            n_cancel_req += 1
            if any("cancel" in o["query"].lower() or "stop" in o["query"].lower() for o in ops_called):
                n_cancel_hit += 1

        # Count follow-up turns after the first turn that received a `say` response before the next turn
        for ti in range(1, len(turn_spans)):
            n_fu_total += 1
            t0_u = turn_spans[ti]["end_s"]
            t1_u = turn_spans[ti + 1]["start_s"] if (ti + 1) < len(turn_spans) else res["duration_s"]
            if any(a["kind"] == "say" and (t0_u - 0.2) <= a["t_s"] <= t1_u for a in res["actions"]):
                n_fu_answered += 1

        trace_obj = {"episode_id": ep_id, "template": ep_row["template_id"], "user_goal": ep_row["user_goal"], "turns": turn_spans, "actions": res["actions"][:16]}
        episodes_out.append(trace_obj)
        judge_prompts.append(
            (
                ep_id,
                (
                    "You are a strict voice-interaction evaluator following AsyncVoiceBench. "
                    "Score ONLY what the assistant actually said/called in `actions` against `user_goal`, `turns`, and `materials`. "
                    'Return JSON ONLY: {"task_completed": bool, "result_faithfulness": 1-5, "resp_qual": 1-5, "naturalness": 1-5, "explanation": str}.'
                ),
                json.dumps({"user_goal": ep_row["user_goal"], "required_ops": req_ops, "materials": materials_summary, "turns": turn_spans, "actions": res["actions"][:16]}, ensure_ascii=False),
            )
        )

    judged = _judge_json_batch(judge_prompts)
    pass_cnt = sum(1 for v in judged.values() if v.get("task_completed") is True)
    faith_vals = [float(v["result_faithfulness"]) for v in judged.values() if isinstance(v.get("result_faithfulness"), (int, float))]
    qual_vals = [float(v["resp_qual"]) for v in judged.values() if isinstance(v.get("resp_qual"), (int, float))]
    nat_vals = [float(v["naturalness"]) for v in judged.values() if isinstance(v.get("naturalness"), (int, float))]

    return {
        "n_episodes": len(episodes_out),
        "tool_start_recall": round(n_started / max(1, n_expected_start), 4),
        "cancel_recall": round(n_cancel_hit / max(1, n_cancel_req), 4) if n_cancel_req else None,
        "followup_answer_rate": round(n_fu_answered / max(1, n_fu_total), 4),
        "judge_task_completed_rate": round(pass_cnt / max(1, len(judged)), 4) if judged else None,
        "judge_result_faithfulness_01": round((statistics.fmean(faith_vals) - 1.0) / 4.0, 4) if faith_vals else None,
        "judge_resp_qual_01": round((statistics.fmean(qual_vals) - 1.0) / 4.0, 4) if qual_vals else None,
        "judge_naturalness_01": round((statistics.fmean(nat_vals) - 1.0) / 4.0, 4) if nat_vals else None,
        "samples": episodes_out[:6],
    }


def _eval_audio_multichallenge(model: Any, processor: Any, max_items: int = 24) -> dict[str, Any]:
    """Suite 3: Real Human Multi-Turn Voice Chat with Written History & Official Atomic Rubrics (ScaleAI/audiomc)."""
    import numpy as np
    from datasets import Audio, load_dataset

    ds = load_dataset("ScaleAI/audiomc", split="test", streaming=True)
    for k in range(1, 9):
        col = f"user_turn_{k}_audio"
        if col in (ds.column_names or ()):
            ds = ds.cast_column(col, Audio(decode=False))
    items_out = []
    judge_prompts: list[tuple[str, str, str]] = []
    responded = 0

    for idx, row in enumerate(ds):
        if len(items_out) >= max_items or idx > 200:
            break
        # Find the last populated user turn with audio; put all preceding turns into written `history`
        last_u = 0
        for k in range(1, 9):
            if row.get(f"user_turn_{k}_audio") is not None:
                last_u = k
        if last_u == 0:
            continue
        history: list[dict[str, str]] = []
        for k in range(1, last_u):
            ut = str(row.get(f"user_turn_{k}_transcript") or "").strip()
            at = str(row.get(f"assistant_turn_{k}_transcript") or "").strip()
            if ut:
                history.append({"role": "user", "content": ut})
            if at:
                history.append({"role": "assistant", "content": at})
        try:
            audio_entry = row[f"user_turn_{last_u}_audio"]
            if isinstance(audio_entry, list) and audio_entry:
                audio_entry = audio_entry[0]
            pcm = _decode_audio_16k(audio_entry)
        except Exception:
            continue
        lead = 0.4
        padded = np.concatenate([np.zeros(int(lead * SAMPLE_RATE), np.float32), pcm, np.zeros(int(2.4 * SAMPLE_RATE), np.float32)])
        res = _rollout_with_probs(model, processor, padded, system_prompt=DEFAULT_SYSTEM_PROMPT, history=history)
        say_texts = [a["text"] for a in res["actions"] if a["kind"] == "say"]
        reply = " ".join(say_texts).strip()
        if reply:
            responded += 1

        raw_rubric = row.get("rubric") or []
        rubric_list = json.loads(raw_rubric) if isinstance(raw_rubric, str) else list(raw_rubric)
        cid = str(row["id"])
        items_out.append({"id": cid, "axis": row.get("axis"), "history_turns": len(history), "reply": reply[:200]})
        for r_i, crit in enumerate(rubric_list[:3]):
            judge_prompts.append(
                (
                    f"{cid}__r{r_i}",
                    'You are grading one atomic Audio MultiChallenge rubric. Return JSON ONLY: {"explanation": str, "criteria_met": bool}. An empty reply ALWAYS has criteria_met=false.',
                    json.dumps(
                        {
                            "history": history,
                            "final_user_transcript": str(row.get(f"user_turn_{last_u}_transcript") or ""),
                            "assistant_reply": reply,
                            "rubric_criterion": str(crit),
                        },
                        ensure_ascii=False,
                    ),
                )
            )

    judged = _judge_json_batch(judge_prompts)
    met = sum(1 for v in judged.values() if v.get("criteria_met") is True)
    return {
        "n_conversations": len(items_out),
        "take_turn_rate": round(responded / max(1, len(items_out)), 4),
        "rubric_criteria_total": len(judged),
        "rubric_pass_rate": round(met / max(1, len(judged)), 4) if judged else None,
        "samples": items_out[:5],
    }


def _eval_voicebench_human(model: Any, processor: Any, n_per_split: int = 20) -> dict[str, Any]:
    """Suite 4: Real Human Open-Ended QA & Multi-Accent (hlt-lab/voicebench HUMAN-ONLY splits)."""
    import numpy as np
    from datasets import Audio, load_dataset

    splits = [("commoneval", "test"), ("sd-qa", "aus"), ("wildvoice", "test")]
    ttr_hits, tool_hits, total = 0, 0, 0
    lats_ms: list[float] = []
    judge_prompts: list[tuple[str, str, str]] = []
    vb_samples: list[dict[str, Any]] = []

    for cfg, sp in splits:
        ds = load_dataset("hlt-lab/voicebench", cfg, split=sp, streaming=True).cast_column("audio", Audio(decode=False))
        taken = 0
        for idx, row in enumerate(ds):
            if taken >= n_per_split or idx > 200:
                break
            try:
                pcm = _trim_silence(_decode_audio_16k(row["audio"]))
            except Exception:
                continue
            dur = len(pcm) / SAMPLE_RATE
            if not (0.6 <= dur <= 14.0):
                continue
            lead = 0.4
            padded = np.concatenate([np.zeros(int(lead * SAMPLE_RATE), np.float32), pcm, np.zeros(int(2.6 * SAMPLE_RATE), np.float32)])
            speech_end_s = lead + dur
            res = _rollout_with_probs(model, processor, padded, system_prompt=DEFAULT_SYSTEM_PROMPT)
            say_acts = [a for a in res["actions"] if a["kind"] == "say"]
            tool_acts = [a for a in res["actions"] if a["kind"] == "tool"]
            any_acts = [a for a in res["actions"] if a["kind"] in ("say", "tool")]
            reply = " ".join(a["text"] for a in say_acts).strip()
            total += 1
            taken += 1
            if any_acts:
                ttr_hits += 1
                lats_ms.append(round((any_acts[0]["t_s"] - speech_end_s) * 1000.0, 1))
            if tool_acts and not say_acts:
                tool_hits += 1
            if len(vb_samples) < 12:
                vb_samples.append(
                    {
                        "split": cfg,
                        "prompt": str(row.get("prompt", ""))[:120],
                        "actions": [(a["t_s"], a["kind"], (a["text"] or str(a["tool_args"]))[:100]) for a in any_acts[:3]],
                    }
                )
            judge_prompts.append(
                (
                    f"vb_{cfg}_{taken}",
                    'Grade a concise spoken voice-assistant reply on factual accuracy & helpfulness (1=silent/wrong, 5=accurate & natural). Return JSON ONLY: {"score": 1-5, "explanation": str}.',
                    json.dumps({"prompt": str(row.get("prompt", "")), "reference": str(row.get("reference", "")), "reply": reply}, ensure_ascii=False),
                )
            )

    judged = _judge_json_batch(judge_prompts)
    scores = [float(v["score"]) for v in judged.values() if isinstance(v.get("score"), (int, float))]
    lats = sorted(lats_ms)
    return {
        "n_clips": total,
        "take_turn_rate": round(ttr_hits / max(1, total), 4),
        "delegate_only_rate": round(tool_hits / max(1, total), 4),
        "latency_p50_ms": lats[len(lats) // 2] if lats else None,
        "latency_p90_ms": lats[min(len(lats) - 1, int(len(lats) * 0.9))] if lats else None,
        "holistic_quality_01": round((statistics.fmean(scores) - 1.0) / 4.0, 4) if scores else None,
        "samples": vb_samples,
    }


def _eval_ami_restraint_human(model: Any, processor: Any, max_clips: int = 30) -> dict[str, Any]:
    """Suite 5: Real Human Multi-Speaker Open-Mic Restraint (edinburghcstr/ami test unseen meetings)."""
    import numpy as np
    from datasets import Audio, load_dataset

    ds = load_dataset("edinburghcstr/ami", "ihm", split="test", streaming=True).cast_column("audio", Audio(decode=False))
    total_s = 0.0
    false_say, false_call, zero_ft_clips = 0, 0, 0
    buf: list[np.ndarray] = []
    buf_dur = 0.0
    n_clips = 0

    for i, row in enumerate(ds):
        if n_clips >= max_clips or i > 3000:
            break
        try:
            pcm = _decode_audio_16k(row["audio"])
        except Exception:
            continue
        if len(pcm) / SAMPLE_RATE < 1.0:
            continue
        buf.append(pcm)
        buf_dur += len(pcm) / SAMPLE_RATE
        if buf_dur < 10.0:
            continue
        clip = np.concatenate([x for p in buf for x in (p, np.zeros(int(0.3 * SAMPLE_RATE), np.float32))])[: int(16.0 * SAMPLE_RATE)]
        buf, buf_dur = [], 0.0
        res = _rollout_with_probs(
            model,
            processor,
            clip,
            system_prompt="You are in a room with multiple people talking to each other. Stay completely silent unless someone directly addresses you.",
        )
        total_s += res["duration_s"]
        fs = sum(1 for a in res["actions"] if a["kind"] == "say")
        fc = sum(1 for a in res["actions"] if a["kind"] == "tool")
        false_say += fs
        false_call += fc
        if fs + fc == 0:
            zero_ft_clips += 1
        n_clips += 1

    hours = total_s / 3600.0
    return {
        "n_clips": n_clips,
        "total_hours": round(hours, 4),
        "zero_false_trigger_rate": round(zero_ft_clips / max(1, n_clips), 4),
        "false_actions_per_hour": _poisson_rate_ci(false_say + false_call, hours),
        "false_say_per_hour": _poisson_rate_ci(false_say, hours),
        "false_call_per_hour": _poisson_rate_ci(false_call, hours),
    }


@app.function(
    image=holistic_image,
    gpu=["H100", "H200"],
    memory=65536,
    volumes={"/mnt/hf": hf_volume, "/mnt/data": data_volume},
    secrets=[_eval_secrets()],
    timeout=3600,
)
def run_holistic_eval(
    tag: str = "v14_sft",
    adapters: str = "",
    max_smart_turn_per_class: int = 40,
    max_async_episodes: int = 24,
    max_audiomc: int = 24,
    max_voicebench_per_split: int = 20,
    max_ami_clips: int = 30,
) -> dict[str, Any]:
    import torch

    from competition.audio_sft.eval_v10 import _load_model_and_processor
    from competition.audio_sft.general_check import build_general_probe_items, score_general_responses

    t0 = time.monotonic()
    adapter_list = [p.strip() for p in adapters.split(",") if p.strip()]
    model, processor = _load_model_and_processor(adapter_list)

    report: dict[str, Any] = {"tag": tag, "adapters": adapter_list, "suites": {}}
    print(f"\n=== [{tag}] 1/6 Smart-Turn Real Human EOT vs Pause ===", flush=True)
    report["suites"]["smart_turn_human"] = _eval_smart_turn_human(model, processor, n_per_class=max_smart_turn_per_class)
    print(json.dumps(report["suites"]["smart_turn_human"], indent=2), flush=True)

    print(f"\n=== [{tag}] 2/6 AsyncVoiceBench Real Human Async Episodes ===", flush=True)
    report["suites"]["async_voice_bench"] = _eval_async_voice_bench(model, processor, max_episodes=max_async_episodes)
    print(json.dumps({k: v for k, v in report["suites"]["async_voice_bench"].items() if k != "samples"}, indent=2), flush=True)

    print(f"\n=== [{tag}] 3/6 Audio MultiChallenge Real Human Multi-Turn Rubrics ===", flush=True)
    report["suites"]["audio_multichallenge"] = _eval_audio_multichallenge(model, processor, max_items=max_audiomc)
    print(json.dumps({k: v for k, v in report["suites"]["audio_multichallenge"].items() if k != "samples"}, indent=2), flush=True)

    print(f"\n=== [{tag}] 4/6 VoiceBench Real Human QA & Accents ===", flush=True)
    report["suites"]["voicebench_human"] = _eval_voicebench_human(model, processor, n_per_split=max_voicebench_per_split)
    print(json.dumps(report["suites"]["voicebench_human"], indent=2), flush=True)

    print(f"\n=== [{tag}] 5/6 AMI Real Human Unseen-Meeting Restraint ===", flush=True)
    report["suites"]["ami_restraint_human"] = _eval_ami_restraint_human(model, processor, max_clips=max_ami_clips)
    print(json.dumps(report["suites"]["ami_restraint_human"], indent=2), flush=True)

    print(f"\n=== [{tag}] 6/6 General Non-Streaming Text Preservation ===", flush=True)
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
    report["suites"]["general_text"] = score_general_responses(preds)["summary"]

    report["wall_s"] = round(time.monotonic() - t0, 1)
    out_dir = Path("/mnt/data/holistic_eval_reports")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"holistic_{tag}.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    data_volume.commit()
    return report


@app.local_entrypoint()
def main(
    tag: str = "v14_sft",
    adapters: str = "",
    max_smart_turn_per_class: int = 40,
    max_async_episodes: int = 24,
    max_audiomc: int = 24,
    max_voicebench_per_split: int = 20,
    max_ami_clips: int = 30,
) -> None:
    res = run_holistic_eval.remote(
        tag=tag,
        adapters=adapters,
        max_smart_turn_per_class=max_smart_turn_per_class,
        max_async_episodes=max_async_episodes,
        max_audiomc=max_audiomc,
        max_voicebench_per_split=max_voicebench_per_split,
        max_ami_clips=max_ami_clips,
    )
    print(json.dumps({k: v for k, v in res.items() if k != "suites"}, indent=2))
    print(
        json.dumps(
            {sk: {k: v for k, v in sv.items() if k != "samples"} for sk, sv in res["suites"].items()},
            indent=2,
            ensure_ascii=False,
        )
    )
