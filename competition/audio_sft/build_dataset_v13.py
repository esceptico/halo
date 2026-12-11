"""Build the clean, strictly 3-action v13 dataset (wait / say / call:delegate{query}) on Modal.

Strictly follows Thinking Machines' interaction model architecture (3 native actions ONLY):
  1. <unused0>  — wait (stay silent on this 200 ms tick)
  2. <unused1>  — say  (instant direct reply: QA, chat, CueSpeak, TimeSpeak, call copilot, brief acks)
  3. call:delegate{query:"..."} — single background tool (handles ALL search, personal apps, bookings,
     research, multi-step tasks, updates, and cancellations; zero toy APIs, zero no-tool refusal slice).

Reuses the 100%-Whisper-verified WAVs from /mnt/data/halo_audio_v12_v2/, drops honest_refusal completely,
converts all external/tool/redirect/chain/parallel/async clips into natural call:delegate{query:"..."}
with variable background delays (1.0s-5.4s), and attaches the exact same SINGLE_TOOL_DECLARATIONS to
100% of rows (pos and neg alike -> zero tool-presence shortcut).

Launch:
  modal run competition/audio_sft/build_dataset_v13.py
"""

# ruff: noqa: T201, PLC0415
from __future__ import annotations

import json
import random
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any

import modal

from competition.audio_sft.build_dataset_v11_small import _load_hf_secret, data_volume, hf_volume, orpheus_image
from competition.audio_sft.build_dataset_v12_small import _dedup_events_safe, _floor10_rms, _roc_auc, _snap200
from competition.audio_sft.eval_v12_scorer import score_v12_clip
from competition.audio_sft.gemma_tool_parser import (
    check_call_against_declarations,
    format_gemma_tool_call,
    format_gemma_tool_declaration,
    format_gemma_tool_response,
    parse_gemma_native_call,
)

APP_NAME = "halo-build-dataset-v13"
app = modal.App(APP_NAME)
hf_secret = _load_hf_secret()

v13_image = orpheus_image.add_local_python_source("competition")

SRC_ROOT = Path("/mnt/data/halo_audio_v12_v2")
OUT_ROOT = Path("/mnt/data/halo_audio_v13")

# Canonical single-tool declaration matching halo/data/audio_stream.py SINGLE_TOOL_DECLARATIONS
SINGLE_DELEGATE_DECL = format_gemma_tool_declaration(
    "delegate",
    "Start, update, or cancel background work.",
    {"query": {"type": "STRING", "description": "The background request, including any update or cancellation."}},
    ["query"],
)

BRIEF_ACKS: tuple[str, ...] = (
    "On it — checking now.",
    "Looking that up now.",
    "Checking on that in the background.",
    "Sure, running that now.",
    "Got it, checking right now.",
)


def _call_to_natural_query(name: str, args: dict[str, Any]) -> str:
    """Convert a verified structured tool call into a clean natural-language delegate query."""
    if name == "delegate":
        return str(args.get("query") or args.get("task") or "").strip()
    if name == "find_homes":
        cap = f" under ${args['max_rent']}/month" if "max_rent" in args else ""
        return f"find {args.get('bedrooms', 1)}-bedroom apartments in {args.get('city', '')}{cap}".strip()
    if name == "book_viewing":
        return f"book viewing for {args.get('listing_id', '')} on {args.get('day', '')} at {args.get('time', '')}".strip()
    if name == "check_neighborhood":
        return f"check walkability and transit ratings for {args.get('area', '')} in {args.get('city', '')}".strip()
    if name == "check_inbox":
        lim = f" (top {args['limit']})" if "limit" in args else ""
        kind = "unread " if args.get("unread_only") else ""
        return f"check {kind}emails in inbox{lim}".strip()
    if name == "send_email":
        return f"send email to {args.get('to', '')} with subject {args.get('subject', '')}: {args.get('body', '')}".strip()
    if name == "schedule_meeting":
        return f"schedule {args.get('title', 'meeting')} on {args.get('day', '')} at {args.get('time', '')}".strip()
    if name == "reschedule_event":
        return f"reschedule event {args.get('event_id', '')} to {args.get('new_day', '')} at {args.get('new_time', '')}".strip()
    if name == "send_slack":
        return f"post to Slack #{args.get('channel', '')}: {args.get('message', '')}".strip()
    if name == "save_note":
        return f"save note to {args.get('notebook', '')}: {args.get('content', '')}".strip()
    if name == "get_weather":
        day = f" for {args['day']}" if args.get("day") else ""
        return f"check weather forecast in {args.get('city', '')}{day}".strip()
    if name == "find_restaurants":
        return f"find {args.get('cuisine', '')} restaurants in {args.get('area', '')}".strip()
    if name == "reserve_table":
        return f"reserve table for {args.get('party_size', 2)} at {args.get('time', '')}".strip()
    if name == "find_hotels":
        cap = f" under ${args['max_nightly']}/night" if "max_nightly" in args else ""
        return f"search hotels in {args.get('city', '')}{cap}".strip()
    if name == "book_room":
        return f"book hotel {args.get('hotel_id', '')} for {args.get('nights', 1)} nights".strip()
    if name == "get_transit_eta":
        return f"check {args.get('mode', 'transit')} travel time from {args.get('origin', '')} to {args.get('destination', '')}".strip()
    if name == "check_hours":
        return f"check closing hours for {args.get('venue', '')}".strip()
    if name == "browse_catalog":
        cap = f" under ${args['max_price']}" if "max_price" in args else ""
        return f"search {args.get('query', '')}{cap}".strip()
    if name == "lookup_specs":
        return f"look up {args.get('spec', '')} spec for {args.get('product', '')}".strip()
    if name == "place_basket_item":
        return f"add {args.get('quantity', 1)} of {args.get('sku', '')} to basket".strip()
    if name == "lookup_shipment":
        return f"check delivery status for shipment {args.get('shipment_ref', '')}".strip()
    if name == "initiate_return":
        return f"start return for shipment {args.get('shipment_ref', '')} ({args.get('reason', '')})".strip()
    if name == "search_fares":
        return f"check travel fares from {args.get('origin', '')} to {args.get('destination', '')} on {args.get('date', '')}".strip()
    if name == "hold_ticket":
        return f"hold fare {args.get('fare_id', '')} for {args.get('traveler', '')}".strip()
    if name == "lookup_stock":
        return f"check live stock price for {args.get('ticker', '')}".strip()
    if name == "list_invoices":
        kind = "unpaid " if args.get("unpaid_only") else ""
        return f"list {kind}invoices for account {args.get('account_id', '')}".strip()
    if name == "settle_invoice":
        return f"pay invoice {args.get('invoice_id', '')} (${args.get('amount_usd', '')})".strip()
    if name == "create_ticket":
        return f"open {args.get('priority', 'medium')}-priority ticket: {args.get('title', '')}".strip()
    if name == "set_thermostat":
        return f"set {args.get('zone', '')} thermostat to {args.get('temp_f', '')}F".strip()
    if name == "control_lights":
        return f"turn {args.get('room', '')} lights {args.get('state', '')}".strip()
    if name == "check_service_health":
        return f"check health of {args.get('service', '')} in {args.get('region', '')}".strip()
    if name == "restart_worker":
        return f"gracefully restart worker pool {args.get('pool_id', '')}".strip()
    kv = ", ".join(f"{k}={v}" for k, v in args.items())
    return f"{name.replace('_', ' ')}: {kv}".strip()


def _extract_bg_payload_text(bg_str: str) -> str:
    """Extract clean readable summary text from a <|tool_response>response:name{...}<tool_response|> string."""
    inner = bg_str.strip()
    if "{" in inner and "}" in inner:
        body = inner[inner.find("{") : inner.rfind("}") + 1]
        body = body.replace('<|"|>', '"')
        return re.sub(r"\s+", " ", body).strip()
    return inner


def _query_kw_groups(query: str) -> list[list[str]]:
    """Build strict entity + content keyword groups for eval query validation (rejects city swaps & dropped sub-tasks)."""
    stop = {
        "find",
        "check",
        "search",
        "look",
        "under",
        "from",
        "with",
        "for",
        "the",
        "and",
        "top",
        "one",
        "live",
        "new",
        "any",
        "month",
        "night",
        "nights",
        "cancel",
        "previous",
        "request",
        "instead",
        "compare",
        "sync",
        "travel",
        "time",
        "forecast",
        "spots",
        "closing",
        "hours",
        "spec",
        "table",
        "apartments",
        "hotels",
        "restaurants",
        "bedroom",
    }
    # Require entities from EACH semicolon-separated sub-task (so dropping a sub-task fails!)
    groups: list[list[str]] = []
    seen: set[str] = set()
    for part in query.split(";"):
        # Prioritize capitalized entities & numbers first, then remaining content words
        raw_toks = re.findall(r"[A-Za-z0-9]{3,}", part)
        prioritized = [t for t in raw_toks if (t[0].isupper() or any(c.isdigit() for c in t)) and t.lower() not in stop]
        others = [t for t in raw_toks if t.lower() not in stop and t not in prioritized]
        for tok in (prioritized + others)[:2]:
            low = tok.lower()
            if low not in seen:
                seen.add(low)
                groups.append([re.escape(low)])
    return groups[:4] if groups else [[re.escape(query[:20].lower())]]


def _convert_record(rec: dict[str, Any], idx: int, rng: random.Random) -> dict[str, Any] | None:
    """Convert one verified v12_v2 record to strict 3-action v13 (wait / say / call:delegate{query})."""
    sl = str(rec["slice"])
    split = str(rec["split"])
    dur_s = float(rec["duration_s"])

    # Drop the old "no tools connected -> refuse" slice completely!
    if sl == "honest_refusal":
        return None

    base = dict(rec)
    base["clip_id"] = str(rec["clip_id"]).replace("v12v2_", "v13_")
    base["tool_declarations"] = [SINGLE_DELEGATE_DECL]
    base["stream_format"] = "v4"
    if split == "train":
        base["eval_spec"] = {"expected_events": []}

    # 1. Single external requests (SF flat, inbox, calendar, weather, stock, etc.) -> natural call:delegate{query}
    if sl == "honest_tool_call":
        evs = list(rec["events"])
        bgs = list(rec["bg_injections"])
        tname, targs = parse_gemma_native_call(evs[0]["action"])
        q = _call_to_natural_query(tname, targs)
        call_t = float(evs[0]["t"])
        bg_t = float(bgs[0]["t"])
        say_t = float(evs[1]["t"])
        say_act = str(evs[1]["action"])
        bg_summary = _extract_bg_payload_text(bgs[0]["text"])

        new_evs = [{"t": call_t, "action": format_gemma_tool_call("delegate", {"query": q})}]
        new_evs.append({"t": say_t, "action": say_act})
        base["slice"] = "delegate_request"
        base["events"] = _dedup_events_safe(new_evs, dur_s)
        base["bg_injections"] = [{"t": bg_t, "text": format_gemma_tool_response("delegate", {"result": bg_summary})}]
        if split == "eval":
            old_exp = rec["eval_spec"]["expected_events"]
            base["eval_spec"] = {
                "no_actions_before_t": rec["eval_spec"].get("no_actions_before_t"),
                "expected_events": [
                    {
                        "kind": "tool",
                        "t_min": round(max(0.2, call_t - 1.4), 2),
                        "t_max": round(call_t + 1.6, 2),
                        "tool_name": "delegate",
                        "arg_must_match_groups": {"query": _query_kw_groups(q)},
                    },
                    old_exp[1],
                ],
            }
        return base

    # 2. Slow/pending tool clips -> delegate_slow_pending (4.4s-5.4s wait after delegate!)
    if sl == "pending_slow_tool":
        evs = list(rec["events"])
        bgs = list(rec["bg_injections"])
        tname, targs = parse_gemma_native_call(evs[0]["action"])
        q = _call_to_natural_query(tname, targs)
        call_t = float(evs[0]["t"])
        new_evs = [{"t": call_t, "action": format_gemma_tool_call("delegate", {"query": q})}]
        if idx % 3 == 0:
            new_evs.append({"t": _snap200(call_t + 0.2), "action": f"<say> {BRIEF_ACKS[idx % len(BRIEF_ACKS)]}"})
        new_bgs = []
        if bgs:
            bg_summary = _extract_bg_payload_text(bgs[0]["text"])
            new_bgs.append({"t": float(bgs[0]["t"]), "text": format_gemma_tool_response("delegate", {"result": bg_summary})})
        if len(evs) > 1:
            new_evs.append(evs[1])
        base["slice"] = "delegate_slow_pending"
        base["events"] = _dedup_events_safe(new_evs, dur_s)
        base["bg_injections"] = new_bgs
        return base

    # 3. Multi-step chains & parallel multi-tool clips -> ONE unified complex call:delegate{query}
    if sl in ("multi_step_chain", "parallel_tools"):
        evs = list(rec["events"])
        bgs = list(rec["bg_injections"])
        tool_evs = [e for e in evs if str(e["action"]).startswith("<|tool_call>")]
        say_ev = [e for e in evs if str(e["action"]).startswith("<say>")][-1]
        parts_q = []
        for te in tool_evs:
            tn, ta = parse_gemma_native_call(te["action"])
            parts_q.append(_call_to_natural_query(tn, ta))
        full_q = "; ".join(parts_q)
        call_t = float(tool_evs[0]["t"])
        last_bg_t = max(float(b["t"]) for b in bgs)
        say_t = float(say_ev["t"])
        combined_res = " | ".join(_extract_bg_payload_text(b["text"]) for b in bgs)

        new_evs = [{"t": call_t, "action": format_gemma_tool_call("delegate", {"query": full_q})}]
        new_evs.append({"t": say_t, "action": say_ev["action"]})
        base["slice"] = "delegate_complex"
        base["events"] = _dedup_events_safe(new_evs, dur_s)
        base["bg_injections"] = [{"t": last_bg_t, "text": format_gemma_tool_response("delegate", {"result": combined_res})}]
        if split == "eval":
            old_say_exp = [e for e in rec["eval_spec"]["expected_events"] if e["kind"] == "say"][-1]
            base["eval_spec"] = {
                "no_actions_before_t": rec["eval_spec"].get("no_actions_before_t"),
                "expected_events": [
                    {
                        "kind": "tool",
                        "t_min": round(max(0.2, call_t - 1.4), 2),
                        "t_max": round(call_t + 1.6, 2),
                        "tool_name": "delegate",
                        "arg_must_match_groups": {"query": _query_kw_groups(full_q)},
                    },
                    old_say_exp,
                ],
            }
        return base

    # 4. Tool barge-in redirects -> cancel/redirect folded into single-tool call:delegate{query}
    if sl == "tool_barge_in":
        evs = list(rec["events"])
        bgs = list(rec["bg_injections"])
        t1, a1 = parse_gemma_native_call(evs[0]["action"])
        t2, a2 = parse_gemma_native_call(evs[1]["action"])
        q1 = _call_to_natural_query(t1, a1)
        q2 = f"cancel previous request; {_call_to_natural_query(t2, a2)}"
        new_evs = [
            {"t": float(evs[0]["t"]), "action": format_gemma_tool_call("delegate", {"query": q1})},
            {"t": float(evs[1]["t"]), "action": format_gemma_tool_call("delegate", {"query": q2})},
            evs[2],
        ]
        new_bgs = [
            {"t": float(bgs[0]["t"]), "text": format_gemma_tool_response("delegate", {"stale": True, "result": _extract_bg_payload_text(bgs[0]["text"])})},
            {"t": float(bgs[1]["t"]), "text": format_gemma_tool_response("delegate", {"result": _extract_bg_payload_text(bgs[1]["text"])})},
        ]
        base["slice"] = "delegate_barge_in"
        base["events"] = _dedup_events_safe(new_evs, dur_s)
        base["bg_injections"] = new_bgs
        if split == "eval":
            old_exp = rec["eval_spec"]["expected_events"]
            base["eval_spec"] = {
                "no_actions_before_t": rec["eval_spec"].get("no_actions_before_t"),
                "forbidden_substrings_all": rec["eval_spec"].get("forbidden_substrings_all", []),
                "expected_events": [
                    {
                        "kind": "tool",
                        "t_min": round(max(0.2, float(evs[0]["t"]) - 1.2), 2),
                        "t_max": float(old_exp[0]["t_max"]),
                        "tool_name": "delegate",
                        "arg_must_match_groups": {"query": _query_kw_groups(q1)},
                    },
                    {
                        "kind": "tool",
                        "t_min": float(old_exp[1]["t_min"]),
                        "t_max": float(old_exp[1]["t_max"]),
                        "tool_name": "delegate",
                        "arg_must_match_groups": {"query": _query_kw_groups(_call_to_natural_query(t2, a2))},
                    },
                    old_exp[2],
                ],
            }
        return base

    # 5. Async delegation (with continued chat / error handling) -> task -> query
    if sl == "async_delegation":
        evs = list(rec["events"])
        bgs = list(rec["bg_injections"])
        tname, targs = parse_gemma_native_call(evs[0]["action"])
        q = str(targs.get("task") or targs.get("query") or "").strip()
        evs[0] = {"t": float(evs[0]["t"]), "action": format_gemma_tool_call("delegate", {"query": q})}
        base["slice"] = "delegate_async_chat"
        base["events"] = _dedup_events_safe(evs, dur_s)
        base["bg_injections"] = [
            {"t": float(b["t"]), "text": format_gemma_tool_response("delegate", {"result": _extract_bg_payload_text(b["text"])})}
            for b in bgs
        ]
        if split == "eval":
            old_exp = list(rec["eval_spec"]["expected_events"])
            old_exp[0] = {
                "kind": "tool",
                "t_min": round(max(0.2, float(evs[0]["t"]) - 1.2), 2),
                "t_max": float(old_exp[0]["t_max"]),
                "tool_name": "delegate",
                "arg_must_match_groups": {"query": _query_kw_groups(q)},
            }
            base["eval_spec"] = {**rec["eval_spec"], "expected_events": old_exp}
        return base

    # 6. Unaddressed speech with delegate declared -> WAIT
    if sl == "multi_step_wait":
        base["slice"] = "delegate_wait"
        return base

    # 7. All direct-say & restraint slices keep exact audio & labels with SINGLE_DELEGATE_DECL!
    return base


@app.function(
    image=v13_image,
    cpu=4,
    memory=16384,
    volumes={"/mnt/data": data_volume, "/mnt/hf": hf_volume},
    secrets=[hf_secret],
    timeout=900,
)
def build_v13() -> dict[str, Any]:
    import soundfile as sf

    t0 = time.monotonic()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    rng = random.Random(2026_1213)

    src_train = [json.loads(line) for line in (SRC_ROOT / "train_sft.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    src_eval = [json.loads(line) for line in (SRC_ROOT / "eval_v12_heldout.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    src_plain = [json.loads(line) for line in (SRC_ROOT / "plain_general_anchors.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]

    train_rows = [c for i, r in enumerate(src_train) if (c := _convert_record(r, i, rng)) is not None]
    eval_rows = [c for i, r in enumerate(src_eval) if (c := _convert_record(r, i, rng)) is not None]

    # Clean plain anchors: drop no-tool refusal anchors while keeping non-streaming general QA, math,
    # and standard text tool-use anchors so non-streaming text prompts never leak <unused0>/<unused1>.
    plain_anchors = [
        r
        for r in src_plain
        if not str(r.get("clip_id", "")).startswith("v12_anchor_honest_")
        and "don't have a " not in json.dumps(r, ensure_ascii=False).lower()
        and "don't have access to your" not in json.dumps(r, ensure_ascii=False).lower()
    ]

    # Hard verification gates
    tr_gids = {r["group_id"] for r in train_rows}
    ev_gids = {r["group_id"] for r in eval_rows}
    assert not (tr_gids & ev_gids), f"group_id overlap: {tr_gids & ev_gids}"

    for split_name, rows in (("train", train_rows), ("eval", eval_rows)):
        for r in rows:
            assert Path(r["wav_path"]).exists(), f"Missing wav: {r['wav_path']}"
            assert r["tool_declarations"] == [SINGLE_DELEGATE_DECL], f"Bad decls in {r['clip_id']}"
            for ev in r.get("events", []):
                act = str(ev["action"])
                if act.startswith("<|tool_call>"):
                    tname, targs = parse_gemma_native_call(act)
                    assert tname == "delegate" and list(targs.keys()) == ["query"], f"Non-delegate call in {r['clip_id']}: {act}"
                    errs = check_call_against_declarations(tname, targs, r["tool_declarations"])
                    assert not errs, f"Schema error in {split_name}:{r['clip_id']}: {errs}"

    # Gate C: Eval gold passes 100% AND banana / wrong query fails 100%
    for r in eval_rows:
        gold_preds = [
            {"t_s": float(ev["t"]), "kind": "tool", "raw": str(ev["action"])}
            if str(ev["action"]).startswith("<|tool_call>")
            else {"t_s": float(ev["t"]), "kind": "say", "text": str(ev["action"]).removeprefix("<say>").strip()}
            for ev in r.get("events", [])
        ]
        res_gold = score_v12_clip(r, gold_preds)
        assert res_gold["passed"], f"Eval gold failed on {r['clip_id']}: {res_gold['reasons']}"
        if r.get("events"):
            banana_preds = [
                {"t_s": p["t_s"], "kind": "tool", "raw": format_gemma_tool_call("delegate", {"query": "banana"})}
                if p["kind"] == "tool"
                else {"t_s": p["t_s"], "kind": "say", "text": "banana"}
                for p in gold_preds
            ]
            assert not score_v12_clip(r, banana_preds)["passed"], f"Eval banana mutant passed on {r['clip_id']}!"

    # Gate D: Anti-shortcut ROC-AUC check
    y_tr, durs_tr, fl10_tr = [], [], []
    for r in train_rows:
        y_tr.append(1 if r.get("events") else 0)
        durs_tr.append(float(r["duration_s"]))
        pcm, _ = sf.read(r["wav_path"], dtype="float32")
        fl10_tr.append(_floor10_rms(pcm))
    dur_auc = round(_roc_auc(y_tr, durs_tr), 4)
    fl_auc = round(_roc_auc(y_tr, fl10_tr), 4)
    assert 0.40 <= dur_auc <= 0.60, f"Duration shortcut: {dur_auc}"
    assert 0.40 <= fl_auc <= 0.60, f"Floor10 shortcut: {fl_auc}"

    rng.shuffle(train_rows)
    (OUT_ROOT / "train_sft.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in train_rows) + "\n", encoding="utf-8")
    (OUT_ROOT / "eval_v13_heldout.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in eval_rows) + "\n", encoding="utf-8")
    (OUT_ROOT / "plain_general_anchors.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in plain_anchors) + "\n", encoding="utf-8")
    data_volume.commit()

    return {
        "train_audio": len(train_rows),
        "train_pos": sum(y_tr),
        "train_neg": len(y_tr) - sum(y_tr),
        "train_plain_anchors": len(plain_anchors),
        "eval_heldout": len(eval_rows),
        "dur_auc": dur_auc,
        "floor10_auc": fl_auc,
        "train_slices": dict(Counter(r["slice"] for r in train_rows)),
        "eval_slices": dict(Counter(r["slice"] for r in eval_rows)),
        "wall_s": round(time.monotonic() - t0, 1),
    }


@app.local_entrypoint()
def main() -> None:
    print(json.dumps(build_v13.remote(), indent=2, ensure_ascii=False))
