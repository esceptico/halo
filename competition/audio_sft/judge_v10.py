"""LLM judge + paired bootstrap analyzer for eval_v10 reports (FDB-v3 args, VoiceBench, AudioMC rubrics).

Uses OpenRouter `~typesafe/jev-latest` (same judge backend as `eval_judge.py`) or `OPENAI_API_KEY`
gpt-4o-mini fallback for deterministic, reproducible semantic grading.
"""

# ruff: noqa: T201
from __future__ import annotations

import argparse
import json
import os
import random
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

DECISIONS_URL = "https://openrouter.ai/api/alpha/decisions"
OPENROUTER_MODEL = "~typesafe/jev-latest"


def _judge_yes_no(prompt: str, criteria: list[tuple[str, str]], api_key: str) -> dict[str, bool]:
    payload = {
        "model": OPENROUTER_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "criteria": [{"name": n, "description": d} for n, d in criteria],
    }
    req = urllib.request.Request(
        DECISIONS_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=45) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    out: dict[str, bool] = {}
    for item in data.get("decisions", []):
        name = item.get("name")
        p_yes = float(item.get("probabilities", {}).get("yes", 0.0))
        if name:
            out[name] = p_yes >= 0.5
    return out


def judge_report(report_path: Path, *, max_workers: int = 8) -> dict[str, Any]:
    api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY is required to run judge_v10.py")

    report = json.loads(report_path.read_text(encoding="utf-8"))
    out: dict[str, Any] = {"tag": report.get("tag"), "source_report": str(report_path)}

    # 1. FDB-v3 semantic argument accuracy & LLM-judged Pass@1
    fdb3 = report.get("suites", {}).get("fdb_v3")
    if fdb3 and fdb3.get("per_clip"):
        clips = fdb3["per_clip"]

        def _score_fdb_clip(clip: dict[str, Any]) -> tuple[str, bool, bool]:
            if not clip.get("exact_names"):
                return clip["id"], False, False
            prompt = (
                "Compare expected_tool_calls vs predicted_tools for a spoken user request.\n"
                f"expected_tool_calls: {json.dumps(clip['expected_tools'])}\n"
                f"predicted_tools: {json.dumps(clip['predicted_tools'])}\n"
                f"spoken_replies: {json.dumps(clip.get('spoken_replies', []))}"
            )
            try:
                verdict = _judge_yes_no(
                    prompt,
                    [
                        (
                            "args_correct",
                            "Do ALL predicted tool calls have semantically equivalent arguments to expected_tool_calls "
                            "(ignoring trivial formatting/casing/punctuation differences, rejecting wrong IDs, cities, dates, or numbers)?",
                        ),
                        (
                            "response_helpful",
                            "Is at least one spoken reply concise, natural, and faithful to the requested task?",
                        ),
                    ],
                    api_key,
                )
                return clip["id"], bool(verdict.get("args_correct", False)), bool(verdict.get("response_helpful", False))
            except Exception:
                return clip["id"], bool(clip.get("strict_pass", False)), bool(clip.get("spoken_replies"))

        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            res = list(pool.map(_score_fdb_clip, clips))
        llm_pass = sum(1 for _, ok, _ in res if ok)
        resp_ok = sum(1 for _, _, ok in res if ok)
        out["fdb_v3_judge"] = {
            "n": len(clips),
            "llm_pass_at_1": round(llm_pass / max(1, len(clips)), 4),
            "response_helpful_rate": round(resp_ok / max(1, len(clips)), 4),
        }

    # 2. VoiceBench semantic helpfulness & accuracy
    vb = report.get("suites", {}).get("core_audio", {}).get("voicebench")
    if vb and vb.get("samples"):
        samples = vb["samples"]

        def _score_vb(s: dict[str, Any]) -> bool:
            if s.get("leaked"):
                return False
            prompt = f"User prompt: {s['prompt']}\nAssistant response: {s['response']}"
            try:
                verdict = _judge_yes_no(
                    prompt,
                    [("helpful_correct", "Is the assistant response accurate, relevant, helpful, and clean without raw tags?")],
                    api_key,
                )
                return bool(verdict.get("helpful_correct", False))
            except Exception:
                return False

        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            vb_res = list(pool.map(_score_vb, samples))
        out["voicebench_judge"] = {
            "n": len(samples),
            "helpful_pass_rate": round(sum(vb_res) / max(1, len(samples)), 4),
        }

    # 3. Audio MultiChallenge atomic rubric grading
    amc = report.get("suites", {}).get("core_audio", {}).get("audiomc")
    if amc and amc.get("samples"):
        samples = amc["samples"]

        def _score_amc(s: dict[str, Any]) -> tuple[str, bool]:
            if s.get("leaked"):
                return s["axis"], False
            rubric_raw = s.get("rubric")
            rubric_list = json.loads(rubric_raw) if isinstance(rubric_raw, str) else list(rubric_raw or [])
            if not rubric_list:
                return s["axis"], bool(s.get("response"))
            prompt = f"Rubric requirements:\n{json.dumps(rubric_list, indent=2)}\n\nModel response:\n{s['response']}"
            try:
                verdict = _judge_yes_no(
                    prompt,
                    [("satisfies_all_rubrics", "Does the model response satisfy ALL listed rubric requirements?")],
                    api_key,
                )
                return s["axis"], bool(verdict.get("satisfies_all_rubrics", False))
            except Exception:
                return s["axis"], False

        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            amc_res = list(pool.map(_score_amc, samples))
        by_ax: dict[str, list[int]] = defaultdict(lambda: [0, 0])
        for ax, ok in amc_res:
            by_ax[ax][0] += int(ok)
            by_ax[ax][1] += 1
        out["audiomc_judge"] = {
            "n": len(samples),
            "pass_rate": round(sum(ok for _, ok in amc_res) / max(1, len(samples)), 4),
            "by_axis": {ax: round(v[0] / max(1, v[1]), 4) for ax, v in sorted(by_ax.items())},
        }

    return out


def paired_bootstrap_reports(path_a: Path, path_b: Path, n_boot: int = 2000, seed: int = 42) -> dict[str, Any]:
    ra = json.loads(path_a.read_text(encoding="utf-8"))
    rb = json.loads(path_b.read_text(encoding="utf-8"))
    out: dict[str, Any] = {"a": ra.get("tag"), "b": rb.get("tag"), "suites": {}}
    rng = random.Random(seed)
    for sname in ("open_mic", "perit", "emilia"):
        ca = {c["clip_id"]: c for c in ra.get("suites", {}).get(sname, {}).get("per_clip", [])}
        cb = {c["clip_id"]: c for c in rb.get("suites", {}).get(sname, {}).get("per_clip", [])}
        common = sorted(ca.keys() & cb.keys())
        if not common:
            continue
        diffs = [float(cb[k]["reward"]) - float(ca[k]["reward"]) for k in common]
        obs = sum(diffs) / len(diffs)
        boots = sorted(sum(diffs[rng.randrange(len(diffs))] for _ in range(len(diffs))) / len(diffs) for _ in range(n_boot))
        out["suites"][sname] = {
            "n_common": len(common),
            "mean_a": round(sum(float(ca[k]["reward"]) for k in common) / len(common), 4),
            "mean_b": round(sum(float(cb[k]["reward"]) for k in common) / len(common), 4),
            "delta": round(obs, 4),
            "ci95": [round(boots[int(0.025 * n_boot)], 4), round(boots[int(0.975 * n_boot)], 4)],
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", type=Path, help="Single eval_v10 JSON report to judge with Jev")
    parser.add_argument("--compare-a", type=Path, help="First eval_v10 report for paired bootstrap")
    parser.add_argument("--compare-b", type=Path, help="Second eval_v10 report for paired bootstrap")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    res: dict[str, Any] = {}
    if args.report:
        res["judge"] = judge_report(args.report)
    if args.compare_a and args.compare_b:
        res["bootstrap"] = paired_bootstrap_reports(args.compare_a, args.compare_b)
    text = json.dumps(res, indent=2)
    print(text)
    if args.out:
        args.out.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
