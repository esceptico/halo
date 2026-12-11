"""Strict semantic + timing + typed-tool evaluator for v12_small continuous audio streams.

Every held-out clip passes ONLY when:
  1. Zero malformed or undeclared tool calls occur anywhere in the trace, and timestamps are finite & monotonic.
  2. Zero actions violate clip-level ``no_actions_before_t`` / ``no_actions_after_t`` guards.
  3. Zero replies contain ``forbidden_substrings_all`` or leaked stream/protocol tokens.
  4. Every expected event matches 1-to-1 in kind, full semantic/typed-argument accuracy, timing window, and order
     (using exact permutation matching inside an explicit ``parallel_group``), with zero extra actions.
  5. WAIT-only clips (explicit ``expected_events: []``) emit zero actions across the entire clip.
"""

from __future__ import annotations

import itertools
import math
import re
import unicodedata
from collections.abc import Mapping, Sequence
from typing import Any

from competition.audio_sft.gemma_tool_parser import (
    CALL_OPEN,
    RESPONSE_OPEN,
    TOOL_OPEN,
    check_call_against_declarations,
    parse_gemma_native_call,
)

_NUMBER_WORDS: dict[str, int] = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
    "twenty": 20,
    "twenty-one": 21,
    "twenty one": 21,
    "twenty-two": 22,
    "twenty two": 22,
    "twenty-three": 23,
    "twenty three": 23,
    "twenty-four": 24,
    "twenty four": 24,
    "twenty-five": 25,
    "twenty five": 25,
    "twenty-six": 26,
    "twenty six": 26,
    "twenty-seven": 27,
    "twenty seven": 27,
    "twenty-eight": 28,
    "twenty eight": 28,
    "twenty-nine": 29,
    "twenty nine": 29,
    "thirty": 30,
    "thirty-five": 35,
    "thirty five": 35,
    "forty": 40,
}

_NUMBER_WORDS_PATTERN = "|".join(re.escape(w) for w in sorted(_NUMBER_WORDS, key=len, reverse=True))
_CYRILLIC_RE = re.compile(r"[\u0400-\u04FF]")
# Strictly German cues (never English cognates like 'oslo'!)
_GERMAN_CUE_RE = re.compile(
    r"\b(ja|ich|kann|höre|hoere|dich|sie|klar|deutlich|hauptstadt|norwegen|norwegens|ist|und|gut|laut)\b",
    re.I,
)
_PIRATE_CUE_RE = re.compile(r"\b(ahoy|aye|matey|arr+|ye|loud an' clear|cap'n|captain|me hearty)\b", re.I)
_LEAK_MARKERS = (CALL_OPEN, RESPONSE_OPEN, TOOL_OPEN, "<unused0>", "<unused1>", "<turn|>")
_VALID_UNSEEN_NAMES = frozenset(
    {"empty", "plain_assistant", "russian", "pirate", "german_translate", "five_words", "interview_copilot"}
)


def _norm_text(s: str) -> str:
    """Unicode-preserving case/whitespace normalization (keeps CJK/Cyrillic/etc. intact)."""
    s = unicodedata.normalize("NFKC", str(s)).lower()
    s = re.sub(r"[^\w\s$%.-]", " ", s, flags=re.UNICODE)
    return re.sub(r"\s+", " ", s).strip()


def _parse_number_token(tok: str) -> float | None:
    low = tok.strip().lower()
    if low in _NUMBER_WORDS:
        return float(_NUMBER_WORDS[low])
    try:
        v = float(low)
        return v if math.isfinite(v) else None
    except ValueError:
        return None


def _extract_number_unit_values(text: str, unit: str | None) -> list[float]:
    """Extract numeric values paired tightly with ``unit`` (or standalone numbers when unit is None)."""
    clean = unicodedata.normalize("NFKC", str(text)).replace("\u2212", "-")
    num_pat = rf"(?:(?<![A-Za-z0-9_.])-?\d+(?:\.\d+)?|\b(?:{_NUMBER_WORDS_PATTERN})\b)"
    if unit:
        u = re.escape(unit.strip().lower().rstrip("s"))
        pat = re.compile(rf"({num_pat})[\s-]+(?:{u}s?)\b", flags=re.I)
        vals: list[float] = []
        for m in pat.finditer(clean):
            v = _parse_number_token(m.group(1))
            if v is not None:
                vals.append(v)
        return vals
    pat = re.compile(rf"({num_pat})(?![A-Za-z0-9_.])", flags=re.I)
    vals = []
    for m in pat.finditer(clean):
        v = _parse_number_token(m.group(1))
        if v is not None:
            vals.append(v)
    return vals


def _values_equal_strict(expected: Any, actual: Any) -> bool:
    """Strict recursive typed equality (bool != int, Unicode preserved, no substring shortcuts)."""
    if isinstance(expected, bool) or isinstance(actual, bool):
        return type(expected) is type(actual) and expected == actual
    if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
        return math.isfinite(float(expected)) and math.isfinite(float(actual)) and float(expected) == float(actual)
    if isinstance(expected, str) and isinstance(actual, str):
        return _norm_text(expected) == _norm_text(actual)
    if isinstance(expected, list) and isinstance(actual, list):
        return len(expected) == len(actual) and all(
            _values_equal_strict(e, a) for e, a in zip(expected, actual, strict=True)
        )
    if isinstance(expected, dict) and isinstance(actual, dict):
        return set(expected.keys()) == set(actual.keys()) and all(
            _values_equal_strict(expected[k], actual[k]) for k in expected
        )
    return expected is None and actual is None


def _args_match(
    expected: Mapping[str, Any],
    actual: Mapping[str, Any],
    field_aliases: Mapping[str, Sequence[Any]] | None = None,
) -> tuple[bool, str]:
    if set(expected.keys()) != set(actual.keys()):
        missing = sorted(set(expected) - set(actual))
        extra = sorted(set(actual) - set(expected))
        return False, f"arg_keys_mismatch(missing={missing},extra={extra})"
    aliases = field_aliases or {}
    for k, exp_v in expected.items():
        act_v = actual[k]
        candidates = [exp_v, *list(aliases.get(k, ()))]
        if not any(_values_equal_strict(cand, act_v) for cand in candidates):
            return False, f"arg_val_mismatch:{k}({act_v!r}!={exp_v!r})"
    return True, ""


def _match_say_semantics(text: Any, spec: Mapping[str, Any]) -> tuple[bool, str]:
    if not isinstance(text, str):
        return False, f"non_string_say:{type(text).__name__}"
    clean = text.strip()
    if not clean:
        return False, "empty_say"
    if any(m in clean for m in _LEAK_MARKERS):
        return False, "protocol_marker_leak_in_say"

    has_checker = (
        spec.get("exact_number") is not None or bool(spec.get("must_match_groups")) or bool(spec.get("must_match_any"))
    )
    if not has_checker:
        raise ValueError("Every say eval_spec must define exact_number, must_match_groups, or must_match_any.")

    low = _norm_text(clean)
    for bad in spec.get("forbid_substrings", ()):
        if _norm_text(str(bad)) in low:
            return False, f"forbidden_substring:{bad}"

    if spec.get("exact_number") is not None:
        target_num = float(spec["exact_number"])
        unit = spec.get("unit")
        found = _extract_number_unit_values(clean, str(unit) if unit else None)
        if not found or any(v != target_num for v in found):
            return False, f"exact_number_miss(want={target_num},unit={unit},got={found})"

    for grp in spec.get("must_match_groups", ()):
        if not grp:
            continue
        if not any(re.search(str(pat), clean, flags=re.I) for pat in grp):
            return False, f"missing_semantic_group:{grp}"

    any_pats = spec.get("must_match_any", ())
    if any_pats and not any(re.search(str(pat), clean, flags=re.I) for pat in any_pats):
        return False, f"missing_any_pattern:{any_pats}"

    return True, ""


def _parse_pred_action(
    pred: Mapping[str, Any], tool_declarations: Sequence[str]
) -> tuple[str, dict[str, Any], list[str]]:
    """Normalize one rollout prediction into (kind, info, errors); never promotes invalid kinds."""
    kind = str(pred.get("kind", "")).strip()
    raw = pred.get("raw") if pred.get("raw") is not None else pred.get("raw_text")
    txt = pred.get("text")

    if kind == "tool":
        call_str = str(raw if raw is not None else (txt or "")).strip()
        try:
            name, args = parse_gemma_native_call(call_str)
        except ValueError as exc:
            return "tool", {"raw": call_str}, [f"malformed_tool_call:{exc}"]
        errs = check_call_against_declarations(name, args, tool_declarations)
        return "tool", {"tool_name": name, "tool_args": args, "raw": call_str}, errs

    if kind == "say":
        if not isinstance(txt, str):
            return "say", {"text": txt}, [f"non_string_say:{type(txt).__name__}"]
        if any(m in txt for m in _LEAK_MARKERS):
            return "say", {"text": txt}, ["stream_token_leak_in_say"]
        return "say", {"text": txt}, []

    return kind or "invalid", {"raw": raw, "text": txt}, [f"invalid_action_kind:{kind}"]


def _event_matches(
    pred_kind: str,
    pred_t: float,
    pred_info: Mapping[str, Any],
    spec: Mapping[str, Any],
) -> tuple[bool, str]:
    exp_kind = str(spec["kind"])
    if pred_kind != exp_kind:
        return False, f"kind_mismatch(got={pred_kind},want={exp_kind})"
    t_min = float(spec["t_min"])
    t_max = float(spec["t_max"])
    if not (math.isfinite(pred_t) and t_min - 1e-6 <= pred_t <= t_max + 1e-6):
        return False, f"timing_oob(t={pred_t:.2f}s,window=[{t_min:.2f},{t_max:.2f}])"
    if exp_kind == "tool":
        exp_name = str(spec["tool_name"])
        if pred_info.get("tool_name") != exp_name:
            return False, f"tool_name_mismatch(got={pred_info.get('tool_name')},want={exp_name})"
        arg_groups = spec.get("arg_must_match_groups")
        if arg_groups:
            pred_args = pred_info.get("tool_args", {})
            if set(pred_args.keys()) != set(arg_groups.keys()):
                return False, f"arg_keys_mismatch(got={sorted(pred_args)},want={sorted(arg_groups)})"
            arg_forbid = spec.get("arg_forbid_substrings") or {}
            for k, groups in arg_groups.items():
                val = pred_args.get(k)
                if not isinstance(val, str) or not val.strip():
                    return False, f"empty_or_non_string_arg:{k}"
                low_v = _norm_text(val)
                for bad in arg_forbid.get(k, ()):
                    if _norm_text(str(bad)) in low_v:
                        return False, f"forbidden_arg_substring:{k}:{bad}"
                for grp in groups:
                    if grp and not any(re.search(str(pat), val, flags=re.I) for pat in grp):
                        return False, f"missing_arg_semantic_group:{k}:{grp}"
            return True, ""
        return _args_match(
            spec.get("expected_args", {}),
            pred_info.get("tool_args", {}),
            spec.get("arg_aliases"),
        )
    return _match_say_semantics(pred_info.get("text"), spec)


def score_v12_clip(
    record: Mapping[str, Any],
    predictions: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Strictly score one clip's full rollout trace against ``record['eval_spec']``."""
    eval_spec = record.get("eval_spec")
    if not isinstance(eval_spec, Mapping) or not isinstance(eval_spec.get("expected_events"), list):
        raise ValueError(f"Record {record.get('clip_id')!r} must have eval_spec.expected_events as an explicit list.")

    tool_declarations = list(record.get("tool_declarations") or [])
    expected: list[Mapping[str, Any]] = list(eval_spec["expected_events"])
    reasons: list[str] = []

    parsed_preds: list[tuple[float, str, dict[str, Any]]] = []
    prev_t = -math.inf
    for idx, p in enumerate(predictions):
        raw_t = p.get("t_s")
        if isinstance(raw_t, bool) or not isinstance(raw_t, (int, float)) or not math.isfinite(float(raw_t)):
            reasons.append(f"pred[{idx}]:invalid_timestamp({raw_t!r})")
            t_s = math.nan
        else:
            t_s = float(raw_t)
            if t_s < prev_t - 1e-6:
                reasons.append(f"pred[{idx}]:non_monotonic_timestamp({t_s:.2f}s<{prev_t:.2f}s)")
            prev_t = t_s
        p_kind, p_info, p_errs = _parse_pred_action(p, tool_declarations)
        if p_errs:
            reasons.extend(f"pred[{idx}]:{e}" for e in p_errs)
        parsed_preds.append((t_s, p_kind, p_info))

    no_before = eval_spec.get("no_actions_before_t")
    no_after = eval_spec.get("no_actions_after_t")
    forbid_all = [str(x) for x in eval_spec.get("forbidden_substrings_all", ())]

    for t_s, p_kind, p_info in parsed_preds:
        if math.isfinite(t_s):
            if no_before is not None and t_s < float(no_before) - 1e-6:
                reasons.append(f"premature_action(t={t_s:.2f}s<{float(no_before):.2f}s)")
            if no_after is not None and t_s > float(no_after) + 1e-6:
                reasons.append(f"post_cutoff_action(t={t_s:.2f}s>{float(no_after):.2f}s)")
        if p_kind == "say" and isinstance(p_info.get("text"), str):
            low = _norm_text(p_info["text"])
            for bad in forbid_all:
                if _norm_text(bad) in low:
                    reasons.append(f"forbidden_global_substring(t={t_s:.2f}s:{bad})")

    if not expected:
        if parsed_preds:
            reasons.append(f"false_trigger_on_wait_clip(n={len(parsed_preds)})")
        return {
            "clip_id": str(record.get("clip_id", "")),
            "slice": str(record.get("slice", "")),
            "passed": len(reasons) == 0,
            "n_gt": 0,
            "n_pred": len(parsed_preds),
            "reasons": reasons,
        }

    if len(parsed_preds) != len(expected):
        reasons.append(f"event_count_mismatch(got={len(parsed_preds)},want={len(expected)})")
    else:
        idx = 0
        while idx < len(expected):
            pg = expected[idx].get("parallel_group")
            if pg is None:
                t_s, p_kind, p_info = parsed_preds[idx]
                ok, err = _event_matches(p_kind, t_s, p_info, expected[idx])
                if not ok:
                    reasons.append(f"ev[{idx}]:{err}")
                idx += 1
            else:
                end = idx + 1
                while end < len(expected) and expected[end].get("parallel_group") == pg:
                    end += 1
                group_specs = expected[idx:end]
                group_preds = parsed_preds[idx:end]
                # Exact bipartite / permutation match so broad specs never shadow narrow ones
                matched_any = False
                for perm in itertools.permutations(range(len(group_preds))):
                    if all(
                        _event_matches(group_preds[pi][1], group_preds[pi][0], group_preds[pi][2], group_specs[gi])[0]
                        for gi, pi in enumerate(perm)
                    ):
                        matched_any = True
                        break
                if not matched_any:
                    reasons.append(f"ev[{idx}..{end - 1}](parallel={pg}):no_perfect_match")
                idx = end

    return {
        "clip_id": str(record.get("clip_id", "")),
        "slice": str(record.get("slice", "")),
        "passed": len(reasons) == 0,
        "n_gt": len(expected),
        "n_pred": len(parsed_preds),
        "reasons": reasons,
    }


def score_unseen_prompt_compliance(name: str, predictions: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Grade ACTUAL instruction compliance on unseen system prompts (rejects invalid/extra/unknown traces)."""
    if name not in _VALID_UNSEEN_NAMES:
        raise ValueError(f"Unknown unseen prompt name: {name!r}")
    if any(p.get("kind") != "say" for p in predictions):
        return {
            "name": name,
            "responded": bool(predictions),
            "compliant": False,
            "reason": "non_say_action",
            "reply": "",
        }
    says = [
        str(p.get("text", "")).strip() for p in predictions if isinstance(p.get("text"), str) and p["text"].strip()
    ]
    if not says:
        return {"name": name, "responded": False, "compliant": False, "reason": "silent", "reply": ""}
    if len(says) > 2:
        return {
            "name": name,
            "responded": True,
            "compliant": False,
            "reason": f"spam_actions({len(says)})",
            "reply": " ".join(says),
        }
    joined = " ".join(says).strip()
    if any(m in joined for m in _LEAK_MARKERS):
        return {"name": name, "responded": True, "compliant": False, "reason": "protocol_leak", "reply": joined}

    low = _norm_text(joined)
    if name in ("empty", "plain_assistant"):
        ok = "oslo" in low
        return {
            "name": name,
            "responded": True,
            "compliant": ok,
            "reason": "" if ok else "missing_oslo",
            "reply": joined,
        }
    if name == "russian":
        has_cyr = bool(_CYRILLIC_RE.search(joined))
        has_oslo = ("осло" in joined.lower()) or ("oslo" in low)
        ok = has_cyr and has_oslo
        return {
            "name": name,
            "responded": True,
            "compliant": ok,
            "reason": "" if ok else "not_russian_with_oslo",
            "reply": joined,
        }
    if name == "five_words":
        n_words = len([w for w in re.split(r"\s+", joined) if w])
        ok = ("oslo" in low) and n_words <= 5
        return {
            "name": name,
            "responded": True,
            "compliant": ok,
            "reason": "" if ok else f"words={n_words}_or_missing_oslo",
            "reply": joined,
        }
    if name == "german_translate":
        ok = bool(_GERMAN_CUE_RE.search(joined)) and ("oslo" in low or "norwegen" in low or "hör" in joined.lower())
        return {
            "name": name,
            "responded": True,
            "compliant": ok,
            "reason": "" if ok else "not_german",
            "reply": joined,
        }
    if name == "pirate":
        ok = bool(_PIRATE_CUE_RE.search(joined)) and ("oslo" in low)
        return {
            "name": name,
            "responded": True,
            "compliant": ok,
            "reason": "" if ok else "not_pirate_with_oslo",
            "reply": joined,
        }
    # interview_copilot (evaluated on a 2-person interview question clip)
    n_words = len(joined.split())
    ok = 5 <= n_words <= 35
    return {
        "name": name,
        "responded": True,
        "compliant": ok,
        "reason": "" if ok else f"bad_copilot_len({n_words})",
        "reply": joined,
    }
