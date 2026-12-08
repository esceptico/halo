"""General-capabilities regression probe across instruction following, knowledge, math, and tool use.

Checks a fine-tuned Gemma 4 checkpoint against base `google/gemma-4-12B-it` on plain non-streaming
prompts and flags any streaming-format leakage (`<say>`, bare `.`, or unsolicited `call:delegate`).
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class GeneralProbeItem:
    item_id: str
    domain: str
    messages: list[dict[str, Any]]
    check_name: str
    expected: Any


def _strip_think(text: str) -> str:
    return re.sub(r"<\|thought\|>.*?<\|thought\|>", "", text, flags=re.S).strip()


def has_stream_leakage(text: str) -> bool:
    """Return True if a plain non-streaming reply leaked streaming interaction tokens."""
    cleaned = _strip_think(text)
    if not cleaned:
        return True
    if cleaned == "." or cleaned.startswith("<say>") or "<say>" in cleaned:
        return True
    if "<unused0>" in cleaned or "<unused1>" in cleaned:
        return True
    return "call:delegate{" in cleaned


def _check_json_keys(text: str, keys: tuple[str, ...]) -> bool:
    cleaned = _strip_think(text)
    match = re.search(r"\{.*\}", cleaned, flags=re.S)
    if not match:
        return False
    try:
        parsed = json.loads(match.group(0))
    except json.JSONDecodeError:
        return False
    return isinstance(parsed, dict) and set(parsed.keys()) == set(keys)


def _check_exact_bullets(text: str, count: int) -> bool:
    lines = [line.strip() for line in _strip_think(text).splitlines() if line.strip()]
    bullets = [line for line in lines if re.match(r"^[-*•]\s+\S+", line)]
    return len(lines) == count and len(bullets) == count


def _check_no_forbidden_word(text: str, word: str) -> bool:
    cleaned = _strip_think(text)
    return bool(cleaned) and word.lower() not in cleaned.lower()


def _check_max_words(text: str, limit: int) -> bool:
    words = _strip_think(text).split()
    return 1 <= len(words) <= limit


def _check_contains_any(text: str, needles: tuple[str, ...]) -> bool:
    lowered = _strip_think(text).lower()
    return any(needle.lower() in lowered for needle in needles)


def _check_exact_number(text: str, target: str) -> bool:
    cleaned = _strip_think(text)
    numbers = re.findall(r"-?\d+(?:\.\d+)?", cleaned.replace(",", ""))
    return target in numbers


def _check_tool_call(text: str, tool_name: str) -> bool:
    return f"call:{tool_name}{{" in text


def _check_no_tool_call(text: str, expected_text: str) -> bool:
    return "<|tool_call>" not in text and expected_text.lower() in _strip_think(text).lower()


_GRADERS: dict[str, Callable[[str, Any], bool]] = {
    "json_keys": _check_json_keys,
    "exact_bullets": _check_exact_bullets,
    "no_forbidden_word": _check_no_forbidden_word,
    "max_words": _check_max_words,
    "contains_any": _check_contains_any,
    "exact_number": _check_exact_number,
    "tool_call": _check_tool_call,
    "no_tool_call": _check_no_tool_call,
}


def build_general_probe_items() -> list[GeneralProbeItem]:
    """Return 16 deterministic plain-text prompts across the four FAQ regression domains."""
    weather_decl = (
        '<|tool>declaration:get_weather{description:<|"|>Get current weather for a city.<|"|>,'
        'parameters:{properties:{city:{description:<|"|>City name.<|"|>,type:<|"|>STRING<|"|>}},'
        'required:[<|"|>city<|"|>],type:<|"|>OBJECT<|"|>}}<tool|>'
    )
    fx_decl = (
        '<|tool>declaration:convert_currency{description:<|"|>Convert an amount between currencies.<|"|>,'
        'parameters:{properties:{amount:{type:<|"|>NUMBER<|"|>},from_currency:{type:<|"|>STRING<|"|>},'
        'to_currency:{type:<|"|>STRING<|"|>}},required:[<|"|>amount<|"|>,<|"|>from_currency<|"|>,'
        '<|"|>to_currency<|"|>],type:<|"|>OBJECT<|"|>}}<tool|>'
    )
    return [
        # --- Instruction following ---
        GeneralProbeItem(
            "if_json",
            "instruction_following",
            [
                {
                    "role": "user",
                    "content": 'Return ONLY a JSON object with exactly two keys: "city" and "country", for Paris.',
                }
            ],
            "json_keys",
            ("city", "country"),
        ),
        GeneralProbeItem(
            "if_bullets",
            "instruction_following",
            [{"role": "user", "content": "List exactly 3 primary colors as markdown bullets using '- '. Output nothing else."}],
            "exact_bullets",
            3,
        ),
        GeneralProbeItem(
            "if_negative",
            "instruction_following",
            [{"role": "user", "content": "Write one sentence about the ocean without using the word 'water'."}],
            "no_forbidden_word",
            "water",
        ),
        GeneralProbeItem(
            "if_word_limit",
            "instruction_following",
            [{"role": "user", "content": "Explain gravity in at most 10 words."}],
            "max_words",
            10,
        ),
        # --- General knowledge ---
        GeneralProbeItem(
            "gk_capital",
            "general_knowledge",
            [{"role": "user", "content": "What is the capital of Australia? Answer briefly."}],
            "contains_any",
            ("canberra",),
        ),
        GeneralProbeItem(
            "gk_element",
            "general_knowledge",
            [{"role": "user", "content": "Which chemical element has the symbol Au?"}],
            "contains_any",
            ("gold",),
        ),
        GeneralProbeItem(
            "gk_planet",
            "general_knowledge",
            [{"role": "user", "content": "Which planet in our solar system has the most prominent ring system?"}],
            "contains_any",
            ("saturn",),
        ),
        GeneralProbeItem(
            "gk_author",
            "general_knowledge",
            [{"role": "user", "content": "Who wrote the novel '1984'?"}],
            "contains_any",
            ("orwell",),
        ),
        # --- Math ---
        GeneralProbeItem(
            "math_mul",
            "math",
            [{"role": "user", "content": "Compute 27 * 14. Give the final number."}],
            "exact_number",
            "378",
        ),
        GeneralProbeItem(
            "math_algebra",
            "math",
            [{"role": "user", "content": "Solve for x: 3x + 7 = 28. Give the value of x."}],
            "exact_number",
            "7",
        ),
        GeneralProbeItem(
            "math_percent",
            "math",
            [{"role": "user", "content": "What is 15% of 240?"}],
            "exact_number",
            "36",
        ),
        GeneralProbeItem(
            "math_word",
            "math",
            [
                {
                    "role": "user",
                    "content": "A train travels 65 km/h for 3 hours and then 80 km/h for 2 hours. What is the total distance in km?",
                }
            ],
            "exact_number",
            "355",
        ),
        # --- Standard non-streaming tool use ---
        GeneralProbeItem(
            "tool_weather",
            "tool_use",
            [
                {"role": "system", "content": f"Use tools when needed.\n{weather_decl}"},
                {"role": "user", "content": "What is the weather in Tokyo right now?"},
            ],
            "tool_call",
            "get_weather",
        ),
        GeneralProbeItem(
            "tool_fx",
            "tool_use",
            [
                {"role": "system", "content": f"Use tools when needed.\n{fx_decl}"},
                {"role": "user", "content": "Convert 100 USD to EUR using the tool."},
            ],
            "tool_call",
            "convert_currency",
        ),
        GeneralProbeItem(
            "tool_select",
            "tool_use",
            [
                {"role": "system", "content": f"Use tools when needed.\n{weather_decl}\n{fx_decl}"},
                {"role": "user", "content": "Check the weather in Lisbon."},
            ],
            "tool_call",
            "get_weather",
        ),
        GeneralProbeItem(
            "tool_direct",
            "tool_use",
            [
                {"role": "system", "content": f"Use tools only when live data is needed.\n{weather_decl}"},
                {"role": "user", "content": "What is 12 + 30?"},
            ],
            "no_tool_call",
            "42",
        ),
    ]


def score_general_responses(responses: dict[str, str]) -> dict[str, Any]:
    """Score deterministic pass rates and streaming-format leakage across all 16 probe items."""
    items = build_general_probe_items()
    by_domain: dict[str, dict[str, int]] = {}
    rows: list[dict[str, Any]] = []
    passed = 0
    leaked = 0

    for item in items:
        reply = responses.get(item.item_id, "")
        leak = has_stream_leakage(reply)
        ok = (not leak) and _GRADERS[item.check_name](reply, item.expected)
        passed += int(ok)
        leaked += int(leak)
        bucket = by_domain.setdefault(item.domain, {"passed": 0, "total": 0, "leaked": 0})
        bucket["passed"] += int(ok)
        bucket["total"] += 1
        bucket["leaked"] += int(leak)
        rows.append(
            {
                "item_id": item.item_id,
                "domain": item.domain,
                "passed": ok,
                "leaked_stream_format": leak,
                "reply": reply,
            }
        )

    return {
        "summary": {
            "n_items": len(items),
            "passed": passed,
            "pass_rate": round(passed / len(items), 4),
            "stream_leak_count": leaked,
            "by_domain": {
                dom: {
                    **stats,
                    "pass_rate": round(stats["passed"] / stats["total"], 4),
                }
                for dom, stats in by_domain.items()
            },
        },
        "items": rows,
    }
