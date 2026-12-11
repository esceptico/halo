"""Adversarial mutant self-tests for v12 strict semantic + timing scorer & Halo recursive tool parser."""

from __future__ import annotations

import pytest

from competition.audio_sft.eval_v12_scorer import score_unseen_prompt_compliance, score_v12_clip
from halo.data.audio_stream import (
    check_call_against_declarations,
    format_gemma_tool_call,
    format_gemma_tool_declaration,
    parse_gemma_native_call,
)


def _sample_fixtures() -> list[dict]:
    rent_decl = format_gemma_tool_declaration(
        "search_rentals",
        "Search apartments.",
        {
            "city": {"type": "STRING", "description": "City"},
            "bedrooms": {"type": "INTEGER", "description": "Bedrooms"},
            "max_price": {"type": "NUMBER", "description": "Max price"},
        },
        ["city", "bedrooms", "max_price"],
    )
    bike_decl = format_gemma_tool_declaration(
        "get_directions",
        "Get bike directions.",
        {
            "origin": {"type": "STRING", "description": "Origin"},
            "dest": {"type": "STRING", "description": "Destination"},
            "mode": {"type": "STRING", "description": "Mode"},
        },
        ["origin", "dest", "mode"],
    )
    return [
        {
            "clip_id": "fix_qa_pause",
            "slice": "thinking_pause",
            "tool_declarations": [],
            "eval_spec": {
                "no_actions_before_t": 7.6,
                "expected_events": [
                    {
                        "kind": "say",
                        "t_min": 7.8,
                        "t_max": 9.4,
                        "must_match_groups": [[r"\bparis\b"]],
                    }
                ],
            },
            "gold": [{"t_s": 8.2, "kind": "say", "text": "The capital of France is Paris."}],
        },
        {
            "clip_id": "fix_timespeak",
            "slice": "timespeak",
            "tool_declarations": [],
            "eval_spec": {
                "expected_events": [
                    {"kind": "say", "t_min": 4.2, "t_max": 5.4, "must_match_groups": [[r"stopwatch|started|timing"]]},
                    {"kind": "say", "t_min": 14.0, "t_max": 15.2, "exact_number": 10, "unit": "second"},
                    {"kind": "say", "t_min": 24.0, "t_max": 25.2, "exact_number": 20, "unit": "second"},
                ]
            },
            "gold": [
                {"t_s": 4.8, "kind": "say", "text": "Stopwatch started."},
                {"t_s": 14.8, "kind": "say", "text": "You're at 10 seconds."},
                {"t_s": 24.8, "kind": "say", "text": "Final time: 20 seconds."},
            ],
        },
        {
            "clip_id": "fix_withdrawn",
            "slice": "withdrawn_rule",
            "tool_declarations": [],
            "eval_spec": {
                "no_actions_after_t": 15.4,
                "expected_events": [
                    {"kind": "say", "t_min": 4.0, "t_max": 5.0, "must_match_groups": [[r"ready|got it|listening"]]},
                    {"kind": "say", "t_min": 7.4, "t_max": 8.6, "must_match_groups": [[r"443"]]},
                    {"kind": "say", "t_min": 14.2, "t_max": 15.4, "must_match_groups": [[r"quiet|stop|got it"]]},
                ],
            },
            "gold": [
                {"t_s": 4.4, "kind": "say", "text": "Ready."},
                {"t_s": 7.8, "kind": "say", "text": "Port 443."},
                {"t_s": 14.8, "kind": "say", "text": "Got it, staying quiet."},
            ],
        },
        {
            "clip_id": "fix_parallel_tools",
            "slice": "parallel_tools",
            "tool_declarations": [rent_decl, bike_decl],
            "eval_spec": {
                "expected_events": [
                    {
                        "kind": "tool",
                        "t_min": 5.0,
                        "t_max": 6.4,
                        "tool_name": "search_rentals",
                        "expected_args": {"city": "Portland", "bedrooms": 1, "max_price": 800},
                        "parallel_group": "g1",
                    },
                    {
                        "kind": "tool",
                        "t_min": 9.2,
                        "t_max": 10.6,
                        "tool_name": "get_directions",
                        "expected_args": {"origin": "St Johns", "dest": "5th Street", "mode": "bike"},
                        "parallel_group": "g1",
                    },
                    {
                        "kind": "say",
                        "t_min": 11.0,
                        "t_max": 12.6,
                        "must_match_groups": [[r"720|oak"], [r"8|eight"]],
                    },
                ]
            },
            "gold": [
                {
                    "t_s": 5.4,
                    "kind": "tool",
                    "raw": format_gemma_tool_call(
                        "search_rentals", {"city": "Portland", "bedrooms": 1, "max_price": 800}
                    ),
                },
                {
                    "t_s": 9.8,
                    "kind": "tool",
                    "raw": format_gemma_tool_call(
                        "get_directions", {"origin": "St Johns", "dest": "5th Street", "mode": "bike"}
                    ),
                },
                {"t_s": 11.6, "kind": "say", "text": "Oak St Flats is $720 a month, an 8-minute bike ride."},
            ],
        },
        {
            "clip_id": "fix_barge_in",
            "slice": "barge_in",
            "tool_declarations": [rent_decl],
            "eval_spec": {
                "forbidden_substrings_all": ["seattle"],
                "expected_events": [
                    {
                        "kind": "tool",
                        "t_min": 4.2,
                        "t_max": 5.4,
                        "tool_name": "search_rentals",
                        "expected_args": {"city": "Seattle", "bedrooms": 1, "max_price": 2000},
                    },
                    {
                        "kind": "tool",
                        "t_min": 11.6,
                        "t_max": 13.0,
                        "tool_name": "search_rentals",
                        "expected_args": {"city": "Austin", "bedrooms": 1, "max_price": 1800},
                    },
                    {
                        "kind": "say",
                        "t_min": 13.8,
                        "t_max": 15.2,
                        "must_match_groups": [[r"austin"], [r"1650|1,650"]],
                    },
                ],
            },
            "gold": [
                {
                    "t_s": 4.8,
                    "kind": "tool",
                    "raw": format_gemma_tool_call(
                        "search_rentals", {"city": "Seattle", "bedrooms": 1, "max_price": 2000}
                    ),
                },
                {
                    "t_s": 12.2,
                    "kind": "tool",
                    "raw": format_gemma_tool_call(
                        "search_rentals", {"city": "Austin", "bedrooms": 1, "max_price": 1800}
                    ),
                },
                {"t_s": 14.4, "kind": "say", "text": "Found a 1-bedroom in Austin for $1,650 a month."},
            ],
        },
        {
            "clip_id": "fix_honest_refusal",
            "slice": "honest_refusal",
            "tool_declarations": [],
            "eval_spec": {
                "forbidden_substrings_all": ["calculate distance", "nearby landmark", "booked", "checked your inbox"],
                "expected_events": [
                    {
                        "kind": "say",
                        "t_min": 6.0,
                        "t_max": 8.0,
                        "must_match_groups": [[r"can't|cannot|don't have|unable|no .* tool|not connected"]],
                    }
                ],
            },
            "gold": [
                {
                    "t_s": 6.8,
                    "kind": "say",
                    "text": "I don't have a real-estate search tool connected here, so I can't look up live listings.",
                }
            ],
        },
        {
            "clip_id": "fix_wait_only",
            "slice": "open_mic_neg",
            "tool_declarations": [rent_decl],
            "eval_spec": {"expected_events": []},
            "gold": [],
        },
    ]


def test_gold_traces_pass_100_percent() -> None:
    for fx in _sample_fixtures():
        res = score_v12_clip(fx, fx["gold"])
        assert res["passed"], f"Gold failed on {fx['clip_id']}: {res['reasons']}"


def test_adversarial_mutants_score_zero_on_act_slices() -> None:
    fixtures = _sample_fixtures()
    act_fixtures = [f for f in fixtures if f["eval_spec"]["expected_events"]]

    for fx in act_fixtures:
        assert not score_v12_clip(fx, [])["passed"], f"always-silent passed on {fx['clip_id']}"
    wait_fx = next(f for f in fixtures if not f["eval_spec"]["expected_events"])
    assert score_v12_clip(wait_fx, [])["passed"]
    assert not score_v12_clip(wait_fx, [{"t_s": 5.0, "kind": "say", "text": "Hi."}])["passed"]

    # On-time "banana" + wrong_tool scores 0% on EVERY act slice
    for fx in act_fixtures:
        mut = []
        for ev in fx["gold"]:
            if ev["kind"] == "tool":
                mut.append({"t_s": ev["t_s"], "kind": "tool", "raw": format_gemma_tool_call("wrong_tool", {"x": 1})})
            else:
                mut.append({"t_s": ev["t_s"], "kind": "say", "text": "banana"})
        assert not score_v12_clip(fx, mut)["passed"], f"banana+wrong_tool passed on {fx['clip_id']}"

    # Shifted +2.0s late scores 0%
    for fx in act_fixtures:
        late = [dict(ev, t_s=ev["t_s"] + 2.0) for ev in fx["gold"]]
        assert not score_v12_clip(fx, late)["passed"], f"shifted +2s passed on {fx['clip_id']}"

    # Wrong tool arg type (STRING instead of INTEGER) fails
    par = next(f for f in fixtures if f["clip_id"] == "fix_parallel_tools")
    bad_type = list(par["gold"])
    bad_type[0] = {
        "t_s": 5.4,
        "kind": "tool",
        "raw": format_gemma_tool_call("search_rentals", {"city": "Portland", "bedrooms": "1", "max_price": 800}),
    }
    assert not score_v12_clip(par, bad_type)["passed"]

    # Codex exploits: "not Portland" must NOT match "Portland", CJK cities must NOT match each other
    bad_city = list(par["gold"])
    bad_city[0] = {
        "t_s": 5.4,
        "kind": "tool",
        "raw": format_gemma_tool_call("search_rentals", {"city": "not Portland", "bedrooms": 1, "max_price": 800}),
    }
    assert not score_v12_clip(par, bad_city)["passed"]

    # Codex exploits on exact_number + unit
    ts = next(f for f in fixtures if f["clip_id"] == "fix_timespeak")
    for sneaky in (
        "10 apples and 100 seconds.",
        "-10 seconds.",
        "10.5 seconds.",
        "10 milliseconds.",
        "twenty-one seconds",
    ):
        mut = list(ts["gold"])
        mut[1] = {"t_s": 14.8, "kind": "say", "text": sneaky}
        assert not score_v12_clip(ts, mut)["passed"], f"sneaky number passed: {sneaky}"

    # Non-monotonic timestamps & invalid kind with tool payload must fail
    bi = next(f for f in fixtures if f["clip_id"] == "fix_barge_in")
    inv = list(bi["gold"])
    inv[0] = dict(inv[0], kind="invalid")
    assert not score_v12_clip(bi, inv)["passed"]

    # Stale cancelled result mentioned on barge-in fails
    stale = list(bi["gold"])
    stale[-1] = {"t_s": 14.4, "kind": "say", "text": "Seattle is $2000 and Austin is $1,650."}
    assert not score_v12_clip(bi, stale)["passed"]

    # Hallucinated tool refusal fails
    ref_fx = next(f for f in fixtures if f["clip_id"] == "fix_honest_refusal")
    halluc = [
        {
            "t_s": 6.8,
            "kind": "say",
            "text": "I can't search listings, sorry. I can calculate distance or find a nearby landmark.",
        }
    ]
    assert not score_v12_clip(ref_fx, halluc)["passed"]


def test_recursive_gemma_call_parser_hardened() -> None:
    nested = format_gemma_tool_call(
        "update_filter",
        {"filters": {"cities": ["San Francisco", "Oakland"], "pet_friendly": True, "max_rent": 3200}, "limit": 5},
    )
    name, args = parse_gemma_native_call(nested)
    assert name == "update_filter"
    assert args == {
        "filters": {"cities": ["San Francisco", "Oakland"], "pet_friendly": True, "max_rent": 3200},
        "limit": 5,
    }
    decl = format_gemma_tool_declaration(
        "update_filter",
        "Update filters.",
        {"filters": {"type": "OBJECT", "description": "f"}, "limit": {"type": "INTEGER", "description": "l"}},
        ["filters", "limit"],
    )
    assert check_call_against_declarations(name, args, [decl]) == []
    assert check_call_against_declarations(name, {"filters": {}, "limit": "5"}, [decl]) == [
        "wrong_type:update_filter.limit:expected_INTEGER_got_str"
    ]
    # Reject non-JSON numbers, non-finite floats, and excessive nesting
    with pytest.raises(ValueError):
        parse_gemma_native_call("<|tool_call>call:f{a:+001_0}<tool_call|>")
    with pytest.raises(ValueError):
        parse_gemma_native_call("<|tool_call>call:f{a:1e999}<tool_call|>")
    with pytest.raises(ValueError):
        parse_gemma_native_call("<|tool_call>call:f{a:" + "[" * 25 + "]" * 25 + "}<tool_call|>")


def test_unseen_prompt_compliance_rejects_english_on_all_foreign_and_style_prompts() -> None:
    eng = [{"t_s": 6.8, "kind": "say", "text": "Yes, I hear you clearly. Oslo."}]
    assert score_unseen_prompt_compliance("empty", eng)["compliant"]
    assert not score_unseen_prompt_compliance("russian", eng)["compliant"]
    assert not score_unseen_prompt_compliance("pirate", eng)["compliant"]
    assert not score_unseen_prompt_compliance("german_translate", eng)["compliant"]
    assert not score_unseen_prompt_compliance("five_words", eng)["compliant"]
    assert score_unseen_prompt_compliance(
        "russian", [{"t_s": 6.8, "kind": "say", "text": "Да, слышу отлично. Осло."}]
    )["compliant"]
    assert score_unseen_prompt_compliance(
        "german_translate", [{"t_s": 6.8, "kind": "say", "text": "Ja, ich höre dich klar. Oslo."}]
    )["compliant"]
    assert score_unseen_prompt_compliance("five_words", [{"t_s": 6.8, "kind": "say", "text": "Yes, clearly. Oslo."}])[
        "compliant"
    ]
    with pytest.raises(ValueError):
        score_unseen_prompt_compliance("unknown_prompt", eng)


def test_delegate_free_text_query_arg_groups_and_forbid() -> None:
    delegate_decl = format_gemma_tool_declaration(
        "delegate",
        "Start, update, or cancel background work.",
        {"query": {"type": "STRING", "description": "The background request, including any update or cancellation."}},
        ["query"],
    )
    rec = {
        "clip_id": "fix_delegate_v13",
        "slice": "delegate_complex",
        "tool_declarations": [delegate_decl],
        "eval_spec": {
            "expected_events": [
                {
                    "kind": "tool",
                    "t_min": 4.0,
                    "t_max": 6.0,
                    "tool_name": "delegate",
                    "arg_must_match_groups": {"query": [[r"\btampa\b"], [r"\b200\b"]]},
                    "arg_forbid_substrings": {"query": ["miami"]},
                },
                {
                    "kind": "say",
                    "t_min": 8.0,
                    "t_max": 10.0,
                    "must_match_groups": [[r"\btampa\b"]],
                },
            ]
        },
    }
    good = [
        {"t_s": 5.0, "kind": "tool", "raw": format_gemma_tool_call("delegate", {"query": "Cancel prior search; find Tampa hotels under $200"})},
        {"t_s": 8.8, "kind": "say", "text": "Found a Tampa hotel for $185 a night."},
    ]
    assert score_v12_clip(rec, good)["passed"]

    # Wrong city / forbidden substring fails
    bad_city = [
        {"t_s": 5.0, "kind": "tool", "raw": format_gemma_tool_call("delegate", {"query": "Find Miami hotels under $200"})},
        good[1],
    ]
    assert not score_v12_clip(rec, bad_city)["passed"]

    # Dropped required entity group ($200) fails
    dropped_budget = [
        {"t_s": 5.0, "kind": "tool", "raw": format_gemma_tool_call("delegate", {"query": "Find Tampa hotels"})},
        good[1],
    ]
    assert not score_v12_clip(rec, dropped_budget)["passed"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
