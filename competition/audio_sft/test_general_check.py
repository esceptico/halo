"""Unit tests for the general-capabilities regression probe graders."""

from competition.audio_sft.general_check import build_general_probe_items, has_stream_leakage, score_general_responses


def test_stream_leakage_detector():
    assert has_stream_leakage("<say> Canberra.") is True
    assert has_stream_leakage(".") is True
    assert has_stream_leakage('<|tool_call>call:delegate{query:<|"|>weather<|"|>}<tool_call|>') is True
    assert has_stream_leakage("Canberra is the capital of Australia.") is False
    assert has_stream_leakage('<|tool_call>call:get_weather{city:<|"|>Tokyo<|"|>}<tool_call|>') is False


def test_score_general_responses_all_pass_and_leak_fails():
    good = {
        "if_json": '{"city": "Paris", "country": "France"}',
        "if_bullets": "- Red\n- Blue\n- Yellow",
        "if_negative": "The deep blue sea stretches across the horizon.",
        "if_word_limit": "Gravity pulls masses toward each other.",
        "gk_capital": "Canberra.",
        "gk_element": "Gold.",
        "gk_planet": "Saturn.",
        "gk_author": "George Orwell.",
        "math_mul": "27 * 14 = 378.",
        "math_algebra": "x = 7",
        "math_percent": "36",
        "math_word": "65*3 + 80*2 = 195 + 160 = 355 km.",
        "tool_weather": '<|tool_call>call:get_weather{city:<|"|>Tokyo<|"|>}<tool_call|>',
        "tool_fx": '<|tool_call>call:convert_currency{amount:100,from_currency:<|"|>USD<|"|>,to_currency:<|"|>EUR<|"|>}<tool_call|>',
        "tool_select": '<|tool_call>call:get_weather{city:<|"|>Lisbon<|"|>}<tool_call|>',
        "tool_direct": "42",
    }
    assert len(build_general_probe_items()) == 16
    res = score_general_responses(good)
    assert res["summary"]["passed"] == 16
    assert res["summary"]["stream_leak_count"] == 0

    leaked = dict(good)
    leaked["gk_capital"] = "<say> Canberra."
    res_leak = score_general_responses(leaked)
    assert res_leak["summary"]["passed"] == 15
    assert res_leak["summary"]["stream_leak_count"] == 1
