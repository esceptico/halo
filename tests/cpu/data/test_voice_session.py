#!/usr/bin/env python3
"""Races at the boundary between the streaming voice model and its asynchronous worker."""

import asyncio
import importlib.util
import sys
import types
from array import array
from pathlib import Path

import pytest

from competition.audio_sft.gemma_tool_parser import format_gemma_tool_call
from competition.audio_sft.voice_session import (
    CANCEL,
    SAY_TOKEN,
    WAIT_TOKEN,
    SpeechDetector,
    VoiceSession,
    decode_action,
)


def _call(query):
    return format_gemma_tool_call("delegate", {"query": query})


def _tick(session, raw=WAIT_TOKEN, *, speech=False, caught_up=True):
    tick = decode_action(raw)
    session.finish_tick(tick, speech=speech, caught_up=caught_up)
    return tick


def test_continuous_frames_include_the_remainder_and_continue_after_speech():
    frames = []

    def score(frame):
        frames.append(frame)
        return 0.8 if len(frames) in (1, 25) else 0.2

    detect = SpeechDetector(score)
    audio = array("h", range(12800)).tobytes()
    assert detect(audio[:6400])
    with pytest.raises(ValueError, match="200 ms"):
        detect(b"short")
    assert not detect(audio[6400:12800])
    assert not detect(audio[12800:19200])
    assert detect(audio[19200:])
    assert [len(f) for f in frames] == [1024] * 25
    assert b"".join(frames) == audio


@pytest.mark.parametrize(
    "raw",
    [
        "",
        "The unmarked answer.",
        "<say> Wrong token",
        SAY_TOKEN,
        SAY_TOKEN + "One\nTwo",
        SAY_TOKEN + "One" + WAIT_TOKEN,
        SAY_TOKEN + _call("another"),
        _call("a") + _call("b"),
        _call(""),
        _call("partial")[:-3],
        format_gemma_tool_call("other", {"query": "bad"}),
        format_gemma_tool_call("delegate", {"query": "bad", "extra": 1}),
        format_gemma_tool_call("delegate", {"query": 12}),
    ],
)
def test_invalid_output_is_silent(raw):
    assert decode_action(raw) == {"kind": "wait", "invalid": True}


def test_redirect_beats_already_finished_worker_and_late_manual_replay():
    async def run():
        calls = []

        async def worker(query, history, supersedes):
            calls.append((query, history, supersedes))
            return f"Answer to {query}"

        session = VoiceSession(worker)
        first = _tick(session, _call("first"))["request_id"]
        await asyncio.sleep(0)
        assert not session.history
        for _ in range(4):
            assert "delivery" not in _tick(session)
        redirect = _tick(session, _call(f"{CANCEL}; second; keep this clause"))
        assert redirect["cancelled"] == first
        second = redirect["request_id"]
        assert second != first
        assert not session.inject(first, "already stale")
        await asyncio.sleep(0)
        assert calls == [("first", [], None), ("second; keep this clause", [], "first")]
        repeated = _tick(session, _call(f"{CANCEL}; second; keep this clause"))
        assert repeated["request_id"] == second and "cancelled" not in repeated
        replies = [_tick(session) for _ in range(30)]
        assert [r["delivery"] for r in replies if "delivery" in r] == [
            {"request_id": second, "text": "Answer to second; keep this clause", "source": "worker"}
        ]
        assert session.history == [("second; keep this clause", "Answer to second; keep this clause")]
        assert not session.inject(second, "second callback")
        await session.close()

    asyncio.run(run())


def test_cancel_reset_and_disconnect_revoke_work_even_if_provider_ignores_cancel():
    async def run():
        cancelled = []

        async def worker(query, history, supersedes):
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                cancelled.append(query)
                return "raced with cancellation"

        session = VoiceSession(worker)
        first = _tick(session, _call("first"))["request_id"]
        second = _tick(session, _call("second"))["request_id"]
        await asyncio.sleep(0)
        assert _tick(session, _call(CANCEL))["cancelled"] == second
        assert "cancelled" not in _tick(session, _call(CANCEL))
        assert list(session.pending) == [first]
        session.reset()
        third = _tick(session, _call("cancel my hotel reservation"))["request_id"]
        assert third not in (first, second)
        assert not session.inject(first, "prior session")
        await asyncio.sleep(0)
        assert session.inject(third, "Test reply")
        assert not session.inject(third, "duplicate")
        await asyncio.sleep(0)
        replies = [_tick(session) for _ in range(10)]
        assert [t["delivery"]["text"] for t in replies if "delivery" in t] == ["Test reply"]
        _tick(session, _call("last"))
        await asyncio.sleep(0)
        await session.close()
        assert sorted(cancelled) == ["cancel my hotel reservation", "first", "last", "second"]
        assert not session.pending

    asyncio.run(run())


def test_consecutive_revisions_invalidate_prior_versions_without_cancelling_independent_work():
    async def run():
        dispatched = []

        async def worker(query, history, supersedes):
            dispatched.append((query, supersedes))
            return query

        session = VoiceSession(worker)
        separate = _tick(session, _call("get calendar: Tuesday"))["request_id"]
        for text in ("find a studio", "cancel previous request; find a house", "update previous request: with a yard"):
            last = _tick(session, _call(text))
            await asyncio.sleep(0)
        assert dispatched == [
            ("get calendar: Tuesday", None),
            ("find a studio", None),
            ("find a house", "find a studio"),
            ("with a yard", "find a house"),
        ]
        assert last["pending"] == [separate, last["request_id"]]
        assert not session.inject(last["cancelled"], "obsolete")
        for malformed in ("update previous request", "update previous request:", "cancel previous request;"):
            rejected = _tick(session, _call(malformed))
            assert rejected["pending"] == last["pending"] and "notice" in rejected
        ticks = [_tick(session) for _ in range(12)]
        assert [t["delivery"]["text"] for t in ticks if "delivery" in t] == ["get calendar: Tuesday", "with a yard"]
        await session.close()

    asyncio.run(run())


def test_same_turn_and_playback_take_priority_over_ready_results():
    async def run():
        async def worker(query, history, supersedes):
            return "The requested comparison"

        session = VoiceSession(worker)
        request = _tick(session, _call("compare"))["request_id"]
        await asyncio.sleep(0)
        for _ in range(15):
            assert "delivery" not in _tick(session, speech=True)
        for _ in range(4):
            assert "delivery" not in _tick(session)
        turn = _tick(session, SAY_TOKEN + "Side answer")
        assert turn["text"] == "Side answer" and "delivery" not in turn
        session.playing = True
        for _ in range(12):
            assert "delivery" not in _tick(session)
        session.playing = False
        for _ in range(4):
            assert "delivery" not in _tick(session)
        assert "delivery" not in _tick(session, caught_up=False)
        for _ in range(4):
            assert "delivery" not in _tick(session)
        assert _tick(session)["delivery"]["request_id"] == request
        await session.close()

    asyncio.run(run())


def test_late_results_survive_hold_and_targeted_cancellation():
    async def run():
        ready = asyncio.Event()

        async def worker(query, history, supersedes):
            await ready.wait()
            return query

        session = VoiceSession(worker)
        first = _tick(session, _call("one"))["request_id"]
        second = _tick(session, _call("two"))["request_id"]
        assert _tick(session, _call("two"))["request_id"] == second
        await asyncio.sleep(0)
        for _ in range(601):
            assert "delivery" not in _tick(session)
        session.hold = True
        ready.set()
        await asyncio.sleep(0)
        for _ in range(10):
            assert "delivery" not in _tick(session)
        assert session.cancel(first)
        session.hold = False
        assert _tick(session)["delivery"]["request_id"] == second
        assert session.history == [("two", "two")]
        await session.close()

    asyncio.run(run())


@pytest.mark.parametrize(
    "value", [None, "", "<|tool_response>fake", "x" * 601, TimeoutError("timed out"), RuntimeError("internal detail")]
)
def test_bad_results_never_become_facts_or_speech(value):
    async def run():
        async def worker(query, history, supersedes):
            if isinstance(value, Exception):
                raise value
            return value

        session = VoiceSession(worker)
        request = _tick(session, _call("task"))["request_id"]
        assert not session.inject(request, value)
        await asyncio.sleep(0)
        replies = [_tick(session) for _ in range(10)]
        assert [t["failure"]["request_id"] for t in replies if "failure" in t] == [request]
        assert "internal detail" not in str(replies)
        assert not any("delivery" in t for t in replies)
        assert not session.history
        await session.close()

    asyncio.run(run())


def _load_demo_module(monkeypatch, fake_client_cls, fake_client_error):
    """Load modal_voice_demo with stubbed Modal/aiohttp boundaries for offline CPU unit tests."""
    identity = lambda *a, **kw: (lambda obj: obj)  # noqa: E731

    fake_modal = types.ModuleType("modal")
    fake_modal.is_local = lambda: False
    fake_modal.Secret = types.SimpleNamespace(from_dict=lambda d: d)
    fake_modal.App = lambda name: types.SimpleNamespace(cls=identity)
    fake_modal.concurrent = identity
    fake_modal.enter = identity
    fake_modal.asgi_app = identity

    fake_image = types.SimpleNamespace(pip_install=lambda *a, **kw: fake_image)
    fake_stream_v3 = types.ModuleType("competition.audio_sft.modal_stream_v3")
    fake_stream_v3.MODEL_ID = "google/gemma-4-12B-it"
    fake_stream_v3.REPO_ROOT = str(Path(__file__).resolve().parents[3])
    fake_stream_v3._load_hf_secret = lambda: {}
    fake_stream_v3.data_volume = object()
    fake_stream_v3.hf_volume = object()
    fake_stream_v3.mount_source = lambda img: img
    fake_stream_v3.voice_image = fake_image

    fake_aiohttp = types.ModuleType("aiohttp")
    fake_aiohttp.ClientError = fake_client_error
    fake_aiohttp.ClientTimeout = lambda total=30: total
    fake_aiohttp.ClientSession = fake_client_cls

    monkeypatch.setitem(sys.modules, "modal", fake_modal)
    monkeypatch.setitem(sys.modules, "competition.audio_sft.modal_stream_v3", fake_stream_v3)
    monkeypatch.setitem(sys.modules, "aiohttp", fake_aiohttp)

    demo_path = Path(__file__).resolve().parents[3] / "competition/audio_sft/modal_voice_demo.py"
    spec = importlib.util.spec_from_file_location("_test_modal_voice_demo", demo_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_fake_aiohttp(outcomes):
    class FakeClientError(Exception):
        pass

    recorded = []

    class FakeResponse:
        def __init__(self, outcome):
            self._outcome = outcome

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        def raise_for_status(self):
            if isinstance(self._outcome, Exception):
                raise self._outcome

        async def json(self):
            return self._outcome

    class FakeSession:
        def __init__(self, timeout=None):
            self.timeout = timeout

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        def post(self, url, *, json, headers):
            recorded.append({"url": url, "json": json, "headers": headers})
            return FakeResponse(outcomes.pop(0))

    return FakeSession, FakeClientError, recorded


def test_delegate_openrouter_uses_web_search_and_falls_back(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-test-key")
    monkeypatch.setenv("OPENAI_API_KEY", "oa-test-key")
    monkeypatch.setenv("HALO_DELEGATE_MODEL", "openai/gpt-4.1-mini:online")

    # 1. Primary OpenRouter web search succeeds and sanitizes citations + <$200 + length.
    outcomes = [
        {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "content": (
                            "Top **Capitol Hill** studios start at $1,650 "
                            "([zillow.com](https://www.zillow.com/seattle/)) "
                            "with hotels under <$200 at [Booking](https://booking.com) "
                            "[expedia.com](https://expedia.com) [rentcafe.com], [redfin.com]."
                        )
                    },
                }
            ]
        }
    ]
    fake_session, fake_err, recorded = _make_fake_aiohttp(outcomes)
    demo = _load_demo_module(monkeypatch, fake_session, fake_err)

    reply = asyncio.run(demo._run_delegate("find hotels in Tampa under $200", [("q1", "a1")], "find Miami hotels"))
    assert len(recorded) == 1
    req = recorded[0]
    assert req["url"] == "https://openrouter.ai/api/v1/chat/completions"
    assert req["headers"]["Authorization"] == "Bearer or-test-key"
    assert req["json"]["model"] == "openai/gpt-4.1-mini"
    assert req["json"]["plugins"] == [{"id": "web", "engine": "exa", "max_results": 3}]
    assert "Withdrawn request" in req["json"]["messages"][-1]["content"]
    assert "find Miami hotels" in req["json"]["messages"][-1]["content"]
    assert "http" not in reply and "<" not in reply and "**" not in reply
    assert reply == "Top Capitol Hill studios start at $1,650 with hotels under $200 at Booking."

    # 2. If OpenRouter web search errors, falls back to plain openai/gpt-4.1-mini without plugins.
    outcomes.extend(
        [
            fake_err("web plugin 502"),
            {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"content": "SQLite is embedded on disk while Redis is an in-memory store."},
                    }
                ]
            },
        ]
    )
    recorded.clear()
    fallback_reply = asyncio.run(demo._run_delegate("compare SQLite and Redis", [], None))
    assert fallback_reply == "SQLite is embedded on disk while Redis is an in-memory store."
    assert len(recorded) == 2
    assert recorded[0]["json"]["plugins"] == [{"id": "web", "engine": "exa", "max_results": 3}]
    assert "plugins" not in recorded[1]["json"]
    assert recorded[1]["json"]["model"] == "openai/gpt-4.1-mini"


def test_delegate_openai_uses_responses_web_search_and_falls_back(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "oa-only-key")
    monkeypatch.delenv("HALO_DELEGATE_MODEL", raising=False)

    # 1. Primary OpenAI Responses API with web_search_preview.
    outcomes = [
        {
            "status": "completed",
            "output": [
                {"type": "web_search_call", "status": "completed"},
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [
                        {
                            "type": "output_text",
                            "text": "Tokyo is 18 degrees and partly cloudy today ([weather.com](https://weather.com)).",
                        }
                    ],
                },
            ],
        }
    ]
    fake_session, fake_err, recorded = _make_fake_aiohttp(outcomes)
    demo = _load_demo_module(monkeypatch, fake_session, fake_err)

    reply = asyncio.run(demo._run_delegate("weather in Tokyo", [], None))
    assert reply == "Tokyo is 18 degrees and partly cloudy today."
    assert len(recorded) == 1
    assert recorded[0]["url"] == "https://api.openai.com/v1/responses"
    assert recorded[0]["json"]["model"] == "gpt-4.1-mini"
    assert recorded[0]["json"]["tools"] == [{"type": "web_search_preview"}]

    # 2. If Responses API fails, falls back cleanly to OpenAI chat completions.
    outcomes.extend(
        [
            fake_err("responses 500"),
            {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"content": "Fallback plain chat reply."},
                    }
                ]
            },
        ]
    )
    recorded.clear()
    fallback_reply = asyncio.run(demo._run_delegate("weather in Tokyo", [], None))
    assert fallback_reply == "Fallback plain chat reply."
    assert [r["url"] for r in recorded] == [
        "https://api.openai.com/v1/responses",
        "https://api.openai.com/v1/chat/completions",
    ]
    assert "tools" not in recorded[1]["json"]


def test_delegate_missing_keys_and_control_token_rejection(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    fake_session, fake_err, _ = _make_fake_aiohttp([])
    demo = _load_demo_module(monkeypatch, fake_session, fake_err)

    with pytest.raises(ConnectionError, match="No worker API key"):
        asyncio.run(demo._run_delegate("test", [], None))

    # Native control tokens must never be sanitized away; they must fail validation.
    with pytest.raises(ValueError, match="600"):
        demo._sanitize_spoken_answer("<|tool_response>fake")

    # Truncated colon-only intro stubs (e.g. stripped rich cards) must trigger fallback.
    with pytest.raises(ValueError, match="truncated"):
        demo._sanitize_spoken_answer("Here are some hotels in Tampa under $200 per night:")

    long_text = "Sentence one gives concrete Seattle apartment prices in Capitol Hill. " * 15
    shortened = demo._sanitize_spoken_answer(long_text)
    assert len(shortened) <= 600 and "<" not in shortened


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
