#!/usr/bin/env python3
"""Races at the boundary between the streaming voice model and its asynchronous worker."""

import asyncio
from array import array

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


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
