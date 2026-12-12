"""One socket owns its work. Only the audio loop can publish a result or add it to history."""

import asyncio
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from competition.audio_sft.gemma_tool_parser import CALL_OPEN, format_gemma_tool_call, parse_gemma_native_call
from competition.audio_sft.tick_compiler import SAMPLES_PER_TICK

WAIT_TOKEN = "<unused0>"
SAY_TOKEN = "<unused1>"
CANCEL = "cancel previous request"
UPDATE = "update previous request"
QUIET_TICKS = 5
History = list[tuple[str, str]]
Worker = Callable[[str, History, str | None], Awaitable[str]]


def replacement_query(query: str) -> str | None:
    """Decode a reserved delegate control. None starts independent work, empty means cancel only."""
    if query.strip().casefold() == CANCEL:
        return ""
    if query.strip().casefold() == UPDATE:
        raise ValueError("A replacement request needs a query.")
    for separator in (";", ":"):
        command, found, body = query.partition(separator)
        if found and command.strip().casefold() in (CANCEL, UPDATE):
            if not body.strip():
                raise ValueError("A replacement request needs a query.")
            return body.strip()
    return None


class SpeechDetector:
    """Carry partial 512-sample Silero frames between 200 ms ticks on this connection."""

    def __init__(self, score: Callable[[bytes], float]) -> None:
        self._score = score
        self._tail = b""

    def __call__(self, pcm16: bytes) -> bool:
        if len(pcm16) != 2 * SAMPLES_PER_TICK:
            raise ValueError("Expected 200 ms of 16 kHz mono PCM16.")
        frame_size = 2 * 512
        data = self._tail + pcm16
        end = len(data) - len(data) % frame_size
        self._tail = data[end:]
        # The recurrent model must see every frame even after detecting speech.
        return max(self._score(data[i : i + frame_size]) for i in range(0, end, frame_size)) >= 0.5


class ReplyGate:
    """Count consecutive quiet 200 ms ticks, including while a result is on hold."""

    def __init__(self) -> None:
        self._quiet = 0

    def advance(self, *, speech: bool, occupied: bool) -> bool:
        self._quiet = 0 if speech or occupied else self._quiet + 1
        return self._quiet >= QUIET_TICKS


def decode_action(raw: str) -> dict[str, Any]:
    """Accept one complete action in the trained grammar. Never speak raw decoder output."""
    raw = raw.strip()
    if raw == WAIT_TOKEN:
        return {"kind": "wait"}
    if raw.startswith(SAY_TOKEN):
        text = raw[len(SAY_TOKEN) :].strip()
        if text and "<" not in text and "\n" not in text and "\r" not in text:
            return {"kind": "say", "text": text}
    if raw.startswith(CALL_OPEN):
        try:
            name, args = parse_gemma_native_call(raw)
        except ValueError:
            return {"kind": "wait", "invalid": True}
        query = args.get("query")
        if (
            name == "delegate"
            and len(args) == 1
            and isinstance(query, str)
            and query.strip()
            and format_gemma_tool_call(name, args) == raw
        ):
            return {"kind": "tool", "tool_name": name, "tool_args": args, "display": query}
    return {"kind": "wait", "invalid": True}


def clean_result(value: Any) -> str:
    """A worker returns a short, user-facing sentence, never a native token stream."""
    if not isinstance(value, str) or "<" in value or not value.strip() or len(value) > 600:
        raise ValueError("Expected a plain text result of at most 600 characters")
    return " ".join(value.split())


@dataclass
class Request:
    query: str
    supersedes: str | None = None
    task: asyncio.Task[None] | None = None
    answer: str | None = None
    error: str | None = None
    source: str = "worker"


class VoiceSession:
    """Tasks write only their own mailbox. Retiring the ID also drops an already queued answer."""

    def __init__(self, worker: Worker) -> None:
        self.worker = worker
        self.pending: dict[str, Request] = {}
        self.history: History = []
        self._number = 0
        self._previous = ""
        self.hold = False
        self.playing = False
        self._gate = ReplyGate()
        self._tasks: set[asyncio.Task[None]] = set()

    def cancel(self, request_id: str) -> bool:
        request = self.pending.pop(request_id, None)
        if request is None:
            return False
        if request.task is not None:
            request.task.cancel()
        return True

    def reset(self) -> None:
        for request_id in list(self.pending):
            self.cancel(request_id)
        self.history.clear()
        self._previous = ""
        self.playing = False
        self._gate = ReplyGate()

    async def close(self) -> None:
        self.reset()
        if self._tasks:
            await asyncio.gather(*self._tasks, return_exceptions=True)

    def inject(self, request_id: str, value: Any) -> bool:
        """A manual test reply competes with the worker for the same live ID."""
        request = self.pending.get(request_id)
        if request is None or request.answer is not None or request.error is not None:
            return False
        try:
            request.answer = clean_result(value)
        except ValueError:
            return False
        request.source = "manual"
        if request.task is not None:
            request.task.cancel()
            request.task = None
        return True

    async def _run(self, request: Request, history: History) -> None:
        try:
            answer = clean_result(await self.worker(request.query, history, request.supersedes))
        except (TimeoutError, ConnectionError, ValueError) as exc:
            if request.task is asyncio.current_task():
                request.error = str(exc)
        except Exception:
            logging.getLogger(__name__).exception("A background request failed")
            if request.task is asyncio.current_task():
                request.error = "The worker could not finish this request."
        else:
            if request.task is asyncio.current_task():
                request.answer = answer

    def _dispatch(self, query: str, tick: dict[str, Any]) -> None:
        try:
            replacement = replacement_query(query)
        except ValueError as exc:
            tick["notice"] = str(exc)
            return
        supersedes = None
        if replacement is not None:
            previous = self._previous
            old = self.pending.get(previous)
            if old and replacement == old.query:
                tick["request_id"] = previous
                tick["notice"] = "This request is already pending."
                return
            if old:
                supersedes = old.query
            if self.cancel(previous):
                tick["cancelled"] = previous
            else:
                tick["notice"] = "The previous request is no longer pending."
            if not replacement:
                return
            query = replacement
        for request_id, request in self.pending.items():
            if request.query == query:
                self._previous = request_id
                tick["request_id"] = request_id
                tick["notice"] = "This request is already pending."
                return
        self._number += 1
        request_id = f"r{self._number}"
        self._previous = request_id
        request = Request(query, supersedes)
        self.pending[request_id] = request
        tick["request_id"] = request_id
        request.task = asyncio.create_task(self._run(request, self.history.copy()))
        self._tasks.add(request.task)
        request.task.add_done_callback(self._tasks.discard)

    def finish_tick(self, tick: dict[str, Any], *, speech: bool, caught_up: bool = True) -> None:
        """Resolve the current user turn before considering even a previously completed request."""
        if tick["kind"] == "tool":
            self._dispatch(tick["tool_args"]["query"], tick)
        occupied = self.playing or not caught_up or tick["kind"] != "wait"
        if self._gate.advance(speech=speech, occupied=occupied) and not self.hold:
            for request_id, request in self.pending.items():
                if request.answer is None and request.error is None:
                    continue
                if request.error is not None:
                    tick["failure"] = {"request_id": request_id, "message": request.error}
                else:
                    tick["delivery"] = {
                        "request_id": request_id,
                        "text": request.answer,
                        "source": request.source,
                    }
                    self.history.append((request.query, request.answer))
                    self.history = self.history[-3:]
                del self.pending[request_id]
                self._gate = ReplyGate()
                break
        tick["speech"] = speech
        tick["caught_up"] = caught_up
        tick["pending"] = list(self.pending)
