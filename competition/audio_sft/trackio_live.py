"""Send live audio SFT metrics to an existing private Trackio Space."""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import re
import time
import uuid
from collections import deque
from http.client import HTTPException
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.request import HTTPRedirectHandler, Request, build_opener

logger = logging.getLogger(__name__)

DEFAULT_PROJECT = "halo-interaction-audio-sft"
METRIC_NAMES = ("train/loss", "train/wait_loss", "train/act_loss", "train/grad_norm", "train/lr")
_STEP_LINE = re.compile(
    r"^\s*step\s+(\d+)/\d+\s+\(ep \d+\)\s*\|\s*"
    r"loss=(\S+) wait=(\S+) act=(\S+) gnorm=(\S+) lr=(\S+)(?:\s|$)"
)


def parse_step(line: str) -> tuple[int, dict[str, float]] | None:
    """Read a complete progress line, omitting absent and non-finite metrics."""
    match = _STEP_LINE.match(line)
    if not match:
        return None
    metrics = {}
    for name, raw in zip(METRIC_NAMES, match.groups()[1:], strict=True):
        if raw == "None":
            continue
        try:
            value = float(raw)
        except ValueError:
            return None
        if math.isfinite(value):
            metrics[name] = value
    return (int(match[1]), metrics) if metrics else None


class _NoRedirects(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class LiveTrackioLogger:
    """Batch scalar metrics with stable per-step IDs so retries don't duplicate points."""

    def __init__(
        self,
        space_id: str,
        project: str,
        run_name: str,
        config: dict[str, Any],
        *,
        token: str,
        batch_size: int = 5,
        timeout: float = 5.0,
    ) -> None:
        if not re.fullmatch(r"[A-Za-z0-9_-]+/[A-Za-z0-9_.-]+", space_id):
            raise ValueError("Trackio Space ID must be a full owner/space name")
        if not token or batch_size < 1 or not run_name or not project:
            raise ValueError("Trackio requires a token, project, run name and positive batch size")
        self.space_id = space_id
        self.project = project
        self.run_name = run_name
        self.config = config
        self.batch_size = batch_size
        self._token = token
        self._timeout = timeout
        self._url = f"https://{space_id.lower().replace('/', '-').replace('_', '-').replace('.', '-')}.hf.space"
        self._opener = build_opener(_NoRedirects())
        self._private = False
        self._pending: deque[dict[str, Any]] = deque()
        self._next_attempt = 0.0
        self.sent = 0
        self.last_sent: dict[str, Any] | None = None

    def log(self, step: int, metrics: dict[str, float | None]) -> None:
        scalars = {key: value for key, value in metrics.items() if value is not None and math.isfinite(value)}
        if not scalars:
            return
        self._pending.append(
            {
                "project": self.project,
                "run": self.run_name,
                "step": step,
                "metrics": scalars,
                "log_id": uuid.uuid5(uuid.NAMESPACE_URL, json.dumps([self.project, self.run_name, step])).hex,
            }
        )
        if len(self._pending) >= self.batch_size:
            self.flush()

    def flush(self, *, force: bool = False) -> bool:
        """Send pending rows; retain unsent rows and back off after a network failure."""
        if not self._pending:
            return True
        if not force and time.monotonic() < self._next_attempt:
            return False
        try:
            if not self._private:
                metadata = self._request(f"https://huggingface.co/api/spaces/{self.space_id}")
                if metadata.get("private") is not True or metadata.get("host") != self._url:
                    logger.warning(
                        "Trackio metrics withheld: could not verify %s is private at its expected host", self.space_id
                    )
                    self._next_attempt = time.monotonic() + 15
                    return False
                self._private = True
            while self._pending:
                batch = [self._pending[i] for i in range(min(len(self._pending), self.batch_size))]
                if not self.sent and self.config:
                    batch[0] = {**batch[0], "config": self.config}
                result = self._request(
                    f"{self._url}/api/bulk_log",
                    {"args": [], "kwargs": {"logs": batch, "hf_token": self._token}},
                )
                if "data" not in result or result.get("error") is not None:
                    raise ValueError("Space did not acknowledge batch")
                for _ in batch:
                    self.last_sent = self._pending.popleft()
                self.sent += len(batch)
        except (OSError, HTTPException, ValueError, TypeError) as exc:
            # Remote error bodies may contain request data; never print them.
            reason = f"HTTP {exc.code}" if isinstance(exc, HTTPError) else type(exc).__name__
            logger.warning("Trackio upload to %s failed (%s); retaining pending metrics", self.space_id, reason)
            self._private = False
            self._next_attempt = time.monotonic() + 15
            return False
        return True

    def _request(self, url: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        request = Request(url, headers={"Content-Type": "application/json"})
        request.add_unredirected_header("Authorization", f"Bearer {self._token}")
        if payload is not None:
            request.data = json.dumps(payload, allow_nan=False).encode()
        with self._opener.open(request, timeout=self._timeout) as response:
            result = json.load(response)
        if not isinstance(result, dict):
            raise ValueError("Expected an object from Trackio")
        return result


def tail_log(path: Path, client: LiveTrackioLogger, *, follow: bool, poll_interval: float = 2) -> bool:
    """Tail complete lines with a byte cursor, including replacements of the log file."""
    identity = None
    offset = 0
    last_step = -1
    try:
        while True:
            with path.open("rb") as log:
                stat = os.fstat(log.fileno())
                current = (stat.st_dev, stat.st_ino)
                if current != identity or stat.st_size < offset:
                    offset = 0
                identity = current
                log.seek(offset)
                while line := log.readline():
                    if not line.endswith(b"\n"):
                        break
                    offset = log.tell()
                    parsed = parse_step(line.decode(errors="replace"))
                    if parsed and parsed[0] > last_step:
                        last_step, metrics = parsed
                        client.log(last_step, metrics)
            ok = client.flush(force=not follow)
            if not follow:
                return ok
            time.sleep(poll_interval)
    except KeyboardInterrupt:
        return client.flush(force=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tail-log", type=Path, required=True)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--space-id", default=os.getenv("TRACKIO_SPACE_ID"))
    parser.add_argument("--project", default=DEFAULT_PROJECT)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--once", action="store_true")
    mode.add_argument("--follow", action="store_true")
    args = parser.parse_args()
    token = os.getenv("HF_WRITE_TOKEN") or os.getenv("HF_TOKEN")
    if not args.space_id or not token:
        parser.error("Set TRACKIO_SPACE_ID (or --space-id) and HF_TOKEN or HF_WRITE_TOKEN")
    client = LiveTrackioLogger(args.space_id, args.project, args.run_name, {}, token=token, batch_size=50)
    try:
        ok = tail_log(args.tail_log, client, follow=args.follow)
    except OSError as exc:
        parser.error(f"Cannot read training log: {exc.strerror}")
    last = client.last_sent or {}
    print(  # noqa: T201
        json.dumps(
            {
                "sent": client.sent,
                "step": last.get("step"),
                "loss": last.get("metrics", {}).get("train/loss"),
            }
        ),
        flush=True,
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
