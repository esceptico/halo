"""Regression tests for the stdlib Trackio client and log tailer."""

from __future__ import annotations

import io
import json
from urllib.error import URLError

from competition.audio_sft import trackio_live
from competition.audio_sft.trackio_live import LiveTrackioLogger, parse_step, tail_log

_STEP = "  step  85/846 (ep 1) | loss=0.0821 wait=None act=nan gnorm=2.314 lr=1.46e-04 (609.0s)"


def test_parse_step_preserves_scalars_and_omits_missing_values():
    assert parse_step(_STEP) == (85, {"train/loss": 0.0821, "train/grad_norm": 2.314, "train/lr": 1.46e-4})
    assert parse_step(_STEP.replace("gnorm=2.314", "gnorm=broken")) is None
    assert parse_step("=== Epoch 1/3 complete ===") is None


class _Space:
    def __init__(self, *, private=True):
        self.private = private
        self.requests = []
        self.rows = {}
        self.fail_next_write = False
        self.fail_next_ack = False

    def open(self, request, timeout):
        data = json.loads(request.data) if request.data else None
        self.requests.append((request.full_url, request.get_header("Authorization"), data, timeout))
        if data is None:
            return io.BytesIO(
                json.dumps({"private": self.private, "host": "https://owner-hidden-space.hf.space"}).encode()
            )
        if self.fail_next_write:
            self.fail_next_write = False
            raise URLError("temporarily unavailable")
        if self.fail_next_ack:
            self.fail_next_ack = False
            return io.BytesIO(b'{"error":"rejected"}')
        for row in data["kwargs"]["logs"]:
            self.rows.setdefault(row["log_id"], row)
        return io.BytesIO(b'{"data":null}')


def _client(monkeypatch, space, *, batch_size=2):
    monkeypatch.setattr(trackio_live, "build_opener", lambda *_handlers: space)
    return LiveTrackioLogger(
        "Owner/Hidden-Space", "project", "run", {"epochs": 3}, token="test", batch_size=batch_size
    )


def test_batches_and_retries_with_stable_log_ids(monkeypatch, caplog):
    space = _Space()
    client = _client(monkeypatch, space)
    space.fail_next_write = True
    client.log(1, {"train/loss": 1.0, "train/act_loss": float("inf")})
    assert not space.requests
    client.log(2, {"train/loss": 0.5})
    assert client.sent == 0
    assert "retaining pending metrics" in caplog.text
    assert not client.flush()
    assert client.flush(force=True)
    assert client.sent == 2
    assert space.requests[0][:3] == ("https://huggingface.co/api/spaces/Owner/Hidden-Space", "Bearer test", None)
    url, auth, payload, timeout = space.requests[-1]
    assert url == "https://owner-hidden-space.hf.space/api/bulk_log"
    assert auth == "Bearer test"
    assert timeout == 5.0
    assert payload == space.requests[1][2]
    assert payload["args"] == []
    assert payload["kwargs"]["hf_token"] == "test"
    rows = payload["kwargs"]["logs"]
    assert rows[0]["config"] == {"epochs": 3}
    assert rows[0]["metrics"] == {"train/loss": 1.0}
    assert [(row["project"], row["run"], row["step"]) for row in rows] == [
        ("project", "run", 1),
        ("project", "run", 2),
    ]
    restart = _client(monkeypatch, space)
    restart.log(1, {"train/loss": 1.0})
    assert restart.flush()
    assert len(space.rows) == 2


def test_public_space_never_receives_training_metrics(monkeypatch):
    space = _Space(private=False)
    client = _client(monkeypatch, space, batch_size=1)
    client.log(1, {"train/loss": 1.0})
    assert client.sent == 0
    assert len(space.requests) == 1
    assert space.requests[0][2] is None


def test_application_error_is_not_counted_as_sent(monkeypatch):
    space = _Space()
    client = _client(monkeypatch, space, batch_size=1)
    space.fail_next_ack = True
    client.log(1, {"train/loss": 0.1})
    assert client.sent == 0
    assert client.flush(force=True)
    assert client.sent == 1


def test_once_flushes_partial_batch(tmp_path, monkeypatch):
    space = _Space()
    client = _client(monkeypatch, space)
    log = tmp_path / "live.log"
    log.write_text(f"header\n{_STEP}\n{_STEP}\n", encoding="utf-8")
    assert tail_log(log, client, follow=False)
    assert client.sent == 1
    assert client.last_sent["step"] == 85


def test_follow_waits_for_complete_lines_and_only_sends_new_steps(tmp_path, monkeypatch):
    space = _Space()
    client = _client(monkeypatch, space)
    log = tmp_path / "live.log"
    log.write_text(f"{_STEP}\n{_STEP.replace('85/846', '90/846')}", encoding="utf-8")

    def advance(_seconds):
        if client.sent == 1:
            with log.open("a", encoding="utf-8") as handle:
                handle.write("\n")
        else:
            raise KeyboardInterrupt

    monkeypatch.setattr(trackio_live.time, "sleep", advance)
    assert tail_log(log, client, follow=True)
    assert client.sent == 2
    assert [row["step"] for row in space.rows.values()] == [85, 90]
