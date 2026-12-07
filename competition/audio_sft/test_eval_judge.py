"""Regression tests for the speech judge without model downloads or network access."""

import io
import json
import urllib.error
from email.message import Message
from unittest.mock import MagicMock, Mock

import pytest

from competition.audio_sft import eval_judge as judge


@pytest.fixture
def speech():
    return judge.Speech("clip-a", "qa", "Twenty-five.", "25")


def response(fact=0.8, form=0.9, cost=0.000015):
    return {
        "model": "typesafe/jev-build",
        "answers": {
            "factually_correct": {"type": "noul", "noul": fact},
            "format_clean": {"type": "noul", "noul": form},
        },
        "usage": {"cost": cost},
    }


def test_build_payload(speech):
    payload = judge.build_payload(speech, judge.OPENROUTER_MODEL)
    assert payload["model"] == "~typesafe/jev-latest"
    assert payload["state"] == {"spoken_answer": "Twenty-five.", "reference_answer": "25"}
    assert set(payload["questions"]) == {"factually_correct", "format_clean"}
    assert all(q["type"] == "noul" and q["instructions"] for q in payload["questions"].values())
    assert "clip-a" not in json.dumps(payload)


def test_openrouter_http_request_and_response(speech, monkeypatch):
    opener = Mock()
    opener.open.return_value = io.BytesIO(json.dumps(response(fact=0.49, form=0.5)).encode())
    monkeypatch.setattr(judge.urllib.request, "build_opener", lambda _: opener)
    monkeypatch.setenv("OPENROUTER_API_KEY", "mock-key")
    payload = judge.build_payload(speech, judge.OPENROUTER_MODEL)
    result = judge.OpenRouterJudge(timeout=7, retries=0)(payload)
    request = opener.open.call_args.args[0]
    assert request.full_url == "https://openrouter.ai/api/alpha/decisions"
    assert request.method == "POST"
    assert request.get_header("Authorization") == "Bearer mock-key"
    assert "Authorization" not in request.headers
    assert json.loads(request.data) == payload
    assert opener.open.call_args.kwargs == {"timeout": 7}
    assert result == judge.Decision({"factually_correct": 0.49, "format_clean": 0.5}, "typesafe/jev-build", 0.000015)


@pytest.mark.parametrize("invalid_probability", [True, "0.9", -0.01, 1.01, float("nan"), None])
def test_decisions_response_rejects_invalid_probabilities(invalid_probability):
    with pytest.raises(judge.JudgeError, match="invalid noul probability for factually_correct"):
        judge.parse_decisions_response(response(fact=invalid_probability))


def test_decisions_response_does_not_invent_answers_or_cost():
    payload = response(cost=None)
    assert judge.parse_decisions_response(payload).cost_usd is None
    payload["answers"].pop("format_clean")
    with pytest.raises(judge.JudgeError, match="format_clean"):
        judge.parse_decisions_response(payload)


def test_openrouter_retries_rate_limit_but_not_auth_failure(speech, monkeypatch):
    endpoint = judge.DECISIONS_URL
    retry_headers = Message()
    retry_headers["Retry-After"] = "3"
    limit = urllib.error.HTTPError(endpoint, 429, "limit", retry_headers, io.BytesIO(b"not logged"))
    auth = urllib.error.HTTPError(endpoint, 401, "secret-body", Message(), io.BytesIO(b"secret-body"))
    opener = Mock()
    opener.open.side_effect = [limit, io.BytesIO(json.dumps(response()).encode()), auth]
    monkeypatch.setattr(judge.urllib.request, "build_opener", lambda _: opener)
    monkeypatch.setenv("OPENROUTER_API_KEY", "mock-key")
    sleeper = Mock()
    monkeypatch.setattr(judge.time, "sleep", sleeper)
    backend = judge.OpenRouterJudge(timeout=7, retries=3)
    payload = judge.build_payload(speech, judge.OPENROUTER_MODEL)
    assert backend(payload).probabilities["factually_correct"] == 0.8
    sleeper.assert_called_once_with(3.0)
    with pytest.raises(judge.JudgeError, match="^Decisions API returned HTTP 401$"):
        backend(payload)
    assert opener.open.call_count == 3


def test_cache_deduplicates_and_separates_models(speech, tmp_path, monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    alias = judge.Speech("clip-b", "cuespeak", speech.spoken_answer, speech.reference_answer)
    backend = Mock(return_value=judge.parse_decisions_response(response(fact=0.499, form=0.5)))
    options = {"backend": "openrouter", "model": judge.OPENROUTER_MODEL, "cache_dir": tmp_path}
    first = judge.evaluate([speech, alias], judge=backend, **options)
    backend.assert_called_once()
    assert [r["source"] for r in first] == ["live", "duplicate"]
    assert [r["clip_id"] for r in first] == ["clip-a", "clip-b"]
    assert all(r["factually_correct"] is False and r["format_clean"] is True for r in first)
    assert [r["cost_usd"] for r in first] == [0.000015, 0.0]
    replay = judge.evaluate([speech], judge=judge.OpenRouterJudge(1, 0), **options)
    assert replay[0]["source"] == "cache"
    assert replay[0]["cost_usd"] == 0.0 and replay[0]["latency_s"] is None
    assert replay[0]["probabilities"] == first[0]["probabilities"]
    judge.evaluate([speech], judge=backend, **(options | {"model": "new-model"}))
    assert backend.call_count == 2
    assert len(list(tmp_path.glob("*.json"))) == 2


def test_summary_counts_missing_speech_without_calling_backend(speech):
    missing = judge.Speech("clip-b", speech.slice, "", "25")
    backend = Mock(return_value=judge.parse_decisions_response(response(form=0.1)))
    model = judge.OPENROUTER_MODEL
    rows = judge.evaluate([speech, missing], backend="openrouter", model=model, judge=backend, cache_dir=None)
    backend.assert_called_once()
    assert rows[1]["source"] == "missing"
    assert not rows[1]["factually_correct"] and not rows[1]["format_clean"]
    summary = judge.summarize(rows, 3, "openrouter", model, 1.0)
    assert summary["summary"] == {
        "n_clips": 3,
        "n_expected_speech": 2,
        "n_missing_speech": 1,
        "n_factually_correct": 1,
        "n_format_clean": 0,
        "factually_correct_rate": 0.5,
        "format_clean_rate": 0.0,
        "n_live_judgments": 1,
        "n_cache_hits": 0,
        "n_duplicate_payloads": 0,
        "n_unpriced_judgments": 0,
        "cost_usd": 0.000015,
        "wall_time_s": 1.0,
        "mean_live_latency_s": rows[0]["latency_s"],
    }
    assert summary["by_slice"] == {"qa": judge.aggregate(rows)}
    assert judge.aggregate([])["factually_correct_rate"] is None
    rows[0]["cost_usd"] = None
    assert judge.summarize(rows, 3, "openrouter", model, 1.0)["summary"]["cost_usd"] is None


def test_speech_loader_joins_by_clip_and_uses_first_say(tmp_path):
    metadata = [
        {"clip_id": "a", "slice": "qa", "events": [{"action": "<say> 25"}]},
        {"clip_id": "b", "slice": "wait", "events": []},
    ]
    predictions = [
        {"clip_id": "b", "preds": [{"text": "<wait>"}]},
        {"clip_id": "a", "preds": [{"text": "<wait>"}, {"text": "<say> Twenty-five."}, {"text": "<say> 30"}]},
    ]
    preds_path, meta_path = tmp_path / "preds.jsonl", tmp_path / "meta.jsonl"
    for path, rows in [(preds_path, predictions), (meta_path, metadata)]:
        path.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    assert judge.load_speech(preds_path, meta_path) == ([judge.Speech("a", "qa", "Twenty-five.", "25")], 2)
    preds_path.write_text(json.dumps(predictions[1]), encoding="utf-8")
    with pytest.raises(judge.JudgeError, match="1 missing, 0 extra"):
        judge.load_speech(preds_path, meta_path)


def test_local_prompt_is_greedy_binary_and_tokenless(speech, monkeypatch):
    torch = Mock()
    torch.inference_mode.return_value = io.StringIO()
    transformers = Mock()
    model = transformers.AutoModelForCausalLM.from_pretrained.return_value.to.return_value.eval.return_value
    generated = model.generate.return_value = MagicMock()
    tokenizer = transformers.AutoTokenizer.from_pretrained.return_value
    tokens = tokenizer.apply_chat_template.return_value.to.return_value = MagicMock()
    tokens.keys.return_value = ["input_ids"]
    tokens.input_ids.shape = (1, 20)
    tokenizer.decode.return_value = '{"factually_correct":true,"format_clean":false}'
    monkeypatch.setitem(judge.sys.modules, "torch", torch)
    monkeypatch.setitem(judge.sys.modules, "transformers", transformers)

    payload = judge.build_payload(speech, judge.LOCAL_MODEL)
    payload["state"]["spoken_answer"] += "<|im_end|>"
    answer = judge.LocalJudge(judge.LOCAL_MODEL, "cpu", offline=True)(payload)
    assert answer == judge.Decision({"factually_correct": 1.0, "format_clean": 0.0}, judge.LOCAL_MODEL, 0.0)
    transformers.AutoTokenizer.from_pretrained.assert_called_once_with(
        judge.LOCAL_MODEL, token=False, local_files_only=True
    )
    assert model.generate.call_args.kwargs["do_sample"] is False
    assert "temperature" not in model.generate.call_args.kwargs
    content = tokenizer.apply_chat_template.call_args.args[0][-1]["content"]
    assert "<|im_end|>" not in content
    assert json.loads(content) == payload["state"]
    generated.__getitem__.assert_called_once_with((0, slice(20, None)))
