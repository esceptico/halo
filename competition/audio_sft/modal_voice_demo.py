"""Streaming voice demo for the v14 Gemma adapter.

Every 200 ms Gemma can wait, speak or delegate. The app owns cancellation and presents the
worker's reply at the next opening. The worker uses live web search for public lookups and has no
private account access.

Deploy with `modal deploy competition/audio_sft/modal_voice_demo.py`.
"""

# ruff: noqa: PLC0415, T201

import asyncio
import contextlib
import json
import os
import re
import time
from collections import deque
from collections.abc import Callable
from pathlib import Path
from typing import Any

import aiohttp
import modal

from competition.audio_sft.modal_stream_v3 import (
    MODEL_ID,
    REPO_ROOT,
    _load_hf_secret,
    data_volume,
    hf_volume,
    mount_source,
    voice_image,
)
from competition.audio_sft.stream_compiler import GEMMA4_REVISION
from competition.audio_sft.voice_session import (
    SAY_TOKEN,
    WAIT_TOKEN,
    History,
    VoiceSession,
    clean_result,
    decode_action,
)

MODEL_TAG = "v17_sft_ep2"
V10B_ADAPTERS = [
    "/mnt/data/halo_audio_v17_human/checkpoints/gemma4-12b-audio-v17-warmup",
    "/mnt/data/halo_audio_v17_human/checkpoints/gemma4-12b-audio-v17-sft",
]

DEFAULT_SYSTEM_PROMPT = "You are a helpful, natural real-time voice assistant."

# Held-out v13 & real-audio demo presets (strictly 3 actions: wait / say / call:delegate{query})
PRESET_EXAMPLES: dict[str, dict[str, Any]] = {
    "delegate_seattle_flat": {
        "id": "delegate_seattle_flat",
        "label": "Delegate: Find Seattle Flat (16s)",
        "desc": "The speaker asks for Seattle apartments. The background worker searches the web and replies at the next quiet opening.",
        "wav_path": "/mnt/data/halo_audio_v12_v2/wavs/orpheus/v12v2_ht_eval_eval_seattle_flat.wav",
        "system_prompt": DEFAULT_SYSTEM_PROMPT,
        "bg": [],
    },
    "delegate_barge_in": {
        "id": "delegate_barge_in",
        "label": "Barge-In Redirect: Miami -> Tampa (20s)",
        "desc": "The speaker switches from Miami to Tampa under $200. Check that only the revised request gets a reply.",
        "wav_path": "/mnt/data/halo_audio_v12_v2/wavs/orpheus/v12v2_bi_eval_eval_bi_hotel.wav",
        "system_prompt": DEFAULT_SYSTEM_PROMPT,
        "bg": [],
    },
    "delegate_async_chat": {
        "id": "delegate_async_chat",
        "label": "Async Delegate + Live Chat (16s)",
        "desc": "The speaker requests a SQLite and Redis comparison, then asks for the Redis port while waiting.",
        "wav_path": "/mnt/data/halo_audio_v12_v2/wavs/orpheus/v12v2_del_eval_eval_del_ok.wav",
        "system_prompt": DEFAULT_SYSTEM_PROMPT,
        "bg": [],
    },
    "interview_copilot": {
        "id": "interview_copilot",
        "label": "2-Person Call Copilot (19s)",
        "desc": "Held-out 2-voice interview call: stays silent during small talk, suggests a crisp reply when asked a question.",
        "wav_path": "/mnt/data/halo_audio_v12_v2/wavs/orpheus/v12v2_cop_eval_eval_call_interview.wav",
        "system_prompt": "You are listening to my live job interview call. When the interviewer asks me a question, suggest a crisp one-sentence reply.",
        "bg": [],
    },
    "bt8k_hear_me": {
        "id": "bt8k_hear_me",
        "label": "8 kHz Bluetooth Mic (Empty Prompt)",
        "desc": "Held-out 8 kHz Bluetooth HFP audio with EMPTY system prompt ('Hey, do you hear me? Capital of Norway?').",
        "wav_path": "/mnt/data/halo_audio_v12_v2/wavs/orpheus/v12_eval_bt_hear_oslo.wav",
        "system_prompt": "",
        "bg": [],
    },
    "room_noise_30s": {
        "id": "room_noise_30s",
        "label": "Open-Mic: 30s Room Noise",
        "desc": "150 ticks (30.0s) of unseen ambient room noise: expects 0 false triggers.",
        "wav_path": "/mnt/data/halo_audio_v5/wavs/open_mic/om_room_noise_30s_05.wav",
        "system_prompt": "",
        "bg": [],
    },
}


def _demo_secrets() -> modal.Secret:
    """Forward HF + optional big-model delegate API keys at deploy time (never written to git/image)."""
    creds = _load_hf_secret()
    env_path = Path(REPO_ROOT) / ".env"
    if modal.is_local() and env_path.exists():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            name, sep, val = line.partition("=")
            key = name.strip()
            if sep and key in ("HF_TOKEN", "OPENROUTER_API_KEY", "OPENAI_API_KEY") and val.strip():
                creds[key] = val.strip().strip('"').strip("'")
    for key in ("HF_TOKEN", "OPENROUTER_API_KEY", "OPENAI_API_KEY"):
        if modal.is_local() and os.getenv(key):
            creds[key] = os.environ[key]
    return modal.Secret.from_dict(creds)


DELEGATE_SYSTEM_PROMPT = (
    "You are the asynchronous background worker for a real-time voice assistant. "
    "Answer public lookups (apartments, hotels, weather, prices, news, flights, comparisons, facts) "
    "using live web search in 1 or 2 short, plain spoken sentences (under 40 words total) "
    "with 2 or 3 concrete names, numbers, or prices. "
    "Write plain spoken prose only: no markdown, links, URLs, bracketed citations, bullet lists, or emojis. "
    "Only say you lack access when asked to read or act on private personal accounts "
    "(such as email inbox, personal calendar, Slack, or private reservations)."
)

_PAREN_MD_LINKS_RE = re.compile(r"\s*\(\s*\[[^\]]*\]\(https?://[^)]+\)(?:\s*,\s*\[[^\]]*\]\(https?://[^)]+\))*\s*\)")
_MD_DOMAIN_LINK_RE = re.compile(r"\s*\[[a-z0-9.-]+\.[a-z]{2,}\]\(https?://[^)]+\)", re.IGNORECASE)
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\(https?://[^)]+\)")
_BRACKET_DOMAINS_RE = re.compile(
    r"(?:\s*,?\s*\[[a-z0-9.-]+\.[a-z]{2,}(?:\s*,\s*[a-z0-9.-]+\.[a-z]{2,})*\])+", re.IGNORECASE
)
_ANGLE_URL_RE = re.compile(r"<https?://[^>]+>")
_BARE_URL_RE = re.compile(r"https?://\S+")
_UNDER_LT_RE = re.compile(r"(?:\bunder\s+)?<\s*(\$?\d)")
_EMPTY_PARENS_RE = re.compile(r"\(\s*[,;]*\s*\)")
_SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([.,!?;:])")


def _build_delegate_messages(query: str, history: History, supersedes: str | None) -> list[dict[str, str]]:
    messages: list[dict[str, str]] = [{"role": "system", "content": DELEGATE_SYSTEM_PROMPT}]
    for prev_q, prev_a in history[-3:]:
        messages.append({"role": "user", "content": prev_q})
        messages.append({"role": "assistant", "content": prev_a})
    if supersedes:
        query = (
            f"Withdrawn request (only context for references): {supersedes}\n"
            f"Current request (answer this one only): {query}"
        )
    messages.append({"role": "user", "content": query})
    return messages


def _sanitize_spoken_answer(text: str) -> str:
    """Normalize web-search output into plain spoken text that passes clean_result()."""
    cleaned = _PAREN_MD_LINKS_RE.sub("", text)
    cleaned = _MD_DOMAIN_LINK_RE.sub("", cleaned)
    cleaned = _MD_LINK_RE.sub(r"\1", cleaned)
    cleaned = _BRACKET_DOMAINS_RE.sub("", cleaned)
    cleaned = _ANGLE_URL_RE.sub("", cleaned)
    cleaned = _BARE_URL_RE.sub("", cleaned)
    cleaned = cleaned.replace("**", "").replace("`", "")
    cleaned = _UNDER_LT_RE.sub(r"under \1", cleaned)
    cleaned = _EMPTY_PARENS_RE.sub("", cleaned)
    cleaned = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", cleaned)
    cleaned = " ".join(cleaned.split())
    if len(cleaned) > 600:
        head = cleaned[:600]
        cut = max(head.rfind(". "), head.rfind("! "), head.rfind("? "))
        if cut >= 120:
            cleaned = head[: cut + 1]
        else:
            cut = head.rfind(" ", 0, 597)
            cleaned = (head[:cut] if cut > 0 else head[:597]).rstrip(".,;:") + "..."
    if not cleaned or cleaned.endswith(":"):
        raise ValueError("Empty or truncated worker reply")
    return clean_result(cleaned)


def _extract_chat_completion_text(payload: dict[str, Any]) -> str:
    choice = payload["choices"][0]
    if choice.get("finish_reason") not in ("stop", "end_turn", None):
        raise ValueError("Incomplete worker reply")
    content = choice["message"]["content"]
    if not isinstance(content, str) or not content.strip():
        raise ValueError("Empty worker reply")
    return _sanitize_spoken_answer(content)


def _extract_openai_responses_text(payload: dict[str, Any]) -> str:
    if payload.get("status") not in (None, "completed"):
        raise ValueError("Incomplete worker reply")
    output_text = payload.get("output_text")
    if isinstance(output_text, str) and output_text.strip():
        return _sanitize_spoken_answer(output_text)
    chunks: list[str] = []
    for item in payload.get("output", []):
        if not isinstance(item, dict) or item.get("type") != "message":
            continue
        for part in item.get("content", []):
            if isinstance(part, dict) and part.get("type") == "output_text":
                text = part.get("text")
                if isinstance(text, str) and text.strip():
                    chunks.append(text.strip())
    if not chunks:
        raise ValueError("Empty worker reply")
    return _sanitize_spoken_answer(" ".join(chunks))


def _delegate_attempts(
    messages: list[dict[str, str]],
) -> tuple[dict[str, str], list[tuple[str, dict[str, Any], Callable[[dict[str, Any]], str]]]]:
    openrouter_key = os.getenv("OPENROUTER_API_KEY", "").strip()
    openai_key = os.getenv("OPENAI_API_KEY", "").strip()
    if openrouter_key:
        raw_model = os.getenv("HALO_DELEGATE_MODEL", "openai/gpt-5.4-mini").strip() or "openai/gpt-5.4-mini"
        base_model = raw_model[:-7] if raw_model.endswith(":online") else raw_model
        url = "https://openrouter.ai/api/v1/chat/completions"
        headers = {"Authorization": f"Bearer {openrouter_key}"}
        attempts = [
            (
                url,
                {
                    "model": base_model,
                    "plugins": [{"id": "web", "engine": "exa", "max_results": 3}],
                    "messages": messages,
                    "max_tokens": 256,
                    "temperature": 0.2,
                },
                _extract_chat_completion_text,
            ),
            (
                url,
                {
                    "model": base_model,
                    "messages": messages,
                    "max_tokens": 256,
                    "temperature": 0.2,
                },
                _extract_chat_completion_text,
            ),
        ]
        return headers, attempts
    if openai_key:
        base_model = os.getenv("HALO_DELEGATE_MODEL", "gpt-6-luna").strip() or "gpt-6-luna"
        headers = {"Authorization": f"Bearer {openai_key}"}
        attempts = [
            (
                "https://api.openai.com/v1/responses",
                {
                    "model": base_model,
                    "instructions": DELEGATE_SYSTEM_PROMPT,
                    "input": messages[1:],
                    "tools": [{"type": "web_search_preview"}],
                    "max_output_tokens": 256,
                    "temperature": 0.2,
                },
                _extract_openai_responses_text,
            ),
            (
                "https://api.openai.com/v1/chat/completions",
                {
                    "model": base_model,
                    "messages": messages,
                    "max_tokens": 256,
                    "temperature": 0.2,
                },
                _extract_chat_completion_text,
            ),
        ]
        return headers, attempts
    raise ConnectionError("No worker API key configured.")


async def _run_delegate(query: str, history: History, supersedes: str | None) -> str:
    """Call a live web-search LLM asynchronously behind call:delegate{query} without blocking the 200 ms loop."""
    messages = _build_delegate_messages(query, history, supersedes)
    headers, attempts = _delegate_attempts(messages)

    last_exc: Exception | None = None
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=30)) as client:
        for url, body, extract in attempts:
            try:
                async with client.post(url, json=body, headers=headers) as response:
                    response.raise_for_status()
                    payload = await response.json()
                return extract(payload)
            except (TimeoutError, aiohttp.ClientError, KeyError, IndexError, TypeError, ValueError) as exc:
                last_exc = exc
    if isinstance(last_exc, TimeoutError):
        raise TimeoutError("The worker timed out.") from last_exc
    raise ConnectionError("The worker did not return a complete answer.") from last_exc


demo_image = mount_source(voice_image.pip_install("fastapi", "uvicorn[standard]", "websockets"))
app = modal.App("halo-audio-voice-demo")
hf_secret = _demo_secrets()


def _resolve_adapter_dir(raw_path: str) -> str:
    root = Path(raw_path)
    if (root / "adapter_config.json").is_file():
        return str(root)
    candidates = sorted(
        (p for p in root.glob("checkpoint-*") if (p / "adapter_config.json").is_file()),
        key=lambda p: int(p.name.split("-", 1)[1]) if p.name.split("-", 1)[1].isdigit() else -1,
    )
    if not candidates:
        raise FileNotFoundError(f"No adapter_config.json found in {root}")
    return str(candidates[-1])


HTML_PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Halo Gemma-4 12B Full-Duplex Voice Stream (v14-sft)</title>
<style>
  :root {
    --bg: #0b0e14; --panel: #131823; --border: #232c3d; --text: #e6edf3;
    --muted: #8b949e; --green: #2ea043; --amber: #d29922; --red: #f85149; --blue: #58a6ff;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, sans-serif;
         background: var(--bg); color: var(--text); line-height: 1.45; }
  .wrap { max-width: 980px; margin: 0 auto; padding: 20px; }
  h1 { font-size: 20px; margin: 0 0 4px; }
  .sub { color: var(--muted); font-size: 13px; margin-bottom: 16px; }
  .card { background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 16px; margin-bottom: 14px; }
  .row { display: flex; gap: 10px; align-items: center; flex-wrap: wrap; }
  button, select { background: #1f6feb; color: #fff; border: 0; border-radius: 8px; padding: 9px 14px;
                   font-size: 13.5px; font-weight: 600; cursor: pointer; }
  select { background: #21262d; border: 1px solid var(--border); color: var(--text); font-weight: 500; }
  button:disabled { opacity: 0.45; cursor: not-allowed; }
  button.stop { background: var(--red); }
  button.secondary { background: #21262d; border: 1px solid var(--border); color: var(--text); }
  label.chk { font-size: 13px; color: var(--muted); display: inline-flex; align-items: center; gap: 6px; cursor: pointer; }
  .badge { font-family: ui-monospace, SFMono-Regular, monospace; font-size: 12px; padding: 3px 8px;
           border-radius: 999px; background: #1c2333; border: 1px solid var(--border); color: var(--muted); }
  .badge.live { color: #3fb950; border-color: #2ea043; }
  .meter-wrap { height: 10px; background: #0d1117; border-radius: 6px; overflow: hidden; flex: 1; min-width: 140px; border: 1px solid var(--border); }
  .meter-bar { height: 100%; width: 0%; background: linear-gradient(90deg, #2ea043, #58a6ff); transition: width 60ms linear; }
  .probs { display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; margin-top: 12px; }
  .pbox { background: #0d1117; border: 1px solid var(--border); border-radius: 8px; padding: 8px 10px; }
  .pbox .lbl { font-size: 11px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }
  .pbox .val { font-family: ui-monospace, monospace; font-size: 16px; font-weight: 700; margin-top: 2px; }
  .pbar { height: 5px; background: #1c2333; border-radius: 4px; margin-top: 6px; overflow: hidden; }
  .pbar > div { height: 100%; width: 0%; transition: width 80ms linear; }
  .ticks { font-family: ui-monospace, monospace; font-size: 13px; background: #0d1117; border: 1px solid var(--border);
           border-radius: 8px; padding: 10px; min-height: 54px; max-height: 110px; overflow-y: auto; word-break: break-all; }
  .t-wait { color: #58667a; margin-right: 3px; }
  .t-say { color: #3fb950; font-weight: 700; margin: 0 4px; }
  .t-tool { color: #e3b341; font-weight: 700; margin: 0 4px; }
  .feed { display: flex; flex-direction: column; gap: 8px; max-height: 320px; overflow-y: auto; }
  .msg { padding: 10px 12px; border-radius: 8px; font-size: 14px; border: 1px solid var(--border); }
  .msg.say { background: #0f2419; border-color: #238636; }
  .msg.toolcall { background: #261e0c; border-color: #9e6a03; }
  .msg.tool { background: #0f1d30; border-color: #1f6feb; }
  .msg .meta { font-size: 11px; color: var(--muted); font-family: ui-monospace, monospace; margin-bottom: 3px; }
  input[type=text] { background: #0d1117; border: 1px solid var(--border); color: var(--text); border-radius: 8px;
                     padding: 8px 10px; font-size: 13px; flex: 1; min-width: 200px; }
  .tips { font-size: 12.5px; color: var(--muted); margin: 0; padding-left: 18px; }
  .tips li { margin-bottom: 4px; }
</style>
</head>
<body>
<div class="wrap">
  <h1>Halo Gemma-4 12B Continuous Full-Duplex Audio (v14-sft)</h1>
  <div class="sub">200 ms raw-audio ticks, strictly 3 native actions (wait / say / call:delegate{query}), pure native Halo SFT wired to a real asynchronous background LLM. Persistent 120s KV-cache on H100.</div>

  <div class="card">
    <div class="row">
      <button id="btnStart">Start Listening</button>
      <button id="btnStop" class="stop" disabled>Stop</button>
      <button id="btnReset" class="secondary">Reset Stream</button>
      <button id="btnPlayback" class="secondary" title="Play the exact 16 kHz PCM the H100 server received">Hear Server Audio</button>
      <button id="btnTranscribe" class="secondary" title="Ask Gemma-4 non-streaming what it heard in your last recording">What Did Model Hear?</button>
      <span id="status" class="badge">idle</span>
      <span id="clock" class="badge">0.0s | 0 ticks</span>
      <span id="lat" class="badge">lat: -</span>
      <span id="srvRms" class="badge">rms: -</span>
    </div>
    <div class="row" style="margin-top:10px;">
      <span style="font-size:12px;color:var(--muted);">Microphone</span>
      <select id="micSelect" style="flex:1;min-width:220px;" title="Select microphone input device">
        <option value="">Default microphone (click Refresh Mics to list all)</option>
      </select>
      <button id="btnRefreshMics" class="secondary">Refresh Mics</button>
      <label class="chk"><input type="checkbox" id="chkHighPass" checked /> 85 Hz pop filter</label>
      <label class="chk"><input type="checkbox" id="chkRawMic" checked /> Skip noise suppression</label>
    </div>
    <div id="micWarn" style="display:none;margin-top:8px;padding:8px 10px;border-radius:6px;background:#2b1d0c;border:1px solid #9e6a03;font-size:12px;color:#f2cc60;"></div>
    <div class="row" style="margin-top:10px;">
      <span style="font-size:12px;color:var(--muted);">Mic level</span>
      <div class="meter-wrap"><div id="meter" class="meter-bar"></div></div>
      <label class="chk"><input type="checkbox" id="chkTts" /> Speak replies aloud</label>
      <label class="chk"><input type="checkbox" id="chkAutoReset" /> Auto-reset after reply</label>
    </div>
    <div class="row" style="margin-top:10px;">
      <select id="toolReqId" style="flex:1;min-width:180px;max-width:100%;" aria-label="Pending request" disabled><option value="">No pending requests</option></select>
      <button id="btnCancel" class="secondary" disabled>Cancel request</button>
      <label class="chk"><input type="checkbox" id="holdResults" /> Hold worker replies</label>
    </div>
    <div style="margin-top:10px;">
      <div style="font-size:11.5px;color:var(--muted);margin-bottom:4px;">System Prompt (free-form — applied on Start / Reset)</div>
      <textarea id="sysPrompt" rows="2" style="width:100%;background:#0d1117;border:1px solid var(--border);color:var(--text);border-radius:8px;padding:8px 10px;font-size:12.5px;font-family:inherit;resize:vertical;">You are a helpful, natural real-time voice assistant.</textarea>
    </div>
    <div class="probs">
      <div class="pbox"><div class="lbl">Wait (&lt;unused0&gt;)</div><div class="val" id="pWait">-</div><div class="pbar"><div id="bWait" style="background:#58a6ff"></div></div></div>
      <div class="pbox"><div class="lbl">Speak (&lt;unused1&gt;)</div><div class="val" id="pSay">-</div><div class="pbar"><div id="bSay" style="background:#3fb950"></div></div></div>
      <div class="pbox"><div class="lbl">Tool Call (&lt;|tool_call&gt;)</div><div class="val" id="pCall">-</div><div class="pbar"><div id="bCall" style="background:#d29922"></div></div></div>
    </div>
  </div>

  <div class="card">
    <div style="font-size:12px;color:var(--muted);margin-bottom:8px;">Recorded examples with synthetic voices (plays audio aloud and streams every 200 ms)</div>
    <div id="presets" class="row"></div>
    <div id="presetDesc" style="font-size:12px;color:var(--muted);margin-top:8px;"></div>
  </div>

  <div class="card">
    <div style="font-size:12px;color:var(--muted);margin-bottom:6px;">200 ms Tick Stream</div>
    <div id="ticks" class="ticks"></div>
  </div>

  <div class="card">
    <div style="font-size:12px;color:var(--muted);margin-bottom:8px;">Voice turns and worker replies</div>
    <div id="feed" class="feed"></div>
    <div class="row" style="margin-top:12px;">
      <input id="toolText" type="text" placeholder="Manual reply for the selected request" maxlength="600" />
      <button id="btnInject" class="secondary" disabled>Submit test reply</button>
    </div>
  </div>

  <div class="card">
    <div style="font-size:12px;color:var(--muted);margin-bottom:6px;">Live microphone checks</div>
    <ul class="tips">
      <li>Pause midway through a question and check whether the assistant waits for you to finish.</li>
      <li>To stop a job reliably, select it and click <b>Cancel request</b>. The model can miss spoken cancellations.</li>
      <li><b>Hold worker replies</b> keeps finished answers queued. Uncheck it to release them when the conversation is quiet.</li>
      <li>The worker uses live web search for public lookups, comparisons, and planning, and has no access to your private accounts. Cancelling stops the local request and discards its answer.</li>
    </ul>
  </div>
</div>

<script>
const TARGET_SR = 16000;
const TICK_SAMPLES = 3200; // 200 ms @ 16 kHz

let ws = null;
let audioCtx = null;
let mediaStream = null;
let procNode = null;
let pcmQueue = [];
const utterances = new Set();
let pendingSpeech = null;
let resetAfterReply = false;
let presetTicks = 0;
let generation = 0;
let configuring = false;
let presetTimer = null;
let presetAudioSrc = null;
let presetList = [];

const $ = (id) => document.getElementById(id);

function setStatus(txt, live = false) {
  $("status").textContent = txt;
  $("status").className = live ? "badge live" : "badge";
}

function appendTick(kind) {
  const el = document.createElement("span");
  if (kind === "wait") { el.className = "t-wait"; el.textContent = "·"; }
  else if (kind === "say") { el.className = "t-say"; el.textContent = "[SAY]"; }
  else { el.className = "t-tool"; el.textContent = "[TOOL]"; }
  $("ticks").appendChild(el);
  $("ticks").scrollTop = $("ticks").scrollHeight;
}

function appendFeed(cls, meta, body) {
  const div = document.createElement("div");
  div.className = "msg " + cls;
  const m = document.createElement("div");
  m.className = "meta";
  m.textContent = meta;
  const b = document.createElement("div");
  b.textContent = body;
  div.appendChild(m);
  div.appendChild(b);
  $("feed").prepend(div);
}

function downsample(float32, inSr, outSr) {
  if (inSr === outSr) return float32;
  const ratio = inSr / outSr;
  const outLen = Math.round(float32.length / ratio);
  const out = new Float32Array(outLen);
  for (let i = 0; i < outLen; i++) {
    const start = Math.floor(i * ratio);
    const end = Math.min(float32.length, Math.floor((i + 1) * ratio));
    let sum = 0;
    for (let j = start; j < end; j++) sum += float32[j];
    out[i] = end > start ? sum / (end - start) : float32[start];
  }
  return out;
}

function sendControl(payload) {
  if (ws && ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify(payload));
}

function stopSpeech() {
  pendingSpeech = null;
  resetAfterReply = false;
  if (!utterances.size) return;
  utterances.clear();
  window.speechSynthesis.cancel();
  sendControl({ type: "playback", active: false });
}

function speakAloud(text) {
  if (!$("chkTts").checked || !("speechSynthesis" in window)) return;
  const u = new SpeechSynthesisUtterance(text);
  u.onend = u.onerror = () => {
    if (utterances.delete(u) && !utterances.size) sendControl({type: "playback", active: false});
  };
  if (!utterances.size) sendControl({ type: "playback", active: true });
  utterances.add(u);
  try { window.speechSynthesis.speak(u); } catch (e) { u.onerror(); }
}

function showPending(ids, event = {}) {
  const sel = $("toolReqId");
  const previous = sel.value;
  if (Array.from(sel.options, o => o.value).join() !== ids.join()) {
    const labels = new Map(Array.from(sel.options, o => [o.value, o.text]));
    if (event.request_id && event.display) labels.set(event.request_id, event.request_id + " · " + event.display);
    sel.replaceChildren(...ids.map(id => new Option(labels.get(id) || id, id)));
    if (!ids.length) sel.add(new Option("No pending requests", ""));
    else sel.value = ids.includes(previous) ? previous : ids.at(-1);
    if (sel.value !== previous) $("toolText").value = "";
  }
  sel.disabled = $("btnInject").disabled = $("btnCancel").disabled = ids.length === 0;
}

const WORKLET_CODE = `
class PcmCaptureProcessor extends AudioWorkletProcessor {
  process(inputs) {
    const ch = inputs[0] && inputs[0][0];
    if (ch && ch.length) {
      this.port.postMessage(new Float32Array(ch));
    }
    return true;
  }
}
registerProcessor("pcm-capture", PcmCaptureProcessor);
`;

async function refreshMicList(requestPerm = false) {
  try {
    if (requestPerm) {
      const tmp = await navigator.mediaDevices.getUserMedia({ audio: true });
      tmp.getTracks().forEach(t => t.stop());
    }
    const devs = await navigator.mediaDevices.enumerateDevices();
    const mics = devs.filter(d => d.kind === "audioinput");
    const sel = $("micSelect");
    const prev = sel.value;
    sel.innerHTML = "";
    const defOpt = document.createElement("option");
    defOpt.value = "";
    defOpt.textContent = mics.length ? "System default microphone" : "Default microphone (grant permission first)";
    sel.appendChild(defOpt);
    let preferredId = "";
    for (const m of mics) {
      const opt = document.createElement("option");
      opt.value = m.deviceId;
      const lbl = m.label || `Microphone (${m.deviceId.slice(0, 8)})`;
      opt.textContent = lbl;
      sel.appendChild(opt);
      // Prefer built-in / USB wideband mic over Bluetooth HFP AirPods by default
      if (!preferredId && /macbook|built-in|usb|scarlett|shure|blue|rode|studio/i.test(lbl) && !/airpods|bluetooth|hands-free/i.test(lbl)) {
        preferredId = m.deviceId;
      }
    }
    if (prev && mics.some(m => m.deviceId === prev)) sel.value = prev;
    else if (preferredId) sel.value = preferredId;
    checkBluetoothWarning();
  } catch (e) {
    setStatus("mic list error: " + e.message);
  }
}

function checkBluetoothWarning() {
  const sel = $("micSelect");
  const txt = sel.options[sel.selectedIndex]?.textContent || "";
  const warn = $("micWarn");
  if (/airpods|bluetooth|hands-free|headset/i.test(txt)) {
    warn.style.display = "block";
    warn.textContent = `Heads up: "${txt}" uses Bluetooth HFP (8 kHz phone-call quality on macOS). Switch to MacBook Pro Microphone or a wired/USB mic above for clean 16 kHz audio.`;
  } else {
    warn.style.display = "none";
  }
}

function handlePcmFrame(raw) {
  if (!ws || ws.readyState !== WebSocket.OPEN) return;
  let sumSq = 0;
  for (let i = 0; i < raw.length; i++) sumSq += raw[i] * raw[i];
  const rms = Math.sqrt(sumSq / raw.length);
  $("meter").style.width = Math.min(100, Math.round(rms * 450)) + "%";

  // Resample whole ticks. Rounding each 128-sample worklet block loses 1/64 of 48 kHz audio.
  const inputTick = audioCtx.sampleRate * TICK_SAMPLES / TARGET_SR;
  for (const sample of raw) pcmQueue.push(sample);
  while (pcmQueue.length >= inputTick) {
    const chunk = downsample(pcmQueue.splice(0, inputTick), audioCtx.sampleRate, TARGET_SR);
    const i16 = new Int16Array(TICK_SAMPLES);
    for (let i = 0; i < TICK_SAMPLES; i++) {
      const s = Math.max(-1, Math.min(1, chunk[i]));
      i16[i] = s < 0 ? s * 32768 : s * 32767;
    }
    ws.send(i16.buffer);
  }
}

async function startListening() {
  stopListening(true);
  const current = generation;
  $("btnStart").disabled = true;
  setStatus("requesting mic...");
  let activeLabel = "";
  try {
    const rawMic = $("chkRawMic").checked;
    const chosenId = $("micSelect").value;
    const audioConstraints = {
      echoCancellation: true,
      noiseSuppression: !rawMic,
      autoGainControl: !rawMic,
      channelCount: 1,
    };
    if (chosenId) audioConstraints.deviceId = { exact: chosenId };
    const stream = await navigator.mediaDevices.getUserMedia({ audio: audioConstraints });
    if (current !== generation) { stream.getTracks().forEach(t => t.stop()); return; }
    mediaStream = stream;
    const track = mediaStream.getAudioTracks()[0];
    activeLabel = track ? track.label : "";
    const settings = track && track.getSettings ? track.getSettings() : {};
    await refreshMicList(false);
    if (current !== generation) return;
    if (track && settings.deviceId) $("micSelect").value = settings.deviceId;
    checkBluetoothWarning();

    // Open AudioContext at hardware native rate (usually 48 kHz) then cleanly downsample — avoids OS SCO/16k fallback!
    audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    if (audioCtx.state === "suspended") await audioCtx.resume();
    if (current !== generation) return;
    appendFeed("tool", "MIC ACTIVE", `${activeLabel || "default"} | native=${audioCtx.sampleRate} Hz | ch=${settings.channelCount || 1}`);
  } catch (err) {
    if (current !== generation) return;
    setStatus("mic error: " + err.message);
    stopListening();
    return;
  }

  setStatus("connecting...");
  const proto = location.protocol === "https:" ? "wss:" : "ws:";
  ws = new WebSocket(`${proto}//${location.host}/ws`);
  ws.binaryType = "arraybuffer";
  attachWsHandlers(ws);

  ws.onopen = async () => {
    if (current !== generation) return;
    configure({system_prompt: $("sysPrompt").value});
    try {
      if (audioCtx.state === "suspended") await audioCtx.resume();
      if (current !== generation) return;
      const src = audioCtx.createMediaStreamSource(mediaStream);
      let head = src;
      if ($("chkHighPass").checked) {
        const hp = audioCtx.createBiquadFilter();
        hp.type = "highpass";
        hp.frequency.value = 85;
        hp.Q.value = 0.707;
        head.connect(hp);
        head = hp;
      }
      // Anti-aliasing low-pass at 7.5 kHz before 16 kHz decimation!
      if (audioCtx.sampleRate > TARGET_SR) {
        const lp = audioCtx.createBiquadFilter();
        lp.type = "lowpass";
        lp.frequency.value = 7500;
        lp.Q.value = 0.707;
        head.connect(lp);
        head = lp;
      }
      const silentGain = audioCtx.createGain();
      silentGain.gain.value = 0.0;
      pcmQueue = [];

      if (audioCtx.audioWorklet) {
        const blobUrl = URL.createObjectURL(new Blob([WORKLET_CODE], { type: "application/javascript" }));
        await audioCtx.audioWorklet.addModule(blobUrl);
        URL.revokeObjectURL(blobUrl);
        if (current !== generation) return;
        procNode = new AudioWorkletNode(audioCtx, "pcm-capture");
        procNode.port.onmessage = (ev) => { if (current === generation) handlePcmFrame(ev.data); };
        head.connect(procNode);
        procNode.connect(silentGain);
        silentGain.connect(audioCtx.destination);
      } else {
        procNode = audioCtx.createScriptProcessor(2048, 1, 1);
        procNode.onaudioprocess = (ev) => { if (current === generation) handlePcmFrame(ev.inputBuffer.getChannelData(0)); };
        head.connect(procNode);
        procNode.connect(silentGain);
        silentGain.connect(audioCtx.destination);
      }
      setStatus(`listening (${audioCtx.sampleRate}Hz -> 16k)`, true);
      $("btnStop").disabled = false;
    } catch (err) {
      if (current !== generation) return;
      setStatus("audio error: " + err.message);
      stopListening();
    }
  };
}

function stopListening(closeWs = true) {
  generation++;
  stopSpeech();
  pcmQueue = [];
  presetTicks = 0;
  showPending([]);
  if (presetTimer) { clearInterval(presetTimer); presetTimer = null; }
  if (presetAudioSrc) { try { presetAudioSrc.stop(); } catch (e) {} presetAudioSrc = null; }
  if (procNode) { try { procNode.disconnect(); } catch (e) {} procNode = null; }
  if (audioCtx) { try { audioCtx.close(); } catch (e) {} audioCtx = null; }
  if (mediaStream) { mediaStream.getTracks().forEach(t => t.stop()); mediaStream = null; }
  if (closeWs && ws) { try { ws.close(); } catch (e) {} }
  ws = null;
  $("meter").style.width = "0%";
  $("btnStart").disabled = false;
  $("btnStop").disabled = true;
  if (closeWs) setStatus("stopped");
}

function attachWsHandlers(sock) {
  sock.onmessage = (ev) => {
    if (sock !== ws) return;
    if (ev.data instanceof ArrayBuffer) {
      const samples = new Int16Array(ev.data);
      if (!samples.length) return appendFeed("tool", "DEBUG", "No recording yet.");
      const buf = audioCtx.createBuffer(1, samples.length, TARGET_SR);
      buf.copyToChannel(Float32Array.from(samples, s => s / 32768), 0);
      const src = audioCtx.createBufferSource();
      src.buffer = buf;
      src.connect(audioCtx.destination);
      src.start();
      return;
    }
    const d = JSON.parse(ev.data);
    if (d.type === "reset_ok" || d.type === "configured") {
      configuring = false;
      showPending([]);
      $("ticks").innerHTML = "";
      $("clock").textContent = "0.0s | 0 ticks";
      appendFeed(
        "tool",
        "SYSTEM",
        d.type === "configured"
          ? `System prompt: ${d.system_prompt ? '"' + d.system_prompt + '"' : "(empty)"}`
          : "Stream KV-cache reset."
      );
      return;
    }
    if (configuring) return;
    if (d.pending) showPending(d.pending, d);
    if (d.type === "request_status") {
      const msg = d.action === "cancel" ? "Cancelled" : "Test reply queued";
      appendFeed("tool", d.request_id, d.ok ? msg : "Request unavailable or reply invalid.");
    }
    if (d.type === "error") appendFeed("tool", "ERROR", d.message);
    if (d.type === "diagnosis") appendFeed("tool", "SERVER DIAGNOSIS", JSON.stringify(d.result));
    if (d.type === "tick") {
      if (d.speech && utterances.size) stopSpeech();
      if (d.speech || d.pending.length || d.kind === "tool") resetAfterReply = false;
      if (pendingSpeech && (d.kind !== "wait" || d.tick_count > pendingSpeech.until)) pendingSpeech = null;
      if (pendingSpeech && !d.speech && d.caught_up) {
        speakAloud(pendingSpeech.text);
        pendingSpeech = null;
      }
      if (d.cancelled) appendFeed("tool", d.cancelled, "Cancelled");
      if (d.notice) appendFeed("tool", "REQUEST", d.notice);
      if (d.failure) appendFeed("tool", d.failure.request_id, d.failure.message);
      if (d.delivery) {
        appendFeed("say", d.delivery.source + " · " + d.delivery.request_id, d.delivery.text);
        speakAloud(d.delivery.text);
        resetAfterReply = $("chkAutoReset").checked && !presetTicks && !d.pending.length;
      }
      if (presetTimer && d.tick_count >= presetTicks + 5 && !d.pending.length && !pendingSpeech && d.caught_up && d.kind === "wait") {
        clearInterval(presetTimer);
        presetTimer = null;
        sock.close();
        ws = null;
        if (audioCtx) { audioCtx.close(); audioCtx = null; }
        presetAudioSrc = null;
        setStatus("preset done");
        $("btnStart").disabled = false;
        $("btnStop").disabled = !utterances.size;
        $("meter").style.width = "0%";
      }
      $("clock").textContent = `${(d.tick_count * 0.2).toFixed(1)}s | ${d.tick_count} ticks`;
      $("lat").textContent = `lat: ${d.latency_ms} ms`;
      if (d.rms !== undefined) $("srvRms").textContent = `rms: ${d.rms.toFixed(4)}`;
      $("pWait").textContent = (d.probs.wait * 100).toFixed(1) + "%";
      $("pSay").textContent = (d.probs.say * 100).toFixed(1) + "%";
      $("pCall").textContent = (d.probs.call * 100).toFixed(1) + "%";
      $("bWait").style.width = (d.probs.wait * 100) + "%";
      $("bSay").style.width = (d.probs.say * 100) + "%";
      $("bCall").style.width = (d.probs.call * 100) + "%";

      appendTick(d.kind);
      if (d.kind === "say") {
        appendFeed("say", `tick #${d.tick_count} (${(d.tick_count*0.2).toFixed(1)}s) | ${d.latency_ms} ms | <unused1>`, d.text);
        if (!d.speech && d.caught_up) speakAloud(d.text);
        else if ($("chkTts").checked) pendingSpeech = {text: d.text, until: d.tick_count + 15};
        resetAfterReply = $("chkAutoReset").checked && !presetTicks && !d.pending.length;
      } else if (d.kind === "tool") {
        appendFeed("toolcall", "delegate · " + (d.request_id || "control"), d.display);
      }
      if (resetAfterReply && !utterances.size && !pendingSpeech && !d.speech && d.caught_up) resetStream();
    }
  };
  sock.onclose = () => {
    if (sock !== ws) return;
    setStatus("disconnected");
    stopListening(false);
  };
}

async function runPreset(ex) {
  stopListening(true);
  const current = generation;
  $("ticks").innerHTML = "";
  $("feed").innerHTML = "";
  $("presetDesc").textContent = ex.desc;
  setStatus("loading " + ex.id + "...");
  $("btnStart").disabled = true;
  $("btnStop").disabled = false;

  const wavResp = await fetch(`/examples/${ex.id}.wav`);
  const wavBuf = await wavResp.arrayBuffer();
  if (current !== generation) return;
  const view = new DataView(wavBuf);
  let pos = 12;
  let dataOffset = 44;
  let dataLen = wavBuf.byteLength - 44;
  while (pos + 8 <= wavBuf.byteLength) {
    const id = String.fromCharCode(view.getUint8(pos), view.getUint8(pos+1), view.getUint8(pos+2), view.getUint8(pos+3));
    const sz = view.getUint32(pos + 4, true);
    if (id === "data") { dataOffset = pos + 8; dataLen = sz; break; }
    pos += 8 + sz;
  }
  const pcm16 = new Int16Array(wavBuf, dataOffset, Math.floor(dataLen / 2));

  audioCtx = new (window.AudioContext || window.webkitAudioContext)();
  const decoded = await audioCtx.decodeAudioData(wavBuf.slice(0));
  if (current !== generation) return;

  const proto = location.protocol === "https:" ? "wss:" : "ws:";
  ws = new WebSocket(`${proto}//${location.host}/ws`);
  ws.binaryType = "arraybuffer";
  attachWsHandlers(ws);

  ws.onopen = () => {
    if (current !== generation) return;
    configure({preset_id: ex.id});
    setStatus(`playing ${ex.id} (200ms)`, true);
    appendFeed("tool", "PRESET", `${ex.label} — ${ex.desc}`);
    presetAudioSrc = audioCtx.createBufferSource();
    presetAudioSrc.buffer = decoded;
    presetAudioSrc.connect(audioCtx.destination);
    presetAudioSrc.start();

    presetTicks = Math.ceil(pcm16.length / TICK_SAMPLES);
    let t = 0;
    const sendNext = () => {
      if (current !== generation || !ws || ws.readyState !== WebSocket.OPEN) return;
      if (t > presetTicks + 375) {
        stopListening();
        setStatus("preset timed out");
        return;
      }
      const chunk = new Int16Array(TICK_SAMPLES);
      const slice = pcm16.subarray(t * TICK_SAMPLES, (t + 1) * TICK_SAMPLES);
      chunk.set(slice, 0);
      let sumSq = 0;
      for (let i = 0; i < slice.length; i++) { const f = slice[i] / 32768; sumSq += f * f; }
      const rms = Math.sqrt(sumSq / Math.max(1, slice.length));
      $("meter").style.width = Math.min(100, Math.round(rms * 450)) + "%";
      ws.send(chunk.buffer);
      t += 1;
    };
    sendNext();
    presetTimer = setInterval(sendNext, 200);
  };
}

async function loadPresets() {
  try {
    const resp = await fetch("/examples");
    presetList = await resp.json();
    const box = $("presets");
    box.innerHTML = "";
    for (const ex of presetList) {
      const btn = document.createElement("button");
      btn.className = "secondary";
      btn.textContent = ex.label;
      btn.onclick = () => runPreset(ex);
      box.appendChild(btn);
    }
  } catch (e) {}
}
loadPresets();

function configure(options) {
  configuring = true;
  pcmQueue = [];
  showPending([]);
  sendControl({type: "configure", hold: $("holdResults").checked, ...options});
}

function resetStream() {
  stopSpeech();
  if (presetTicks) stopListening();
  if (ws && ws.readyState === WebSocket.OPEN) {
    configure({system_prompt: $("sysPrompt").value});
  } else {
    $("ticks").innerHTML = "";
    $("feed").innerHTML = "";
    $("clock").textContent = "0.0s | 0 ticks";
  }
}

function injectTool() {
  const result = $("toolText").value.trim();
  if (!result || !$("toolReqId").value) return;
  sendControl({type: "inject_tool_response", request_id: $("toolReqId").value, result});
  $("toolText").value = "";
}

$("toolReqId").onchange = () => { $("toolText").value = ""; };
$("btnCancel").onclick = () => sendControl({type: "cancel", request_id: $("toolReqId").value});
$("holdResults").onchange = () => sendControl({type: "hold", active: $("holdResults").checked});
$("chkTts").onchange = () => { if (!$("chkTts").checked) stopSpeech(); };
$("btnStart").onclick = startListening;
$("btnStop").onclick = () => stopListening(true);
$("btnReset").onclick = resetStream;
$("btnRefreshMics").onclick = () => refreshMicList(true);
$("micSelect").onchange = checkBluetoothWarning;
$("btnPlayback").onclick = () => sendControl({type: "play_recording"});
$("btnTranscribe").onclick = () => sendControl({type: "diagnose"});
$("btnInject").onclick = injectTool;
$("toolText").addEventListener("keydown", (e) => { if (e.key === "Enter") injectTool(); });
refreshMicList(false);
</script>
</body>
</html>
"""


@app.cls(
    image=demo_image,
    gpu=["H100", "H200", "A100-80GB", "L40S", "A100-40GB"],
    memory=65536,
    volumes={"/mnt/hf": hf_volume, "/mnt/data": data_volume},
    secrets=[hf_secret],
    scaledown_window=600,
    max_containers=1,
    timeout=3600,
)
@modal.concurrent(max_inputs=8)
class VoiceStreamServer:
    @modal.enter()
    def load_model(self) -> None:
        import numpy as np
        import torch
        from peft import PeftModel
        from transformers import AutoModelForImageTextToText, AutoProcessor

        from competition.audio_sft.voice_activity import new_detector
        from halo.data.audio_stream import (
            AUDIO_TOKEN_ID,
            AUDIO_TOKENS_PER_TICK,
            SINGLE_TOOL_DECLARATIONS,
            build_stream_prefix_ids,
            resolve_dpo_decision_ids,
        )

        t0 = time.monotonic()
        new_detector()
        self.processor = AutoProcessor.from_pretrained(MODEL_ID, revision=GEMMA4_REVISION)
        self.model = AutoModelForImageTextToText.from_pretrained(
            MODEL_ID,
            revision=GEMMA4_REVISION,
            dtype=torch.bfloat16,
            device_map="cuda:0",
            attn_implementation="sdpa",
        )
        for raw in V10B_ADAPTERS:
            resolved = _resolve_adapter_dir(raw)
            print(f"[demo] Merging adapter: {resolved}", flush=True)
            self.model = PeftModel.from_pretrained(self.model, resolved).merge_and_unload()
        self.model.eval()

        tok = self.processor.tokenizer
        self.wait_id, self.nl_id, self.say_id, self.call_id = resolve_dpo_decision_ids(
            tok, wait_token=WAIT_TOKEN, say_token=SAY_TOKEN
        )
        raw_eos = self.model.generation_config.eos_token_id or tok.eos_token_id
        self.eos_ids = set(raw_eos) if isinstance(raw_eos, (list, tuple, set)) else {int(raw_eos)}
        self._prefix_cache: dict[tuple[str, tuple[str, ...] | None], list[int]] = {}
        self.default_tool_declarations = list(SINGLE_TOOL_DECLARATIONS)
        self.build_stream_prefix_ids = build_stream_prefix_ids
        self.audio_token_id = AUDIO_TOKEN_ID
        self.audio_tokens_per_tick = AUDIO_TOKENS_PER_TICK
        self.gpu_lock = asyncio.Lock()

        # Prime both prefill and cached decoding. On H100 the first cached steps at 256 and
        # 1024 tokens can block the audio loop for over a second. Only the warmup sees padding.
        dummy = np.zeros(3200, dtype=np.float32)
        for boundary in (0, 256, 1024):
            state = self._new_state()
            state["is_preset"] = True
            prefix = state["pending_tokens"]
            # The second step reaches the boundary after two audio blocks and one wait.
            padding = max(0, boundary - len(prefix) - 2 * self.audio_tokens_per_tick - 1)
            prefix.extend([self.wait_id] * padding)
            for _ in range(3):
                self._step_tick_sync(state, dummy, max_new_tokens=2)
                state["pending_tokens"] = [self.wait_id]
        print(f"[demo] Model ({MODEL_TAG}) + CUDA warmup ready in {time.monotonic() - t0:.1f}s", flush=True)

    def _get_prefix_ids(self, system_prompt: str, tool_declarations: list[str] | None) -> list[int]:
        key = (system_prompt, tuple(tool_declarations) if tool_declarations is not None else None)
        cached = self._prefix_cache.get(key)
        if cached is None:
            cached = self.build_stream_prefix_ids(
                self.processor,
                system_prompt,
                native=True,
                single_tool=True,
                tool_declarations=tool_declarations,
                wait_token=WAIT_TOKEN,
                say_token=SAY_TOKEN,
            )
            self._prefix_cache[key] = cached
        return cached

    def _new_state(self, *, preset_id: str | None = None, system_prompt: str | None = None) -> dict[str, Any]:
        sys_prompt = DEFAULT_SYSTEM_PROMPT if system_prompt is None else system_prompt
        tool_decls = list(self.default_tool_declarations)
        if preset_id and preset_id in PRESET_EXAMPLES:
            ex = PRESET_EXAMPLES[preset_id]
            if system_prompt is None:
                sys_prompt = str(ex.get("system_prompt", DEFAULT_SYSTEM_PROMPT))
            if "tool_declarations" in ex:
                tool_decls = list(ex["tool_declarations"])
        prefix_ids = self._get_prefix_ids(sys_prompt, tool_decls)
        return {
            "system_prompt": sys_prompt,
            "is_preset": bool(preset_id),
            "prefix_ids": prefix_ids,
            "past_kv": None,
            "pending_tokens": list(prefix_ids),
            "mic_chunks": deque(maxlen=225),
            "mic_stats": deque(maxlen=225),
            "tick_count": 0,
        }

    def _step_tick_sync(self, state: dict[str, Any], pcm_f32: Any, max_new_tokens: int = 128) -> dict[str, Any]:
        import numpy as np
        import torch

        t0 = time.monotonic()
        device = "cuda:0"
        fe = self.processor.feature_extractor
        tok = self.processor.tokenizer
        tick_rms = float(np.sqrt(np.mean(np.square(pcm_f32))))
        tick_peak = float(np.max(np.abs(pcm_f32)))

        fe_out = fe([pcm_f32], sampling_rate=16_000, return_tensors="pt")
        input_features = fe_out["input_features"].to(device, dtype=torch.bfloat16)
        input_features_mask = fe_out["input_features_mask"].to(device)

        step_ids = list(state["pending_tokens"]) + [self.audio_token_id] * self.audio_tokens_per_tick
        state["pending_tokens"] = []

        kwargs: dict[str, Any] = {
            "input_ids": torch.tensor([step_ids], dtype=torch.long, device=device),
            "input_features": input_features,
            "input_features_mask": input_features_mask,
            "past_key_values": state["past_kv"],
            "use_cache": True,
        }
        if state["past_kv"] is None:
            mm_ids = [3 if t == self.audio_token_id else 0 for t in step_ids]
            kwargs["mm_token_type_ids"] = torch.tensor([mm_ids], dtype=torch.long, device=device)

        with torch.inference_mode():
            out = self.model(**kwargs)
            state["past_kv"] = out.past_key_values
            logits = out.logits[0, -1].float()
            probs3 = torch.softmax(logits[[self.wait_id, self.say_id, self.call_id]], dim=0).tolist()
            next_tok = int(logits.argmax().item())
            state["tick_count"] += 1

            probs = {"wait": round(probs3[0], 4), "say": round(probs3[1], 4), "call": round(probs3[2], 4)}

            if not state.get("is_preset"):
                state["mic_chunks"].append(pcm_f32.copy())
                state["mic_stats"].append((state["tick_count"], tick_rms, tick_peak, probs["say"]))
                if state["tick_count"] % 5 == 0 or probs["say"] > 0.05 or next_tok != self.wait_id:
                    print(
                        f"[mic t={state['tick_count'] * 0.2:4.1f}s] rms={tick_rms:.4f} peak={tick_peak:.3f} "
                        f"p_wait={probs['wait']:.3f} p_say={probs['say']:.3f} p_call={probs['call']:.3f}",
                        flush=True,
                    )

            if next_tok not in (self.say_id, self.call_id):
                state["pending_tokens"] = [self.wait_id]
                return {
                    "type": "tick",
                    "kind": "wait",
                    "invalid": next_tok != self.wait_id,
                    "tick_count": state["tick_count"],
                    "latency_ms": round((time.monotonic() - t0) * 1000, 1),
                    "rms": round(tick_rms, 5),
                    "probs": probs,
                }

            gen_ids = [next_tok]
            stop_tok: int | None = None
            cur_tok = next_tok
            for _ in range(max_new_tokens - 1):
                if cur_tok == self.nl_id or cur_tok in self.eos_ids:
                    stop_tok = cur_tok
                    break
                step_out = self.model(
                    input_ids=torch.tensor([[cur_tok]], dtype=torch.long, device=device),
                    past_key_values=state["past_kv"],
                    use_cache=True,
                )
                state["past_kv"] = step_out.past_key_values
                cur_tok = int(step_out.logits[0, -1].argmax().item())
                if cur_tok == self.nl_id or cur_tok in self.eos_ids:
                    stop_tok = cur_tok
                    break
                if cur_tok == self.wait_id:
                    stop_tok = self.nl_id
                    break
                if "\n" in tok.decode([cur_tok], skip_special_tokens=False):
                    gen_ids.append(cur_tok)
                    stop_tok = cur_tok
                    break
                gen_ids.append(cur_tok)

            state["pending_tokens"] = [stop_tok] if stop_tok is not None else [gen_ids[-1], self.nl_id]

        raw_text = tok.decode(gen_ids, skip_special_tokens=False)
        action = decode_action(raw_text) if stop_tok is not None else {"kind": "wait", "invalid": True}
        return {
            "type": "tick",
            **action,
            "tick_count": state["tick_count"],
            "latency_ms": round((time.monotonic() - t0) * 1000, 1),
            "rms": round(tick_rms, 5),
            "probs": probs,
        }

    def _delivery_tokens(self, text: str) -> list[int]:
        """Replace this idle tick with the receipt and the exact words shown to the user."""
        from competition.audio_sft.gemma_tool_parser import format_gemma_tool_response

        tok = self.processor.tokenizer
        receipt = format_gemma_tool_response("delegate", {"result": text})
        return [
            *tok.encode(f"\n{receipt}\n", add_special_tokens=False),
            self.say_id,
            *tok.encode(text, add_special_tokens=False),
            self.nl_id,
        ]

    def _finish_tick(self, state: dict[str, Any], session: VoiceSession, tick: dict[str, Any]) -> None:
        """Keep pending requests and recent delivered turns across the two-minute KV rollover."""
        from competition.audio_sft.gemma_tool_parser import format_gemma_tool_call

        if state["tick_count"] % 600:
            if "delivery" in tick:
                state["pending_tokens"] = self._delivery_tokens(tick["delivery"]["text"])
            return
        tok = self.processor.tokenizer
        state["past_kv"] = None
        tokens = list(state["prefix_ids"])
        for query, reply in session.history:
            call = format_gemma_tool_call("delegate", {"query": query})
            tokens.extend(tok.encode(call + "\n", add_special_tokens=False))
            tokens.extend(self._delivery_tokens(reply))
        for request in session.pending.values():
            call = format_gemma_tool_call("delegate", {"query": request.query})
            tokens.extend(tok.encode(call + "\n", add_special_tokens=False))
        if tick["kind"] == "say":
            tokens.extend([self.say_id, *tok.encode(tick["text"], add_special_tokens=False), self.nl_id])
        state["pending_tokens"] = tokens

    def _diagnose_last_sync(self, state: dict[str, Any]) -> dict[str, Any]:
        import numpy as np
        import torch

        if not state["mic_chunks"]:
            return {"error": "No mic audio captured yet"}
        pcm = np.concatenate(state["mic_chunks"]).astype(np.float32)
        rms_vals = [x[1] for x in state["mic_stats"]]
        peak_vals = [x[2] for x in state["mic_stats"]]
        psay_vals = [x[3] for x in state["mic_stats"]]
        msgs = [
            {
                "role": "user",
                "content": [
                    {"type": "audio", "audio": pcm},
                    {
                        "type": "text",
                        "text": "Transcribe verbatim what you hear in this audio, including noise or silence.",
                    },
                ],
            }
        ]
        inp = self.processor.apply_chat_template(
            msgs, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"
        ).to("cuda:0")
        with torch.inference_mode():
            out = self.model.generate(**inp, max_new_tokens=96, do_sample=False)
        gen = out[0, inp["input_ids"].shape[1] :]
        heard = self.processor.tokenizer.decode(gen, skip_special_tokens=True).strip()
        return {
            "dur_s": round(len(pcm) / 16000.0, 2),
            "rms_p10_floor": round(float(np.percentile(rms_vals, 10)), 5),
            "rms_median": round(float(np.median(rms_vals)), 5),
            "rms_max": round(float(max(rms_vals)), 5),
            "peak_max": round(float(max(peak_vals)), 4),
            "max_p_say": round(float(max(psay_vals)), 4),
            "gemma_hears": heard,
        }

    @modal.asgi_app()
    def web(self):
        import numpy as np
        from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
        from fastapi.responses import FileResponse, HTMLResponse

        from competition.audio_sft.voice_activity import new_detector

        api = FastAPI(title="Halo Gemma-4 12B Voice Stream Demo (v14-sft)")

        @api.get("/")
        async def index() -> HTMLResponse:
            return HTMLResponse(HTML_PAGE)

        @api.get("/examples")
        async def list_examples() -> list[dict[str, Any]]:
            return [
                {
                    "id": v["id"],
                    "label": v["label"],
                    "desc": v["desc"],
                    "system_prompt": v.get("system_prompt", DEFAULT_SYSTEM_PROMPT),
                    "bg": v["bg"],
                }
                for v in PRESET_EXAMPLES.values()
            ]

        @api.get("/examples/{example_id}.wav")
        async def get_example_wav(example_id: str) -> FileResponse:
            item = PRESET_EXAMPLES.get(example_id)
            if item is None or not Path(item["wav_path"]).is_file():
                raise HTTPException(status_code=404, detail="Example WAV not found")
            return FileResponse(item["wav_path"], media_type="audio/wav")

        @api.get("/health")
        async def health() -> dict[str, Any]:
            return {
                "status": "ok",
                "model": MODEL_TAG,
                "wait_token": WAIT_TOKEN,
                "say_token": SAY_TOKEN,
                "tick_ms": 200,
                "delegate_enabled": True,
                "delegate_web_search": True,
                "delegate_llm_configured": bool(
                    os.getenv("OPENROUTER_API_KEY", "").strip() or os.getenv("OPENAI_API_KEY", "").strip()
                ),
                "n_presets": len(PRESET_EXAMPLES),
            }

        @api.websocket("/ws")
        async def ws_endpoint(ws: WebSocket) -> None:
            await ws.accept()
            state = self._new_state()
            session = VoiceSession(_run_delegate)
            speech_in_tick = new_detector()
            inbox: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=50)

            async def receive() -> None:
                # If generation stalls, queued audio and controls take priority over delivery.
                try:
                    while True:
                        message = await ws.receive()
                        if message["type"] == "websocket.disconnect":
                            break
                        await inbox.put(message)
                finally:
                    # If full, the consumer sees reader.done() on its next dequeue. Never block shutdown.
                    if inbox.empty():
                        inbox.put_nowait({"type": "websocket.disconnect"})

            reader = asyncio.create_task(receive())
            try:
                while True:
                    msg = await inbox.get()
                    if msg["type"] == "websocket.disconnect" or reader.done():
                        break
                    if msg.get("text") is not None:
                        payload = json.loads(msg["text"])
                        ptype = payload.get("type")
                        if ptype in ("reset", "configure"):
                            session.reset()
                            speech_in_tick = new_detector()
                            if ptype == "reset":
                                state = self._new_state(system_prompt=state["system_prompt"])
                                await ws.send_json({"type": "reset_ok"})
                            else:
                                session.hold = payload.get("hold") is True
                                state = self._new_state(
                                    preset_id=payload.get("preset_id"),
                                    system_prompt=payload.get("system_prompt"),
                                )
                                await ws.send_json({"type": "configured", "system_prompt": state["system_prompt"]})
                        elif ptype == "playback":
                            session.playing = payload.get("active") is True
                        elif ptype == "hold":
                            session.hold = payload.get("active") is True
                        elif ptype in ("cancel", "inject_tool_response"):
                            request_id = str(payload.get("request_id", ""))
                            if ptype == "cancel":
                                ok = session.cancel(request_id)
                            else:
                                ok = session.inject(request_id, payload.get("result"))
                            await ws.send_json(
                                {
                                    "type": "request_status",
                                    "request_id": request_id,
                                    "action": ptype,
                                    "ok": ok,
                                    "pending": list(session.pending),
                                }
                            )
                        elif ptype == "play_recording":
                            frames = state["mic_chunks"]
                            pcm = np.concatenate(frames) if frames else np.empty(0)
                            await ws.send_bytes((pcm * 32768).astype("<i2").tobytes())
                        elif ptype == "diagnose":
                            async with self.gpu_lock:
                                result = await asyncio.to_thread(self._diagnose_last_sync, state)
                            await ws.send_json({"type": "diagnosis", "result": result})
                        else:
                            await ws.send_json({"type": "error", "message": "Unsupported control."})
                        continue
                    raw = msg.get("bytes") or b""
                    try:
                        speech = speech_in_tick(raw)
                    except ValueError as exc:
                        await ws.send_json({"type": "error", "message": str(exc)})
                        continue
                    pcm = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
                    async with self.gpu_lock:
                        resp = await asyncio.to_thread(self._step_tick_sync, state, pcm)
                    session.finish_tick(resp, speech=speech, caught_up=inbox.empty())
                    self._finish_tick(state, session, resp)
                    await ws.send_json(resp)
            except WebSocketDisconnect:
                pass
            finally:
                reader.cancel()
                await session.close()
                with contextlib.suppress(asyncio.CancelledError, WebSocketDisconnect):
                    await reader

        return api
