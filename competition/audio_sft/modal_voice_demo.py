"""Live 200 ms streaming browser voice demo for Halo Gemma-4 12B (`v13-sft`) on Modal H100.

Strictly 3 native actions (wait / say / call:delegate{query}) trained via pure native Halo SFT
(NO GRPO, NO DPO) on verified real-human & Orpheus-3B full-duplex audio, wired to a real async
big model behind `call:delegate{query}`.
Deploy with a persistent URL (scales to zero after 10 min idle):
  modal deploy competition/audio_sft/modal_voice_demo.py
"""

# ruff: noqa: PLC0415, T201

import asyncio
import contextlib
import json
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import modal

from competition.audio_sft.modal_stream_v3 import MODEL_ID, REPO_ROOT, _load_hf_secret, data_volume, hf_volume
from competition.audio_sft.stream_compiler import GEMMA4_REVISION

WAIT_TOKEN = "<unused0>"
SAY_TOKEN = "<unused1>"
MODEL_TAG = "v14_sft_ep2"
V10B_ADAPTERS = [
    "/mnt/data/halo_audio_v14/checkpoints/gemma4-12b-audio-v14-warmup",
    "/mnt/data/halo_audio_v14/checkpoints/gemma4-12b-audio-v14-sft",
]

DEFAULT_SYSTEM_PROMPT = "You are a helpful, natural real-time voice assistant."

# Held-out v13 & real-audio demo presets (strictly 3 actions: wait / say / call:delegate{query})
PRESET_EXAMPLES: dict[str, dict[str, Any]] = {
    "delegate_seattle_flat": {
        "id": "delegate_seattle_flat",
        "label": "Delegate: Find Seattle Flat (16s)",
        "desc": "Held-out unseen voice: delegates apartment search via call:delegate{query} to the live async big model, then reports back.",
        "wav_path": "/mnt/data/halo_audio_v12_v2/wavs/orpheus/v12v2_ht_eval_eval_seattle_flat.wav",
        "system_prompt": DEFAULT_SYSTEM_PROMPT,
        "bg": [],
    },
    "delegate_barge_in": {
        "id": "delegate_barge_in",
        "label": "Barge-In Redirect: Miami -> Tampa (20s)",
        "desc": "Held-out unseen voice: starts delegating Miami hotels, user interrupts to switch to Tampa under $200, model redirects via delegate.",
        "wav_path": "/mnt/data/halo_audio_v12_v2/wavs/orpheus/v12v2_bi_eval_eval_bi_hotel.wav",
        "system_prompt": DEFAULT_SYSTEM_PROMPT,
        "bg": [],
    },
    "delegate_async_chat": {
        "id": "delegate_async_chat",
        "label": "Async Delegate + Live Chat (16s)",
        "desc": "Held-out unseen voice: delegates SQLite vs Redis comparison to the live big model, answers Redis port 6379 while it runs, then reports back.",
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


def _run_delegate_llm_sync(query: str, history: list[tuple[str, str]]) -> str:
    """Call a real external LLM asynchronously behind call:delegate{query} without blocking the 200 ms loop."""
    openrouter_key = os.getenv("OPENROUTER_API_KEY", "").strip()
    openai_key = os.getenv("OPENAI_API_KEY", "").strip()
    if openrouter_key:
        url = "https://openrouter.ai/api/v1/chat/completions"
        api_key = openrouter_key
        model_name = os.getenv("HALO_DELEGATE_MODEL", "openai/gpt-4.1-mini")
    elif openai_key:
        url = "https://api.openai.com/v1/chat/completions"
        api_key = openai_key
        model_name = os.getenv("HALO_DELEGATE_MODEL", "gpt-4.1-mini")
    else:
        return f"Background worker ready (no external LLM key configured) for query: {query}"

    messages: list[dict[str, str]] = [
        {
            "role": "system",
            "content": (
                "You are the asynchronous background worker behind a real-time voice interaction model. "
                "Answer the delegated request concisely in 1-2 short plain sentences with concrete facts or options. "
                "Do not use markdown, bullet lists, or emojis. "
                "If the request asks to cancel a prior task, acknowledge the cancellation briefly."
            ),
        }
    ]
    for prev_q, prev_a in history[-3:]:
        messages.append({"role": "user", "content": prev_q})
        messages.append({"role": "assistant", "content": prev_a})
    messages.append({"role": "user", "content": query})

    body = json.dumps({"model": model_name, "messages": messages, "max_tokens": 140, "temperature": 0.2}).encode(
        "utf-8"
    )
    req = urllib.request.Request(
        url,
        data=body,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "User-Agent": "halo-interaction-demo/1.0",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=18) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        text = str(payload["choices"][0]["message"]["content"]).strip()
        return re.sub(r"\s+", " ", text).replace("<", "").replace(">", "")[:420]
    except (urllib.error.URLError, TimeoutError, KeyError, IndexError, ValueError) as exc:
        return f"Background worker error ({type(exc).__name__}) while handling: {query[:120]}"

demo_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .pip_install("fastapi", "uvicorn[standard]", "websockets")
    .env(
        {
            "PYTHONPATH": "/workspace",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": "/mnt/hf/huggingface",
            "HF_DATASETS_CACHE": "/tmp/hf_datasets",
            "TMPDIR": "/tmp/halo_tmp",
            "TOKENIZERS_PARALLELISM": "false",
        }
    )
    .add_local_dir(
        REPO_ROOT,
        remote_path="/workspace",
        ignore=[
            ".git",
            ".git/**",
            ".env",
            ".env.*",
            ".audit",
            ".audit/**",
            ".arden-tmp",
            ".arden-tmp/**",
            "checkpoints",
            "checkpoints/**",
            "**/__pycache__",
            "**/*.pyc",
            ".pytest_cache",
            ".pytest_cache/**",
        ],
    )
)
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
      <label class="chk"><input type="checkbox" id="chkRawMic" checked /> Raw mic (no browser noise-gate)</label>
    </div>
    <div id="micWarn" style="display:none;margin-top:8px;padding:8px 10px;border-radius:6px;background:#2b1d0c;border:1px solid #9e6a03;font-size:12px;color:#f2cc60;"></div>
    <div class="row" style="margin-top:10px;">
      <span style="font-size:12px;color:var(--muted);">Mic level</span>
      <div class="meter-wrap"><div id="meter" class="meter-bar"></div></div>
      <label class="chk"><input type="checkbox" id="chkTts" /> Speak replies aloud</label>
      <label class="chk"><input type="checkbox" id="chkAutoReset" /> Auto-reset after reply</label>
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
    <div style="font-size:12px;color:var(--muted);margin-bottom:8px;">Real-Audio Held-Out Examples (plays audio aloud + streams 200 ms ticks live on H100)</div>
    <div id="presets" class="row"></div>
    <div id="presetDesc" style="font-size:12px;color:var(--muted);margin-top:8px;"></div>
  </div>

  <div class="card">
    <div style="font-size:12px;color:var(--muted);margin-bottom:6px;">200 ms Tick Stream</div>
    <div id="ticks" class="ticks"></div>
  </div>

  <div class="card">
    <div style="font-size:12px;color:var(--muted);margin-bottom:8px;">Model Actions &amp; Live Tool Weaving</div>
    <div id="feed" class="feed"></div>
    <div class="row" style="margin-top:12px;">
      <input id="toolReqId" type="text" value="r1" style="flex:0 0 70px;min-width:60px;" title="Request ID" />
      <input id="toolText" type="text" placeholder="Type a background tool result to weave into the live stream (e.g. NVDA is $142.30)" />
      <button id="btnInject" class="secondary">Inject &lt;|tool_response&gt;</button>
    </div>
  </div>

  <div class="card">
    <div style="font-size:12px;color:var(--muted);margin-bottom:6px;">Live microphone checks</div>
    <ul class="tips">
      <li><b>Open-mic silence:</b> Click Start Listening and stay completely silent for 30+ seconds. Expect 100% <code>·</code> (wait) ticks.</li>
      <li><b>Direct QA &amp; mid-thought pauses:</b> Ask a question naturally (even with a 1-2s pause mid-sentence). Model waits until you finish, answers once, then stays silent.</li>
      <li><b>Live async delegation:</b> Ask it to search, compare, plan, or look something up — it fires <code>call:delegate{query}</code> to a real background LLM while staying live, then weaves the answer in when ready.</li>
      <li><b>Any custom instruction:</b> Edit the free-form System Prompt (e.g., translate to German, interview copilot, pirate, 5 words max) and click Start / Reset.</li>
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
let speakingTts = false;
let reqCounter = 0;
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
  const outLen = Math.floor(float32.length / ratio);
  const out = new Float32Array(outLen);
  for (let i = 0; i < outLen; i++) {
    const start = Math.floor(i * ratio);
    const end = Math.min(float32.length, Math.floor((i + 1) * ratio));
    let sum = 0;
    for (let j = start; j < end; j++) sum += float32[j];
    out[i] = sum / Math.max(1, end - start);
  }
  return out;
}

function speakAloud(text) {
  if (!$("chkTts").checked || !("speechSynthesis" in window)) return;
  try {
    window.speechSynthesis.cancel();
    const u = new SpeechSynthesisUtterance(text);
    speakingTts = true;
    u.onend = () => { setTimeout(() => { speakingTts = false; }, 250); };
    u.onerror = () => { speakingTts = false; };
    window.speechSynthesis.speak(u);
  } catch (e) { speakingTts = false; }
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

  const ds = downsample(raw, audioCtx.sampleRate, TARGET_SR);
  for (let i = 0; i < ds.length; i++) {
    pcmQueue.push(speakingTts ? 0 : ds[i]);
  }
  while (pcmQueue.length >= TICK_SAMPLES) {
    const chunk = pcmQueue.splice(0, TICK_SAMPLES);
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
  $("btnStart").disabled = true;
  setStatus("requesting mic...");
  let activeLabel = "";
  try {
    const rawMic = $("chkRawMic").checked;
    const chosenId = $("micSelect").value;
    const audioConstraints = {
      echoCancellation: !rawMic,
      noiseSuppression: !rawMic,
      autoGainControl: !rawMic,
      channelCount: 1,
    };
    if (chosenId) audioConstraints.deviceId = { exact: chosenId };
    mediaStream = await navigator.mediaDevices.getUserMedia({ audio: audioConstraints });
    const track = mediaStream.getAudioTracks()[0];
    activeLabel = track ? track.label : "";
    const settings = track && track.getSettings ? track.getSettings() : {};
    await refreshMicList(false);
    if (track && settings.deviceId) $("micSelect").value = settings.deviceId;
    checkBluetoothWarning();

    // Open AudioContext at hardware native rate (usually 48 kHz) then cleanly downsample — avoids OS SCO/16k fallback!
    audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    if (audioCtx.state === "suspended") await audioCtx.resume();
    appendFeed("tool", "MIC ACTIVE", `${activeLabel || "default"} | native=${audioCtx.sampleRate} Hz | ch=${settings.channelCount || 1}`);
  } catch (err) {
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
    ws.send(JSON.stringify({ type: "configure", system_prompt: $("sysPrompt").value }));
    try {
      if (audioCtx.state === "suspended") await audioCtx.resume();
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
        procNode = new AudioWorkletNode(audioCtx, "pcm-capture");
        procNode.port.onmessage = (ev) => handlePcmFrame(ev.data);
        head.connect(procNode);
        procNode.connect(silentGain);
        silentGain.connect(audioCtx.destination);
      } else {
        procNode = audioCtx.createScriptProcessor(2048, 1, 1);
        procNode.onaudioprocess = (ev) => handlePcmFrame(ev.inputBuffer.getChannelData(0));
        head.connect(procNode);
        procNode.connect(silentGain);
        silentGain.connect(audioCtx.destination);
      }
      setStatus(`listening (${audioCtx.sampleRate}Hz -> 16k)`, true);
      $("btnStop").disabled = false;
    } catch (err) {
      setStatus("audio error: " + err.message);
      stopListening();
    }
  };
}

function stopListening(closeWs = true) {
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
    const d = JSON.parse(ev.data);
    if (d.type === "reset_ok" || d.type === "configured") {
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
    if (d.type === "tool_queued") {
      appendFeed("tool", `TOOL RESPONSE (${d.request_id || "live"})`, d.result);
      return;
    }
    if (d.type === "tick") {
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
        speakAloud(d.text);
        if ($("chkAutoReset").checked && !presetTimer) resetStream();
      } else if (d.kind === "tool") {
        reqCounter += 1;
        $("toolReqId").value = "r" + reqCounter;
        const label = d.tool_name ? `call:${d.tool_name}` : "tool_call";
        appendFeed("toolcall", `tick #${d.tick_count} (${(d.tick_count*0.2).toFixed(1)}s) | ${d.latency_ms} ms | ${label}`, d.display || d.raw_text);
      }
    }
  };
  sock.onclose = () => {
    setStatus("disconnected");
    stopListening(false);
  };
}

async function runPreset(ex) {
  stopListening(true);
  $("ticks").innerHTML = "";
  $("feed").innerHTML = "";
  $("presetDesc").textContent = ex.desc;
  setStatus("loading " + ex.id + "...");
  $("btnStart").disabled = true;
  $("btnStop").disabled = false;

  const wavResp = await fetch(`/examples/${ex.id}.wav`);
  const wavBuf = await wavResp.arrayBuffer();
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

  const proto = location.protocol === "https:" ? "wss:" : "ws:";
  ws = new WebSocket(`${proto}//${location.host}/ws`);
  ws.binaryType = "arraybuffer";
  attachWsHandlers(ws);

  ws.onopen = () => {
    ws.send(JSON.stringify({ type: "configure", preset_id: ex.id }));
    setStatus(`playing ${ex.id} (200ms)`, true);
    appendFeed("tool", "PRESET", `${ex.label} — ${ex.desc}`);
    presetAudioSrc = audioCtx.createBufferSource();
    presetAudioSrc.buffer = decoded;
    presetAudioSrc.connect(audioCtx.destination);
    presetAudioSrc.start();

    const bgByTick = {};
    for (const b of (ex.bg || [])) {
      (bgByTick[b.tick] = bgByTick[b.tick] || []).push(b);
    }
    const totalTicks = Math.ceil(pcm16.length / TICK_SAMPLES);
    let t = 0;

    const sendNext = () => {
      if (!ws || ws.readyState !== WebSocket.OPEN || t >= totalTicks) {
        if (presetTimer) { clearInterval(presetTimer); presetTimer = null; }
        setStatus("preset done");
        $("btnStart").disabled = false;
        $("btnStop").disabled = true;
        $("meter").style.width = "0%";
        return;
      }
      if (bgByTick[t]) {
        for (const b of bgByTick[t]) {
          if (b.raw_response) {
            ws.send(JSON.stringify({ type: "inject_raw_tool_response", raw_response: b.raw_response, display: b.display || b.raw_response }));
          } else {
            ws.send(JSON.stringify({ type: "inject_tool_response", request_id: b.request_id, result: b.result }));
          }
        }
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

function resetStream() {
  reqCounter = 0;
  $("toolReqId").value = "r1";
  if (ws && ws.readyState === WebSocket.OPEN) {
    ws.send(JSON.stringify({ type: "configure", system_prompt: $("sysPrompt").value }));
  } else {
    $("ticks").innerHTML = "";
    $("feed").innerHTML = "";
    $("clock").textContent = "0.0s | 0 ticks";
  }
}

function injectTool() {
  const result = $("toolText").value.trim();
  const reqId = $("toolReqId").value.trim() || "r1";
  if (!result || !ws || ws.readyState !== WebSocket.OPEN) return;
  ws.send(JSON.stringify({ type: "inject_tool_response", request_id: reqId, result }));
  $("toolText").value = "";
}

async function playServerAudio() {
  try {
    const resp = await fetch("/debug/last_audio.wav?t=" + Date.now());
    if (!resp.ok) { appendFeed("tool", "DEBUG", "No recorded audio yet."); return; }
    const buf = await resp.arrayBuffer();
    const ctx = new (window.AudioContext || window.webkitAudioContext)();
    const dec = await ctx.decodeAudioData(buf);
    const src = ctx.createBufferSource();
    src.buffer = dec;
    src.connect(ctx.destination);
    src.start();
    appendFeed("tool", "DEBUG PLAYBACK", `Playing ${dec.duration.toFixed(1)}s of exact 16 kHz audio received by server.`);
  } catch (e) { appendFeed("tool", "DEBUG", "Playback error: " + e.message); }
}

async function checkModelHeard() {
  appendFeed("tool", "DEBUG", "Asking model (non-streaming) to transcribe & answer your last recording...");
  try {
    const resp = await fetch("/debug/diagnose_last");
    const d = await resp.json();
    appendFeed("tool", "SERVER DIAGNOSIS", JSON.stringify(d));
  } catch (e) { appendFeed("tool", "DEBUG", "Diagnose error: " + e.message); }
}

$("btnStart").onclick = startListening;
$("btnStop").onclick = () => stopListening(true);
$("btnReset").onclick = resetStream;
$("btnRefreshMics").onclick = () => refreshMicList(true);
$("micSelect").onchange = checkBluetoothWarning;
$("btnPlayback").onclick = playServerAudio;
$("btnTranscribe").onclick = checkModelHeard;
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

        from halo.data.audio_stream import (
            AUDIO_TOKEN_ID,
            AUDIO_TOKENS_PER_TICK,
            SINGLE_TOOL_DECLARATIONS,
            build_stream_prefix_ids,
            resolve_dpo_decision_ids,
        )

        t0 = time.monotonic()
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
        self.last_mic_chunks: list[Any] = []
        self.last_mic_stats: list[tuple[int, float, float, float]] = []

        # Pre-cache default mode prefix and warm up CUDA kernels on 1 dummy 200ms silence tick
        dummy = np.zeros(3200, dtype=np.float32)
        state = self._new_state()
        self._step_tick_sync(state, dummy)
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

    def _new_state(
        self, *, preset_id: str | None = None, system_prompt: str | None = None
    ) -> dict[str, Any]:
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
            "pending_bg": [],
            "delegate_history": [],
            "session_gen": time.monotonic_ns(),
            "tick_count": 0,
        }

    def _step_tick_sync(self, state: dict[str, Any], pcm_f32: Any, max_new_tokens: int = 128) -> dict[str, Any]:
        import numpy as np
        import torch

        from halo.data.audio_stream_rewards import parse_stream_actions

        t0 = time.monotonic()
        device = "cuda:0"
        fe = self.processor.feature_extractor
        tok = self.processor.tokenizer
        tick_rms = float(np.sqrt(np.mean(np.square(pcm_f32))))
        tick_peak = float(np.max(np.abs(pcm_f32)))

        # Keep continuous 120s context (600 ticks) before resetting KV-cache
        if state["tick_count"] >= 600:
            state["past_kv"] = None
            state["pending_tokens"] = list(state["prefix_ids"])
            state["tick_count"] = 0

        fe_out = fe([pcm_f32], sampling_rate=16_000, return_tensors="pt")
        input_features = fe_out["input_features"].to(device, dtype=torch.bfloat16)
        input_features_mask = fe_out["input_features_mask"].to(device)

        step_ids = list(state["pending_tokens"]) + [self.audio_token_id] * self.audio_tokens_per_tick
        state["pending_tokens"] = []

        if state["pending_bg"]:
            n_bg = len(state["pending_bg"])
            bg_batch = state["pending_bg"][:n_bg]
            del state["pending_bg"][:n_bg]
            bg_text = "\n" + "\n".join(bg_batch) + "\n"
            step_ids.extend(tok.encode(bg_text, add_special_tokens=False))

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
                self.last_mic_chunks.append(pcm_f32.copy())
                self.last_mic_stats.append((state["tick_count"], tick_rms, tick_peak, probs["say"]))
                if len(self.last_mic_chunks) > 225:
                    self.last_mic_chunks.pop(0)
                    self.last_mic_stats.pop(0)
                if state["tick_count"] % 5 == 0 or probs["say"] > 0.05 or next_tok != self.wait_id:
                    print(
                        f"[mic t={state['tick_count']*0.2:4.1f}s] rms={tick_rms:.4f} peak={tick_peak:.3f} "
                        f"p_wait={probs['wait']:.3f} p_say={probs['say']:.3f} p_call={probs['call']:.3f}",
                        flush=True,
                    )

            if next_tok == self.wait_id:
                state["pending_tokens"] = [self.wait_id]
                return {
                    "type": "tick",
                    "kind": "wait",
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
        parsed = parse_stream_actions(
            raw_text, tick=state["tick_count"] - 1, wait_token=WAIT_TOKEN, say_token=SAY_TOKEN
        )
        latency_ms = round((time.monotonic() - t0) * 1000, 1)

        tool_items = [p for p in parsed if p.kind == "tool"]
        if tool_items:
            first_tool = tool_items[0]
            disp = "; ".join(f"{t.tool_name}({dict(t.tool_args)})" for t in tool_items)
            return {
                "type": "tick",
                "kind": "tool",
                "tool_name": first_tool.tool_name,
                "tool_args": dict(first_tool.tool_args),
                "display": disp,
                "raw_text": raw_text,
                "tick_count": state["tick_count"],
                "latency_ms": latency_ms,
                "rms": round(tick_rms, 5),
                "probs": probs,
            }

        say_items = [p for p in parsed if p.kind == "say"]
        clean_say = say_items[0].text if say_items else raw_text.removeprefix(SAY_TOKEN).strip()
        return {
            "type": "tick",
            "kind": "say",
            "text": clean_say,
            "raw_text": raw_text,
            "tick_count": state["tick_count"],
            "latency_ms": latency_ms,
            "rms": round(tick_rms, 5),
            "probs": probs,
        }

    def _diagnose_last_sync(self) -> dict[str, Any]:
        import numpy as np
        import torch

        if not self.last_mic_chunks:
            return {"error": "No mic audio captured yet"}
        pcm = np.concatenate(self.last_mic_chunks).astype(np.float32)
        rms_vals = [x[1] for x in self.last_mic_stats]
        peak_vals = [x[2] for x in self.last_mic_stats]
        psay_vals = [x[3] for x in self.last_mic_stats]
        msgs = [
            {
                "role": "user",
                "content": [
                    {"type": "audio", "audio": pcm},
                    {"type": "text", "text": "Transcribe verbatim what you hear in this audio, including noise or silence."},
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

        from competition.audio_sft.gemma_tool_parser import format_gemma_tool_response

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

        @api.get("/debug/last_audio.wav")
        async def debug_last_audio():
            import io
            import wave

            from fastapi.responses import Response

            if not self.last_mic_chunks:
                raise HTTPException(status_code=404, detail="No mic audio yet")
            pcm = np.concatenate(self.last_mic_chunks)
            i16 = np.clip(pcm * 32767.0, -32768, 32767).astype(np.int16)
            buf = io.BytesIO()
            with wave.open(buf, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(16000)
                wf.writeframes(i16.tobytes())
            return Response(content=buf.getvalue(), media_type="audio/wav")

        @api.get("/debug/diagnose_last")
        async def debug_diagnose_last() -> dict[str, Any]:
            async with self.gpu_lock:
                return await asyncio.to_thread(self._diagnose_last_sync)

        @api.get("/health")
        async def health() -> dict[str, Any]:
            return {
                "status": "ok",
                "model": MODEL_TAG,
                "wait_token": WAIT_TOKEN,
                "say_token": SAY_TOKEN,
                "tick_ms": 200,
                "delegate_enabled": True,
                "delegate_llm_configured": bool(
                    os.getenv("OPENROUTER_API_KEY", "").strip() or os.getenv("OPENAI_API_KEY", "").strip()
                ),
                "n_presets": len(PRESET_EXAMPLES),
            }

        @api.websocket("/ws")
        async def ws_endpoint(ws: WebSocket) -> None:
            await ws.accept()
            state = self._new_state()
            ws_send_lock = asyncio.Lock()
            bg_tasks: set[asyncio.Task[Any]] = set()
            ws_alive = True

            async def _safe_send(payload_dict: dict[str, Any]) -> None:
                if not ws_alive:
                    return
                async with ws_send_lock:
                    if ws_alive:
                        with contextlib.suppress(Exception):
                            await ws.send_json(payload_dict)

            def _spawn_delegate(query: str, target_state: dict[str, Any]) -> None:
                gen = target_state["session_gen"]
                hist_snapshot = list(target_state["delegate_history"])

                async def _worker() -> None:
                    answer = await asyncio.to_thread(_run_delegate_llm_sync, query, hist_snapshot)
                    if not ws_alive or state.get("session_gen") != gen:
                        return
                    async with self.gpu_lock:
                        if not ws_alive or state.get("session_gen") != gen:
                            return
                        target_state["delegate_history"].append((query, answer))
                        target_state["pending_bg"].append(format_gemma_tool_response("delegate", {"result": answer}))
                    await _safe_send({"type": "tool_queued", "request_id": "delegate", "result": answer})

                task = asyncio.create_task(_worker())
                bg_tasks.add(task)
                task.add_done_callback(bg_tasks.discard)

            try:
                while True:
                    msg = await ws.receive()
                    if msg["type"] == "websocket.disconnect":
                        break
                    if msg.get("text") is not None:
                        payload = json.loads(msg["text"])
                        ptype = payload.get("type")
                        if ptype == "reset":
                            state = self._new_state(system_prompt=state.get("system_prompt"))
                            await _safe_send({"type": "reset_ok"})
                        elif ptype == "configure":
                            preset_id = payload.get("preset_id")
                            custom_sp = payload.get("system_prompt")
                            if not preset_id:
                                self.last_mic_chunks.clear()
                                self.last_mic_stats.clear()
                            state = self._new_state(
                                preset_id=preset_id,
                                system_prompt=str(custom_sp) if custom_sp is not None else None,
                            )
                            await _safe_send({"type": "configured", "system_prompt": state["system_prompt"]})
                        elif ptype == "inject_raw_tool_response":
                            raw_resp = str(payload.get("raw_response", "")).strip()
                            disp = str(payload.get("display", raw_resp)).strip()
                            if raw_resp:
                                state["pending_bg"].append(raw_resp)
                                await _safe_send({"type": "tool_queued", "request_id": "native", "result": disp})
                        elif ptype == "inject_tool_response":
                            req_id = re.sub(r"[^a-zA-Z0-9_-]", "", str(payload.get("request_id", "delegate"))) or "delegate"
                            res_text = str(payload.get("result", "")).replace("<", "").replace("\n", " ").strip()
                            if res_text:
                                state["pending_bg"].append(format_gemma_tool_response("delegate", {"result": res_text}))
                                await _safe_send({"type": "tool_queued", "request_id": req_id, "result": res_text})
                        continue
                    raw_bytes = msg.get("bytes")
                    if not raw_bytes:
                        continue
                    pcm = np.frombuffer(raw_bytes, dtype=np.int16).astype(np.float32) / 32768.0
                    if pcm.shape[0] < 3200:
                        pcm = np.pad(pcm, (0, 3200 - pcm.shape[0]))
                    elif pcm.shape[0] > 3200:
                        pcm = pcm[:3200]
                    async with self.gpu_lock:
                        resp = await asyncio.to_thread(self._step_tick_sync, state, pcm)
                    await _safe_send(resp)
                    if resp.get("kind") == "tool" and resp.get("tool_name") == "delegate":
                        q = str((resp.get("tool_args") or {}).get("query", "")).strip()
                        if q:
                            _spawn_delegate(q, state)
            except WebSocketDisconnect:
                pass
            finally:
                ws_alive = False
                for task in list(bg_tasks):
                    task.cancel()

        return api
