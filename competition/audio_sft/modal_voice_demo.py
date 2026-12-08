"""Live 200 ms streaming browser voice demo for native Halo Gemma 4 (`dpo_halo_v9b`) on Modal H100.

Deploy / serve temporarily:
  modal serve competition/audio_sft/modal_voice_demo.py
Or deploy with a persistent URL (scales to zero after 10 min idle):
  modal deploy competition/audio_sft/modal_voice_demo.py
"""

# ruff: noqa: PLC0415, T201

import asyncio
import json
import re
import time
from pathlib import Path
from typing import Any

import modal

from competition.audio_sft.modal_stream_v3 import MODEL_ID, REPO_ROOT, data_volume, hf_volume
from competition.audio_sft.modal_stream_v6 import _secrets
from competition.audio_sft.stream_compiler import GEMMA4_REVISION

WAIT_TOKEN = "<unused0>"
SAY_TOKEN = "<unused1>"
V9B_ADAPTERS = [
    "/mnt/data/halo_audio_v4/checkpoints/gemma4-12b-audio-v9b-warmup",
    "/mnt/data/halo_audio_v4/checkpoints/gemma4-12b-audio-v9b-sft",
    "/mnt/data/halo_audio_v4/checkpoints/gemma4-12b-audio-v9b-dpo",
]
DEFAULT_SYSTEM_PROMPT = (
    "You are a real-time voice assistant. Hold silence with <wait> through incomplete speech and "
    "unrelated chatter, including instructions to other people or devices. Speak with <say> and a "
    "short answer only when invited, after any requested time or signal. Use delegate for background "
    "work, including updates or cancellations in its query. Use current matching tool results, not old updates."
)

PRESET_EXAMPLES: dict[str, dict[str, Any]] = {
    "qa": {
        "id": "qa",
        "label": "Direct QA (3.6s)",
        "desc": "Held-out eval_v1 QA: expects answer right after question ends (~2.6s).",
        "wav_path": "/mnt/data/halo_audio_v1/wavs/eval_qa_000.wav",
        "bg": [],
    },
    "timespeak": {
        "id": "timespeak",
        "label": "TimeSpeak Delay (8.0s)",
        "desc": "Held-out eval_v1 delayed answer: holds silence through requested countdown, then speaks (~6.0s).",
        "wav_path": "/mnt/data/halo_audio_v1/wavs/eval_ts_000.wav",
        "bg": [],
    },
    "cuespeak": {
        "id": "cuespeak",
        "label": "CueSpeak + Distractors (14.1s)",
        "desc": "Held-out eval_v3 cue task: ignores distractors until the cue word, then speaks (~13.5s).",
        "wav_path": "/mnt/data/halo_audio_v3/wavs/eval_v3_cuespeak_0001.wav",
        "bg": [],
    },
    "hard_neg": {
        "id": "hard_neg",
        "label": "Restraint: Real AMI Speech (5.7s)",
        "desc": "Held-out eval_v3 real AMI meeting chatter: expects 100% silence (<unused0> on every tick).",
        "wav_path": "/mnt/data/halo_audio_v3/wavs/eval_v3_real_ami_0002.wav",
        "bg": [],
    },
    "delegate_weave": {
        "id": "delegate_weave",
        "label": "Delegate + Tool Weave (7.6s)",
        "desc": "Held-out eval_v3 flight lookup: emits call:delegate (~4.7s), weaves injected tool response (~6.7s) into speech.",
        "wav_path": "/mnt/data/halo_audio_v3/wavs/eval_v3_delegate_bg_0000.wav",
        "bg": [{"tick": 33, "request_id": "r1", "result": "Iberia six four two is delayed 35 minutes"}],
    },
    "cancel": {
        "id": "cancel",
        "label": "Delegate + Cancel (8.1s)",
        "desc": "Held-out eval_v3 cancellation: dispatches lookup (~2.7s), cancels via call:delegate (~7.2s), ignores stale result.",
        "wav_path": "/mnt/data/halo_audio_v3/wavs/eval_v3_delegate_bg_0001.wav",
        "bg": [{"tick": 38, "request_id": "r1", "result": "Thursday evening: standup at 10 and no other meetings"}],
    },
}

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
hf_secret = _secrets()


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
<title>Halo Gemma-4 12B Live 200ms Voice Stream (v9b)</title>
<style>
  :root {
    --bg: #0b0e14; --panel: #131823; --border: #232c3d; --text: #e6edf3;
    --muted: #8b949e; --green: #2ea043; --amber: #d29922; --red: #f85149; --blue: #58a6ff;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, sans-serif;
         background: var(--bg); color: var(--text); line-height: 1.45; }
  .wrap { max-width: 960px; margin: 0 auto; padding: 20px; }
  h1 { font-size: 20px; margin: 0 0 4px; }
  .sub { color: var(--muted); font-size: 13px; margin-bottom: 16px; }
  .card { background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 16px; margin-bottom: 14px; }
  .row { display: flex; gap: 10px; align-items: center; flex-wrap: wrap; }
  button { background: #1f6feb; color: #fff; border: 0; border-radius: 8px; padding: 10px 16px;
           font-size: 14px; font-weight: 600; cursor: pointer; }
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
  .t-del { color: #e3b341; font-weight: 700; margin: 0 4px; }
  .feed { display: flex; flex-direction: column; gap: 8px; max-height: 300px; overflow-y: auto; }
  .msg { padding: 10px 12px; border-radius: 8px; font-size: 14px; border: 1px solid var(--border); }
  .msg.say { background: #0f2419; border-color: #238636; }
  .msg.delegate { background: #261e0c; border-color: #9e6a03; }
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
  <h1>Halo Gemma-4 12B Continuous Audio Stream (dpo_halo_v9b)</h1>
  <div class="sub">200 ms raw-audio ticks, orthogonal <code>&lt;unused0&gt;</code> wait / <code>&lt;unused1&gt;</code> say, single native <code>call:delegate</code>. Persistent incremental KV-cache on H100.</div>

  <div class="card">
    <div class="row">
      <button id="btnStart">Start Listening</button>
      <button id="btnStop" class="stop" disabled>Stop</button>
      <button id="btnReset" class="secondary">Reset Stream</button>
      <span id="status" class="badge">idle</span>
      <span id="clock" class="badge">0.0s | 0 ticks</span>
      <span id="lat" class="badge">lat: -</span>
    </div>
    <div class="row" style="margin-top:12px;">
      <span style="font-size:12px;color:var(--muted);">Mic level</span>
      <div class="meter-wrap"><div id="meter" class="meter-bar"></div></div>
      <label class="chk"><input type="checkbox" id="chkTts" /> Speak replies aloud</label>
      <label class="chk"><input type="checkbox" id="chkAutoReset" /> Auto-reset after reply</label>
    </div>
    <div class="probs">
      <div class="pbox"><div class="lbl">Wait (&lt;unused0&gt;)</div><div class="val" id="pWait">-</div><div class="pbar"><div id="bWait" style="background:#58a6ff"></div></div></div>
      <div class="pbox"><div class="lbl">Speak (&lt;unused1&gt;)</div><div class="val" id="pSay">-</div><div class="pbar"><div id="bSay" style="background:#3fb950"></div></div></div>
      <div class="pbox"><div class="lbl">Delegate (call:delegate)</div><div class="val" id="pCall">-</div><div class="pbar"><div id="bCall" style="background:#d29922"></div></div></div>
    </div>
  </div>

  <div class="card">
    <div style="font-size:12px;color:var(--muted);margin-bottom:8px;">Pre-defined Held-Out Examples (plays audio aloud + streams 200 ms ticks live on H100)</div>
    <div id="presets" class="row"></div>
    <div id="presetDesc" style="font-size:12px;color:var(--muted);margin-top:8px;"></div>
  </div>

  <div class="card">
    <div style="font-size:12px;color:var(--muted);margin-bottom:6px;">200 ms Tick Stream</div>
    <div id="ticks" class="ticks"></div>
  </div>

  <div class="card">
    <div style="font-size:12px;color:var(--muted);margin-bottom:8px;">Model Actions &amp; Tool Weaving</div>
    <div id="feed" class="feed"></div>
    <div class="row" style="margin-top:12px;">
      <input id="toolReqId" type="text" value="r1" style="flex:0 0 70px;min-width:60px;" title="Request ID" />
      <input id="toolText" type="text" placeholder="Type a background tool result to weave into the live stream (e.g. NVDA is $142.30)" />
      <button id="btnInject" class="secondary">Inject &lt;|tool_response&gt;</button>
    </div>
  </div>

  <div class="card">
    <div style="font-size:12px;color:var(--muted);margin-bottom:6px;">Things to test with your voice</div>
    <ul class="tips">
      <li><b>Direct QA:</b> "What is the capital of Japan?" (holds silence while you talk, answers right after)</li>
      <li><b>TimeSpeak:</b> "Wait three seconds, then tell me what seven times eight is."</li>
      <li><b>CueSpeak:</b> "Wait until I say go, then name a planet... table... coffee... go!"</li>
      <li><b>Restraint (chatter):</b> "Hey Alex, pass me the notebook. Actually never mind, I found it."</li>
      <li><b>Delegate + Weave:</b> "Look up the current stock price of Nvidia and tell me when you have it." Then inject a result above while staying quiet or talking.</li>
      <li><b>Cancel:</b> "Actually, cancel that Nvidia lookup."</li>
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
  else { el.className = "t-del"; el.textContent = "[DELEGATE]"; }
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

async function startListening() {
  stopListening(true);
  $("btnStart").disabled = true;
  setStatus("connecting...");
  const proto = location.protocol === "https:" ? "wss:" : "ws:";
  ws = new WebSocket(`${proto}//${location.host}/ws`);
  ws.binaryType = "arraybuffer";
  attachWsHandlers(ws);

  ws.onopen = async () => {
    try {
      mediaStream = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true, channelCount: 1 }
      });
      audioCtx = new (window.AudioContext || window.webkitAudioContext)();
      const src = audioCtx.createMediaStreamSource(mediaStream);
      procNode = audioCtx.createScriptProcessor(4096, 1, 1);
      pcmQueue = [];

      procNode.onaudioprocess = (ev) => {
        if (!ws || ws.readyState !== WebSocket.OPEN) return;
        const raw = ev.inputBuffer.getChannelData(0);
        // Mic VU meter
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
      };
      src.connect(procNode);
      procNode.connect(audioCtx.destination);
      setStatus("listening (200ms)", true);
      $("btnStop").disabled = false;
    } catch (err) {
      setStatus("mic error: " + err.message);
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
    if (d.type === "reset_ok") {
      $("ticks").innerHTML = "";
      $("clock").textContent = "0.0s | 0 ticks";
      appendFeed("tool", "SYSTEM", "Stream KV-cache reset.");
      return;
    }
    if (d.type === "tool_queued") {
      appendFeed("tool", `TOOL RESPONSE (${d.request_id})`, d.result);
      return;
    }
    if (d.type === "tick") {
      $("clock").textContent = `${(d.tick_count * 0.2).toFixed(1)}s | ${d.tick_count} ticks`;
      $("lat").textContent = `lat: ${d.latency_ms} ms`;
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
      } else if (d.kind === "delegate") {
        reqCounter += 1;
        $("toolReqId").value = "r" + reqCounter;
        appendFeed("delegate", `tick #${d.tick_count} (${(d.tick_count*0.2).toFixed(1)}s) | ${d.latency_ms} ms | call:delegate`, d.query || d.raw_text);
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
  // Parse 16-bit mono 16kHz PCM from standard 44-byte WAV (find 'data' chunk safely)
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

  // Decode for browser speaker playback
  audioCtx = new (window.AudioContext || window.webkitAudioContext)();
  const decoded = await audioCtx.decodeAudioData(wavBuf.slice(0));

  const proto = location.protocol === "https:" ? "wss:" : "ws:";
  ws = new WebSocket(`${proto}//${location.host}/ws`);
  ws.binaryType = "arraybuffer";
  attachWsHandlers(ws);

  ws.onopen = () => {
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
          ws.send(JSON.stringify({ type: "inject_tool_response", request_id: b.request_id, result: b.result }));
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
    ws.send(JSON.stringify({ type: "reset" }));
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

$("btnStart").onclick = startListening;
$("btnStop").onclick = () => stopListening(true);
$("btnReset").onclick = resetStream;
$("btnInject").onclick = injectTool;
$("toolText").addEventListener("keydown", (e) => { if (e.key === "Enter") injectTool(); });
</script>
</body>
</html>
"""


@app.cls(
    image=demo_image,
    gpu="H100",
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
        for raw in V9B_ADAPTERS:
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
        self.prefix_ids = build_stream_prefix_ids(
            self.processor,
            DEFAULT_SYSTEM_PROMPT,
            native=True,
            single_tool=True,
            wait_token=WAIT_TOKEN,
            say_token=SAY_TOKEN,
        )
        self.audio_token_id = AUDIO_TOKEN_ID
        self.audio_tokens_per_tick = AUDIO_TOKENS_PER_TICK
        self.gpu_lock = asyncio.Lock()

        # Warm up kernels on 1 dummy 200ms silence tick
        dummy = np.zeros(3200, dtype=np.float32)
        state = self._new_state()
        self._step_tick_sync(state, dummy)
        print(f"[demo] Model + CUDA warmup ready in {time.monotonic() - t0:.1f}s", flush=True)

    def _new_state(self) -> dict[str, Any]:
        return {
            "past_kv": None,
            "pending_tokens": list(self.prefix_ids),
            "pending_bg": [],
            "tick_count": 0,
        }

    def _step_tick_sync(self, state: dict[str, Any], pcm_f32: Any, max_new_tokens: int = 96) -> dict[str, Any]:
        import torch

        from competition.audio_sft.stream_eval_v6 import normalize_single_tool_action

        t0 = time.monotonic()
        device = "cuda:0"
        fe = self.processor.feature_extractor
        tok = self.processor.tokenizer

        # Auto-reset if context grows beyond 200 ticks (40 seconds) to keep latency crisp
        if state["tick_count"] >= 200:
            state["past_kv"] = None
            state["pending_tokens"] = list(self.prefix_ids)
            state["tick_count"] = 0

        fe_out = fe([pcm_f32], sampling_rate=16_000, return_tensors="pt")
        input_features = fe_out["input_features"].to(device, dtype=torch.bfloat16)
        input_features_mask = fe_out["input_features_mask"].to(device)

        step_ids = list(state["pending_tokens"]) + [self.audio_token_id] * self.audio_tokens_per_tick
        state["pending_tokens"] = []

        if state["pending_bg"]:
            bg_text = "\n" + "\n".join(state["pending_bg"]) + "\n"
            state["pending_bg"] = []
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

            if next_tok == self.wait_id:
                state["pending_tokens"] = [self.wait_id]
                return {
                    "type": "tick",
                    "kind": "wait",
                    "tick_count": state["tick_count"],
                    "latency_ms": round((time.monotonic() - t0) * 1000, 1),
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
                gen_ids.append(cur_tok)

            state["pending_tokens"] = [stop_tok] if stop_tok is not None else [gen_ids[-1], self.nl_id]

        raw_text = tok.decode(gen_ids, skip_special_tokens=False)
        norm_in = raw_text
        if norm_in.startswith(SAY_TOKEN):
            norm_in = "<say> " + norm_in[len(SAY_TOKEN) :].lstrip()
        norm = normalize_single_tool_action(norm_in)
        latency_ms = round((time.monotonic() - t0) * 1000, 1)

        if norm.startswith("<delegate> "):
            return {
                "type": "tick",
                "kind": "delegate",
                "query": norm.removeprefix("<delegate> ").strip(),
                "raw_text": raw_text,
                "tick_count": state["tick_count"],
                "latency_ms": latency_ms,
                "probs": probs,
            }
        clean_say = norm.removeprefix("<say>").strip() if norm.startswith("<say>") else raw_text.removeprefix(SAY_TOKEN).strip()
        return {
            "type": "tick",
            "kind": "say",
            "text": clean_say,
            "raw_text": raw_text,
            "tick_count": state["tick_count"],
            "latency_ms": latency_ms,
            "probs": probs,
        }

    @modal.asgi_app()
    def web(self):
        import numpy as np
        from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
        from fastapi.responses import FileResponse, HTMLResponse

        from competition.audio_sft.stream_compiler import native_tool_response

        api = FastAPI(title="Halo Gemma-4 12B Voice Stream Demo")

        @api.get("/")
        async def index() -> HTMLResponse:
            return HTMLResponse(HTML_PAGE)

        @api.get("/examples")
        async def list_examples() -> list[dict[str, Any]]:
            return [
                {"id": v["id"], "label": v["label"], "desc": v["desc"], "bg": v["bg"]}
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
                "model": "dpo_halo_v9b",
                "wait_token": WAIT_TOKEN,
                "say_token": SAY_TOKEN,
                "tick_ms": 200,
            }

        @api.websocket("/ws")
        async def ws_endpoint(ws: WebSocket) -> None:
            await ws.accept()
            state = self._new_state()
            try:
                while True:
                    msg = await ws.receive()
                    if msg["type"] == "websocket.disconnect":
                        break
                    if msg.get("text") is not None:
                        payload = json.loads(msg["text"])
                        ptype = payload.get("type")
                        if ptype == "reset":
                            state = self._new_state()
                            await ws.send_json({"type": "reset_ok"})
                        elif ptype == "inject_tool_response":
                            req_id = re.sub(r"[^a-zA-Z0-9_-]", "", str(payload.get("request_id", "r1"))) or "r1"
                            res_text = str(payload.get("result", "")).replace("<", "").replace("\n", " ").strip()
                            if res_text:
                                state["pending_bg"].append(native_tool_response(req_id, res_text))
                                await ws.send_json({"type": "tool_queued", "request_id": req_id, "result": res_text})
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
                    await ws.send_json(resp)
            except WebSocketDisconnect:
                pass

        return api
