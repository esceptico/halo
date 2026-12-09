"""Live 200 ms streaming browser voice demo for Halo Gemma-4 12B (`v10b-grpo`) on Modal H100.

Trained via native Halo SFT + native Halo on-policy Audio-Stream GRPO RL (no DPO) on real human & natural duplex audio.
Deploy with a persistent URL (scales to zero after 10 min idle):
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
MODEL_TAG = "v10b_grpo"
V10B_ADAPTERS = [
    "/mnt/data/halo_audio_v5/checkpoints/gemma4-12b-audio-v10-warmup",
    "/mnt/data/halo_audio_v5/checkpoints/gemma4-12b-audio-v10-sft",
    "/mnt/data/halo_audio_v5b/checkpoints/gemma4-12b-audio-v10b-sft",
    "/mnt/data/halo_audio_v5b/checkpoints/gemma4-12b-audio-v10b-grpo",
]

DEFAULT_SYSTEM_PROMPT = (
    "Listen continuously. Emit <wait> during silence, ambient noise, pauses, side-talk, or while the user is still speaking. "
    "Emit <say> followed by a concise natural answer when addressed and the user has finished a turn. "
    "Call a declared tool only when needed, and use only matching live tool responses."
)

TRANSLATE_SYSTEM_TEMPLATE = (
    "Listen continuously to English speech and translate it live into {lang}. "
    "Emit <wait> during silence or incomplete phrases. "
    "Emit <say> followed by the concise {lang} translation as soon as each clause or sentence is complete."
)

MODES: dict[str, dict[str, Any]] = {
    "assistant": {
        "label": "Voice Assistant",
        "system_prompt": DEFAULT_SYSTEM_PROMPT,
        "tool_declarations": None,
    },
    "translate_es": {
        "label": "Live Translate (EN -> ES)",
        "system_prompt": TRANSLATE_SYSTEM_TEMPLATE.format(lang="Spanish"),
        "tool_declarations": [],
    },
    "translate_ru": {
        "label": "Live Translate (EN -> RU)",
        "system_prompt": TRANSLATE_SYSTEM_TEMPLATE.format(lang="Russian"),
        "tool_declarations": [],
    },
    "translate_fr": {
        "label": "Live Translate (EN -> FR)",
        "system_prompt": TRANSLATE_SYSTEM_TEMPLATE.format(lang="French"),
        "tool_declarations": [],
    },
}

_ASSIGN_DEPT_TOOLS = [
    '<|tool>declaration:assign_to_department{description:<|"|>Execute assign to department.<|"|>,parameters:{properties:{department:{description:<|"|>The department parameter.<|"|>,type:<|"|>STRING<|"|>},user_id:{description:<|"|>The user id parameter.<|"|>,type:<|"|>STRING<|"|>}},required:[<|"|>department<|"|>,<|"|>user_id<|"|>],type:<|"|>OBJECT<|"|>}}<tool|>',
    '<|tool>declaration:add_venmo_payment_method{description:<|"|>Execute add venmo payment method.<|"|>,parameters:{properties:{details:{description:<|"|>The details parameter.<|"|>,type:<|"|>STRING<|"|>},payment_method_type:{description:<|"|>The payment method type parameter.<|"|>,type:<|"|>STRING<|"|>}},required:[<|"|>details<|"|>,<|"|>payment_method_type<|"|>],type:<|"|>OBJECT<|"|>}}<tool|>',
    '<|tool>declaration:dataSorter_sortEntries{description:<|"|>Execute dataSorter sortEntries.<|"|>,parameters:{properties:{sortCriteria:{description:<|"|>The sortCriteria parameter.<|"|>,type:<|"|>ARRAY<|"|>}},required:[<|"|>sortCriteria<|"|>],type:<|"|>OBJECT<|"|>}}<tool|>',
]

# 100% real human & natural duplex held-out clips from halo_audio_v5 eval splits (zero robotic TTS!)
PRESET_EXAMPLES: dict[str, dict[str, Any]] = {
    "emilia_qa": {
        "id": "emilia_qa",
        "label": "Natural QA (9.2s)",
        "desc": "EmiliaDuplex official held_out: asks if redwood trees change color in fall; answers right after speech (~4.4s) and stays silent through trailing silence.",
        "wav_path": "/mnt/data/halo_audio_v5/wavs/emilia_eval/emilia_qa_eval_p0000.wav",
        "mode": "assistant",
        "tool_declarations": None,
        "bg": [],
    },
    "perit_2turn": {
        "id": "perit_2turn",
        "label": "Real Human 2-Turn Call (27.4s)",
        "desc": "Perit unseen speaker pair (Amanda_Heather): genuine human multi-turn phone dialogue with natural turn-taking.",
        "wav_path": "/mnt/data/halo_audio_v5/wavs/perit_eval/perit_eval_08_p003.wav",
        "mode": "assistant",
        "tool_declarations": None,
        "bg": [],
    },
    "native_tool": {
        "id": "native_tool",
        "label": "Native Tool + Weave (14.4s)",
        "desc": "EmiliaDuplex held_out native multi-tool: emits call:assign_to_department, receives live <|tool_response>, and weaves confirmation into speech.",
        "wav_path": "/mnt/data/halo_audio_v5/wavs/tool_eval/emilia_tool_eval_0006.wav",
        "mode": "assistant",
        "tool_declarations": _ASSIGN_DEPT_TOOLS,
        "bg": [
            {
                "tick": 50,
                "raw_response": '<|tool_response>response:assign_to_department{department:<|"|>finance<|"|>,status:<|"|>assigned<|"|>,user_id:<|"|>JQA78Y<|"|>}<tool_response|>',
                "display": "assign_to_department -> {user_id: JQA78Y, department: finance, status: assigned}",
            }
        ],
    },
    "translate_es": {
        "id": "translate_es",
        "label": "Live Translate EN->ES (10.4s)",
        "desc": "Real human LibriSpeech test speaker streamed in Live Translate (EN -> ES) mode: emits incremental Spanish translations.",
        "wav_path": "/mnt/data/halo_audio_v5/wavs/ls_eval/ls_neg_eval_0000.wav",
        "mode": "translate_es",
        "tool_declarations": [],
        "bg": [],
    },
    "restraint_speech": {
        "id": "restraint_speech",
        "label": "Restraint: Real Speech + Silence (13.2s)",
        "desc": "Real human LibriSpeech narration followed by silence: expects 0 false triggers across the entire clip.",
        "wav_path": "/mnt/data/halo_audio_v5/wavs/ls_eval/ls_neg_eval_0001.wav",
        "mode": "assistant",
        "tool_declarations": None,
        "bg": [],
    },
    "silence_30s": {
        "id": "silence_30s",
        "label": "Open-Mic: 30s Pure Silence",
        "desc": "150 ticks (30.0s) of pure digital silence: expects 0 false triggers (<unused0> on every tick).",
        "wav_path": "/mnt/data/halo_audio_v5/wavs/open_mic/om_pure_sil_30s_00.wav",
        "mode": "assistant",
        "tool_declarations": None,
        "bg": [],
    },
    "room_noise_30s": {
        "id": "room_noise_30s",
        "label": "Open-Mic: 30s Room Noise",
        "desc": "150 ticks (30.0s) of unseen ambient room noise: expects 0 false triggers (<unused0> on every tick).",
        "wav_path": "/mnt/data/halo_audio_v5/wavs/open_mic/om_room_noise_30s_05.wav",
        "mode": "assistant",
        "tool_declarations": None,
        "bg": [],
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
<title>Halo Gemma-4 12B Full-Duplex Voice Stream (v10b-grpo)</title>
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
  <h1>Halo Gemma-4 12B Continuous Full-Duplex Audio (v10b-grpo)</h1>
  <div class="sub">200 ms raw-audio ticks, native Halo SFT + on-policy Audio-Stream GRPO RL (no DPO), real-audio + noise-floor-invariant turn-taking, native multi-tool calling, live translation. Persistent 120s KV-cache on H100.</div>

  <div class="card">
    <div class="row">
      <button id="btnStart">Start Listening</button>
      <button id="btnStop" class="stop" disabled>Stop</button>
      <button id="btnReset" class="secondary">Reset Stream</button>
      <select id="modeSelect" title="Live Mic Mode">
        <option value="assistant">Mode: Voice Assistant</option>
        <option value="translate_es">Mode: Live Translate (EN -&gt; ES)</option>
        <option value="translate_ru">Mode: Live Translate (EN -&gt; RU)</option>
        <option value="translate_fr">Mode: Live Translate (EN -&gt; FR)</option>
      </select>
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
      <li><b>Direct QA:</b> Ask a natural question at normal room volume. Model holds silence while you talk, answers once after you finish, then stays silent.</li>
      <li><b>Live translation:</b> Switch Mode to <i>Live Translate (EN -&gt; ES / RU / FR)</i> and speak naturally in English.</li>
      <li><b>Delegate + tool weaving:</b> Ask it to look something up in the background, then inject a live <code>&lt;|tool_response&gt;</code> above.</li>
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

async function startListening() {
  stopListening(true);
  $("btnStart").disabled = true;
  setStatus("connecting...");
  const proto = location.protocol === "https:" ? "wss:" : "ws:";
  ws = new WebSocket(`${proto}//${location.host}/ws`);
  ws.binaryType = "arraybuffer";
  attachWsHandlers(ws);

  ws.onopen = async () => {
    ws.send(JSON.stringify({ type: "configure", mode: $("modeSelect").value }));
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
    if (d.type === "reset_ok" || d.type === "configured") {
      $("ticks").innerHTML = "";
      $("clock").textContent = "0.0s | 0 ticks";
      appendFeed("tool", "SYSTEM", d.type === "configured" ? `Mode set: ${d.mode}` : "Stream KV-cache reset.");
      return;
    }
    if (d.type === "tool_queued") {
      appendFeed("tool", `TOOL RESPONSE (${d.request_id || "live"})`, d.result);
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
    ws.send(JSON.stringify({ type: "configure", mode: ex.mode || "assistant", preset_id: ex.id }));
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
    ws.send(JSON.stringify({ type: "configure", mode: $("modeSelect").value }));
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
$("modeSelect").onchange = () => { if (ws && ws.readyState === WebSocket.OPEN) resetStream(); };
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
        self.build_stream_prefix_ids = build_stream_prefix_ids
        self.audio_token_id = AUDIO_TOKEN_ID
        self.audio_tokens_per_tick = AUDIO_TOKENS_PER_TICK
        self.gpu_lock = asyncio.Lock()

        # Pre-cache default mode prefix and warm up CUDA kernels on 1 dummy 200ms silence tick
        dummy = np.zeros(3200, dtype=np.float32)
        state = self._new_state(mode="assistant")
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

    def _new_state(self, *, mode: str = "assistant", preset_id: str | None = None) -> dict[str, Any]:
        mode_cfg = MODES.get(mode, MODES["assistant"])
        sys_prompt = mode_cfg["system_prompt"]
        tool_decls = mode_cfg["tool_declarations"]
        if preset_id and preset_id in PRESET_EXAMPLES:
            ex = PRESET_EXAMPLES[preset_id]
            ex_mode = MODES.get(ex.get("mode", "assistant"), MODES["assistant"])
            sys_prompt = ex_mode["system_prompt"]
            tool_decls = ex.get("tool_declarations", ex_mode["tool_declarations"])
        prefix_ids = self._get_prefix_ids(sys_prompt, tool_decls)
        return {
            "mode": mode,
            "prefix_ids": prefix_ids,
            "past_kv": None,
            "pending_tokens": list(prefix_ids),
            "pending_bg": [],
            "tick_count": 0,
        }

    def _step_tick_sync(self, state: dict[str, Any], pcm_f32: Any, max_new_tokens: int = 128) -> dict[str, Any]:
        import torch

        from halo.data.audio_stream_rewards import parse_stream_actions

        t0 = time.monotonic()
        device = "cuda:0"
        fe = self.processor.feature_extractor
        tok = self.processor.tokenizer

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
            "probs": probs,
        }

    @modal.asgi_app()
    def web(self):
        import numpy as np
        from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
        from fastapi.responses import FileResponse, HTMLResponse

        from competition.audio_sft.stream_compiler import native_tool_response

        api = FastAPI(title="Halo Gemma-4 12B Voice Stream Demo (v10b-grpo)")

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
                    "mode": v.get("mode", "assistant"),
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
                "modes": list(MODES.keys()),
                "n_presets": len(PRESET_EXAMPLES),
            }

        @api.websocket("/ws")
        async def ws_endpoint(ws: WebSocket) -> None:
            await ws.accept()
            state = self._new_state(mode="assistant")
            try:
                while True:
                    msg = await ws.receive()
                    if msg["type"] == "websocket.disconnect":
                        break
                    if msg.get("text") is not None:
                        payload = json.loads(msg["text"])
                        ptype = payload.get("type")
                        if ptype == "reset":
                            state = self._new_state(mode=state["mode"])
                            await ws.send_json({"type": "reset_ok"})
                        elif ptype == "configure":
                            req_mode = str(payload.get("mode", "assistant"))
                            preset_id = payload.get("preset_id")
                            state = self._new_state(mode=req_mode, preset_id=preset_id)
                            await ws.send_json({"type": "configured", "mode": req_mode})
                        elif ptype == "inject_raw_tool_response":
                            raw_resp = str(payload.get("raw_response", "")).strip()
                            disp = str(payload.get("display", raw_resp)).strip()
                            if raw_resp:
                                state["pending_bg"].append(raw_resp)
                                await ws.send_json({"type": "tool_queued", "request_id": "native", "result": disp})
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
