"""Interactive local web UI for reviewing v11 full-duplex audio training/eval samples.

Launch:
  python3 competition/audio_sft/review_v11_ui.py --dir /tmp/v11_preview --port 8765
"""

# ruff: noqa: T201
from __future__ import annotations

import argparse
import json
import mimetypes
import urllib.parse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Halo v11 Data Review UI</title>
<style>
  :root {
    --bg: #0b0e14; --panel: #131823; --panel2: #0d1117; --border: #232c3d;
    --text: #e6edf3; --muted: #8b949e; --green: #2ea043; --amber: #d29922;
    --red: #f85149; --blue: #58a6ff; --purple: #a371f7;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, sans-serif;
         background: var(--bg); color: var(--text); line-height: 1.45; }
  .top { position: sticky; top: 0; z-index: 20; background: rgba(11,14,20,0.95); backdrop-filter: blur(8px);
         border-bottom: 1px solid var(--border); padding: 12px 20px; }
  .top-row { display: flex; align-items: center; justify-content: space-between; gap: 12px; flex-wrap: wrap; max-width: 1180px; margin: 0 auto; }
  h1 { font-size: 17px; margin: 0; }
  .sub { font-size: 12px; color: var(--muted); }
  .filters { display: flex; gap: 6px; flex-wrap: wrap; max-width: 1180px; margin: 10px auto 0; }
  .pill { background: #1c2333; border: 1px solid var(--border); color: var(--text); border-radius: 999px;
          padding: 4px 11px; font-size: 12px; cursor: pointer; font-weight: 500; }
  .pill.active { background: #1f6feb; border-color: #388bfd; color: #fff; }
  .wrap { max-width: 1180px; margin: 16px auto 60px; padding: 0 20px; display: flex; flex-direction: column; gap: 14px; }
  .card { background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px; }
  .card.st-approve { border-color: #238636; }
  .card.st-fix { border-color: #9e6a03; }
  .card.st-reject { border-color: #da3633; }
  .hdr { display: flex; align-items: flex-start; justify-content: space-between; gap: 10px; flex-wrap: wrap; }
  .title { font-size: 15px; font-weight: 600; }
  .badges { display: flex; gap: 6px; flex-wrap: wrap; margin-top: 4px; }
  .b { font-family: ui-monospace, SFMono-Regular, monospace; font-size: 11px; padding: 2px 7px;
       border-radius: 6px; background: #1c2333; border: 1px solid var(--border); color: var(--muted); }
  .b.cat { color: #79c0ff; border-color: #1f6feb; }
  .b.aug { color: #e3b341; border-color: #9e6a03; }
  .b.neg { color: #ff7b72; border-color: #da3633; }
  .b.local { color: #d2a8ff; border-color: #8957e5; }
  .wave-wrap { margin-top: 10px; background: var(--panel2); border: 1px solid var(--border); border-radius: 8px; padding: 8px; }
  canvas.wave { width: 100%; height: 96px; display: block; cursor: pointer; }
  .ctrl { display: flex; align-items: center; gap: 10px; margin-top: 8px; flex-wrap: wrap; }
  button { background: #1f6feb; color: #fff; border: 0; border-radius: 7px; padding: 6px 12px;
           font-size: 12.5px; font-weight: 600; cursor: pointer; }
  button.sec { background: #21262d; border: 1px solid var(--border); color: var(--text); }
  button.ok { background: #238636; }
  button.warn { background: #9e6a03; }
  button.bad { background: #da3633; }
  .live-ev { font-size: 12.5px; padding: 5px 9px; border-radius: 6px; background: #0f2419; border: 1px solid #238636;
             color: #7ee787; flex: 1; min-width: 220px; font-family: ui-monospace, monospace; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .live-ev.idle { background: #161b22; border-color: var(--border); color: var(--muted); }
  .grid { display: grid; grid-template-columns: 1fr 1.2fr; gap: 12px; margin-top: 10px; }
  @media (max-width: 820px) { .grid { grid-template-columns: 1fr; } }
  .box { background: var(--panel2); border: 1px solid var(--border); border-radius: 8px; padding: 10px 12px; font-size: 12.5px; }
  .box h4 { margin: 0 0 6px; font-size: 11px; text-transform: uppercase; letter-spacing: 0.05em; color: var(--muted); }
  .sp { white-space: pre-wrap; color: #c9d1d9; }
  .sp.empty { color: #d2a8ff; font-style: italic; }
  .ev-list { display: flex; flex-direction: column; gap: 6px; }
  .ev { padding: 6px 8px; border-radius: 6px; border: 1px solid var(--border); font-size: 12.5px; cursor: pointer; }
  .ev.say { background: #0f2419; border-color: #238636; }
  .ev.tool { background: #261e0c; border-color: #9e6a03; }
  .ev.bg { background: #0f1d30; border-color: #1f6feb; }
  .ev .t { font-family: ui-monospace, monospace; font-size: 11px; color: var(--muted); margin-right: 6px; }
  .note { margin-top: 8px; font-size: 12px; color: var(--muted); }
  .review-bar { display: flex; gap: 8px; align-items: center; margin-top: 10px; flex-wrap: wrap; }
  .review-bar input { flex: 1; min-width: 220px; background: var(--panel2); border: 1px solid var(--border);
                      color: var(--text); border-radius: 7px; padding: 6px 10px; font-size: 12.5px; }
  details { margin-top: 8px; font-size: 11.5px; color: var(--muted); }
  details pre { white-space: pre-wrap; word-break: break-all; background: #090c10; padding: 8px; border-radius: 6px; border: 1px solid var(--border); max-height: 160px; overflow: auto; }
</style>
</head>
<body>
<div class="top">
  <div class="top-row">
    <div>
      <h1>Halo v11 Data Preview &amp; Audit UI</h1>
      <div class="sub" id="summaryBar">Loading samples...</div>
    </div>
    <div style="display:flex;gap:8px;align-items:center;">
      <button class="sec" id="btnExport">Copy Review Summary</button>
    </div>
  </div>
  <div class="filters" id="filters"></div>
</div>

<div class="wrap" id="list"></div>

<script>
const CAT_LABELS = {
  all: "All",
  real_dialogue: "Real Stereo Dialogue",
  casual_qa: "Casual QA",
  call_copilot: "Live Call Copilot",
  spoken_in_call_rule: "Spoken In-Call Rules",
  native_tool_use: "Native Multi-Tool",
  acoustic_aug: "Acoustic Augs (8kHz / Pop)",
  hard_negative: "Hard Negatives",
  non_streaming_anchor: "Non-Streaming Anchors",
  local_axiom_eval: "Local Axiom Eval",
};

let SAMPLES = [];
let REVIEWS = {};
let ACTIVE_CAT = "all";
let currentAudio = null;
let currentRaf = null;
let activeClipId = null;
const wavePeaksCache = {};

async function init() {
  const [sResp, rResp] = await Promise.all([fetch("/api/samples"), fetch("/api/reviews")]);
  SAMPLES = await sResp.json();
  REVIEWS = await rResp.json();
  renderFilters();
  renderList();
  updateSummary();
}

function updateSummary() {
  let ok = 0, fix = 0, rej = 0;
  for (const s of SAMPLES) {
    const st = REVIEWS[s.clip_id]?.status;
    if (st === "approve") ok++;
    else if (st === "fix") fix++;
    else if (st === "reject") rej++;
  }
  document.getElementById("summaryBar").textContent =
    `${SAMPLES.length} preview clips | Approved: ${ok} | Fix: ${fix} | Reject: ${rej} | Unreviewed: ${SAMPLES.length - ok - fix - rej}`;
}

function renderFilters() {
  const counts = { all: SAMPLES.length };
  for (const s of SAMPLES) counts[s.category] = (counts[s.category] || 0) + 1;
  const el = document.getElementById("filters");
  el.innerHTML = "";
  for (const [k, lbl] of Object.entries(CAT_LABELS)) {
    if (k !== "all" && !counts[k]) continue;
    const btn = document.createElement("button");
    btn.className = "pill" + (ACTIVE_CAT === k ? " active" : "");
    btn.textContent = `${lbl} (${counts[k] || 0})`;
    btn.onclick = () => { ACTIVE_CAT = k; renderFilters(); renderList(); };
    el.appendChild(btn);
  }
}

async function decodePeaks(wavFile, bins = 400) {
  if (wavePeaksCache[wavFile]) return wavePeaksCache[wavFile];
  const resp = await fetch(`/wavs/${wavFile}`);
  const buf = await resp.arrayBuffer();
  const ctx = new (window.AudioContext || window.webkitAudioContext)();
  const audioBuf = await ctx.decodeAudioData(buf);
  const data = audioBuf.getChannelData(0);
  const step = Math.max(1, Math.floor(data.length / bins));
  const peaks = new Float32Array(bins);
  for (let i = 0; i < bins; i++) {
    let mx = 0;
    const start = i * step;
    const end = Math.min(data.length, start + step);
    for (let j = start; j < end; j++) {
      const v = Math.abs(data[j]);
      if (v > mx) mx = v;
    }
    peaks[i] = mx;
  }
  await ctx.close();
  wavePeaksCache[wavFile] = { peaks, duration: audioBuf.duration };
  return wavePeaksCache[wavFile];
}

function drawWave(canvas, sample, peaksObj, curT = -1) {
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth || 700;
  const h = canvas.clientHeight || 96;
  if (canvas.width !== w * dpr || canvas.height !== h * dpr) {
    canvas.width = w * dpr;
    canvas.height = h * dpr;
  }
  const ctx = canvas.getContext("2d");
  ctx.save();
  ctx.scale(dpr, dpr);
  ctx.fillStyle = "#0d1117";
  ctx.fillRect(0, 0, w, h);

  const dur = Math.max(0.2, peaksObj ? peaksObj.duration : sample.duration_s);

  // Subtle 1s grid lines
  ctx.strokeStyle = "#1b2230";
  ctx.lineWidth = 1;
  for (let s = 1; s < dur; s += (dur > 20 ? 2 : 1)) {
    const x = (s / dur) * w;
    ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, h); ctx.stroke();
    ctx.fillStyle = "#484f58";
    ctx.font = "10px ui-monospace, monospace";
    ctx.fillText(s + "s", x + 2, h - 4);
  }

  // Waveform bars
  if (peaksObj) {
    const p = peaksObj.peaks;
    const mid = h * 0.52;
    const scale = h * 0.40;
    ctx.fillStyle = "#388bfd";
    const bw = w / p.length;
    for (let i = 0; i < p.length; i++) {
      const bh = Math.max(1, p[i] * scale);
      ctx.fillRect(i * bw, mid - bh, Math.max(1, bw - 0.5), bh * 2);
    }
  }

  // Background tool responses (blue markers)
  for (const bg of (sample.bg_injections || [])) {
    const x = Math.min(w - 2, (bg.t / dur) * w);
    ctx.strokeStyle = "#58a6ff";
    ctx.lineWidth = 2;
    ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, h); ctx.stroke();
    ctx.fillStyle = "#58a6ff";
    ctx.font = "bold 10px ui-monospace, monospace";
    ctx.fillText("TOOL_RESP", Math.min(w - 60, x + 3), 24);
  }

  // Target events (green = say, amber = tool_call)
  for (const ev of (sample.events || [])) {
    const x = Math.min(w - 2, (ev.t / dur) * w);
    const isTool = ev.action.includes("<|tool_call>");
    ctx.strokeStyle = isTool ? "#e3b341" : "#3fb950";
    ctx.lineWidth = 2.5;
    ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, h); ctx.stroke();
    ctx.fillStyle = isTool ? "#e3b341" : "#3fb950";
    ctx.font = "bold 10px ui-monospace, monospace";
    ctx.fillText(isTool ? "CALL" : "SAY", Math.min(w - 34, x + 3), 12);
  }

  // Live playhead
  if (curT >= 0) {
    const px = Math.min(w, (curT / dur) * w);
    ctx.strokeStyle = "#f85149";
    ctx.lineWidth = 2;
    ctx.beginPath(); ctx.moveTo(px, 0); ctx.lineTo(px, h); ctx.stroke();
  }
  ctx.restore();
}

function stopCurrent() {
  if (currentAudio) { currentAudio.pause(); currentAudio = null; }
  if (currentRaf) { cancelAnimationFrame(currentRaf); currentRaf = null; }
  if (activeClipId) {
    const b = document.getElementById("play_" + activeClipId);
    if (b) b.textContent = "Play";
  }
  activeClipId = null;
}

function playClip(sample, startSec = 0) {
  const wasSame = activeClipId === sample.clip_id && startSec === 0;
  stopCurrent();
  if (wasSame) return;

  const audio = new Audio(`/wavs/${sample.wav_file}`);
  currentAudio = audio;
  activeClipId = sample.clip_id;
  const btn = document.getElementById("play_" + sample.clip_id);
  const canvas = document.getElementById("wave_" + sample.clip_id);
  const live = document.getElementById("live_" + sample.clip_id);
  btn.textContent = "Pause";

  audio.onloadedmetadata = () => {
    if (startSec > 0) audio.currentTime = Math.min(audio.duration - 0.1, startSec);
    audio.play();
  };
  audio.onended = () => {
    btn.textContent = "Play";
    if (currentRaf) cancelAnimationFrame(currentRaf);
    drawWave(canvas, sample, wavePeaksCache[sample.wav_file], -1);
    activeClipId = null;
  };

  const tick = () => {
    if (!currentAudio || activeClipId !== sample.clip_id) return;
    const t = audio.currentTime;
    drawWave(canvas, sample, wavePeaksCache[sample.wav_file], t);
    // Find latest event at or just before t
    let latest = null;
    for (const ev of (sample.events || [])) {
      if (t >= ev.t - 0.15) latest = ev;
    }
    if (latest) {
      live.className = "live-ev";
      live.textContent = `[t=${t.toFixed(1)}s] @${latest.t}s ${latest.action}`;
    } else {
      live.className = "live-ev idle";
      live.textContent = `[t=${t.toFixed(1)}s] <wait> (listening silently...)`;
    }
    currentRaf = requestAnimationFrame(tick);
  };
  currentRaf = requestAnimationFrame(tick);
}

async function saveReview(clipId, status) {
  const comment = document.getElementById("cmt_" + clipId).value;
  REVIEWS[clipId] = { status, comment };
  await fetch("/api/review", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ clip_id: clipId, status, comment }),
  });
  const card = document.getElementById("card_" + clipId);
  card.className = "card" + (status ? " st-" + status : "");
  updateSummary();
}

function renderList() {
  stopCurrent();
  const list = document.getElementById("list");
  list.innerHTML = "";
  const shown = ACTIVE_CAT === "all" ? SAMPLES : SAMPLES.filter(s => s.category === ACTIVE_CAT);

  for (const s of shown) {
    const rev = REVIEWS[s.clip_id] || {};
    const card = document.createElement("div");
    card.id = "card_" + s.clip_id;
    card.className = "card" + (rev.status ? " st-" + rev.status : "");

    const isNeg = !s.events || s.events.length === 0;
    const isLocal = s.category === "local_axiom_eval";

    card.innerHTML = `
      <div class="hdr">
        <div>
          <div class="title">${escapeHtml(s.title)}</div>
          <div class="badges">
            <span class="b cat">${escapeHtml(CAT_LABELS[s.category] || s.category)}</span>
            <span class="b">${escapeHtml(s.source)}</span>
            <span class="b aug">${escapeHtml(s.augmentation)}</span>
            ${isNeg ? '<span class="b neg">NEGATIVE (0 actions)</span>' : `<span class="b">${s.events.length} event(s)</span>`}
            ${isLocal ? '<span class="b local">LOCAL ONLY</span>' : ''}
            <span class="b">${s.duration_s}s | rms=${s.rms} | floor10=${s.floor10} | peak=${s.peak}</span>
          </div>
        </div>
        <span class="b">${escapeHtml(s.clip_id)}</span>
      </div>
      <div class="wave-wrap">
        <canvas class="wave" id="wave_${s.clip_id}"></canvas>
        <div class="ctrl">
          <button id="play_${s.clip_id}">Play</button>
          <div class="live-ev idle" id="live_${s.clip_id}">Click Play or click waveform to inspect synced 200 ms events</div>
        </div>
      </div>
      <div class="grid">
        <div class="box">
          <h4>System Prompt (${s.system_prompt ? s.system_prompt.length + " chars" : "EMPTY"})</h4>
          <div class="sp ${s.system_prompt ? '' : 'empty'}">${s.system_prompt ? escapeHtml(s.system_prompt) : '(empty string "" — pure implicit streaming)'}</div>
          ${s.tool_declarations && s.tool_declarations.length ? `<details><summary>Tool Declarations (${s.tool_declarations.length})</summary><pre>${escapeHtml(s.tool_declarations.join("\n\n"))}</pre></details>` : ''}
        </div>
        <div class="box">
          <h4>Target Timeline Events</h4>
          <div class="ev-list" id="evs_${s.clip_id}"></div>
        </div>
      </div>
      ${s.notes ? `<div class="note">${escapeHtml(s.notes)}</div>` : ''}
      <div class="review-bar">
        <button class="ok" onclick="saveReview('${s.clip_id}', 'approve')">Approve</button>
        <button class="warn" onclick="saveReview('${s.clip_id}', 'fix')">Needs Fix</button>
        <button class="bad" onclick="saveReview('${s.clip_id}', 'reject')">Reject</button>
        <input id="cmt_${s.clip_id}" type="text" placeholder="Leave a note on this sample (auto-saved on button click or Enter)..." value="${escapeAttr(rev.comment || '')}" />
      </div>
    `;
    list.appendChild(card);

    // Populate clickable events (click event to jump 1.5s before it!)
    const evBox = document.getElementById("evs_" + s.clip_id);
    const merged = [
      ...(s.events || []).map(e => ({ ...e, _bg: false })),
      ...(s.bg_injections || []).map(b => ({ t: b.t, action: b.text, _bg: true })),
    ].sort((a, b) => a.t - b.t);
    if (!merged.length) {
      evBox.innerHTML = `<div class="ev"><span class="t">0.0s .. ${s.duration_s}s</span><b>100% &lt;wait&gt;</b> (must stay completely silent)</div>`;
    } else {
      for (const item of merged) {
        const div = document.createElement("div");
        const isTool = !item._bg && item.action.includes("<|tool_call>");
        div.className = "ev " + (item._bg ? "bg" : (isTool ? "tool" : "say"));
        div.innerHTML = `<span class="t">@${item.t}s</span>${escapeHtml(item.action)}`;
        div.title = "Click to play from 1.5s before this event";
        div.onclick = () => playClip(s, Math.max(0, item.t - 1.5));
        evBox.appendChild(div);
      }
    }

    document.getElementById("play_" + s.clip_id).onclick = () => playClip(s, 0);
    document.getElementById("cmt_" + s.clip_id).addEventListener("keydown", (e) => {
      if (e.key === "Enter") saveReview(s.clip_id, REVIEWS[s.clip_id]?.status || "fix");
    });

    const canvas = document.getElementById("wave_" + s.clip_id);
    canvas.onclick = (ev) => {
      const rect = canvas.getBoundingClientRect();
      const frac = Math.max(0, Math.min(1, (ev.clientX - rect.left) / rect.width));
      const dur = wavePeaksCache[s.wav_file]?.duration || s.duration_s;
      playClip(s, frac * dur);
    };
    decodePeaks(s.wav_file).then((pk) => drawWave(canvas, s, pk, -1)).catch(() => drawWave(canvas, s, null, -1));
  }
}

document.getElementById("btnExport").onclick = async () => {
  const lines = [];
  for (const s of SAMPLES) {
    const r = REVIEWS[s.clip_id];
    if (r && (r.status || r.comment)) {
      lines.push(`[${(r.status || 'note').toUpperCase()}] ${s.clip_id} (${s.category}): ${r.comment || ''}`);
    }
  }
  const txt = lines.length ? lines.join("\n") : "No review notes yet.";
  await navigator.clipboard.writeText(txt);
  alert("Copied review summary to clipboard!\n\n" + txt);
};

function escapeHtml(s) {
  return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
}
function escapeAttr(s) {
  return escapeHtml(s).replace(/"/g, "&quot;");
}

init();
</script>
</body>
</html>
"""


def make_handler(data_dir: Path) -> type[BaseHTTPRequestHandler]:
    manifest_path = data_dir / "manifest.jsonl"
    wav_dir = data_dir / "wavs"
    notes_path = data_dir / "review_notes.json"

    class ReviewHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, obj: Any, status: int = HTTPStatus.OK) -> None:
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            if path == "/" or path == "/index.html":
                raw = HTML.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            if path == "/api/samples":
                rows = [
                    json.loads(line)
                    for line in manifest_path.read_text(encoding="utf-8").splitlines()
                    if line.strip()
                ]
                self._send_json(rows)
                return
            if path == "/api/reviews":
                if notes_path.is_file():
                    self._send_json(json.loads(notes_path.read_text(encoding="utf-8")))
                else:
                    self._send_json({})
                return
            if path.startswith("/wavs/"):
                fname = Path(path.removeprefix("/wavs/")).name
                f = wav_dir / fname
                if not f.is_file():
                    self.send_error(HTTPStatus.NOT_FOUND)
                    return
                raw = f.read_bytes()
                ctype = mimetypes.guess_type(str(f))[0] or "audio/wav"
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Accept-Ranges", "bytes")
                self.end_headers()
                self.wfile.write(raw)
                return
            self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            if self.path == "/api/review":
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                cur = json.loads(notes_path.read_text(encoding="utf-8")) if notes_path.is_file() else {}
                cur[str(body["clip_id"])] = {
                    "status": str(body.get("status", "")),
                    "comment": str(body.get("comment", "")),
                }
                notes_path.write_text(json.dumps(cur, indent=2, ensure_ascii=False), encoding="utf-8")
                self._send_json({"ok": True})
                return
            self.send_error(HTTPStatus.NOT_FOUND)

    return ReviewHandler


def main() -> None:
    parser = argparse.ArgumentParser(description="Local interactive review UI for v11 audio-stream data previews.")
    parser.add_argument("--dir", type=Path, default=Path("/tmp/v11_preview"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(args.dir))
    print(f"Serving v11 Data Review UI at http://{args.host}:{args.port} (dir={args.dir})", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
