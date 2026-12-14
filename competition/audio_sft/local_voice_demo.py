"""Standalone single-GPU interactive demo and WAV streamer for Gemma-4 12B voice-to-text interaction.

Runs inside stock Halo Docker (`public.ecr.aws/whitecircle/halo:hopper-1.3.0`) on 1 GPU with zero Modal
dependency. Supports two modes:

1. Stream a local WAV file in 200 ms steps:
   python competition/audio_sft/local_voice_demo.py \
     --adapter esceptico/gemma-4-12b-voice-interaction \
     --wav path/to/clip.wav

2. Start a live browser microphone server (WebSocket + optional OpenRouter/OpenAI background worker):
   python competition/audio_sft/local_voice_demo.py \
     --adapter esceptico/gemma-4-12b-voice-interaction \
     --serve --host 0.0.0.0 --port 8000
"""

# ruff: noqa: PLC0415, T201
from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import math
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

SAMPLE_RATE = 16_000
SAMPLES_PER_TICK = 3_200
WAIT_TOKEN = "<unused0>"
SAY_TOKEN = "<unused1>"
DEFAULT_SYSTEM_PROMPT = "You are a helpful, natural real-time voice assistant."
SINGLE_DELEGATE_DECL = (
    '<|tool>declaration:delegate{description:<|"|>Start, update, or cancel background work.<|"|>,'
    'parameters:{properties:{query:{description:<|"|>The background request, including any update or '
    'cancellation.<|"|>,type:<|"|>STRING<|"|>}},required:[<|"|>query<|"|>],type:<|"|>OBJECT<|"|>}}<tool|>'
)


def call_background_worker(query: str) -> str:
    """Call OpenRouter or OpenAI for background delegate queries, falling back to a stub if no key is set."""
    openrouter_key = os.getenv("OPENROUTER_API_KEY", "").strip()
    openai_key = os.getenv("OPENAI_API_KEY", "").strip()
    if openrouter_key:
        url = "https://openrouter.ai/api/v1/chat/completions"
        api_key = openrouter_key
        model = os.getenv("HALO_WORKER_MODEL", "openai/gpt-5.4-mini:online")
        payload: dict[str, Any] = {
            "model": model,
            "max_tokens": 120,
            "messages": [
                {
                    "role": "system",
                    "content": "Answer in 1-2 short plain sentences with concrete facts. No markdown or URLs.",
                },
                {"role": "user", "content": query},
            ],
        }
    elif openai_key:
        url = "https://api.openai.com/v1/chat/completions"
        api_key = openai_key
        model = os.getenv("HALO_WORKER_MODEL", "gpt-5.4-mini")
        payload = {
            "model": model,
            "max_completion_tokens": 120,
            "messages": [
                {
                    "role": "system",
                    "content": "Answer in 1-2 short plain sentences with concrete facts. No markdown or URLs.",
                },
                {"role": "user", "content": query},
            ],
        }
    else:
        return f"Background worker stub (set OPENROUTER_API_KEY or OPENAI_API_KEY for live answers) for: {query}"

    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return str(data["choices"][0]["message"]["content"]).strip()
    except (urllib.error.URLError, TimeoutError, KeyError, IndexError, json.JSONDecodeError) as exc:
        return f"Background lookup failed ({exc})."


class LiveStreamSession:
    """Single-conversation incremental KV-cache 200 ms audio stream state."""

    def __init__(self, model: Any, processor: Any, system_prompt: str = DEFAULT_SYSTEM_PROMPT) -> None:
        from halo.data.audio_stream import (
            AUDIO_TOKEN_ID,
            AUDIO_TOKENS_PER_TICK,
            build_stream_prefix_ids,
            resolve_dpo_decision_ids,
        )

        self.model = model
        self.processor = processor
        self.device = next(model.parameters()).device
        self.fe = processor.feature_extractor
        self.tok = processor.tokenizer
        self.audio_token_id = AUDIO_TOKEN_ID
        self.audio_tokens_per_tick = AUDIO_TOKENS_PER_TICK
        self.wait_id, self.nl_id, self.say_id, self.call_id = resolve_dpo_decision_ids(
            self.tok, wait_token=WAIT_TOKEN, say_token=SAY_TOKEN
        )
        raw_eos = getattr(model.generation_config, "eos_token_id", None) or self.tok.eos_token_id
        self.eos_ids = set(raw_eos) if isinstance(raw_eos, (list, tuple, set)) else {int(raw_eos)}
        self.pending_tokens = list(
            build_stream_prefix_ids(
                processor,
                system_prompt,
                native=True,
                single_tool=True,
                tool_declarations=[SINGLE_DELEGATE_DECL],
                wait_token=WAIT_TOKEN,
                say_token=SAY_TOKEN,
            )
        )
        self.pending_bg: list[str] = []
        self.past_kv = None
        self.tick = 0

    def inject_worker_result(self, result_text: str) -> None:
        from competition.audio_sft.gemma_tool_parser import format_gemma_tool_response

        self.pending_bg.append(format_gemma_tool_response("delegate", {"result": result_text}))

    def step(self, chunk_f32: Any, max_new_tokens: int = 120) -> list[dict[str, Any]]:
        import numpy as np
        import torch

        from halo.data.audio_stream_rewards import parse_stream_actions

        arr = np.asarray(chunk_f32, dtype=np.float32).reshape(-1)
        if len(arr) < SAMPLES_PER_TICK:
            arr = np.pad(arr, (0, SAMPLES_PER_TICK - len(arr)))
        elif len(arr) > SAMPLES_PER_TICK:
            arr = arr[:SAMPLES_PER_TICK]

        fe_out = self.fe([arr], sampling_rate=SAMPLE_RATE, return_tensors="pt")
        step_ids = list(self.pending_tokens) + [self.audio_token_id] * self.audio_tokens_per_tick
        self.pending_tokens = []
        if self.pending_bg:
            step_ids.extend(self.tok.encode("\n" + "\n".join(self.pending_bg) + "\n", add_special_tokens=False))
            self.pending_bg.clear()

        kw: dict[str, Any] = {
            "input_ids": torch.tensor([step_ids], dtype=torch.long, device=self.device),
            "input_features": fe_out["input_features"].to(self.device, dtype=torch.bfloat16),
            "input_features_mask": fe_out["input_features_mask"].to(self.device),
            "past_key_values": self.past_kv,
            "use_cache": True,
        }
        if self.past_kv is None:
            kw["mm_token_type_ids"] = torch.tensor(
                [[3 if tid == self.audio_token_id else 0 for tid in step_ids]], dtype=torch.long, device=self.device
            )

        t_idx = self.tick
        self.tick += 1
        with torch.inference_mode():
            out = self.model(**kw)
            self.past_kv = out.past_key_values
            next_tok = int(out.logits[0, -1].argmax().item())
            if next_tok not in (self.say_id, self.call_id):
                self.pending_tokens = [self.wait_id]
                return []

            gen_ids = [next_tok]
            stop_tok: int | None = None
            cur_tok = next_tok
            for _ in range(max_new_tokens - 1):
                if cur_tok == self.nl_id or cur_tok in self.eos_ids:
                    stop_tok = cur_tok
                    break
                step_out = self.model(
                    input_ids=torch.tensor([[cur_tok]], dtype=torch.long, device=self.device),
                    past_key_values=self.past_kv,
                    use_cache=True,
                )
                self.past_kv = step_out.past_key_values
                cur_tok = int(step_out.logits[0, -1].argmax().item())
                if cur_tok == self.nl_id or cur_tok in self.eos_ids:
                    stop_tok = cur_tok
                    break
                if cur_tok == self.wait_id:
                    stop_tok = self.nl_id
                    break
                if "\n" in self.tok.decode([cur_tok], skip_special_tokens=False):
                    gen_ids.append(cur_tok)
                    stop_tok = cur_tok
                    break
                gen_ids.append(cur_tok)
            self.pending_tokens = [stop_tok] if stop_tok is not None else [gen_ids[-1], self.nl_id]

        raw_text = self.tok.decode(gen_ids, skip_special_tokens=False)
        actions: list[dict[str, Any]] = []
        for parsed in parse_stream_actions(raw_text, tick=t_idx, wait_token=WAIT_TOKEN, say_token=SAY_TOKEN):
            actions.append(
                {
                    "tick": t_idx,
                    "t_s": round((t_idx + 1) * 0.2, 2),
                    "kind": parsed.kind,
                    "text": parsed.text,
                    "query": dict(parsed.tool_args).get("query") if parsed.kind == "tool" else None,
                }
            )
        return actions


def run_wav(model: Any, processor: Any, wav_path: str, system_prompt: str) -> None:
    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly

    pcm, sr = sf.read(wav_path, dtype="float32")
    if pcm.ndim > 1:
        pcm = pcm.mean(axis=1)
    if sr != SAMPLE_RATE:
        g = math.gcd(sr, SAMPLE_RATE)
        pcm = resample_poly(pcm, SAMPLE_RATE // g, sr // g).astype(np.float32)

    session = LiveStreamSession(model, processor, system_prompt=system_prompt)
    n_ticks = max(1, math.ceil(len(pcm) / SAMPLES_PER_TICK))
    print(f"Streaming {wav_path} ({n_ticks * 0.2:.1f}s, {n_ticks} ticks)...", flush=True)
    for t in range(n_ticks):
        chunk = pcm[t * SAMPLES_PER_TICK : (t + 1) * SAMPLES_PER_TICK]
        for act in session.step(chunk):
            if act["kind"] == "tool":
                q = act["query"] or act["text"]
                print(f"  [{act['t_s']:5.1f}s] DELEGATE: {q}", flush=True)
                res = call_background_worker(q)
                print(f"  [{act['t_s']:5.1f}s] WORKER:   {res}", flush=True)
                session.inject_worker_result(res)
            elif act["kind"] == "say":
                print(f"  [{act['t_s']:5.1f}s] SAY:      {act['text']}", flush=True)


DEMO_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Gemma-4 12B live voice-to-text demo</title>
<style>
  body { font: 15px/1.5 -apple-system, BlinkMacSystemFont, sans-serif; max-width: 720px; margin: 40px auto; padding: 0 20px; color: #111315; background: #fff; }
  h1 { font-size: 22px; margin: 0 0 12px; }
  .bar { display: flex; gap: 10px; align-items: center; margin-bottom: 12px; }
  button { padding: 8px 16px; border-radius: 999px; border: 1px solid #d0d5dd; background: #111315; color: #fff; font: 500 14px inherit; cursor: pointer; }
  button.stop { background: #fff; color: #111315; }
  textarea { width: 100%; box-sizing: border-box; padding: 8px 10px; border: 1px solid #d0d5dd; border-radius: 8px; font: 13px/1.4 ui-monospace, monospace; margin-bottom: 14px; }
  #log { display: flex; flex-direction: column; gap: 8px; min-height: 240px; padding: 14px; background: #f8f9fa; border: 1px solid #e4e7ec; border-radius: 10px; }
  .item { padding: 8px 12px; border-radius: 10px; max-width: 85%; }
  .say { background: #edf7f0; color: #14532d; align-self: flex-start; }
  .tool { background: #eff6ff; color: #1d4ed8; font: 13px ui-monospace, monospace; align-self: flex-start; }
  .worker { background: #fff; border: 1px solid #e4e7ec; font-size: 13.5px; color: #5c6370; align-self: flex-start; }
  .ts { font: 11px ui-monospace, monospace; color: #98a0ad; margin-right: 6px; }
</style>
</head>
<body>
  <h1>Gemma-4 12B live voice-to-text demo</h1>
  <textarea id="sys" rows="2">You are a helpful, natural real-time voice assistant.</textarea>
  <div class="bar">
    <button id="toggle">Start microphone</button>
    <span id="status" style="color:#5c6370;font-size:13px">Idle</span>
  </div>
  <div id="log"></div>
<script>
let ws, ctx, proc, stream, buf = [];
const toggle = document.getElementById("toggle");
const statusEl = document.getElementById("status");
const logEl = document.getElementById("log");
const sysEl = document.getElementById("sys");

function addItem(cls, t, text) {
  const div = document.createElement("div");
  div.className = "item " + cls;
  div.innerHTML = `<span class="ts">${t.toFixed(1)}s</span>` + text.replace(/</g, "&lt;");
  logEl.appendChild(div);
  logEl.scrollTop = logEl.scrollHeight;
}

function downsample(input, inRate, outRate) {
  if (inRate === outRate) return input;
  const ratio = inRate / outRate;
  const len = Math.floor(input.length / ratio);
  const out = new Float32Array(len);
  for (let i = 0; i < len; i++) out[i] = input[Math.floor(i * ratio)];
  return out;
}

async function stop() {
  if (proc) proc.disconnect();
  if (ctx) await ctx.close();
  if (stream) stream.getTracks().forEach(t => t.stop());
  if (ws) ws.close();
  ws = ctx = proc = stream = null;
  buf = [];
  toggle.textContent = "Start microphone";
  toggle.classList.remove("stop");
  statusEl.textContent = "Idle";
}

toggle.onclick = async () => {
  if (ws) return stop();
  logEl.innerHTML = "";
  const proto = location.protocol === "https:" ? "wss:" : "ws:";
  ws = new WebSocket(`${proto}//${location.host}/ws?system_prompt=${encodeURIComponent(sysEl.value)}`);
  ws.binaryType = "arraybuffer";
  ws.onmessage = (e) => {
    const msg = JSON.parse(e.data);
    if (msg.kind === "say") addItem("say", msg.t_s, msg.text);
    else if (msg.kind === "tool") addItem("tool", msg.t_s, "delegate: " + (msg.query || msg.text));
    else if (msg.kind === "worker") addItem("worker", msg.t_s, "worker: " + msg.text);
  };
  ws.onclose = () => { statusEl.textContent = "Disconnected"; };
  await new Promise((res) => (ws.onopen = res));
  stream = await navigator.mediaDevices.getUserMedia({ audio: true });
  ctx = new AudioContext();
  const src = ctx.createMediaStreamSource(stream);
  proc = ctx.createScriptProcessor(4096, 1, 1);
  proc.onaudioprocess = (ev) => {
    if (!ws || ws.readyState !== 1) return;
    const ds = downsample(ev.inputBuffer.getChannelData(0), ctx.sampleRate, 16000);
    for (let i = 0; i < ds.length; i++) buf.push(ds[i]);
    while (buf.length >= 3200) {
      const chunk = buf.splice(0, 3200);
      const pcm16 = new Int16Array(3200);
      for (let i = 0; i < 3200; i++) pcm16[i] = Math.max(-32768, Math.min(32767, chunk[i] * 32767));
      ws.send(pcm16.buffer);
    }
  };
  src.connect(proc);
  proc.connect(ctx.destination);
  toggle.textContent = "Stop microphone";
  toggle.classList.add("stop");
  statusEl.textContent = "Listening (200 ms steps)...";
};
</script>
</body>
</html>
"""


def run_server(model: Any, processor: Any, host: str, port: int) -> None:
    import numpy as np
    import uvicorn
    from fastapi import FastAPI, WebSocket, WebSocketDisconnect
    from fastapi.responses import HTMLResponse

    app = FastAPI()
    gpu_lock = asyncio.Lock()

    @app.get("/")
    async def index() -> HTMLResponse:
        return HTMLResponse(DEMO_HTML)

    @app.websocket("/ws")
    async def ws_endpoint(ws: WebSocket) -> None:
        await ws.accept()
        sys_p = ws.query_params.get("system_prompt") or DEFAULT_SYSTEM_PROMPT
        session = LiveStreamSession(model, processor, system_prompt=sys_p)
        active_job_id = 0

        async def _run_worker(job_id: int, query: str, t_s: float) -> None:
            result = await asyncio.to_thread(call_background_worker, query)
            if job_id != active_job_id:
                return
            session.inject_worker_result(result)
            with contextlib.suppress(Exception):
                await ws.send_json({"kind": "worker", "t_s": t_s, "text": result})

        try:
            while True:
                raw = await ws.receive_bytes()
                pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
                async with gpu_lock:
                    actions = await asyncio.to_thread(session.step, pcm)
                for act in actions:
                    await ws.send_json(act)
                    if act["kind"] == "tool":
                        active_job_id += 1
                        q = act["query"] or act["text"]
                        asyncio.create_task(_run_worker(active_job_id, q, act["t_s"]))
        except WebSocketDisconnect:
            return

    print(f"Serving live mic demo on http://{host}:{port}", flush=True)
    uvicorn.run(app, host=host, port=port, log_level="warning")


def main() -> None:
    parser = argparse.ArgumentParser(description="Single-GPU WAV streamer and live mic demo for Gemma-4 12B voice interaction.")
    parser.add_argument("--adapter", default="esceptico/gemma-4-12b-voice-interaction", help="HF repo ID or local adapter path")
    parser.add_argument("--wav", default="", help="Stream a local WAV file in 200 ms steps")
    parser.add_argument("--system_prompt", default=DEFAULT_SYSTEM_PROMPT)
    parser.add_argument("--serve", action="store_true", help="Launch live browser microphone WebSocket server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    if not args.wav and not args.serve:
        parser.error("Pass either --wav <file.wav> or --serve")

    from competition.audio_sft.eval_holistic_local import _load_model_and_processor, _resolve_adapter_paths

    adapter_paths = _resolve_adapter_paths(args.adapter)
    model, processor = _load_model_and_processor(adapter_paths)

    if args.wav:
        run_wav(model, processor, args.wav, system_prompt=args.system_prompt)
    else:
        run_server(model, processor, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
