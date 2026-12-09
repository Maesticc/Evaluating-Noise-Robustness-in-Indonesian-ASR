"""Real-time transcription server. The browser streams microphone audio over a WebSocket;
all speech recognition runs locally in this process (no external ASR API).

Run:  python -m app.server            then open http://127.0.0.1:8000
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from datetime import datetime
from pathlib import Path

import jiwer
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from app.models import APP_MODELS, ModelRegistry
from app.streaming import StreamConfig, StreamingTranscriber
from src.preprocessing import normalize_text
from src.utils import ensure_dir, load_config, project_path

STATIC = Path(__file__).parent / "static"

cfg = load_config()
rt_cfg = cfg.get("realtime", {})
registry = ModelRegistry(cfg)
sessions_dir = ensure_dir(project_path(rt_cfg.get("sessions_dir", "output/realtime_sessions")))

app = FastAPI(title="Live Transcribe")
app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/models")
def models():
    ctc_ckpt = project_path(cfg["models"]["custom_cnn_bilstm_ctc"]["checkpoint"])
    missing = {"ctc": None if ctc_ckpt.exists() else
               f"Checkpoint belum ada: {cfg['models']['custom_cnn_bilstm_ctc']['checkpoint']}"}
    return {"models": [{"key": k, "label": v, "unavailable": missing.get(k)} for k, v in APP_MODELS.items()],
            "device": registry.device,
            "stream": rt_cfg.get("stream", {})}


class ScoreRequest(BaseModel):
    reference: str
    hypothesis: str


@app.post("/api/score")
def score(req: ScoreRequest):
    """WER/CER of a transcript against a reference text, with the same normalization as the experiments."""
    ref, hyp = normalize_text(req.reference, cfg), normalize_text(req.hypothesis, cfg)
    if not ref:
        return {"error": "Teks referensi kosong."}
    words = jiwer.process_words(ref, hyp or "")
    chars = jiwer.process_characters(ref, hyp or "")
    alignment = []
    for chunk in words.alignments[0]:
        r = words.references[0][chunk.ref_start_idx:chunk.ref_end_idx]
        h = words.hypotheses[0][chunk.hyp_start_idx:chunk.hyp_end_idx]
        alignment.append({"type": chunk.type, "ref": " ".join(r), "hyp": " ".join(h)})
    return {"wer": round(words.wer * 100, 2), "cer": round(chars.cer * 100, 2),
            "substitutions": words.substitutions, "deletions": words.deletions,
            "insertions": words.insertions, "hits": words.hits, "ref_words": len(ref.split()),
            "reference_normalized": ref, "hypothesis_normalized": hyp, "alignment": alignment}


def stream_config(model_key: str) -> StreamConfig:
    base = dict(rt_cfg.get("stream", {}))
    base.update(rt_cfg.get("stream_overrides", {}).get(model_key, {}))
    return StreamConfig(**base)


@app.websocket("/ws")
async def ws_transcribe(ws: WebSocket):
    await ws.accept()
    queue: asyncio.Queue = asyncio.Queue()
    state: dict = {"session": None, "model": None, "started": None, "events": []}

    async def send(event: dict):
        state["events"].append({**event, "t": round(time.perf_counter() - state["started"], 3)}
                               if state["started"] else event)
        await ws.send_text(json.dumps(event))

    async def worker():
        """Drains all queued audio, then feeds it in one call (decoding never falls further behind)."""
        while True:
            item = await queue.get()
            if item is None:
                return
            chunks = [item]
            while not queue.empty():
                nxt = queue.get_nowait()
                if nxt is None:
                    await process(np.concatenate(chunks))
                    return
                chunks.append(nxt)
            await process(np.concatenate(chunks))

    async def process(audio: np.ndarray):
        session: StreamingTranscriber = state["session"]
        for event in await asyncio.to_thread(session.feed, audio):
            await send(event)

    worker_task = None
    try:
        while True:
            msg = await ws.receive()
            if msg["type"] == "websocket.disconnect":
                break
            if msg.get("bytes") is not None:
                if state["session"] is not None:
                    queue.put_nowait(np.frombuffer(msg["bytes"], dtype=np.float32).copy())
                continue
            data = json.loads(msg.get("text") or "{}")
            if data.get("type") == "start":
                key = data.get("model", "whisper")
                await ws.send_text(json.dumps({"type": "loading", "model": key}))
                try:
                    _, info = await asyncio.to_thread(registry.get, key)
                except Exception as exc:  # missing checkpoint, download failure, ...
                    await ws.send_text(json.dumps({"type": "error", "message": str(exc)}))
                    continue
                state.update(session=StreamingTranscriber(registry.transcriber(key), stream_config(key)),
                             model=info, started=time.perf_counter(), events=[])
                queue = asyncio.Queue()
                worker_task = asyncio.create_task(worker())
                await ws.send_text(json.dumps({"type": "ready", **info}))
            elif data.get("type") == "stop" and state["session"] is not None:
                queue.put_nowait(None)
                await worker_task
                session: StreamingTranscriber = state["session"]
                for event in session.flush():
                    await send(event)
                summary = session.summary()
                path = save_session(state, session, summary)
                await ws.send_text(json.dumps({"type": "summary", "summary": summary,
                                               "transcript": session.transcript(), "session_file": path}))
                state["session"] = None
    except WebSocketDisconnect:
        pass
    finally:
        if worker_task and not worker_task.done():
            worker_task.cancel()


def save_session(state: dict, session: StreamingTranscriber, summary: dict) -> str:
    """Every session is saved as JSON: evidence for the latency measurements in the report."""
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = sessions_dir / f"{stamp}_{state['model']['model']}.json"
    record = {"created": datetime.now().isoformat(timespec="seconds"), "model": state["model"],
              "stream_config": session.cfg.__dict__, "summary": summary, "transcript": session.transcript(),
              "segments": session.finals, "updates": session.updates}
    path.write_text(json.dumps(record, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return path.relative_to(project_path(".")).as_posix()


def main():
    import uvicorn

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--preload", nargs="*", default=[], choices=list(APP_MODELS),
                        help="load these models before the first session")
    args = parser.parse_args()
    for key in args.preload:
        print(f"Loading {key} ...", flush=True)
        registry.get(key)
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
