"""Real-time transcription server. The browser streams microphone audio over a WebSocket;
all speech recognition runs locally in this process (no external ASR API).

Run:  python -m app.server            then open http://127.0.0.1:8000
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import shutil
import subprocess
import tempfile
import time
from datetime import datetime
from pathlib import Path

import jiwer
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from app.models import APP_MODELS, ModelRegistry, TRAINED_MODELS
from app.streaming import StreamConfig, StreamingTranscriber
from src.data_loader import load_audio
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
    ckpts = {"ctc": cfg["models"]["custom_cnn_bilstm_ctc"]["checkpoint"],
             "ctc_aug": rt_cfg.get("ctc_aug_checkpoint", "output/models/custom_cnn_bilstm_ctc_aug/best.pt"),
             "ctc_specaug": rt_cfg.get("ctc_specaug_checkpoint", "output/models/custom_cnn_bilstm_ctc_specaug/best.pt")}
    missing = {k: None if project_path(p).exists() else f"Checkpoint belum ada: {p}" for k, p in ckpts.items()}
    return {"models": [{"key": k, "label": v, "unavailable": missing.get(k), "trained": k in TRAINED_MODELS}
                       for k, v in APP_MODELS.items()],
            "device": registry.device,
            "stream": rt_cfg.get("stream", {})}


class ScoreRequest(BaseModel):
    reference: str
    hypothesis: str
    session_file: str | None = None   # when given, the score is also written into that session JSON


def score_texts(reference: str, hypothesis: str) -> dict:
    """WER/CER of a transcript against a reference text, with the same normalization as the experiments."""
    ref, hyp = normalize_text(reference, cfg), normalize_text(hypothesis, cfg)
    if not ref:
        return {"error": "Teks referensi kosong."}
    n_ref = len(ref.split())
    if not hyp:  # nothing recognized: every reference word is a deletion
        return {"wer": 100.0, "cer": 100.0, "substitutions": 0, "deletions": n_ref, "insertions": 0, "hits": 0,
                "ref_words": n_ref, "reference_normalized": ref, "hypothesis_normalized": "",
                "alignment": [{"type": "delete", "ref": ref, "hyp": ""}]}
    words = jiwer.process_words(ref, hyp)
    chars = jiwer.process_characters(ref, hyp)
    alignment = []
    for chunk in words.alignments[0]:
        r = words.references[0][chunk.ref_start_idx:chunk.ref_end_idx]
        h = words.hypotheses[0][chunk.hyp_start_idx:chunk.hyp_end_idx]
        alignment.append({"type": chunk.type, "ref": " ".join(r), "hyp": " ".join(h)})
    return {"wer": round(words.wer * 100, 2), "cer": round(chars.cer * 100, 2),
            "substitutions": words.substitutions, "deletions": words.deletions,
            "insertions": words.insertions, "hits": words.hits, "ref_words": n_ref,
            "reference_normalized": ref, "hypothesis_normalized": hyp, "alignment": alignment}


def session_path(relative: str) -> Path | None:
    """Resolve a session file name sent by the client, only inside the sessions folder."""
    path = project_path(relative).resolve()
    return path if path.parent == sessions_dir.resolve() and path.suffix == ".json" and path.exists() else None


def session_audio(json_path: Path) -> Path | None:
    """The recording saved next to a session JSON, if the participant agreed to keep it."""
    wav = json_path.with_suffix(".wav")
    return wav if wav.exists() else None



@app.get("/api/session")
def download_session(file: str):
    """Download one session JSON (only files inside the sessions folder)."""
    path = session_path(file)
    if path is None:
        raise HTTPException(status_code=404, detail="Session file not found")
    return FileResponse(path, media_type="application/json", filename=path.name)


class ZipRequest(BaseModel):
    files: list[str]


@app.api_route("/api/session-audio", methods=["GET", "HEAD"])
def session_audio_preview(file: str):
    """A small MP3 of a session's recording for the in-app player. The WAV itself is never changed; the MP3 is a
    cached copy in the sessions folder's 'preview' subfolder (made on first play)."""
    path = session_path(file)
    wav = session_audio(path) if path else None
    if wav is None:
        raise HTTPException(status_code=404, detail="No recording for this session")
    preview = ensure_dir(sessions_dir / "preview") / (wav.stem + ".mp3")
    if not preview.exists() or preview.stat().st_mtime < wav.stat().st_mtime:
        import soundfile as sf

        audio, sr = sf.read(wav, dtype="float32")
        tmp = preview.with_suffix(".tmp.mp3")
        sf.write(tmp, audio, sr, format="MP3", bitrate_mode="VARIABLE", compression_level=0.7)
        tmp.replace(preview)
    return FileResponse(preview, media_type="audio/mpeg")


@app.post("/api/sessions-zip")
def download_sessions_zip(req: ZipRequest):
    """Zip several session JSONs (only files inside the sessions folder; missing ones are skipped)."""
    import io
    import zipfile

    paths = [p for p in dict.fromkeys(session_path(f) for f in req.files) if p is not None]
    if not paths:
        raise HTTPException(status_code=404, detail="No session files found")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in paths:
            zf.write(p, arcname=p.name)
            if wav := session_audio(p):
                zf.write(wav, arcname=wav.name)
    name = f"sessions_{datetime.now():%Y%m%d_%H%M%S}.zip"
    return Response(buf.getvalue(), media_type="application/zip",
                    headers={"Content-Disposition": f'attachment; filename="{name}"',
                             "X-Session-Count": str(len(paths))})

@app.post("/api/score")
def score(req: ScoreRequest):
    result = score_texts(req.reference, req.hypothesis)
    if "error" not in result and req.session_file and (path := session_path(req.session_file)):
        record = json.loads(path.read_text(encoding="utf-8"))
        record["score"] = {"reference": req.reference, "hypothesis": req.hypothesis,
                           **{k: result[k] for k in ("wer", "cer", "substitutions", "deletions", "insertions",
                                                     "hits", "ref_words")}}
        path.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
        result["saved_to"] = req.session_file
    return result


AUDIO_EXTENSIONS = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac", ".webm", ".opus"}


def decode_audio_file(path: Path, sample_rate: int) -> np.ndarray:
    """Read an uploaded recording as 16 kHz mono. soundfile handles wav/mp3/flac/ogg;
    other formats (m4a, aac, webm) need ffmpeg on PATH."""
    try:
        return load_audio(path, target_sr=sample_rate)[0]
    except Exception as first_error:
        if not shutil.which("ffmpeg"):
            raise ValueError(f"Format {path.suffix} tidak bisa dibaca tanpa ffmpeg. "
                             "Pakai .wav/.mp3/.flac/.ogg, atau install ffmpeg.") from first_error
        out = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-ac", "1", "-ar", str(sample_rate),
                              "-f", "f32le", "-"], capture_output=True, check=True)
        return np.frombuffer(out.stdout, dtype=np.float32).copy()


def transcribe_recording(audio: np.ndarray, key: str) -> StreamingTranscriber:
    """Feed a recording through the same streaming pipeline as the live mode (100 ms chunks, as fast
    as the model allows). Segmentation and decoding are identical; wall-clock latency is not meaningful."""
    session = StreamingTranscriber(registry.transcriber(key), stream_config(key))
    step = session.cfg.sample_rate // 10
    for i in range(0, len(audio), step):
        session.feed(audio[i:i + step])
    session.flush()
    return session


@app.post("/api/transcribe-file")
async def transcribe_file(file: UploadFile = File(...), model: str = Form("whisper"), reference: str = Form(""),
                          participant: str = Form(""), task: str = Form("")):
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in AUDIO_EXTENSIONS:
        return {"error": f"Format tidak didukung: {suffix or '(tanpa ekstensi)'}. "
                         f"Pakai salah satu: {', '.join(sorted(AUDIO_EXTENSIONS))}"}
    if model not in APP_MODELS:
        return {"error": f"Model tidak dikenal: {model}"}
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / f"upload{suffix}"
        path.write_bytes(await file.read())
        try:
            audio = await asyncio.to_thread(decode_audio_file, path, 16000)
        except Exception as exc:
            return {"error": f"Audio tidak bisa dibaca: {exc}"}
    if not len(audio):
        return {"error": "File audio kosong."}
    try:
        _, info = await asyncio.to_thread(registry.get, model)
    except Exception as exc:
        return {"error": str(exc)}
    t0 = time.perf_counter()
    session = await asyncio.to_thread(transcribe_recording, audio, model)
    elapsed = time.perf_counter() - t0
    summary = session.summary()
    file_summary = {"audio_sec": round(len(audio) / 16000, 2), "processing_sec": round(elapsed, 2),
                    "rtf_total": round(elapsed / (len(audio) / 16000), 3), "segments": summary["segments"],
                    "words": summary["words"], "final_proc_ms": summary["final_proc_ms"]}
    result = {"model": info, "transcript": session.transcript(), "summary": file_summary,
              "segments": [{"start_sec": s["start_sec"], "audio_sec": s["audio_sec"], "text": s["text"]}
                           for s in session.finals]}
    if reference.strip():
        result["score"] = score_texts(reference, session.transcript())
    result["session_file"] = save_session(
        {"model": info, "participant": participant, "task": task, "source": "file", "filename": file.filename},
        session, file_summary, score=result["score"] if "wer" in result.get("score", {}) else None,
        reference=reference)
    return result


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
                    chunk = np.frombuffer(msg["bytes"], dtype=np.float32).copy()
                    queue.put_nowait(chunk)
                    if state.get("audio") is not None:
                        state["audio"].append(chunk)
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
                             model=info, started=time.perf_counter(), events=[], source="live",
                             participant=clean_label(data.get("participant")), task=clean_label(data.get("task")),
                             audio=[] if data.get("save_audio") else None)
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


def clean_label(value) -> str:
    """Participant/task labels go into file names: keep letters, digits, '-' and '_' only."""
    return re.sub(r"[^A-Za-z0-9_-]", "", str(value or ""))[:20]


def save_session(state: dict, session: StreamingTranscriber, summary: dict, score: dict | None = None,
                 reference: str = "") -> str:
    """Every session is saved as JSON: evidence for the latency and WER results in the report.
    Participants are identified by an ID (P01, P02, ...), never by name."""
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    participant, task = clean_label(state.get("participant")), clean_label(state.get("task"))
    parts = [stamp, participant, task, state["model"]["model"], state.get("source", "live")]
    stem = "_".join(p for p in parts if p)
    path, n = sessions_dir / (stem + ".json"), 2
    while path.exists() or path.with_suffix(".wav").exists():   # two sessions in the same second
        path, n = sessions_dir / f"{stem}_{n}.json", n + 1
    record = {"created": datetime.now().isoformat(timespec="seconds"), "source": state.get("source", "live"),
              "participant": participant, "task": task, "filename": state.get("filename"),
              "model": state["model"], "stream_config": session.cfg.__dict__, "summary": summary,
              "transcript": session.transcript(), "segments": session.finals, "updates": session.updates}
    if score:
        record["score"] = {"reference": reference, **{k: score[k] for k in
                           ("wer", "cer", "substitutions", "deletions", "insertions", "hits", "ref_words")}}
    if state.get("audio"):
        record["audio_file"] = write_wav(path.with_suffix(".wav"), np.concatenate(state["audio"]),
                                         session.cfg.sample_rate)
    path.write_text(json.dumps(record, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return path.relative_to(project_path(".")).as_posix()


def write_wav(path: Path, audio: np.ndarray, sample_rate: int) -> str:
    """16-bit mono WAV of the microphone stream, kept only with the participant's consent (local disk only)."""
    import wave

    pcm = (np.clip(audio, -1.0, 1.0) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(pcm.tobytes())
    return path.name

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
