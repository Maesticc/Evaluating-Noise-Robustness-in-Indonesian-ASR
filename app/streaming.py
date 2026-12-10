"""Streaming transcription on top of an offline ASR model.

Audio arrives in small chunks (about 100 ms). An energy-based voice activity detector (VAD)
splits the stream into speech segments:

    silence -> speech onset -> partial updates every `update_interval_sec` -> end of speech -> final text

While a segment is open, the whole segment so far is re-decoded at a fixed interval and the
result is sent as a *partial* transcript. When the speaker pauses for `silence_sec` (or the
segment reaches `max_segment_sec`) the segment is decoded once more and sent as *final*.
Both models in the app (CNN-BiLSTM-CTC and Whisper) are offline models, so re-decoding the
growing segment is what makes them usable in real time.

Latency is measured on the server clock:
- first_partial_latency: speech onset -> first partial transcript sent
- update_proc: time spent decoding one partial update
- final_latency: last speech frame received -> final transcript sent (includes the pause wait)
- rtf: decode time / audio duration of the decoded segment (< 1 means faster than real time)
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np


@dataclass
class StreamConfig:
    sample_rate: int = 16000
    update_interval_sec: float = 0.6     # how often a partial transcript is produced
    silence_sec: float = 0.7             # pause that closes a segment
    max_segment_sec: float = 15.0        # force-close long segments (keeps decode time bounded)
    min_segment_sec: float = 0.3         # segments with less detected speech (clicks, coughs) are dropped
    pre_roll_sec: float = 0.3            # audio kept from before the onset so first syllables are not cut
    frame_ms: float = 30.0               # VAD frame length
    vad_margin_db: float = 10.0          # speech = frame energy above noise floor + margin
    vad_min_dbfs: float = -50.0          # never treat frames quieter than this as speech
    noise_floor_init_dbfs: float = -60.0
    noise_floor_alpha: float = 0.05      # adaptation speed of the noise floor (non-speech frames only)
    onset_frames: int = 2                # consecutive speech frames needed to open a segment


@dataclass
class Segment:
    id: int
    start_sec: float                     # position in the session audio
    audio: list = field(default_factory=list)
    onset_wall: float = 0.0
    last_speech_wall: float = 0.0
    last_speech_sample: int = 0
    voiced_samples: int = 0
    first_partial_latency: float | None = None
    text: str = ""

    def samples(self) -> int:
        return sum(len(a) for a in self.audio)


def frame_dbfs(frame: np.ndarray) -> float:
    rms = float(np.sqrt(np.mean(np.square(frame, dtype=np.float64)))) if len(frame) else 0.0
    return 20.0 * np.log10(max(rms, 1e-10))


class StreamingTranscriber:
    """Feeds audio chunks, returns events (dicts) for the client. `transcribe` maps a waveform to text."""

    def __init__(self, transcribe, cfg: StreamConfig | None = None, clock=time.perf_counter):
        self.transcribe = transcribe
        self.cfg = cfg or StreamConfig()
        self.clock = clock
        sr = self.cfg.sample_rate
        self.frame_len = int(sr * self.cfg.frame_ms / 1000)
        self.noise_floor = self.cfg.noise_floor_init_dbfs
        self.pending = np.zeros(0, dtype=np.float32)      # samples not yet cut into VAD frames
        self.pre_roll: list[np.ndarray] = []
        self.speech_run = 0
        self.silence_samples = 0
        self.total_samples = 0
        self.segment: Segment | None = None
        self.next_id = 0
        self.samples_since_update = 0
        self.finals: list[dict] = []
        self.updates: list[dict] = []                     # every decode, for the session summary

    # ---------------------------------------------------------------- audio input
    def feed(self, chunk: np.ndarray) -> list[dict]:
        """Add audio (float32 mono at cfg.sample_rate). Decodes at most once per call."""
        events: list[dict] = []
        self.pending = np.concatenate([self.pending, np.asarray(chunk, dtype=np.float32)])
        n_frames = len(self.pending) // self.frame_len
        for i in range(n_frames):
            frame = self.pending[i * self.frame_len:(i + 1) * self.frame_len]
            events += self._process_frame(frame)
        self.pending = self.pending[n_frames * self.frame_len:]

        seg = self.segment
        if seg is not None and self.samples_since_update >= self.cfg.update_interval_sec * self.cfg.sample_rate:
            events.append(self._decode(seg, final=False))
        return events

    def _process_frame(self, frame: np.ndarray) -> list[dict]:
        cfg, sr = self.cfg, self.cfg.sample_rate
        db = frame_dbfs(frame)
        is_speech = db > max(self.noise_floor + cfg.vad_margin_db, cfg.vad_min_dbfs)
        if not is_speech:
            self.noise_floor += cfg.noise_floor_alpha * (db - self.noise_floor)
        self.total_samples += len(frame)
        events: list[dict] = []

        if self.segment is None:
            self.pre_roll.append(frame)
            max_pre = int(cfg.pre_roll_sec * sr / self.frame_len) + cfg.onset_frames
            del self.pre_roll[:-max_pre]
            self.speech_run = self.speech_run + 1 if is_speech else 0
            if self.speech_run >= cfg.onset_frames:
                now = self.clock()
                pre = list(self.pre_roll)
                start = (self.total_samples - sum(len(a) for a in pre)) / sr
                self.segment = Segment(id=self.next_id, start_sec=start, audio=pre, onset_wall=now,
                                       last_speech_wall=now, last_speech_sample=self.total_samples,
                                       voiced_samples=self.speech_run * self.frame_len)
                self.next_id += 1
                self.pre_roll = []
                self.silence_samples = 0
                self.samples_since_update = sum(len(a) for a in pre)
                events.append({"type": "segment_start", "segment_id": self.segment.id,
                               "start_sec": round(start, 3)})
            return events

        seg = self.segment
        seg.audio.append(frame)
        self.samples_since_update += len(frame)
        if is_speech:
            seg.voiced_samples += len(frame)
            seg.last_speech_wall = self.clock()
            seg.last_speech_sample = self.total_samples
            self.silence_samples = 0
        else:
            self.silence_samples += len(frame)

        if self.silence_samples >= cfg.silence_sec * sr or seg.samples() >= cfg.max_segment_sec * sr:
            events.append(self._close(seg))
        return events

    # ---------------------------------------------------------------- decoding
    def _decode(self, seg: Segment, final: bool) -> dict:
        audio = np.concatenate(seg.audio) if seg.audio else np.zeros(0, dtype=np.float32)
        t0 = self.clock()
        text = self.transcribe(audio).strip() if len(audio) else ""
        t1 = self.clock()
        proc = t1 - t0
        audio_sec = len(audio) / self.cfg.sample_rate
        self.samples_since_update = 0
        seg.text = text
        event = {"type": "final" if final else "partial", "segment_id": seg.id, "text": text,
                 "start_sec": round(seg.start_sec, 3), "audio_sec": round(audio_sec, 3),
                 "proc_ms": round(proc * 1000, 1), "rtf": round(proc / audio_sec, 3) if audio_sec else None}
        if not final and seg.first_partial_latency is None:
            seg.first_partial_latency = t1 - seg.onset_wall
            event["first_partial_latency_ms"] = round(seg.first_partial_latency * 1000, 1)
        if final:
            event["final_latency_ms"] = round((t1 - seg.last_speech_wall) * 1000, 1)
            if seg.first_partial_latency is not None:
                event["first_partial_latency_ms"] = round(seg.first_partial_latency * 1000, 1)
        self.updates.append({k: event.get(k) for k in ("type", "segment_id", "audio_sec", "proc_ms", "rtf",
                                                       "first_partial_latency_ms", "final_latency_ms")})
        return event

    def _close(self, seg: Segment) -> dict:
        # trim trailing silence beyond a short tail so the final decode does not see the whole pause
        keep = seg.last_speech_sample - int(seg.start_sec * self.cfg.sample_rate) + int(0.2 * self.cfg.sample_rate)
        audio = np.concatenate(seg.audio)[:max(keep, 0)]
        seg.audio = [audio]
        self.segment = None
        self.speech_run = 0
        if seg.voiced_samples < self.cfg.min_segment_sec * self.cfg.sample_rate:
            return {"type": "segment_drop", "segment_id": seg.id}
        event = self._decode(seg, final=True)
        if event["text"]:
            self.finals.append(event)
        return event

    def flush(self) -> list[dict]:
        """Close the open segment (used when the user presses stop)."""
        if self.segment is None:
            return []
        self.segment.last_speech_sample = self.total_samples
        self.segment.last_speech_wall = self.clock()
        return [self._close(self.segment)]

    # ---------------------------------------------------------------- results
    def transcript(self) -> str:
        return " ".join(e["text"] for e in self.finals if e["text"])

    def summary(self) -> dict:
        def stats(values):
            v = np.array([x for x in values if x is not None], dtype=float)
            if not len(v):
                return None
            return {"n": int(len(v)), "mean": round(float(v.mean()), 1), "p50": round(float(np.median(v)), 1),
                    "p95": round(float(np.percentile(v, 95)), 1), "max": round(float(v.max()), 1)}

        partials = [u for u in self.updates if u["type"] == "partial"]
        finals = [u for u in self.updates if u["type"] == "final"]
        decoded = sum(u["audio_sec"] for u in self.updates)
        proc = sum(u["proc_ms"] for u in self.updates) / 1000
        return {
            "session_audio_sec": round(self.total_samples / self.cfg.sample_rate, 2),
            "segments": len(self.finals),
            "words": len(self.transcript().split()),
            "partial_updates": len(partials),
            "first_partial_latency_ms": stats(u["first_partial_latency_ms"] for u in finals),
            "partial_update_proc_ms": stats(u["proc_ms"] for u in partials),
            "final_latency_ms": stats(u["final_latency_ms"] for u in finals),
            "final_proc_ms": stats(u["proc_ms"] for u in finals),
            "rtf_mean": round(proc / decoded, 3) if decoded else None,
        }
