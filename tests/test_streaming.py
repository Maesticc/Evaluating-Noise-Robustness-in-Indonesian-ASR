import numpy as np

from app.streaming import StreamConfig, StreamingTranscriber

SR = 16000


class FakeClock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def tone(sec, amp=0.3):
    t = np.arange(int(sec * SR)) / SR
    return (amp * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


def silence(sec):
    return np.zeros(int(sec * SR), dtype=np.float32)


def run(audio, cfg=None, chunk_sec=0.1):
    clock = FakeClock()
    calls = []

    def transcribe(wave):
        calls.append(len(wave) / SR)
        return f"kata{len(calls)}"

    st = StreamingTranscriber(transcribe, cfg or StreamConfig(), clock=clock)
    events = []
    step = int(chunk_sec * SR)
    for i in range(0, len(audio), step):
        clock.t += chunk_sec
        events += st.feed(audio[i:i + step])
    return st, events, calls


def test_partials_then_final_on_pause():
    audio = np.concatenate([silence(1.0), tone(2.0), silence(1.0)])
    st, events, _ = run(audio)
    types = [e["type"] for e in events]
    assert types[0] == "segment_start"
    assert types.count("partial") >= 2          # updated while speaking
    assert types[-1] == "final"
    assert types.index("partial") < types.index("final")
    final = events[-1]
    assert 1.9 <= final["audio_sec"] <= 2.6       # trailing pause trimmed
    assert final["final_latency_ms"] >= 700       # includes the 0.7 s pause wait
    assert st.summary()["segments"] == 1


def test_silence_produces_nothing():
    st, events, calls = run(silence(3.0))
    assert events == [] and calls == []


def test_short_click_is_dropped():
    st, events, _ = run(np.concatenate([silence(0.5), tone(0.1), silence(1.0)]))
    assert [e["type"] for e in events][-1] == "segment_drop"
    assert st.transcript() == ""


def test_long_speech_is_split_and_flush_closes_open_segment():
    cfg = StreamConfig(max_segment_sec=2.0)
    st, events, _ = run(np.concatenate([silence(0.5), tone(5.0)]), cfg)
    assert sum(e["type"] == "final" for e in events) == 2
    assert all(e["audio_sec"] <= 2.3 for e in events if e["type"] == "final")
    assert [e["type"] for e in st.flush()] == ["final"]
    assert len(st.transcript().split()) == 3


def test_decodes_at_most_once_per_feed():
    st, events, calls = run(np.concatenate([silence(0.5), tone(3.0)]), chunk_sec=3.5)
    assert len(calls) == 1
