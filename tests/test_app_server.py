import io
import json

import numpy as np
import pytest
import soundfile as sf

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

import app.server as server  # noqa: E402

SR = 16000


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "sessions_dir", tmp_path)
    monkeypatch.setattr(server, "project_path", lambda rel: tmp_path.parent / rel)

    class FakeRegistry:
        def get(self, key):
            return None, {"model": key, "label": key, "device": "cpu"}

        def transcriber(self, key):
            return lambda audio: "saya belajar dua jam"

    monkeypatch.setattr(server, "registry", FakeRegistry())
    return TestClient(server.app)


def wav_bytes(fmt="WAV"):
    t = np.arange(int(2.0 * SR)) / SR
    tone = (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    audio = np.concatenate([np.zeros(SR // 2, np.float32), tone, np.zeros(SR, np.float32)])
    buf = io.BytesIO()
    sf.write(buf, audio, SR, format=fmt)
    return buf.getvalue()


def test_score_uses_experiment_normalization():
    r = server.score_texts("Saya belajar 2 jam.", "saya belajar dua jem")
    assert r["wer"] == 25.0 and r["substitutions"] == 1 and r["ref_words"] == 4


def test_score_empty_hypothesis_counts_all_deletions():
    r = server.score_texts("satu dua tiga", "")
    assert r["wer"] == 100.0 and r["deletions"] == 3


def test_clean_label_keeps_ids_safe():
    assert server.clean_label("P01") == "P01"
    assert server.clean_label("../P 01;rm") == "P01rm"


def test_transcribe_file_scores_and_saves_session(client, tmp_path):
    res = client.post("/api/transcribe-file",
                      files={"file": ("rekaman.wav", wav_bytes(), "audio/wav")},
                      data={"model": "whisper", "reference": "Saya belajar 2 jam", "participant": "P01",
                            "task": "T1"}).json()
    assert res["score"]["wer"] == 0.0
    assert res["summary"]["segments"] == 1
    saved = list(tmp_path.glob("*_P01_T1_whisper_file.json"))
    assert len(saved) == 1
    record = json.loads(saved[0].read_text(encoding="utf-8"))
    assert record["source"] == "file" and record["score"]["wer"] == 0.0


def test_transcribe_file_rejects_unknown_format(client):
    res = client.post("/api/transcribe-file", files={"file": ("notes.txt", b"hello", "text/plain")},
                      data={"model": "whisper"}).json()
    assert "error" in res


def test_download_session_only_inside_sessions_folder(client, tmp_path):
    (tmp_path / "s1.json").write_text('{"ok": true}', encoding="utf-8")
    rel = f"{tmp_path.name}/s1.json"
    res = client.get("/api/session", params={"file": rel})
    assert res.status_code == 200 and res.json() == {"ok": True}
    assert "attachment" in res.headers["content-disposition"]
    assert client.get("/api/session", params={"file": f"{tmp_path.name}/missing.json"}).status_code == 404
    assert client.get("/api/session", params={"file": "../secret.json"}).status_code == 404


def test_sessions_zip(client, tmp_path):
    import io
    import zipfile

    for n in ("a", "b"):
        (tmp_path / f"{n}.json").write_text("{}", encoding="utf-8")
    files = [f"{tmp_path.name}/a.json", f"{tmp_path.name}/b.json", f"{tmp_path.name}/gone.json", "../x.json"]
    res = client.post("/api/sessions-zip", json={"files": files})
    assert res.status_code == 200 and res.headers["x-session-count"] == "2"
    assert sorted(zipfile.ZipFile(io.BytesIO(res.content)).namelist()) == ["a.json", "b.json"]
    assert client.post("/api/sessions-zip", json={"files": ["../x.json"]}).status_code == 404


def live_session(client, save_audio):
    t = np.arange(int(1.5 * SR)) / SR
    audio = np.concatenate([np.zeros(SR // 2), 0.3 * np.sin(2 * np.pi * 220 * t), np.zeros(SR)]).astype(np.float32)
    with client.websocket_connect("/ws") as ws:
        ws.send_text(json.dumps({"type": "start", "model": "whisper", "participant": "P01", "task": "T1",
                                 "save_audio": save_audio}))
        while json.loads(ws.receive_text())["type"] != "ready":
            pass
        for i in range(0, len(audio), 1600):
            ws.send_bytes(audio[i:i + 1600].tobytes())
        ws.send_text(json.dumps({"type": "stop"}))
        while (ev := json.loads(ws.receive_text()))["type"] != "summary":
            pass
    return ev, len(audio)


def test_live_session_saves_audio_only_when_asked(client, tmp_path):
    ev, n = live_session(client, save_audio=False)
    assert not list(tmp_path.glob("*.wav"))
    assert "audio_file" not in json.loads((tmp_path.parent / ev["session_file"]).read_text(encoding="utf-8"))

    ev, n = live_session(client, save_audio=True)
    record = json.loads((tmp_path.parent / ev["session_file"]).read_text(encoding="utf-8"))
    wav = tmp_path / record["audio_file"]
    audio, sr = sf.read(wav)
    assert sr == SR and len(audio) == n and wav.stem == (tmp_path.parent / ev["session_file"]).stem

    import zipfile
    res = client.post("/api/sessions-zip", json={"files": [ev["session_file"]]})
    assert sorted(zipfile.ZipFile(io.BytesIO(res.content)).namelist()) == sorted([wav.name, wav.stem + ".json"])


def test_session_audio_preview_is_a_compressed_copy(client, tmp_path):
    ev, n = live_session(client, save_audio=True)
    wav = (tmp_path.parent / ev["session_file"]).with_suffix(".wav")
    before = wav.read_bytes()
    res = client.get("/api/session-audio", params={"file": ev["session_file"]})
    assert res.status_code == 200 and res.headers["content-type"] == "audio/mpeg"
    assert 0 < len(res.content) < len(before) / 3          # much smaller than the WAV
    assert wav.read_bytes() == before                       # original untouched
    ev2, _ = live_session(client, save_audio=False)
    assert client.get("/api/session-audio", params={"file": ev2["session_file"]}).status_code == 404
    assert client.get("/api/session-audio", params={"file": "../x.json"}).status_code == 404
    assert client.head("/api/session-audio", params={"file": ev["session_file"]}).status_code == 200   # player probe
