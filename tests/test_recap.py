"""Session recap: tables from session JSON files (folder and ZIP)."""

import json
import zipfile

import pandas as pd

from app import recap


def session(participant, task, ref, hyp, model="Whisper", latency=800.0):
    from app.server import score_texts

    s = score_texts(ref, hyp)
    return {
        "created": "2026-12-12T10:00:00", "source": "live", "participant": participant, "task": task,
        "model": {"model": "whisper", "label": model},
        "summary": {"session_audio_sec": 10.0, "segments": 1, "words": len(hyp.split()), "rtf_mean": 0.4,
                    "first_partial_latency_ms": {"n": 1, "p50": latency},
                    "partial_update_proc_ms": {"n": 3, "p50": 600.0},
                    "final_latency_ms": {"n": 1, "p50": latency + 500}},
        "transcript": hyp,
        "score": {"reference": ref, "hypothesis": hyp,
                  **{k: s[k] for k in ("wer", "cer", "substitutions", "deletions", "insertions", "hits", "ref_words")}},
    }


def test_recap_tables(tmp_path, monkeypatch):
    monkeypatch.setattr(recap, "project_path", lambda p: tmp_path / p)
    sessions = tmp_path / "sessions"
    sessions.mkdir()
    files = {
        "a_P01_T1.json": session("P01", "T1", "saya belajar dua jam", "saya belajar dua jam"),
        "b_P01_T2.json": session("P01", "T2", "saya belajar dua jam", "saya belajar tiga jam"),
        "c_P02_T2.json": session("P02", "T2", "mesin empat tak", "mesin empat"),
        "d_unlabeled.json": {"created": "x", "source": "live", "model": {"label": "Whisper"}, "summary": {}},
    }
    for name, rec in files.items():
        (sessions / name).write_text(json.dumps(rec), encoding="utf-8")
    with zipfile.ZipFile(tmp_path / "more.zip", "w") as zf:  # a ZIP with a duplicate and one new session
        zf.writestr("a_P01_T1.json", json.dumps(files["a_P01_T1.json"]))
        zf.writestr("e_P03_T1.json", json.dumps(session("P03", "T1", "halo semua", "halo semua")))

    recap.main(["--input", "sessions", "more.zip", "--out", "out"])
    out = tmp_path / "out"
    df = pd.read_csv(out / "sessions.csv")
    assert len(df) == 4                                  # unlabeled skipped, duplicate counted once
    by_task = pd.read_csv(out / "by_task.csv").set_index("task")
    assert by_task.loc["T1", "wer"] == 0.0
    assert by_task.loc["T2", "wer"] == round(100 * 2 / 7, 2)  # 1 sub + 1 del over 4 + 3 words
    errors = pd.read_csv(out / "errors.csv")
    assert {"substitute", "delete"} <= set(errors["type"])
    assert (out / "summary.md").exists() and (out / "wer_by_task.png").exists()


def test_ratings_join(tmp_path, monkeypatch):
    monkeypatch.setattr(recap, "project_path", lambda p: tmp_path / p)
    (tmp_path / "s").mkdir()
    (tmp_path / "s" / "a.json").write_text(json.dumps(session("P01", "T1", "satu dua", "satu dua")), encoding="utf-8")
    pd.DataFrame({"Timestamp": ["x"], "ID peserta (diisi oleh peneliti)": [" p01 "],
                  "Kemudahan penggunaan": [4], "Kepuasan keseluruhan": [5]}).to_csv(tmp_path / "form.csv", index=False)
    recap.main(["--input", "s", "--out", "o", "--ratings", str(tmp_path / "form.csv")])
    r = pd.read_csv(tmp_path / "o" / "ratings.csv")
    assert r.loc[0, "participant"] == "P01" and r.loc[0, "wer"] == 0.0
    assert "Kemudahan penggunaan" in (tmp_path / "o" / "summary.md").read_text(encoding="utf-8")
