"""Build the user-testing result tables from the session files and the questionnaire export.

The app's task labels were not always switched between parts, so each take was matched to its script by content
(see session_selection.csv). For tasks read more than once, the last complete take is used.

    python report/shared/user_testing/results/build_results.py --questionnaire "<form export>.csv"

Needs the session JSON files in output/realtime_sessions/ (kept locally, not in git). Writes, next to this file:
per_task.csv, summary_by_task.csv, summary_by_participant.csv, errors.csv, questionnaire.csv and results.md.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT))
from app.server import score_texts  # noqa: E402

SCALE_QUESTIONS = ["Kemudahan penggunaan", "Kecepatan (responsiveness)", "Kualitas transkripsi", "Kepuasan keseluruhan"]


def load_scripts() -> dict:
    scripts = {}
    for f in sorted((HERE.parent / "scripts").glob("P0*.txt")):
        text = f.read_text(encoding="utf-8")
        for task, body in re.findall(r"\[(T\d)[^\]]*\]\s*(.*?)(?=\n\[T\d|\Z)", text, re.S):
            scripts[(f.stem[:3], task)] = " ".join(body.split())
    return scripts


def corpus(df: pd.DataFrame) -> pd.Series:
    errors = df[["substitutions", "deletions", "insertions"]].sum().sum()
    return pd.Series(dtype=object, data={
        "sessions": len(df),
        "ref_words": int(df["ref_words"].sum()),
        "wer": round(100 * errors / df["ref_words"].sum(), 1),
        "cer": round(100 * (df["cer"] / 100 * df["ref_chars"]).sum() / df["ref_chars"].sum(), 1),
        "first_partial_ms": round(df["first_partial_ms"].median()),
        "update_ms": round(df["update_ms"].median()),
        "final_latency_ms": round(df["final_latency_ms"].median()),
        "rtf": round(df["rtf"].mean(), 3),
    })


def md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    rows = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    fmt = lambda v: "" if pd.isna(v) else (f"{v:g}" if isinstance(v, float) else str(v))
    rows += ["| " + " | ".join(fmt(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(rows) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sessions", default=str(ROOT / "output" / "realtime_sessions"))
    parser.add_argument("--questionnaire", help="Google Form CSV export")
    args = parser.parse_args(argv)

    scripts = load_scripts()
    selection = pd.read_csv(HERE / "session_selection.csv", dtype=str).fillna("")
    rows, errors = [], Counter()
    for sel in selection[selection["used"] == "yes"].itertuples():
        rec = json.loads((Path(args.sessions) / f"{sel.session}.json").read_text(encoding="utf-8"))
        s = rec["summary"]
        r = score_texts(scripts[(sel.participant, sel.task)], rec["transcript"])
        for a in r["alignment"]:
            if a["type"] != "equal":
                errors[(a["type"], a["ref"], a["hyp"], sel.task)] += 1
        rows.append({
            "participant": sel.participant, "task": sel.task, "session": sel.session,
            "wer": r["wer"], "cer": r["cer"], "substitutions": r["substitutions"], "deletions": r["deletions"],
            "insertions": r["insertions"], "ref_words": r["ref_words"], "ref_chars": len(r["reference_normalized"]),
            "audio_sec": s["session_audio_sec"], "first_partial_ms": s["first_partial_latency_ms"]["p50"],
            "update_ms": s["partial_update_proc_ms"]["p50"], "final_latency_ms": s["final_latency_ms"]["p50"],
            "rtf": s["rtf_mean"], "transcript": rec["transcript"],
        })
    df = pd.DataFrame(rows).sort_values(["participant", "task"])
    by_task = df.groupby("task").apply(corpus, include_groups=False).reset_index()
    by_participant = df.groupby("participant").apply(corpus, include_groups=False).reset_index()
    overall = corpus(df).to_frame().T.assign(task="all")
    by_task = pd.concat([by_task, overall[by_task.columns]], ignore_index=True)
    err = pd.DataFrame([{"type": t, "reference": r, "output": h, "task": k, "count": n}
                        for (t, r, h, k), n in errors.most_common()])

    df.to_csv(HERE / "per_task.csv", index=False)
    by_task.to_csv(HERE / "summary_by_task.csv", index=False)
    err.to_csv(HERE / "errors.csv", index=False)

    md = ["# User testing results (Whisper, 5 participants x 3 tasks)\n",
          "T1 = quiet room, T2 = noisy room, T3 = free reading. WER/CER are corpus-level (total errors / total "
          "reference words or characters) with the experiments' text normalization. Latencies are medians of the "
          "per-session p50 values (ms). Take selection: `session_selection.csv`.\n",
          "## By task\n", md_table(by_task)]

    if args.questionnaire:
        q = pd.read_csv(args.questionnaire)
        id_col = next(c for c in q.columns if c.lower().startswith("id"))
        use_col = next(c for c in q.columns if c.lower().startswith("apakah"))
        q = q.rename(columns={id_col: "participant", use_col: "would_use", q.columns[-1]: "feedback"})
        q["participant"] = q["participant"].astype(str).str.strip().str.upper()
        q = q[["participant", *SCALE_QUESTIONS, "would_use", "feedback"]]       # timestamps dropped
        q.to_csv(HERE / "questionnaire.csv", index=False)
        by_participant = by_participant.merge(q[["participant", *SCALE_QUESTIONS, "would_use"]], on="participant")
        means = pd.DataFrame({"question": SCALE_QUESTIONS,
                              "mean": [round(q[c].mean(), 2) for c in SCALE_QUESTIONS],
                              "min": [int(q[c].min()) for c in SCALE_QUESTIONS],
                              "max": [int(q[c].max()) for c in SCALE_QUESTIONS]})
        md += ["## Questionnaire (scale 1-5, n = %d)\n" % len(q), md_table(means),
               "Would use the app: " + ", ".join(f"{k} {v}" for k, v in q["would_use"].value_counts().items()) + "\n",
               "## Feedback\n", md_table(q[["participant", "feedback"]])]
    by_participant.to_csv(HERE / "summary_by_participant.csv", index=False)
    md += ["## By participant\n", md_table(by_participant),
           "## Per session\n", md_table(df.drop(columns=["transcript", "ref_chars", "session"])),
           "## Most frequent errors\n", md_table(err.head(25))]
    (HERE / "results.md").write_text("\n".join(md), encoding="utf-8")
    print("written to", HERE)


if __name__ == "__main__":
    main()
