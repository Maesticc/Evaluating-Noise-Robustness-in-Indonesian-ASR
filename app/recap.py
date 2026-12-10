"""Summarize the real-time app's session files into tables and plots for the report.

Reads every session JSON (from output/realtime_sessions, other folders, or ZIPs downloaded from the History tab)
and writes, to output/realtime_recap/ by default:

  sessions.csv     one row per session: participant, task, model, WER/CER, latency (p50), RTF, audio length
  by_task.csv      per model and task: number of sessions, corpus WER/CER, median latencies
  by_model.csv     per model and source (live / file): same columns, for the model comparison
  errors.csv       recognition errors from scored sessions (reference -> output, type, count, where)
  ratings.csv      optional: questionnaire export (Google Form CSV) joined with the sessions by participant ID
  summary.md       the main tables in Markdown, ready to paste into the report
  wer_by_task.png, latency_by_participant.png

WER/CER of a group are corpus-level: total errors / total reference words (or characters), as in the
experiments. Only sessions with a participant ID or a score are included unless --all is given.

    python -m app.recap
    python -m app.recap --input sessions_20261212.zip --ratings "Feedback Aplikasi Live Transcribe.csv"
"""

from __future__ import annotations

import argparse
import io
import json
import zipfile
from collections import Counter
from pathlib import Path

import pandas as pd

from app.server import score_texts
from src.utils import project_path

DEFAULT_INPUT = "output/realtime_sessions"
DEFAULT_OUT = "output/realtime_recap"


# ---------------------------------------------------------------- loading
def iter_records(inputs: list[str]):
    """Yield (name, record) for every session JSON in the given folders, files or ZIPs (duplicates skipped)."""
    seen = set()
    for item in inputs:
        path = project_path(item) if not Path(item).is_absolute() else Path(item)
        if path.is_dir():
            sources = [(p.name, p.read_bytes) for p in sorted(path.glob("*.json"))]
        elif path.suffix.lower() == ".zip":
            zf = zipfile.ZipFile(path)
            sources = [(Path(n).name, (lambda n=n: zf.read(n))) for n in sorted(zf.namelist()) if n.endswith(".json")]
        elif path.suffix.lower() == ".json":
            sources = [(path.name, path.read_bytes)]
        else:
            raise SystemExit(f"Not a folder, .zip or .json: {item}")
        for name, read in sources:
            if name in seen:
                continue
            seen.add(name)
            try:
                yield name, json.loads(read().decode("utf-8"))
            except (json.JSONDecodeError, UnicodeDecodeError):
                print(f"skipped (not a session file): {name}")


def p50(summary: dict, key: str):
    stat = summary.get(key)
    return round(stat["p50"], 1) if isinstance(stat, dict) and stat.get("n") else None


def session_row(name: str, rec: dict) -> dict:
    s, score, model = rec.get("summary", {}), rec.get("score") or {}, rec.get("model", {})
    live = rec.get("source", "live") == "live"
    ref_chars = len(score_texts(score["reference"], "")["reference_normalized"]) if score.get("reference") else None
    return {
        "file": name,
        "created": rec.get("created"),
        "source": rec.get("source", "live"),
        "participant": rec.get("participant") or "",
        "task": rec.get("task") or "",
        "model": model.get("label") or model.get("model", ""),
        "audio_sec": s.get("session_audio_sec") if live else s.get("audio_sec"),
        "segments": s.get("segments"),
        "words_out": s.get("words"),
        "wer": score.get("wer"),
        "cer": score.get("cer"),
        "substitutions": score.get("substitutions"),
        "deletions": score.get("deletions"),
        "insertions": score.get("insertions"),
        "ref_words": score.get("ref_words"),
        "ref_chars": ref_chars,
        "first_partial_ms_p50": p50(s, "first_partial_latency_ms"),
        "update_ms_p50": p50(s, "partial_update_proc_ms"),
        "final_latency_ms_p50": p50(s, "final_latency_ms"),
        "final_proc_ms_p50": p50(s, "final_proc_ms"),
        "rtf": s.get("rtf_mean") if live else s.get("rtf_total"),
        "processing_sec": None if live else s.get("processing_sec"),
    }


# ---------------------------------------------------------------- tables
def corpus_rates(g: pd.DataFrame) -> pd.Series:
    scored = g.dropna(subset=["wer", "ref_words"])
    words = scored["ref_words"].sum()
    errors = (scored["substitutions"] + scored["deletions"] + scored["insertions"]).sum()
    chars = scored["ref_chars"].sum()
    char_errors = (scored["cer"] / 100 * scored["ref_chars"]).sum()
    return pd.Series({
        "sessions": len(g),
        "scored": len(scored),
        "wer": round(100 * errors / words, 2) if words else None,
        "cer": round(100 * char_errors / chars, 2) if chars else None,
        "first_partial_ms_p50": g["first_partial_ms_p50"].median(),
        "update_ms_p50": g["update_ms_p50"].median(),
        "final_latency_ms_p50": g["final_latency_ms_p50"].median(),
        "rtf": round(g["rtf"].mean(), 3) if g["rtf"].notna().any() else None,
        "audio_sec": round(g["audio_sec"].sum(), 1),
    })


def group_table(df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=keys)
    return df.groupby(keys, dropna=False).apply(corpus_rates, include_groups=False).reset_index()


def error_table(records: list[tuple[str, dict]]) -> pd.DataFrame:
    counts, where = Counter(), {}
    for name, rec in records:
        score = rec.get("score") or {}
        if not score.get("reference"):
            continue
        hyp = score.get("hypothesis") or rec.get("transcript", "")
        tag = "/".join(x for x in (rec.get("participant"), rec.get("task")) if x) or name
        for a in score_texts(score["reference"], hyp)["alignment"]:
            if a["type"] == "equal":
                continue
            key = (a["type"], a["ref"], a["hyp"])
            counts[key] += 1
            where.setdefault(key, set()).add(tag)
    rows = [{"type": t, "reference": r, "output": h, "count": n, "where": ", ".join(sorted(where[(t, r, h)]))}
            for (t, r, h), n in counts.most_common()]
    return pd.DataFrame(rows, columns=["type", "reference", "output", "count", "where"])


def ratings_table(path: str, sessions: pd.DataFrame) -> pd.DataFrame:
    """Join a questionnaire CSV with the sessions by participant ID (the column whose name contains 'ID')."""
    r = pd.read_csv(path)
    id_col = next((c for c in r.columns if "id" in c.lower()), None)
    if id_col is None:
        raise SystemExit(f"No participant ID column in {path}")
    r = r.rename(columns={id_col: "participant"})
    r["participant"] = r["participant"].astype(str).str.strip().str.upper()
    per_participant = group_table(sessions[sessions["participant"] != ""], ["participant"])
    return r.merge(per_participant[["participant", "wer", "cer", "first_partial_ms_p50", "final_latency_ms_p50"]],
                   on="participant", how="left")


# ---------------------------------------------------------------- plots
def plots(df: pd.DataFrame, out: Path) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    made = []
    scored = df[(df["participant"] != "") & (df["task"] != "") & df["wer"].notna()]
    if not scored.empty:
        pivot = scored.groupby(["participant", "task"])["wer"].mean().unstack("task")
        ax = pivot.plot.bar(figsize=(8, 4), rot=0, color=["#9bc53d", "#3b3b39", "#22c7e0"][:pivot.shape[1]])
        ax.set_ylabel("WER (%)"); ax.set_xlabel("Participant"); ax.set_title("WER per participant and task")
        ax.grid(axis="y", alpha=.3); plt.tight_layout(); plt.savefig(out / "wer_by_task.png", dpi=160); plt.close()
        made.append("wer_by_task.png")
    lat = df[df["participant"] != ""].groupby("participant")[["first_partial_ms_p50", "final_latency_ms_p50"]].median()
    lat = lat.dropna(how="all")
    if not lat.empty:
        ax = lat.rename(columns={"first_partial_ms_p50": "first partial", "final_latency_ms_p50": "final"}).plot.bar(
            figsize=(8, 4), rot=0, color=["#9bc53d", "#3b3b39"])
        ax.set_ylabel("Latency, median (ms)"); ax.set_xlabel("Participant"); ax.set_title("Latency per participant")
        ax.grid(axis="y", alpha=.3); plt.tight_layout(); plt.savefig(out / "latency_by_participant.png", dpi=160)
        plt.close()
        made.append("latency_by_participant.png")
    return made


def to_markdown(df: pd.DataFrame) -> str:
    if df.empty:
        return "_(no data)_\n"
    cols = list(df.columns)
    fmt = lambda v: "" if pd.isna(v) else (f"{v:g}" if isinstance(v, float) else str(v))
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- main
def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", nargs="+", default=[DEFAULT_INPUT], help="folders, .zip or .json files")
    parser.add_argument("--out", default=DEFAULT_OUT)
    parser.add_argument("--ratings", help="questionnaire CSV export (Google Form) with a participant ID column")
    parser.add_argument("--all", action="store_true", help="also include sessions without participant ID or score")
    args = parser.parse_args(argv)

    records = list(iter_records(args.input))
    if not args.all:
        records = [(n, r) for n, r in records if r.get("participant") or r.get("score")]
    out = project_path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    df = pd.DataFrame([session_row(n, r) for n, r in records])
    if df.empty:
        print("No sessions found (use --all to include sessions without participant ID or score).")
        return
    df = df.sort_values(["participant", "task", "created"])
    by_task = group_table(df, ["model", "task"])
    by_model = group_table(df, ["model", "source"])
    errors = error_table(records)

    df.to_csv(out / "sessions.csv", index=False)
    by_task.to_csv(out / "by_task.csv", index=False)
    by_model.to_csv(out / "by_model.csv", index=False)
    errors.to_csv(out / "errors.csv", index=False)
    made = plots(df, out)

    md = ["# Real-time app: session recap\n",
          f"{len(df)} sessions, {int(df['wer'].notna().sum())} with a WER score. "
          "WER/CER are corpus-level (total errors / total reference words). Latencies are medians of the "
          "per-session p50 values, in ms.\n",
          "## Per model and task\n", to_markdown(by_task),
          "## Per model and source\n", to_markdown(by_model),
          "## Most frequent recognition errors\n", to_markdown(errors.head(20))]
    if args.ratings:
        ratings = ratings_table(args.ratings, df)
        ratings.to_csv(out / "ratings.csv", index=False)
        numeric = ratings.select_dtypes("number").drop(columns=["wer", "cer", "first_partial_ms_p50",
                                                                "final_latency_ms_p50"], errors="ignore")
        means = numeric.mean().round(2).rename("mean").reset_index().rename(columns={"index": "question"})
        md += ["## Questionnaire (mean rating)\n", to_markdown(means)]
    (out / "summary.md").write_text("\n".join(md), encoding="utf-8")

    print(f"{len(df)} sessions -> {out}")
    for f in ["sessions.csv", "by_task.csv", "by_model.csv", "errors.csv"] + made + \
             (["ratings.csv"] if args.ratings else []) + ["summary.md"]:
        print("  " + f)


if __name__ == "__main__":
    main()
