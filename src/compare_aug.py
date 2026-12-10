"""Compare an extension CNN-BiLSTM-CTC (noise augmentation or SpecAugment) with the baseline on the same test mixtures.

Reads the final baseline predictions (tag `test`, read only) and the predictions of the extension model:
by default the noise-augmented model (tag `test_aug`, written by
`src.inference --models custom_cnn_bilstm_ctc_aug --split test --tag-suffix aug`); with
`--model custom_cnn_bilstm_ctc_specaug --tag test_specaug` the SpecAugment model.
In the output tables, the `_aug` columns always hold the extension model given by --model.
Before scoring it checks that both files hold the same (utt_id, condition, realization) rows with identical
references. Scoring uses the functions of src.evaluate (same normalization, same error counts).

The difference (aug - baseline, in percentage points) has a paired bootstrap confidence interval: each
resample draws the utterance rows again with replacement and uses the same draw for both models.
Settings (resamples, level, seed) come from the `evaluation` and `project` config blocks.

Writes (<tag> = test_aug by default, <name> = the tag without "test_"):
    output/results/<tag>/comparison_by_condition.csv
    output/results/<tag>/comparison_by_noise_category.csv
    output/plots/<tag>/wer_vs_snr_<name>.png, cer_vs_snr_<name>.png, wer_delta_by_noise_category.png

Usage:
    python -m src.compare_aug [--config PATH]
    python -m src.compare_aug --model custom_cnn_bilstm_ctc_specaug --tag test_specaug
"""

from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.evaluate import (CONDITION_LABELS, CONDITION_ORDER, GRID, PLOT_STYLE, TEXT,  # noqa: E402
                          model_label, noise_label, plot_metric_vs_snr, save_figure, score_predictions)
from src.utils import ensure_dir, get_logger, load_config, project_path, results_path, save_json  # noqa: E402

log = get_logger("compare_aug")
BASE_MODEL, AUG_MODEL = "custom_cnn_bilstm_ctc", "custom_cnn_bilstm_ctc_aug"
BASE_TAG, AUG_TAG = "test", "test_aug"
KEY = ["utt_id", "condition", "realization"]
ALL_NOISY = "all_noisy"


def load_predictions(cfg: dict, model: str = AUG_MODEL, tag: str = AUG_TAG) -> tuple[pd.DataFrame, pd.DataFrame]:
    pred_dir = project_path(cfg["paths"]["predictions_dir"])
    base = pd.read_csv(pred_dir / f"predictions_{BASE_TAG}_{BASE_MODEL}.csv", keep_default_na=False)
    aug = pd.read_csv(pred_dir / f"predictions_{tag}_{model}.csv", keep_default_na=False)
    return base, aug


def _keys(df: pd.DataFrame) -> pd.Series:
    return df[KEY].astype(str).agg("|".join, axis=1)


def check_pairing(base: pd.DataFrame, aug: pd.DataFrame) -> None:
    """Both models must have exactly the same rows and the same reference for each row."""
    for name, df in (("baseline", base), ("aug", aug)):
        dup = _keys(df).duplicated()
        if dup.any():
            raise ValueError(f"{name} predictions have {int(dup.sum())} duplicate {KEY} rows")
    kb, ka = set(_keys(base)), set(_keys(aug))
    if kb != ka:
        raise ValueError(f"Row sets differ: {len(kb - ka)} only in baseline, {len(ka - kb)} only in aug")
    refs = base.assign(_k=_keys(base)).set_index("_k")["reference"]
    refs_aug = aug.assign(_k=_keys(aug)).set_index("_k")["reference"].reindex(refs.index)
    diff = refs != refs_aug
    if diff.any():
        raise ValueError(f"{int(diff.sum())} rows have different references in the two prediction files")


def _failed(df: pd.DataFrame) -> pd.Series:
    if "failed" not in df:
        return pd.Series(False, index=df.index)
    return df["failed"].astype(str).str.lower().eq("true")


def paired_rows(base: pd.DataFrame, aug: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """One row per (utt_id, condition, realization) with the error counts of both models.
    Rows from a failed inference batch of either model are left out for both."""
    check_pairing(base, aug)
    bad = set(_keys(base)[_failed(base)]) | set(_keys(aug)[_failed(aug)])
    if bad:
        log.warning("Excluding %d rows from failed inference batches (both models)", len(bad))
    base, aug = base[~_keys(base).isin(bad)], aug[~_keys(aug).isin(bad)]
    cols = ["word_errors", "ref_words", "char_errors", "ref_chars"]
    sb = score_predictions(base, cfg)
    sa = score_predictions(aug, cfg)
    merged = sb[KEY + ["noise_category"] + cols].merge(sa[KEY + cols], on=KEY, suffixes=("_base", "_aug"),
                                                         validate="one_to_one")
    if len(merged) != len(sb) or len(merged) != len(sa):
        raise ValueError("Scored rows differ between the models (empty references dropped unequally)")
    return merged


def paired_bootstrap_delta(err_b: np.ndarray, err_a: np.ndarray, n: np.ndarray, resamples: int, level: float,
                           seed: int, chunk: int = 100) -> tuple[float, float]:
    """CI of (rate_aug - rate_base) * 100: resample rows with replacement, same rows for both models."""
    rng = np.random.default_rng(seed)
    deltas = []
    for start in range(0, resamples, chunk):  # in chunks to keep memory small on 15k-row conditions
        picks = rng.integers(0, len(n), size=(min(chunk, resamples - start), len(n)))
        tot = n[picks].sum(axis=1)
        deltas.append((err_a[picks].sum(axis=1) - err_b[picks].sum(axis=1)) / tot * 100)
    deltas = np.concatenate(deltas)
    return float(np.percentile(deltas, (1 - level) / 2 * 100)), float(np.percentile(deltas, (1 + level) / 2 * 100))


def compare_group(g: pd.DataFrame, cfg: dict) -> dict:
    """WER and CER of both models on the rows in `g`, their difference and its paired 95 % CI."""
    resamples = cfg["evaluation"]["bootstrap_resamples"]
    level = cfg["evaluation"]["confidence_level"]
    seed = cfg["project"]["seed"]
    row = {"n_utterances": g["utt_id"].nunique(), "n_rows": len(g)}
    for metric, errors, length in (("wer", "word_errors", "ref_words"), ("cer", "char_errors", "ref_chars")):
        err_base = g[f"{errors}_base"].to_numpy(float)
        err_aug = g[f"{errors}_aug"].to_numpy(float)
        n = g[f"{length}_base"].to_numpy(float)  # same references, so the same length for both models
        rate_base = err_base.sum() / n.sum() * 100
        rate_aug = err_aug.sum() / n.sum() * 100
        if len(g) > 1:
            low, high = paired_bootstrap_delta(err_base, err_aug, n, resamples, level, seed)
        else:
            low, high = np.nan, np.nan
        row[f"{metric}_base"] = rate_base
        row[f"{metric}_aug"] = rate_aug
        row[f"{metric}_delta"] = rate_aug - rate_base
        row[f"{metric}_delta_ci_low"] = low
        row[f"{metric}_delta_ci_high"] = high
        row[f"{metric}_delta_significant"] = bool(low > 0 or high < 0)  # CI excludes 0 (False if NaN)
    return row


def by_condition(merged: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    rows = []
    for cond in [c for c in CONDITION_ORDER if c in set(merged["condition"])]:
        rows.append({"condition": cond, **compare_group(merged[merged["condition"] == cond], cfg)})
    noisy = merged[merged["condition"] != "clean"]
    if len(noisy):
        rows.append({"condition": ALL_NOISY, **compare_group(noisy, cfg)})
    return pd.DataFrame(rows)


def by_noise_category(merged: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    noisy = merged[merged["condition"] != "clean"]
    rows = []
    for cat in sorted(noisy["noise_category"].unique()):
        g = noisy[noisy["noise_category"] == cat]
        for cond in [c for c in CONDITION_ORDER if c in set(g["condition"])]:
            rows.append({"noise_category": cat, "condition": cond, **compare_group(g[g["condition"] == cond], cfg)})
        rows.append({"noise_category": cat, "condition": ALL_NOISY, **compare_group(g, cfg)})
    return pd.DataFrame(rows)


def long_format(by_cond: pd.DataFrame, model: str = AUG_MODEL) -> pd.DataFrame:
    """Per model and condition, in the layout plot_metric_vs_snr expects (no per-model CI band)."""
    rows = []
    for _, r in by_cond[by_cond["condition"] != ALL_NOISY].iterrows():
        for name, sfx in ((BASE_MODEL, "base"), (model, "aug")):
            rows.append({"model": name, "condition": r["condition"], "wer": r[f"wer_{sfx}"], "cer": r[f"cer_{sfx}"]})
    return pd.DataFrame(rows)


def plot_category_deltas(by_cat: pd.DataFrame, title: str = "WER change with noise augmentation"):
    """WER change (aug - baseline) per noise category and SNR, with the paired 95 % CI."""
    data = by_cat[by_cat["condition"] != ALL_NOISY]
    cats = sorted(data["noise_category"].unique())
    conds = [c for c in CONDITION_ORDER if c in set(data["condition"])]
    x, width = np.arange(len(cats)), 0.8 / max(1, len(conds))
    shades = ["#d9c2e6", "#b58bcd", "#8e44ad", "#5e2577"]
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for j, cond in enumerate(conds):
        g = data[data["condition"] == cond].set_index("noise_category").loc[cats]
        err = np.vstack([g["wer_delta"] - g["wer_delta_ci_low"], g["wer_delta_ci_high"] - g["wer_delta"]])
        ax.bar(x + (j - (len(conds) - 1) / 2) * width, g["wer_delta"], width, yerr=err, capsize=2,
               color=shades[j % len(shades)], label=CONDITION_LABELS.get(cond, cond), error_kw={"elinewidth": 0.8})
    ax.axhline(0, color=TEXT, linewidth=0.8)
    ax.set_xticks(x, [noise_label(c) for c in cats])
    ax.set_ylabel("WER change (percentage points)")
    ax.set_title(f"{title} per noise category (below 0 = better)")
    ax.grid(axis="y", color=GRID)
    ax.legend(title="SNR", loc="best")
    return fig


def compare(cfg: dict, model: str = AUG_MODEL, tag: str = AUG_TAG) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare `model` (predictions with tag `tag`) with the baseline; outputs go to the folders of `tag`."""
    name = tag.removeprefix("test_")  # plot file suffix: "aug" for test_aug, "specaug" for test_specaug
    base, aug = load_predictions(cfg, model, tag)
    merged = paired_rows(base, aug, cfg)
    log.info("Paired rows: %d (%d utterances)", len(merged), merged["utt_id"].nunique())
    cond, cat = by_condition(merged, cfg), by_noise_category(merged, cfg)
    res_dir = ensure_dir(results_path(cfg, tag))
    cond.to_csv(res_dir / "comparison_by_condition.csv", index=False)
    cat.to_csv(res_dir / "comparison_by_noise_category.csv", index=False)
    save_json({"baseline": f"predictions_{BASE_TAG}_{BASE_MODEL}.csv", "aug": f"predictions_{tag}_{model}.csv",
               "n_rows": len(merged), "n_utterances": int(merged["utt_id"].nunique()),
               "bootstrap": {"resamples": cfg["evaluation"]["bootstrap_resamples"],
                             "level": cfg["evaluation"]["confidence_level"], "seed": cfg["project"]["seed"],
                             "unit": "utterance rows, paired (same draw for both models)"},
               "delta": "aug - baseline, percentage points"}, res_dir / "comparison_info.json")

    plots_dir = ensure_dir(project_path(cfg["paths"]["plots_dir"]) / tag)
    plt.rcParams.update(PLOT_STYLE)
    long = long_format(cond, model)
    order = [c for c in CONDITION_ORDER if c in set(long["condition"])]
    for metric in ("wer", "cer"):
        save_figure(plot_metric_vs_snr(long, order, metric), plots_dir / f"{metric}_vs_snr_{name}.png")
    if len(cat):
        title = "WER change with noise augmentation" if model == AUG_MODEL else f"WER change of {model_label(model)}"
        save_figure(plot_category_deltas(cat, title), plots_dir / "wer_delta_by_noise_category.png")
    log.info("Wrote %s and plots in %s (%s vs %s)", res_dir, plots_dir, model_label(model), model_label(BASE_MODEL))
    return cond, cat


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=None)
    parser.add_argument("--model", default=AUG_MODEL, choices=[AUG_MODEL, "custom_cnn_bilstm_ctc_specaug"],
                        help="Extension model compared with the baseline")
    parser.add_argument("--tag", default=AUG_TAG, help="Prediction tag of that model, e.g. test_specaug")
    args = parser.parse_args()
    if args.tag in (BASE_TAG, "test_pilot"):
        parser.error(f"--tag {args.tag} is a main-study tag; use the extension tag (e.g. test_aug, test_specaug)")
    cond, _ = compare(load_config(args.config), args.model, args.tag)
    print(cond.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
