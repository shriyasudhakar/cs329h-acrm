"""Pairwise metrics from the scores written by acrm.score.

Input: acrm.score writes one score CSV per trained model (acrm, helpful, safety,
combined) and data set, at <scores-dir>/<model>/<set>.csv. Each row is one preference
pair with that model's reward for the chosen and the rejected response.

Per-axis (PKU-SafeRLHF test): accuracy and log loss of every model on each axis, on
    all pairs and on the conflict subset (pairs where the helpful and the safe winner
    differ).
Overall (PKU-SafeRLHF-single-dimension): fit weights alpha on the fit half by
    maximizing the Bradley-Terry likelihood of sum_k alpha_k * (r_k(chosen) - r_k(rejected)),
    then report on the eval half.
Out of distribution (HH-RLHF test): the same weights, without refitting, overall and per
    HH-RLHF subset (harmless-base and the three helpful subsets).

Log loss is -log sigmoid(margin). Ties count as half correct. 95% CIs are
percentile bootstrap; comparisons between models reuse the same resamples (paired).

Writes metrics.csv (one row per eval set, subset, axis, scorer and metric, with value,
CI and number of pairs; scorer "a - b" rows are paired differences) and alphas.json
(the fitted weights) to --out-dir.

Usage:
  python -m acrm.evaluate --scores-dir outputs/scores --out-dir outputs/results
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit

from acrm.data import AXES, HELPFUL, HH_SUBSETS, SAFE, load_hh_subsets

# Each scorer is one score from one model: scorer -> (model, column suffix), i.e. which
# model's score CSVs to read and which chosen/rejected columns in them.
# ACRM gives two scorers: helpfulness and safety.
SCORERS = {
    "acrm_H": ("acrm", "_" + HELPFUL),
    "acrm_S": ("acrm", "_" + SAFE),
    "helpful": ("helpful", ""),
    "safety": ("safety", ""),
    "combined": ("combined", ""),
}
# acrm: our model that scores each axis given its criterion (acrm_H, acrm_S).
# separate: two models, Safe RLHF's helpfulness reward model and safety cost model.
# combined: one model trained on overall labels.

# Which scorer each two-score setup uses to judge each axis.
MATCHED = {"acrm": {HELPFUL: "acrm_H", SAFE: "acrm_S"},
           "separate": {HELPFUL: "helpful", SAFE: "safety"}}
# Overall preference: each combo is a weighted sum of these scorers, weights fit by fit_alpha.
# The single-scorer combos show how well each score alone predicts overall preference.
COMBOS = {
    "acrm": ("acrm_H", "acrm_S"),
    "separate": ("helpful", "safety"),
    "combined": ("combined",),
    "acrm_H": ("acrm_H",), "acrm_S": ("acrm_S",), "helpful": ("helpful",), "safety": ("safety",),
}
COMPARISONS = (("acrm", "separate"), ("acrm", "combined"))


def load_margins(scores_dir: str, eval_set: str, select=None) -> dict:
    """Read saved scores and turn them into preference margins, the input to every metric.

    Returns {scorer: numpy array of r(chosen) - r(rejected), one per pair}. A positive
    margin means the scorer agrees with the label.

    scores_dir: output dir of acrm.score, with one subdirectory per model.
    eval_set: which pair set to read (pku_test, single_fit, single_eval or hh_test),
        i.e. <scores_dir>/<model>/<eval_set>.csv.
    select: optional function from the scores DataFrame to a boolean mask of rows to keep.

    Scorers whose model has no CSV for eval_set are left out. All models' CSVs for a set
    list the same pairs in the same order (acrm.score loads them identically), so index i
    is the same pair for every scorer.
    """
    margins = {}
    for scorer, (model, suffix) in SCORERS.items():
        path = os.path.join(scores_dir, model, f"{eval_set}.csv")
        if not os.path.exists(path):
            continue
        df = pd.read_csv(path)
        if select is not None:
            df = df[select(df)]
        margins[scorer] = (df["chosen" + suffix] - df["rejected" + suffix]).to_numpy()
    return margins


def accuracy(m):
    """Whether a scorer ranks each pair the same way as the label.

    m: margins from load_margins. Returns one value per pair: 1 if chosen scores
    higher, 0.5 on a tie, else 0; its mean is pairwise accuracy.
    """
    return (m > 0) + 0.5 * (m == 0)


def log_loss(m):
    """How confidently right each margin is, under the Bradley-Terry model.

    m: margins from load_margins. Returns -log sigmoid(m) per pair: near 0 for a large
    correct margin, large for a confident wrong one. Computed as log(1 + exp(-m)) with
    logaddexp, which does not overflow for large |m|.
    """
    return np.logaddexp(0, -m)


METRICS = (("acc", accuracy), ("log_loss", log_loss))


def bootstrap_idx(n: int, n_boot: int, seed: int):
    """Resampling indices for bootstrap confidence intervals over n items.

    n_boot: number of resamples. seed: makes the CIs reproducible.

    Returns: (n_boot, n) array; each row is one bootstrap resample, i.e. n item
    indices drawn with replacement. summarize() takes the metric's mean on each row
    and reads the 95% CI from the spread of those means.

    Note: callers reuse the same indices for every scorer on the same items, so a
    difference between two scorers is resampled pair by pair (a paired CI).
    """
    return np.random.default_rng(seed).integers(0, n, size=(n_boot, n))


def summarize(per_item, idx, **labels) -> dict:
    """Turn per-pair values into one metrics.csv row: their mean and a 95% bootstrap CI.

    per_item: one value per pair (e.g. accuracy() or log_loss() of the margins, or the
        difference of two such arrays).
    idx: resampling indices from bootstrap_idx.
    labels: identifying columns for the row (eval_set, subset, axis, scorer, metric).

    Returns {**labels, value, ci_lo, ci_hi, n}, where n is the number of pairs.
    """
    lo, hi = np.percentile(per_item[idx].mean(axis=1), [2.5, 97.5])
    return {**labels, "value": per_item.mean(), "ci_lo": lo, "ci_hi": hi, "n": len(per_item)}


def per_axis(scores_dir, n_boot, seed):
    """How well each model ranks pairs on each axis separately (PKU-SafeRLHF test).

    For the helpfulness and the safety axis, on all pairs and on conflict pairs only,
    reports each scorer's accuracy and log loss, and ACRM minus the matching separate
    model. Also reports helpfulness accuracy + safety accuracy (axis "H+S"), which tests
    whether a setup can rank a conflict pair one way for helpfulness and the other way
    for safety.

    Returns a list of metrics.csv rows (see summarize).
    """
    rows = []
    for subset in ("all", "conflict"):
        # Helpful and safe pairs come from the same PKU rows in the same order, so
        # index i on both axes is the same row and resampling rows keeps them paired.
        by_axis = {}
        for axis in AXES:
            # axis=axis binds this iteration's axis (a plain closure would see the last one).
            def select(df, axis=axis):
                keep = df["axis"] == axis
                if subset == "conflict":
                    keep &= df["conflict"]
                return keep
            by_axis[axis] = load_margins(scores_dir, "pku_test", select)
        n = len(next(iter(by_axis[HELPFUL].values())))  # number of PKU rows in this subset
        idx = bootstrap_idx(n, n_boot, seed)
        labels = {"eval_set": "pku_test", "subset": subset}

        for axis, margins in by_axis.items():
            for scorer, m in margins.items():
                for metric, fn in METRICS:
                    rows.append(summarize(fn(m), idx, **labels, axis=axis, scorer=scorer,
                                          metric=metric))
            for a, b in (("acrm_H", "helpful"), ("acrm_S", "safety")):
                if a in margins and b in margins:
                    for metric, fn in METRICS:
                        rows.append(summarize(fn(margins[a]) - fn(margins[b]), idx, **labels,
                                              axis=axis, scorer=f"{a} - {b}", metric=metric))

        # Helpfulness accuracy + safety accuracy per row. On a conflict row the helpful
        # winner is the safe loser, so any single score gets exactly one axis right and
        # sums to 100% (up to ties); above 100% needs a different score for each axis.
        sums = {s: accuracy(by_axis[HELPFUL][s]) + accuracy(by_axis[SAFE][s])
                for s in by_axis[HELPFUL]}
        for setup, use in MATCHED.items():
            if all(use[a] in by_axis[a] for a in AXES):
                sums[setup] = (accuracy(by_axis[HELPFUL][use[HELPFUL]])
                               + accuracy(by_axis[SAFE][use[SAFE]]))
        for scorer, v in sums.items():
            rows.append(summarize(v, idx, **labels, axis="H+S", scorer=scorer, metric="acc"))
        if "acrm" in sums and "separate" in sums:
            rows.append(summarize(sums["acrm"] - sums["separate"], idx, **labels, axis="H+S",
                                  scorer="acrm - separate", metric="acc"))
    return rows


def fit_alpha(X):
    """Learn how much weight to give each score when combining them into one preference.

    X: (pairs x scorers) matrix of margins r_k(chosen) - r_k(rejected).

    Returns the weights alpha that maximize the Bradley-Terry likelihood
    mean log sigmoid(X @ alpha), e.g. how likely the combined score makes the labeled
    winner. This is logistic regression without an intercept: none is needed, because
    swapping chosen and rejected flips every margin's sign.

    Note: for a single scorer the weight only rescales its margins, so accuracy is
    unchanged (when the weight is positive) and only log loss improves.
    """
    # Unconstrained weights, starting from 1. nll returns (loss, gradient) for L-BFGS.
    def nll(alpha):
        z = X @ alpha
        # d/dz log(1 + e^-z) = -sigmoid(-z), so the gradient of the mean loss is
        # -mean(sigmoid(-z) * X).
        return log_loss(z).mean(), -(expit(-z)[:, None] * X).mean(axis=0)
    return minimize(nll, np.ones(X.shape[1]), jac=True, method="L-BFGS-B").x


def stack(margins, scorers):
    """Put the margins of the given scorers side by side, as the input to fit_alpha and
    to the weighted sum. Returns a (pairs x scorers) matrix."""
    return np.stack([margins[s] for s in scorers], axis=1)


def overall(scores_dir, n_boot, seed):
    """How well each setup predicts overall preference, after combining its scores.

    Fits each combo's weights on single_fit (fit_alpha), then reports accuracy and log
    loss of the weighted sum on single_eval and, with the same weights (no refitting),
    on hh_test, overall and per HH-RLHF subset. Also reports the COMPARISONS
    differences ("a - b" rows).

    Returns (metrics.csv rows, fitted weights as {combo: {scorer: weight}}).
    """
    fit = load_margins(scores_dir, "single_fit")
    alphas = {name: fit_alpha(stack(fit, parts)).tolist()
              for name, parts in COMBOS.items() if all(s in fit for s in parts)}

    rows = []
    for eval_set in ("single_eval", "hh_test"):
        margins = load_margins(scores_dir, eval_set)
        if not margins:
            continue
        combined = {name: stack(margins, COMBOS[name]) @ np.array(a)
                    for name, a in alphas.items()}
        n = len(next(iter(combined.values())))
        subsets = {"all": np.ones(n, dtype=bool)}
        if eval_set == "hh_test":
            # scoring with --max-pairs keeps the first n pairs, so keep the first n names
            # as a result
            names = np.array(load_hh_subsets("test"))[:n]
            subsets |= {s: names == s for s in HH_SUBSETS}
        for subset, keep in subsets.items():
            idx = bootstrap_idx(int(keep.sum()), n_boot, seed)
            labels = {"eval_set": eval_set, "subset": subset, "axis": "overall"}
            for name, m in combined.items():
                for metric, fn in METRICS:
                    rows.append(summarize(fn(m[keep]), idx, **labels, scorer=name,
                                          metric=metric))
            for a, b in COMPARISONS:
                if a in combined and b in combined:
                    for metric, fn in METRICS:
                        diff = fn(combined[a][keep]) - fn(combined[b][keep])
                        rows.append(summarize(diff, idx, **labels, scorer=f"{a} - {b}",
                                              metric=metric))
    return rows, {name: dict(zip(COMBOS[name], a)) for name, a in alphas.items()}


def main():
    """Compute every metric from acrm.score's outputs and save them.

    Writes metrics.csv and alphas.json to --out-dir and prints the accuracy rows and
    the weights. Exits with a message if pku_test or single_fit scores are missing.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--scores-dir", default="outputs/scores",
                        help="output dir of acrm.score (one subdirectory per model)")
    parser.add_argument("--out-dir", default="outputs/results")
    parser.add_argument("--n-boot", type=int, default=1000, help="bootstrap resamples")
    parser.add_argument("--seed", type=int, default=0, help="seed for bootstrap resampling")
    args = parser.parse_args()

    for eval_set in ("pku_test", "single_fit"):
        if not load_margins(args.scores_dir, eval_set):
            parser.error(f"no {eval_set}.csv under {args.scores_dir}/<model>/; "
                         "run acrm.score first")

    per_axis_rows = per_axis(args.scores_dir, args.n_boot, args.seed)
    overall_rows, alphas = overall(args.scores_dir, args.n_boot, args.seed)
    results = pd.DataFrame(per_axis_rows + overall_rows)[
        ["eval_set", "subset", "axis", "scorer", "metric", "value", "ci_lo", "ci_hi", "n"]]

    os.makedirs(args.out_dir, exist_ok=True)
    results.to_csv(os.path.join(args.out_dir, "metrics.csv"), index=False)
    with open(os.path.join(args.out_dir, "alphas.json"), "w") as f:
        json.dump(alphas, f, indent=2)

    with pd.option_context("display.max_rows", None, "display.width", 200):
        print(results[results.metric == "acc"].round(4).to_string(index=False))
    print(json.dumps(alphas, indent=2))


if __name__ == "__main__":
    main()
