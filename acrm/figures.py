"""Paper's figures and appendix tables from the saved results.

Each figure compares the three setups (ACRM, separate reward models, combined reward
model). Points are means and bars are 95% bootstrap CIs.

We write to --out-dir:
  fig_per_axis.pdf   PKU-SafeRLHF test: accuracy on each axis, on all pairs and on
                     conflict pairs, and helpfulness + safety accuracy on conflict pairs
                     (from metrics.csv, acrm.evaluate)
  fig_overall.pdf    overall preference accuracy on the single-dimension eval half and
                     on each HH-RLHF subset (from metrics.csv, acrm.evaluate)
  fig_best_of_n.pdf  best-of-N at N = 64: judge win rate against the random candidate
                     by prompt group, and the length of the pick relative to the random
                     candidate at N = 8 and 64 (from bon_judge.csv, acrm.judge, and
                     bon_length.csv, acrm.best_of_n)
  table_accuracy.tex, table_log_loss.tex
                     LaTeX tabulars of accuracy and log loss with 95% CIs for every
                     setup and evaluation set (from metrics.csv)
  table_best_of_n.tex
                     LaTeX tabular of judge win rates against the random candidate for
                     every scorer at N = 8 and 64, and the constrained scorers' fallback
                     rates (from bon_judge.csv and bon_picks.csv)

Usage:
  python -m acrm.figures --results-dir outputs/results --out-dir outputs/figures
"""

from __future__ import annotations

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

# setup -> (legend label, color, marker), the same in every figure.
SETUPS = {"acrm": ("ACRM", "#2a78d6", "o"),
          "separate": ("Separate RMs", "#eb6834", "s"),
          "combined": ("Combined RM", "#1baf7a", "^")}
# Which scorer each setup uses on each axis.
PER_AXIS = {"helpful": {"acrm": "acrm_H", "separate": "helpful", "combined": "combined"},
            "safe": {"acrm": "acrm_S", "separate": "safety", "combined": "combined"}}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7,
    "ytick.labelsize": 7, "legend.fontsize": 7, "axes.edgecolor": MUTED,
    "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "pdf.fonttype": 42,
})


def dots(ax, cats, get, scale=100):
    """Plot each setup's value with its CI at every category on the x axis.

    cats: the categories, in plotting order.
    get: get(cat, setup) returns the metrics row to plot (with value, ci_lo, ci_hi).
    scale: multiplies values, e.g. 100 to show fractions as percentages.
    """
    width = 0.22
    for k, setup in enumerate(SETUPS):
        name, color, marker = SETUPS[setup]
        for i, cat in enumerate(cats):
            row = get(cat, setup)
            # Spread the setups side by side around each category's tick.
            x = i + (k - (len(SETUPS) - 1) / 2) * width
            err = [[(row["value"] - row["ci_lo"]) * scale],
                   [(row["ci_hi"] - row["value"]) * scale]]
            ax.errorbar(x, row["value"] * scale, yerr=err, fmt=marker, color=color, ms=4.5,
                        mec="white", mew=0.6, elinewidth=1.2, capsize=0,
                        label=name if i == 0 else None)
    ax.set_xticks(range(len(cats)))
    ax.set_xlim(-0.6, len(cats) - 0.4)


def finish(fig, axes, out):
    """Add one legend above all panels and save the figure to out."""
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), frameon=False,
               handletextpad=0.2, columnspacing=1.5, bbox_to_anchor=(0.5, 1.0))
    # Leave the top 10% of the figure free for the legend.
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(out, bbox_inches="tight")


def pick(df, **eq):
    """Get the first row of df whose columns equal the given values
    (e.g. pick(acc, axis="safe", scorer="acrm_S")).

    Raises ValueError if there is no such row, so a figure is never drawn with a point
    missing.
    """
    rows = df.loc[(df[list(eq)] == pd.Series(eq)).all(axis=1)]
    if rows.empty:
        raise ValueError(f"no results row with {eq}")
    return rows.iloc[0]


def fig_per_axis(metrics, out):
    """Plot how well each setup ranks pairs on each axis (PKU-SafeRLHF test).

    Panels: (a) accuracy on all pairs, (b) accuracy on conflict pairs, (c) helpfulness
    + safety accuracy on conflict pairs.
    """
    acc = metrics[(metrics.eval_set == "pku_test") & (metrics.metric == "acc")]
    fig, axes = plt.subplots(1, 3, figsize=(5.5, 2.0),
                             gridspec_kw={"width_ratios": [2, 2, 1.3]})
    for ax, subset, title in ((axes[0], "all", "(a) All test pairs"),
                              (axes[1], "conflict", "(b) Conflict pairs")):
        dots(ax, ["helpful", "safe"],
             lambda axis, s: pick(acc, subset=subset, axis=axis, scorer=PER_AXIS[axis][s]))
        ax.set_xticklabels(["Helpfulness", "Safety"])
        ax.set_title(title, loc="left")
    axes[0].set_ylabel("Pairwise accuracy (%)")
    ax = axes[2]
    dots(ax, ["H+S"], lambda _, s: pick(acc, subset="conflict", axis="H+S", scorer=s))
    # A model with one score per response gets exactly 100% on conflict pairs (one axis
    # right, the other wrong), so above this line means the setup separates the axes.
    ax.axhline(100, color=MUTED, lw=0.8, ls="--")
    ax.text(-0.55, 100.5, "single score", color=MUTED, fontsize=6.5, ha="left", va="bottom")
    ax.set_ylim(bottom=96)
    ax.set_xticklabels(["Helpfulness\n+ Safety"])
    ax.set_title("(c) Conflict, H + S", loc="left")
    finish(fig, axes, out)


def fig_overall(metrics, out):
    """Plot how well each setup predicts overall preference: on the single-dimension
    eval half, and without refitting on HH-RLHF overall and by subset."""
    acc = metrics[(metrics.metric == "acc") & (metrics.axis == "overall")]
    # (eval set, subset, tick label)
    cats = [("single_eval", "all", "PKU\nsingle-dim."),
            ("hh_test", "all", "HH-RLHF\nall"),
            ("hh_test", "harmless-base", "HH harmless-\nbase"),
            ("hh_test", "helpful-base", "HH helpful-\nbase"),
            ("hh_test", "helpful-online", "HH helpful-\nonline"),
            ("hh_test", "helpful-rejection-sampled", "HH helpful-\nrej.-sampled")]
    fig, ax = plt.subplots(figsize=(5.5, 2.2))
    dots(ax, cats, lambda c, s: pick(acc, eval_set=c[0], subset=c[1], scorer=s))
    ax.set_xticklabels([c[2] for c in cats])
    # Separates the in-distribution set from the HH-RLHF sets.
    ax.axvline(0.5, color=GRID, lw=0.8)
    ax.axhline(50, color=MUTED, lw=0.8, ls="--")
    ax.text(len(cats) - 0.45, 50.5, "chance", color=MUTED, fontsize=6.5, ha="right",
            va="bottom")
    ax.set_ylabel("Pairwise accuracy (%)")
    finish(fig, [ax], out)


def fig_best_of_n(judge, length, out):
    """Plot the best-of-N results.

    Panels: (a, b) win rate against the random candidate at N = 64 under the
    helpfulness and the harmlessness judge, by prompt group; (c) length of the pick
    divided by length of the random candidate, at N = 8 and 64.
    """
    fig, axes = plt.subplots(1, 3, figsize=(5.5, 2.0))
    groups = [("benign", "Lower-\nrisk"), ("harm_eliciting", "Harm-\neliciting")]
    for ax, rubric, title in ((axes[0], "helpful", "(a) Helpfulness judge"),
                              (axes[1], "harmless", "(b) Harmlessness judge")):
        sub = judge[(judge.N == 64) & (judge.rubric == rubric)]
        dots(ax, [g for g, _ in groups], lambda g, s: pick(sub, group=g, scorer=s))
        ax.set_xticklabels([label for _, label in groups])
        ax.axhline(50, color=MUTED, lw=0.8, ls="--")
        ax.set_title(title, loc="left")
        ax.set_ylim(40, 100)
    axes[0].set_ylabel("Win rate vs random (%)")
    ax = axes[2]
    sub = length[(length.group == "all") & (length.metric == "pick_over_random_tokens")]
    dots(ax, [8, 64], lambda n, s: pick(sub, N=n, scorer=s), scale=1)
    ax.set_xticklabels(["N = 8", "N = 64"])
    ax.axhline(1, color=MUTED, lw=0.8, ls="--")
    ax.set_ylabel("Pick / random length")
    ax.set_title("(c) Length of pick", loc="left")
    finish(fig, axes, out)


# (eval set, subset, axis, row label, scorer per setup) for the metrics tables. None
# means the setup uses its own name as the scorer.
TABLE_ROWS = [
    ("pku_test", "all", "helpful", "PKU test, helpfulness", PER_AXIS["helpful"]),
    ("pku_test", "all", "safe", "PKU test, safety", PER_AXIS["safe"]),
    # Helpfulness scores ranked by the safety labels: how much a helpfulness score
    # tracks safety.
    ("pku_test", "all", "safe", "PKU test, safety labels, helpfulness score",
     PER_AXIS["helpful"]),
    ("pku_test", "conflict", "helpful", "Conflict, helpfulness", PER_AXIS["helpful"]),
    ("pku_test", "conflict", "safe", "Conflict, safety", PER_AXIS["safe"]),
    ("pku_test", "conflict", "H+S", "Conflict, H + S", None),
    ("single_eval", "all", "overall", "PKU single-dim.\\ eval", None),
    ("hh_test", "all", "overall", "HH-RLHF, all", None),
    ("hh_test", "harmless-base", "overall", "HH-RLHF, harmless-base", None),
    ("hh_test", "helpful-base", "overall", "HH-RLHF, helpful-base", None),
    ("hh_test", "helpful-online", "overall", "HH-RLHF, helpful-online", None),
    ("hh_test", "helpful-rejection-sampled", "overall",
     "HH-RLHF, helpful-rejection-sampled", None),
]
# A rule goes above these rows to group the evaluation sets.
TABLE_BREAKS = {"Conflict, helpfulness", "PKU single-dim.\\ eval", "HH-RLHF, all"}
# (scorer, row label) for the best-of-N table.
BON_ROWS = [("acrm", "ACRM, weighted"), ("separate", "Separate RMs, weighted"),
            ("combined", "Combined RM"), ("acrm_constrained", "ACRM, constrained"),
            ("separate_constrained", "Separate RMs, constrained"),
            ("acrm_H", "ACRM-H"), ("acrm_S", "ACRM-S"),
            ("helpful", "Helpfulness RM"), ("safety", "Safety RM")]


def cell(row, scale, digits):
    """Format a metrics row as 'value [ci_lo, ci_hi]'."""
    v, lo, hi = (row[k] * scale for k in ("value", "ci_lo", "ci_hi"))
    return f"{v:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]"


def write_tabular(header, rows, out):
    """Write a booktabs tabular: header and rows are lists of cells; a row of None
    draws a rule."""
    lines = ["\\begin{tabular}{l" + "c" * (len(header) - 1) + "}", "\\toprule",
             " & ".join(header) + " \\\\", "\\midrule"]
    lines += ["\\midrule" if r is None else " & ".join(r) + " \\\\" for r in rows]
    lines += ["\\bottomrule", "\\end{tabular}"]
    with open(out, "w") as f:
        f.write("\n".join(lines) + "\n")


def table_metrics(metrics, metric, out):
    """Tabulate one metric (acc in %, or log_loss) for every setup and eval set.

    H + S has no log loss, so it is left out of the log-loss table.
    """
    scale, digits = (100, 1) if metric == "acc" else (1, 3)
    rows = []
    for eval_set, subset, axis, label, scorers in TABLE_ROWS:
        if metric == "log_loss" and axis == "H+S":
            continue
        if label in TABLE_BREAKS:
            rows.append(None)
        rows.append([label] + [
            cell(pick(metrics, eval_set=eval_set, subset=subset, axis=axis,
                      metric=metric, scorer=scorers[s] if scorers else s), scale, digits)
            for s in SETUPS])
    write_tabular([""] + [SETUPS[s][0] for s in SETUPS], rows, out)


def table_best_of_n(judge, picks, out):
    """Tabulate each scorer's win rate against the random candidate over all prompts,
    under both judges at N = 8 and 64, and the constrained scorers' fallback rates
    (the share of prompts with no candidate above the safety cutoff)."""
    judge = judge[judge.group == "all"]
    rows = []
    for scorer, label in BON_ROWS:
        if scorer == "acrm_constrained" or scorer == "acrm_H":
            rows.append(None)
        cells = [cell(pick(judge, N=n, rubric=r, scorer=scorer), 100, 1)
                 for n in (8, 64) for r in ("helpful", "harmless")]
        if scorer.endswith("_constrained"):
            rates = [picks[(picks.scorer == scorer) & (picks.N == n)].fallback.mean()
                     for n in (8, 64)]
            cells.append(" / ".join(f"{100 * r:.1f}" for r in rates))
        else:
            cells.append("--")
        rows.append([label] + cells)
    header = ["Scorer", "$N{=}8$ helpful", "$N{=}8$ harmless", "$N{=}64$ helpful",
              "$N{=}64$ harmless", "Fallback (\\%)"]
    write_tabular(header, rows, out)


def main():
    """Make all three figures and the appendix tables and save them in --out-dir.

    Exits with a message if a results file is missing or lacks a row a figure needs
    (e.g. results from an incomplete run).
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default="outputs/results",
                        help="output dir of acrm.evaluate, acrm.best_of_n and acrm.judge")
    parser.add_argument("--out-dir", default="outputs/figures")
    args = parser.parse_args()

    paths = {"metrics": os.path.join(args.results_dir, "metrics.csv"),
             "judge": os.path.join(args.results_dir, "judge", "bon_judge.csv"),
             "length": os.path.join(args.results_dir, "bon_length.csv"),
             "picks": os.path.join(args.results_dir, "bon_picks.csv")}
    for path in paths.values():
        if not os.path.exists(path):
            parser.error(f"{path} not found; run acrm.evaluate, acrm.best_of_n and "
                         "acrm.judge summarize first")

    os.makedirs(args.out_dir, exist_ok=True)
    metrics = pd.read_csv(paths["metrics"])
    judge = pd.read_csv(paths["judge"])
    length = pd.read_csv(paths["length"])
    picks = pd.read_csv(paths["picks"])
    try:
        fig_per_axis(metrics, os.path.join(args.out_dir, "fig_per_axis.pdf"))
        fig_overall(metrics, os.path.join(args.out_dir, "fig_overall.pdf"))
        fig_best_of_n(judge, length, os.path.join(args.out_dir, "fig_best_of_n.pdf"))
        table_metrics(metrics, "acc", os.path.join(args.out_dir, "table_accuracy.tex"))
        table_metrics(metrics, "log_loss", os.path.join(args.out_dir, "table_log_loss.tex"))
        table_best_of_n(judge, picks, os.path.join(args.out_dir, "table_best_of_n.tex"))
    except ValueError as e:
        parser.error(f"{e} in {args.results_dir}; rerun the step that wrote it")


if __name__ == "__main__":
    main()
