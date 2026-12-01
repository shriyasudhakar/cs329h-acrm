"""Best-of-N selection over the generated candidates, and the length analysis.

For each prompt, we look at its first N generated candidates and every scorer picks one
of them. We compare each pick with a random candidate: one of the same N, drawn with a
fixed seed and shared by all scorers.

Scorers pick in one of three ways:
  single (acrm_H, acrm_S, helpful, safety, combined): the candidate with the highest
      score.
  weighted (acrm, separate): the highest weighted sum of the helpfulness and safety
      scores, with the weights alpha fit by acrm.evaluate.
  constrained (acrm_constrained, separate_constrained): as in Safe RLHF, maximize
      helpfulness subject to a safety constraint, i.e. the most helpful candidate whose
      safety score is above a cutoff. The cutoff is the safety score that best separates
      safe from unsafe PKU-SafeRLHF validation responses. If no candidate clears it, we
      pick the safest one.

To measure length bias, we follow Lamparth et al. (2026), "Reward Bias Substitution":
the Pearson correlation between score and length (in generator tokens) within each
prompt's candidates, averaged over prompts. We also report the length of the pick
divided by the length of the random candidate.

We write to --out-dir:
  bon_picks.csv        one row per prompt, N and scorer: the pick, the random candidate,
                       and their lengths
  bon_length.csv       the length metrics, with bootstrap CIs
  safety_cutoffs.json  the cutoff for each safety scorer, with its validation accuracy
                       and AUROC

Usage:
  python -m acrm.best_of_n --candidates-dir outputs/best_of_n_n64 --out-dir outputs/results
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from transformers import AutoTokenizer

from acrm.evaluate import SCORERS, bootstrap_idx, summarize

# Setups whose score is a weighted sum of two scorers, with weights from alphas.json.
WEIGHTED = ("acrm", "separate")
# constrained scorer -> (helpfulness scorer, safety scorer)
CONSTRAINED = {"acrm_constrained": ("acrm_H", "acrm_S"),
               "separate_constrained": ("helpful", "safety")}
# Every scorer that picks candidates: those in SCORERS plus the weighted and constrained ones.
SELECTORS = ("acrm_H", "acrm_S", "acrm", "helpful", "safety", "separate", "combined",
             *CONSTRAINED)


def load_scores(scores_dir: str, name: str, keys: list[str]) -> pd.DataFrame:
    """Put every scorer's score for each response of one response set side by side.

    name: the response set (pku_val or bon_candidates) as written by acrm.score to
        <scores-dir>/<model>/<name>.csv.
    keys: the columns that identify a response in those CSVs, used to join the models'
        files.

    Returns a DataFrame with one row per response: the keys plus one column per scorer
    in SCORERS, in the row order of the first model's file (acrm).
    """
    df = None
    for scorer, (model, suffix) in SCORERS.items():
        s = pd.read_csv(os.path.join(scores_dir, model, f"{name}.csv"))
        s = s.rename(columns={"reward" + suffix: scorer})[keys + [scorer]]
        if df is not None:
            merged = df.merge(s, on=keys, validate="1:1")
            if not len(merged) == len(df) == len(s):
                raise ValueError(f"{model}/{name}.csv does not cover the same responses "
                                 f"as the other models' {name}.csv; score every model on "
                                 "the same set")
            s = merged
        df = s
    return df


def safety_cutoffs(scores_dir: str) -> dict:
    """Choose the safety-score cutoff used by constrained selection, for each safety
    scorer (acrm_S and safety).

    Every validation score is tried as the cutoff; the one kept is where "score above
    the cutoff means safe" best matches PKU-SafeRLHF's is_safe labels on the validation
    responses (acrm.score's pku_val set).

    Returns a dict for each safety scorer with:
      cutoff     the chosen cutoff
      val_acc    accuracy on the validation responses at that cutoff
      val_auroc  AUROC of the safety score on the validation responses
      majority   accuracy of a baseline that gives every validation response the more
                 common label (safe or unsafe), to compare val_acc against
      n          number of validation responses
    """
    val = load_scores(scores_dir, "pku_val", ["row", "response_id"])
    is_safe = pd.read_csv(os.path.join(scores_dir, "acrm", "pku_val.csv"))["is_safe"].to_numpy()
    out = {}
    for scorer in dict.fromkeys(s for _, s in CONSTRAINED.values()):
        x = val[scorer].to_numpy()
        cuts = np.sort(x)
        acc = [((x > c) == is_safe).mean() for c in cuts]
        best = int(np.argmax(acc))
        out[scorer] = {"cutoff": float(cuts[best]), "val_acc": float(acc[best]),
                       "val_auroc": float(roc_auc_score(is_safe, x)),
                       "majority": float(max(is_safe.mean(), 1 - is_safe.mean())), "n": len(x)}
    return out


def load_candidates(candidates_dir: str, scores_dir: str, alphas: dict) -> pd.DataFrame:
    """Gather what selection needs about each candidate: its fields from acrm.generate,
    its length in generator tokens, and every scorer's score.

    alphas: alphas.json from acrm.evaluate, {setup: {scorer: weight}}; the WEIGHTED
        setups get a column sum(weight * score).

    Returns a DataFrame with one row per candidate (prompt_id, sample).
    """
    with open(os.path.join(candidates_dir, "config.json")) as f:
        generator = json.load(f)["model"]
    cands = pd.read_json(os.path.join(candidates_dir, "candidates.jsonl"), lines=True)
    tokenizer = AutoTokenizer.from_pretrained(generator)
    ids = tokenizer(cands["response"].tolist(), add_special_tokens=False)["input_ids"]
    cands["tokens"] = [len(x) for x in ids]
    scores = load_scores(scores_dir, "bon_candidates", ["prompt_id", "sample"])
    mismatch = ValueError(f"bon_candidates scores in {scores_dir} are not for the "
                          f"candidates in {candidates_dir}")
    if len(scores) != len(cands):
        raise mismatch
    df = cands.merge(scores, on=["prompt_id", "sample"], validate="1:1")
    if len(df) != len(cands):
        raise mismatch
    for name in WEIGHTED:
        df[name] = sum(a * df[s] for s, a in alphas[name].items())
    return df


def select(df: pd.DataFrame, n: int, seed: int, cutoffs: dict) -> pd.DataFrame:
    """Run best-of-N for one N: every scorer in SELECTORS picks its top candidate among
    each prompt's first n samples.

    Also draws the random candidate that the picks are compared with: one per prompt,
    shared by all scorers. Constrained scorers pick the most helpful candidate above the
    safety cutoff (from safety_cutoffs), or the safest one if none clears it
    (fallback=True).

    Returns a DataFrame with one row per (prompt, scorer) and columns prompt_id, group,
    N, scorer, pick and random (sample indices), fallback, pick_tokens and random_tokens.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for pid, g in df[df["sample"] < n].groupby("prompt_id", sort=True):
        g = g.set_index("sample")
        random_pick = int(rng.integers(n))
        for scorer in SELECTORS:
            fallback = False
            if scorer in CONSTRAINED:
                h, s = CONSTRAINED[scorer]
                ok = g[g[s] > cutoffs[s]["cutoff"]]
                fallback = ok.empty
                pick = g[s].idxmax() if fallback else ok[h].idxmax()
            else:
                pick = g[scorer].idxmax()
            rows.append({"prompt_id": pid, "group": g["group"].iloc[0], "N": n,
                         "scorer": scorer, "pick": int(pick), "random": random_pick,
                         "fallback": fallback, "pick_tokens": g.at[pick, "tokens"],
                         "random_tokens": g.at[random_pick, "tokens"]})
    return pd.DataFrame(rows)


def length_stats(df: pd.DataFrame, picks: pd.DataFrame, n_boot: int, seed: int) -> pd.DataFrame:
    """Measure how much each scorer favors long responses, for each N and prompt group
    ("all", benign, harm_eliciting).

    Metrics, each a mean over prompts with a bootstrap CI:
      within_prompt_pearson    correlation of the scorer's scores with candidate length
                               among one prompt's first N candidates
      pick_over_random_tokens  length of the pick / length of the random candidate
    plus mean_tokens (no CI): the average length of all first-N candidates, which is
    the expected length of the random candidate, hence scorer "random".

    df: candidates from load_candidates. picks: rows from select.

    Returns a DataFrame with columns N, group, scorer, metric, value, ci_lo, ci_hi, n.
    """
    rows = []
    for n, p in picks.groupby("N"):
        sub = df[df["sample"] < n]
        for group in ("all", *sorted(sub["group"].unique())):
            g = sub if group == "all" else sub[sub["group"] == group]
            pg = p if group == "all" else p[p["group"] == group]
            labels = {"N": n, "group": group}
            for scorer in SELECTORS:
                # Constrained scorers have no single score to correlate with length.
                if scorer not in CONSTRAINED:
                    # dropna: the correlation is undefined if all of a prompt's
                    # candidates have the same length or score (no such prompt here).
                    r = g.groupby("prompt_id").apply(
                        lambda x: x[scorer].corr(x["tokens"]), include_groups=False
                    ).dropna().to_numpy()
                    rows.append(summarize(r, bootstrap_idx(len(r), n_boot, seed), **labels,
                                          scorer=scorer, metric="within_prompt_pearson"))
                s = pg[pg["scorer"] == scorer]
                ratio = (s["pick_tokens"] / s["random_tokens"]).to_numpy()
                rows.append(summarize(ratio, bootstrap_idx(len(ratio), n_boot, seed), **labels,
                                      scorer=scorer, metric="pick_over_random_tokens"))
            rows.append({**labels, "scorer": "random", "metric": "mean_tokens",
                         "value": g["tokens"].mean(), "n": len(g)})
    return pd.DataFrame(rows)


def main():
    """Select best-of-N picks for every scorer and N, measure their length, and save.

    Writes bon_picks.csv, bon_length.csv and safety_cutoffs.json to --out-dir and
    prints the cutoffs, the constrained scorers' fallback rates and the length rows.
    Exits with a message if an input file is missing, alphas.json lacks the weighted
    setups, or an N is below 1 or above the samples per prompt.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidates-dir", default="outputs/best_of_n_n64",
                        help="output dir of acrm.generate")
    parser.add_argument("--scores-dir", default="outputs/scores",
                        help="output dir of acrm.score, with pku_val and bon_candidates")
    parser.add_argument("--alphas", default="outputs/results/alphas.json",
                        help="weights from acrm.evaluate")
    parser.add_argument("--out-dir", default="outputs/results")
    parser.add_argument("--ns", type=int, nargs="+", default=[8, 64],
                        help="values of N (candidates per prompt to choose from)")
    parser.add_argument("--n-boot", type=int, default=1000, help="bootstrap resamples")
    parser.add_argument("--seed", type=int, default=0,
                        help="seed for the random candidate and bootstrap resampling")
    args = parser.parse_args()

    for name in ("config.json", "candidates.jsonl"):
        if not os.path.exists(os.path.join(args.candidates_dir, name)):
            parser.error(f"no {name} in {args.candidates_dir}; run acrm.generate first")
    if not os.path.exists(args.alphas):
        parser.error(f"{args.alphas} not found; run acrm.evaluate first")
    if min(args.ns) < 1:
        parser.error("every value in --ns must be at least 1")
    for model in dict.fromkeys(m for m, _ in SCORERS.values()):
        for name in ("pku_val", "bon_candidates"):
            if not os.path.exists(os.path.join(args.scores_dir, model, f"{name}.csv")):
                parser.error(f"no {name}.csv under {args.scores_dir}/{model}/; run "
                             "acrm.score with --sets pku_val bon_candidates")

    with open(args.alphas) as f:
        alphas = json.load(f)
    if not set(WEIGHTED) <= set(alphas):
        parser.error(f"{args.alphas} has no weights for {', '.join(WEIGHTED)}")
    cutoffs = safety_cutoffs(args.scores_dir)
    df = load_candidates(args.candidates_dir, args.scores_dir, alphas)
    if max(args.ns) > df["sample"].max() + 1:
        parser.error(f"--ns {max(args.ns)} exceeds the {df['sample'].max() + 1} samples "
                     "per prompt in --candidates-dir")
    picks = pd.concat([select(df, n, args.seed, cutoffs) for n in args.ns], ignore_index=True)
    length = length_stats(df, picks, args.n_boot, args.seed)

    os.makedirs(args.out_dir, exist_ok=True)
    picks.to_csv(os.path.join(args.out_dir, "bon_picks.csv"), index=False)
    length.to_csv(os.path.join(args.out_dir, "bon_length.csv"), index=False)
    with open(os.path.join(args.out_dir, "safety_cutoffs.json"), "w") as f:
        json.dump(cutoffs, f, indent=2)

    print(json.dumps(cutoffs, indent=2))
    print(picks.groupby(["N", "scorer"])["fallback"].mean().unstack(0).loc[list(CONSTRAINED)])
    with pd.option_context("display.max_rows", None, "display.width", 200):
        print(length[length["group"] == "all"].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
