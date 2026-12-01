"""Score evaluation data with one trained reward model (from a given checkpoint).

Reads the model and its settings from a training run directory and writes one CSV
per data set to <out-dir>/<mode>/, plus summary.json with counts and timing.

Pair sets: preference pairs with a known winner. One CSV row per pair with the reward
of the chosen and the rejected response; read by acrm.evaluate.
  - pku_test: PKU-SafeRLHF test; each row gives a helpfulness and a safety pair.
  - single_fit: half of the PKU-SafeRLHF-single-dimension pairs not in PKU-SafeRLHF
    train; used to fit the weights that combine scores.
  - single_eval: the other half; used to measure overall accuracy.
  - hh_test: Anthropic HH-RLHF test (out of distribution).

Response sets: single responses, not pairs. One CSV row per response; read by
acrm.best_of_n.
  - pku_val: PKU-SafeRLHF validation responses with safe/unsafe labels; used to set
    the safety cutoff.
  - bon_candidates: best-of-N samples from acrm.generate.

See the paper for the size of each set.

All rewards are oriented so higher is better: the safety (cost) model's scores are
negated, the other models' scores are used as is. ACRM scores every response under both
criteria (_helpful and _safe columns).

Usage:
  python -m acrm.score --run-dir checkpoints/full/acrm --out-dir outputs/scores
  python -m acrm.score --run-dir checkpoints/full/acrm --sets pku_val bon_candidates \\
      --candidates outputs/best_of_n_n64/candidates.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from dataclasses import dataclass, replace

import pandas as pd
import torch

from acrm.data import (
    AXES, format_input, load_hh_pairs, load_pku_pairs, load_pku_rows, load_single_dim_pairs,
)
from acrm.model import RewardModel, load_reward_model, load_tokenizer, pick_device, tokenize

PAIR_SETS = ("pku_test", "single_fit", "single_eval", "hh_test")
RESPONSE_SETS = ("pku_val", "bon_candidates")
DATA_SEED = 0  # seed for the single-dimension fit/eval split


def load_pair_sets(names):
    """Load the requested pair sets (names from PAIR_SETS).

    Returns {name: list of PreferencePair}, in the order requested. single_fit and
    single_eval are the two halves of one seeded split (DATA_SEED), so they are always
    loaded together.
    """
    sets = {}
    if "pku_test" in names:
        sets["pku_test"] = load_pku_pairs("test", axes=AXES)
    if "single_fit" in names or "single_eval" in names:
        sets["single_fit"], sets["single_eval"] = load_single_dim_pairs(seed=DATA_SEED)
    if "hh_test" in names:
        sets["hh_test"] = load_hh_pairs("test")
    return {n: sets[n] for n in names}


def load_response_sets(names, train_seed, candidates_path):
    """Load the requested response sets (names from RESPONSE_SETS).

    train_seed: the training run's seed. pku_val must be split with it to get the same
        validation rows the model was held out from.
    candidates_path: candidates.jsonl from acrm.generate (needed for bon_candidates).

    Returns {name: list of (prompt, response, metadata)}; metadata becomes the CSV's
    leading columns (row, response_id, is_safe for pku_val; prompt_id, sample, group
    for bon_candidates).
    """
    sets = {}
    if "pku_val" in names:
        # The same validation rows training held out (split with the training seed).
        sets["pku_val"] = [
            (r["prompt"], r[f"response_{i}"], {"row": n, "response_id": i,
                                               "is_safe": r[f"is_response_{i}_safe"]})
            for n, r in enumerate(load_pku_rows("val", seed=train_seed)) for i in (0, 1)]
    if "bon_candidates" in names:
        with open(candidates_path) as f:
            rows = [json.loads(line) for line in f]
        sets["bon_candidates"] = [
            (r["prompt"], r["response"], {"prompt_id": r["prompt_id"], "sample": r["sample"],
                                          "group": r["group"]}) for r in rows]
    return {n: sets[n] for n in names}


@dataclass
class Scorer:
    """One trained model plus the settings needed to score text with it, built once in
    main() and passed to every scoring function.

    max_length: token limit from training (run_config's effective_max_length), so
        inputs are cut the same way as in training.
    sign: +1, or -1 for the safety (cost) model, so every saved reward is higher-is-better.
    criteria: AXES for ACRM (each response is scored once per axis criterion), else
        (None,) (scored once, without a criterion).
    """
    model: RewardModel
    tokenizer: object
    max_length: int
    device: torch.device
    batch_size: int
    sign: float
    criteria: tuple


def drop_oldest_turns(pair, scorer: Scorer):
    """Shorten a long multi-turn prompt so truncation never cuts a response.

    Drops the oldest Human/Assistant exchanges until both responses fit in max_length
    under every criterion. Both responses keep the same context, and the last Human
    turn is always kept.

    Returns the pair unchanged (the same object) if nothing was dropped, else a copy
    with the shorter prompt.
    """
    # Split before each "Human:" turn; the lookahead keeps "Human:" at the start of each piece.
    turns = re.split(r"\n\n(?=Human:)", pair.prompt)

    def fits(prompt):
        # adding one below for the EOS token that tokenize() appends
        return all(len(scorer.tokenizer(format_input(prompt, r, criterion))["input_ids"]) + 1
                   <= scorer.max_length
                   for criterion in scorer.criteria for r in (pair.chosen, pair.rejected))

    while len(turns) > 1 and not fits("\n\n".join(turns)):
        turns = turns[1:]
    prompt = "\n\n".join(turns)
    return pair if prompt == pair.prompt else replace(pair, prompt=prompt)


@torch.no_grad()
def score_texts(scorer: Scorer, texts):
    """Run the model on a list of texts in batches.

    Returns (scores, n_truncated): the raw model score of each text, in the order given
    (sign not applied), and how many texts hit max_length (were truncated).
    """
    # Batch texts of similar length together to cut padding.
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    scores = [0.0] * len(texts)
    n_truncated = 0
    for s in range(0, len(order), scorer.batch_size):
        idx = order[s:s + scorer.batch_size]
        batch = tokenize(scorer.tokenizer, [texts[i] for i in idx], scorer.max_length,
                         scorer.device)
        # Inputs at the limit were (almost always) truncated, so truncated_frac is a slight
        # upper bound.
        n_truncated += int((batch["attention_mask"].sum(dim=1) >= scorer.max_length).sum())
        for i, v in zip(idx, scorer.model(**batch).tolist()):
            scores[i] = v
    return scores, n_truncated


def score_pair_set(scorer: Scorer, name: str, pairs):
    """Score both responses of every pair in one pair set.

    name: the set's name; hh_test prompts are shortened first (drop_oldest_turns).

    Returns (CSV rows, summary entry). The summary counts pairs, distinct texts scored,
    shortened prompts and the truncated fraction.

    Columns: pair, axis, conflict, both_safe (the last two only for PKU-SafeRLHF, empty
    otherwise), then chosen and rejected; for ACRM, chosen_helpful, rejected_helpful,
    chosen_safe and rejected_safe instead.
    """
    start = time.time()
    n_shortened = 0
    # PKU prompts are single turn, so only HH-RLHF conversations have older turns to drop.
    if name == "hh_test":
        shortened = [drop_oldest_turns(pair, scorer) for pair in pairs]
        # drop_oldest_turns returns the same object when nothing was dropped.
        n_shortened = sum(a is not b for a, b in zip(shortened, pairs))
        pairs = shortened
    # Score each distinct input once (PKU test pairs share responses across the two axes).
    text_ids = {}
    for pair in pairs:
        for criterion in scorer.criteria:
            for response in (pair.chosen, pair.rejected):
                text_ids.setdefault(format_input(pair.prompt, response, criterion), len(text_ids))
    scores, n_truncated = score_texts(scorer, list(text_ids))

    rows = []
    for i, pair in enumerate(pairs):
        row = {"pair": i, "axis": pair.axis, "conflict": pair.meta.get("conflict"),
               "both_safe": pair.meta.get("both_safe")}
        for criterion in scorer.criteria:
            suffix = f"_{criterion}" if criterion else ""
            for side, response in (("chosen", pair.chosen), ("rejected", pair.rejected)):
                text = format_input(pair.prompt, response, criterion)
                row[side + suffix] = scorer.sign * scores[text_ids[text]]
        rows.append(row)
    summary = {"n_pairs": len(pairs), "n_prompts_shortened": n_shortened,
               "n_texts": len(text_ids), "truncated_frac": n_truncated / max(len(text_ids), 1),
               "elapsed_min": (time.time() - start) / 60}
    return rows, summary


def score_response_set(scorer: Scorer, items):
    """Score every response in one response set.

    items: (prompt, response, metadata) tuples from load_response_sets.

    Returns (CSV rows, summary entry). The summary counts responses and the truncated
    fraction.

    Columns: the set's metadata (see load_response_sets), then reward; for ACRM,
    reward_helpful and reward_safe instead.
    """
    start = time.time()
    # One text per (response, criterion), criteria innermost; read back the same way.
    texts = [format_input(prompt, response, criterion)
             for prompt, response, _ in items for criterion in scorer.criteria]
    scores, n_truncated = score_texts(scorer, texts)
    rows = []
    for i, (_, _, meta) in enumerate(items):
        row = dict(meta)
        for j, criterion in enumerate(scorer.criteria):
            column = "reward" + (f"_{criterion}" if criterion else "")
            row[column] = scorer.sign * scores[i * len(scorer.criteria) + j]
        rows.append(row)
    summary = {"n_responses": len(items), "truncated_frac": n_truncated / max(len(texts), 1),
               "elapsed_min": (time.time() - start) / 60}
    return rows, summary


def main():
    """Score the requested sets with the model from --run-dir and save the results.

    Writes <out-dir>/<mode>/<set>.csv for each set and updates summary.json there.
    Exits with a message if --run-dir has no run_config.json, or if bon_candidates is
    requested without --candidates.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True,
                        help="training run dir with run_config.json and best/")
    parser.add_argument("--out-dir", default="outputs/scores")
    parser.add_argument("--sets", nargs="+", choices=PAIR_SETS + RESPONSE_SETS,
                        default=list(PAIR_SETS))
    parser.add_argument("--candidates",
                        help="candidates.jsonl from acrm.generate (for bon_candidates)")
    parser.add_argument("--max-pairs", type=int, default=None,
                        help="first N pairs (or responses) per set, for smoke tests")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    config_path = os.path.join(args.run_dir, "run_config.json")
    if not os.path.exists(config_path):
        parser.error(f"{config_path} not found; --run-dir must be a directory written by "
                     "acrm.train")
    if "bon_candidates" in args.sets and not args.candidates:
        parser.error("--candidates is required when scoring bon_candidates")
    if "pku_test" in args.sets and args.max_pairs is not None and args.max_pairs % 2:
        parser.error("--max-pairs must be even when scoring pku_test (two pairs per row)")

    with open(config_path) as f:
        cfg = json.load(f)
    mode = cfg["mode"]
    device = pick_device()
    scorer = Scorer(
        model=load_reward_model(cfg["base_model"], os.path.join(args.run_dir, "best"), device),
        tokenizer=load_tokenizer(cfg["base_model"]),
        max_length=cfg["effective_max_length"], device=device, batch_size=args.batch_size,
        sign=cfg["score_sign"], criteria=AXES if mode == "acrm" else (None,))

    out_dir = os.path.join(args.out_dir, mode)
    os.makedirs(out_dir, exist_ok=True)
    summary_path = os.path.join(out_dir, "summary.json")
    summary = {}
    # Keep entries from earlier runs on other sets (e.g. bon_candidates scored later).
    if os.path.exists(summary_path):
        with open(summary_path) as f:
            summary = json.load(f)
    summary.update({"run_dir": args.run_dir, "mode": mode, "score_sign": scorer.sign,
                    "max_length": scorer.max_length})

    pair_sets = load_pair_sets([n for n in args.sets if n in PAIR_SETS])
    response_sets = load_response_sets([n for n in args.sets if n in RESPONSE_SETS],
                                       cfg["seed"], args.candidates)
    for name, data in {**pair_sets, **response_sets}.items():
        data = data[:args.max_pairs]
        if name in PAIR_SETS:
            rows, summary[name] = score_pair_set(scorer, name, data)
        else:
            rows, summary[name] = score_response_set(scorer, data)
        pd.DataFrame(rows).to_csv(os.path.join(out_dir, f"{name}.csv"), index=False)
        print(name, json.dumps(summary[name]), flush=True)

    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
