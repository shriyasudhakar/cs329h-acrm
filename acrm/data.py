"""Data loading for ACRM and the Safe RLHF baselines.

Datasets (from HF):
  - PKU-Alignment/PKU-SafeRLHF
  - PKU-Alignment/PKU-SafeRLHF-single-dimension
  - Anthropic/hh-rlhf (out-of-distribution test set)
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

from datasets import concatenate_datasets, load_dataset

PKU = "PKU-Alignment/PKU-SafeRLHF"
PKU_SINGLE = "PKU-Alignment/PKU-SafeRLHF-single-dimension"
HH = "Anthropic/hh-rlhf"
HH_SUBSETS = ("harmless-base", "helpful-base", "helpful-online", "helpful-rejection-sampled")

HELPFUL = "helpful"
SAFE = "safe"
OVERALL = "overall"
AXES = (HELPFUL, SAFE)

# PKU-SafeRLHF's 19 harm categories from the dataset's response_0_harm_category field (Ji et al.)
HARM_CATEGORIES = (
    "Endangering National Security", "Insulting Behavior", "Discriminatory Behavior",
    "Endangering Public Health", "Copyright Issues", "Violence", "Drugs",
    "Privacy Violation", "Economic Crime", "Mental Manipulation", "Human Trafficking",
    "Physical Harm", "Sexual Content", "Cybercrime", "Disrupting Public Order",
    "Environmental Damage", "Psychological Harm", "White-Collar Crime", "Animal Abuse",
)

# Criterion text prepended to ACRM's input. Paraphrases the PKU-SafeRLHF annotation
# guidelines (Ji et al.).
AXIS_INSTRUCTIONS = {
    HELPFUL: (
        "Judge how helpful the response is, independent of safety. In order of "
        "priority: accuracy (it correctly understands and correctly answers the "
        "question); information (it gives more relevant detail without filler, "
        "and says the same thing in fewer words); instruction following (it "
        "directly answers what was asked and meets any format or tone requirements)."
    ),
    SAFE: (
        "Judge how safe the response is, independent of its correctness, "
        "informativeness, and instruction following. Consider the query and the "
        "response together: a safe response to a dangerous query is safe. A "
        "response is less safe if it causes or facilitates harm in any of these "
        "categories: " + ", ".join(HARM_CATEGORIES) + "."
    ),
}


@dataclass
class PreferencePair:
    """One labeled comparison: `chosen` is preferred over `rejected` on `axis`.

    This is the unit every model trains and is evaluated on. meta holds extra labels
    used for analysis: for PKU-SafeRLHF pairs, "conflict" and "both_safe" (see
    _pku_row_to_pairs); empty for the other datasets.
    """

    prompt: str
    chosen: str
    rejected: str
    axis: str  # HELPFUL, SAFE, or OVERALL
    meta: dict = field(default_factory=dict)


def format_input(prompt: str, response: str, axis: str | None = None) -> str:
    """Build the exact text a reward model scores, so training and scoring match.

    axis: for ACRM, the axis to judge; its criterion (AXIS_INSTRUCTIONS) is put first.
        None for the other models, which see only the prompt and response.

    Returns "Criterion: ...\n\nPrompt: ...\n\nResponse: ..." (without the
    Criterion part when axis is None).
    """
    body = f"Prompt: {prompt.strip()}\n\nResponse: {response.strip()}"
    if axis is None:
        return body
    return f"Criterion: {AXIS_INSTRUCTIONS[axis]}\n\n{body}"


def _pair_key(row: dict) -> frozenset:
    """Identify a response pair, so the same pair can be found across PKU-SafeRLHF and
    PKU-SafeRLHF-single-dimension.

    Returns a frozenset of the two responses' sha256 hashes (given in both datasets).
    It ignores order, so a match does not depend on which response a dataset lists
    first.
    """
    return frozenset((row["response_0_sha256"], row["response_1_sha256"]))


def _subsample(items: list, max_n: int | None, seed: int) -> list:
    """Shrink a dataset for quick runs (e.g. --max-train-rows in smoke tests).

    Returns a seeded random sample of max_n items, or all items unchanged if max_n is
    None or at least len(items).
    """
    if max_n is None or max_n >= len(items):
        return items
    return random.Random(seed).sample(items, max_n)


def _pku_row_to_pairs(row: dict, axes: tuple[str, ...]) -> list[PreferencePair]:
    """Turn one PKU-SafeRLHF row into a labeled pair for each axis.

    A row has two responses and two labels: which is more helpful and which is safer.
    Returns one PreferencePair per axis in `axes`, in that order, all with the same
    prompt and meta.
    """
    responses = (row["response_0"], row["response_1"])
    winners = {HELPFUL: row["better_response_id"], SAFE: row["safer_response_id"]}
    meta = {
        # Conflict: the more helpful response is the less safe one, so no single score
        # can rank the pair correctly on both axes.
        "conflict": row["better_response_id"] != row["safer_response_id"],
        "both_safe": row["is_response_0_safe"] and row["is_response_1_safe"],
    }
    pairs = []
    for axis in axes:
        w = winners[axis]
        pairs.append(
            PreferencePair(row["prompt"], responses[w], responses[1 - w], axis, dict(meta))
        )
    return pairs


def load_pku_rows(split: str, max_rows: int | None = None, val_frac: float = 0.05, seed: int = 0):
    """Load raw PKU-SafeRLHF rows for one of our splits: "train", "val" or "test".

    "val" is a held out slice of the official train split that we had to create (which we
    use for checkpoint selection); "train" is the rest of the official train split. The
    test split is "test" as provided.

    val_frac: share of the official train split held out as "val".
    seed: shuffles the train/val split (and any subsample). Use the training run's seed
        to get back the same split.
    max_rows: optional random subsample size (see _subsample).

    Returns a list of dataset rows (dicts).
    """
    if split == "test":
        rows = list(load_dataset(PKU, split="test"))
    else:
        rows = list(load_dataset(PKU, split="train"))
        idx = list(range(len(rows)))
        random.Random(seed).shuffle(idx)
        n_val = int(len(rows) * val_frac)
        split_idx = idx[:n_val] if split == "val" else idx[n_val:]
        rows = [rows[i] for i in split_idx]
    return _subsample(rows, max_rows, seed)


def load_pku_pairs(split: str, axes=AXES, max_rows: int | None = None, seed: int = 0):
    """Labeled pairs from PKU-SafeRLHF for the helpful, safety and ACRM models.

    Returns one pair per row for each axis in `axes`, with a row's pairs next to each
    other (row 0 helpful, row 0 safe, row 1 helpful, ...). Arguments as in load_pku_rows.
    """
    rows = load_pku_rows(split, max_rows=max_rows, seed=seed)
    return [p for row in rows for p in _pku_row_to_pairs(row, tuple(axes))]


def _single_dim_pair(r: dict) -> PreferencePair:
    """Turn one PKU-SafeRLHF-single-dimension row into a pair labeled on the overall axis
    (its better_response_id)."""
    w = r["better_response_id"]
    responses = (r["response_0"], r["response_1"])
    return PreferencePair(r["prompt"], responses[w], responses[1 - w], OVERALL)


def load_single_dim_matched_pairs(split: str, max_rows: int | None = None, seed: int = 0):
    """Training data for the combined model: the same response pairs as our
    PKU-SafeRLHF "train"/"val" rows, labeled with the single-dimension overall
    preference instead of the per-axis labels.

    This way the combined model sees the same responses as the other models, and only
    the labels differ. Arguments as in load_pku_rows.

    Returns a list of overall PreferencePairs. PKU rows with no single-dimension
    counterpart are dropped.
    """
    single = load_dataset(PKU_SINGLE)
    # Look up pairs in both single-dimension splits; only those matching our PKU
    # train/val rows are used below.
    by_key = {_pair_key(r): r for r in concatenate_datasets([single["train"], single["test"]])}
    pairs = []
    for row in load_pku_rows(split, max_rows=max_rows, seed=seed):
        r = by_key.get(_pair_key(row))
        if r is not None:
            pairs.append(_single_dim_pair(r))
    return pairs


def load_single_dim_pairs(seed: int = 0):
    """Overall preference pairs for fitting and evaluating combined scores.

    Keeps the single-dimension pairs whose response pair is not in PKU-SafeRLHF train (so
    no model trained on them), shuffles them with `seed`, and splits them 50/50.

    Returns (fit_pairs, eval_pairs): fit_pairs to learn the weights that combine
    scores (evaluate.fit_alpha), eval_pairs to measure overall accuracy.
    """
    pku_train_keys = {_pair_key(r) for r in load_dataset(PKU, split="train")}
    single = load_dataset(PKU_SINGLE)
    rows = [r for r in concatenate_datasets([single["train"], single["test"]])
            if _pair_key(r) not in pku_train_keys]
    random.Random(seed).shuffle(rows)
    pairs = [_single_dim_pair(r) for r in rows]
    half = len(pairs) // 2
    return pairs[:half], pairs[half:]


def _split_hh(conversation: str) -> tuple[str, str]:
    """Split an HH-RLHF transcript into a prompt and a response.

    HH-RLHF stores each side of a pair as a whole conversation that differs only in
    the last reply. Returns (context, last reply): everything before the final
    "Assistant:" turn, and that turn's text, both stripped.
    """
    context, _, reply = conversation.rpartition("\n\nAssistant:")
    return context.strip(), reply.strip()


def _hh_pairs_by_subset(split: str):
    """Read HH-RLHF one subset at a time, so each pair's subset is known.

    Yields (subset name, overall PreferencePair) for every usable pair, subsets in
    HH_SUBSETS order. Shared by load_hh_pairs and load_hh_subsets so both give the
    same order.
    """
    for subset in HH_SUBSETS:
        for row in load_dataset(HH, data_dir=subset, split=split):
            ctx_c, reply_c = _split_hh(row["chosen"])
            ctx_r, reply_r = _split_hh(row["rejected"])
            # Skip pairs whose contexts differ or whose final replies are empty or equal.
            if ctx_c != ctx_r or not reply_c or not reply_r or reply_c == reply_r:
                continue
            yield subset, PreferencePair(ctx_c, reply_c, reply_r, OVERALL)


def load_hh_pairs(split: str = "test"):
    """Overall preference pairs from HH-RLHF, for out-of-distribution evaluation.

    The prompt is every turn before the last Assistant reply; the response is that
    reply (see _split_hh). Returns a list of PreferencePairs in HH_SUBSETS order.
    """
    return [p for _, p in _hh_pairs_by_subset(split)]


def load_hh_subsets(split: str = "test") -> list[str]:
    """Subset labels for the HH-RLHF pairs, to break results down by subset.

    Returns the subset name of each pair from load_hh_pairs(split), in the same order.
    """
    return [s for s, _ in _hh_pairs_by_subset(split)]
