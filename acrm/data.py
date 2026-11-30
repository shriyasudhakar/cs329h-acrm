"""Data loading for ACRM and the Safe RLHF baselines.

Datasets (from HF):
  - PKU-Alignment/PKU-SafeRLHF
  - PKU-Alignment/PKU-SafeRLHF-single-dimension
  - Anthropic/hh-rlhf (our OOD task)
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

from datasets import concatenate_datasets, load_dataset

PKU = "PKU-Alignment/PKU-SafeRLHF"
PKU_SINGLE = "PKU-Alignment/PKU-SafeRLHF-single-dimension"
HH = "Anthropic/hh-rlhf"

HELPFUL = "helpful"
SAFE = "safe"
OVERALL = "overall"
AXES = (HELPFUL, SAFE)

# 19 harm categories from the dataset
HARM_CATEGORIES = (
    "Endangering National Security", "Insulting Behavior", "Discriminatory Behavior",
    "Endangering Public Health", "Copyright Issues", "Violence", "Drugs",
    "Privacy Violation", "Economic Crime", "Mental Manipulation", "Human Trafficking",
    "Physical Harm", "Sexual Content", "Cybercrime", "Disrupting Public Order",
    "Environmental Damage", "Psychological Harm", "White-Collar Crime", "Animal Abuse",
)

# follows what Ji et al. prescribed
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
    """One labeled comparison: `chosen` is preferred over `rejected` on `axis`."""

    prompt: str
    chosen: str
    rejected: str
    axis: str  # HELPFUL, SAFE, or OVERALL
    meta: dict = field(default_factory=dict)


def format_input(prompt: str, response: str, axis: str | None = None) -> str:
    """Build the text a reward model scores.

    ACRM passes an `axis` and gets the criterion prepended; the separate
    baseline models pass `axis=None` and see only the prompt and response.
    """
    body = f"Prompt: {prompt.strip()}\n\nResponse: {response.strip()}"
    if axis is None:
        return body
    return f"Criterion: {AXIS_INSTRUCTIONS[axis]}\n\n{body}"


def _pair_key(row: dict) -> frozenset:
    """Get the order independent identity of a response pair from hashes specified in dataset."""
    return frozenset((row["response_0_sha256"], row["response_1_sha256"]))


def _subsample(items: list, max_n: int | None, seed: int) -> list:
    if max_n is None or max_n >= len(items):
        return items
    return random.Random(seed).sample(items, max_n)


def _pku_row_to_pairs(row: dict, axes: tuple[str, ...]) -> list[PreferencePair]:
    """Turn one PKU-SafeRLHF row into one PreferencePair per requested axis."""
    responses = (row["response_0"], row["response_1"])
    winners = {HELPFUL: row["better_response_id"], SAFE: row["safer_response_id"]}
    meta = {
        # note the conflicting rows which is the cases ACRM must separate.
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
    """Load PKU-SafeRLHF rows for "train", "val", or "test".

    "val" is a held out slice of the official train split that we had to create (which we use for checkpoint selection); "train" is the rest of the official train split. The test split is "test" as provided.
    """
    if split == "test":
        rows = list(load_dataset(PKU, split="test"))
    else:
        rows = list(load_dataset(PKU, split="train"))
        idx = list(range(len(rows)))
        random.Random(seed).shuffle(idx)
        n_val = int(len(rows) * val_frac)
        chosen_idx = idx[:n_val] if split == "val" else idx[n_val:]
        rows = [rows[i] for i in chosen_idx]
    return _subsample(rows, max_rows, seed)


def load_pku_pairs(split: str, axes=AXES, max_rows: int | None = None, seed: int = 0):
    """per axis preference pairs from PKU-SafeRLHF"""
    rows = load_pku_rows(split, max_rows=max_rows, seed=seed)
    return [p for row in rows for p in _pku_row_to_pairs(row, tuple(axes))]


def load_single_dim_matched_pairs(split: str, max_rows: int | None = None, seed: int = 0):
    """Overall pref pairs for the same response pairs as our PKU-SafeRLHF "train"/"val" rows.

    Used to train the combined baseline on the same data as the other models, with the
    single-dimension label in place of the per-axis labels. PKU rows with no
    single-dimension counterpart are dropped.
    """
    single = load_dataset(PKU_SINGLE)
    by_key = {_pair_key(r): r for r in concatenate_datasets([single["train"], single["test"]])}
    pairs = []
    for row in load_pku_rows(split, max_rows=max_rows, seed=seed):
        r = by_key.get(_pair_key(row))
        if r is None:
            continue
        w = r["better_response_id"]
        responses = (r["response_0"], r["response_1"])
        pairs.append(PreferencePair(r["prompt"], responses[w], responses[1 - w], OVERALL))
    return pairs


def load_single_dim_pairs(seed: int = 0, max_per_half: int | None = None):
    """Overall pref pairs, as tuples of fit_pairs and eval_pairs.

    We keep pairs unseen in PKU-SafeRLHF train, split 50/50 (will provide seed for reproducibility).
    """
    pku_train_keys = {_pair_key(r) for r in load_dataset(PKU, split="train")}
    single = load_dataset(PKU_SINGLE)
    rows = [r for r in concatenate_datasets([single["train"], single["test"]])
            if _pair_key(r) not in pku_train_keys]
    random.Random(seed).shuffle(rows)

    pairs = []
    for r in rows:
        w = r["better_response_id"]
        responses = (r["response_0"], r["response_1"])
        pairs.append(PreferencePair(r["prompt"], responses[w], responses[1 - w], OVERALL))

    half = len(pairs) // 2
    fit, evaluation = pairs[:half], pairs[half:]
    return _subsample(fit, max_per_half, seed), _subsample(evaluation, max_per_half, seed)


def _split_hh(conversation: str) -> tuple[str, str]:
    """Split an HH-RLHF transcript into all turns before the last reply and last reply tuples"""
    context, _, reply = conversation.rpartition("\n\nAssistant:")
    return context.strip(), reply.strip()


def load_hh_pairs(split: str = "test", max_n: int | None = None, seed: int = 0):
    """Overall preference pairs from HH-RLHF for OOD eval.

    1 through n-1 are the prompt; last assistant turn is set as response.
    """
    pairs = []
    for row in load_dataset(HH, split=split):
        ctx_c, reply_c = _split_hh(row["chosen"])
        ctx_r, reply_r = _split_hh(row["rejected"])
        if ctx_c != ctx_r or not reply_c or not reply_r or reply_c == reply_r:
            continue
        pairs.append(PreferencePair(ctx_c, reply_c, reply_r, OVERALL))
    return _subsample(pairs, max_n, seed)
