"""Train one reward model with a pairwise Bradley-Terry loss.

Modes:
  acrm      one model, both axes; input carries the axis criterion. Each PKU row gives
            a helpfulness pair and a safety pair, so the mean loss over an epoch is
            (L_H + L_S) / 2.
  helpful   reward model r_phi on helpfulness labels.
  safety    cost model c_psi on safety labels (lower cost = safer).
  combined  single reward model on the single-dimension overall labels.

All modes minimize the Bradley-Terry loss: -log sigmoid(r(chosen) - r(rejected))
plus mu * E[score^2]. Bradley-Terry only depends on score differences, so without the
second term every score could drift by the same amount; this term helps keep raw scores
near 0 (Safe RLHF, Dai et al. 2024, Eq. 13). Every mode, including the safety (cost)
model, uses this form. Note that we omit the classification term Safe RLHF adds for its
cost model (Eq. 14) (see our paper for more information on why).

Each run writes to <output_dir>/<mode>/: run_config.json (all settings), log.jsonl
(training and validation metrics), and best/ (the checkpoint with the highest
validation accuracy).

Usage:
  python -m acrm.train --config configs/smoke.json --mode acrm
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from transformers import get_cosine_schedule_with_warmup

from acrm.data import (
    AXIS_INSTRUCTIONS, HELPFUL, SAFE, format_input, load_pku_pairs, load_single_dim_matched_pairs,
)
from acrm.model import RewardModel, build_reward_model, load_tokenizer, pick_device, tokenize

MODES = ("acrm", "helpful", "safety", "combined")  # the four models we compare


def parse_args():
    """Command line arguments, with optional defaults from a JSON config file.

    Settings come from three places (latter ones prioritized): the defaults below, the
    file given by --config, and flags typed on the command line. So
    `--config configs/full.json --lr 5e-5` uses full.json but with lr 5e-5.
    """
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config")
    pre_args, _ = pre.parse_known_args()

    parser = argparse.ArgumentParser(parents=[pre])
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--base-model", default="meta-llama/Llama-3.2-3B")
    parser.add_argument("--output-dir", default="checkpoints")
    parser.add_argument("--max-train-rows", type=int, default=None, help="PKU rows (None = all)")
    parser.add_argument("--max-val-rows", type=int, default=1000)
    parser.add_argument("--max-length", type=int, default=512,
                        help="token budget for prompt + response (+EOS); "
                             "ACRM gets extra room for the criterion")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=16,
                        help="pairs per forward pass (one micro-batch)")
    parser.add_argument("--grad-accum", type=int, default=1,
                        help="micro-batches per optimizer step")
    parser.add_argument("--eval-batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--reg", type=float, default=0.01, help="mu in mu * E[score^2]")
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--grad-ckpt", action="store_true",
                        help="gradient checkpointing (less GPU memory, slower)")
    parser.add_argument("--eval-every", type=int, default=500,
                        help="optimizer steps between validation runs")
    parser.add_argument("--log-every", type=int, default=20,
                        help="optimizer steps between training-loss log lines")
    parser.add_argument("--seed", type=int, default=42)

    if pre_args.config:
        with open(pre_args.config) as f:
            parser.set_defaults(**json.load(f))
    return parser.parse_args()


def set_seed(seed: int):
    """Seed Python, NumPy and PyTorch (CPU and GPU) random number generators.

    This fixes model initialization and dropout. The data split and the shuffling of
    training pairs use their own generators seeded with the same value.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_pairs(mode: str, split: str, max_rows: int | None, seed: int):
    """Return (pairs, use_axis) for this mode and split ("train" or "val").

    pairs: the labeled preference pairs this mode trains on.
    use_axis: whether each input starts with the axis criterion (the helpfulness or
    safety instruction, see data.AXIS_INSTRUCTIONS). Only ACRM uses it: one model
    scores both axes, so the input must say which one. The other modes each learn a
    single preference and see only the prompt and response.
    """
    if mode == "acrm":
        return load_pku_pairs(split, axes=(HELPFUL, SAFE), max_rows=max_rows, seed=seed), True
    if mode == "helpful":
        return load_pku_pairs(split, axes=(HELPFUL,), max_rows=max_rows, seed=seed), False
    if mode == "safety":
        return load_pku_pairs(split, axes=(SAFE,), max_rows=max_rows, seed=seed), False
    return load_single_dim_matched_pairs(split, max_rows=max_rows, seed=seed), False


def criterion_overhead(tokenizer) -> int:
    """Number of tokens the criterion text adds (the longer of the two axes).

    ACRM's max length is raised by this amount, so it has the same room for the prompt
    and response as the other models and is not truncated more often.
    """
    body_len = len(tokenizer(format_input("x", "y"))["input_ids"])
    return max(len(tokenizer(format_input("x", "y", a))["input_ids"]) - body_len
               for a in AXIS_INSTRUCTIONS)


@dataclass
class Scorer:
    """Everything needed to turn pairs into preference margins during one run.

    sign is +1 for reward models and -1 for the safety (cost) model, where a lower
    score means safer.
    """
    model: RewardModel
    tokenizer: object
    use_axis: bool
    sign: float
    max_length: int
    device: torch.device


def pair_texts(pairs, use_axis: bool):
    """Model inputs for the chosen and the rejected response of each pair.

    Returns two lists in pair order. With use_axis (ACRM), each text starts with that
    pair's axis criterion.
    """
    chosen = [format_input(p.prompt, p.chosen, p.axis if use_axis else None) for p in pairs]
    rejected = [format_input(p.prompt, p.rejected, p.axis if use_axis else None) for p in pairs]
    return chosen, rejected


def pair_margins(scorer: Scorer, pairs):
    """Preference margin r(chosen) - r(rejected) per pair, with r = sign * model score.

    Also returns the raw model scores (used by the regularizer) and how many inputs
    reached the length limit.
    """
    chosen, rejected = pair_texts(pairs, scorer.use_axis)
    # score all chosen and rejected texts in one forward pass.
    batch = tokenize(scorer.tokenizer, chosen + rejected, scorer.max_length, scorer.device)
    raw_scores = scorer.model(**batch)
    # The first half of the scores belongs to the chosen texts,
    # the second half to rejected.
    r_chosen, r_rejected = (scorer.sign * raw_scores).chunk(2)

    # Inputs at the limit were (almost always) truncated; logged as truncated_frac.
    n_truncated = int((batch["attention_mask"].sum(dim=1) >= scorer.max_length).sum())

    return r_chosen - r_rejected, raw_scores, n_truncated


@torch.no_grad()
def evaluate(scorer: Scorer, pairs, batch_size: int) -> dict:
    """Validation pairwise accuracy: overall, per axis, and per axis on conflict pairs.

    Conflict pairs are PKU rows where the more helpful response is not the safer one.
    Used only to pick the best checkpoint; the paper's test metrics come from
    acrm.evaluate.
    """
    scorer.model.eval()
    correct = []
    for i in range(0, len(pairs), batch_size):
        margins, _, _ = pair_margins(scorer, pairs[i:i + batch_size])

        # a tie (margin exactly 0) counts as wrong here; acrm.evaluate counts it as half.
        correct.extend((margins > 0).tolist())
    scorer.model.train()

    def acc(mask):
        hits = [c for c, m in zip(correct, mask) if m]
        return sum(hits) / len(hits) if hits else float("nan")

    metrics = {"val_acc": acc([True] * len(pairs))}
    for axis in sorted({p.axis for p in pairs}):
        metrics[f"val_acc_{axis}"] = acc([p.axis == axis for p in pairs])
        metrics[f"val_acc_{axis}_conflict"] = acc([p.axis == axis and p.meta.get("conflict", False)
                                                   for p in pairs])
    return metrics


def make_optimizer(model, args, n_train_pairs: int):
    """AdamW on the trainable parameters (lora adapters and head), with a linear warmup
    then cosine decay of the learning rate.

    Scheduler type, warmup ratio and weight decay follow Safe RLHF's reward/cost model
    settings (Dai et al., 2024, Appendix C.1, Tables 2 & 3). Our learning rate (1e-4, for
    LoRA) and epoch count (1) differ from their setting; see configs/full.json.

    Returns (optimizer, scheduler, total optimizer steps).
    """
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = math.ceil(n_train_pairs / (args.batch_size * args.grad_accum))
    total_steps = steps_per_epoch * args.epochs
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, int(args.warmup_ratio * total_steps), total_steps)
    return optimizer, scheduler, total_steps


class RunLog:
    """Appends one JSON line per entry to a log file and prints it."""

    def __init__(self, path: str):
        self.file = open(path, "a")

    def record(self, entry: dict):
        print(json.dumps(entry))
        self.file.write(json.dumps(entry) + "\n")
        self.file.flush() # just to be able to view logs in real time

    def close(self):
        self.file.close()


def train(scorer: Scorer, train_pairs, val_pairs, optimizer, scheduler, args, log: RunLog,
          best_dir: str) -> float:
    """Train (for set number of epochs, args.epochs) and return the best validation accuracy.

    Also perform validation every args.eval_every steps. Saves best model to best_dir
    whenever validation accuracy improves.
    """
    model = scorer.model
    best_acc, step, n_truncated, n_seen = -1.0, 0, 0, 0
    running_loss, running_acc = [], []
    order_rng = random.Random(args.seed)
    start = time.time()
    model.train()

    def eval_and_save_best(best_acc, final=False):
        """Run validation, log it, and save the model if val accuracy beats best_acc.
        Returns the (possibly updated) best accuracy."""
        metrics = evaluate(scorer, val_pairs, args.eval_batch_size)
        log.record({"step": step, "eval": True, "final": final, **metrics})
        if metrics["val_acc"] > best_acc:
            best_acc = metrics["val_acc"]
            model.save(best_dir)
            log.record({"step": step, "saved_best": best_acc})
        return best_acc

    for epoch in range(args.epochs):
        # New random order of training pairs each epoch. For ACRM, a row's helpfulness and
        # safety pairs are shuffled independently, so batches mix both axes.
        order = list(range(len(train_pairs)))
        order_rng.shuffle(order)
        # micro_batches: the epoch's pairs in chunks of batch_size.
        # every grad_accum chunks make 1 optimizer step.
        micro_batches = [order[i:i + args.batch_size]
                         for i in range(0, len(order), args.batch_size)]
        for batch_num, pair_idx in enumerate(micro_batches):
            batch_pairs = [train_pairs[i] for i in pair_idx]
            margins, raw_scores, n_trunc = pair_margins(scorer, batch_pairs)

            # bradley terry loss is -log sigmoid(r_chosen - r_rejected), and we add
            # mu * E[score^2] to it; this second term keeps raw scores near 0 (from Safe RLHF
            # equation 13 and 14. note that we omit the classification term from equation
            # 14, see paper for details).
            loss = -F.logsigmoid(margins).mean() + args.reg * raw_scores.square().mean()

            # scale so the accumulated gradient is the mean over the micro-batches.
            (loss/args.grad_accum).backward()

            running_loss.append(loss.item())
            running_acc.append((margins > 0).float().mean().item())
            n_truncated += n_trunc
            # model inputs scored here on a chosen and a rejected text per pair
            n_seen += 2 * len(batch_pairs)

            # step after every grad_accum micro-batches, and after the last micro-batch of
            # the epoch so leftover gradients are not dropped.
            if (batch_num + 1) % args.grad_accum == 0 or batch_num == len(micro_batches) - 1:
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1
                if step % args.log_every == 0:
                    # mean training loss and accuracy
                    log.record({"step": step, "epoch": epoch, "loss": float(np.mean(running_loss)),
                                "train_acc": float(np.mean(running_acc)),
                                "lr": scheduler.get_last_lr()[0],
                                "elapsed_min": (time.time() - start) / 60})
                    running_loss, running_acc = [], []
                if step % args.eval_every == 0:
                    best_acc = eval_and_save_best(best_acc)

    best_acc = eval_and_save_best(best_acc, final=True)
    log.record({"done": True, "best_val_acc": best_acc,
                "truncated_frac": n_truncated / max(n_seen, 1),
                "elapsed_min": (time.time() - start) / 60})
    return best_acc


def main():
    """Train one model end to end: load data, build model and optimizer, save the run
    config, train, and keep the best checkpoint."""
    args = parse_args()
    set_seed(args.seed)
    device = pick_device()
    run_dir = os.path.join(args.output_dir, args.mode)
    os.makedirs(run_dir, exist_ok=True)

    tokenizer = load_tokenizer(args.base_model)
    train_pairs, use_axis = load_pairs(args.mode, "train", args.max_train_rows, args.seed)
    val_pairs, _ = load_pairs(args.mode, "val", args.max_val_rows, args.seed)
    max_length = args.max_length + (criterion_overhead(tokenizer) if use_axis else 0)

    # safety model is a cost model; higher raw score = less safe, so preference uses -cost.
    sign = -1.0 if args.mode == "safety" else 1.0
    print(f"[{args.mode}] train pairs={len(train_pairs)} val pairs={len(val_pairs)} "
          f"max_length={max_length} device={device}")

    model = build_reward_model(args.base_model, device, args.lora_r, args.lora_alpha,
                               args.lora_dropout, args.grad_ckpt)
    optimizer, scheduler, total_steps = make_optimizer(model, args, len(train_pairs))

    # save config for later use
    config = {**vars(args), "effective_max_length": max_length, "score_sign": sign,
              "n_train_pairs": len(train_pairs), "n_val_pairs": len(val_pairs),
              "total_steps": total_steps, "device": str(device)}
    with open(os.path.join(run_dir, "run_config.json"), "w") as f:
        json.dump(config, f, indent=2)

    log = RunLog(os.path.join(run_dir, "log.jsonl"))
    scorer = Scorer(model, tokenizer, use_axis, sign, max_length, device)
    train(scorer, train_pairs, val_pairs, optimizer, scheduler, args, log,
          os.path.join(run_dir, "best"))
    log.close()


if __name__ == "__main__":
    main()
