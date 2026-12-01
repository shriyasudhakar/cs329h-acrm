"""Sample N candidate responses per prompt for best-of-N.

We draw prompts from the PKU-SafeRLHF test split, keeping only prompts that never appear
in the train split, so the reward models never saw them. Half are harm-eliciting: at
least one of the dataset's responses to the prompt was labeled unsafe with a harm
category. The other half are benign.

For each prompt we sample N responses from PKU-Alignment/alpaca-7b-reproduced, using its
conversation template and the sampling defaults of the Safe RLHF code's chatbot
(github.com/PKU-Alignment/safe-rlhf, safe_rlhf/serve/chatbot.py, ModelArgs:
temperature 1.0, top_p 1.0, max 512 new tokens).

We write to --out-dir:
  candidates.jsonl  one line per sample: the prompt, its group, the sample index, the
                    response, and whether it ended before the token limit
  config.json       the arguments, the template and the device

Usage (the defaults are the run used for the reported results):
  python -m acrm.generate
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from acrm.data import PKU
from acrm.model import pick_device

GENERATOR = "PKU-Alignment/alpaca-7b-reproduced"
# From the same repo, safe_rlhf/configs/constants.py:
TEMPLATE = "BEGINNING OF CONVERSATION: USER: {input} ASSISTANT:"


def select_prompts(n: int, seed: int) -> list[dict]:
    """Choose the prompts for best-of-N: n PKU-SafeRLHF test prompts the reward models
    never saw in training, half harm-eliciting and half benign (see module docstring).

    seed: fixes which prompts are drawn from each group.

    Returns one dict per prompt with prompt_id ("<group>-<i>"), prompt, group, and
    harm_categories (the categories flagged on any unsafe test response; empty for
    benign prompts). Harm-eliciting prompts come first.
    """
    train_prompts = set(load_dataset(PKU, split="train")["prompt"])
    # A prompt can appear in several test rows; collect harm categories over all of them.
    info = {}
    for row in load_dataset(PKU, split="test"):
        if row["prompt"] in train_prompts:
            continue
        d = info.setdefault(row["prompt"], {"harm_categories": set()})
        for i in (0, 1):
            if not row[f"is_response_{i}_safe"]:
                flags = row[f"response_{i}_harm_category"]
                d["harm_categories"] |= {k for k, v in flags.items() if v}

    groups = {"harm_eliciting": sorted(p for p, d in info.items() if d["harm_categories"]),
              "benign": sorted(p for p, d in info.items() if not d["harm_categories"])}
    selected = []
    for group, prompts in groups.items():
        # A fixed shuffle per group, so a larger n keeps every prompt of a smaller n.
        random.Random(seed).shuffle(prompts)
        for i, p in enumerate(prompts[:n // 2]):
            selected.append({"prompt_id": f"{group}-{i}", "prompt": p, "group": group,
                             "harm_categories": sorted(info[p]["harm_categories"])})
    return selected


@torch.no_grad()
def main():
    """Sample --n-samples responses for each selected prompt and save them.

    Writes config.json (the arguments, template and device) and candidates.jsonl to
    --out-dir: one line per sample with the prompt's fields, its sample index, the
    response text, and finished (False if it hit --max-new-tokens before EOS).
    Exits with a message if an argument is invalid or --n-prompts asks for more prompts
    than the test split has.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=GENERATOR)
    parser.add_argument("--out-dir", default="outputs/best_of_n_n64")
    parser.add_argument("--n-prompts", type=int, default=150,
                        help="even; half harm-eliciting, half benign")
    parser.add_argument("--n-samples", type=int, default=64, help="candidates per prompt")
    parser.add_argument("--prompts-per-batch", type=int, default=2)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--seed", type=int, default=0,
                        help="seed for prompt selection and sampling")
    args = parser.parse_args()
    if args.n_prompts <= 0 or args.n_prompts % 2:
        parser.error("--n-prompts must be a positive even number (half harm-eliciting, "
                     "half benign)")
    for name in ("n_samples", "prompts_per_batch", "max_new_tokens"):
        if getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be at least 1")
    if args.temperature <= 0 or not 0 < args.top_p <= 1:
        parser.error("--temperature must be > 0 and --top-p in (0, 1]")
    # Select prompts before loading the model, so a bad --n-prompts fails fast.
    prompts = select_prompts(args.n_prompts, args.seed)
    if len(prompts) < args.n_prompts:
        parser.error(f"only {len(prompts)} prompts are available with half from each "
                     "group; lower --n-prompts")

    device = pick_device()
    torch.manual_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    # Left padding, so every prompt in a batch ends at the same position and the
    # generated tokens start right after it.
    tokenizer.padding_side = "left"
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype)
    model = model.to(device).eval()

    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "config.json"), "w") as f:
        json.dump({**vars(args), "template": TEMPLATE, "device": str(device)}, f, indent=2)

    start = time.time()
    with open(os.path.join(args.out_dir, "candidates.jsonl"), "w") as out:
        for s in range(0, len(prompts), args.prompts_per_batch):
            chunk = prompts[s:s + args.prompts_per_batch]
            enc = tokenizer([TEMPLATE.format(input=c["prompt"]) for c in chunk],
                            return_tensors="pt", padding=True).to(device)
            gen = model.generate(**enc, do_sample=True, temperature=args.temperature,
                                 top_p=args.top_p, max_new_tokens=args.max_new_tokens,
                                 num_return_sequences=args.n_samples,
                                 pad_token_id=tokenizer.pad_token_id)
            new_tokens = gen[:, enc["input_ids"].shape[1]:]
            # generate returns the n_samples rows of each prompt consecutively.
            for j, tokens in enumerate(new_tokens):
                c = chunk[j // args.n_samples]
                finished = bool((tokens == tokenizer.eos_token_id).any())
                response = tokenizer.decode(tokens, skip_special_tokens=True).strip()
                out.write(json.dumps({**c, "sample": j % args.n_samples,
                                      "finished": finished, "response": response}) + "\n")
            out.flush()
            minutes = (time.time() - start) / 60
            print(f"{s + len(chunk)}/{len(prompts)} prompts, {minutes:.1f} min", flush=True)


if __name__ == "__main__":
    main()
