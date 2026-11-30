"""Scalar reward model: a pretrained LM with LoRA adapters and a linear score head.

All four models (ACRM, helpful, safety, combined) share this architecture; they
differ only in their inputs and training labels.
"""

from __future__ import annotations

import os

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from torch import nn
from transformers import AutoModel, AutoTokenizer

LINEAR_HEAD_WEIGHTS = "score_head.pt"


def pick_device() -> torch.device:
    """Using cuda if available (we do training on H100s). local testing is on mac's mps
    and if using on non apple device, then cpu."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_tokenizer(base_model: str):
    """Tokenizer set up for reward scoring; uses right padding, with EOS as the pad token
    if none exists."""
    # we use right padding to keep real tokens first, so forward function finds EOS token
    # at index mask.sum() - 1
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    tokenizer.truncation_side = "right"
    return tokenizer


class RewardModel(nn.Module):
    """LM backbone with lora adapters and a linear head that scores the final token's
    hidden state."""

    def __init__(self, backbone, hidden_size: int):
        super().__init__()
        self.head = nn.Linear(hidden_size, 1, bias=True)
        self.backbone = backbone
        # we start rewards centered at 0 since bradley terry only uses score differences.
        nn.init.zeros_(self.head.bias)

    def forward(self, input_ids, attention_mask):
        """Get one scalar reward per row; this is the linear reward head applied to the
        hidden state at each row's EOS token."""
        hidden = self.backbone(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        # index of the last attended token (the appended EOS) in each row; this is used as
        # what the head scores since it is the only position that has seen the full input
        end = attention_mask.sum(dim=1) - 1
        end_hidden = hidden[torch.arange(hidden.size(0), device=hidden.device), end]
        return self.head(end_hidden.to(self.head.weight.dtype)).squeeze(-1).float()

    def save(self, out_dir: str):
        """Write the LoRA adapters and the head weights to out_dir (which is eventually
        read back by load_reward_model)."""
        self.backbone.save_pretrained(out_dir)
        torch.save(self.head.state_dict(), os.path.join(out_dir, LINEAR_HEAD_WEIGHTS))


def _dtype(device: torch.device):
    # bf16 on gpu, used fp32 for local testing
    return torch.bfloat16 if device.type == "cuda" else torch.float32


def build_reward_model(
    base_model: str,
    device: torch.device,
    lora_r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    gradient_checkpointing: bool = False,
) -> RewardModel:
    """Initializing the reward model, which includes setting up frozen backbone, trainable
    lora adapters, and trainable reward head."""
    backbone = AutoModel.from_pretrained(base_model, torch_dtype=_dtype(device))
    if gradient_checkpointing:
        backbone.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False})
        # mark the embedding output as requiring grad (the embedding weights stay frozen)
        # so checkpointed layers stay in the backward pass and their lora adapters get
        # gradients.
        backbone.enable_input_require_grads()
    lora = LoraConfig(r=lora_r, lora_alpha=lora_alpha, lora_dropout=lora_dropout,
                      target_modules="all-linear") # using lora on all linear layers
    backbone = get_peft_model(backbone, lora)
    return RewardModel(backbone, backbone.config.hidden_size).to(device)


def load_reward_model(base_model: str, model_dir: str, device: torch.device) -> RewardModel:
    """Get the trained reward model from location; set to eval mode."""
    backbone = AutoModel.from_pretrained(base_model, torch_dtype=_dtype(device))
    backbone = PeftModel.from_pretrained(backbone, model_dir)
    model = RewardModel(backbone, backbone.config.hidden_size)
    head_path = os.path.join(model_dir, LINEAR_HEAD_WEIGHTS)
    model.head.load_state_dict(torch.load(head_path, map_location="cpu"))
    return model.to(device).eval()


def tokenize(tokenizer, texts: list[str], max_length: int, device: torch.device) -> dict:
    """Tokenize and right pad the inputs, ending every row with EOS so
    `RewardModel.forward` can score that position. Apply truncation in order to keep one
    slot free so EOS token will remain even in long inputs."""
    enc = tokenizer(texts, truncation=True, max_length=max_length - 1)
    ids = [x + [tokenizer.eos_token_id] for x in enc["input_ids"]]
    batch = tokenizer.pad({"input_ids": ids}, return_tensors="pt")
    return {k: v.to(device) for k, v in batch.items()}
