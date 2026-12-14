"""Sampling from a trained checkpoint (temperature / top-k)."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F

from tinylm.model import ModelConfig, TinyGPT
from tinylm.tokenizer import CharTokenizer


def load_checkpoint(path: str | Path, device: str = "cpu") -> tuple[TinyGPT, CharTokenizer, dict]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model_cfg = ModelConfig.from_dict(ckpt["model_config"])
    model = TinyGPT(model_cfg)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    tokenizer = CharTokenizer.from_dict(ckpt["tokenizer"])
    return model, tokenizer, ckpt


@torch.no_grad()
def generate_text(
    model: TinyGPT,
    tokenizer: CharTokenizer,
    prompt: str,
    max_new_tokens: int = 200,
    temperature: float = 0.8,
    top_k: int | None = 40,
    seed: int | None = 42,
    device: str = "cpu",
) -> str:
    """Autoregressively sample ``max_new_tokens`` characters after ``prompt``."""
    if seed is not None:
        torch.manual_seed(seed)
    model.eval()
    ids = tokenizer.encode(prompt)  # unknown characters are skipped
    if not ids:
        ids = [0]
    idx = torch.tensor([ids], dtype=torch.long, device=device)

    for _ in range(max_new_tokens):
        logits = model.generate_step(idx)  # (1, vocab)
        logits = logits[0] / max(temperature, 1e-8)
        if top_k is not None and top_k > 0:
            top_vals, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits = logits.masked_fill(logits < top_vals[-1], float("-inf"))
        probs = F.softmax(logits, dim=-1)
        next_id = torch.multinomial(probs, num_samples=1).view(1, 1)
        idx = torch.cat([idx, next_id], dim=1)
    return tokenizer.decode(idx[0].tolist())
