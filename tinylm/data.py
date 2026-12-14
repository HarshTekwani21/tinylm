"""Corpus loading and random-window batching."""

from __future__ import annotations

from pathlib import Path

import torch

from tinylm.tokenizer import CharTokenizer


def load_corpus(path: str | Path) -> str:
    return Path(path).read_text(encoding="utf-8")


def encode_corpus(text: str, tokenizer: CharTokenizer) -> torch.Tensor:
    return torch.tensor(tokenizer.encode(text, strict=True), dtype=torch.long)


def split_data(
    data: torch.Tensor, val_fraction: float = 0.1
) -> tuple[torch.Tensor, torch.Tensor]:
    n = int(len(data) * (1.0 - val_fraction))
    return data[:n], data[n:]


def get_batch(
    data: torch.Tensor,
    batch_size: int,
    seq_len: int,
    device: str = "cpu",
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample random contiguous windows; targets are inputs shifted by one."""
    ix = torch.randint(len(data) - seq_len - 1, (batch_size,), generator=generator)
    x = torch.stack([data[i : i + seq_len] for i in ix])
    y = torch.stack([data[i + 1 : i + seq_len + 1] for i in ix])
    return x.to(device), y.to(device)


def estimate_loss(
    model,
    train_data: torch.Tensor,
    val_data: torch.Tensor,
    batch_size: int,
    seq_len: int,
    device: str = "cpu",
    n_eval_batches: int = 25,
    generator: torch.Generator | None = None,
) -> dict[str, float]:
    """Average loss over random batches (model set to eval mode, no grad)."""
    model.eval()
    out: dict[str, float] = {}
    with torch.no_grad():
        for name, split in (("train", train_data), ("val", val_data)):
            losses = []
            for _ in range(n_eval_batches):
                x, y = get_batch(split, batch_size, seq_len, device, generator=generator)
                _, loss = model(x, y)
                losses.append(loss.item())
            out[name] = sum(losses) / len(losses)
    model.train()
    return out
