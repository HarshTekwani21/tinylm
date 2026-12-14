"""Training loop: AdamW, cosine LR schedule, gradient clipping, periodic eval."""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import torch

from tinylm.data import encode_corpus, estimate_loss, get_batch, load_corpus, split_data
from tinylm.model import ModelConfig, TinyGPT
from tinylm.tokenizer import CharTokenizer


@dataclass
class TrainConfig:
    steps: int = 400
    batch_size: int = 32
    # seq_len 64 (not 128) is deliberate: on CPU, shorter windows reach a far
    # lower loss per wall-clock second for this corpus (see README), because
    # the model focuses on local spelling/sentence structure. The model
    # config still supports longer sequences via --seq-len if desired.
    seq_len: int = 64
    learning_rate: float = 3e-3
    min_lr_ratio: float = 0.1
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    eval_interval: int = 50
    n_eval_batches: int = 20
    val_fraction: float = 0.1


def get_lr(step: int, cfg: TrainConfig) -> float:
    """Cosine decay from learning_rate to min_lr_ratio * learning_rate."""
    if step >= cfg.steps:
        return cfg.learning_rate * cfg.min_lr_ratio
    progress = step / max(1, cfg.steps)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    min_lr = cfg.learning_rate * cfg.min_lr_ratio
    return min_lr + cosine * (cfg.learning_rate - min_lr)


def save_checkpoint(
    path: str | Path,
    model: TinyGPT,
    tokenizer: CharTokenizer,
    train_cfg: TrainConfig,
    metrics: dict,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "model_config": model.config.to_dict(),
            "tokenizer": tokenizer.to_dict(),
            "train_config": vars(train_cfg),
            "metrics": metrics,
        },
        path,
    )


def train_model(
    corpus_path: str | Path,
    train_cfg: TrainConfig,
    model_cfg_kwargs: dict | None = None,
    output_dir: str | Path = "outputs",
    seed: int = 42,
    verbose: bool = True,
) -> dict:
    """Train a TinyGPT from scratch. Returns the metrics dict.

    Writes ``outputs/tiny_lm.pt`` (checkpoint) and ``outputs/metrics.json``.
    """
    torch.manual_seed(seed)
    device = "cpu"
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    text = load_corpus(corpus_path)
    tokenizer = CharTokenizer.build(text)
    data = encode_corpus(text, tokenizer)
    train_data, val_data = split_data(data, train_cfg.val_fraction)

    model_kwargs = dict(
        vocab_size=tokenizer.vocab_size,
        seq_len=train_cfg.seq_len,
        n_layer=4,
        n_head=4,
        n_embd=128,
        dropout=0.0,
        weight_tying=True,
    )
    if model_cfg_kwargs:
        model_kwargs.update(model_cfg_kwargs)
    model_cfg = ModelConfig(**model_kwargs)
    model = TinyGPT(model_cfg).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=train_cfg.learning_rate, weight_decay=train_cfg.weight_decay
    )
    # Separate generators for batch sampling and for eval batches, so runs are
    # reproducible given the seed and eval frequency cannot perturb training.
    batch_gen = torch.Generator().manual_seed(seed + 1)
    eval_gen = torch.Generator().manual_seed(seed + 999)

    if verbose:
        print(
            f"corpus chars={len(text)} vocab={tokenizer.vocab_size} "
            f"params={model.num_parameters():,} device={device} seed={seed}"
        )

    start = time.time()
    history: list[dict] = []
    initial_losses = estimate_loss(
        model, train_data, val_data, train_cfg.batch_size, train_cfg.seq_len,
        device, train_cfg.n_eval_batches, generator=eval_gen,
    )
    if verbose:
        print(
            f"step 0 train_loss={initial_losses['train']:.4f} "
            f"val_loss={initial_losses['val']:.4f} "
            f"val_ppl={math.exp(initial_losses['val']):.2f}"
        )
    history.append({"step": 0, **initial_losses})

    model.train()
    for step in range(1, train_cfg.steps + 1):
        lr = get_lr(step - 1, train_cfg)
        for group in optimizer.param_groups:
            group["lr"] = lr

        x, y = get_batch(train_data, train_cfg.batch_size, train_cfg.seq_len, device, generator=batch_gen)
        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.grad_clip)
        optimizer.step()

        if step % train_cfg.eval_interval == 0 or step == train_cfg.steps:
            losses = estimate_loss(
                model, train_data, val_data, train_cfg.batch_size, train_cfg.seq_len,
                device, train_cfg.n_eval_batches, generator=eval_gen,
            )
            elapsed = time.time() - start
            if verbose:
                print(
                    f"step {step} train_loss={losses['train']:.4f} "
                    f"val_loss={losses['val']:.4f} val_ppl={math.exp(losses['val']):.2f} "
                    f"lr={lr:.2e} elapsed={elapsed:.1f}s"
                )
            history.append({"step": step, **losses})

    elapsed = time.time() - start
    final = history[-1]
    metrics = {
        "seed": seed,
        "steps": train_cfg.steps,
        "elapsed_seconds": round(elapsed, 2),
        "corpus_chars": len(text),
        "vocab_size": tokenizer.vocab_size,
        "num_parameters": model.num_parameters(),
        "model_config": model_cfg.to_dict(),
        "train_config": vars(train_cfg),
        "initial_train_loss": initial_losses["train"],
        "initial_val_loss": initial_losses["val"],
        "final_train_loss": final["train"],
        "final_val_loss": final["val"],
        "final_val_perplexity": math.exp(final["val"]),
        "history": history,
    }

    save_checkpoint(output_dir / "tiny_lm.pt", model, tokenizer, train_cfg, metrics)
    with open(output_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    if verbose:
        print(f"saved checkpoint to {output_dir / 'tiny_lm.pt'} and metrics to {output_dir / 'metrics.json'}")
        print(f"total time {elapsed:.1f}s")
    return metrics
