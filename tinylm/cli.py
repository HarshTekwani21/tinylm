"""TinyLM command-line interface.

Usage:
    python main.py train --steps 400
    python main.py generate --prompt "One morning in the village"
    python main.py demo
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

# Allow running from the project root (and from anywhere else) by ensuring
# the project directory is importable.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tinylm.generate import generate_text, load_checkpoint
from tinylm.train import TrainConfig, train_model

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CORPUS = PROJECT_ROOT / "data" / "corpus.txt"


def _train_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--seq-len", type=int, default=64, help="window length (64 tuned for CPU speed/learning; try 128 for longer context)")
    p.add_argument("--n-layer", type=int, default=4)
    p.add_argument("--n-head", type=int, default=4)
    p.add_argument("--n-embd", type=int, default=128)
    p.add_argument("--learning-rate", type=float, default=3e-3)
    p.add_argument("--eval-interval", type=int, default=50)
    p.add_argument("--corpus", type=str, default=str(DEFAULT_CORPUS))
    p.add_argument("--output-dir", type=str, default=str(PROJECT_ROOT / "outputs"))
    p.add_argument("--seed", type=int, default=42)


def model_kwargs_from_args(args) -> dict:
    return {
        "n_layer": args.n_layer,
        "n_head": args.n_head,
        "n_embd": args.n_embd,
        "seq_len": args.seq_len,
    }


def cmd_train(args) -> int:
    train_cfg = TrainConfig(
        steps=args.steps,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        learning_rate=args.learning_rate,
        eval_interval=args.eval_interval,
    )
    metrics = train_model(
        corpus_path=args.corpus,
        train_cfg=train_cfg,
        model_cfg_kwargs=model_kwargs_from_args(args),
        output_dir=args.output_dir,
        seed=args.seed,
    )
    print(
        f"done: val loss {metrics['initial_val_loss']:.4f} -> {metrics['final_val_loss']:.4f} "
        f"(perplexity {metrics['final_val_perplexity']:.2f}), "
        f"{metrics['elapsed_seconds']}s, params={metrics['num_parameters']:,}"
    )
    return 0


def cmd_generate(args) -> int:
    model, tokenizer, _ = load_checkpoint(args.checkpoint)
    text = generate_text(
        model,
        tokenizer,
        prompt=args.prompt,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        seed=args.seed,
    )
    print(text)
    return 0


def cmd_demo(args) -> int:
    """Train a small quick model (~150 steps), then generate 3 samples."""
    started = time.time()
    output_dir = PROJECT_ROOT / "outputs"
    # Small quick demo model: 2 layers / 64 dims (~106k params). Short
    # seq_len=32 windows, a larger batch and a constant LR (min_lr_ratio=1.0)
    # are tuned so that 150 steps are enough to learn clean local sentence
    # structure on CPU (empirically much better sample quality per step than
    # seq_len 64/128 at this step budget; see README). Full training
    # (`train --steps 400`) uses the larger default model (seq_len 64,
    # cosine LR) instead.
    train_cfg = TrainConfig(
        steps=150, batch_size=256, seq_len=32, learning_rate=5e-3,
        min_lr_ratio=1.0, eval_interval=50, n_eval_batches=10,
    )
    metrics = train_model(
        corpus_path=args.corpus,
        train_cfg=train_cfg,
        model_cfg_kwargs={"n_layer": 2, "n_head": 4, "n_embd": 64, "seq_len": 32},
        output_dir=str(output_dir),
        seed=args.seed,
    )
    drop = 100.0 * (metrics["initial_val_loss"] - metrics["final_val_loss"]) / metrics["initial_val_loss"]
    print("\n=== demo results ===")
    print(
        f"val loss: {metrics['initial_val_loss']:.4f} -> {metrics['final_val_loss']:.4f} "
        f"({drop:.1f}% drop), perplexity {metrics['final_val_perplexity']:.2f}"
    )

    model, tokenizer, _ = load_checkpoint(output_dir / "tiny_lm.pt")
    prompts = [
        "One morning in the village, Mira opened the door of the small cottage. ",
        "In the garden behind the cottage, Tomas planted ",
        "In the evening, Elena lit the lantern in the small kitchen. ",
    ]
    for i, prompt in enumerate(prompts, start=1):
        sample = generate_text(
            model, tokenizer, prompt, max_new_tokens=160, temperature=0.7, top_k=10, seed=42 + i
        )
        print(f"\n--- sample {i} (prompt: {prompt!r}) ---\n{sample}")
    print(f"\ndemo total time: {time.time() - started:.1f}s")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="tinylm", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_train = sub.add_parser("train", help="train a TinyGPT from scratch")
    _train_args(p_train)
    p_train.set_defaults(func=cmd_train)

    p_gen = sub.add_parser("generate", help="sample text from a checkpoint")
    p_gen.add_argument("--prompt", type=str, required=True)
    p_gen.add_argument("--max-new-tokens", type=int, default=200)
    p_gen.add_argument("--temperature", type=float, default=0.8)
    p_gen.add_argument("--top-k", type=int, default=40)
    p_gen.add_argument("--seed", type=int, default=42)
    p_gen.add_argument("--checkpoint", type=str, default=str(PROJECT_ROOT / "outputs" / "tiny_lm.pt"))
    p_gen.set_defaults(func=cmd_generate)

    p_demo = sub.add_parser("demo", help="train a small model quickly, then generate samples")
    p_demo.add_argument("--corpus", type=str, default=str(DEFAULT_CORPUS))
    p_demo.add_argument("--seed", type=int, default=42)
    p_demo.set_defaults(func=cmd_demo)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
