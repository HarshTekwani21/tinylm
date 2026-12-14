"""Smoke tests for TinyLM (unittest, also pytest-compatible).

Run:  python -m unittest discover -s tests -v
  or: pytest tests/
"""

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from tinylm.generate import load_checkpoint
from tinylm.model import ModelConfig, TinyGPT
from tinylm.tokenizer import CharTokenizer
from tinylm.train import TrainConfig, save_checkpoint

TEXT = (
    "the quick brown fox jumps over the lazy dog. "
    "one morning in the village, mira opened the door. "
    "the sun rose slowly over the hills.\n"
) * 4


def tiny_model(vocab_size: int) -> TinyGPT:
    torch.manual_seed(0)
    cfg = ModelConfig(vocab_size=vocab_size, seq_len=64, n_layer=2, n_head=2, n_embd=32, dropout=0.0)
    return TinyGPT(cfg)


class TestTokenizer(unittest.TestCase):
    def test_round_trip(self):
        tok = CharTokenizer.build(TEXT)
        ids = tok.encode(TEXT)
        self.assertEqual(tok.decode(ids), TEXT)
        # unknown characters are skipped by default
        self.assertEqual(tok.decode(tok.encode("the!fox")), "thefox" if "!" not in tok.vocab else "the!fox")


class TestCausalMask(unittest.TestCase):
    def test_future_tokens_do_not_affect_past_logits(self):
        tok = CharTokenizer.build(TEXT)
        model = tiny_model(tok.vocab_size)
        model.eval()
        ids = tok.encode("the quick brown fox jumps over the lazy dog. one morning")
        x = torch.tensor([ids], dtype=torch.long)
        cut = 10
        with torch.no_grad():
            logits_a, _ = model(x)
            x2 = x.clone()
            # Perturb every token AFTER position `cut` arbitrarily.
            x2[0, cut + 1 :] = (x2[0, cut + 1 :] + 7) % tok.vocab_size
            logits_b, _ = model(x2)
        # Logits up to and including `cut` must be (numerically) identical.
        self.assertTrue(
            torch.allclose(logits_a[:, : cut + 1], logits_b[:, : cut + 1], atol=1e-5),
            "future tokens leaked into past logits — causal mask is broken",
        )
        # Sanity: logits after the perturbation point usually do change.
        self.assertFalse(torch.allclose(logits_a[:, cut + 1 :], logits_b[:, cut + 1 :], atol=1e-5) and cut + 2 < len(ids))


class TestOverfitSmallBatch(unittest.TestCase):
    def test_loss_decreases_over_30_steps(self):
        tok = CharTokenizer.build(TEXT)
        model = tiny_model(tok.vocab_size)
        opt = torch.optim.AdamW(model.parameters(), lr=5e-3)
        ids = tok.encode("the quick brown fox jumps over the lazy dog. ")
        x = torch.tensor([ids], dtype=torch.long)
        # Next-token targets: shift left by one (last target wraps, fine here).
        y = torch.roll(x, shifts=-1, dims=1)
        losses = []
        for _ in range(31):
            _, loss = model(x, y)
            losses.append(loss.item())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        self.assertLess(
            losses[-1], losses[0] * 0.8,
            f"loss did not decrease enough: {losses[0]:.3f} -> {losses[-1]:.3f}",
        )


class TestCheckpointRoundTrip(unittest.TestCase):
    def test_save_load_identical_logits(self):
        tok = CharTokenizer.build(TEXT)
        model = tiny_model(tok.vocab_size)
        model.eval()
        ids = tok.encode("one morning in the village")
        x = torch.tensor([ids], dtype=torch.long)
        with torch.no_grad():
            logits_before, _ = model(x)

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tiny_lm.pt"
            save_checkpoint(path, model, tok, TrainConfig(steps=1), metrics={})
            loaded, tok2, ckpt = load_checkpoint(path)
            self.assertEqual(tok2.vocab, tok.vocab)
            self.assertIn("model_config", ckpt)
            with torch.no_grad():
                logits_after, _ = loaded(x)
        self.assertTrue(torch.allclose(logits_before, logits_after, atol=1e-6))


if __name__ == "__main__":
    unittest.main()
