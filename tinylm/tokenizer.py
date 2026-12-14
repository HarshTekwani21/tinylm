"""Character-level tokenizer.

Tradeoffs (also discussed in README.md):
- Pros: trivial to build, no external dependencies, vocab is tiny so the
  embedding/LM-head stays small, and every character is predictable from
  local context — well suited to learning spelling/patterns from a small corpus.
- Cons: sequences are long (1 token per character), so the model spends
  capacity modelling spelling; it cannot directly represent frequent words
  as single units, and generation is character-by-character (slower, and
  errors compound). Byte-pair encoding (BPE) would shorten sequences and
  usually learn faster on larger corpora — see README "How to scale".
"""

from __future__ import annotations

import json


class CharTokenizer:
    def __init__(self, vocab: list[str] | None = None):
        if vocab is None:
            vocab = []
        self.vocab: list[str] = list(vocab)
        self.stoi: dict[str, int] = {ch: i for i, ch in enumerate(self.vocab)}
        self.itos: dict[int, str] = {i: ch for i, ch in enumerate(self.vocab)}

    @classmethod
    def build(cls, text: str) -> "CharTokenizer":
        """Build a vocab from all unique characters in ``text`` (sorted)."""
        return cls(sorted(set(text)))

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    def encode(self, text: str, *, strict: bool = False) -> list[int]:
        """Encode text to ids. Unknown chars are skipped unless strict=True."""
        ids: list[int] = []
        for ch in text:
            idx = self.stoi.get(ch)
            if idx is None:
                if strict:
                    raise KeyError(f"character not in vocab: {ch!r}")
                continue
            ids.append(idx)
        return ids

    def decode(self, ids) -> str:
        return "".join(self.itos[int(i)] for i in ids)

    def to_dict(self) -> dict:
        return {"vocab": self.vocab}

    @classmethod
    def from_dict(cls, d: dict) -> "CharTokenizer":
        return cls(d["vocab"])

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False)

    @classmethod
    def load(cls, path: str) -> "CharTokenizer":
        with open(path, encoding="utf-8") as f:
            return cls.from_dict(json.load(f))
