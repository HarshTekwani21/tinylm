"""TinyLM — a small decoder-only language model written from scratch."""

from tinylm.model import ModelConfig, TinyGPT
from tinylm.tokenizer import CharTokenizer

__all__ = ["ModelConfig", "TinyGPT", "CharTokenizer"]
__version__ = "0.1.0"
