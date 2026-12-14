# Architecture — TinyLM

- `tinylm/model.py` — TinyGPT from scratch: token + learned position embeddings, pre-norm transformer blocks, explicit causal mask, weight tying.
- `tinylm/tokenizer.py` — CharTokenizer (vocab built from corpus).
- `tinylm/data.py` — corpus loading, train/val split, batching, evaluation.
- `tinylm/train.py` — AdamW + LR schedule + grad clipping; writes checkpoint + `outputs/metrics.json`.
- `tinylm/generate.py` — temperature/top-k sampling from a checkpoint.
- `tinylm/cli.py` — `demo` / `train` / `generate` subcommands.

Entry points: `tinylm demo` (installed), `python -m tinylm demo`, `python main.py demo` (shim).
