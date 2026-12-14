# TinyLM — Train a Small Language Model From Scratch (PyTorch, CPU)

[![CI](https://github.com/HarshTekwani21/tinylm/actions/workflows/ci.yml/badge.svg)](https://github.com/HarshTekwani21/tinylm/actions/workflows/ci.yml) [![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/) [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A complete, original, decoder-only Transformer language model written from
scratch in PyTorch (no pretrained weights, no downloads, fully offline).
It trains on a small bundled synthetic corpus on CPU in well under two
minutes and generates character-level text in the style of that corpus.

## Architecture

```
token ids
  -> token embedding + learned position embedding
  -> n_layer x [ LayerNorm -> causal multi-head self-attention -> residual
                 LayerNorm -> MLP (GELU, 4x expansion) -> residual ]
  -> final LayerNorm
  -> linear LM head (weight-tied to the token embedding by default)
```

- Pre-norm blocks, explicit causal mask (a registered `(1,1,T,T)`
  lower-triangular buffer; future positions are set to `-inf` before softmax).
- Configurable `n_layer` / `n_head` / `n_embd` / `seq_len` / `dropout`,
  optional weight tying. Default `train` model: 4 layers, 4 heads, 128 dims,
  seq_len 64 → **804,096 parameters** (vocab 36 on the bundled corpus).
  The `demo` model: 2 layers, 64 dims → **103,936 parameters**.
- Loss is next-token cross-entropy; generation is autoregressive sampling
  with temperature and top-k.

## How to run

Requirements: Python 3.11+, PyTorch ≥ 2.0 (CPU is fine). Install with
`pip install -r requirements.txt` (PyTorch is the only dependency).

```bash
# 1) Quick end-to-end demo: trains a SMALL model for 150 steps (~15-50 s
#    depending on machine load), prints before/after val loss, then
#    generates 3 samples. Recommended first run.
python main.py demo

# 2) Full training with the default model (400 steps, CPU, < ~2 min):
python main.py train --steps 400

#    Train on your own text file instead of the bundled corpus:
python main.py train --steps 400 --corpus path/to/your_text.txt

# 3) Generate from the checkpoint saved by train/demo:
#    (writes outputs/tiny_lm.pt + outputs/metrics.json)
python main.py generate --prompt "One morning in the village, Mira opened the door of the small cottage. "
python main.py generate --prompt "In the evening, Elena lit" --temperature 0.7 --top-k 10 --max-new-tokens 120

# 4) Tests (tokenizer round-trip, causal mask, overfit-a-batch,
#    checkpoint save/load round-trip):
python -m unittest discover -s tests -v
```

## Corpus

`data/corpus.txt` (33,626 characters, 36-character vocabulary, 138 distinct
words) is generated deterministically by `data/build_corpus.py` (seed 42) —
run `python data/build_corpus.py` to reproduce it byte-for-byte. It is fully
original synthetic text: four hand-written story skeletons (village morning,
garden, journey, evening) with a small cast (4 names, 4 places, 4 objects,
4 animals) chosen once per paragraph and reused consistently inside it.
The high repetition is deliberate: it is what lets a tiny model trained for
a few hundred steps produce recognizably structured output. To train on
real text instead, pass `--corpus <path>`; expect to need many more steps
(see Limitations).

## Character tokenizer — tradeoffs

`CharTokenizer` builds its vocabulary from the unique characters of the
corpus (sorted), one token per character.

- **Pros:** trivial to build, no dependencies, tiny embedding/LM-head
  (36 symbols here), and spelling/local patterns are exactly what a small
  model can learn from a small corpus. Works on any text file unchanged.
- **Cons:** sequences are long (1 token/character), so model capacity goes
  into spelling; frequent words are not single units; generation is
  character-by-character, so errors compound (a wrong letter derails the
  next word); characters outside the corpus vocab are skipped at prompt
  time. Byte-pair encoding (BPE) would shorten sequences 3–4× and usually
  learn/tag faster on larger corpora — see *How to scale*.

## Hyperparameters

Training (`python main.py train`, defaults; all overridable by CLI flags):

| Parameter | Default | Notes |
|---|---|---|
| steps | 400 | AdamW optimizer steps |
| batch_size | 32 | random windows per step |
| seq_len | 64 | see "Why seq_len 64?" below |
| n_layer / n_head / n_embd | 4 / 4 / 128 | 804,096 params at vocab 36 |
| learning_rate | 3e-3 | AdamW, weight_decay 0.01 |
| LR schedule | cosine → 10% of peak | over the 400 steps |
| grad_clip | 1.0 | global norm clipping |
| eval_interval / n_eval_batches | 50 / 20 | train+val loss & perplexity |
| val_fraction | 0.1 | last 10% of characters |
| seed | 42 | model init, batch sampling (eval uses its own generator) |

Demo (`python main.py demo`): a deliberately smaller/faster configuration —
150 steps, batch 256, seq_len 32, 2 layers / 4 heads / 64 dims
(103,936 params), constant LR 5e-3, generation at temperature 0.7, top-k 10.

**Why seq_len 64 (train) / 32 (demo) instead of 128?** Empirically on this
machine and corpus, shorter windows reach a far lower loss per wall-clock
second: a 128-length, batch-32, 400-step run took ~90–130 s and reached
val loss ~1.1 with poorer samples, whereas seq_len 64 reached val loss
~0.26 and produced clean template sentences. Local spelling and
sentence-transition structure — what a tiny char model learns first — is
fully inside a 64-char (even 32-char) window. Use `--seq-len 128` if you
want longer context and have the time.

## What was observed

Real numbers are in [RESULTS.md](RESULTS.md). Summary:

- **Demo** (150 steps, small model): val loss **3.606 → 0.491 (−86.4%)**,
  perplexity 36.8 → 1.63, ~11 s training. Samples contain whole correct
  template sentences (e.g. *"the garden was quiet again, and Elena slept
  well that night"*), but also spelling blends and repetitions — typical
  for a 100k-parameter character model after 150 steps.
- **Full train** (400 steps, default model): val loss **3.633 → 0.264**,
  perplexity 1.30, 37 s on an unloaded machine (up to ~90 s under CPU load).
- Lower temperature / smaller top-k gives noticeably cleaner text than
  temperature 0.8 / top-k 40 at this scale; greedy decoding is cleanest.
- Train and val loss track each other closely (the corpus is repetitive,
  so there is little generalization gap); the model largely memorizes the
  sentence templates and recombines their slots.

## Limitations

- **Memorization, not general language ability.** The bundled corpus is
  synthetic and templated; the model learns its sentence rhythm and
  vocabulary, not English in general. On a new corpus (e.g. real prose)
  400 steps will look far weaker — expect to scale steps/data/model.
- **Character-level generation** is slow and error-prone: spelling blends
  ("slles", "waitinght") and repeated phrases are common; long-range
  consistency (keeping the same name/place/object across a whole story)
  is weak, especially with seq_len 32/64 windows.
- **Sampling sensitivity:** temperature 0.8 / top-k 40 (the `generate`
  defaults, fine for the 400-step model) can derail the 150-step demo
  model; 0.7 / top-k 10 or greedy works better there.
- CPU-only by design (`device="cpu"` everywhere); timing varies with
  machine load (observed ~37–89 s for `train --steps 400`).

## How to scale

- **BPE/tokenizer upgrade:** replace `CharTokenizer` with a byte-pair
  encoder (train a vocab of a few thousand merges on the corpus). Shorter
  sequences → more text per window, faster learning of word-level patterns.
  Everything else (model, training loop, sampling) stays the same shape.
- **More data & steps:** train on megabytes of text, raise steps/batch,
  and use `--seq-len 128`+ for longer context. Watch val loss: when it
  stops tracking train loss, you are in the generalization regime.
- **GPU:** the code is device-agnostic except for the hardcoded `"cpu"` in
  `tinylm/train.py` / `generate.py` — pass `"cuda"` (and consider
  `torch.compile`, larger batch, mixed precision) for a large speedup.
- **Model:** increase `n_layer`/`n_embd` (the 4L/128d default is ~0.8M
  params; the architecture scales to the usual ~10–100M range unchanged),
  consider dropout > 0 once data is plentiful.

## Project structure

```
main.py                  CLI: train / generate / demo
tinylm/model.py          TinyGPT (config, causal attention, MLP, blocks)
tinylm/tokenizer.py      CharTokenizer
tinylm/data.py           corpus loading, train/val split, batching, eval loss
tinylm/train.py          training loop, LR schedule, checkpoint + metrics.json
tinylm/generate.py       checkpoint loading, temperature/top-k sampling
data/build_corpus.py     deterministic corpus generator (seed 42)
data/corpus.txt          generated corpus (33,626 chars)
tests/test_smoke.py      unittest smoke tests (pytest-compatible)
outputs/tiny_lm.pt       checkpoint (model + config + vocab) after a run
outputs/metrics.json     loss history and run metadata after a run
RESULTS.md               real measured numbers from the demo run
requirements.txt         torch>=2.0 only
```


## Project layout (professional)

```
03_slm_training/
├── pyproject.toml          # packaging + `tinylm` console entry point
├── main.py                 # thin shim -> tinylm.cli (back-compat)
├── tinylm/                 # importable package (cli.py, __main__.py, model/train/generate)
├── scripts/run_demo.py
├── examples/             # generate_from_checkpoint.py
├── config/train.example.json
├── docs/ARCHITECTURE.md
└── tests/
```

Install: `pip install -e .` then `tinylm demo` (or `python -m tinylm demo`).
