# TinyLM — Results (real demo run)

All numbers below are from an actual `python main.py demo` run on this
machine (PyTorch 2.6.0+cpu, Python 3.11, seed 42), not fabricated.
The samples in quotes are verbatim model output (prompt echoed, as the
demo prints it).

## Demo run: `python main.py demo`

Small quick model: 2 layers / 4 heads / 64 dims, seq_len 32, batch 256,
constant LR 5e-3, **150 steps**, corpus 33,626 chars, vocab 36,
**103,936 parameters**, generation temperature 0.7 / top-k 10.

| Metric | Initial (step 0) | Final (step 150) |
|---|---|---|
| Train loss | 3.6039 | 0.4438 |
| Val loss | 3.6060 | 0.4905 |
| Val perplexity | 36.82 | 1.63 |

- **Val loss dropped 86.4%** (3.6060 → 0.4905), far above the 25% target.
- Training time: **10.7 s** (demo total incl. generation ~12.4 s;
  wall-clock incl. interpreter startup ~14 s on an unloaded machine;
  ~50 s was observed under heavy CPU load).
- Loss curve (val): step 0 = 3.6060 → 50 = 1.8596 → 100 = 1.0648 → 150 = 0.4905.
- Full history is recorded in `outputs/metrics.json`; checkpoint in
  `outputs/tiny_lm.pt`.

### Generated samples (verbatim)

Sample 1 (prompt: "One morning in the village, Mira opened the door of the small cottage. "):

> "One morning in the village, Mira opened the door of the small cottage. The village. The river was quiet at and the sun rose slles. Elena took the basket basket and by the gate waitinght, and the cottage slept the nithe fire hate ga"

Sample 2 (prompt: "In the garden behind the cottage, Tomas planted "):

> "In the garden behind the cottage, Tomas planted the old owely ontebok and the basket on the taba. Bete movenill the wall the oitaght, and the rote the gate with a basket of aples. A small foht rate basket on "

Sample 3 (prompt: "In the evening, Elena lit the lantern in the small kitchen. "):

> "In the evening, Elena lit the lantern in the small kitchen. Elena walked beside. A so the garden was quiet again, and Elena slept well that night. Ougats minght, and the rile the lanted out fipaiet, and the nold owith ta"

Reading of the samples: the model has learned the corpus's sentence
templates, story vocabulary and punctuation (whole correct sentences
appear, e.g. *"the garden was quiet again, and Elena slept well that
night"*), but character-level spelling blends and repetitions remain —
expected for a ~100k-parameter character model after 150 steps.

## Verification run: `python main.py train --steps 400`

Separate run with the default model (4 layers / 4 heads / 128 dims,
seq_len 64, batch 32, cosine LR 3e-3 → 3e-4, 804,096 parameters):

- Val loss **3.6329 → 0.2639**, val perplexity **37.82 → 1.30**.
- Training time **36.9 s** on an unloaded machine (the same command took
  ~89 s in an earlier run under heavy CPU load — still under 2 minutes).
- `python main.py generate --prompt "One morning in the village, Mira opened the door of the small cottage. " --seed 43`
  on that checkpoint produced, verbatim:

> "One morning in the village, Mira opened the door of the small cottage. The forest was quiet, and the dooly the wsold key slept st ay ouned wloves. A dooard dt raut best ay the garden walked toward the rived. At the river, they toote n wark"

## Tests

`python -m unittest discover -s tests -v` — **4/4 passed** (~1.3 s):
tokenizer round-trip, causal-mask check (perturbing future tokens does
not change past logits), overfit-a-small-batch (loss decreases over
30 steps), and checkpoint save/load round-trip (identical logits).
