# Every optimization, with numbers

All numbers were measured on one PC: GTX 1070 (8 GB, Pascal), PCIe 3.0 x16, Ryzen 7 5700X, 32 GB RAM, Windows 11. "ms" means
milliseconds per token unless the table says something else. Lower is better.

How to read the tables:

- **alone**: measured by switching only this one thing on and off. **together**: only measured in combination with others.
  **calculated**: derived from other measurements, not timed directly.
- The rows were measured at different times on different states of the engine. **They do not add up** to the total.
- "Quality" is the change in perplexity against the version before it. ± is the statistical uncertainty. "none" means the same
  arithmetic, "not measurable" means that the difference disappears in the noise.
- A caveat about noise: on this card the engine is not bit-deterministic between two runs, because parallel additions happen in
  varying order. Differences are therefore always compared with the difference of the old version to itself.

## The big picture

![Where the time of one token goes](flamegraph.svg)

| | One pass | What changed |
|---|---|---|
| v1, with 4-bit experts | 37.1 ms | already optimized, see October below |
| v1 with 3-bit experts | 24.1 ms | the experts are smaller, all of them fit into RAM and more of them into VRAM |
| v2 | 17.4 ms | everything below. The predictor comes on top and is not part of this number |

In use, v2 writes 58 to 68 tokens per second in short conversations, 49 to 55 in OpenCode, about 51 behind 52,000 tokens and 32 to 36
behind 100,000 to 160,000 tokens. v1 wrote 25 to 30.

## Writing: December 2026 (v2)

| Optimization | Before | After | Saves | Quality | Measured |
|---|---|---|---|---|---|
| **3-bit experts** (2, 3 or 4 bits per matrix, mixed) | 31.8 ms | 25.2 ms | 6.6 ms | **+2.5 % ±0.8** on new text for all of v2, about +20 % on Python texts the model probably knows by heart. | alone |
| **Fixed matrices in 6-bit integers**, x in 8 bits, four products per instruction (`dp4a`) | 92.7 µs per Q,K,V matrix | 63.8 µs | 1.6 ms | −1.8 % ±1.0, no loss measurable | alone |
| **Missing experts are copied while the others compute** | | | 1.6 ms | none | alone |
| **Better choice of the expert to drop** (use counts with a half-life of 100 tokens) and no gaps in VRAM: 73 instead of 67 places per layer | | | 0.6 ms | none | alone |
| **Router and the guess for the next layer in one kernel** | 45.9 µs | 21.7 µs | 1.0 ms | none | alone |
| **Experts in one fused kernel** instead of several launches | 105.8 µs for 6 experts | 76.8 µs | 1.0 ms | none | alone |
| **More experts copied ahead** (8 guessed per layer, at most 3 copied) | 18.0 ms | 17.5 ms | 0.5 ms | none | alone |
| **Predictor**: the model's own draft layer guesses the next token, both are checked in one pass | 17.6 ms | 15.5 ms | 2.1 ms | none, every token is checked | alone |
| **Language filter**: scripts that do not occur are not scored | 30.1 ms | 29.4 ms | 0.7 ms | none for the scripts in use | alone |
| Picking the token on the CPU | 0.8 ms | 0.4 ms | 0.4 ms | none, 300 of 300 tokens equal | alone |

The predictor is right in 77 to 79 % of the cases: numbers 98 %, line breaks 95 %, punctuation 88 %, beginnings of words 67 %.
A pass with two tokens costs about 1.6 times a normal one, that is why it does not double the speed.

### Why perplexity and not solved tasks

We also ran 24 small programming tasks 8 times each: v2 solved 174 of 192 (90.6 %), the 4-bit model 176 of 192 (91.7 %). That is no evidence in either
direction: only 24 different tasks, most of them easy, and the difference is far within chance. An earlier round with fewer runs even seemed to show
95 against 89 %. Perplexity compares every single one of 5,200 tokens and is much more precise.

## Long conversations

| Optimization | Before | After | Quality | Measured |
|---|---|---|---|---|
| **Conversation memory (KV cache) in 4 instead of 8 bits**, rotated first so that no value sticks out | 60k tokens: 41.0 tokens/s | 48.7 | +0.04 % ±0.43, not measurable | alone, Turbo |
| | 120k: 31.8 | 43.3 | | |
| | 184k: 25.6 | 38.7 | | |
| Memory for 4 agents with 92,000 tokens each | did not fit | fits, 1.9 GB | | alone |

## Reading a prompt

| Optimization | Before | After | Measured |
|---|---|---|---|
| Small pieces fetch only the experts they need: 20 new tokens | 1.27 s | 0.48 s | alone |
| 70 new tokens | 1.49 s | 0.46 s | together |
| Fixed matrices as integers, 64 rows at once: 4,096 tokens | 581 tokens/s | 723 | alone |
| Experts as integers and smaller steps on top of that | 723 | 825 | together |
| **Attention scans the 4-bit keys first** and reads only the values that matter: 4,096 tokens behind 61,000 | 27.9 s | 7.7 s | alone |
| A document with 52,000 tokens | 208 s | 86 s | together |

## Two agents at the same time

Tokens per second of both together, exact mode, different topics:

| Optimization | Before | After | Measured |
|---|---|---|---|
| Fused kernels for several conversations | 35.9 ms per pass | 33.6 ms | alone |
| More experts copied ahead | 33.6 ms | 32.6 ms | alone |
| The predictor lends its memory: 8 more expert places per layer | 32.6 ms | 30.9 ms | alone |
| **Result with 9,000 tokens each** | 55.8 tokens/s | 64.7 | together |

Against one after the other, two at once are 31 % faster with 1,000 tokens each, 21 % with 8,000 and 13 % with 25,000. The limit
is PCIe: different topics need different experts. More than two hardly gain anything.

## Writing: October 2026 (already in v1)

| Optimization | Effect | Measured |
|---|---|---|
| First engine | 17.4 tokens/s | |
| No copies between CPU and GPU inside CUDA graphs. Each one costs about 60 µs under Windows, kernels write into pinned memory instead | +11 % | alone |
| Experts in VRAM are computed while the CPU resolves the rest | +6 % | alone |
| An expert is stored in VRAM while it is being read | pays off from about 12 GB of pinned RAM | alone |
| An expert is held in RAM or VRAM, not in both (below 10 GB of RAM) | +5 % | alone |
| Unused reads are not waited for | +2 % | alone |
| Load first, compute later in the last expert matrix | +1 % | alone |
| **Together** | 27.5 to 28.0 tokens/s | together |
| Copies for the next layer start one layer ahead | +7 % | alone |
| Smaller GPU blocks (128 threads) and split kernels | +1.0 % and +0.75 % | alone |

## Things that do not make it faster but keep it alive

- An answer or a thought that repeats itself is stopped after about 1,000 tokens instead of running to the limit of 32,000.
- A conversation that loses its place on the card is kept in RAM, as an exact copy.
- System prompts survive a restart. OpenCode's has about 9,000 tokens and took 20 seconds to read each time.

What was tried and thrown away is in [what-did-not-work.md](what-did-not-work.md).
