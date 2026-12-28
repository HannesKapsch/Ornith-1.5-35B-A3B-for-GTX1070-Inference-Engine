# Every optimization, with numbers

All numbers were measured on one PC: GTX 1070 (8 GB, Pascal), PCIe 3.0 x16, Ryzen 7 5700X, 32 GB RAM, Windows 11. "ms" means
milliseconds per token unless the table says something else. Lower is better.

How to read the tables:

- **alone**: measured by switching only this one thing on and off. **together**: only measured in combination with others.
  **calculated**: derived from other measurements, not timed directly.
- The rows were measured at different times on different states of the engine. **They do not add up** to the total.
- "Quality loss" is the rise in perplexity against the version before it. ± is the statistical uncertainty. "none" means the same
  arithmetic, "not measurable" means that the difference disappears in the noise.
- A caveat about noise: on this card the engine is not bit-deterministic between two runs, because parallel additions happen in
  varying order. Differences are therefore always compared with the difference of the old version to itself.

## The big picture

<img src="flamegraph.svg" width="100%" alt="Flamegraph: where the time of one token goes in v0, llama.cpp, v1, v1 with 3-bit experts and v2">

| | One pass | What changed |
|---|---|---|
| v0, October 2026 | 52.0 ms | the first engine that worked: 4-bit experts in VRAM, RAM and on the SSD |
| v1 (1.0.2) | 31.6 ms | the same 4-bit experts, everything under [October](#writing-from-v0-to-v1-october-2026) |
| v1 with 3-bit experts | 23.2 ms | the experts are smaller, so all of them fit into RAM and more of them into VRAM. The bookkeeping of the experts was rewritten for that. Everything from October is in it, nothing from December |
| v2 | 17.6 ms | everything under [December](#writing-from-v1-to-v2-december-2026). The predictor comes on top and is not part of this number |

In v0, almost half of the time was waiting: handing over between CPU and card, copies and the SSD. The four versions were split with the same tool on the same text.

llama.cpp is in the picture for comparison: 43 ms on this text. It leaves most experts to the CPU, and that alone takes 21 ms. This engine brings them to the
card instead. For the bar, the experts of 34 layers were placed on the CPU by hand, in the table below it
places them by itself. The bar is also less exact: the CPU part was timed where llama.cpp changes between card and CPU anyway, the parts on the card are split in proportion.

Speed in use, the same requests for all, on one day:

| | v0, October | llama.cpp | v1 | v1 with 3-bit experts | v2 |
|---|---|---|---|---|---|
| Short conversation | 16–19 tok/s | 25–26 tok/s | 33–37 tok/s | 40–45 tok/s | **63–66 tok/s** |
| With 8,000 tokens in front, as in a coding agent | 15 tok/s | 25 tok/s | 30–31 tok/s | 39 tok/s | **55 tok/s** |
| Behind 52,000 tokens | 13 tok/s | 20 tok/s | 26 tok/s | 32 tok/s | **51 tok/s** |
| Behind 107,000 tokens | 11 tok/s | 19 tok/s | 22 tok/s | 26 tok/s | **45 tok/s** |
| Two agents at once, 10,000 tokens to read and 500 to write each: both done after | one after the other | 121 s | one after the other | one after the other | **46 s** |
| Reading 52,000 tokens | 289 s | 297 s | 213 s | 212 s | **88 s** |

llama.cpp is PrismML's fork, build 12368, with a 4-bit file of the same model (Q4_K_M, converted only for this speed test). It has no draft layer in this file. It places the layers by itself,
only the context is set to 108,000 tokens. With all settings at their default it chose a context of 4,096 tokens and refused the longer requests.
Placed by hand (experts of 34 layers on the CPU, pieces of 1,024 tokens), it wrote at 26 tokens per second as well and read 8,000 tokens in 23 instead of
35 seconds. With 3.5 bits, placed by hand, it reached 28 tokens per second and read the 52,000 tokens in 193 seconds, faster than v1. Its experimental
cache for experts on the card did not help: 24 to 27 tokens per second after warming up.

## Writing, from v0 to v1: October 2026

"Before" and "after" are converted from tokens per second, measured with 8 different prompts. The steps were measured on different evenings, so one row does not
start exactly where the last one ended.

| Optimization | Before | After | Saves | Quality loss | Measured |
|---|---|---|---|---|---|
| **v0, the first engine** | | 57.5 ms | | | |
| Better settings: 3 GB instead of 0.5 GB of pinned RAM, 8 instead of 12 guessed experts | 57.5 ms | 54.3 ms | 3.2 ms | none | together |
| **No copies between CPU and card inside CUDA graphs.** Each one costs about 60 µs under Windows, kernels write into pinned memory instead | 54.3 ms | 49.0 ms | 5.3 ms | none | alone |
| **12 GB of pinned RAM** instead of 3 | 49.0 ms | 44.8 ms | 4.2 ms | none | alone |
| **An expert is stored in VRAM while it is being read.** Pays off from about 12 GB of pinned RAM | 44.8 ms | 40.0 ms | 4.8 ms | none | alone |
| **Experts in VRAM are computed while the CPU looks for the rest** | 40.5 ms | 38.2 ms | 2.3 ms | none | alone |
| Reads that turn out to be useless are not waited for | 37.5 ms | 36.6 ms | 0.8 ms | none | alone |
| Load first, compute later in the last expert matrix | | | 0.4 ms | none | calculated from +1 % |
| Guess experts two layers ahead | 36.4 ms | 36.0 ms | 0.4 ms | none | alone |
| 13.5 instead of 12 GB of pinned RAM | 36.1 ms | 34.2 ms | 1.9 ms | none | alone |
| Leaner Python loop for each layer | 34.2 ms | 33.7 ms | 0.6 ms | none | alone |
| Copies for the next layer start one layer ahead | | | 2.2 ms | none | calculated from +7 % |
| Smaller GPU blocks (128 threads) and split kernels | | | 0.6 ms | none | calculated from +1.0 % and +0.75 % |
| **Language filter**: scripts that do not occur are not scored | 30.1 ms | 29.4 ms | 0.7 ms | none for the scripts in use | alone |
| **v1** | | about 30 ms | **27.4 ms** | | sum of the rows |

The rows save 27.4 ms, from 57.5 to about 30 ms. The picture above shows 20.4 ms, from 52.0 to 31.6 ms. The end is about the same, the start is not: other texts,
other evenings, and v0 depends a lot on how much of the model Windows has in its file cache. Only with less than 10 GB of pinned RAM: an expert is held in RAM or VRAM, not in both, 46.9 → 44.8 ms.

Reading and starting also became faster in October:

| Optimization | Before | After | Measured |
|---|---|---|---|
| Six threads read the experts for a new message instead of one: time to the first word | 2.8 s | 1.7 s | alone |
| Reading takes experts that are already in pinned RAM from there, not from the file | 353 tokens/s | 536 | alone |
| The first message after the start, 1,165 tokens | 10.4 s | 3.9 s | together |
| The experts that were in use are remembered when the server stops: first answer after the start | 28.7 tokens/s | 32.9 | alone |

## Writing, from v1 to v2: December 2026

| Optimization | Before | After | Saves | Quality loss | Measured |
|---|---|---|---|---|---|
| **3-bit experts** (2, 3 or 4 bits per matrix, mixed) | 31.6 ms | 23.2 ms | 8.4 ms | **+2.5 % ±0.8** on new text for all of v2, about +20 % on Python texts the model probably knows by heart. | alone |
| **Fixed matrices in 6-bit integers**, x in 8 bits, four products per instruction (`dp4a`) | 92.7 µs per Q,K,V matrix | 63.8 µs | 1.6 ms | no loss measurable (−1.8 % ±1.0) | alone |
| **Missing experts are copied while the others compute** | | | 1.6 ms | none | alone |
| **Better choice of the expert to drop** (use counts with a half-life of 100 tokens) and no gaps in VRAM: 73 instead of 67 places per layer | | | 0.6 ms | none | alone |
| **Router and the guess for the next layer in one kernel** | 45.9 µs | 21.7 µs | 1.0 ms | none | alone |
| **Experts in one fused kernel** instead of several launches | 105.8 µs for 6 experts | 76.8 µs | 1.0 ms | none | alone |
| **More experts copied ahead** (8 guessed per layer, at most 3 copied) | 18.0 ms | 17.5 ms | 0.5 ms | none | alone |
| **Predictor**: the model's own draft layer guesses the next token, both are checked in one pass | 17.6 ms | 15.5 ms | 2.1 ms | none, every token is checked | alone |
| Picking the token on the CPU | 0.8 ms | 0.4 ms | 0.4 ms | none, 300 of 300 tokens equal | alone |

The predictor is right in 77 to 79 % of the cases: numbers 98 %, line breaks 95 %, punctuation 88 %, beginnings of words 67 %.
A pass with two tokens costs about 1.6 times a normal one, that is why it does not double the speed.

### Why perplexity and not solved tasks

We also ran 24 small programming tasks 8 times each: v2 solved 174 of 192 (90.6 %), the 4-bit model 176 of 192 (91.7 %). That is no evidence in either
direction: only 24 different tasks, most of them easy, and the difference is far within chance. An earlier round with fewer runs even seemed to show
95 against 89 %. Perplexity compares every single one of 5,200 tokens and is much more precise.

## Long conversations

| Optimization | Before | After | Quality loss | Measured |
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

## Things that do not make it faster but keep it alive

- An answer or a thought that repeats itself is stopped after about 1,000 tokens instead of running to the limit of 32,000.
- A conversation that loses its place on the card is kept in RAM, as an exact copy.
- System prompts survive a restart. OpenCode's has about 9,000 tokens and took 20 seconds to read each time.

What was tried and thrown away is in [what-did-not-work.md](what-did-not-work.md).
