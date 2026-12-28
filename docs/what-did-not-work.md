# What did not work

Kept because it may save somebody else the time. Same PC and same way of measuring as in [optimizations.md](optimizations.md).

## December 2026, on the way to v2

| Idea | Result |
|---|---|
| **Turbo**: skip experts with little weight that are not in VRAM | 18.4 → 15.4 ms per token, but perplexity rises by **2.1 % (±0.5)** on top, so 4.7 % (±0.9) in total compared with 4 bits. Off by default |
| "Smart" Turbo: always load the first missing expert | no longer faster: each missing expert costs about 0.12 ms, the first one too |
| Average expert instead of the skipped one | does not help |
| Correcting the 3-bit error afterwards | it is practically random, there is nothing to correct |
| 4 instead of 6 bits for the fixed matrices | another 20 µs per matrix, but +7.2 % ±2.5 perplexity |
| Copying experts ahead only above a confidence threshold | no gain: the rank says everything, the probability adds nothing |
| Trained network that predicts experts two layers ahead | 72 instead of 62 % right on project text, 66 instead of 70 % in chats, no gain in speed |
| One CUDA graph per layer with a kernel that waits for the CPU | no gain. Windows holds copies back behind a graph that waits for exactly these copies |
| Bookkeeping after the launch instead of before it | 4 ms slower, hardly any copies arrive in time |
| Values of the conversation memory in RAM, only the important rows are fetched | correct, saves VRAM, but no gain in speed |
| Using the same values in all layers | the layers are not alike: cosine 0.07, random would be 0.05 |
| Quick preselection of words before the word matrix | needs 512 of 2,048 dimensions to be safe and would save 0.4 ms |
| Scanning the exact window of the conversation memory as integers | saves 60 ms of 3.9 s and costs 2.4 % perplexity on German text. One run per text did not show it, ten did |
| Reading and writing in one common pass for two agents | 1 to 2.5 % |
| Four agents instead of two | hardly more tokens in total, each one much slower |

## October 2026, on the way to v1

| Idea | Result |
|---|---|
| The card looks up all experts by itself, one graph per token, the CPU only helps with missing ones | correct, but slower: 25.5 to 26.9 instead of 27.7 tok/s. The CPU work was already hidden behind the card |
| Pinning all 4-bit experts in RAM (16.9 GiB) | impossible: Windows allowed at most 14.77 GiB of pinned memory on this PC with 32 GB. With 3 bits they fit |
| A separate draft model (DFlash) | takes 0.77 GB of VRAM, about 23 % of the expert cache. Estimated gain 0 to 5 %, so it was not built |
| 4 bits for the attention matrices | 5.2 % loss, no speed |
| Decoding the 4-bit weights with a bit trick | 0.8 to 1.0 times as fast: the kernels wait for memory, not for arithmetic |
| Reading a missing expert in four parallel pieces | no gain |
| One graph per layer, the CPU polls a counter instead of waiting for an event | no gain |
| Guessing 12 or 16 experts per layer instead of 8 | no difference with 12 GB of pinned RAM |

## Lessons

- **Check a new cache by letting it read its own context.** The 4-bit memory looked perfect as long as it started from a context that
  the 8-bit version had read. Reading by itself it lost 586 %. The cause was a bug at the start of a text.
- **Compare with the scatter of the old version, not with zero.**
- **One prompt is not a benchmark.** Speed at 100 tokens of context says little about an agent with 25,000.
- **A small set of tasks misleads.** Our first rounds showed 95 against 89 % solved, with 192 runs each it was 92 against 91 %. We rely on perplexity.
