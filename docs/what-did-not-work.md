# What did not work

Kept because it may save somebody else the time. Same PC and same way of measuring as in [optimizations.md](optimizations.md).

| Idea | Result |
|---|---|
| **Turbo**: skip experts with little weight that are not in VRAM | 18.4 → 15.4 ms per token, but perplexity rises by **2.1 % (±0.5)** on top, so 4.7 % (±0.9) in total compared with 4 bits. It also solved fewer programming tasks in a small earlier test. Off by default |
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

## Lessons

- **Check a new cache by letting it read its own context.** The 4-bit memory looked perfect as long as it started from a context that
  the 8-bit version had read. Reading by itself it lost 586 %. The cause was a bug at the start of a text.
- **Compare with the scatter of the old version, not with zero.**
- **One prompt is not a benchmark.** Speed at 100 tokens of context says little about an agent with 25,000.
- **Perplexity is not the same as solving tasks.** Both were measured before anything became a default.
