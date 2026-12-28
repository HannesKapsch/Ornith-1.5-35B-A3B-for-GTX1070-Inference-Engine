<div align="center">

# Run a 35B LLM locally on a GTX 1070 (8 GB VRAM)

**Ornith-1.5-35B as your own coding agent, on a graphics card from 2016 that costs about $90 used.**

58–66 tokens per second · 184,000 tokens of context · works in OpenCode · the model runs offline

[Install](#install) · [Speed](#speed) · [What makes it fast](#what-makes-it-fast) · [What it costs](#what-it-costs) · [FAQ](#faq) · [All optimizations](docs/optimizations.md) · [What did not work](#what-did-not-work)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/dashboard-dark.png">
  <img alt="Dashboard of the local LLM server on a GTX 1070: tokens per second, conversations, VRAM, last answers, settings and live text of two agents" src="docs/dashboard-light.png">
</picture>

<sub>The dashboard, with example values. At the bottom you read along while two agents work.</sub>

</div>

The weights of [Ornith-1.5-35B-A3B](https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B-NVFP4) are more than twice as large as the memory of
this card, and most current AI software is no longer tuned for it. So this project brings its own engine: every CUDA kernel is
written and measured for the GTX 1070. The installer sets up everything, including the agent in [OpenCode](https://opencode.ai).

If you already have a PC with 32 GB of RAM, this is one of the cheapest ways to run a model of this size at home at a speed you can work with.

## Speed

This engine has been optimized twice. **v0** was the first one that worked, **v1** was about twice as fast, and **v2** almost doubles that again:

| | v0, October | llama.cpp | v1 | v1 with 3-bit experts | v2 |
|---|---|---|---|---|---|
| Short conversation | 16–19 tok/s | 25–26 tok/s | 33–37 tok/s | 40–45 tok/s | **63–66 tok/s** |
| With 8,000 tokens in front, as in a coding agent | 15 tok/s | 25 tok/s | 30–31 tok/s | 39 tok/s | **55 tok/s** |
| Behind 52,000 tokens | 13 tok/s | 20 tok/s | 26 tok/s | 32 tok/s | **51 tok/s** |
| Behind 107,000 tokens | 11 tok/s | 19 tok/s | 22 tok/s | 26 tok/s | **45 tok/s** |
| Two agents at once, 10,000 tokens to read and 500 to write each: both done after | one after the other | 121 s | one after the other | one after the other | **46 s** |
| Reading 52,000 tokens | 289 s | 297 s | 213 s | 212 s | **88 s** |

- **v0**: the first engine of this project, October 2026, 4-bit experts. **v1**: version 1.0.2, also 4 bits. **v1 with 3-bit experts**: a step in
  between that was never released. It has all optimizations of v1 and none of v2, only smaller experts that all fit into RAM. **v2**: this version.
- **llama.cpp** (Ollama is built on it) is here for comparison: PrismML's fork, build 12368, with a 4-bit file of the same model. It places the layers
  by itself, only the context size is set by hand. With layers placed by hand it wrote just as fast and read about a third faster.
  At the same 4 bits, compare it with v1. With a 3.5-bit file it reached 28 tok/s, against 63–66 in v2.

The long texts are source code of the Python standard library, and the answers are not random (temperature 0). The numbers of v2 include its predictor, which
likes such text. The file for llama.cpp has no draft layer, so it writes one word at a time. v0 had no server and got the same requests directly.

All versions ran on the same PC on the same day: GTX 1070 at PCIe 3.0 x16, Ryzen 7 5700X, 32 GB of RAM, without quality tricks such as
skipping experts. In daily use in OpenCode, v2 writes 49 to 55 tokens per second.

## Install

You need Windows 10 or 11, a **GTX 1070** with a current driver, **32 GB of RAM**, 27 GB of free space (best on an internal SSD) and
[OpenCode](https://opencode.ai) 2.x.

```bash
git clone https://github.com/HannesKapsch/Ornith-1.5-35B-A3B-for-GTX1070-Inference-Engine.git
cd Ornith-1.5-35B-A3B-for-GTX1070-Inference-Engine
.\install.bat --dir C:\ornith
```

Then double-click **Ornith start** on the desktop, open OpenCode and choose the agent **ornith**.

<details>
<summary><b>What the installer does</b></summary>

1. Checks the graphics card, RAM and disk before it changes anything
2. Sets up its own Python environment (7 GB)
3. Builds the weights: downloads only the parts it needs (18 of 39 GB), repacks them and checks each layer against a checksum
4. Starts the server once and asks a test question
5. Adds two agents and one provider to OpenCode, in files of their own. Your settings and other models stay as they are
6. Puts three icons on the desktop: **Ornith start**, **Ornith stop**, **Ornith dashboard**

After an interruption, run the same command again. `.\install.bat uninstall` shows what it will remove, asks, and removes only that.

</details>

<details>
<summary><b>Other cards, less RAM, other programs</b></summary>

- Only the GTX 1070 is tested. Other Pascal cards with 8 GB may work. Newer cards are rejected because the kernels are not made for
  them, `--force` tries it anyway.
- With 16 GB of RAM, use [version 1.0.2](../../releases/tag/v1.0.2).
- The server also speaks the OpenAI, Anthropic, Google and Ollama formats. The addresses are at the bottom of the dashboard, any key
  works. Only OpenCode is tested and supported.

</details>

## What makes it fast

<img src="docs/flamegraph.svg" width="100%" alt="Flamegraph: time per token of a 35B LLM on a GTX 1070, 52.0 ms in v0, 43.2 ms in llama.cpp, 31.6 ms in v1, 23.2 ms with 3-bit experts, 17.6 ms in v2">

llama.cpp lets the CPU compute most of the experts. This engine brings them to the card, and that is where it gains the most.

From v0 to v1, the largest steps were:

| Optimization in v1 | Saves per token | Quality loss |
|---|---|---|
| No copies between CPU and card inside CUDA graphs | 5.3 ms | none |
| An expert stays in VRAM once it has been read | 4.8 ms | none |
| More experts in pinned RAM | 4.2 ms | none |
| Experts in VRAM compute while the CPU looks for the others | 2.3 ms | none |

And from v1 to v2:

| Optimization in v2 | Saves per token | Quality loss |
|---|---|---|
| Experts with 2 to 4 bits instead of 4 | 8.4 ms | [see below](#what-it-costs) |
| Predictor: a second token in many passes | 2.1 ms | none, every token is checked |
| Router and experts in fused kernels | 2.0 ms | none |
| Fixed matrices as 6-bit integers | 1.6 ms | not measurable |
| Missing experts are copied while the others compute | 1.6 ms | none |
| 4-bit conversation memory, at 184,000 tokens | 13 ms (in Turbo mode) | not measurable |

Measured one by one, so they do not add up exactly. The full list with before and after starts at v0:
**[all optimizations](docs/optimizations.md)**.

<details>
<summary><b>How the engine works</b></summary>

Each of the 40 layers has 256 experts, and a token uses 8 of them. The engine uses that:

- **All experts stay in pinned RAM (13.3 GB), the most used ones in VRAM.** Which expert goes is decided by how often it was used lately.
- **Copies run while the card computes.** While one layer runs, the experts of the next one are guessed and copied ahead.
- **Integer kernels.** Pascal has no tensor cores, but it multiplies four pairs of bytes in one instruction. The fixed matrices have
  6 bits, the experts 2 to 4, and the weights are unpacked in registers inside the kernel.
- **A predictor.** The model's own draft layer guesses the next token. Both are checked in one pass, so the text stays the same.
- **A 4-bit conversation memory.** 30 of the 40 layers use linear attention with a memory of fixed size. The other 10 keep keys and
  values, rotated first and then stored in 4 bits. That makes 184,320 tokens of context possible.
- **Nothing is read twice.** The state of every conversation is kept at each message, in RAM and on disk.

</details>

## What makes it useful

Speed alone does not make a good coding agent, and a 35B model needs more guidance than a large one. The server and the prompts take care of that:

- **It takes your request apart first.** If the result is really open, it asks instead of building the wrong thing for two hours.
- **A second agent checks finished work.** The server asks you in the chat whether to test what was built. The tester opens it in a real browser, clicks and
  measures. In our trial it found a button that we had broken on purpose and a real mistake as well. Both were repaired.
- **You can read along.** The dashboard shows live what it thinks and writes, so you notice early when it misunderstands you.
- **It does not get stuck.** Endless thoughts and answers that repeat themselves are ended.
- **It remembers.** Every conversation goes on where it was, also after a restart.

## What it costs

**Quality.** v2 rounds three things more coarsely than v1: the experts (2 to 4 bits), the fixed matrices (6 bits) and the conversation memory (4 bits). Only the
experts cause a loss that we can measure. Perplexity shows how much that hurts: it measures how well the
model predicts the next word, and lower is better.

| | Experts | Perplexity | One pass |
|---|---|---|---|
| v1 | 4 bits | the reference | 31.6 ms |
| **v2** | 2 to 4 bits | **+2.5 %** (±0.8) | 17.6 ms |
| v2 with Turbo, off by default | 2 to 4 bits, unimportant ones skipped | **+4.7 %** (±0.9) | about 15 ms |

- Measured on 5,200 tokens of notes and code that the model has not seen. It differs from text to text: the four texts lie between −1 and +7 %.
- Texts it knows by heart, such as the Python documentation, lose more, about 20 %.
- The other optimizations of v2 have no measurable effect on quality.
- On the side: v2 solved 174 of 192 small programming tasks, the 4-bit model 176. That is chance, not proof. Perplexity is the number to rely on.

**Everything else**

| What | In practice |
|---|---|
| Memory | 13.3 GB of RAM are taken for the experts while the server runs, that is why it needs 32 GB. It also fills the VRAM, so stop it before you play a game |
| Long conversations | it slows down with the length: from 63–66 to about 45 tok/s behind 107,000 tokens |
| Two agents | about 20 % faster than one after the other with 8,000 tokens each, and each one alone gets slower. More than two do not pay off |
| Pictures | a conversation with pictures runs alone, a second agent waits meanwhile |
| Intelligence | it is still a 35B model. It misunderstands things and can be wrong with confidence, and the tester is a weak judge of whether a text makes sense |

<details>
<summary><b>Troubleshooting</b></summary>

| Symptom | Solution |
|---|---|
| The card is rejected | only the GTX 1070 class is supported. `--force` tries it anyway |
| The first start takes minutes | the kernels are compiled once and then kept |
| `cannot listen on ...` | another program uses the port. Install with `--port` |
| Slower than in the table | look at "Experts at hand" in the dashboard. Browsers and games take VRAM away from the experts |
| The agent `ornith` is missing in OpenCode | restart OpenCode. `python opencode/setup.py status` shows whether the files are there |

</details>

<details>
<summary><b>For developers</b></summary>

```bash
python ornith_serve.py --help      all options of the server
python ornith_serve.py --fake      the server without a graphics card or weights
python tests/test_serve.py         269 checks against a stand-in engine, also test_multi.py and test_av.py
python ornith_serve.py --bench     measure your own speed
```

| Path | Contents |
|---|---|
| `ornith_serve.py`, `multi.py`, `media.py`, `panel.html` | server, several conversations, audio and video, dashboard |
| `engine/` | the engine: `spec_pair.py` (predictor), `engine_q3.py` (experts), `par.py` (fused kernels), `kint.py` (integer matrices), `kv4.py` (4-bit memory), `prefill_q.py` (reading), `multi_q3.py` (several conversations) |
| `opencode/` | the two agents, the browser tool of the tester, the setup |
| `fetch_weights.py` | builds the weights |

</details>

## What did not work

A large part of the work was finding out what does **not** help. Some examples:

- **Letting the card look up all experts by itself**, with the CPU only for the missing ones: correct, but slower
- **A separate draft model** for guessing words: it takes so much VRAM from the experts that hardly anything is gained. The model's own draft layer does it better
- **4 instead of 6 bits for the fixed matrices**: faster, but 7 % more perplexity
- **Four agents instead of two**: hardly more in total, each one much slower

The whole list with numbers: **[what did not work](docs/what-did-not-work.md)**

## FAQ

**Can a GTX 1070 run a 35B model?**
Yes, if it is a mixture-of-experts model. Ornith-1.5-35B-A3B has 35 billion parameters but uses only about 3 billion for each token. The
experts wait in the RAM, and the card gets the ones it needs. A dense 35B model would be far too slow this way.

**How fast is a local LLM with 8 GB of VRAM?**
With this engine 58 to 66 tokens per second in short conversations, 49 to 55 in a coding agent and about 45 behind 107,000 tokens of
context.

**What does the hardware cost?**
A used GTX 1070 was about $90 on average in November 2026. You also need a PC with 32 GB of RAM.

**Why not llama.cpp or Ollama?**
They run on almost everything and are the better choice for other cards. This engine does one thing only: this model on this card. That
is why it is more than twice as fast here, see [Speed](#speed) and [all optimizations](docs/optimizations.md).

**Is it free and private?**
Yes. The code and the weights are under the MIT license. After the installation the model runs offline on your PC. Only the web tools of OpenCode go online, when the agent uses them.

**Does it work with Linux or an AMD card?**
No, it is made for Windows and CUDA.

## Credits

- Model: [Ornith-1.5-35B-A3B](https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B-NVFP4) by ornith-ai (MIT)
- 3-bit experts: [Ornith-1.5-35B-A3B-GSQ-RCO-GGUF](https://huggingface.co/pfeifferj/Ornith-1.5-35B-A3B-GSQ-RCO-GGUF) by pfeifferj (MIT), repacked without loss
- The agent prompt contains parts of [OpenCode](https://opencode.ai)'s own prompt (MIT)
- Ideas from llama.cpp, ExLlama, MoE-Infinity, Fiddler, ShadowKV and KIVI

This is an unofficial project, not affiliated with any of them. Questions and results from other cards are welcome in the [issues](../../issues).

## License

[MIT](LICENSE) © Hannes Kapsch
