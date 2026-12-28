<div align="center">

# Run a 35B LLM locally on a GTX 1070 (8 GB VRAM)

**Ornith-1.5-35B as your own coding agent, on a graphics card from 2016 that costs about $90 used.**

58–68 tokens per second · 184,000 tokens of context · works in OpenCode · the model runs offline

[Install](#install) · [Speed](#speed) · [What makes it fast](#what-makes-it-fast) · [What it costs](#what-it-costs) · [FAQ](#faq) · [All optimizations](docs/optimizations.md) · [What did not work](docs/what-did-not-work.md)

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

| | v1 | v2 |
|---|---|---|
| Short conversation | 25–30 tokens/s | **58–68 tokens/s** |
| In OpenCode, about 9,000 tokens of context | | **49–55 tokens/s** |
| Behind 52,000 tokens | | 51 tokens/s |
| Behind 100,000 to 160,000 tokens | | 32–36 tokens/s |
| Two agents at once, together | one after the other | 49–72 tokens/s |
| Reading a document with 52,000 tokens | | 86 seconds |

Measured on a GTX 1070 at PCIe 3.0 x16 with a Ryzen 7 5700X and 32 GB of RAM, without quality tricks such as skipping experts.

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

![Flamegraph: time per token of a 35B LLM on a GTX 1070, 37.1 ms in v1, 24.1 ms with 3-bit experts, 17.4 ms in v2](docs/flamegraph.svg)

| Optimization | Saves per token | Quality |
|---|---|---|
| Experts with 2 to 4 bits instead of 4 | 6.6 ms | [see below](#what-it-costs) |
| Predictor: a second token in many passes | 2.1 ms | none, every token is checked |
| Router and experts in fused kernels | 2.0 ms | none |
| Fixed matrices as 6-bit integers | 1.6 ms | not measurable |
| Missing experts are copied while the others compute | 1.6 ms | none |
| 4-bit conversation memory, at 184,000 tokens | 13 ms (in Turbo mode) | not measurable |

Measured one by one, so they do not add up exactly. The full list with before and after goes back to the first version with 17 tokens
per second: **[all optimizations](docs/optimizations.md)**. Just as instructive: **[what did not work](docs/what-did-not-work.md)**.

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

A 35B model needs more guidance than a large one. The server and the prompts take care of that:

- **It takes your request apart first.** If the result is really open, it asks instead of building the wrong thing.
- **A second agent checks finished work.** When something was built, the server asks you in the chat whether to test it. The tester opens the result
  in a real browser, clicks and measures. In our trial it found a button that we had broken on purpose, and a real mistake as
  well. Both were repaired.
- **You can read along.** The dashboard shows live what it thinks and writes, so you notice early when it misunderstands you.
- **It does not get stuck.** Endless thoughts and answers that repeat themselves are ended.
- **It remembers.** Every conversation goes on where it was, also after a restart. Nothing is read twice.

## What it costs

Smaller experts mean rounding errors. The reference is the same model with 4-bit experts:

| | Perplexity | Time per pass |
|---|---|---|
| v2 | **+2.5 %** (±0.8) | 18.4 ms |
| v2 with Turbo (off by default) | **+4.7 %** (±0.9) | 15.4 ms |

Measured on 5,200 tokens of text and code the model has not seen. Texts it knows by heart, such as the Python documentation, lose more, about 20 %.
Everything else in v2 has no measurable effect on quality.

<sub>On the side, we also ran 24 small programming tasks 8 times each: v2 solved 174 of 192, the 4-bit model 176 of 192. Please do not read much
into this. The tasks are few and easy, and a difference of a few tasks is chance. The perplexity is the number to rely on.</sub>

Other limits:

- **Long conversations** run at about half the speed.
- **Pictures:** a conversation with pictures runs alone, a second agent waits meanwhile.
- **It is still a 35B model.** It misunderstands things, it can be wrong with confidence, and the tester is a weak judge of whether a text makes sense.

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

## FAQ

**Can a GTX 1070 run a 35B model?**
Yes, if it is a mixture-of-experts model. Ornith-1.5-35B-A3B has 35 billion parameters but uses only about 3 billion for each token. The
experts wait in the RAM, and the card gets the ones it needs. A dense 35B model would be far too slow this way.

**How fast is a local LLM with 8 GB of VRAM?**
With this engine 58 to 68 tokens per second in short conversations, 49 to 55 in a coding agent and 32 to 36 behind more than 100,000
tokens of context.

**What does the hardware cost?**
A used GTX 1070 was about $90 on average in November 2026. You also need a PC with 32 GB of RAM.

**Why not llama.cpp or Ollama?**
They run on almost everything and are the better choice for other cards. This engine does one thing only: this model on this card. That
is why it can use tricks that would not pay off elsewhere, see [all optimizations](docs/optimizations.md).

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
