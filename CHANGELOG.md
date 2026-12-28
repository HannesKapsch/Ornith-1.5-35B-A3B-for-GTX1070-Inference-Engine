# Changelog

## 2.0.1 (2026-12-28)

Hotfix for the dashboard and the instructions. The engine is unchanged.

- The dashboard no longer shows the setting "RAM for the model". It had no effect in v2, all experts are always kept in RAM
- The install command in the instructions also works in PowerShell, with clearer steps for AI agents
- The documentation compares v0, llama.cpp, v1 and v2 with the same requests and gives exact quality numbers, also for Turbo

## 2.0.0 (2026-12-28)

Made for OpenCode, and about twice as fast.

- Experts with 2 to 4 bits instead of 4, all of them in RAM: nothing is read from the SSD while it writes
- 6-bit integer matrices, fused kernels, better guesses, copies that overlap with computing, a predictor that writes a second token
- KV cache in 4 bits, up to 184,320 tokens at useful speed
- Prompts are read more than twice as fast
- Two conversations at the same time
- OpenCode is set up by the installer: an agent `ornith` and a tester, both in files of their own
- The agent takes requests apart, asks when they are open, and finished work can be checked by a second agent
- New dashboard with live text
- Audio, video and PDF attachments, Google API format
- The installer downloads 18 instead of 22 GB and checks every layer
- **Speed:** 63–66 tokens/s in short conversations, v1 33–37 with the same requests, the first engine (v0) 16–19
- **Quality:** the 3-bit experts raise the perplexity by 2.5 % (±0.8) compared with 4 bits
- **Changed:** needs 32 GB of RAM (before 16). Turbo is off by default because it costs another 2.1 % of perplexity


## 1.0.2 (2026-11-14)

- The server now reports the correct version (/health, /status, server header, startup log). No other changes.

## 1.0.1 (2026-11-14)

- Moved to the new GitHub account name HannesKapsch: install commands and links now point to github.com/HannesKapsch. Old Kessler833 links redirect for now. No code changes.

## 1.0.0

First public release.

- Ornith-1.5-35B-A3B (NVFP4) on one GTX 1070 (8 GB), Windows, at about 25–30 tokens/s
- OpenAI, Anthropic and Ollama compatible APIs with streaming, tool calls, thinking, image input and JSON mode
- Prefix cache: exact checkpoints, RAM parking, compressed disk snapshots
- Quality modes: exact, fast and turbo
- Settings panel in the browser
- Installer with its own Python, resumable download, progress output, status and uninstaller
- `--bench` for comparable speed numbers and `--fake` for development without a GPU
