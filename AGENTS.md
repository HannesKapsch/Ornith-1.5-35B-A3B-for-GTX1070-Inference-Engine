# AGENTS.md: instructions for AI agents

This repository runs the 35B model **Ornith-1.5-35B-A3B** on **one NVIDIA GTX 1070 (8 GB)** under **Windows** and sets it up as an agent in
**OpenCode**. Follow these steps exactly.

## 1. Check the machine first

Stop with a clear message to the user if one of these fails.

| Check | Command | Pass |
|---|---|---|
| GPU | `nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv` | compute capability 6.1 and at least 8 GB. `--force` only if the user insists |
| RAM | `systeminfo` | 32 GB. With 16 GB use version 1.0.2 |
| Disk | | 27 GB free in the target folder, best on an internal SSD |
| OpenCode | `opencode --version` | 2.x. If it is missing, ask the user to install it from https://opencode.ai |

## 2. Install

```bash
git clone https://github.com/HannesKapsch/Ornith-1.5-35B-A3B-for-GTX1070-Inference-Engine.git
cd Ornith-1.5-35B-A3B-for-GTX1070-Inference-Engine
install.bat --dir C:\ornith
```

- It downloads about 18 GB. If it stops, run the same command again, it resumes.
- Errors start with `ERROR:` and say what to do. Never delete files of the user to make room, ask.
- `TO DO:` lines at the end are for the user: pass them on word for word.
- Success: the last line starts with `Done.`
- Options: `--port N`, `--python <python.exe>`, `--no-opencode`, `--no-icons`, `--no-test`.

## 3. Start and verify

```bash
powershell -ExecutionPolicy Bypass -File scripts\start.ps1
curl http://127.0.0.1:8000/health
```

`/health` answers 503 while the model loads (about 25 seconds, the very first time a few minutes) and 200 when it is ready. The dashboard is
at `http://127.0.0.1:8000/`. In OpenCode the user picks the agent `ornith`.

## 4. Stop and uninstall

```bash
powershell -ExecutionPolicy Bypass -File scripts\stop.ps1
install.bat uninstall
```

The uninstaller lists everything and asks first.

## Do not

- Do not open the port to the network without `--api-key`.
- Do not start a second server: one needs 7 GB of VRAM and 14 GB of RAM.
- Do not change files under `engine/` to "fix" the speed without measuring before and after.
- Do not commit `install.json`, `state/` or `.tools/`. They belong to this machine, and `state/` contains conversations.
