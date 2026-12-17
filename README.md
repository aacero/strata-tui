<div align="center">
  <a href="https://aacero.github.io/blog/">
    <img src="docs/media/la-owl.png" alt="The Lapsed Academic's Workbench" width="200">
  </a>

  <h1>strata-tui</h1>

  <p><strong>S</strong>erver <strong>T</strong>elemetry, <strong>R</strong>untime &amp; <strong>A</strong>I <strong>T</strong>hroughput <strong>A</strong>nalyzer</p>

  <p>
    <a href="https://github.com/aacero/strata-tui/actions/workflows/ci.yml"><img src="https://github.com/aacero/strata-tui/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
    <a href="https://www.python.org/"><img src="https://img.shields.io/badge/python-3.11+-3776AB?logo=python&logoColor=white" alt="Python 3.11+"></a>
    <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-3fb950" alt="License: MIT"></a>
    <a href="https://asciinema.org/a/xO8bX8Hr1ukryeEV"><img src="https://img.shields.io/badge/asciinema-demo-39c5cf?logo=asciinema&logoColor=white" alt="asciinema demo"></a>
    <a href="https://aacero.github.io/blog/"><img src="https://img.shields.io/badge/Blog-The%20Lapsed%20Academic's%20Workbench-58a6ff" alt="Blog"></a>
  </p>
</div>

Real-time terminal dashboard for monitoring one or many inference servers over HTTP — supporting [**Strata**](https://github.com/Niko1221/Strata), **`llama-server` (`llama.cpp`)**, **`vLLM` / `SGLang`**, and **`Ollama`** with automatic backend detection, a multi-server **Fleet Overview**, engine-aware internals (live thinking/answering tail, active `/slots`, KV/prompt cache reuse, `dflash2`/speculative decoding, seeded sparklines), and cross-platform **AMD Strix Halo / AMDGPU** GTT, **NVIDIA**, and host CPU/RAM/disk telemetry.

### Live Demo
Try the interactive TUI right now with zero inference servers required (`--demo` simulates a 4-node Strix Halo Strata + `llama.cpp` + RTX 4090 fleet):
```bash
uvx --from git+https://github.com/aacero/strata-tui.git strata-tui --demo
```

[![strata-tui animated demo](docs/media/demo.gif)](https://asciinema.org/a/xO8bX8Hr1ukryeEV)

*Click the GIF or [watch the interactive terminal recording on asciinema](https://asciinema.org/a/xO8bX8Hr1ukryeEV).*

<details>
<summary><b>High-resolution static screenshots (Fleet Overview, Strata Node View &amp; llama.cpp View)</b></summary>

#### Fleet Overview (`0` / `f`)
![strata-tui Fleet Overview](docs/media/fleet-view.png)

#### Single-Node Deep Dive — Strata (`1`–`9` or `Enter`)
![strata-tui Node View](docs/media/node-view.png)

#### Single-Node Deep Dive — `llama.cpp` (`llama-server`)
![strata-tui llama.cpp View](docs/media/llamacpp-view.png)

</details>

---

## Supported Backends

`strata-tui` auto-detects each server's backend by default (`backend = "auto"`), or you can pin it explicitly (`strata`, `llamacpp`, `vllm`, `ollama`) via `--backend` or `servers.toml`:

| Backend | Endpoints Used | Capabilities |
| --- | --- | --- |
| **Strata** | `/metrics`, `/status`, `/v1/status`, `/v1/telemetry` | Live thinking/answering tail, `dflash2` acceptance, Conv KV cache, MoE expert cache, 60-sample seeded sparklines, host hardware |
| **`llama.cpp` (`llama-server`)** | `/props`, `/slots`, `/v1/models`, optional `/metrics` (`--metrics`) | Live `/slots` status & context %, client-side `tok/s` deltas & completed request tracking, prompt cache reuse, Prometheus counters & spec decode (when `--metrics` is enabled) |
| **vLLM / SGLang** | `/metrics` (Prometheus), `/v1/models` | Running/waiting request counts, KV cache usage %, prefix cache hit %, live prefill/decode `tok/s` deltas |
| **Ollama** | `/api/ps`, `/api/version`, `/api/tags` | Loaded models, quantization/context, VRAM vs. RAM residency split |

---

## Why `strata-tui`?

`strata-tui` gives operators a dense, `btop`-style single-screen view and multi-box homelab visibility across heterogeneous inference engines (for example, adding fleet aggregation, host/GPU telemetry, and `btop`-style sparklines beyond built-in single-node tools like `strata monitor`):

| Capability | Built-in Engine Tools (e.g. `strata monitor`) | `strata-tui` |
| --- | --- | --- |
| Multi-server Fleet Overview + concurrent polling | Single server at a time | **Yes** (`0` Fleet + `1`–`9` drilldown across mixed engines) |
| Heterogeneous backends (`Strata`, `llama.cpp`, `vLLM`, `Ollama`) | Single engine only | **Yes** (auto-detected per server) |
| Remote `http://` over Tailscale / private LAN | Often requires verified HTTPS | **Yes** (`http://` or `https://` + optional Bearer key) |
| Single-screen layout with sparklines | Split across tabs / raw metrics | **Yes** (live history + seeded from `/metrics` where available) |
| Live thinking/answering tail & slot table | Engine-specific | **Yes** (live tail for Strata, active `/slots` table for `llama.cpp`) |
| `dflash2` draft acceptance & KV/prompt cache reuse | Partial | **Yes** (live & session totals, reuse %, parks/evictions) |
| AMD Strix Halo real GTT pool & SCLK | Shows 512 MiB–1 GiB UMA carveout | **Yes** (local sysfs or optional zero-dep `--gpu-agent`) |
| Discrete GPU VRAM (NVIDIA / AMD) & Intel iGPU | Engine-dependent | **Yes** (engine `/metrics`, `nvidia-smi`, or sysfs via `--gpu-agent`) |

---

## Install

### One-command install (recommended)
```bash
# With uv (https://docs.astral.sh/uv/)
uv tool install git+https://github.com/aacero/strata-tui.git

# Or with pipx
pipx install git+https://github.com/aacero/strata-tui.git
```

### From source
```bash
git clone https://github.com/aacero/strata-tui.git
cd strata-tui
uv sync
uv run strata-tui
```

---

## Usage

### Single server
```bash
# Local server on http://127.0.0.1:8081 (auto-detects Strata / llama-server / vLLM / Ollama + local GPU/host telemetry)
strata-tui

# Pin backend explicitly if desired
strata-tui --url http://127.0.0.1:8081 --backend llamacpp

# Remote server (pure HTTP API — works with NVIDIA, AMD, Apple Silicon)
strata-tui --url http://100.64.0.10:8081

# Remote AMD Strix Halo / Linux server with optional --gpu-agent for GTT + SCLK + host RAM/CPU/disk
strata-tui --url http://100.64.0.10:8081 --gpu-agent-url http://100.64.0.10:8089
```

### Multi-server fleet
Pass repeated `-s` / `--server` flags:
```bash
strata-tui \
  -s strix-01=http://100.64.0.10:8081,gpu=http://100.64.0.10:8089 \
  -s llama-box=http://100.64.0.11:8081,backend=llamacpp,gpu=http://100.64.0.11:8089 \
  -s rtx-box=http://100.64.0.12:8081
```

Or save your fleet in `~/.config/strata-tui/servers.toml` (auto-loaded whenever you run `strata-tui` with no `--server`/`--url` flags; see [`servers.example.toml`](servers.example.toml)):
```toml
interval = 1.0

[[servers]]
name = "strix-01"
url = "http://100.64.0.10:8081"
# backend = "auto"                          # auto | strata | llamacpp | vllm | ollama
gpu_agent = "http://100.64.0.10:8089"       # optional: remote GPU/GTT + host CPU/RAM/disk
# api_key_env = "INFERENCE_API_KEY"         # optional: Bearer token env var
# api_key_file = "~/.config/strata-tui/node.key"  # or read token from file

[[servers]]
name = "rtx-box"
url = "http://100.64.0.12:8081"             # discrete GPU: VRAM read directly from engine /metrics or nvidia-smi
```
*(Static model/backend metadata such as `/props`, `/v1/models`, and `/api/tags` is cached for 60s to minimize polling traffic on metered links and automatically refreshed when a server reconnects.)*

### Demo mode (no inference server needed)
Explore the full interactive Fleet & Node views with simulated data — also safe for recording screencasts or `asciinema` demos without exposing real hostnames or IPs:
```bash
strata-tui --demo
strata-tui --demo --once
```

### One-shot CLI snapshot (`--once`)
Great for quick SSH checks or shell scripts — prints a single-node panel or multi-node Fleet table and exits:
```bash
strata-tui --once
```

---

## Optional Remote `--gpu-agent` (AMD Strix Halo / Intel iGPU / NVIDIA / macOS / Host Telemetry)

On unified-memory AMD APUs (like Ryzen AI MAX+ 395 / Radeon 8060S), Linux exposes the real unified GPU pool via `/sys/class/drm/card*/device/mem_info_gtt_*` and GPU clock via `hwmon/freq1_input`. When monitoring non-Strata engines (like `llama-server`, `vLLM`, or `Ollama`), engines don't report host CPU/RAM/disk or GPU stats themselves.

`strata-tui` includes a tiny, stdlib-only, read-only HTTP exporter (`GET /health`, `GET /gpu`, `GET /host`) that supports **AMD Strix Halo / AMDGPU** sysfs, **Intel iGPU** (`i915` / `xe` sysfs + `coretemp`), **NVIDIA** (`nvidia-smi`), and **macOS / Apple Silicon** together with CPU, RAM, and disk I/O:

```bash
# Run in foreground via CLI
strata-tui --gpu-agent --host 0.0.0.0 --port 8089

# Or run directly with system Python (zero third-party deps required on headless servers)
PYTHONPATH=src python3 -m strata_tui.agent --host 0.0.0.0 --port 8089

# Optional Bearer token authentication
STRATA_GPU_TOKEN=your-secret strata-tui --gpu-agent --agent-token-env STRATA_GPU_TOKEN
```

### Systemd user service
A ready-to-use unit is included at [`systemd/strata-gpu-agent.service`](systemd/strata-gpu-agent.service):
```bash
mkdir -p ~/.config/systemd/user
cp systemd/strata-gpu-agent.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now strata-gpu-agent.service
```

*(Discrete NVIDIA/AMD GPUs and Apple Silicon do **not** need `--gpu-agent` when the engine exposes GPU metrics — `strata-tui` automatically renders a VRAM bar whenever `gpu_mem_total > 2 GiB`.)*

---

## Keybindings

| Key | Action |
| --- | --- |
| `0` / `f` | Fleet Overview (multi-server mode) |
| `1` – `9` | Switch directly to server #1 – #9 |
| `←` / `→`, `<` / `>`, `Tab` / `Shift+Tab` | Cycle previous / next view (also `[` / `]` or `/`) |
| `Enter` | Drill into server (Fleet) or inspect request detail modal (Node) |
| `t` | Toggle Live Output / Thinking Tail panel |
| `e` | Open `/v1/telemetry` Activity Events modal |
| `Space` | Pause / resume polling |
| `r` | Force immediate refresh |
| `+` / `-` | Faster / slower polling interval (`0.5s` – `30s`) |
| `?` | Help modal |
| `q` / `Ctrl+C` | Quit |

---

## What's in a Name?

`strata-tui` started out as a `btop`-style alternative to the built-in monitor for the [Strata](https://github.com/Niko1221/Strata) inference engine. As the tool grew to auto-detect `llama.cpp`, `vLLM`/`SGLang`, and `Ollama`, aggregate multi-node fleets, and collect host/GPU telemetry across AMD Strix Halo, NVIDIA, Intel, and Apple Silicon, the original name no longer reflected everything it monitored. Rather than break existing installs, CLI habits, and repo links with a rename, we kept `strata-tui` and gave **STRATA** a fitting backronym: **S**erver **T**elemetry, **R**untime & **A**I **T**hroughput **A**nalyzer.

---

## Development

```bash
uv sync --extra dev
uv run ruff check src tests
uv run pytest -v
```

## License

[MIT](LICENSE) — built at [The Lapsed Academic's Workbench](https://aacero.github.io/blog/).
