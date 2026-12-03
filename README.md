# strata-tui

[![CI](https://github.com/aacero/strata-tui/actions/workflows/ci.yml/badge.svg)](https://github.com/aacero/strata-tui/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-3fb950)](LICENSE)
[![asciinema demo](https://img.shields.io/badge/asciinema-demo-39c5cf?logo=asciinema&logoColor=white)](https://asciinema.org/a/LCBZaOAGYrsFHmcG)

Real-time terminal dashboard for monitoring one or many [**Strata**](https://github.com/Niko1221/Strata) inference servers over HTTP — with a multi-server **Fleet Overview**, single-screen Strata internals (`dflash2` speculation, Conversation KV cache, MoE expert cache, live thinking/answering tail, seeded sparklines), and native **AMD Strix Halo / AMDGPU** unified GTT pool & clock telemetry.

### Live Demo
Try the interactive TUI right now with zero Strata servers required (`--demo` simulates a 3-node Strix Halo + RTX 4090 fleet):
```bash
uvx --from git+https://github.com/aacero/strata-tui.git strata-tui --demo
```

[![strata-tui animated demo](docs/media/demo.gif)](https://asciinema.org/a/LCBZaOAGYrsFHmcG)

*Click the GIF or [watch the interactive terminal recording on asciinema](https://asciinema.org/a/LCBZaOAGYrsFHmcG).*

<details>
<summary><b>High-resolution static screenshots (Fleet Overview & Node View)</b></summary>

#### Fleet Overview (`0` / `f`)
![strata-tui Fleet Overview](docs/media/fleet-view.png)

#### Single-Node Deep Dive (`1`–`9` or `Enter`)
![strata-tui Node View](docs/media/node-view.png)

</details>

---

## Why `strata-tui` vs. Built-in `strata monitor`?

Strata ships a great built-in single-node monitor (`strata monitor`). `strata-tui` is designed for operators who want a dense, `btop`-style single-screen view and multi-box homelab visibility:

| Capability | Built-in `strata monitor` | `strata-tui` |
| --- | --- | --- |
| Multi-server Fleet Overview + concurrent polling | Single server at a time | **Yes** (`0` Fleet + `1`–`9` drilldown) |
| Remote `http://` over Tailscale / private LAN | Requires verified HTTPS | **Yes** (`http://` or `https://` + optional Bearer key) |
| Single-screen layout with sparklines | Split across 6 tabs | **Yes** (seeded from Strata's 60-sample `/metrics` history) |
| Live thinking/answering tail & thinking budget bar | — | **Yes** (toggleable with `t`) |
| `dflash2` draft acceptance & Conv KV cache churn | Partial | **Yes** (live & session totals, reuse %, parks/evictions) |
| AMD Strix Halo real GTT pool & SCLK | Shows 512 MiB–1 GiB UMA carveout | **Yes** (local sysfs or optional zero-dep `--gpu-agent`) |
| Discrete GPU VRAM (NVIDIA / AMD) | Yes | **Yes** (auto-detected from Strata `/metrics`, no agent needed) |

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
# Local Strata server on http://127.0.0.1:8081 (auto-reads local AMDGPU sysfs if present)
strata-tui

# Remote Strata server (pure Strata HTTP API — works with NVIDIA, AMD, Apple Silicon)
strata-tui --url http://100.64.0.10:8081

# Remote AMD Strix Halo server with optional --gpu-agent for GTT + SCLK
strata-tui --url http://100.64.0.10:8081 --gpu-agent-url http://100.64.0.10:8089
```

### Multi-server fleet
Pass repeated `-s` / `--server` flags:
```bash
strata-tui \
  -s strix-01=http://100.64.0.10:8081,gpu=http://100.64.0.10:8089 \
  -s strix-02=http://100.64.0.11:8081,gpu=http://100.64.0.11:8089 \
  -s rtx-box=http://100.64.0.12:8081
```

Or save your fleet in `~/.config/strata-tui/servers.toml` (auto-loaded whenever you run `strata-tui` with no `--server`/`--url` flags; see [`servers.example.toml`](servers.example.toml)):
```toml
interval = 1.0

[[servers]]
name = "strix-01"
url = "http://100.64.0.10:8081"
gpu_agent = "http://100.64.0.10:8089"  # optional: remote Strix Halo GTT + SCLK
# api_key_env = "STRATA_API_KEY"       # optional: Bearer token env var

[[servers]]
name = "rtx-box"
url = "http://100.64.0.12:8081"        # discrete GPU: VRAM read directly from Strata /metrics
```

### Demo mode (no Strata server needed)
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

## Optional Remote `--gpu-agent` (AMD Strix Halo / AMDGPU)

On unified-memory AMD APUs (like Ryzen AI MAX+ 395 / Radeon 8060S), Linux exposes the real unified GPU pool via `/sys/class/drm/card*/device/mem_info_gtt_*` and GPU clock via `hwmon/freq1_input`, whereas Strata's `/metrics` reports only the small UMA carveout (`512 MiB`–`1 GiB`) plus `vram_free_mib`.

`strata-tui` includes a tiny, stdlib-only, read-only HTTP exporter (`GET /health`, `GET /gpu`):

```bash
# Run in foreground
strata-tui --gpu-agent --host 0.0.0.0 --port 8089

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

*(Discrete NVIDIA/AMD GPUs and Apple Silicon do **not** need `--gpu-agent` — `strata-tui` automatically renders a VRAM bar from Strata's `/metrics` when `gpu_mem_total > 2 GiB`.)*

---

## Keybindings

| Key | Action |
| --- | --- |
| `0` / `f` | Fleet Overview (multi-server mode) |
| `1` – `9` | Switch directly to server #1 – #9 |
| `Tab` / `Shift+Tab` | Cycle next / previous view (also `[` / `]` or `/`) |
| `Enter` | Drill into server (Fleet) or inspect request detail modal (Node) |
| `t` | Toggle Live Output / Thinking Tail panel |
| `e` | Open `/v1/telemetry` Activity Events modal |
| `Space` | Pause / resume polling |
| `r` | Force immediate refresh |
| `+` / `-` | Faster / slower polling interval (`0.5s` – `5.0s`) |
| `?` | Help modal |
| `q` / `Ctrl+C` | Quit |

---

## Development

```bash
uv sync --extra dev
uv run ruff check src tests
uv run pytest -v
```

## License

[MIT](LICENSE)
