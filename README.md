# strata-tui

Real-time terminal dashboard for monitoring one or many **Strata** inference servers (locally or remotely), with native **AMD Strix Halo / AMDGPU** unified GTT memory & SCLK telemetry via local sysfs or an optional tiny read-only `--gpu-agent`.

## Features

- **Multi-Server Fleet Overview (`0` / `f`)**: Poll multiple Strata servers concurrently, view aggregate fleet tok/s, queue depth, GPU power/thermals, memory, draft acceptance, and live tails across all nodes, and drill into any node with `Enter` or `1`–`9`.
- **Single-Node Deep Dive**: Live state/phase (`THINKING` / `ANSWERING` / `PREFILLING` / `IDLE`), decode & prefill tok/s, prompt KV reuse, thinking budget bar, toggleable output tail, seeded sparklines, `dflash2` speculation, Conversation KV Cache, Expert Cache, and interactive Requests table + detail modal.
- **Remote-First + Optional `--gpu-agent`**: Works 100% remotely against Strata's built-in HTTP API (`/metrics`, `/status`, `/v1/status`, `/v1/telemetry`). On remote AMD Strix Halo / AMDGPU boxes where you also want unified GTT pool & SCLK, run the built-in ~0-dep read-only `strata-tui --gpu-agent`.

## Usage

```bash
# Single local server (auto-reads local AMDGPU sysfs)
strata-tui

# Single remote server (pure Strata API)
strata-tui --url http://100.64.0.10:8081

# Single remote server + remote gpu-agent
strata-tui --url http://100.64.0.10:8081 --gpu-agent-url http://100.64.0.10:8089

# Multi-server fleet via CLI flags
strata-tui \
  -s alpaca=http://100.64.0.10:8081,gpu=http://100.64.0.10:8089 \
  -s box2=http://100.64.0.11:8081

# Multi-server fleet via config file (auto-loaded from ~/.config/strata-tui/servers.toml)
strata-tui --config ./servers.example.toml

# One-shot summary (single panel or multi-server fleet table)
strata-tui --once

# Run the optional tiny read-only GPU/GTT sysfs agent on a Strata host
strata-tui --gpu-agent --host 0.0.0.0 --port 8089
# Optional Bearer auth:
# STRATA_GPU_TOKEN=secret strata-tui --gpu-agent --agent-token-env STRATA_GPU_TOKEN
```

## Keybindings

| Key | Action |
| --- | --- |
| `0` / `f` | Fleet Overview (multi-server mode) |
| `1` – `9` | Jump directly to server #1 – #9 |
| `[` / `]` | Cycle previous / next view |
| `Enter` | Drill into server (Fleet) or inspect request detail (Node) |
| `q` / `Ctrl+C` | Quit |
| `Space` | Pause / resume polling |
| `r` | Force immediate refresh |
| `t` | Toggle Live Output Tail panel |
| `e` | Open Telemetry Activity Events modal |
| `+` / `-` | Adjust polling speed (`0.5s` – `5.0s`) |
| `?` | Show help modal |
