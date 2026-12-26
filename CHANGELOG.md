# Changelog

All notable changes to `strata-tui` are documented in this file.

## [0.4.0] - 2026-12-26

### Added
- **Stdlib-only logging reverse proxy (`strata-job-proxy`)** for per-job client and query telemetry:
  - Added `src/strata_tui/proxy.py` (`python3 -m strata_tui.proxy` / `strata-tui --job-proxy`) to sit in front of `llama-server`, `gufo`, `Ollama`, `vLLM`, or `Strata` with zero third-party dependencies and full SSE/chunked streaming pass-through.
  - Exposes active and recent jobs at `GET /_strata/jobs` (alias `/v1/jobs`) and `GET /_strata/health`, with optional Bearer authentication (`--jobs-token-env` / `--jobs-token-file`).
  - Records client IP (`X-Forwarded-For` / `X-Real-Ip` / socket), Tailscale hostname resolution (`tailscale status --json` with optional `--rdns`), `Tailscale-User-Login`, `User-Agent`, model, streaming flag, HTTP status, TTFT (first byte), duration, finish reason, token counts, decode `tok/s`, and bytes in/out.
  - **Privacy-first prompt previews**: `--capture-prompts` is off by default; when enabled, captures a whitespace-collapsed truncated preview (`--max-prompt-chars`, default `240`) from OpenAI chat/multimodal messages, completion prompts, and Responses API inputs.
  - Added `systemd/strata-job-proxy.service` unit template and `tests/test_proxy.py`.
- **Job polling, config, and TUI integration**:
  - Added `JobRecord`, `StrataSnapshot.jobs`, `"jobs"` capability, and auto-detection of `/_strata/jobs` (with 60s backoff on non-proxied backends).
  - Added optional `jobs_url`, `jobs_token_env`, and `jobs_token_file` in `servers.toml` and `--server` (`jobs=`, `jobs_token=`, `jobs_token_file=`).
  - Updated **Fleet Live Activity**, the Node **Requests** table (`Client` column + proxy-backed rows), `RequestDetailModal` (full job breakdown + wrapped Query Preview), `HelpModal`, and `strata-tui --once` summary output.
- **Intel i915/Xe GPU telemetry**: added RC6 busy % and optional RAPL package power readings in `hardware.py`.

## [0.3.0] - 2026-12-17

### Added
- **Start/stop timestamps and durations in Fleet Live Activity**:
  - Active nodes now display `HH:MM:SS–running` and live elapsed duration alongside aligned server columns across streaming tails, multi-slot `llama.cpp` activity (with per-slot durations), and busy non-tail phases (such as prefilling).
  - Completed requests now show `HH:MM:SS–HH:MM:SS` start–stop windows and elapsed durations (computed via `CompletedRequest.started_at` and shared `fmt_clock` formatting).
- **View-cycling keybindings**: bound `←` / `→` arrow keys and `<` / `>` (in addition to `Tab` / `Shift+Tab`, `[` / `]`, and `/`) to cycle between Fleet and Node views.

### Changed
- **Dynamic Fleet Overview layout**: sized the **Inference Servers** pane to fit the configured server count (capped at 50% height with scrolling for large fleets) and expanded **Fleet Live Activity** to fill the remaining vertical space (showing up to 50 recent completed requests and width-aware live tails).
- **STRATA branding & documentation**: rebranded the UI and docs around the **STRATA** acronym (**S**erver **T**elemetry, **R**untime & **A**I **T**hroughput **A**nalyzer), refreshed screenshots and asciinema demo recording, and added a blog link to `README.md`.

## [0.2.0] - 2026-12-11

### Added
- **Multi-backend inference monitoring** with automatic detection (`backend = "auto"`) or explicit selection (`--backend` / `servers.toml` `backend = ...`):
  - **`llama.cpp` (`llama-server`)**: polls `/props`, `/slots`, `/v1/models`, and optional Prometheus `/metrics` (`--metrics`); displays per-slot active/idle breakdown, context utilization bars, client-side decode/prefill `tok/s` deltas, completed request tracking, prompt cache reuse %, and speculative decode stats when available.
  - **vLLM / SGLang**: polls Prometheus `/metrics` and `/v1/models` for running/waiting request counts, KV cache usage %, prefix cache hit %, and live token throughput deltas.
  - **Ollama**: polls `/api/ps`, `/api/version`, and `/api/tags` for loaded models, quantization, context length, and VRAM vs. RAM residency split.
- **Cross-platform `--gpu-agent` hardware & host telemetry**:
  - Added **Intel iGPU** (`i915` / `xe` sysfs) busy %, frequency, temperature, and `coretemp` package metrics alongside existing **AMD Strix Halo / AMDGPU** (`sysfs` + GTT/VRAM pools) and **NVIDIA** (`nvidia-smi` fallback + macOS `sysctl`/Apple Silicon memory metrics).
  - Standalone zero-dependency invocation via `python3 -m strata_tui.agent` (works with system Python only, no `textual`/`httpx` install required on monitored hosts).
- **Per-node `api_key_file` support** in `servers.toml` so secrets can live in restricted files outside config files.
- **60-second metadata caching** for static model/backend identity endpoints (`/props`, `/v1/models`, `/api/tags`, `/api/version`), reducing background polling bandwidth over metered links (automatically invalidated if a node goes offline).
- **Updated `--demo` simulation** to include a simulated `llama-box` (`llama.cpp` 4-slot) node alongside `strix-01`, `strix-02` (Strata), and `rtx-workstation`.

### Changed
- Widened polling interval range (`+` / `-`) to `0.5s` – `30.0s`.
- Renamed `--gpu-agent` unit template to use `%h/src/strata-tui` and generic `node.key` placeholders in example configs.
- Added `strata-tui --version` / `-V` and refreshed Fleet Overview, Strata Node View, and `llama.cpp` screenshots.

## [0.1.0] - 2026-12-03

### Added
- Initial release of `strata-tui` for monitoring **Strata** inference nodes over HTTP/HTTPS.
- Multi-server **Fleet Overview** (`0` / `f`) and **Single-Node Deep Dive** (`1`–`9`, `Enter`, `Tab`, `[` / `]`).
- Real-time decode/prefill throughput, seeded 60-sample sparklines, live thinking/answering tail (`t`), `dflash2` speculative decoding stats, Conversation KV cache, and MoE expert cache visibility.
- Built-in zero-network `--demo` mode and optional read-only `--gpu-agent` HTTP exporter.
