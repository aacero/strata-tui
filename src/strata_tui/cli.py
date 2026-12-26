"""CLI entrypoint for strata-tui and the optional read-only gpu-agent."""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from strata_tui import __version__
from strata_tui.agent import run_gpu_agent
from strata_tui.app import StrataDashboardApp
from strata_tui.client import FleetPoller
from strata_tui.config import (
    DEFAULT_CONFIG_PATH,
    ServerConfig,
    infer_server_name,
    load_toml_config,
    normalize_backend,
    parse_server_spec,
)
from strata_tui.demo import DemoFleetPoller
from strata_tui.models import (
    APP_ACRONYM,
    StrataSnapshot,
    fmt_backend_label,
    fmt_bytes_gib,
    fmt_compact_int,
    fmt_duration,
    fmt_mib_auto,
)
from strata_tui.proxy import run_job_proxy


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="strata-tui",
        description=f"STRATA-TUI ({APP_ACRONYM}) — real-time TUI for Strata, llama.cpp, vLLM/SGLang, and Ollama.",
    )
    p.add_argument(
        "-s",
        "--server",
        action="append",
        dest="servers",
        metavar="SPEC",
        help=(
            "Target server (repeatable): '[name=]http://host:8081"
            "[,backend=auto|strata|llamacpp|vllm|ollama][,gpu=http://host:8089][,key=ENV_VAR]'"
        ),
    )
    p.add_argument(
        "--url",
        default=None,
        help="Single inference server base URL (default: http://127.0.0.1:8081)",
    )
    p.add_argument(
        "--backend",
        default="auto",
        help="Backend type for --url/default mode: auto, strata, llamacpp, vllm, ollama (default: auto)",
    )
    p.add_argument(
        "--gpu-agent-url",
        default=None,
        help="Optional remote gpu-agent URL for --url mode (e.g. http://host:8089)",
    )
    p.add_argument(
        "-c",
        "--config",
        type=Path,
        default=None,
        help=f"Path to TOML server list (auto-loaded from {DEFAULT_CONFIG_PATH} if present)",
    )
    p.add_argument(
        "--interval",
        type=float,
        default=None,
        help="Polling interval in seconds (default: 1.0 or config value)",
    )
    p.add_argument(
        "--no-sysfs",
        action="store_true",
        help="Disable local Linux DRM/hwmon sysfs reading",
    )
    p.add_argument(
        "--once",
        action="store_true",
        help="Print a single Rich summary snapshot (or fleet table) and exit",
    )
    p.add_argument(
        "--demo",
        action="store_true",
        help="Run with simulated 4-node fleet data (no inference server required; safe for recordings)",
    )

    agent_grp = p.add_argument_group("gpu-agent mode (tiny read-only remote sysfs exporter)")
    agent_grp.add_argument(
        "--gpu-agent",
        action="store_true",
        help="Run the read-only HTTP GPU/GTT sysfs agent instead of the TUI",
    )
    agent_grp.add_argument(
        "--agent-host",
        default="0.0.0.0",
        help="Bind address for --gpu-agent (default: 0.0.0.0)",
    )
    agent_grp.add_argument(
        "--agent-port",
        type=int,
        default=8089,
        help="Bind port for --gpu-agent (default: 8089)",
    )
    agent_grp.add_argument(
        "--agent-token-env",
        default=None,
        help="Optional env var holding Bearer token required by --gpu-agent",
    )

    proxy_grp = p.add_argument_group("job-proxy mode (logging reverse proxy for per-job metadata)")
    proxy_grp.add_argument(
        "--job-proxy",
        action="store_true",
        help="Run the transparent streaming logging proxy exposing /_strata/jobs",
    )
    proxy_grp.add_argument(
        "--proxy-listen",
        default="127.0.0.1:18081",
        help="Listen HOST:PORT for --job-proxy (default: 127.0.0.1:18081)",
    )
    proxy_grp.add_argument(
        "--proxy-upstream",
        default="http://127.0.0.1:8081",
        help="Upstream inference server URL for --job-proxy (default: http://127.0.0.1:8081)",
    )
    proxy_grp.add_argument(
        "--capture-prompts",
        action="store_true",
        help="Capture truncated prompt/query previews in --job-proxy (default: off)",
    )
    proxy_grp.add_argument(
        "--max-prompt-chars",
        type=int,
        default=240,
        help="Max characters stored per prompt preview in --job-proxy (default: 240)",
    )
    proxy_grp.add_argument(
        "--jobs-token-env",
        default=None,
        help="Optional env var holding Bearer token for /_strata/jobs",
    )
    proxy_grp.add_argument(
        "--jobs-token-file",
        default=None,
        help="Optional file holding Bearer token for /_strata/jobs",
    )
    proxy_grp.add_argument(
        "--no-tailscale-names",
        action="store_true",
        help="Disable IP->hostname lookup via `tailscale status --json` in --job-proxy",
    )
    proxy_grp.add_argument(
        "--proxy-rdns",
        action="store_true",
        help="Enable reverse DNS fallback for client hostnames in --job-proxy",
    )

    p.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    return p


def _resolve_targets(args: argparse.Namespace) -> tuple[list[ServerConfig], float]:
    interval = 1.0
    servers: list[ServerConfig] = []
    cli_backend = normalize_backend(args.backend)

    if args.servers:
        for spec in args.servers:
            servers.append(parse_server_spec(spec, disable_sysfs=args.no_sysfs))
    elif args.url:
        servers.append(
            ServerConfig(
                name=infer_server_name(args.url),
                url=args.url.rstrip("/"),
                backend=cli_backend,
                gpu_agent=args.gpu_agent_url.rstrip("/") if args.gpu_agent_url else None,
                enable_sysfs=False if args.no_sysfs else None,
            )
        )
    elif args.config:
        cfg = load_toml_config(args.config, disable_sysfs=args.no_sysfs)
        servers = cfg.servers
        interval = cfg.interval
    elif DEFAULT_CONFIG_PATH.is_file():
        cfg = load_toml_config(DEFAULT_CONFIG_PATH, disable_sysfs=args.no_sysfs)
        servers = cfg.servers
        interval = cfg.interval
    else:
        default_url = "http://127.0.0.1:8081"
        servers.append(
            ServerConfig(
                name=infer_server_name(default_url),
                url=default_url,
                backend=cli_backend,
                gpu_agent=args.gpu_agent_url.rstrip("/") if args.gpu_agent_url else None,
                enable_sysfs=False if args.no_sysfs else None,
            )
        )

    if args.interval is not None:
        interval = args.interval
    interval = max(0.25, min(30.0, interval))
    return servers, interval


def _print_single_once(snap: StrataSnapshot) -> int:
    console = Console()
    if not snap.connected:
        console.print(f"[bold red]OFFLINE[/] {snap.server_name} ({snap.url}): {snap.error}")
        return 1

    model = snap.engine.get("model") or snap.v1_status.get("model") or "—"
    ver = snap.engine.get("version") or snap.v1_status.get("engine") or "—"
    uptime_val = snap.v1_status.get("uptime_s")
    uptime_part = f", up {fmt_duration(uptime_val)}" if uptime_val is not None else ""

    live = snap.live
    state = str(live.get("state") or "idle").upper()
    phase = str(live.get("phase") or snap.status.get("phase") or "")
    tok_s = live.get("tok_s") or 0.0
    tok_s_mean = live.get("tok_s_mean") or 0.0
    queued = int(live.get("queued") or 0)

    tbl = Table(show_header=False, box=None, pad_edge=False)
    tbl.add_column("k", style="dim", width=18)
    tbl.add_column("v")

    tbl.add_row("Backend", f"[cyan]{snap.backend}[/]")
    tbl.add_row("Model", f"[bold]{model}[/] ({ver}{uptime_part})")
    tbl.add_row(
        "Live",
        f"[bold green]{state}[/]"
        + (f" ({phase})" if phase else "")
        + f" · {float(tok_s):.1f} tok/s (mean {float(tok_s_mean):.1f}) · {queued} queued",
    )

    sysfs = snap.sysfs_gpu
    hw = snap.hardware
    if sysfs and sysfs.gtt_used_bytes is not None and sysfs.gtt_total_bytes:
        pct = (sysfs.gtt_used_bytes / sysfs.gtt_total_bytes) * 100.0
        gtt_str = f"{fmt_bytes_gib(sysfs.gtt_used_bytes)} / {fmt_bytes_gib(sysfs.gtt_total_bytes)} ({pct:.1f}%)"
        extras = []
        if sysfs.gpu_busy_pct is not None:
            extras.append(f"{sysfs.gpu_busy_pct:.0f}% util")
        if sysfs.temp_c is not None:
            extras.append(f"{sysfs.temp_c:.1f}°C")
        if sysfs.power_w is not None:
            extras.append(f"{sysfs.power_w:.1f}W")
        if sysfs.sclk_mhz is not None:
            extras.append(f"{sysfs.sclk_mhz:.0f}MHz")
        extras.append(f"via {snap.gpu_source}")
        tbl.add_row("GPU / GTT", gtt_str + " · " + " · ".join(extras))
    elif (
        hw.get("gpu_mem_used") is not None
        and hw.get("gpu_mem_total") is not None
        and float(hw["gpu_mem_total"]) > 2 * (1024**3)
    ):
        pct = (float(hw["gpu_mem_used"]) / float(hw["gpu_mem_total"])) * 100.0
        vram_str = f"{fmt_bytes_gib(hw['gpu_mem_used'])} / {fmt_bytes_gib(hw['gpu_mem_total'])} ({pct:.1f}%)"
        extras = []
        if hw.get("gpu_util") is not None:
            extras.append(f"{float(hw['gpu_util']):.0f}% util")
        if hw.get("gpu_temp") is not None:
            extras.append(f"{float(hw['gpu_temp']):.1f}°C")
        if hw.get("gpu_power") is not None:
            extras.append(f"{float(hw['gpu_power']):.1f}W")
        tbl.add_row("GPU / VRAM", vram_str + (" · " + " · ".join(extras) if extras else ""))
    elif snap.engine.get("vram_free_mib") is not None:
        tbl.add_row(
            "GPU Mem Free",
            f"{fmt_mib_auto(snap.engine.get('vram_free_mib'))} (via {fmt_backend_label(snap.backend)} api)",
        )
    if hw.get("ram_used") and hw.get("ram_total"):
        rpct = (float(hw["ram_used"]) / float(hw["ram_total"])) * 100.0
        cpu_str = f" · CPU {float(hw['cpu']):.1f}%" if hw.get("cpu") is not None else ""
        tbl.add_row(
            "System RAM / CPU",
            f"{fmt_bytes_gib(hw['ram_used'])} / {fmt_bytes_gib(hw['ram_total'])} ({rpct:.1f}%){cpu_str}",
        )

    tot = snap.totals
    off = int(tot.get("drafts_offered") or 0)
    acc = int(tot.get("drafts_accepted") or 0)
    if off > 0:
        tbl.add_row(
            "Drafting",
            f"{snap.engine.get('drafting', '—')} · {acc/off*100:.1f}% accepted ({fmt_compact_int(acc)}/{fmt_compact_int(off)})",
        )

    cc = snap.conversation_cache
    if snap.slots:
        busy_n = sum(1 for s in snap.slots if s.is_processing)
        slot_bits = []
        for s in snap.slots:
            if s.is_processing:
                slot_bits.append(f"#{s.id}:RUN({s.prompt_tokens:,}in/{s.decoded:,}out)")
            else:
                slot_bits.append(f"#{s.id}:idle")
        tbl.add_row("Slots", f"{busy_n}/{len(snap.slots)} busy · " + " ".join(slot_bits))
    elif cc and snap.backend == "strata":
        used_mib = float(cc.get("bytes") or 0) / (1024**2)
        p_tok = int(cc.get("prompt_tokens") or 0)
        r_tok = int(cc.get("reused_tokens") or 0)
        reuse = f"{r_tok/p_tok*100:.1f}% token reuse" if p_tok else "—"
        tbl.add_row(
            "Conv KV Cache",
            f"{cc.get('parked', 0)}/{cc.get('slots', 0)} slots · {fmt_mib_auto(used_mib)}/{fmt_mib_auto(cc.get('budget_mib'))} · {reuse}",
        )
    elif cc and cc.get("kv_cache_pct") is not None:
        tbl.add_row("KV Cache", f"{float(cc['kv_cache_pct']):.1f}% used")

    tbl.add_row(
        "Session Totals",
        f"{int(tot.get('requests') or 0):,} reqs · {fmt_compact_int(tot.get('prompt_tokens'))} in · {fmt_compact_int(tot.get('output_tokens'))} out",
    )
    if snap.jobs:
        latest = snap.jobs[0]
        parts = [f"{len(snap.jobs)} tracked"]
        if latest.client_label != "—":
            parts.append(f"last @{latest.client_label}")
        if latest.prompt_preview:
            q = latest.prompt_preview
            parts.append(f'"{q[:48] + "…" if len(q) > 48 else q}"')
        tbl.add_row("Jobs (proxy)", " · ".join(parts))

    console.print(
        Panel(
            tbl,
            title=f"[bold cyan]STRATA-TUI[/] · [{fmt_backend_label(snap.backend)}] · {snap.server_name} ({snap.url})",
            border_style="cyan",
        )
    )
    return 0


def _print_fleet_once(snapshots: list[StrataSnapshot]) -> int:
    console = Console()
    tbl = Table(title="[bold cyan]STRATA-TUI FLEET SNAPSHOT[/]", border_style="cyan")
    tbl.add_column("Server", style="bold")
    tbl.add_column("Engine", style="dim")
    tbl.add_column("Status")
    tbl.add_column("Model")
    tbl.add_column("Decode", justify="right")
    tbl.add_column("Q", justify="right")
    tbl.add_column("GPU", justify="right")
    tbl.add_column("GTT / Free", justify="right")
    tbl.add_column("RAM", justify="right")
    tbl.add_column("Draft%", justify="right")
    tbl.add_column("Src", style="dim")

    online = 0
    for s in snapshots:
        if not s.connected:
            tbl.add_row(
                s.server_name,
                s.backend,
                "[bold red]OFFLINE[/]",
                f"[red]{(s.error or 'unreachable')[:32]}[/]",
                "—",
                "—",
                "—",
                "—",
                "—",
                "—",
                "—",
            )
            continue
        online += 1
        live = s.live
        busy = str(live.get("state") or "idle").lower() != "idle" or bool(s.status.get("busy"))
        phase = str(live.get("phase") or s.status.get("phase") or "")
        status_str = f"[bold green]BUSY[/] ({phase})" if busy and phase else ("[bold green]BUSY[/]" if busy else "[cyan]READY[/]")
        model = str(s.engine.get("model") or s.v1_status.get("model") or "—")
        tok_s = float(live.get("tok_s") or 0.0)
        q = int(live.get("queued") or 0)

        sysfs = s.sysfs_gpu
        hw = s.hardware
        u = sysfs.gpu_busy_pct if (sysfs and sysfs.gpu_busy_pct is not None) else hw.get("gpu_util")
        t = sysfs.temp_c if (sysfs and sysfs.temp_c is not None) else hw.get("gpu_temp")
        p = sysfs.power_w if (sysfs and sysfs.power_w is not None) else hw.get("gpu_power")
        gpu_bits = []
        if u is not None:
            gpu_bits.append(f"{float(u):.0f}%")
        if t is not None:
            gpu_bits.append(f"{float(t):.0f}°C")
        if p is not None:
            gpu_bits.append(f"{float(p):.0f}W")

        if sysfs and sysfs.gtt_used_bytes is not None and sysfs.gtt_total_bytes:
            gtt = f"{sysfs.gtt_used_bytes/(1024**3):.1f}/{sysfs.gtt_total_bytes/(1024**3):.0f}G"
        elif (
            hw.get("gpu_mem_used") is not None
            and hw.get("gpu_mem_total") is not None
            and float(hw["gpu_mem_total"]) > 2 * (1024**3)
        ):
            gtt = f"{float(hw['gpu_mem_used'])/(1024**3):.1f}/{float(hw['gpu_mem_total'])/(1024**3):.0f}G"
        elif s.engine.get("vram_free_mib") is not None:
            gtt = f"free {fmt_mib_auto(s.engine.get('vram_free_mib'))}"
        else:
            gtt = "—"

        ram = (
            f"{float(hw['ram_used'])/(1024**3):.1f}/{float(hw['ram_total'])/(1024**3):.0f}G"
            if hw.get("ram_used") is not None and hw.get("ram_total")
            else "—"
        )
        off = int(s.totals.get("drafts_offered") or 0)
        acc = int(s.totals.get("drafts_accepted") or 0)
        draft = f"{acc/off*100:.0f}%" if off > 0 else "—"

        tbl.add_row(
            s.server_name,
            s.backend,
            status_str,
            model[:28],
            f"{tok_s:.1f}" if tok_s > 0.1 else "—",
            str(q),
            " ".join(gpu_bits) if gpu_bits else "—",
            gtt,
            ram,
            draft,
            s.gpu_source,
        )

    console.print(tbl)
    return 0 if online > 0 else 1


def main(argv: list[str] | None = None) -> None:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.gpu_agent:
        run_gpu_agent(
            host=args.agent_host,
            port=args.agent_port,
            token_env=args.agent_token_env,
        )
        return

    if args.job_proxy:
        run_job_proxy(
            listen=args.proxy_listen,
            upstream=args.proxy_upstream,
            capture_prompts=args.capture_prompts,
            max_prompt_chars=args.max_prompt_chars,
            token_env=args.jobs_token_env,
            token_file=args.jobs_token_file,
            use_tailscale=not args.no_tailscale_names,
            use_rdns=args.proxy_rdns,
        )
        return

    if args.demo:
        interval = max(0.25, min(30.0, args.interval if args.interval is not None else 1.0))
        if args.once:
            async def _run_demo_once() -> int:
                async with DemoFleetPoller() as fleet:
                    snaps = await fleet.poll_all()
                return _print_fleet_once(snaps)

            sys.exit(asyncio.run(_run_demo_once()))

        app = StrataDashboardApp(demo=True, interval=interval)
        app.run()
        return

    try:
        servers, interval = _resolve_targets(args)
    except ValueError as exc:
        parser.error(str(exc))

    if args.once:
        async def _run_once() -> int:
            async with FleetPoller(servers) as fleet:
                snaps = await fleet.poll_all()
            if len(snaps) == 1:
                return _print_single_once(snaps[0])
            return _print_fleet_once(snaps)

        sys.exit(asyncio.run(_run_once()))

    app = StrataDashboardApp(servers=servers, interval=interval)
    app.run()


if __name__ == "__main__":
    main()
