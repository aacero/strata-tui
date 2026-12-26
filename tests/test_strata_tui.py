"""Tests for strata-tui data layer, sysfs reader, and Textual dashboard."""

from __future__ import annotations

import threading
from pathlib import Path

import httpx
import pytest

from strata_tui.agent import create_gpu_agent_server
from strata_tui.app import StrataDashboardApp
from strata_tui.client import StrataPoller, parse_prometheus_metrics
from strata_tui.config import ServerConfig, load_toml_config, parse_server_spec
from strata_tui.hardware import HostMetricsReader, is_local_url, read_intel_gpu, read_sysfs_gpu
from strata_tui.modals import EventsModal, HelpModal, RequestDetailModal
from strata_tui.models import (
    ActiveRequest,
    ActivityEvent,
    CompletedRequest,
    SlotInfo,
    StrataSnapshot,
    SysfsGpuInfo,
    fmt_bytes_gib,
    fmt_clock,
    fmt_compact_int,
    fmt_duration,
    render_bar,
)
from strata_tui.widgets import FleetActivityPanel, LiveInferencePanel


def test_is_local_url() -> None:
    assert is_local_url("http://127.0.0.1:8081")
    assert is_local_url("http://localhost:8081")
    assert is_local_url("http://[::1]:8081")
    assert not is_local_url("http://100.64.0.10:8081")
    assert not is_local_url("https://strata.example.com")


def test_read_sysfs_gpu_mock(tmp_path: Path) -> None:
    dev = tmp_path / "card1" / "device"
    hm = dev / "hwmon" / "hwmon0"
    hm.mkdir(parents=True)
    # Connector dir should be ignored
    (tmp_path / "card1-DP-1" / "device").mkdir(parents=True)

    (dev / "mem_info_gtt_used").write_text("75401273344\n")
    (dev / "mem_info_gtt_total").write_text("120259084288\n")
    (dev / "mem_info_vram_used").write_text("177496064\n")
    (dev / "mem_info_vram_total").write_text("536870912\n")
    (dev / "gpu_busy_percent").write_text("99\n")
    (dev / "current_link_speed").write_text("16.0 GT/s PCIe\n")
    (dev / "current_link_width").write_text("16\n")
    (hm / "temp1_input").write_text("71500\n")
    (hm / "power1_average").write_text("119500000\n")
    (hm / "freq1_input").write_text("2900000000\n")

    info = read_sysfs_gpu(tmp_path)
    assert info is not None
    assert info.card == "card1"
    assert info.gtt_used_bytes == 75401273344
    assert info.gtt_total_bytes == 120259084288
    assert info.gpu_busy_pct == 99.0
    assert info.temp_c == pytest.approx(71.5)
    assert info.power_w == pytest.approx(119.5)
    assert info.sclk_mhz == pytest.approx(2900.0)


def test_formatting_helpers() -> None:
    assert fmt_bytes_gib(1024**3) == "1.0 GiB"
    assert fmt_compact_int(2_907_480) == "2.91M"
    assert fmt_compact_int(417_543) == "417.5K"
    assert fmt_compact_int(9_999) == "9,999"
    assert fmt_duration(45.2) == "45.2s"
    assert fmt_duration(6722) == "1h 52m"
    assert len(render_bar(50.0, width=10)) == 10
    assert render_bar(100.0, width=10) == "█" * 10
    assert render_bar(0.0, width=10) == "░" * 10


def test_completed_request_properties() -> None:
    req = CompletedRequest.from_dict(
        {
            "id": "abc123def456",
            "time": 1796324942.0,
            "duration_s": 45.4,
            "finish": "stop",
            "prompt_tokens": 10000,
            "reused": 5000,
            "output_tokens": 3000,
            "prompt_read": 5000,
            "prompt_ms": 5000.0,
            "decode_ms": 40000.0,
            "decode_tok_s": 75.0,
            "drafts_offered": 4000,
            "drafts_accepted": 3000,
        }
    )
    assert req.reuse_pct == pytest.approx(50.0)
    assert req.prefill_tok_s == pytest.approx(1000.0)
    assert req.draft_accept_pct == pytest.approx(75.0)


def _sample_snapshot() -> StrataSnapshot:
    now = 1796325000.0
    return StrataSnapshot(
        url="http://127.0.0.1:8081",
        connected=True,
        sampled_at=now,
        poll_latency_ms=4.2,
        engine={
            "model": "qwen3.8-flash-next-unsloth-ud-iq4_xs",
            "version": "0.1.63",
            "max_context": 131072,
            "kv": "int8",
            "drafting": "dflash2",
            "spec": 8,
            "mtp_max": 8,
            "lookup": 3,
            "expert_slots": 24576,
            "expert_cache_mib": 56762,
            "pool_workers": 15,
            "vram_free_mib": 42821,
        },
        live={
            "state": "generating",
            "phase": "thinking",
            "queued": 2,
            "prompt_tokens": 7973,
            "reused": 4813,
            "generated": 512,
            "max_tokens": 64000,
            "elapsed_s": 8.4,
            "tok_s": 71.4,
            "tok_s_mean": 68.2,
            "prefill_tok_s_mean": 1024.0,
        },
        status={
            "busy": True,
            "phase": "thinking",
            "thinking_budget": 2048,
            "tail": "Analyzing memory budgets on Strix Halo unified pool...",
            "reasoning_recoveries": 0,
        },
        v1_status={"uptime_s": 6722, "model": "qwen3.8-flash-next-unsloth-ud-iq4_xs"},
        conversation_cache={
            "enabled": True,
            "slots": 12,
            "parked": 12,
            "budget_mib": 8192,
            "bytes": 6411523004,
            "parks": 195,
            "restores": 136,
            "evictions": 50,
            "refused_total": 1,
            "requests": 215,
            "requests_reused": 202,
            "prompt_tokens": 2872001,
            "reused_tokens": 2400167,
        },
        totals={
            "requests": 219,
            "prompt_tokens": 2907480,
            "reused": 2414642,
            "output_tokens": 417543,
            "decode_ms": 5394720.0,
            "drafts_offered": 459650,
            "drafts_accepted": 332356,
        },
        hardware={
            "gpu_util": 100,
            "gpu_temp": 71.0,
            "gpu_power": 119.5,
            "gpu_pcie_gen": 4,
            "gpu_pcie_width": 16,
            "cpu": 7.2,
            "ram_used": 119397724160,
            "ram_total": 131890798592,
            "disk_read_mb": 0.0,
            "disk_write_mb": 0.2,
        },
        hardware_static={
            "gpu_name": "AMD Radeon",
            "cpu_name": "AMD RYZEN AI MAX+ 395 w/ Radeon 8060S",
            "cores": 16,
            "threads": 32,
        },
        work={"client_disconnect_cancels": 2},
        sysfs_gpu=SysfsGpuInfo(
            card="card1",
            gtt_used_bytes=75401273344,
            gtt_total_bytes=120259084288,
            vram_used_bytes=177496064,
            vram_total_bytes=536870912,
            gpu_busy_pct=100.0,
            temp_c=71.0,
            power_w=119.5,
            sclk_mhz=2900.0,
        ),
        active_requests=[
            ActiveRequest(
                id="402545c76ac3",
                state="admitted",
                queued_at=now - 15.0,
                admitted_at=now - 8.4,
                prompt_tokens=7973,
                first_engine_token_s=1.8,
            ),
            ActiveRequest(
                id="83ceedb9dc22",
                state="queued",
                queued_at=now - 5.0,
                prompt_tokens=4232,
            ),
        ],
        completed_requests=[
            CompletedRequest.from_dict(
                {
                    "id": "e804fe566d14",
                    "time": now - 30.0,
                    "duration_s": 45.4,
                    "finish": "stop",
                    "prompt_tokens": 10377,
                    "reused": 4831,
                    "output_tokens": 3022,
                    "first_engine_token_s": 2.1,
                    "prompt_read": 5546,
                    "prompt_ms": 4068.4,
                    "decode_ms": 41310.1,
                    "decode_tok_s": 73.2,
                    "drafts_offered": 3521,
                    "drafts_accepted": 2396,
                }
            )
        ],
        events=[
            ActivityEvent(seq=881, at=now - 8.4, request_id="402545c76ac3", event="admitted"),
            ActivityEvent(seq=880, at=now - 30.0, request_id="e804fe566d14", event="finished", outcome="stop"),
        ],
        hist_tok_s=[55.0, 62.1, 71.4],
        hist_gpu_util=[98.0, 100.0, 100.0],
        hist_gpu_temp=[70.0, 71.0, 71.0],
        hist_gpu_power=[118.0, 119.5, 120.1],
        hist_ram_gib=[111.0, 111.1, 111.2],
        hist_gtt_gib=[70.1, 70.2, 70.2],
    )


@pytest.mark.asyncio
async def test_dashboard_app_renders_and_interacts() -> None:
    app = StrataDashboardApp(url="http://127.0.0.1:8081", interval=60.0)
    snap = _sample_snapshot()

    async def fake_poll() -> StrataSnapshot:
        return snap

    app._poller.poll = fake_poll  # type: ignore[method-assign]

    async with app.run_test(size=(140, 44)) as pilot:
        await pilot.pause(0.1)
        assert app._snapshot is snap

        # Toggle tail panel
        await pilot.press("t")
        assert app.query_one("#tail-panel").has_class("hidden")
        await pilot.press("t")
        assert not app.query_one("#tail-panel").has_class("hidden")

        # Open Request Detail modal via Enter on focused DataTable
        await pilot.press("enter")
        await pilot.pause(0.05)
        assert isinstance(app.screen, RequestDetailModal)
        await pilot.press("escape")
        await pilot.pause(0.05)

        # Open Events modal
        await pilot.press("e")
        await pilot.pause(0.05)
        assert isinstance(app.screen, EventsModal)
        await pilot.press("escape")
        await pilot.pause(0.05)

        # Open Help modal
        await pilot.press("question_mark")
        await pilot.pause(0.05)
        assert isinstance(app.screen, HelpModal)
        await pilot.press("escape")

        # Pause / resume
        await pilot.press("space")
        assert app._paused is True
        await pilot.press("space")
        assert app._paused is False


def test_parse_server_spec_and_toml(tmp_path: Path) -> None:
    s1 = parse_server_spec(
        "strix-01=http://100.64.0.10:8081,gpu=http://100.64.0.10:8089,key=MY_KEY"
    )
    assert s1.name == "strix-01"
    assert s1.url == "http://100.64.0.10:8081"
    assert s1.gpu_agent == "http://100.64.0.10:8089"
    assert s1.api_key_env == "MY_KEY"

    s2 = parse_server_spec("http://100.64.0.11:8081")
    assert s2.name == "100.64.0.11"
    assert s2.url == "http://100.64.0.11:8081"
    assert s2.gpu_agent is None

    cfg_path = tmp_path / "servers.toml"
    cfg_path.write_text(
        """
interval = 2.0

[[servers]]
name = "strix-01"
url = "http://100.64.0.10:8081/"
gpu_agent = "http://100.64.0.10:8089/"

[[servers]]
name = "rtx-box"
url = "http://100.64.0.11:8081"
""",
        encoding="utf-8",
    )
    cfg = load_toml_config(cfg_path)
    assert cfg.interval == 2.0
    assert [s.name for s in cfg.servers] == ["strix-01", "rtx-box"]
    assert cfg.servers[0].gpu_agent == "http://100.64.0.10:8089"


@pytest.mark.asyncio
async def test_gpu_agent_http_and_auth(tmp_path: Path) -> None:
    dev = tmp_path / "card1" / "device"
    hm = dev / "hwmon" / "hwmon0"
    hm.mkdir(parents=True)
    (dev / "mem_info_gtt_used").write_text("70000000000\n")
    (dev / "mem_info_gtt_total").write_text("120000000000\n")
    (dev / "gpu_busy_percent").write_text("88\n")
    (hm / "temp1_input").write_text("68000\n")
    (hm / "power1_average").write_text("95000000\n")
    (hm / "freq1_input").write_text("2750000000\n")

    httpd = create_gpu_agent_server("127.0.0.1", 0, token="secret123", drm_root=tmp_path)
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{port}"
        async with httpx.AsyncClient() as client:
            h = await client.get(f"{base}/health")
            assert h.status_code == 200
            assert h.json()["status"] == "ok"

            unauth = await client.get(f"{base}/gpu")
            assert unauth.status_code == 401

            ok = await client.get(f"{base}/gpu", headers={"Authorization": "Bearer secret123"})
            assert ok.status_code == 200
            body = ok.json()
            assert body["gtt_used_bytes"] == 70000000000
            assert body["sclk_mhz"] == pytest.approx(2750.0)

        # Verify StrataPoller fetches from remote gpu-agent
        poller = StrataPoller(
            url="http://127.0.0.1:9",
            name="remote-node",
            enable_sysfs=False,
            gpu_agent_url=base,
            gpu_agent_token="secret123",
        )
        try:
            gpu = await poller._fetch_gpu_agent()
            assert gpu is not None
            assert gpu.gtt_used_bytes == 70000000000
            assert gpu.gpu_busy_pct == 88.0
        finally:
            await poller.close()

        # Verify early client disconnect (BrokenPipeError) does not crash or emit traceback
        import socket

        with socket.create_connection(("127.0.0.1", port), timeout=1.0) as sock:
            sock.sendall(b"GET /gpu HTTP/1.1\r\nHost: localhost\r\n")
            sock.close()
        # Server should remain responsive immediately after an aborted client connection
        async with httpx.AsyncClient() as client:
            ok2 = await client.get(f"{base}/health")
            assert ok2.status_code == 200
    finally:
        httpd.shutdown()
        httpd.server_close()


@pytest.mark.asyncio
async def test_multi_server_fleet_navigation() -> None:
    servers = [
        ServerConfig(name="strix-01", url="http://100.64.0.10:8081", gpu_agent="http://100.64.0.10:8089"),
        ServerConfig(name="rtx-box", url="http://100.64.0.11:8081"),
    ]
    app = StrataDashboardApp(servers=servers, interval=60.0)

    s1 = _sample_snapshot()
    s1.server_name = "strix-01"
    s1.gpu_source = "gpu-agent"

    s2 = StrataSnapshot(
        url="http://100.64.0.11:8081",
        server_name="rtx-box",
        connected=False,
        error="Connection refused",
        sampled_at=s1.sampled_at,
    )

    async def fake_poll_all() -> list[StrataSnapshot]:
        return [s1, s2]

    app._fleet.poll_all = fake_poll_all  # type: ignore[method-assign]

    async with app.run_test(size=(150, 44)) as pilot:
        await pilot.pause(0.1)
        # Starts in Fleet view
        assert app._selected is None
        assert not app.query_one("#fleet-view").has_class("hidden")
        assert app.query_one("#main-scroll").has_class("hidden")

        # Enter on row 0 drills into strix-01
        await pilot.press("enter")
        await pilot.pause(0.05)
        assert app._selected == 0
        assert app.query_one("#fleet-view").has_class("hidden")
        assert not app.query_one("#main-scroll").has_class("hidden")

        # '2' jumps to rtx-box, ']' wraps back to fleet
        await pilot.press("2")
        assert app._selected == 1
        await pilot.press("]")
        assert app._selected is None

        # '1' jumps to strix-01, '0' returns to fleet
        await pilot.press("1")
        assert app._selected == 0
        await pilot.press("0")
        assert app._selected is None

        # Tab / Shift+Tab / '/', left/right arrows, and '<' / '>' cycle views cleanly
        await pilot.press("tab")
        assert app._selected == 0
        await pilot.press("slash")
        assert app._selected == 1
        await pilot.press("shift+tab")
        assert app._selected == 0
        await pilot.press("shift+tab")
        assert app._selected is None

        # Left/right arrow keys override DataTable scroll cleanly
        await pilot.press("right")
        assert app._selected == 0
        await pilot.press("right")
        assert app._selected == 1
        await pilot.press("left")
        assert app._selected == 0
        await pilot.press("left")
        assert app._selected is None

        # '<' / '>' cycle views too
        await pilot.press("greater_than_sign")
        assert app._selected == 0
        await pilot.press("less_than_sign")
        assert app._selected is None

        # Modals ignore left/right view cycling while open
        await pilot.press("question_mark")
        await pilot.pause(0.05)
        await pilot.press("right")
        assert app._selected is None
        await pilot.press("escape")


@pytest.mark.asyncio
async def test_discrete_gpu_vram_bar_and_mixed_fleet() -> None:
    """Verify discrete GPUs (e.g. RTX 4090 24 GiB) render VRAM bar cleanly without gpu-agent."""
    from rich.console import Console

    strix = _sample_snapshot()
    strix.server_name = "strix-box"
    strix.gpu_source = "gpu-agent"

    rtx = StrataSnapshot(
        url="http://100.64.0.12:8081",
        server_name="rtx-box",
        gpu_source="strata",
        connected=True,
        sampled_at=strix.sampled_at,
        engine={
            "model": "qwen3.6-35b-a3b-ud-q4_k_xl",
            "version": "0.1.63",
            "max_context": 65536,
            "kv": "int8",
            "drafting": "dflash2",
            "vram_free_mib": 4608,
        },
        live={"state": "generating", "phase": "answering", "tok_s": 112.4, "queued": 0},
        status={"busy": True, "phase": "answering", "tail": "Streaming response from RTX 4090..."},
        v1_status={"uptime_s": 3600},
        hardware={
            "gpu_util": 94,
            "gpu_temp": 66.0,
            "gpu_power": 340.0,
            "gpu_power_limit": 450.0,
            "gpu_mem_used": int(19.5 * (1024**3)),
            "gpu_mem_total": int(24.0 * (1024**3)),
            "gpu_pcie_gen": 4,
            "gpu_pcie_width": 16,
            "cpu": 14.0,
            "ram_used": int(28.0 * (1024**3)),
            "ram_total": int(64.0 * (1024**3)),
        },
        hardware_static={
            "gpu_name": "NVIDIA GeForce RTX 4090",
            "cpu_name": "AMD Ryzen 9 7950X",
            "cores": 16,
            "threads": 32,
        },
        totals={"requests": 42, "prompt_tokens": 120000, "output_tokens": 52000},
        hist_tok_s=[98.0, 108.5, 112.4],
        hist_gpu_util=[90.0, 94.0, 94.0],
        hist_gpu_temp=[64.0, 65.0, 66.0],
        hist_gpu_power=[320.0, 335.0, 340.0],
        hist_ram_gib=[27.5, 28.0, 28.0],
    )

    servers = [
        ServerConfig(name="strix-box", url=strix.url, gpu_agent="http://100.64.0.10:8089"),
        ServerConfig(name="rtx-box", url=rtx.url),
    ]
    app = StrataDashboardApp(servers=servers, interval=60.0)

    async def fake_poll_all() -> list[StrataSnapshot]:
        return [strix, rtx]

    app._fleet.poll_all = fake_poll_all  # type: ignore[method-assign]

    async with app.run_test(size=(150, 44)) as pilot:
        await pilot.pause(0.1)
        # Switch to rtx-box (#2) and inspect rendered hardware panel
        await pilot.press("2")
        await pilot.pause(0.05)
        console = Console(width=150, height=44, record=True)
        console.print(app.screen._compositor)
        text = console.export_text()
        assert "NVIDIA GeForce RTX 4090" in text
        assert "VRAM" in text
        assert "19.5 GiB / 24.0 GiB" in text
        assert "Carveout" not in text


@pytest.mark.asyncio
async def test_demo_mode_runs_without_network() -> None:
    app = StrataDashboardApp(demo=True, interval=0.5)
    async with app.run_test(size=(148, 38)) as pilot:
        from rich.console import Console

        await pilot.pause(0.15)
        assert app._demo is True
        assert app._selected is None
        assert len(app._snapshots) == 4
        assert [s.server_name for s in app._snapshots] == [
            "strix-01",
            "strix-02",
            "llama-box",
            "rtx-workstation",
        ]

        console = Console(width=148, height=38, record=True)
        console.print(app.screen._compositor)
        fleet_text = console.export_text()
        assert "STRATA-TUI FLEET" in fleet_text
        assert "Inference Servers (Enter to inspect)" in fleet_text
        assert "STRATA FLEET" not in fleet_text
        assert "Strata Servers" not in fleet_text

        # Navigate into node 1 and cycle through Strata + llama.cpp + NVIDIA nodes
        await pilot.press("enter")
        await pilot.pause(0.05)
        assert app._selected == 0

        console = Console(width=148, height=38, record=True)
        console.print(app.screen._compositor)
        node_text = console.export_text()
        assert "STRATA-TUI" in node_text
        assert "[STRATA]" in node_text
        assert "STRATA MONITOR" not in node_text

        await pilot.press("tab")
        await pilot.pause(0.05)
        assert app._selected == 1
        await pilot.press("tab")
        await pilot.pause(0.05)
        assert app._selected == 2
        assert app._snapshots[2].backend == "llamacpp"

        console = Console(width=148, height=38, record=True)
        console.print(app.screen._compositor)
        llama_text = console.export_text()
        assert "STRATA-TUI" in llama_text
        assert "[llama.cpp]" in llama_text

        await pilot.press("tab")
        await pilot.pause(0.05)
        assert app._selected == 3


def test_host_metrics_reader_proc_mock(tmp_path: Path) -> None:
    proc = tmp_path / "proc"
    proc.mkdir()
    (proc / "meminfo").write_text(
        "MemTotal:       131072000 kB\nMemFree:         10000000 kB\nMemAvailable:    31072000 kB\n"
    )
    (proc / "cpuinfo").write_text(
        "processor\t: 0\nmodel name\t: AMD Ryzen AI MAX+ 395\nphysical id\t: 0\ncore id\t: 0\n\n"
        "processor\t: 1\nmodel name\t: AMD Ryzen AI MAX+ 395\nphysical id\t: 0\ncore id\t: 0\n\n"
        "processor\t: 2\nmodel name\t: AMD Ryzen AI MAX+ 395\nphysical id\t: 0\ncore id\t: 1\n\n"
    )
    (proc / "stat").write_text("cpu  1000 0 200 8800 0 0 0 0 0 0\n")
    (proc / "diskstats").write_text(" 259 0 nvme0n1 10 0 2000 0 5 0 1000 0 0 0 0\n")

    reader = HostMetricsReader(proc_root=proc)
    first = reader.read()
    assert first.cpu_name == "AMD Ryzen AI MAX+ 395"
    assert first.cpu_cores == 2
    assert first.cpu_threads == 3
    assert first.ram_total_bytes == 131072000 * 1024
    assert first.ram_used_bytes == 100000000 * 1024
    assert first.cpu_pct is None  # first sample sets baseline

    # Second sample with +500 busy and +500 idle => 50% CPU
    (proc / "stat").write_text("cpu  1400 0 300 9300 0 0 0 0 0 0\n")
    second = reader.read()
    assert second.cpu_pct == pytest.approx(50.0)


def test_parse_prometheus_and_backend_config(tmp_path: Path) -> None:
    sample = """
# HELP llamacpp:tokens_predicted_total Total predicted tokens
# TYPE llamacpp:tokens_predicted_total counter
llamacpp:tokens_predicted_total 1234
llamacpp:predicted_tokens_seconds 64.5
llamacpp:spec_decode_num_accepted_tokens_per_pos_total{position="0"} 10
llamacpp:spec_decode_num_accepted_tokens_per_pos_total{position="1"} 5
"""
    parsed = parse_prometheus_metrics(sample)
    assert parsed["llamacpp:tokens_predicted_total"] == pytest.approx(1234.0)
    assert parsed["llamacpp:predicted_tokens_seconds"] == pytest.approx(64.5)
    assert parsed["llamacpp:spec_decode_num_accepted_tokens_per_pos_total"] == pytest.approx(15.0)

    cfg = parse_server_spec("box=http://127.0.0.1:8081,backend=llama-server")
    assert cfg.backend == "llamacpp"

    toml_path = tmp_path / "servers.toml"
    toml_path.write_text(
        '[[servers]]\nname = "box"\nurl = "http://127.0.0.1:8081"\nbackend = "vllm"\n',
        encoding="utf-8",
    )
    loaded = load_toml_config(toml_path)
    assert loaded.servers[0].backend == "vllm"


@pytest.mark.asyncio
async def test_llamacpp_poller_auto_detect_slots_and_completion() -> None:
    """Verify auto-detection, /slots delta tok/s, 501 /metrics fallback, and slot completion synthesis."""
    poll_step = 0

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path in ("/v1/telemetry", "/api/ps"):
            return httpx.Response(404, json={"error": "not found"})
        if path == "/metrics":
            return httpx.Response(501, json={"error": {"code": 501, "message": "metrics disabled"}})
        if path == "/props":
            return httpx.Response(
                200,
                json={
                    "model_alias": "qwen4-35b-a3b-uncensored-ad-q6_k",
                    "model_ftype": "Q6_K",
                    "total_slots": 2,
                    "build_info": "b13112-0a59041a3",
                    "modalities": {"vision": True, "video": True, "audio": False},
                    "default_generation_settings": {"n_ctx": 131072},
                },
            )
        if path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "qwen4-35b-a3b-uncensored-ad-q6_k"}]})
        if path == "/slots":
            if poll_step == 0:
                return httpx.Response(
                    200,
                    json=[
                        {
                            "id": 0,
                            "n_ctx": 131072,
                            "speculative": False,
                            "is_processing": True,
                            "id_task": 9001,
                            "n_prompt_tokens": 1100,
                            "n_prompt_tokens_processed": 700,
                            "n_prompt_tokens_cache": 300,
                            "next_token": [{"n_decoded": 100, "n_remain": -1}],
                        },
                        {"id": 1, "n_ctx": 131072, "is_processing": False, "next_token": [{"n_decoded": 0}]},
                    ],
                )
            if poll_step == 1:
                return httpx.Response(
                    200,
                    json=[
                        {
                            "id": 0,
                            "n_ctx": 131072,
                            "speculative": False,
                            "is_processing": True,
                            "id_task": 9001,
                            "n_prompt_tokens": 1160,
                            "n_prompt_tokens_processed": 700,
                            "n_prompt_tokens_cache": 300,
                            "next_token": [{"n_decoded": 160, "n_remain": -1}],
                        },
                        {"id": 1, "n_ctx": 131072, "is_processing": False, "next_token": [{"n_decoded": 0}]},
                    ],
                )
            return httpx.Response(
                200,
                json=[
                    {"id": 0, "n_ctx": 131072, "is_processing": False, "id_task": 9001, "next_token": [{"n_decoded": 0}]},
                    {"id": 1, "n_ctx": 131072, "is_processing": False, "next_token": [{"n_decoded": 0}]},
                ],
            )
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    poller = StrataPoller(url="http://mock-llama:8081", name="llama-box", enable_sysfs=False)
    poller._client = httpx.AsyncClient(base_url="http://mock-llama:8081", transport=transport)
    try:
        s0 = await poller.poll()
        assert s0.connected is True
        assert s0.backend == "llamacpp"
        assert len(s0.slots) == 2
        assert s0.slots[0].prompt_tokens == 1000
        assert s0.slots[0].decoded == 100
        assert s0.live["state"] == "generating"

        poll_step = 1
        assert poller._prev_poll_mono is not None
        poller._prev_poll_mono -= 1.0
        poller._llama_active_slots[0]["started_mono"] -= 1.0
        s1 = await poller.poll()
        assert s1.live["tok_s"] == pytest.approx(60.0, rel=0.05)
        assert s1.slots[0].decoded == 160

        poll_step = 2
        poller._prev_poll_mono -= 1.0
        s2 = await poller.poll()
        assert s2.live["state"] == "idle"
        assert len(s2.completed_requests) == 1
        req = s2.completed_requests[0]
        assert req.prompt_tokens == 1000
        assert req.reused == 300
        assert req.output_tokens == 160
        assert s2.totals["requests"] == 1
    finally:
        await poller.close()


@pytest.mark.asyncio
async def test_llamacpp_and_vllm_render_in_dashboard() -> None:
    """Verify mixed Strata + llama.cpp + vLLM fleet renders cleanly without Strata-only artifacts."""
    from rich.console import Console

    llama_snap = StrataSnapshot(
        url="http://100.64.0.21:8081",
        server_name="llama-box",
        backend="llamacpp",
        capabilities={"slots", "prompt_cache"},
        gpu_source="sysfs",
        connected=True,
        sampled_at=1796325000.0,
        engine={
            "model": "qwen4-35b-a3b-uncensored-ad-q6_k",
            "version": "b13112",
            "max_context": 131072,
            "kv": "Q6_K",
            "total_slots": 4,
            "active_slots": 1,
            "modalities": ["vision", "video"],
            "metrics_enabled": False,
        },
        live={"state": "generating", "phase": "generating", "tok_s": 62.5, "queued": 0},
        slots=[],
        hardware={"cpu": 12.0, "ram_used": 40 * 1024**3, "ram_total": 128 * 1024**3},
        hardware_static={"gpu_name": "AMD Radeon 8060S", "cpu_name": "AMD Ryzen AI MAX+ 395", "cores": 16, "threads": 32},
        totals={"requests": 3, "prompt_tokens": 12000, "reused": 4000, "output_tokens": 1800},
        conversation_cache={"enabled": True, "slots": 4, "parked": 1, "prompt_tokens": 12000, "reused_tokens": 4000},
    )

    vllm_snap = StrataSnapshot(
        url="http://100.64.0.22:8000",
        server_name="vllm-box",
        backend="vllm",
        capabilities={"prometheus_metrics", "kv_cache_pct"},
        gpu_source="nvidia-smi",
        connected=True,
        sampled_at=1796325000.0,
        engine={"model": "Qwen3-32B", "version": "vLLM", "max_context": 65536, "kv": "42% used", "active_slots": 2},
        live={"state": "generating", "phase": "generating", "tok_s": 95.0, "queued": 1},
        totals={"requests": 50, "prompt_tokens": 80000, "output_tokens": 22000},
        conversation_cache={"enabled": True, "kv_cache_pct": 42.0, "prompt_tokens": 10000, "reused_tokens": 6000},
    )

    servers = [
        ServerConfig(name="llama-box", url=llama_snap.url, backend="llamacpp"),
        ServerConfig(name="vllm-box", url=vllm_snap.url, backend="vllm"),
    ]
    app = StrataDashboardApp(servers=servers, interval=60.0)

    async def fake_poll_all() -> list[StrataSnapshot]:
        return [llama_snap, vllm_snap]

    app._fleet.poll_all = fake_poll_all  # type: ignore[method-assign]

    async with app.run_test(size=(150, 44)) as pilot:
        await pilot.pause(0.1)
        await pilot.press("1")
        await pilot.pause(0.05)
        console = Console(width=150, height=44, record=True)
        console.print(app.screen._compositor)
        text = console.export_text()
        assert "llama.cpp" in text
        assert "Prompt Cache & Slots" in text
        assert "100% resident" not in text

        await pilot.press("2")
        await pilot.pause(0.05)
        console = Console(width=150, height=44, record=True)
        console.print(app.screen._compositor)
        text2 = console.export_text()
        assert "vLLM" in text2
        assert "KV Cache & Prefix Reuse" in text2


def test_api_key_file_and_intel_gpu(tmp_path: Path) -> None:
    key_file = tmp_path / "node.key"
    key_file.write_text("  secret-bearer-token \n", encoding="utf-8")
    cfg = ServerConfig(
        name="gpu-node",
        url="http://100.64.0.23:8081",
        api_key_file=str(key_file),
    )
    assert cfg.resolve_api_key() == "secret-bearer-token"

    spec = parse_server_spec("gpu-node=http://100.64.0.23:8081,key_file=/tmp/k")
    assert spec.api_key_file == "/tmp/k"

    drm = tmp_path / "drm"
    card = drm / "card1"
    (card / "device").mkdir(parents=True)
    (card / "device" / "vendor").write_text("0x8086\n")
    (card / "gt_cur_freq_mhz").write_text("1150\n")
    hwmon = tmp_path / "hwmon" / "hwmon5"
    hwmon.mkdir(parents=True)
    (hwmon / "name").write_text("coretemp\n")
    (hwmon / "temp1_input").write_text("41500\n")
    intel = read_intel_gpu(drm_root=drm, hwmon_root=tmp_path / "hwmon")
    assert intel is not None
    assert intel.card == "card1"
    assert intel.sclk_mhz == pytest.approx(1150.0)
    assert intel.temp_c == pytest.approx(41.5)


def test_intel_gpu_rc6_busy_pct_and_rapl_power_delta(tmp_path: Path) -> None:
    from strata_tui.hardware import _IntelDeltaState

    drm = tmp_path / "drm"
    card = drm / "card1"
    (card / "device").mkdir(parents=True)
    (card / "device" / "vendor").write_text("0x8086\n")
    (card / "gt_cur_freq_mhz").write_text("1200\n")
    rc6_dir = card / "gt" / "gt0"
    rc6_dir.mkdir(parents=True)
    (rc6_dir / "rc6_residency_ms").write_text("1000\n")

    powercap = tmp_path / "powercap"
    pkg = powercap / "intel-rapl:0"
    pkg.mkdir(parents=True)
    (pkg / "name").write_text("package-0\n")
    (pkg / "energy_uj").write_text("10000000\n")
    (pkg / "max_energy_range_uj").write_text("100000000\n")

    state = _IntelDeltaState()
    s1 = read_intel_gpu(drm_root=drm, hwmon_root=tmp_path / "hwmon", powercap_root=powercap, state=state, now_mono=10.0)
    assert s1 is not None
    assert s1.gpu_busy_pct is None
    assert s1.power_w is None

    # After 2.0s: 500ms in RC6 sleep -> 75% busy; 30J energy -> 15.0W
    (rc6_dir / "rc6_residency_ms").write_text("1500\n")
    (pkg / "energy_uj").write_text("40000000\n")
    s2 = read_intel_gpu(drm_root=drm, hwmon_root=tmp_path / "hwmon", powercap_root=powercap, state=state, now_mono=12.0)
    assert s2 is not None
    assert s2.gpu_busy_pct == pytest.approx(75.0)
    assert s2.power_w == pytest.approx(15.0)

    # Wraparound over 1.0s: 1000ms in RC6 -> 0% busy; 95M -> 5M (+100M range = 10M uJ = 10.0W)
    (rc6_dir / "rc6_residency_ms").write_text("2500\n")
    (pkg / "energy_uj").write_text("5000000\n")
    state.prev_rapl = (12.0, 95_000_000, 100_000_000)
    s3 = read_intel_gpu(drm_root=drm, hwmon_root=tmp_path / "hwmon", powercap_root=powercap, state=state, now_mono=13.0)
    assert s3 is not None
    assert s3.gpu_busy_pct == pytest.approx(0.0)
    assert s3.power_w == pytest.approx(10.0)


def test_merge_host_hardware_populates_discrete_nvidia_vram() -> None:
    poller = StrataPoller(url="http://100.64.0.23:8081", name="gpu-node", enable_sysfs=False)
    snap = StrataSnapshot(url="http://100.64.0.23:8081", server_name="gpu-node", backend="llamacpp")
    nv = SysfsGpuInfo(
        card="nvidia0",
        gpu_name="NVIDIA GeForce GTX 1660 SUPER",
        gpu_busy_pct=12.0,
        temp_c=42.0,
        power_w=18.5,
        vram_used_bytes=5011 * 1024 * 1024,
        vram_total_bytes=6144 * 1024 * 1024,
    )
    poller._merge_host_hardware(snap, nv)
    assert snap.hardware["gpu_mem_used"] == nv.vram_used_bytes
    assert snap.hardware["gpu_mem_total"] == nv.vram_total_bytes
    assert snap.hardware["gpu_util"] == 12.0
    assert snap.hardware_static["gpu_name"] == "NVIDIA GeForce GTX 1660 SUPER"


@pytest.mark.asyncio
async def test_llamacpp_poller_caches_static_metadata() -> None:
    """Verify /props and /v1/models are cached for meta_ttl_s while /slots and /metrics poll live."""
    hits: dict[str, int] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        hits[path] = hits.get(path, 0) + 1
        if path == "/props":
            return httpx.Response(200, json={"model_alias": "m", "total_slots": 1, "default_generation_settings": {"n_ctx": 8192}})
        if path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "m"}]})
        if path == "/slots":
            return httpx.Response(200, json=[{"id": 0, "n_ctx": 8192, "is_processing": False}])
        if path == "/metrics":
            return httpx.Response(200, text="llamacpp:prompt_tokens_total 10\n")
        return httpx.Response(404)

    poller = StrataPoller(url="http://mock:8081", backend="llamacpp", enable_sysfs=False)
    poller._client = httpx.AsyncClient(base_url="http://mock:8081", transport=httpx.MockTransport(handler))
    try:
        for _ in range(3):
            snap = await poller.poll()
            assert snap.connected is True
        assert hits["/props"] == 1
        assert hits["/v1/models"] == 1
        assert hits["/slots"] == 3
        assert hits["/metrics"] == 3
    finally:
        await poller.close()


@pytest.mark.asyncio
async def test_fleet_servers_pane_sizes_to_server_count() -> None:
    """Inference Servers pane fits server count tightly so Fleet Live Activity gets the freed space."""
    from rich.console import Console

    # 4 demo servers on a wide 160x44 terminal: border(2) + header(1) + 4 rows = 7 rows
    demo_app = StrataDashboardApp(demo=True, interval=60.0)
    async with demo_app.run_test(size=(160, 44)) as pilot:
        await pilot.pause(0.15)
        fleet_box = demo_app.query_one("#fleet-table-container")
        fleet_table = demo_app.query_one("#fleet-table")
        activity = demo_app.query_one("#fleet-activity")

        assert fleet_table.row_count == 4
        assert fleet_box.region.height == 7
        assert fleet_table.max_scroll_y == 0
        # Freed vertical space goes to Fleet Live Activity (well above the old fixed 9 rows)
        assert activity.region.height >= 20

        # All 8 demo completed requests render instead of being truncated to the old 6-line cap
        console = Console(width=160, height=44, record=True)
        console.print(demo_app.screen._compositor)
        text = console.export_text()
        assert "9a77e120" in text
        assert "4e09ac51" in text

    # 2 servers shrink even tighter: border(2) + header(1) + 2 rows = 5 rows
    two_servers = [
        ServerConfig(name="node-1", url="http://100.64.0.10:8081"),
        ServerConfig(name="node-2", url="http://100.64.0.11:8081"),
    ]
    two_app = StrataDashboardApp(servers=two_servers, interval=60.0)
    two_snaps = [
        StrataSnapshot(url=s.url, server_name=s.name, connected=False, error="offline")
        for s in two_servers
    ]

    async def fake_two() -> list[StrataSnapshot]:
        return two_snaps

    two_app._fleet.poll_all = fake_two  # type: ignore[method-assign]
    async with two_app.run_test(size=(160, 44)) as pilot:
        await pilot.pause(0.15)
        fleet_box = two_app.query_one("#fleet-table-container")
        activity = two_app.query_one("#fleet-activity")
        assert fleet_box.region.height == 5
        assert activity.region.height >= 25

    # Large fleet (20 servers) caps height at 50% and scrolls so Fleet Live Activity stays visible
    many_servers = [
        ServerConfig(name=f"node-{i:02d}", url=f"http://100.64.0.{10 + i}:8081")
        for i in range(20)
    ]
    many_app = StrataDashboardApp(servers=many_servers, interval=60.0)
    many_snaps = [
        StrataSnapshot(url=s.url, server_name=s.name, connected=False, error="offline")
        for s in many_servers
    ]

    async def fake_many() -> list[StrataSnapshot]:
        return many_snaps

    many_app._fleet.poll_all = fake_many  # type: ignore[method-assign]
    async with many_app.run_test(size=(160, 38)) as pilot:
        await pilot.pause(0.15)
        fleet_box = many_app.query_one("#fleet-table-container")
        fleet_table = many_app.query_one("#fleet-table")
        activity = many_app.query_one("#fleet-activity")
        assert fleet_table.max_scroll_y > 0
        assert fleet_box.region.height <= 18
        assert activity.region.height >= 9


def test_completed_request_started_at_and_fmt_clock() -> None:
    assert fmt_clock(None) == "—"
    assert fmt_clock(0.0) == "—"
    assert fmt_clock(-5.0) == "—"

    stop_ts = 1_700_000_100.0
    req = CompletedRequest(id="req1", time=stop_ts, duration_s=41.2)
    assert req.started_at == pytest.approx(stop_ts - 41.2)
    assert len(fmt_clock(stop_ts)) == 8
    assert fmt_clock(stop_ts).count(":") == 2

    req_no_time = CompletedRequest(id="req2", time=0.0, duration_s=12.0)
    assert req_no_time.started_at is None


@pytest.mark.asyncio
async def test_fleet_activity_panel_shows_start_stop_duration() -> None:
    """Fleet Live Activity renders start/stop/duration for active and completed rows."""
    from rich.console import Console

    now = 1_700_000_200.0
    s_strata = StrataSnapshot(
        url="http://100.64.0.10:8081",
        server_name="strix-01",
        connected=True,
        sampled_at=now,
        live={"state": "generating", "phase": "answering", "elapsed_s": 12.4},
        status={"busy": True, "phase": "answering", "tail": "streaming answer tokens"},
        active_requests=[
            ActiveRequest(
                id="act11111",
                state="admitted",
                queued_at=now - 13.0,
                admitted_at=now - 12.4,
                prompt_tokens=2048,
            )
        ],
        completed_requests=[
            CompletedRequest(
                id="done1111abcd",
                time=now - 30.0,
                duration_s=41.2,
                finish="stop",
                prompt_tokens=4000,
                output_tokens=1200,
                decode_tok_s=80.5,
                drafts_offered=100,
                drafts_accepted=75,
            ),
            CompletedRequest(
                id="notime99",
                time=0.0,
                duration_s=9.5,
                finish="length",
                prompt_tokens=500,
                output_tokens=200,
            ),
        ],
    )
    s_llama = StrataSnapshot(
        url="http://100.64.0.13:8081",
        server_name="llama-box",
        backend="llamacpp",
        connected=True,
        sampled_at=now,
        live={"state": "generating", "phase": "generating", "elapsed_s": 14.0},
        status={"busy": True, "phase": "generating"},
        slots=[
            SlotInfo(id=0, is_processing=True, id_task=101, prompt_tokens=1000, decoded=120),
            SlotInfo(id=1, is_processing=True, id_task=102, prompt_tokens=500, decoded=40),
            SlotInfo(id=2, is_processing=False),
        ],
        active_requests=[
            ActiveRequest(id="s0:101", state="admitted", admitted_at=now - 14.0, queued_at=now - 14.0),
            ActiveRequest(id="s1:102", state="admitted", admitted_at=now - 6.5, queued_at=now - 6.5),
        ],
    )
    s_prefill = StrataSnapshot(
        url="http://100.64.0.14:8081",
        server_name="prefill-node",
        connected=True,
        sampled_at=now,
        live={"state": "prefilling", "phase": "prefill", "prompt_tokens": 12000, "elapsed_s": 2.3},
        status={"busy": True, "phase": "prefill", "tail": ""},
    )
    s_ollama = StrataSnapshot(
        url="http://100.64.0.15:8081",
        server_name="ollama-idle",
        backend="ollama",
        connected=True,
        sampled_at=now,
        live={"state": "ready", "phase": "loaded"},
        status={"busy": False},
    )

    servers = [
        ServerConfig(name=s.server_name, url=s.url, backend=s.backend)
        for s in (s_strata, s_llama, s_prefill, s_ollama)
    ]
    app = StrataDashboardApp(servers=servers, interval=60.0)
    snaps = [s_strata, s_llama, s_prefill, s_ollama]

    async def fake_poll() -> list[StrataSnapshot]:
        return snaps

    app._fleet.poll_all = fake_poll  # type: ignore[method-assign]
    async with app.run_test(size=(160, 44)) as pilot:
        await pilot.pause(0.15)
        panel = app.query_one("#fleet-activity", FleetActivityPanel)
        panel.update_fleet(snaps)
        await pilot.pause(0.05)

        console = Console(width=160, height=44, record=True)
        console.print(app.screen._compositor)
        text = console.export_text()

        # Active Strata tail: start–running + elapsed duration
        assert f"{fmt_clock(now - 12.4)}–running" in text
        assert "12.4s" in text
        assert "streaming answer tokens" in text

        # Active llama.cpp slots: earliest start–running + elapsed + per-slot durations
        assert f"{fmt_clock(now - 14.0)}–running" in text
        assert "14.0s" in text
        assert "(6.5s)" in text

        # Active node without tail (prefilling): start–running + elapsed
        assert f"{fmt_clock(now - 2.3)}–running" in text
        assert "2.3s" in text
        assert "in 12,000 tokens" in text

        # Idle/ready Ollama node is not shown as active
        assert "[ollama-idle]" not in text

        # Completed request: start–stop + duration (without duplicated trailing duration)
        done_start = fmt_clock(now - 30.0 - 41.2)
        done_stop = fmt_clock(now - 30.0)
        assert f"{done_start}–{done_stop}" in text
        assert "41.2s" in text
        assert "done1111" in text
        assert "draft 75%" in text

        # Completed request with missing timestamp still shows duration
        assert "notime99" in text
        assert "9.5s" in text


def test_snapshot_is_busy_treats_ready_as_not_busy() -> None:
    url = "http://127.0.0.1:11434"
    assert not StrataSnapshot(url=url, live={"state": "idle"}, status={"busy": False}).is_busy
    assert not StrataSnapshot(url=url, live={"state": "ready", "phase": "loaded"}, status={"busy": False}).is_busy
    assert not StrataSnapshot(url=url, live={"state": "READY"}, status={}).is_busy
    assert StrataSnapshot(url=url, live={"state": "ready"}, status={"busy": True}).is_busy
    assert StrataSnapshot(url=url, live={"state": "generating"}, status={"busy": False}).is_busy
    assert StrataSnapshot(url=url, live={}, status={"busy": True}).is_busy
    assert not StrataSnapshot(url=url, live={}, status={}).is_busy


@pytest.mark.asyncio
async def test_ollama_ready_not_shown_as_busy_in_fleet_and_detail() -> None:
    from rich.console import Console

    s_ollama = StrataSnapshot(
        url="http://100.64.0.15:11434",
        server_name="ollama-ready",
        backend="ollama",
        capabilities={"model_residency"},
        connected=True,
        live={"state": "ready", "phase": "loaded", "queued": 0, "tok_s": 0.0},
        status={"busy": False},
        engine={
            "model": "qwen-test:latest",
            "version": "0.6.0",
            "loaded_models": 1,
            "size_bytes": 10 * 1024**3,
            "size_vram_bytes": 10 * 1024**3,
        },
    )
    s_idle = StrataSnapshot(
        url="http://100.64.0.16:11434",
        server_name="ollama-idle",
        backend="ollama",
        capabilities={"model_residency"},
        connected=True,
        live={"state": "idle", "phase": "", "queued": 0, "tok_s": 0.0},
        status={"busy": False},
        engine={"model": "idle (unloaded)", "version": "0.6.0", "loaded_models": 0},
    )
    app = StrataDashboardApp(
        servers=[
            ServerConfig(name=s_ollama.server_name, url=s_ollama.url, backend="ollama"),
            ServerConfig(name=s_idle.server_name, url=s_idle.url, backend="ollama"),
        ],
        interval=60.0,
    )

    async def fake_poll() -> list[StrataSnapshot]:
        return [s_ollama, s_idle]

    app._fleet.poll_all = fake_poll  # type: ignore[method-assign]
    async with app.run_test(size=(160, 44)) as pilot:
        await pilot.pause(0.15)
        console = Console(width=160, height=44, record=True)
        console.print(app.screen._compositor)
        fleet_text = console.export_text()

        assert "0 busy" in fleet_text
        assert "0 active" in fleet_text
        assert "READY" in fleet_text
        assert "BUSY" not in fleet_text
        assert "● ollama-ready ready" in fleet_text
        assert "⚡ ollama-ready" not in fleet_text
        assert "[ollama-ready]" not in fleet_text

        # Switch to node detail view
        await pilot.press("1")
        await pilot.pause(0.1)
        live_panel = app.query_one("#live-panel", LiveInferencePanel)
        rendered = live_panel.render().plain
        assert "● READY" in rendered
        assert "⚡ READY" not in rendered
        assert "—  tok/s" in rendered


def test_cli_fleet_once_shows_ollama_ready_not_busy(capsys: pytest.CaptureFixture[str]) -> None:
    from strata_tui.cli import _print_fleet_once

    s_ollama = StrataSnapshot(
        url="http://100.64.0.15:11434",
        server_name="ollama-ready",
        backend="ollama",
        connected=True,
        live={"state": "ready", "phase": "loaded", "queued": 0, "tok_s": 0.0},
        status={"busy": False},
        engine={"model": "qwen-test:latest"},
    )
    rc = _print_fleet_once([s_ollama])
    assert rc == 0
    out = capsys.readouterr().out
    assert "READY" in out
    assert "BUSY" not in out
