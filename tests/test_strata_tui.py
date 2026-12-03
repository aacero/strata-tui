"""Tests for strata-tui data layer, sysfs reader, and Textual dashboard."""

from __future__ import annotations

import threading
from pathlib import Path

import httpx
import pytest

from strata_tui.agent import create_gpu_agent_server
from strata_tui.app import StrataDashboardApp
from strata_tui.client import StrataPoller
from strata_tui.config import ServerConfig, load_toml_config, parse_server_spec
from strata_tui.hardware import is_local_url, read_sysfs_gpu
from strata_tui.modals import EventsModal, HelpModal, RequestDetailModal
from strata_tui.models import (
    ActiveRequest,
    ActivityEvent,
    CompletedRequest,
    StrataSnapshot,
    SysfsGpuInfo,
    fmt_bytes_gib,
    fmt_compact_int,
    fmt_duration,
    render_bar,
)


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
        "alpaca=http://100.64.0.10:8081,gpu=http://100.64.0.10:8089,key=MY_KEY"
    )
    assert s1.name == "alpaca"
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
name = "alpaca"
url = "http://100.64.0.10:8081/"
gpu_agent = "http://100.64.0.10:8089/"

[[servers]]
name = "pelican"
url = "http://100.64.0.11:8081"
""",
        encoding="utf-8",
    )
    cfg = load_toml_config(cfg_path)
    assert cfg.interval == 2.0
    assert [s.name for s in cfg.servers] == ["alpaca", "pelican"]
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
    finally:
        httpd.shutdown()
        httpd.server_close()


@pytest.mark.asyncio
async def test_multi_server_fleet_navigation() -> None:
    servers = [
        ServerConfig(name="alpaca", url="http://100.64.0.10:8081", gpu_agent="http://100.64.0.10:8089"),
        ServerConfig(name="pelican", url="http://100.64.0.11:8081"),
    ]
    app = StrataDashboardApp(servers=servers, interval=60.0)

    s1 = _sample_snapshot()
    s1.server_name = "alpaca"
    s1.gpu_source = "gpu-agent"

    s2 = StrataSnapshot(
        url="http://100.64.0.11:8081",
        server_name="pelican",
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

        # Enter on row 0 drills into alpaca
        await pilot.press("enter")
        await pilot.pause(0.05)
        assert app._selected == 0
        assert app.query_one("#fleet-view").has_class("hidden")
        assert not app.query_one("#main-scroll").has_class("hidden")

        # '2' jumps to pelican, ']' wraps back to fleet
        await pilot.press("2")
        assert app._selected == 1
        await pilot.press("]")
        assert app._selected is None

        # '1' jumps to alpaca, '0' returns to fleet
        await pilot.press("1")
        assert app._selected == 0
        await pilot.press("0")
        assert app._selected is None

        # Tab / Shift+Tab / '/' cycle views cleanly
        await pilot.press("tab")
        assert app._selected == 0
        await pilot.press("slash")
        assert app._selected == 1
        await pilot.press("shift+tab")
        assert app._selected == 0
        await pilot.press("shift+tab")
        assert app._selected is None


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
        await pilot.pause(0.15)
        assert app._demo is True
        assert app._selected is None
        assert len(app._snapshots) == 3
        assert [s.server_name for s in app._snapshots] == [
            "strix-01",
            "strix-02",
            "rtx-workstation",
        ]

        # Navigate into node 1 and verify live simulated state
        await pilot.press("enter")
        await pilot.pause(0.05)
        assert app._selected == 0
        await pilot.press("tab")
        await pilot.pause(0.05)
        assert app._selected == 1
        await pilot.press("tab")
        await pilot.pause(0.05)
        assert app._selected == 2
