"""Simulated multi-server fleet poller for `strata-tui --demo` (zero infrastructure details)."""

from __future__ import annotations

import math
import time
from collections import deque

from strata_tui.config import ServerConfig
from strata_tui.models import (
    ActiveRequest,
    ActivityEvent,
    CompletedRequest,
    SlotInfo,
    StrataSnapshot,
    SysfsGpuInfo,
)

DEMO_SERVERS: list[ServerConfig] = [
    ServerConfig(
        name="strix-01",
        url="http://100.64.0.10:8081",
        backend="strata",
        gpu_agent="http://100.64.0.10:8089",
        enable_sysfs=False,
    ),
    ServerConfig(
        name="strix-02",
        url="http://100.64.0.11:8081",
        backend="strata",
        gpu_agent="http://100.64.0.11:8089",
        enable_sysfs=False,
    ),
    ServerConfig(
        name="llama-box",
        url="http://100.64.0.13:8081",
        backend="llamacpp",
        gpu_agent="http://100.64.0.13:8089",
        enable_sysfs=False,
    ),
    ServerConfig(
        name="rtx-workstation",
        url="http://100.64.0.12:8081",
        backend="strata",
        enable_sysfs=False,
    ),
]

_THINKING_CHUNKS = [
    "Comparing speculative draft depth spec=8 against unified LPDDR5x-8000 bandwidth limits. ",
    "With 24,576 MoE expert slots pinned resident in the 112 GiB GTT pool, zero experts spill over PCIe. ",
    "Conversation KV cache restores hit 83% of prompt tokens, cutting prefill latency from 8.4s down to 1.4s. ",
    "Draft acceptance with dflash2 is holding steady at ~73.5% across reasoning turns, keeping decode near 78 tok/s. ",
    "Now verifying int8 KV quantization overhead at 128K context window and checking slot eviction pressure...",
]

_ANSWERING_CHUNKS = [
    "Here is the tuning summary for your unified-memory cluster:\n",
    "1. Pin `resident_budget_gib = 55` so all active MoE experts remain in GTT with 0 file blobs.\n",
    "2. Keep `conversation_cache_slots = 12` (8 GiB) to maintain >80% prefix reuse across multi-turn agent loops.\n",
    "3. Enable `dflash2` with `--spec 8 --draft-conf 0.35` for ~2.1x effective decode speedup.",
]

_STRIX2_CHUNKS = [
    "Generating pytest fixtures for async HTTP retry backoff and connection pooling... ",
    "Adding edge-case tests for partial telemetry payloads, 503 recovery, and graceful timeout clamping. ",
    "All 14 async unit tests pass in 0.42s with zero leaked file descriptors.",
]

_RTX_CHUNKS = [
    '{"tool": "code_search", "query": "speculative_decode_accept_rate", "limit": 20} ',
    "Found 3 matches in engine/scheduler.cpp; summarizing acceptance window math...",
]


def _seed_wave(base: float, amp: float, count: int = 60, phase: float = 0.0) -> deque[float]:
    dq: deque[float] = deque(maxlen=90)
    for i in range(count):
        v = base + amp * math.sin(i * 0.24 + phase) + (amp * 0.28) * math.cos(i * 0.67 + phase)
        dq.append(round(max(0.0, v), 1))
    return dq


class DemoFleetPoller:
    """Drop-in replacement for FleetPoller producing realistic animated demo snapshots."""

    def __init__(self, servers: list[ServerConfig] | None = None) -> None:
        self.servers = servers or list(DEMO_SERVERS)
        self._tick = 0
        self._boot = time.time() - 18_420.0
        self._seq = 910

        # Per-node rolling sparkline buffers
        self._s1_tok = _seed_wave(74.0, 11.0, 60, 0.2)
        self._s1_gpu = _seed_wave(98.0, 2.0, 60, 0.5)
        self._s1_pwr = _seed_wave(118.5, 4.0, 60, 0.9)
        self._s1_tmp = _seed_wave(70.8, 1.5, 60, 0.3)
        self._s1_gtt = _seed_wave(70.2, 0.3, 60, 0.0)
        self._s1_ram = _seed_wave(109.6, 0.4, 60, 0.0)

        self._s2_tok = _seed_wave(82.0, 9.0, 60, 1.4)
        self._s2_gpu = _seed_wave(96.0, 3.0, 60, 1.1)
        self._s2_pwr = _seed_wave(114.0, 5.0, 60, 0.4)
        self._s2_tmp = _seed_wave(68.2, 1.4, 60, 0.7)
        self._s2_gtt = _seed_wave(70.2, 0.2, 60, 0.0)
        self._s2_ram = _seed_wave(104.2, 0.4, 60, 0.0)

        self._rtx_tok = _seed_wave(52.0, 52.0, 60, 2.1)
        self._rtx_gpu = _seed_wave(45.0, 44.0, 60, 2.1)
        self._rtx_pwr = _seed_wave(170.0, 145.0, 60, 2.1)
        self._rtx_tmp = _seed_wave(51.0, 14.0, 60, 2.1)
        self._rtx_ram = _seed_wave(29.0, 0.3, 60, 0.0)

        self._llama_tok = _seed_wave(68.0, 12.0, 60, 0.9)
        self._llama_gpu = _seed_wave(92.0, 6.0, 60, 1.3)
        self._llama_pwr = _seed_wave(94.0, 14.0, 60, 0.8)
        self._llama_tmp = _seed_wave(64.0, 2.0, 60, 0.5)
        self._llama_gtt = _seed_wave(36.9, 0.2, 60, 0.0)
        self._llama_ram = _seed_wave(68.4, 0.3, 60, 0.0)

        now = time.time()
        self._s1_completed: list[CompletedRequest] = [
            CompletedRequest.from_dict(
                {
                    "id": "e804fe566d14",
                    "time": now - 28,
                    "duration_s": 41.2,
                    "finish": "stop",
                    "prompt_tokens": 11240,
                    "reused": 9100,
                    "output_tokens": 3180,
                    "first_engine_token_s": 1.65,
                    "prompt_read": 2140,
                    "prompt_ms": 1720.0,
                    "decode_ms": 39400.0,
                    "decode_tok_s": 80.7,
                    "drafts_offered": 3690,
                    "drafts_accepted": 2730,
                }
            ),
            CompletedRequest.from_dict(
                {
                    "id": "f219ab780e31",
                    "time": now - 95,
                    "duration_s": 18.9,
                    "finish": "tool_calls",
                    "prompt_tokens": 8410,
                    "reused": 8100,
                    "output_tokens": 1410,
                    "first_engine_token_s": 0.42,
                    "prompt_read": 310,
                    "prompt_ms": 340.0,
                    "decode_ms": 18500.0,
                    "decode_tok_s": 76.2,
                    "drafts_offered": 1680,
                    "drafts_accepted": 1226,
                }
            ),
            CompletedRequest.from_dict(
                {
                    "id": "d401bc339a20",
                    "time": now - 162,
                    "duration_s": 54.6,
                    "finish": "stop",
                    "prompt_tokens": 14820,
                    "reused": 4800,
                    "output_tokens": 3890,
                    "first_engine_token_s": 8.91,
                    "prompt_read": 10020,
                    "prompt_ms": 8410.0,
                    "decode_ms": 46100.0,
                    "decode_tok_s": 84.4,
                    "drafts_offered": 4410,
                    "drafts_accepted": 3352,
                }
            ),
            CompletedRequest.from_dict(
                {
                    "id": "9a77e1204c55",
                    "time": now - 240,
                    "duration_s": 26.1,
                    "finish": "stop",
                    "prompt_tokens": 6250,
                    "reused": 5920,
                    "output_tokens": 1920,
                    "first_engine_token_s": 0.51,
                    "prompt_read": 330,
                    "prompt_ms": 420.0,
                    "decode_ms": 25600.0,
                    "decode_tok_s": 75.0,
                    "drafts_offered": 2290,
                    "drafts_accepted": 1649,
                }
            ),
        ]
        self._s2_completed: list[CompletedRequest] = [
            CompletedRequest.from_dict(
                {
                    "id": "7c11da920f88",
                    "time": now - 42,
                    "duration_s": 32.4,
                    "finish": "stop",
                    "prompt_tokens": 7800,
                    "reused": 6200,
                    "output_tokens": 2540,
                    "first_engine_token_s": 1.18,
                    "prompt_read": 1600,
                    "prompt_ms": 1220.0,
                    "decode_ms": 30900.0,
                    "decode_tok_s": 82.1,
                    "drafts_offered": 2910,
                    "drafts_accepted": 2182,
                }
            ),
        ]
        self._rtx_completed: list[CompletedRequest] = [
            CompletedRequest.from_dict(
                {
                    "id": "4e09ac512b77",
                    "time": now - 110,
                    "duration_s": 14.2,
                    "finish": "stop",
                    "prompt_tokens": 4200,
                    "reused": 3100,
                    "output_tokens": 1590,
                    "first_engine_token_s": 0.44,
                    "prompt_read": 1100,
                    "prompt_ms": 456.0,
                    "decode_ms": 13430.0,
                    "decode_tok_s": 118.4,
                    "drafts_offered": 1820,
                    "drafts_accepted": 1365,
                }
            ),
        ]
        self._llama_completed: list[CompletedRequest] = [
            CompletedRequest.from_dict(
                {
                    "id": "s0:84210",
                    "time": now - 22,
                    "duration_s": 31.6,
                    "finish": "stop",
                    "prompt_tokens": 16420,
                    "reused": 11200,
                    "output_tokens": 1480,
                    "first_engine_token_s": 1.12,
                    "prompt_read": 5220,
                    "decode_ms": 30480.0,
                    "decode_tok_s": 48.6,
                }
            ),
            CompletedRequest.from_dict(
                {
                    "id": "s1:84195",
                    "time": now - 84,
                    "duration_s": 19.4,
                    "finish": "stop",
                    "prompt_tokens": 6120,
                    "reused": 4300,
                    "output_tokens": 890,
                    "first_engine_token_s": 0.85,
                    "prompt_read": 1820,
                    "decode_ms": 18550.0,
                    "decode_tok_s": 48.0,
                }
            ),
        ]
        self._events: deque[ActivityEvent] = deque(
            [
                ActivityEvent(seq=910, at=now - 14.6, request_id="a94c21e08f12", event="first_token"),
                ActivityEvent(seq=909, at=now - 16.0, request_id="a94c21e08f12", event="admitted"),
                ActivityEvent(seq=908, at=now - 16.1, request_id="a94c21e08f12", event="queued"),
                ActivityEvent(
                    seq=907,
                    at=now - 28.0,
                    request_id="e804fe566d14",
                    event="finished",
                    outcome="stop",
                ),
            ],
            maxlen=60,
        )

    async def __aenter__(self) -> DemoFleetPoller:
        return self

    async def __aexit__(self, *_: object) -> None:
        return None

    async def close(self) -> None:
        return None

    async def poll_all(self) -> list[StrataSnapshot]:
        t = self._tick
        self._tick += 1
        now = time.time()

        # --- Node 1: strix-01 (thinking -> answering cycle) ---
        cycle = t % 28
        in_thinking = cycle < 16
        phase1 = "thinking" if in_thinking else "answering"
        tok1 = round(76.0 + 7.5 * math.sin(t * 0.45) + 2.5 * math.cos(t * 1.1), 1)
        gpu1 = round(97.0 + 3.0 * (0.5 + 0.5 * math.sin(t * 0.7)), 0)
        pwr1 = round(118.0 + 4.5 * math.sin(t * 0.5), 1)
        tmp1 = round(70.5 + 1.8 * math.sin(t * 0.3), 1)
        sclk1 = round(2880.0 + 20.0 * math.sin(t * 0.6), 0)
        gen1 = 980 + cycle * 76
        elapsed1 = 12.4 + cycle * 1.0

        full_text1 = "".join(_THINKING_CHUNKS if in_thinking else _ANSWERING_CHUNKS)
        visible_chars1 = min(len(full_text1), 110 + (cycle if in_thinking else cycle - 16) * 28)
        tail1 = full_text1[:visible_chars1]

        self._s1_tok.append(tok1)
        self._s1_gpu.append(gpu1)
        self._s1_pwr.append(pwr1)
        self._s1_tmp.append(tmp1)
        self._s1_gtt.append(round(70.2 + 0.15 * math.sin(t * 0.2), 2))
        self._s1_ram.append(round(109.6 + 0.25 * math.sin(t * 0.25), 2))

        if t > 0 and cycle == 0:
            self._seq += 1
            req_id = f"demo{t:04x}a1b2"
            self._s1_completed.insert(
                0,
                CompletedRequest.from_dict(
                    {
                        "id": req_id,
                        "time": now - 1.0,
                        "duration_s": 39.8,
                        "finish": "stop",
                        "prompt_tokens": 9420,
                        "reused": 7680,
                        "output_tokens": 3040,
                        "first_engine_token_s": 1.38,
                        "prompt_read": 1740,
                        "prompt_ms": 1450.0,
                        "decode_ms": 38300.0,
                        "decode_tok_s": tok1,
                        "drafts_offered": 3520,
                        "drafts_accepted": 2605,
                    }
                ),
            )
            self._events.appendleft(
                ActivityEvent(
                    seq=self._seq,
                    at=now,
                    request_id=req_id,
                    event="finished",
                    outcome="stop",
                )
            )

        s1 = StrataSnapshot(
            url="http://100.64.0.10:8081",
            server_name="strix-01",
            gpu_source="gpu-agent",
            connected=True,
            sampled_at=now,
            poll_latency_ms=4.6,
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
                "phase": phase1,
                "queued": 2,
                "prompt_tokens": 9420,
                "reused": 7680,
                "generated": gen1,
                "max_tokens": 64000,
                "elapsed_s": elapsed1,
                "tok_s": tok1,
                "tok_s_mean": 73.8,
                "prefill_tok_s_mean": 1185.0,
            },
            status={
                "busy": True,
                "phase": phase1,
                "thinking_budget": 2048,
                "tail": tail1,
                "reasoning_recoveries": 0,
            },
            v1_status={
                "uptime_s": int(now - self._boot),
                "model": "qwen3.8-flash-next-unsloth-ud-iq4_xs",
            },
            conversation_cache={
                "enabled": True,
                "slots": 12,
                "parked": 10,
                "budget_mib": 8192,
                "bytes": int(5.9 * (1024**3)),
                "parks": 194 + (t // 10),
                "restores": 152 + (t // 10),
                "evictions": 31,
                "refused_total": 1,
                "requests": 248 + (t // 28),
                "requests_reused": 231 + (t // 28),
                "prompt_tokens": 3_140_000 + t * 120,
                "reused_tokens": 2_610_000 + t * 100,
            },
            totals={
                "requests": 248 + (t // 28),
                "prompt_tokens": 3_140_000 + t * 120,
                "reused": 2_610_000 + t * 100,
                "output_tokens": 462_800 + t * 76,
                "decode_ms": 6_080_000.0 + t * 1000.0,
                "drafts_offered": 512_400 + t * 88,
                "drafts_accepted": 374_050 + t * 65,
            },
            hardware={
                "gpu_util": gpu1,
                "gpu_temp": tmp1,
                "gpu_power": pwr1,
                "gpu_pcie_gen": 4,
                "gpu_pcie_width": 16,
                "cpu": round(7.8 + 1.4 * math.sin(t * 0.5), 1),
                "ram_used": int(self._s1_ram[-1] * (1024**3)),
                "ram_total": int(122.8 * (1024**3)),
                "disk_read_mb": 0.0,
                "disk_write_mb": 0.3,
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
                gtt_used_bytes=int(self._s1_gtt[-1] * (1024**3)),
                gtt_total_bytes=int(112.0 * (1024**3)),
                vram_used_bytes=int(172 * (1024**2)),
                vram_total_bytes=int(512 * (1024**2)),
                gpu_busy_pct=gpu1,
                temp_c=tmp1,
                power_w=pwr1,
                sclk_mhz=sclk1,
            ),
            active_requests=[
                ActiveRequest(
                    id="a94c21e08f12",
                    state="admitted",
                    queued_at=now - elapsed1 - 1.4,
                    admitted_at=now - elapsed1,
                    prompt_tokens=9420,
                    first_engine_token_s=1.42,
                ),
                ActiveRequest(
                    id="b71f09d44c81",
                    state="queued",
                    queued_at=now - 6.2,
                    prompt_tokens=6120,
                ),
                ActiveRequest(
                    id="c38e52a19b04",
                    state="queued",
                    queued_at=now - 2.1,
                    prompt_tokens=12400,
                ),
            ],
            completed_requests=list(self._s1_completed),
            events=list(self._events),
            hist_tok_s=list(self._s1_tok),
            hist_gpu_util=list(self._s1_gpu),
            hist_gpu_power=list(self._s1_pwr),
            hist_gpu_temp=list(self._s1_tmp),
            hist_gtt_gib=list(self._s1_gtt),
            hist_ram_gib=list(self._s1_ram),
        )

        # --- Node 2: strix-02 (steady answering) ---
        tok2 = round(84.0 + 6.5 * math.cos(t * 0.4), 1)
        gpu2 = round(95.0 + 4.0 * (0.5 + 0.5 * math.cos(t * 0.5)), 0)
        pwr2 = round(113.5 + 4.2 * math.cos(t * 0.45), 1)
        tmp2 = round(68.0 + 1.5 * math.cos(t * 0.35), 1)
        self._s2_tok.append(tok2)
        self._s2_gpu.append(gpu2)
        self._s2_pwr.append(pwr2)
        self._s2_tmp.append(tmp2)
        self._s2_gtt.append(70.2)
        self._s2_ram.append(104.2)

        full_text2 = "".join(_STRIX2_CHUNKS)
        tail2 = full_text2[: min(len(full_text2), 85 + (t % 12) * 20)]
        elapsed2 = 8.0 + (t % 20)

        s2 = StrataSnapshot(
            url="http://100.64.0.11:8081",
            server_name="strix-02",
            gpu_source="gpu-agent",
            connected=True,
            sampled_at=now,
            poll_latency_ms=5.9,
            engine=dict(s1.engine),
            live={
                "state": "generating",
                "phase": "answering",
                "queued": 0,
                "prompt_tokens": 6840,
                "reused": 5400,
                "generated": 640 + (t % 20) * 82,
                "max_tokens": 32768,
                "elapsed_s": elapsed2,
                "tok_s": tok2,
                "tok_s_mean": 79.5,
                "prefill_tok_s_mean": 1310.0,
            },
            status={"busy": True, "phase": "answering", "tail": tail2},
            v1_status={
                "uptime_s": int(now - self._boot) + 75_800,
                "model": "qwen3.8-flash-next-unsloth-ud-iq4_xs",
            },
            conversation_cache={
                "enabled": True,
                "slots": 12,
                "parked": 9,
                "budget_mib": 8192,
                "bytes": int(4.8 * (1024**3)),
                "parks": 120,
                "restores": 98,
                "evictions": 12,
                "refused_total": 0,
                "requests": 164,
                "requests_reused": 149,
                "prompt_tokens": 1_820_000,
                "reused_tokens": 1_490_000,
            },
            totals={
                "requests": 164,
                "prompt_tokens": 1_820_000,
                "output_tokens": 312_000 + t * 82,
                "decode_ms": 3_920_000.0 + t * 1000.0,
                "drafts_offered": 348_000 + t * 94,
                "drafts_accepted": 257_500 + t * 70,
            },
            hardware={
                "gpu_util": gpu2,
                "gpu_temp": tmp2,
                "gpu_power": pwr2,
                "gpu_pcie_gen": 4,
                "gpu_pcie_width": 16,
                "cpu": 6.1,
                "ram_used": int(104.2 * (1024**3)),
                "ram_total": int(122.8 * (1024**3)),
                "disk_read_mb": 0.0,
                "disk_write_mb": 0.1,
            },
            hardware_static=dict(s1.hardware_static),
            sysfs_gpu=SysfsGpuInfo(
                card="card0",
                gtt_used_bytes=int(70.2 * (1024**3)),
                gtt_total_bytes=int(112.0 * (1024**3)),
                vram_used_bytes=int(202 * (1024**2)),
                vram_total_bytes=int(1024 * (1024**2)),
                gpu_busy_pct=gpu2,
                temp_c=tmp2,
                power_w=pwr2,
                sclk_mhz=2890.0,
            ),
            active_requests=[
                ActiveRequest(
                    id="51be84c90d2a",
                    state="admitted",
                    queued_at=now - elapsed2 - 0.6,
                    admitted_at=now - elapsed2,
                    prompt_tokens=6840,
                    first_engine_token_s=0.92,
                )
            ],
            completed_requests=list(self._s2_completed),
            hist_tok_s=list(self._s2_tok),
            hist_gpu_util=list(self._s2_gpu),
            hist_gpu_power=list(self._s2_pwr),
            hist_gpu_temp=list(self._s2_tmp),
            hist_gtt_gib=list(self._s2_gtt),
            hist_ram_gib=list(self._s2_ram),
        )

        # --- Node 3: llama-box (llama.cpp Vulkan RADV, 2/4 slots active) ---
        ltok = round(74.0 + 7.5 * math.sin(t * 0.45), 1)
        lgpu = round(93.0 + 5.0 * math.sin(t * 0.3), 1)
        lpwr = round(96.0 + 10.0 * math.sin(t * 0.35), 1)
        ltmp = round(65.0 + 1.8 * math.sin(t * 0.25), 1)
        self._llama_tok.append(ltok)
        self._llama_gpu.append(lgpu)
        self._llama_pwr.append(lpwr)
        self._llama_tmp.append(ltmp)
        self._llama_gtt.append(36.9)
        self._llama_ram.append(68.4)

        llama_slots = [
            SlotInfo(
                id=0,
                n_ctx=262144,
                is_processing=True,
                id_task=84301,
                prompt_tokens=18400,
                prompt_processed=6200,
                prompt_cached=12200,
                decoded=620 + (t % 18) * 38,
            ),
            SlotInfo(
                id=1,
                n_ctx=262144,
                is_processing=True,
                id_task=84304,
                prompt_tokens=9450,
                prompt_processed=4100,
                prompt_cached=5350,
                decoded=210 + (t % 15) * 34,
            ),
            SlotInfo(id=2, n_ctx=262144, is_processing=False),
            SlotInfo(id=3, n_ctx=262144, is_processing=False),
        ]

        elapsed_llama_s0 = 14.2 + (t % 18)
        elapsed_llama_s1 = 7.1 + (t % 15)

        s_llama = StrataSnapshot(
            url="http://100.64.0.13:8081",
            server_name="llama-box",
            backend="llamacpp",
            capabilities={"slots", "prompt_cache", "prometheus_metrics"},
            gpu_source="gpu-agent",
            connected=True,
            sampled_at=now,
            poll_latency_ms=4.8,
            engine={
                "model": "qwen4-35b-a3b-q6_k",
                "version": "b13112",
                "max_context": 262144,
                "kv": "Q6_K",
                "drafting": "none",
                "total_slots": 4,
                "active_slots": 2,
                "modalities": ["vision", "video"],
                "metrics_enabled": True,
            },
            live={
                "state": "generating",
                "phase": "generating",
                "queued": 0,
                "tok_s": ltok,
                "tok_s_mean": 71.4,
                "prefill_tok_s_mean": 1140.0,
                "prompt_tokens": 27850,
                "reused": 17550,
                "generated": llama_slots[0].decoded + llama_slots[1].decoded,
                "elapsed_s": elapsed_llama_s0,
            },
            status={"busy": True, "phase": "generating"},
            v1_status={"model": "qwen4-35b-a3b-q6_k", "engine": "b13112"},
            conversation_cache={
                "enabled": True,
                "slots": 4,
                "parked": 2,
                "prompt_tokens": 1_240_000,
                "reused_tokens": 868_000,
                "busy_slots_per_decode": 1.84,
                "n_tokens_max": 86350,
            },
            totals={
                "requests": 142,
                "prompt_tokens": 1_240_000,
                "reused": 868_000,
                "output_tokens": 194_200 + t * 72,
                "decode_ms": 2_720_000.0,
            },
            hardware={
                "gpu_util": lgpu,
                "gpu_temp": ltmp,
                "gpu_power": lpwr,
                "gpu_pcie_gen": 4,
                "gpu_pcie_width": 16,
                "cpu": 9.4,
                "ram_used": int(68.4 * (1024**3)),
                "ram_total": int(122.2 * (1024**3)),
                "disk_read_mb": 0.0,
                "disk_write_mb": 0.1,
            },
            hardware_static=dict(s1.hardware_static),
            sysfs_gpu=SysfsGpuInfo(
                card="card1",
                gtt_used_bytes=int(36.9 * (1024**3)),
                gtt_total_bytes=int(112.0 * (1024**3)),
                vram_used_bytes=int(180 * (1024**2)),
                vram_total_bytes=int(512 * (1024**2)),
                gpu_busy_pct=lgpu,
                temp_c=ltmp,
                power_w=lpwr,
                sclk_mhz=2750.0,
            ),
            slots=llama_slots,
            active_requests=[
                ActiveRequest(
                    id=f"s0:{llama_slots[0].id_task}",
                    state="admitted",
                    queued_at=now - elapsed_llama_s0 - 0.2,
                    admitted_at=now - elapsed_llama_s0,
                    prompt_tokens=llama_slots[0].prompt_tokens,
                    first_engine_token_s=0.95,
                    generated=llama_slots[0].decoded,
                    prompt_read=llama_slots[0].prompt_processed,
                ),
                ActiveRequest(
                    id=f"s1:{llama_slots[1].id_task}",
                    state="admitted",
                    queued_at=now - elapsed_llama_s1 - 0.2,
                    admitted_at=now - elapsed_llama_s1,
                    prompt_tokens=llama_slots[1].prompt_tokens,
                    first_engine_token_s=0.78,
                    generated=llama_slots[1].decoded,
                    prompt_read=llama_slots[1].prompt_processed,
                ),
            ],
            completed_requests=list(self._llama_completed),
            hist_tok_s=list(self._llama_tok),
            hist_gpu_util=list(self._llama_gpu),
            hist_gpu_power=list(self._llama_pwr),
            hist_gpu_temp=list(self._llama_tmp),
            hist_gtt_gib=list(self._llama_gtt),
            hist_ram_gib=list(self._llama_ram),
        )

        # --- Node 4: rtx-workstation (discrete 4090, alternates bursts and idle) ---
        rtx_busy = (t % 14) >= 6
        tok3 = round(116.0 + 8.0 * math.sin(t * 0.8), 1) if rtx_busy else 0.0
        gpu3 = 94.0 if rtx_busy else 2.0
        pwr3 = round(332.0 + 14.0 * math.sin(t * 0.6), 1) if rtx_busy else 24.5
        tmp3 = round(65.0 + 2.0 * math.sin(t * 0.5), 1) if rtx_busy else 38.0
        self._rtx_tok.append(tok3)
        self._rtx_gpu.append(gpu3)
        self._rtx_pwr.append(pwr3)
        self._rtx_tmp.append(tmp3)
        self._rtx_ram.append(29.0)

        rtx_tail = "".join(_RTX_CHUNKS) if rtx_busy else ""
        elapsed3 = float((t % 8) + 1)

        s3 = StrataSnapshot(
            url="http://100.64.0.12:8081",
            server_name="rtx-workstation",
            gpu_source="strata",
            connected=True,
            sampled_at=now,
            poll_latency_ms=3.1,
            engine={
                "model": "qwen3.6-35b-a3b-ud-q4_k_xl",
                "version": "0.1.63",
                "max_context": 65536,
                "kv": "int8",
                "drafting": "dflash2",
                "spec": 6,
                "mtp_max": 6,
                "lookup": 3,
                "expert_slots": 8192,
                "expert_cache_mib": 18432,
                "pool_workers": 12,
                "vram_free_mib": 4608,
            },
            live={
                "state": "generating" if rtx_busy else "idle",
                "phase": "answering" if rtx_busy else "",
                "queued": 0,
                "prompt_tokens": 4200 if rtx_busy else None,
                "reused": 3100 if rtx_busy else None,
                "generated": (t % 8) * 115 if rtx_busy else None,
                "max_tokens": 16384 if rtx_busy else None,
                "elapsed_s": elapsed3 if rtx_busy else None,
                "tok_s": tok3,
                "tok_s_mean": 114.8,
                "prefill_tok_s_mean": 2410.0,
            },
            status={
                "busy": rtx_busy,
                "phase": "answering" if rtx_busy else "",
                "tool": "code_search" if rtx_busy else None,
                "tail": rtx_tail,
            },
            v1_status={
                "uptime_s": int(now - self._boot) + 32_780,
                "model": "qwen3.6-35b-a3b-ud-q4_k_xl",
            },
            conversation_cache={
                "enabled": True,
                "slots": 8,
                "parked": 4,
                "budget_mib": 4096,
                "bytes": int(1.9 * (1024**3)),
                "parks": 64,
                "restores": 51,
                "evictions": 4,
                "refused_total": 0,
                "requests": 89,
                "requests_reused": 76,
                "prompt_tokens": 640_000,
                "reused_tokens": 495_000,
            },
            totals={
                "requests": 89,
                "prompt_tokens": 640_000,
                "output_tokens": 118_400 + (t * 45 if rtx_busy else 0),
                "decode_ms": 1_030_000.0,
                "drafts_offered": 131_000,
                "drafts_accepted": 96_900,
            },
            hardware={
                "gpu_util": gpu3,
                "gpu_temp": tmp3,
                "gpu_power": pwr3,
                "gpu_power_limit": 450.0,
                "gpu_mem_used": int(19.4 * (1024**3)),
                "gpu_mem_total": int(24.0 * (1024**3)),
                "gpu_pcie_gen": 4,
                "gpu_pcie_width": 16,
                "cpu": 11.2 if rtx_busy else 3.4,
                "ram_used": int(29.0 * (1024**3)),
                "ram_total": int(64.0 * (1024**3)),
                "disk_read_mb": 0.0,
                "disk_write_mb": 0.0,
            },
            hardware_static={
                "gpu_name": "NVIDIA GeForce RTX 4090",
                "cpu_name": "AMD Ryzen 9 7950X",
                "cores": 16,
                "threads": 32,
            },
            active_requests=(
                [
                    ActiveRequest(
                        id="c09d44e12f70",
                        state="admitted",
                        queued_at=now - elapsed3 - 0.4,
                        admitted_at=now - elapsed3,
                        prompt_tokens=4200,
                        first_engine_token_s=0.41,
                    )
                ]
                if rtx_busy
                else []
            ),
            completed_requests=list(self._rtx_completed),
            hist_tok_s=list(self._rtx_tok),
            hist_gpu_util=list(self._rtx_gpu),
            hist_gpu_power=list(self._rtx_pwr),
            hist_gpu_temp=list(self._rtx_tmp),
            hist_ram_gib=list(self._rtx_ram),
        )

        return [s1, s2, s_llama, s3]
