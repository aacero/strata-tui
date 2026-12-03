"""Async HTTP client and rolling history aggregator for single or multi-server Strata."""

from __future__ import annotations

import asyncio
import time
from collections import deque
from typing import Any

import httpx

from strata_tui.config import ServerConfig, infer_server_name
from strata_tui.hardware import is_local_url, read_sysfs_gpu
from strata_tui.models import (
    ActiveRequest,
    ActivityEvent,
    CompletedRequest,
    StrataSnapshot,
    SysfsGpuInfo,
)

MAX_HISTORY_POINTS = 90
MAX_REQUEST_HISTORY = 200
MAX_EVENTS = 200


class StrataPoller:
    """Polls one Strata server (plus optional local sysfs or remote gpu-agent)."""

    def __init__(
        self,
        url: str = "http://127.0.0.1:8081",
        *,
        name: str | None = None,
        timeout: float = 2.5,
        enable_sysfs: bool | None = None,
        gpu_agent_url: str | None = None,
        api_key: str | None = None,
        gpu_agent_token: str | None = None,
    ) -> None:
        self.url = url.rstrip("/")
        self.name = name or infer_server_name(self.url)
        self.timeout = timeout
        self.gpu_agent_url = gpu_agent_url.rstrip("/") if gpu_agent_url else None
        self.api_key = api_key
        self.gpu_agent_token = gpu_agent_token
        self.enable_sysfs = is_local_url(self.url) if enable_sysfs is None else enable_sysfs

        self._client: httpx.AsyncClient | None = None
        self._gpu_client: httpx.AsyncClient | None = None

        self._seeded_history = False
        self._hist_tok_s: deque[float] = deque(maxlen=MAX_HISTORY_POINTS)
        self._hist_prefill: deque[float] = deque(maxlen=MAX_HISTORY_POINTS)
        self._hist_gpu_util: deque[float] = deque(maxlen=MAX_HISTORY_POINTS)
        self._hist_gpu_temp: deque[float] = deque(maxlen=MAX_HISTORY_POINTS)
        self._hist_gpu_power: deque[float] = deque(maxlen=MAX_HISTORY_POINTS)
        self._hist_ram_gib: deque[float] = deque(maxlen=MAX_HISTORY_POINTS)
        self._hist_gtt_gib: deque[float] = deque(maxlen=MAX_HISTORY_POINTS)
        self._hist_cpu: deque[float] = deque(maxlen=MAX_HISTORY_POINTS)

        self._requests_by_id: dict[str, CompletedRequest] = {}
        self._events_by_seq: dict[int, ActivityEvent] = {}

    @classmethod
    def from_config(cls, cfg: ServerConfig, timeout: float = 2.5) -> StrataPoller:
        return cls(
            url=cfg.url,
            name=cfg.name,
            timeout=timeout,
            enable_sysfs=cfg.enable_sysfs,
            gpu_agent_url=cfg.gpu_agent,
            api_key=cfg.resolve_api_key(),
            gpu_agent_token=cfg.resolve_gpu_agent_token(),
        )

    async def __aenter__(self) -> StrataPoller:
        self._ensure_client()
        return self

    async def __aexit__(self, *_: Any) -> None:
        await self.close()

    def _ensure_client(self) -> httpx.AsyncClient:
        if self._client is None:
            headers = {}
            if self.api_key:
                headers["Authorization"] = f"Bearer {self.api_key}"
            self._client = httpx.AsyncClient(
                base_url=self.url,
                headers=headers,
                timeout=httpx.Timeout(self.timeout),
                limits=httpx.Limits(max_connections=8, max_keepalive_connections=4),
            )
        return self._client

    def _ensure_gpu_client(self) -> httpx.AsyncClient | None:
        if not self.gpu_agent_url:
            return None
        if self._gpu_client is None:
            headers = {}
            if self.gpu_agent_token:
                headers["Authorization"] = f"Bearer {self.gpu_agent_token}"
            self._gpu_client = httpx.AsyncClient(
                base_url=self.gpu_agent_url,
                headers=headers,
                timeout=httpx.Timeout(min(self.timeout, 1.5)),
                limits=httpx.Limits(max_connections=4, max_keepalive_connections=2),
            )
        return self._gpu_client

    async def close(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None
        if self._gpu_client is not None:
            await self._gpu_client.aclose()
            self._gpu_client = None

    async def _fetch_json(self, path: str) -> tuple[dict[str, Any] | None, str | None]:
        client = self._ensure_client()
        try:
            resp = await client.get(path)
            resp.raise_for_status()
            data = resp.json()
            if isinstance(data, dict):
                return data, None
            return None, f"{path}: unexpected JSON type"
        except httpx.HTTPError as exc:
            return None, f"{path}: {exc}"
        except ValueError as exc:
            return None, f"{path}: invalid JSON ({exc})"

    async def _fetch_gpu_agent(self) -> SysfsGpuInfo | None:
        client = self._ensure_gpu_client()
        if client is None:
            return None
        try:
            resp = await client.get("/gpu")
            resp.raise_for_status()
            data = resp.json()
            if isinstance(data, dict):
                return SysfsGpuInfo.from_dict(data)
        except (httpx.HTTPError, ValueError):
            return None
        return None

    async def poll(self) -> StrataSnapshot:
        """Fetch /metrics, /status, /v1/status, /v1/telemetry + gpu-agent or local sysfs."""
        t0 = time.monotonic()

        tasks: list[Any] = [
            self._fetch_json("/metrics"),
            self._fetch_json("/status"),
            self._fetch_json("/v1/status"),
            self._fetch_json("/v1/telemetry"),
        ]
        if self.gpu_agent_url:
            tasks.append(self._fetch_gpu_agent())

        results = await asyncio.gather(*tasks)
        latency_ms = (time.monotonic() - t0) * 1000.0
        now = time.time()

        (metrics, metrics_err), (status, status_err), (v1_status, _), (telemetry, _) = results[:4]

        sysfs_gpu: SysfsGpuInfo | None = None
        gpu_source = "strata"
        if self.gpu_agent_url:
            sysfs_gpu = results[4]
            if sysfs_gpu is not None:
                gpu_source = "gpu-agent"
        elif self.enable_sysfs:
            sysfs_gpu = read_sysfs_gpu()
            if sysfs_gpu is not None:
                gpu_source = "sysfs"

        snap = StrataSnapshot(
            url=self.url,
            server_name=self.name,
            gpu_source=gpu_source,
            sampled_at=now,
            poll_latency_ms=latency_ms,
            sysfs_gpu=sysfs_gpu,
        )

        if metrics is None and status is None and v1_status is None:
            snap.connected = False
            snap.error = metrics_err or status_err or "Cannot connect to Strata server"
            self._attach_buffers(snap)
            return snap

        snap.connected = True
        if metrics:
            snap.engine = metrics.get("engine") or {}
            snap.live = metrics.get("live") or {}
            snap.conversation_cache = metrics.get("conversation_cache") or {}
            snap.totals = metrics.get("totals") or {}
            snap.hardware = metrics.get("hardware") or {}
            snap.hardware_static = metrics.get("hardware_static") or {}

            self._merge_requests(metrics.get("requests") or [])
            self._update_histories(metrics, sysfs_gpu)

        if status:
            snap.status = status
        if v1_status:
            snap.v1_status = v1_status
        if telemetry:
            work = telemetry.get("work") or {}
            snap.work = work
            snap.active_requests = [
                ActiveRequest(
                    id=str(r.get("id", "?")),
                    state=str(r.get("state", "")),
                    queued_at=_f(r.get("queued_at")),
                    admitted_at=_f(r.get("admitted_at")),
                    prompt_tokens=_i(r.get("prompt_tokens")),
                    first_engine_token_s=_f(r.get("first_engine_token_s")),
                    generated=_i(r.get("generated")),
                    prompt_read=_i(r.get("prompt_read")),
                )
                for r in (work.get("requests") or [])
                if isinstance(r, dict)
            ]
            activity = telemetry.get("activity") or {}
            self._merge_events(activity.get("events") or [])

        self._attach_buffers(snap)
        return snap

    def _merge_requests(self, rows: list[Any]) -> None:
        for item in rows:
            if not isinstance(item, dict) or not item.get("id"):
                continue
            req = CompletedRequest.from_dict(item)
            self._requests_by_id[req.id] = req

        if len(self._requests_by_id) > MAX_REQUEST_HISTORY:
            ordered = sorted(
                self._requests_by_id.values(),
                key=lambda r: r.time,
                reverse=True,
            )[:MAX_REQUEST_HISTORY]
            self._requests_by_id = {r.id: r for r in ordered}

    def _merge_events(self, events: list[Any]) -> None:
        for ev in events:
            if not isinstance(ev, dict) or "seq" not in ev:
                continue
            seq = int(ev["seq"])
            self._events_by_seq[seq] = ActivityEvent(
                seq=seq,
                at=float(ev.get("at") or 0.0),
                request_id=str(ev.get("request_id") or ""),
                event=str(ev.get("event") or ""),
                outcome=ev.get("outcome"),
            )
        if len(self._events_by_seq) > MAX_EVENTS:
            keep = sorted(self._events_by_seq.keys())[-MAX_EVENTS:]
            self._events_by_seq = {k: self._events_by_seq[k] for k in keep}

    def _update_histories(self, metrics: dict[str, Any], sysfs_gpu: Any) -> None:
        hist = metrics.get("history") or {}
        hw = metrics.get("hardware") or {}
        live = metrics.get("live") or {}

        if not self._seeded_history and isinstance(hist, dict) and hist:
            self._seed_deque(self._hist_tok_s, hist.get("tok_s"))
            self._seed_deque(self._hist_prefill, hist.get("prefill_tok_s_mean"))
            self._seed_deque(self._hist_gpu_util, hist.get("gpu_util"))
            self._seed_deque(self._hist_gpu_temp, hist.get("gpu_temp"))
            self._seed_deque(self._hist_gpu_power, hist.get("gpu_power"))
            self._seed_deque(self._hist_cpu, hist.get("cpu"))
            ram_series = hist.get("ram_used")
            if isinstance(ram_series, list):
                for val in ram_series:
                    if val is not None:
                        self._hist_ram_gib.append(float(val) / (1024**3))
            self._seeded_history = True

        tok_s = _f(live.get("tok_s"))
        if tok_s is None:
            tok_s = _f(hw.get("tok_s")) or 0.0
        self._hist_tok_s.append(max(0.0, tok_s))

        prefill = _f(live.get("prefill_tok_s_mean")) or _f(hw.get("prefill_tok_s_mean")) or 0.0
        self._hist_prefill.append(max(0.0, prefill))

        gpu_util = (
            sysfs_gpu.gpu_busy_pct
            if (sysfs_gpu and sysfs_gpu.gpu_busy_pct is not None)
            else _f(hw.get("gpu_util"))
        )
        if gpu_util is not None:
            self._hist_gpu_util.append(max(0.0, gpu_util))

        gpu_temp = (
            sysfs_gpu.temp_c
            if (sysfs_gpu and sysfs_gpu.temp_c is not None)
            else _f(hw.get("gpu_temp"))
        )
        if gpu_temp is not None:
            self._hist_gpu_temp.append(max(0.0, gpu_temp))

        gpu_power = (
            sysfs_gpu.power_w
            if (sysfs_gpu and sysfs_gpu.power_w is not None)
            else _f(hw.get("gpu_power"))
        )
        if gpu_power is not None:
            self._hist_gpu_power.append(max(0.0, gpu_power))

        cpu = _f(hw.get("cpu"))
        if cpu is not None:
            self._hist_cpu.append(max(0.0, cpu))

        ram_used = _f(hw.get("ram_used"))
        if ram_used is not None:
            self._hist_ram_gib.append(ram_used / (1024**3))

        if sysfs_gpu and sysfs_gpu.gtt_used_bytes is not None:
            self._hist_gtt_gib.append(sysfs_gpu.gtt_used_bytes / (1024**3))

    def _seed_deque(self, target: deque[float], values: Any) -> None:
        if not isinstance(values, list):
            return
        for val in values:
            if val is not None:
                try:
                    target.append(max(0.0, float(val)))
                except (TypeError, ValueError):
                    pass

    def _attach_buffers(self, snap: StrataSnapshot) -> None:
        snap.completed_requests = sorted(
            self._requests_by_id.values(),
            key=lambda r: r.time,
            reverse=True,
        )
        snap.events = [
            self._events_by_seq[k] for k in sorted(self._events_by_seq.keys(), reverse=True)
        ]
        snap.hist_tok_s = list(self._hist_tok_s)
        snap.hist_prefill_tok_s = list(self._hist_prefill)
        snap.hist_gpu_util = list(self._hist_gpu_util)
        snap.hist_gpu_temp = list(self._hist_gpu_temp)
        snap.hist_gpu_power = list(self._hist_gpu_power)
        snap.hist_ram_gib = list(self._hist_ram_gib)
        snap.hist_gtt_gib = list(self._hist_gtt_gib)
        snap.hist_cpu = list(self._hist_cpu)


class FleetPoller:
    """Polls multiple Strata servers concurrently."""

    def __init__(self, servers: list[ServerConfig], timeout: float = 2.5) -> None:
        self.servers = servers
        self.pollers = [StrataPoller.from_config(cfg, timeout=timeout) for cfg in servers]

    async def __aenter__(self) -> FleetPoller:
        return self

    async def __aexit__(self, *_: Any) -> None:
        await self.close()

    async def poll_all(self) -> list[StrataSnapshot]:
        return list(await asyncio.gather(*(p.poll() for p in self.pollers)))

    async def close(self) -> None:
        await asyncio.gather(*(p.close() for p in self.pollers))


def _f(v: Any) -> float | None:
    if v is None:
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _i(v: Any) -> int | None:
    if v is None:
        return None
    try:
        return int(v)
    except (TypeError, ValueError):
        return None
