"""Async HTTP client, backend adapters (Strata, llama.cpp, vLLM, Ollama), and history aggregator."""

from __future__ import annotations

import asyncio
import re
import time
from collections import deque
from typing import Any

import httpx

from strata_tui.config import ServerConfig, infer_server_name, normalize_backend
from strata_tui.hardware import is_local_url, read_local_hardware
from strata_tui.models import (
    STRATA_DEFAULT_CAPS,
    ActiveRequest,
    ActivityEvent,
    CompletedRequest,
    JobRecord,
    SlotInfo,
    StrataSnapshot,
    SysfsGpuInfo,
)

MAX_HISTORY_POINTS = 90
MAX_REQUEST_HISTORY = 200
MAX_EVENTS = 200
STATIC_META_TTL_S = 60.0

_PROM_LINE_RE = re.compile(
    r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{[^}]*\})?\s+([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?|[+-]?[Ii]nf|[Nn]a[Nn])(?:\s+\d+)?$"
)


def parse_prometheus_metrics(text: str) -> dict[str, float]:
    """Parse Prometheus text exposition format into a {metric_name: sum_value} dict."""
    metrics: dict[str, float] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        m = _PROM_LINE_RE.match(line)
        if not m:
            continue
        name, val_str = m.group(1), m.group(2)
        try:
            val = float(val_str)
        except ValueError:
            continue
        if val != val:  # NaN
            continue
        # Sum labeled series if the same base metric appears multiple times
        metrics[name] = metrics.get(name, 0.0) + val
    return metrics


class StrataPoller:
    """Polls one inference server (Strata, llama.cpp, vLLM/SGLang, or Ollama) + hardware telemetry."""

    def __init__(
        self,
        url: str = "http://127.0.0.1:8081",
        *,
        name: str | None = None,
        backend: str = "auto",
        timeout: float = 2.5,
        enable_sysfs: bool | None = None,
        gpu_agent_url: str | None = None,
        api_key: str | None = None,
        gpu_agent_token: str | None = None,
        jobs_url: str | None = None,
        jobs_token: str | None = None,
    ) -> None:
        self.url = url.rstrip("/")
        self.name = name or infer_server_name(self.url)
        self.configured_backend = normalize_backend(backend)
        self.resolved_backend: str | None = (
            None if self.configured_backend == "auto" else self.configured_backend
        )
        self.timeout = timeout
        self.gpu_agent_url = gpu_agent_url.rstrip("/") if gpu_agent_url else None
        self.api_key = api_key
        self.gpu_agent_token = gpu_agent_token
        self.jobs_url = jobs_url.rstrip("/") if jobs_url else None
        self.jobs_token = jobs_token
        self.enable_sysfs = is_local_url(self.url) if enable_sysfs is None else enable_sysfs
        self.meta_ttl_s = STATIC_META_TTL_S

        self._client: httpx.AsyncClient | None = None
        self._gpu_client: httpx.AsyncClient | None = None
        self._jobs_client: httpx.AsyncClient | None = None
        self._jobs_probe_backoff_until: float = 0.0
        self._jobs_detected: bool = False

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

        # State for client-side delta rates & slot completion synthesis (llama.cpp / vLLM)
        self._prev_poll_mono: float | None = None
        self._prev_prom_counters: dict[str, float] = {}
        self._llama_active_slots: dict[int, dict[str, Any]] = {}
        self._llama_obs_requests: int = 0
        self._llama_obs_prompt_tok: int = 0
        self._llama_obs_reused_tok: int = 0
        self._llama_obs_output_tok: int = 0
        self._llama_obs_decode_s: float = 0.0
        self._llama_last_slot_decoded: dict[int, tuple[int | None, int, int]] = {}
        self._llama_tok_s_ema: float = 0.0
        self._llama_prefill_ema: float = 0.0

        # Cached slow-changing metadata (/props, /v1/models, /api/tags, /api/version)
        self._meta_cache: dict[str, tuple[float, Any]] = {}

    @classmethod
    def from_config(cls, cfg: ServerConfig, timeout: float = 2.5) -> StrataPoller:
        return cls(
            url=cfg.url,
            name=cfg.name,
            backend=cfg.backend,
            timeout=timeout,
            enable_sysfs=cfg.enable_sysfs,
            gpu_agent_url=cfg.gpu_agent,
            api_key=cfg.resolve_api_key(),
            gpu_agent_token=cfg.resolve_gpu_agent_token(),
            jobs_url=cfg.jobs_url,
            jobs_token=cfg.resolve_jobs_token(),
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

    def _ensure_jobs_client(self) -> httpx.AsyncClient | None:
        if not self.jobs_url:
            return None
        if self._jobs_client is None:
            headers = {}
            tok = self.jobs_token or self.api_key
            if tok:
                headers["Authorization"] = f"Bearer {tok}"
            self._jobs_client = httpx.AsyncClient(
                base_url=self.jobs_url,
                headers=headers,
                timeout=httpx.Timeout(min(self.timeout, 1.5)),
                limits=httpx.Limits(max_connections=4, max_keepalive_connections=2),
            )
        return self._jobs_client

    async def close(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None
        if self._gpu_client is not None:
            await self._gpu_client.aclose()
            self._gpu_client = None
        if self._jobs_client is not None:
            await self._jobs_client.aclose()
            self._jobs_client = None

    async def _fetch_json(self, path: str) -> tuple[Any | None, str | None]:
        client = self._ensure_client()
        try:
            resp = await client.get(path)
            resp.raise_for_status()
            data = resp.json()
            if isinstance(data, (dict, list)):
                return data, None
            return None, f"{path}: unexpected JSON type"
        except httpx.HTTPError as exc:
            return None, f"{path}: {exc}"
        except ValueError as exc:
            return None, f"{path}: invalid JSON ({exc})"

    async def _fetch_cached_json(self, path: str) -> tuple[Any | None, str | None]:
        """Return cached JSON for static/slow-changing endpoints unless TTL expired."""
        now_mono = time.monotonic()
        cached = self._meta_cache.get(path)
        if cached is not None and (now_mono - cached[0]) < self.meta_ttl_s:
            return cached[1], None
        data, err = await self._fetch_json(path)
        if data is not None:
            self._meta_cache[path] = (now_mono, data)
            return data, None
        # Fall back to stale cached value on transient fetch error if available
        if cached is not None:
            return cached[1], err
        return None, err

    async def _fetch_text(self, path: str) -> tuple[str | None, str | None, int | None]:
        client = self._ensure_client()
        try:
            resp = await client.get(path)
            status = resp.status_code
            resp.raise_for_status()
            return resp.text, None, status
        except httpx.HTTPStatusError as exc:
            return None, f"{path}: {exc}", exc.response.status_code
        except httpx.HTTPError as exc:
            return None, f"{path}: {exc}", None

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

    async def _fetch_jobs(self) -> tuple[list[JobRecord], bool]:
        """Fetch active & recent jobs from explicit jobs_url or auto-detected /_strata/jobs."""
        now_mono = time.monotonic()
        client: httpx.AsyncClient
        headers: dict[str, str] | None = None
        if self.jobs_url:
            jobs_client = self._ensure_jobs_client()
            if jobs_client is None:
                return [], False
            client = jobs_client
        else:
            if not self._jobs_detected and now_mono < self._jobs_probe_backoff_until:
                return [], False
            client = self._ensure_client()
            if self.jobs_token and self.jobs_token != self.api_key:
                headers = {"Authorization": f"Bearer {self.jobs_token}"}

        try:
            resp = await client.get("/_strata/jobs", headers=headers)
            resp.raise_for_status()
            data = resp.json()
            if isinstance(data, dict) and data.get("service") == "strata-job-proxy":
                self._jobs_detected = True
                self._jobs_probe_backoff_until = 0.0
                active = [
                    JobRecord.from_dict(item)
                    for item in (data.get("active") or [])
                    if isinstance(item, dict)
                ]
                recent = [
                    JobRecord.from_dict(item)
                    for item in (data.get("recent") or [])
                    if isinstance(item, dict)
                ]
                return active + recent, True
        except (httpx.HTTPError, ValueError):
            pass

        if not self.jobs_url:
            self._jobs_detected = False
            self._jobs_probe_backoff_until = now_mono + self.meta_ttl_s
        return [], False

    async def _collect_hardware(self) -> tuple[SysfsGpuInfo | None, str]:
        if self.gpu_agent_url:
            info = await self._fetch_gpu_agent()
            if info is not None:
                return info, "gpu-agent"
            return None, "api"
        if self.enable_sysfs:
            info = read_local_hardware()
            if info is not None:
                if info.card == "nvidia0":
                    return info, "nvidia-smi"
                if info.card == "host":
                    return info, "host"
                return info, "sysfs"
        return None, "api"

    async def _detect_backend(self) -> str:
        """Probe endpoints once to identify Strata vs llama-server vs vLLM/SGLang vs Ollama."""
        (telem, _), (props, _), (metrics_txt, _, _), (ollama_ps, _) = await asyncio.gather(
            self._fetch_json("/v1/telemetry"),
            self._fetch_json("/props"),
            self._fetch_text("/metrics"),
            self._fetch_json("/api/ps"),
        )
        if isinstance(telem, dict) and ("work" in telem or "activity" in telem):
            return "strata"
        if isinstance(props, dict) and (
            "total_slots" in props or "model_alias" in props or "default_generation_settings" in props
        ):
            return "llamacpp"
        if metrics_txt:
            stripped = metrics_txt.lstrip()
            if stripped.startswith("{") and ('"engine"' in stripped or '"live"' in stripped):
                return "strata"
            if "llamacpp:" in metrics_txt:
                return "llamacpp"
            if "vllm:" in metrics_txt or "sglang:" in metrics_txt:
                return "vllm"
        if isinstance(ollama_ps, dict) and isinstance(ollama_ps.get("models"), list):
            return "ollama"

        # Secondary checks for older/minimal endpoints
        slots, _ = await self._fetch_json("/slots")
        if isinstance(slots, list):
            return "llamacpp"
        v1_status, _ = await self._fetch_json("/v1/status")
        if isinstance(v1_status, dict):
            return "strata"
        return "strata"

    async def poll(self) -> StrataSnapshot:
        """Poll the configured (or auto-detected) inference backend + hardware telemetry."""
        t0 = time.monotonic()

        if self.resolved_backend is None:
            self.resolved_backend = await self._detect_backend()

        backend = self.resolved_backend
        if backend == "llamacpp":
            snap = await self._poll_llamacpp(t0)
        elif backend == "vllm":
            snap = await self._poll_vllm(t0)
        elif backend == "ollama":
            snap = await self._poll_ollama(t0)
        else:
            snap = await self._poll_strata(t0)

        # If auto-detection guessed wrong or server switched engines while disconnected, retry detection
        if not snap.connected:
            self._meta_cache.clear()
            self._jobs_detected = False
            self._jobs_probe_backoff_until = 0.0
            if self.configured_backend == "auto":
                self.resolved_backend = None
        else:
            jobs, jobs_ok = await self._fetch_jobs()
            if jobs_ok:
                snap.jobs = jobs
                snap.capabilities.add("jobs")

        self._attach_buffers(snap)
        return snap

    async def _poll_strata(self, t0: float) -> StrataSnapshot:
        tasks: list[Any] = [
            self._fetch_json("/metrics"),
            self._fetch_json("/status"),
            self._fetch_json("/v1/status"),
            self._fetch_json("/v1/telemetry"),
            self._collect_hardware(),
        ]
        results = await asyncio.gather(*tasks)
        latency_ms = (time.monotonic() - t0) * 1000.0
        now = time.time()

        (metrics, metrics_err), (status, status_err), (v1_status, _), (telemetry, _) = results[:4]
        sysfs_gpu, gpu_source = results[4]
        if gpu_source == "api":
            gpu_source = "strata"

        snap = StrataSnapshot(
            url=self.url,
            server_name=self.name,
            backend="strata",
            capabilities=set(STRATA_DEFAULT_CAPS),
            gpu_source=gpu_source,
            sampled_at=now,
            poll_latency_ms=latency_ms,
            sysfs_gpu=sysfs_gpu,
        )

        if not isinstance(metrics, dict) and not isinstance(status, dict) and not isinstance(v1_status, dict):
            snap.connected = False
            snap.error = metrics_err or status_err or "Cannot connect to Strata server"
            return snap

        snap.connected = True
        if isinstance(metrics, dict):
            snap.engine = metrics.get("engine") or {}
            snap.live = metrics.get("live") or {}
            snap.conversation_cache = metrics.get("conversation_cache") or {}
            snap.totals = metrics.get("totals") or {}
            snap.hardware = dict(metrics.get("hardware") or {})
            snap.hardware_static = dict(metrics.get("hardware_static") or {})
            self._merge_requests(metrics.get("requests") or [])
            hist = metrics.get("history") or {}
        else:
            hist = {}

        if isinstance(status, dict):
            snap.status = status
        if isinstance(v1_status, dict):
            snap.v1_status = v1_status
        if isinstance(telemetry, dict):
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

        self._merge_host_hardware(snap, sysfs_gpu)
        self._update_histories_from_snapshot(snap, sysfs_gpu, seed_history=hist)
        return snap

    async def _poll_llamacpp(self, t0: float) -> StrataSnapshot:
        (props, props_err), (slots_raw, slots_err), (v1_models, _), (metrics_txt, _, metrics_code), hw_res = (
            await asyncio.gather(
                self._fetch_cached_json("/props"),
                self._fetch_json("/slots"),
                self._fetch_cached_json("/v1/models"),
                self._fetch_text("/metrics"),
                self._collect_hardware(),
            )
        )
        now_mono = time.monotonic()
        latency_ms = (now_mono - t0) * 1000.0
        now = time.time()
        sysfs_gpu, gpu_source = hw_res

        caps: set[str] = {"slots", "prompt_cache"}
        if metrics_txt and metrics_code == 200:
            caps.add("prometheus_metrics")

        snap = StrataSnapshot(
            url=self.url,
            server_name=self.name,
            backend="llamacpp",
            capabilities=caps,
            gpu_source=gpu_source,
            sampled_at=now,
            poll_latency_ms=latency_ms,
            sysfs_gpu=sysfs_gpu,
        )

        if not isinstance(props, dict) and not isinstance(slots_raw, list) and not isinstance(v1_models, dict):
            snap.connected = False
            snap.error = props_err or slots_err or "Cannot connect to llama-server"
            return snap

        snap.connected = True
        prom = parse_prometheus_metrics(metrics_txt) if metrics_txt else {}

        # 1. Engine metadata from /props + /v1/models
        model_name = "—"
        n_ctx = None
        ftype = None
        total_slots = 0
        build_info = None
        modalities: dict[str, Any] = {}
        if isinstance(props, dict):
            model_name = str(props.get("model_alias") or model_name)
            ftype = props.get("model_ftype")
            total_slots = int(props.get("total_slots") or 0)
            build_info = props.get("build_info")
            modalities = props.get("modalities") or {}
            dgs = props.get("default_generation_settings") or {}
            n_ctx = dgs.get("n_ctx")
        if isinstance(v1_models, dict):
            data_list = v1_models.get("data") or []
            if data_list and isinstance(data_list[0], dict):
                if model_name == "—":
                    model_name = str(data_list[0].get("id") or "—")
                meta = data_list[0].get("meta") or {}
                if n_ctx is None:
                    n_ctx = meta.get("n_ctx")
                if ftype is None:
                    ftype = meta.get("ftype")

        # 2. Slots parsing
        slots: list[SlotInfo] = []
        if isinstance(slots_raw, list):
            for raw in slots_raw:
                if not isinstance(raw, dict):
                    continue
                nt_list = raw.get("next_token")
                nt = nt_list[0] if isinstance(nt_list, list) and nt_list else {}
                decoded = int(nt.get("n_decoded") or 0) if isinstance(nt, dict) else 0
                remain = int(nt.get("n_remain") if nt.get("n_remain") is not None else -1) if isinstance(nt, dict) else -1
                proc = int(raw.get("n_prompt_tokens_processed") or 0)
                cached = int(raw.get("n_prompt_tokens_cache") or 0)
                raw_ptok = int(raw.get("n_prompt_tokens") or 0)
                # In llama-server, prompt.tokens grows with generated tokens during decode
                prompt_tokens = proc + cached if (proc + cached) > 0 else max(0, raw_ptok - decoded)
                slots.append(
                    SlotInfo(
                        id=int(raw.get("id") or 0),
                        n_ctx=int(raw.get("n_ctx") or n_ctx or 0),
                        is_processing=bool(raw.get("is_processing")),
                        id_task=_i(raw.get("id_task")),
                        prompt_tokens=prompt_tokens,
                        prompt_processed=proc,
                        prompt_cached=cached,
                        decoded=decoded,
                        remain=remain,
                        speculative=bool(raw.get("speculative")),
                    )
                )
        snap.slots = slots
        if total_slots == 0:
            total_slots = len(slots)

        # 3. Synthesize active/completed requests & live deltas from slots
        dt = (now_mono - self._prev_poll_mono) if self._prev_poll_mono is not None else None
        slot_dec_delta = 0
        slot_pf_delta = 0
        processing_slots = [s for s in slots if s.is_processing]
        seen_slot_ids: set[int] = set()

        for s in slots:
            seen_slot_ids.add(s.id)
            prev_info = self._llama_active_slots.get(s.id)
            if s.is_processing:
                if prev_info is None or (s.id_task is not None and prev_info.get("id_task") != s.id_task):
                    if prev_info is not None:
                        self._finalize_llama_slot(prev_info, now, now_mono)
                    self._llama_active_slots[s.id] = {
                        "slot_id": s.id,
                        "id_task": s.id_task,
                        "started_wall": now,
                        "started_mono": now_mono,
                        "first_token_mono": now_mono if s.decoded > 0 else None,
                        "prompt_tokens": s.prompt_tokens,
                        "prompt_processed": s.prompt_processed,
                        "prompt_cached": s.prompt_cached,
                        "decoded": s.decoded,
                    }
                else:
                    if prev_info.get("first_token_mono") is None and s.decoded > 0:
                        prev_info["first_token_mono"] = now_mono
                    prev_dec = int(prev_info.get("decoded") or 0)
                    prev_pf = int(prev_info.get("prompt_processed") or 0)
                    if s.decoded >= prev_dec:
                        slot_dec_delta += s.decoded - prev_dec
                    if s.prompt_processed >= prev_pf:
                        slot_pf_delta += s.prompt_processed - prev_pf
                    prev_info["prompt_tokens"] = max(int(prev_info.get("prompt_tokens") or 0), s.prompt_tokens)
                    prev_info["prompt_processed"] = max(prev_pf, s.prompt_processed)
                    prev_info["prompt_cached"] = max(int(prev_info.get("prompt_cached") or 0), s.prompt_cached)
                    prev_info["decoded"] = s.decoded
            else:
                if prev_info is not None:
                    self._finalize_llama_slot(prev_info, now, now_mono)
                    del self._llama_active_slots[s.id]

        # Build ActiveRequest rows from processing slots
        active_reqs: list[ActiveRequest] = []
        for s in processing_slots:
            info = self._llama_active_slots.get(s.id, {})
            ttft = None
            if info.get("first_token_mono") is not None and info.get("started_mono") is not None:
                ttft = max(0.0, float(info["first_token_mono"]) - float(info["started_mono"]))
            active_reqs.append(
                ActiveRequest(
                    id=f"s{s.id}:{s.id_task}" if s.id_task is not None else f"slot-{s.id}",
                    state="admitted",
                    queued_at=info.get("started_wall"),
                    admitted_at=info.get("started_wall"),
                    prompt_tokens=s.prompt_tokens,
                    first_engine_token_s=ttft,
                    generated=s.decoded,
                    prompt_read=s.prompt_processed,
                )
            )
        snap.active_requests = active_reqs

        # 4. Rates & totals (combine Prometheus if available with live /slots deltas)
        prom_gen_tot = prom.get("llamacpp:tokens_predicted_total")
        prom_pf_tot = prom.get("llamacpp:prompt_tokens_total")
        prom_cached_tot = prom.get("llamacpp:prompt_tokens_cached_total")
        prom_gen_s_tot = prom.get("llamacpp:tokens_predicted_seconds_total")
        prom_avg_dec = prom.get("llamacpp:predicted_tokens_seconds")
        prom_avg_pf = prom.get("llamacpp:prompt_tokens_seconds")
        prom_deferred = int(prom.get("llamacpp:requests_deferred") or 0)
        prom_draft_off = int(prom.get("llamacpp:spec_decode_num_draft_tokens_total") or 0)
        prom_draft_acc = int(prom.get("llamacpp:spec_decode_num_accepted_tokens_total") or 0)

        live_tok_s = 0.0
        live_pf_s = 0.0
        if dt and dt > 0.05:
            if slot_dec_delta > 0:
                live_tok_s = slot_dec_delta / dt
            elif prom_gen_tot is not None and "llamacpp:tokens_predicted_total" in self._prev_prom_counters:
                d_gen = prom_gen_tot - self._prev_prom_counters["llamacpp:tokens_predicted_total"]
                if d_gen > 0:
                    live_tok_s = d_gen / dt
            if slot_pf_delta > 0:
                live_pf_s = slot_pf_delta / dt
            elif prom_pf_tot is not None and "llamacpp:prompt_tokens_total" in self._prev_prom_counters:
                d_pf = prom_pf_tot - self._prev_prom_counters["llamacpp:prompt_tokens_total"]
                if d_pf > 0:
                    live_pf_s = d_pf / dt

        if processing_slots and live_tok_s > 0:
            self._llama_tok_s_ema = (
                live_tok_s if self._llama_tok_s_ema == 0.0 else (0.65 * live_tok_s + 0.35 * self._llama_tok_s_ema)
            )
            display_tok_s = self._llama_tok_s_ema
        elif not processing_slots:
            self._llama_tok_s_ema = 0.0
            display_tok_s = 0.0
        else:
            display_tok_s = self._llama_tok_s_ema

        if live_pf_s > 0:
            self._llama_prefill_ema = live_pf_s
        elif not processing_slots:
            self._llama_prefill_ema = 0.0

        self._prev_poll_mono = now_mono
        if prom:
            self._prev_prom_counters.update(prom)

        has_spec = prom_draft_off > 0 or any(s.speculative for s in slots)
        if has_spec:
            caps.add("speculation")

        # Determine primary active slot summary for LiveInferencePanel
        primary = processing_slots[0] if processing_slots else None
        is_busy = len(processing_slots) > 0
        phase = ""
        if primary is not None:
            phase = "prefill" if primary.decoded == 0 else "generating"

        mean_dec = prom_avg_dec
        if mean_dec is None and self._llama_obs_decode_s > 0:
            mean_dec = self._llama_obs_output_tok / self._llama_obs_decode_s

        elapsed_s = None
        if primary is not None and primary.id in self._llama_active_slots:
            elapsed_s = max(0.0, now_mono - float(self._llama_active_slots[primary.id]["started_mono"]))

        ver_str = str(build_info).split("-", 1)[0] if build_info else "llama.cpp"
        mod_tags = [k for k, v in modalities.items() if v] if isinstance(modalities, dict) else []

        snap.engine = {
            "model": model_name,
            "version": ver_str,
            "max_context": n_ctx,
            "kv": ftype or "—",
            "drafting": "speculative" if has_spec else "none",
            "total_slots": total_slots,
            "active_slots": len(processing_slots),
            "modalities": mod_tags,
            "metrics_enabled": "prometheus_metrics" in caps,
        }
        snap.live = {
            "state": "generating" if is_busy else "idle",
            "phase": phase,
            "queued": prom_deferred,
            "tok_s": display_tok_s,
            "tok_s_mean": mean_dec,
            "prefill_tok_s_mean": self._llama_prefill_ema or prom_avg_pf,
            "prompt_tokens": sum(s.prompt_tokens for s in processing_slots) if processing_slots else None,
            "reused": sum(s.prompt_cached for s in processing_slots) if processing_slots else None,
            "generated": sum(s.decoded for s in processing_slots) if processing_slots else None,
            "elapsed_s": elapsed_s,
        }
        snap.status = {"busy": is_busy, "phase": phase}
        snap.v1_status = {"model": model_name, "engine": ver_str}

        # Prompt cache & totals (prefer Prometheus counters, fall back to observed session totals)
        tot_reqs = max(self._llama_obs_requests, len(self._requests_by_id))
        tot_ptok = int(prom_pf_tot) if prom_pf_tot is not None else self._llama_obs_prompt_tok
        tot_cached = int(prom_cached_tot) if prom_cached_tot is not None else self._llama_obs_reused_tok
        tot_otok = int(prom_gen_tot) if prom_gen_tot is not None else self._llama_obs_output_tok
        tot_dec_ms = (prom_gen_s_tot * 1000.0) if prom_gen_s_tot is not None else (self._llama_obs_decode_s * 1000.0)

        snap.totals = {
            "requests": tot_reqs,
            "prompt_tokens": tot_ptok,
            "reused": tot_cached,
            "output_tokens": tot_otok,
            "decode_ms": tot_dec_ms,
            "drafts_offered": prom_draft_off,
            "drafts_accepted": prom_draft_acc,
        }
        snap.conversation_cache = {
            "enabled": True,
            "slots": total_slots,
            "parked": len(processing_slots),
            "prompt_tokens": tot_ptok,
            "reused_tokens": tot_cached,
            "busy_slots_per_decode": prom.get("llamacpp:n_busy_slots_per_decode"),
            "n_tokens_max": _i(prom.get("llamacpp:n_tokens_max")),
        }

        self._merge_host_hardware(snap, sysfs_gpu)
        self._update_histories_from_snapshot(snap, sysfs_gpu)
        return snap

    def _finalize_llama_slot(self, info: dict[str, Any], now_wall: float, now_mono: float) -> None:
        decoded = int(info.get("decoded") or 0)
        prompt_tok = int(info.get("prompt_tokens") or 0)
        cached = int(info.get("prompt_cached") or 0)
        processed = int(info.get("prompt_processed") or 0)
        if decoded == 0 and prompt_tok == 0:
            return
        dur = max(0.05, now_mono - float(info.get("started_mono") or now_mono))
        ttft = None
        if info.get("first_token_mono") is not None and info.get("started_mono") is not None:
            ttft = max(0.0, float(info["first_token_mono"]) - float(info["started_mono"]))
        decode_s = max(0.05, dur - (ttft or 0.0))
        decode_tok_s = (decoded / decode_s) if decoded > 0 else None
        task_id = info.get("id_task")
        req_id = f"s{info['slot_id']}:{task_id}" if task_id is not None else f"s{info['slot_id']}:{int(now_wall)}"

        req = CompletedRequest(
            id=req_id,
            time=now_wall,
            duration_s=dur,
            finish="stop",
            prompt_tokens=prompt_tok,
            reused=cached,
            output_tokens=decoded,
            first_engine_token_s=ttft,
            prompt_read=processed,
            prompt_ms=(ttft * 1000.0) if ttft is not None else None,
            decode_ms=decode_s * 1000.0,
            decode_tok_s=decode_tok_s,
        )
        self._requests_by_id[req.id] = req
        self._llama_obs_requests += 1
        self._llama_obs_prompt_tok += prompt_tok
        self._llama_obs_reused_tok += cached
        self._llama_obs_output_tok += decoded
        self._llama_obs_decode_s += decode_s
        if len(self._requests_by_id) > MAX_REQUEST_HISTORY:
            ordered = sorted(self._requests_by_id.values(), key=lambda r: r.time, reverse=True)[
                :MAX_REQUEST_HISTORY
            ]
            self._requests_by_id = {r.id: r for r in ordered}

    async def _poll_vllm(self, t0: float) -> StrataSnapshot:
        (metrics_txt, metrics_err, _), (v1_models, _), hw_res = await asyncio.gather(
            self._fetch_text("/metrics"),
            self._fetch_cached_json("/v1/models"),
            self._collect_hardware(),
        )
        now_mono = time.monotonic()
        latency_ms = (now_mono - t0) * 1000.0
        now = time.time()
        sysfs_gpu, gpu_source = hw_res

        snap = StrataSnapshot(
            url=self.url,
            server_name=self.name,
            backend="vllm",
            capabilities={"prometheus_metrics", "kv_cache_pct"},
            gpu_source=gpu_source,
            sampled_at=now,
            poll_latency_ms=latency_ms,
            sysfs_gpu=sysfs_gpu,
        )

        if not metrics_txt and not isinstance(v1_models, dict):
            snap.connected = False
            snap.error = metrics_err or "Cannot connect to vLLM/SGLang server"
            return snap

        snap.connected = True
        prom = parse_prometheus_metrics(metrics_txt) if metrics_txt else {}

        model_name = "—"
        n_ctx = None
        if isinstance(v1_models, dict):
            data_list = v1_models.get("data") or []
            if data_list and isinstance(data_list[0], dict):
                model_name = str(data_list[0].get("id") or "—")
                n_ctx = data_list[0].get("max_model_len")

        running = int(prom.get("vllm:num_requests_running") or prom.get("sglang:num_running_reqs") or 0)
        waiting = int(prom.get("vllm:num_requests_waiting") or prom.get("sglang:num_queue_reqs") or 0)
        kv_pct_raw = prom.get("vllm:gpu_cache_usage_perc")
        if kv_pct_raw is None:
            kv_pct_raw = prom.get("sglang:token_usage")
        kv_pct = (kv_pct_raw * 100.0) if (kv_pct_raw is not None and kv_pct_raw <= 1.0) else kv_pct_raw

        gen_tot = prom.get("vllm:generation_tokens_total") or prom.get("sglang:num_generation_tokens_total")
        pf_tot = prom.get("vllm:prompt_tokens_total") or prom.get("sglang:num_prompt_tokens_total")
        prefix_hits = prom.get("vllm:prefix_cache_hits_total")
        prefix_queries = prom.get("vllm:prefix_cache_queries_total")

        dt = (now_mono - self._prev_poll_mono) if self._prev_poll_mono is not None else None
        tok_s = 0.0
        pf_s = 0.0
        if dt and dt > 0.05:
            if gen_tot is not None and "vllm_gen" in self._prev_prom_counters:
                tok_s = max(0.0, (gen_tot - self._prev_prom_counters["vllm_gen"]) / dt)
            if pf_tot is not None and "vllm_pf" in self._prev_prom_counters:
                pf_s = max(0.0, (pf_tot - self._prev_prom_counters["vllm_pf"]) / dt)
        self._prev_poll_mono = now_mono
        if gen_tot is not None:
            self._prev_prom_counters["vllm_gen"] = gen_tot
        if pf_tot is not None:
            self._prev_prom_counters["vllm_pf"] = pf_tot

        is_busy = running > 0 or tok_s > 0.5
        engine_label = "SGLang" if any(k.startswith("sglang:") for k in prom) else "vLLM"
        snap.engine = {
            "model": model_name,
            "version": engine_label,
            "max_context": n_ctx,
            "kv": f"{kv_pct:.0f}% used" if kv_pct is not None else "—",
            "drafting": "none",
            "active_slots": running,
        }
        snap.live = {
            "state": "generating" if is_busy else "idle",
            "phase": "generating" if is_busy else "",
            "queued": waiting,
            "tok_s": tok_s,
            "prefill_tok_s_mean": pf_s,
        }
        snap.status = {"busy": is_busy}
        snap.v1_status = {"model": model_name, "engine": engine_label}
        snap.totals = {
            "requests": int(prom.get("vllm:request_success_total") or 0),
            "prompt_tokens": int(pf_tot or 0),
            "output_tokens": int(gen_tot or 0),
        }
        snap.conversation_cache = {
            "enabled": True,
            "kv_cache_pct": kv_pct,
            "prompt_tokens": int(prefix_queries or 0),
            "reused_tokens": int(prefix_hits or 0),
        }

        self._merge_host_hardware(snap, sysfs_gpu)
        self._update_histories_from_snapshot(snap, sysfs_gpu)
        return snap

    async def _poll_ollama(self, t0: float) -> StrataSnapshot:
        (ps_data, ps_err), (ver_data, _), (tags_data, _), hw_res = await asyncio.gather(
            self._fetch_json("/api/ps"),
            self._fetch_cached_json("/api/version"),
            self._fetch_cached_json("/api/tags"),
            self._collect_hardware(),
        )
        latency_ms = (time.monotonic() - t0) * 1000.0
        now = time.time()
        sysfs_gpu, gpu_source = hw_res

        snap = StrataSnapshot(
            url=self.url,
            server_name=self.name,
            backend="ollama",
            capabilities={"model_residency"},
            gpu_source=gpu_source,
            sampled_at=now,
            poll_latency_ms=latency_ms,
            sysfs_gpu=sysfs_gpu,
        )

        if not isinstance(ps_data, dict) and not isinstance(ver_data, dict):
            snap.connected = False
            snap.error = ps_err or "Cannot connect to Ollama server"
            return snap

        snap.connected = True
        models_ps = ps_data.get("models") if isinstance(ps_data, dict) else []
        models_ps = models_ps if isinstance(models_ps, list) else []
        loaded = models_ps[0] if models_ps and isinstance(models_ps[0], dict) else {}

        model_name = str(loaded.get("name") or loaded.get("model") or "idle (unloaded)")
        if model_name == "idle (unloaded)" and isinstance(tags_data, dict):
            tags = tags_data.get("models") or []
            if tags and isinstance(tags[0], dict):
                model_name = f"{tags[0].get('name', '—')} (unloaded)"

        details = loaded.get("details") or {}
        quant = details.get("quantization_level") or "—"
        n_ctx = loaded.get("context_length")
        size_total = int(loaded.get("size") or 0)
        size_vram = int(loaded.get("size_vram") or 0)
        ver = ver_data.get("version") if isinstance(ver_data, dict) else "ollama"

        snap.engine = {
            "model": model_name,
            "version": str(ver or "ollama"),
            "max_context": n_ctx,
            "kv": str(quant),
            "drafting": "none",
            "loaded_models": len(models_ps),
            "size_bytes": size_total,
            "size_vram_bytes": size_vram,
        }
        snap.live = {
            "state": "ready" if models_ps else "idle",
            "phase": "loaded" if models_ps else "",
            "queued": 0,
            "tok_s": 0.0,
        }
        snap.status = {"busy": False}
        snap.v1_status = {"model": model_name, "engine": str(ver or "ollama")}

        self._merge_host_hardware(snap, sysfs_gpu)
        self._update_histories_from_snapshot(snap, sysfs_gpu)
        return snap

    def _merge_host_hardware(self, snap: StrataSnapshot, sysfs_gpu: SysfsGpuInfo | None) -> None:
        """Backfill missing hardware / hardware_static fields from sysfs/host/agent telemetry."""
        if sysfs_gpu is None:
            return
        hw = snap.hardware
        hws = snap.hardware_static

        if sysfs_gpu.gpu_name and not hws.get("gpu_name"):
            hws["gpu_name"] = sysfs_gpu.gpu_name
        if sysfs_gpu.cpu_name and not hws.get("cpu_name"):
            hws["cpu_name"] = sysfs_gpu.cpu_name
        if sysfs_gpu.cpu_cores and not hws.get("cores"):
            hws["cores"] = sysfs_gpu.cpu_cores
        if sysfs_gpu.cpu_threads and not hws.get("threads"):
            hws["threads"] = sysfs_gpu.cpu_threads

        if sysfs_gpu.cpu_pct is not None and hw.get("cpu") is None:
            hw["cpu"] = sysfs_gpu.cpu_pct
        if sysfs_gpu.ram_used_bytes is not None and hw.get("ram_used") is None:
            hw["ram_used"] = sysfs_gpu.ram_used_bytes
        if sysfs_gpu.ram_total_bytes is not None and hw.get("ram_total") is None:
            hw["ram_total"] = sysfs_gpu.ram_total_bytes
        if sysfs_gpu.disk_read_mb_s is not None and hw.get("disk_read_mb") is None:
            hw["disk_read_mb"] = sysfs_gpu.disk_read_mb_s
        if sysfs_gpu.disk_write_mb_s is not None and hw.get("disk_write_mb") is None:
            hw["disk_write_mb"] = sysfs_gpu.disk_write_mb_s
        if sysfs_gpu.pcie_gen is not None and hw.get("gpu_pcie_gen") is None:
            hw["gpu_pcie_gen"] = sysfs_gpu.pcie_gen
        if sysfs_gpu.pcie_width is not None and hw.get("gpu_pcie_width") is None:
            hw["gpu_pcie_width"] = sysfs_gpu.pcie_width
        if sysfs_gpu.gtt_total_bytes is None:
            if sysfs_gpu.vram_used_bytes is not None and hw.get("gpu_mem_used") is None:
                hw["gpu_mem_used"] = sysfs_gpu.vram_used_bytes
            if sysfs_gpu.vram_total_bytes is not None and hw.get("gpu_mem_total") is None:
                hw["gpu_mem_total"] = sysfs_gpu.vram_total_bytes
            if sysfs_gpu.gpu_busy_pct is not None and hw.get("gpu_util") is None:
                hw["gpu_util"] = sysfs_gpu.gpu_busy_pct
            if sysfs_gpu.temp_c is not None and hw.get("gpu_temp") is None:
                hw["gpu_temp"] = sysfs_gpu.temp_c
            if sysfs_gpu.power_w is not None and hw.get("gpu_power") is None:
                hw["gpu_power"] = sysfs_gpu.power_w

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

    def _update_histories_from_snapshot(
        self,
        snap: StrataSnapshot,
        sysfs_gpu: SysfsGpuInfo | None,
        *,
        seed_history: dict[str, Any] | None = None,
    ) -> None:
        hist = seed_history or {}
        hw = snap.hardware
        live = snap.live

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
        elif (
            sysfs_gpu
            and sysfs_gpu.vram_used_bytes is not None
            and sysfs_gpu.vram_total_bytes
            and sysfs_gpu.vram_total_bytes > 2 * (1024**3)
        ):
            self._hist_gtt_gib.append(sysfs_gpu.vram_used_bytes / (1024**3))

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
    """Polls multiple inference servers concurrently."""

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
    if v is None or isinstance(v, bool):
        return None
    try:
        return int(v)
    except (TypeError, ValueError):
        return None
