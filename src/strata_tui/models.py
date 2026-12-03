"""Typed data structures and formatting helpers for Strata monitoring."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class SysfsGpuInfo:
    """Direct Linux DRM/hwmon telemetry for AMD Strix Halo / AMDGPU."""

    card: str = ""
    gtt_used_bytes: int | None = None
    gtt_total_bytes: int | None = None
    vram_used_bytes: int | None = None
    vram_total_bytes: int | None = None
    gpu_busy_pct: float | None = None
    temp_c: float | None = None
    power_w: float | None = None
    sclk_mhz: float | None = None
    link_speed: str | None = None
    link_width: int | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SysfsGpuInfo | None:
        if data.get("available") is False:
            return None
        return cls(
            card=str(data.get("card") or ""),
            gtt_used_bytes=_opt_int(data.get("gtt_used_bytes")),
            gtt_total_bytes=_opt_int(data.get("gtt_total_bytes")),
            vram_used_bytes=_opt_int(data.get("vram_used_bytes")),
            vram_total_bytes=_opt_int(data.get("vram_total_bytes")),
            gpu_busy_pct=_opt_float(data.get("gpu_busy_pct")),
            temp_c=_opt_float(data.get("temp_c")),
            power_w=_opt_float(data.get("power_w")),
            sclk_mhz=_opt_float(data.get("sclk_mhz")),
            link_speed=str(data["link_speed"]) if data.get("link_speed") is not None else None,
            link_width=_opt_int(data.get("link_width")),
        )


@dataclass
class ActiveRequest:
    """An in-flight or queued request from /v1/telemetry."""

    id: str
    state: str  # "admitted" | "queued" | etc.
    queued_at: float | None = None
    admitted_at: float | None = None
    prompt_tokens: int | None = None
    first_engine_token_s: float | None = None
    generated: int | None = None
    prompt_read: int | None = None


@dataclass
class CompletedRequest:
    """A completed request record from /metrics."""

    id: str
    time: float
    duration_s: float = 0.0
    finish: str = ""
    prompt_tokens: int = 0
    reused: int = 0
    output_tokens: int = 0
    first_engine_token_s: float | None = None
    prompt_total: int | None = None
    prompt_read: int | None = None
    reasoning_recoveries: int = 0
    reasoning_repeat_coverage: float = 0.0
    engine_generated: int | None = None
    prompt_ms: float | None = None
    decode_ms: float | None = None
    decode_tok_s: float | None = None
    hit_rate: float | None = None
    pcie_share: float | None = None
    ram_blobs: int | None = None
    file_blobs: int | None = None
    file_mb: float | None = None
    drafts_offered: int = 0
    drafts_accepted: int = 0

    @property
    def reuse_pct(self) -> float | None:
        if self.prompt_tokens > 0:
            return min(100.0, (self.reused / self.prompt_tokens) * 100.0)
        return None

    @property
    def prefill_tok_s(self) -> float | None:
        read = self.prompt_read
        if read is None:
            read = max(0, self.prompt_tokens - self.reused)
        if self.prompt_ms and self.prompt_ms > 0 and read > 0:
            return read / (self.prompt_ms / 1000.0)
        return None

    @property
    def draft_accept_pct(self) -> float | None:
        if self.drafts_offered > 0:
            return (self.drafts_accepted / self.drafts_offered) * 100.0
        return None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CompletedRequest:
        return cls(
            id=str(data.get("id", "?")),
            time=float(data.get("time") or 0.0),
            duration_s=float(data.get("duration_s") or 0.0),
            finish=str(data.get("finish") or ""),
            prompt_tokens=int(data.get("prompt_tokens") or 0),
            reused=int(data.get("reused") or 0),
            output_tokens=int(data.get("output_tokens") or 0),
            first_engine_token_s=_opt_float(data.get("first_engine_token_s")),
            prompt_total=_opt_int(data.get("prompt_total")),
            prompt_read=_opt_int(data.get("prompt_read")),
            reasoning_recoveries=int(data.get("reasoning_recoveries") or 0),
            reasoning_repeat_coverage=float(data.get("reasoning_repeat_coverage") or 0.0),
            engine_generated=_opt_int(data.get("engine_generated")),
            prompt_ms=_opt_float(data.get("prompt_ms")),
            decode_ms=_opt_float(data.get("decode_ms")),
            decode_tok_s=_opt_float(data.get("decode_tok_s")),
            hit_rate=_opt_float(data.get("hit_rate")),
            pcie_share=_opt_float(data.get("pcie_share")),
            ram_blobs=_opt_int(data.get("ram_blobs")),
            file_blobs=_opt_int(data.get("file_blobs")),
            file_mb=_opt_float(data.get("file_mb")),
            drafts_offered=int(data.get("drafts_offered") or 0),
            drafts_accepted=int(data.get("drafts_accepted") or 0),
        )


@dataclass
class ActivityEvent:
    """An event from /v1/telemetry activity log."""

    seq: int
    at: float
    request_id: str
    event: str
    outcome: str | None = None


@dataclass
class StrataSnapshot:
    """Unified snapshot of Strata engine, live inference, caches, and hardware."""

    url: str
    server_name: str = ""
    gpu_source: str = "strata"  # "sysfs" | "gpu-agent" | "strata"
    connected: bool = False
    error: str | None = None
    sampled_at: float = 0.0
    poll_latency_ms: float = 0.0

    # Raw sections from Strata endpoints
    engine: dict[str, Any] = field(default_factory=dict)
    live: dict[str, Any] = field(default_factory=dict)
    status: dict[str, Any] = field(default_factory=dict)
    v1_status: dict[str, Any] = field(default_factory=dict)
    conversation_cache: dict[str, Any] = field(default_factory=dict)
    totals: dict[str, Any] = field(default_factory=dict)
    hardware: dict[str, Any] = field(default_factory=dict)
    hardware_static: dict[str, Any] = field(default_factory=dict)
    work: dict[str, Any] = field(default_factory=dict)

    # Local AMDGPU sysfs
    sysfs_gpu: SysfsGpuInfo | None = None

    # Enriched collections
    active_requests: list[ActiveRequest] = field(default_factory=list)
    completed_requests: list[CompletedRequest] = field(default_factory=list)
    events: list[ActivityEvent] = field(default_factory=list)

    # Sparkline series (floats, oldest -> newest)
    hist_tok_s: list[float] = field(default_factory=list)
    hist_prefill_tok_s: list[float] = field(default_factory=list)
    hist_gpu_util: list[float] = field(default_factory=list)
    hist_gpu_temp: list[float] = field(default_factory=list)
    hist_gpu_power: list[float] = field(default_factory=list)
    hist_ram_gib: list[float] = field(default_factory=list)
    hist_gtt_gib: list[float] = field(default_factory=list)
    hist_cpu: list[float] = field(default_factory=list)


def _opt_float(val: Any) -> float | None:
    if val is None:
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _opt_int(val: Any) -> int | None:
    if val is None:
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def fmt_bytes_gib(num_bytes: float | int | None, decimals: int = 1) -> str:
    if num_bytes is None:
        return "—"
    gib = float(num_bytes) / (1024**3)
    return f"{gib:.{decimals}f} GiB"


def fmt_mib_auto(mib: float | int | None) -> str:
    if mib is None:
        return "—"
    v = float(mib)
    if v >= 1024.0:
        return f"{v / 1024.0:.1f} GiB"
    return f"{v:.0f} MiB"


def fmt_compact_int(n: int | float | None) -> str:
    if n is None:
        return "—"
    v = float(n)
    if abs(v) >= 1_000_000:
        return f"{v / 1_000_000:.2f}M"
    if abs(v) >= 10_000:
        return f"{v / 1_000:.1f}K"
    return f"{int(round(v)):,}"


def fmt_duration(seconds: float | int | None) -> str:
    if seconds is None:
        return "—"
    s = max(0.0, float(seconds))
    if s < 60:
        return f"{s:.1f}s"
    m, rem = divmod(int(s), 60)
    if m < 60:
        return f"{m}m {rem:02d}s"
    h, m = divmod(m, 60)
    if h < 24:
        return f"{h}h {m:02d}m"
    d, h = divmod(h, 24)
    return f"{d}d {h}h"


def fmt_age(ts: float | None, now: float) -> str:
    if not ts or ts <= 0:
        return "—"
    diff = max(0.0, now - ts)
    if diff < 60:
        return f"{int(diff)}s"
    if diff < 3600:
        return f"{int(diff // 60)}m"
    if diff < 86400:
        return f"{diff / 3600:.1f}h"
    return f"{diff / 86400:.1f}d"


def render_bar(pct: float, width: int = 18) -> str:
    """Render a smooth Unicode progress bar for a 0..100 percentage."""
    clamped = max(0.0, min(100.0, pct))
    filled_exact = (clamped / 100.0) * width
    full = int(filled_exact)
    frac = filled_exact - full
    partials = ["", "▏", "▎", "▍", "▌", "▋", "▊", "▉"]
    partial = partials[int(frac * len(partials))] if full < width else ""
    empty = max(0, width - full - (1 if partial else 0))
    return "█" * full + partial + "░" * empty
