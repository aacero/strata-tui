"""Local Linux DRM / AMDGPU sysfs reader for Strix Halo unified memory and clocks."""

from __future__ import annotations

import os
import re
from pathlib import Path
from urllib.parse import urlparse

from strata_tui.models import SysfsGpuInfo

_CARD_RE = re.compile(r"^card\d+$")
_LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1", "0.0.0.0"}


def is_local_url(url: str) -> bool:
    """Return True if the Strata URL targets this local machine."""
    try:
        host = (urlparse(url).hostname or "").lower()
    except ValueError:
        return False
    return host in _LOCAL_HOSTS


def _read_text(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return None


def _read_int(path: Path) -> int | None:
    raw = _read_text(path)
    if raw is None:
        return None
    try:
        return int(raw)
    except ValueError:
        return None


def read_sysfs_gpu(drm_root: Path = Path("/sys/class/drm")) -> SysfsGpuInfo | None:
    """Read AMDGPU/DRM GTT, VRAM, utilization, temperature, power, and SCLK."""
    if not drm_root.is_dir():
        return None

    candidates: list[tuple[int, str, Path]] = []
    try:
        entries = sorted(os.listdir(drm_root))
    except OSError:
        return None

    for name in entries:
        if not _CARD_RE.match(name):
            continue
        dev = drm_root / name / "device"
        if not dev.is_dir():
            continue
        # Score candidates: prefer cards with GTT info (AMDGPU / Strix Halo), then VRAM
        score = 0
        if (dev / "mem_info_gtt_total").is_file():
            score += 4
        if (dev / "mem_info_vram_total").is_file():
            score += 2
        if (dev / "gpu_busy_percent").is_file():
            score += 1
        if score > 0:
            candidates.append((score, name, dev))

    if not candidates:
        return None

    candidates.sort(key=lambda item: (-item[0], item[1]))
    _, card_name, dev = candidates[0]

    info = SysfsGpuInfo(
        card=card_name,
        gtt_used_bytes=_read_int(dev / "mem_info_gtt_used"),
        gtt_total_bytes=_read_int(dev / "mem_info_gtt_total"),
        vram_used_bytes=_read_int(dev / "mem_info_vram_used"),
        vram_total_bytes=_read_int(dev / "mem_info_vram_total"),
        link_speed=_read_text(dev / "current_link_speed"),
        link_width=_read_int(dev / "current_link_width"),
    )

    busy = _read_int(dev / "gpu_busy_percent")
    if busy is not None:
        info.gpu_busy_pct = float(busy)

    hwmon_dir = dev / "hwmon"
    if hwmon_dir.is_dir():
        try:
            hwmons = sorted(hwmon_dir.iterdir())
        except OSError:
            hwmons = []
        for hm in hwmons:
            if not hm.is_dir():
                continue
            temp_mc = _read_int(hm / "temp1_input")
            if temp_mc is not None and info.temp_c is None:
                info.temp_c = temp_mc / 1000.0
            pwr_uw = _read_int(hm / "power1_average")
            if pwr_uw is None:
                pwr_uw = _read_int(hm / "power1_input")
            if pwr_uw is not None and info.power_w is None:
                info.power_w = pwr_uw / 1_000_000.0
            freq_hz = _read_int(hm / "freq1_input")
            if freq_hz is not None and info.sclk_mhz is None:
                info.sclk_mhz = freq_hz / 1_000_000.0

    return info
