"""Cross-platform host & GPU telemetry readers (AMDGPU sysfs, NVIDIA SMI, Linux /proc, macOS)."""

from __future__ import annotations

import os
import platform
import re
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

from strata_tui.models import SysfsGpuInfo

_CARD_RE = re.compile(r"^card\d+$")
_LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1", "0.0.0.0"}
_BLOCK_DEV_RE = re.compile(r"^(nvme\d+n\d+|sd[a-z]+|vd[a-z]+|hd[a-z]+|xvd[a-z]+|mmcblk\d+)$")
_PCIE_GEN_SPEEDS = {
    2.5: 1,
    5.0: 2,
    8.0: 3,
    16.0: 4,
    32.0: 5,
    64.0: 6,
}


def is_local_url(url: str) -> bool:
    """Return True if the server URL targets this local machine."""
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


def _parse_pcie_gen(link_speed: str | None) -> int | None:
    if not link_speed:
        return None
    m = re.search(r"(\d+(?:\.\d+)?)\s*GT/s", link_speed)
    if not m:
        return None
    gt_s = float(m.group(1))
    return _PCIE_GEN_SPEEDS.get(gt_s)


def _detect_amd_gpu_name(dev: Path, cpu_name: str | None) -> str | None:
    """Try to resolve a friendly AMD GPU name from product_name or Ryzen APU CPU string."""
    product = _read_text(dev / "product_name")
    if product:
        return product
    if cpu_name and "Radeon " in cpu_name:
        return "AMD " + cpu_name[cpu_name.index("Radeon ") :].strip()
    vendor = _read_text(dev / "vendor")
    if vendor == "0x1002":
        return "AMD Radeon"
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

    link_speed = _read_text(dev / "current_link_speed")
    link_width = _read_int(dev / "current_link_width")

    info = SysfsGpuInfo(
        card=card_name,
        gtt_used_bytes=_read_int(dev / "mem_info_gtt_used"),
        gtt_total_bytes=_read_int(dev / "mem_info_gtt_total"),
        vram_used_bytes=_read_int(dev / "mem_info_vram_used"),
        vram_total_bytes=_read_int(dev / "mem_info_vram_total"),
        link_speed=link_speed,
        link_width=link_width,
        pcie_gen=_parse_pcie_gen(link_speed),
        pcie_width=link_width,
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


@dataclass
class _IntelDeltaState:
    lock: threading.Lock = None  # type: ignore[assignment]
    prev_rc6: dict[str, tuple[float, int]] = None  # type: ignore[assignment]
    prev_rapl: tuple[float, int, int | None] | None = None

    def __post_init__(self) -> None:
        if self.lock is None:
            self.lock = threading.Lock()
        if self.prev_rc6 is None:
            self.prev_rc6 = {}


_DEFAULT_INTEL_STATE = _IntelDeltaState()


def _read_intel_rapl_zone(powercap_root: Path) -> tuple[int, int | None] | None:
    """Return (energy_uj, max_energy_range_uj) for Intel RAPL package-0 if world-readable."""
    if not powercap_root.is_dir():
        return None
    try:
        candidates = sorted(p for p in powercap_root.iterdir() if p.name.startswith("intel-rapl:"))
    except OSError:
        return None
    fallback: tuple[int, int | None] | None = None
    for zone in candidates:
        if zone.name.count(":") != 1:
            continue
        energy = _read_int(zone / "energy_uj")
        if energy is None:
            continue
        max_range = _read_int(zone / "max_energy_range_uj")
        name = (_read_text(zone / "name") or "").lower()
        if name == "package-0" or name.startswith("package"):
            return energy, max_range
        if fallback is None:
            fallback = (energy, max_range)
    return fallback


def read_intel_gpu(
    drm_root: Path = Path("/sys/class/drm"),
    hwmon_root: Path = Path("/sys/class/hwmon"),
    powercap_root: Path = Path("/sys/class/powercap"),
    *,
    state: _IntelDeltaState | None = None,
    now_mono: float | None = None,
) -> SysfsGpuInfo | None:
    """Read Intel i915/Xe iGPU frequency, temp, RC6-based busy %, and optional RAPL package power."""
    if not drm_root.is_dir():
        return None
    try:
        entries = sorted(os.listdir(drm_root))
    except OSError:
        return None
    st = state if state is not None else _DEFAULT_INTEL_STATE
    now = time.monotonic() if now_mono is None else now_mono

    for name in entries:
        if not _CARD_RE.match(name):
            continue
        card_dir = drm_root / name
        vendor = _read_text(card_dir / "device" / "vendor")
        freq_mhz = _read_int(card_dir / "gt_cur_freq_mhz") or _read_int(card_dir / "gt_act_freq_mhz")
        if vendor == "0x8086" or freq_mhz is not None:
            if vendor not in (None, "0x8086"):
                continue
            temp_c: float | None = None
            if hwmon_root.is_dir():
                try:
                    for hm in sorted(hwmon_root.iterdir()):
                        if _read_text(hm / "name") == "coretemp":
                            mc = _read_int(hm / "temp1_input")
                            if mc is not None:
                                temp_c = mc / 1000.0
                                break
                except OSError:
                    pass

            rc6_ms = _read_int(card_dir / "gt" / "gt0" / "rc6_residency_ms")
            if rc6_ms is None:
                rc6_ms = _read_int(card_dir / "power" / "rc6_residency_ms")

            gpu_busy_pct: float | None = None
            power_w: float | None = None
            rapl = _read_intel_rapl_zone(powercap_root)

            with st.lock:
                if rc6_ms is not None:
                    prev = st.prev_rc6.get(name)
                    if prev is not None:
                        dt_s = now - prev[0]
                        d_rc6_ms = rc6_ms - prev[1]
                        if dt_s >= 0.05 and d_rc6_ms >= 0:
                            idle_frac = (d_rc6_ms / 1000.0) / dt_s
                            gpu_busy_pct = round(max(0.0, min(100.0, (1.0 - idle_frac) * 100.0)), 1)
                    st.prev_rc6[name] = (now, rc6_ms)

                if rapl is not None:
                    energy_uj, max_range_uj = rapl
                    prev_r = st.prev_rapl
                    if prev_r is not None:
                        dt_s = now - prev_r[0]
                        if dt_s >= 0.05:
                            d_uj = energy_uj - prev_r[1]
                            if d_uj < 0 and max_range_uj is not None:
                                d_uj += max_range_uj
                            if d_uj >= 0:
                                power_w = round((d_uj / 1_000_000.0) / dt_s, 2)
                    st.prev_rapl = (now, energy_uj, max_range_uj)

            return SysfsGpuInfo(
                card=name,
                gpu_name="Intel Iris Xe / iGPU",
                gpu_busy_pct=gpu_busy_pct,
                power_w=power_w,
                sclk_mhz=float(freq_mhz) if freq_mhz is not None else None,
                temp_c=temp_c,
            )
    return None


def read_nvidia_smi() -> SysfsGpuInfo | None:
    """Query first NVIDIA GPU via nvidia-smi if installed."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        proc = subprocess.run(
            [
                exe,
                "--query-gpu=name,utilization.gpu,temperature.gpu,power.draw,"
                "memory.used,memory.total,clocks.current.graphics,"
                "pcie.link.gen.current,pcie.link.width.current",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=1.5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0 or not proc.stdout.strip():
        return None

    first_line = proc.stdout.strip().splitlines()[0]
    parts = [p.strip() for p in first_line.split(",")]
    if len(parts) < 6:
        return None

    def _nv_float(idx: int) -> float | None:
        if idx >= len(parts):
            return None
        val = parts[idx]
        if not val or val in ("[N/A]", "N/A", "[Not Supported]"):
            return None
        try:
            return float(val)
        except ValueError:
            return None

    def _nv_int(idx: int) -> int | None:
        f = _nv_float(idx)
        return int(round(f)) if f is not None else None

    mem_used_mib = _nv_float(4)
    mem_total_mib = _nv_float(5)
    return SysfsGpuInfo(
        card="nvidia0",
        gpu_name=parts[0] or "NVIDIA GPU",
        gpu_busy_pct=_nv_float(1),
        temp_c=_nv_float(2),
        power_w=_nv_float(3),
        vram_used_bytes=int(mem_used_mib * 1024 * 1024) if mem_used_mib is not None else None,
        vram_total_bytes=int(mem_total_mib * 1024 * 1024) if mem_total_mib is not None else None,
        sclk_mhz=_nv_float(6),
        pcie_gen=_nv_int(7),
        pcie_width=_nv_int(8),
    )


@dataclass
class HostCpuMemInfo:
    """Snapshot of host CPU, RAM, and disk I/O."""

    cpu_name: str | None = None
    cpu_pct: float | None = None
    cpu_cores: int | None = None
    cpu_threads: int | None = None
    ram_used_bytes: int | None = None
    ram_total_bytes: int | None = None
    disk_read_mb_s: float | None = None
    disk_write_mb_s: float | None = None


class HostMetricsReader:
    """Stateful reader for Linux /proc (and macOS sysctl) CPU, RAM, and disk I/O."""

    def __init__(self, proc_root: Path = Path("/proc")) -> None:
        self._proc_root = proc_root
        self._prev_cpu: tuple[int, int] | None = None
        self._prev_disk: tuple[float, int, int] | None = None
        self._static_cpu_cache: tuple[str | None, int | None, int | None] | None = None
        self._intel_state = _IntelDeltaState()

    def read(self) -> HostCpuMemInfo:
        if self._proc_root.is_dir():
            return self._read_linux_proc()
        if platform.system() == "Darwin":
            return self._read_macos()
        return HostCpuMemInfo()

    def _read_linux_proc(self) -> HostCpuMemInfo:
        info = HostCpuMemInfo()
        cpu_name, cores, threads = self._read_linux_cpuinfo()
        info.cpu_name = cpu_name
        info.cpu_cores = cores
        info.cpu_threads = threads
        info.ram_used_bytes, info.ram_total_bytes = self._read_linux_meminfo()
        info.cpu_pct = self._read_linux_cpu_pct()
        info.disk_read_mb_s, info.disk_write_mb_s = self._read_linux_disk_io()
        return info

    def _read_linux_cpuinfo(self) -> tuple[str | None, int | None, int | None]:
        if self._static_cpu_cache is not None:
            return self._static_cpu_cache
        raw = _read_text(self._proc_root / "cpuinfo")
        if not raw:
            return None, None, os.cpu_count()
        model_name: str | None = None
        physical_ids: set[tuple[str, str]] = set()
        processors = 0
        cur_phys = "0"
        cur_core = ""
        for line in raw.splitlines():
            if not line.strip():
                if cur_core:
                    physical_ids.add((cur_phys, cur_core))
                cur_phys = "0"
                cur_core = ""
                continue
            if ":" not in line:
                continue
            key, val = line.split(":", 1)
            k = key.strip().lower()
            v = val.strip()
            if k == "processor":
                processors += 1
            elif k in ("model name", "hardware") and model_name is None and v:
                model_name = v
            elif k == "physical id":
                cur_phys = v
            elif k == "core id":
                cur_core = v
        if cur_core:
            physical_ids.add((cur_phys, cur_core))

        threads = processors or os.cpu_count()
        cores = len(physical_ids) if physical_ids else threads
        self._static_cpu_cache = (model_name, cores, threads)
        return self._static_cpu_cache

    def _read_linux_meminfo(self) -> tuple[int | None, int | None]:
        raw = _read_text(self._proc_root / "meminfo")
        if not raw:
            return None, None
        vals_kib: dict[str, int] = {}
        for line in raw.splitlines():
            if ":" not in line:
                continue
            key, rest = line.split(":", 1)
            parts = rest.strip().split()
            if parts:
                try:
                    vals_kib[key.strip()] = int(parts[0])
                except ValueError:
                    pass
        total_kib = vals_kib.get("MemTotal")
        if total_kib is None:
            return None, None
        avail_kib = vals_kib.get("MemAvailable")
        if avail_kib is None:
            avail_kib = (
                vals_kib.get("MemFree", 0)
                + vals_kib.get("Buffers", 0)
                + vals_kib.get("Cached", 0)
            )
        used_kib = max(0, total_kib - avail_kib)
        return used_kib * 1024, total_kib * 1024

    def _read_linux_cpu_pct(self) -> float | None:
        raw = _read_text(self._proc_root / "stat")
        if not raw:
            return None
        first = raw.splitlines()[0]
        parts = first.split()
        if len(parts) < 5 or parts[0] != "cpu":
            return None
        try:
            nums = [int(x) for x in parts[1:]]
        except ValueError:
            return None
        idle = nums[3] + (nums[4] if len(nums) > 4 else 0)
        total = sum(nums)
        prev = self._prev_cpu
        self._prev_cpu = (total, idle)
        if prev is None:
            return None
        d_total = total - prev[0]
        d_idle = idle - prev[1]
        if d_total <= 0:
            return None
        return max(0.0, min(100.0, ((d_total - d_idle) / d_total) * 100.0))

    def _read_linux_disk_io(self) -> tuple[float | None, float | None]:
        raw = _read_text(self._proc_root / "diskstats")
        if not raw:
            return None, None
        read_sectors = 0
        write_sectors = 0
        for line in raw.splitlines():
            parts = line.split()
            if len(parts) < 10:
                continue
            dev_name = parts[2]
            if not _BLOCK_DEV_RE.match(dev_name):
                continue
            try:
                read_sectors += int(parts[5])
                write_sectors += int(parts[9])
            except ValueError:
                continue
        now = time.monotonic()
        prev = self._prev_disk
        self._prev_disk = (now, read_sectors, write_sectors)
        if prev is None:
            return None, None
        dt = now - prev[0]
        if dt <= 0.05:
            return None, None
        dr_mb = max(0, read_sectors - prev[1]) * 512.0 / (1024**2) / dt
        dw_mb = max(0, write_sectors - prev[2]) * 512.0 / (1024**2) / dt
        return dr_mb, dw_mb

    def _read_macos(self) -> HostCpuMemInfo:
        info = HostCpuMemInfo()
        try:
            brand = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True,
                text=True,
                timeout=1.0,
                check=False,
            )
            if brand.returncode == 0 and brand.stdout.strip():
                info.cpu_name = brand.stdout.strip()
            mem = subprocess.run(
                ["sysctl", "-n", "hw.memsize"],
                capture_output=True,
                text=True,
                timeout=1.0,
                check=False,
            )
            if mem.returncode == 0 and mem.stdout.strip().isdigit():
                info.ram_total_bytes = int(mem.stdout.strip())
            phys = subprocess.run(
                ["sysctl", "-n", "hw.physicalcpu"],
                capture_output=True,
                text=True,
                timeout=1.0,
                check=False,
            )
            if phys.returncode == 0 and phys.stdout.strip().isdigit():
                info.cpu_cores = int(phys.stdout.strip())
            log = subprocess.run(
                ["sysctl", "-n", "hw.logicalcpu"],
                capture_output=True,
                text=True,
                timeout=1.0,
                check=False,
            )
            if log.returncode == 0 and log.stdout.strip().isdigit():
                info.cpu_threads = int(log.stdout.strip())
        except (OSError, subprocess.SubprocessError):
            pass
        return info


_DEFAULT_HOST_READER = HostMetricsReader()


def read_local_hardware(
    drm_root: Path = Path("/sys/class/drm"),
    host_reader: HostMetricsReader | None = None,
    *,
    include_nvidia: bool = True,
) -> SysfsGpuInfo | None:
    """Read local GPU (AMDGPU sysfs or NVIDIA SMI) merged with host CPU/RAM/disk metrics."""
    reader = host_reader or _DEFAULT_HOST_READER
    host = reader.read()

    gpu = read_sysfs_gpu(drm_root=drm_root)
    if gpu is not None:
        if not gpu.gpu_name:
            dev_path = drm_root / gpu.card / "device"
            gpu.gpu_name = _detect_amd_gpu_name(dev_path, host.cpu_name)
    elif include_nvidia:
        gpu = read_nvidia_smi()
    if gpu is None:
        gpu = read_intel_gpu(drm_root=drm_root, state=reader._intel_state)

    has_host = any(
        v is not None
        for v in (host.ram_total_bytes, host.cpu_pct, host.cpu_name, host.disk_read_mb_s)
    )
    if gpu is None and not has_host:
        return None
    if gpu is None:
        gpu = SysfsGpuInfo(card="host")

    gpu.cpu_name = gpu.cpu_name or host.cpu_name
    gpu.cpu_pct = gpu.cpu_pct if gpu.cpu_pct is not None else host.cpu_pct
    gpu.cpu_cores = gpu.cpu_cores or host.cpu_cores
    gpu.cpu_threads = gpu.cpu_threads or host.cpu_threads
    gpu.ram_used_bytes = gpu.ram_used_bytes if gpu.ram_used_bytes is not None else host.ram_used_bytes
    gpu.ram_total_bytes = gpu.ram_total_bytes if gpu.ram_total_bytes is not None else host.ram_total_bytes
    gpu.disk_read_mb_s = gpu.disk_read_mb_s if gpu.disk_read_mb_s is not None else host.disk_read_mb_s
    gpu.disk_write_mb_s = (
        gpu.disk_write_mb_s if gpu.disk_write_mb_s is not None else host.disk_write_mb_s
    )
    return gpu
