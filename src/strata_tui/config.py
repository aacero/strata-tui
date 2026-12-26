"""Server configuration loading (CLI flags + ~/.config/strata-tui/servers.toml)."""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

DEFAULT_CONFIG_PATH = Path.home() / ".config" / "strata-tui" / "servers.toml"

_BACKEND_ALIASES = {
    "auto": "auto",
    "strata": "strata",
    "llamacpp": "llamacpp",
    "llama.cpp": "llamacpp",
    "llama-server": "llamacpp",
    "llama": "llamacpp",
    "vllm": "vllm",
    "sglang": "vllm",
    "ollama": "ollama",
}


def normalize_backend(value: str | None) -> str:
    """Normalize a backend name or alias into a canonical identifier."""
    if not value:
        return "auto"
    key = value.strip().lower()
    if key in _BACKEND_ALIASES:
        return _BACKEND_ALIASES[key]
    supported = ", ".join(sorted({"auto", "strata", "llamacpp", "vllm", "ollama"}))
    raise ValueError(f"Unknown backend {value!r}; expected one of: {supported}")


@dataclass
class ServerConfig:
    """Configuration for a single monitored inference server."""

    name: str
    url: str
    backend: str = "auto"
    gpu_agent: str | None = None
    api_key_env: str | None = None
    api_key_file: str | None = None
    gpu_agent_token_env: str | None = None
    jobs_url: str | None = None
    jobs_token_env: str | None = None
    jobs_token_file: str | None = None
    enable_sysfs: bool | None = None

    def resolve_api_key(self) -> str | None:
        if self.api_key_env:
            val = os.environ.get(self.api_key_env, "").strip()
            if val:
                return val
        if self.api_key_file:
            try:
                val = Path(self.api_key_file).expanduser().read_text(encoding="utf-8").strip()
                if val:
                    return val
            except OSError:
                return None
        return None

    def resolve_gpu_agent_token(self) -> str | None:
        if not self.gpu_agent_token_env:
            return None
        val = os.environ.get(self.gpu_agent_token_env, "").strip()
        return val or None

    def resolve_jobs_token(self) -> str | None:
        if self.jobs_token_env:
            val = os.environ.get(self.jobs_token_env, "").strip()
            if val:
                return val
        if self.jobs_token_file:
            try:
                val = Path(self.jobs_token_file).expanduser().read_text(encoding="utf-8").strip()
                if val:
                    return val
            except OSError:
                return None
        return None


@dataclass
class AppConfig:
    """Top-level configuration resolved from CLI arguments and/or TOML."""

    servers: list[ServerConfig]
    interval: float = 1.0


def infer_server_name(url: str) -> str:
    """Derive a clean short display name from a server URL."""
    parsed = urlparse(url)
    host = parsed.hostname or url
    if host in ("127.0.0.1", "localhost", "::1"):
        port = parsed.port
        return f"local:{port}" if port and port != 8081 else "local"
    return host


def parse_server_spec(spec: str, *, disable_sysfs: bool = False) -> ServerConfig:
    """Parse a --server flag like 'strix-01=http://host:8081[,gpu=http://host:8089][,key=ENV]'.

    Also accepts bare URLs like 'http://host:8081'.
    """
    parts = [p.strip() for p in spec.split(",") if p.strip()]
    if not parts:
        raise ValueError(f"Empty --server specification: {spec!r}")

    first = parts[0]
    if "://" in first:
        idx = first.find("=")
        scheme_idx = first.find("://")
        if 0 < idx < scheme_idx:
            name = first[:idx].strip()
            url = first[idx + 1 :].strip()
        else:
            url = first
            name = infer_server_name(url)
    else:
        raise ValueError(
            f"Invalid --server value {spec!r}: expected '[name=]http(s)://host:port'"
        )

    backend = "auto"
    gpu_agent: str | None = None
    api_key_env: str | None = None
    api_key_file: str | None = None
    gpu_agent_token_env: str | None = None
    jobs_url: str | None = None
    jobs_token_env: str | None = None
    jobs_token_file: str | None = None

    for extra in parts[1:]:
        if "=" not in extra:
            raise ValueError(f"Invalid --server option {extra!r}; expected key=value")
        k, v = extra.split("=", 1)
        k = k.strip().lower()
        v = v.strip()
        if k in ("backend", "type", "engine"):
            backend = normalize_backend(v)
        elif k in ("gpu", "gpu_agent", "agent"):
            gpu_agent = v
        elif k in ("key", "api_key_env"):
            api_key_env = v
        elif k in ("key_file", "api_key_file"):
            api_key_file = v
        elif k in ("gpu_token", "gpu_agent_token_env"):
            gpu_agent_token_env = v
        elif k in ("jobs", "jobs_url"):
            jobs_url = v
        elif k in ("jobs_token", "jobs_token_env"):
            jobs_token_env = v
        elif k in ("jobs_token_file",):
            jobs_token_file = v
        else:
            raise ValueError(f"Unknown --server option {k!r}")

    return ServerConfig(
        name=name or infer_server_name(url),
        url=url.rstrip("/"),
        backend=backend,
        gpu_agent=gpu_agent.rstrip("/") if gpu_agent else None,
        api_key_env=api_key_env,
        api_key_file=api_key_file,
        gpu_agent_token_env=gpu_agent_token_env,
        jobs_url=jobs_url.rstrip("/") if jobs_url else None,
        jobs_token_env=jobs_token_env,
        jobs_token_file=jobs_token_file,
        enable_sysfs=False if disable_sysfs else None,
    )


def load_toml_config(path: Path, *, disable_sysfs: bool = False) -> AppConfig:
    """Load servers and defaults from a TOML configuration file."""
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    interval = float(data.get("interval", 1.0))
    raw_servers = data.get("servers") or []
    if not isinstance(raw_servers, list) or not raw_servers:
        raise ValueError(f"Config {path} must define at least one [[servers]] entry")

    servers: list[ServerConfig] = []
    for i, item in enumerate(raw_servers):
        if not isinstance(item, dict) or not item.get("url"):
            raise ValueError(f"Config {path}: servers[{i}] is missing 'url'")
        url = str(item["url"]).strip().rstrip("/")
        name = str(item.get("name") or infer_server_name(url)).strip()
        gpu_agent = item.get("gpu_agent")
        if gpu_agent is not None:
            gpu_agent = str(gpu_agent).strip().rstrip("/") or None
        jobs_url = item.get("jobs_url")
        if jobs_url is not None:
            jobs_url = str(jobs_url).strip().rstrip("/") or None
        sysfs_opt = item.get("sysfs")
        enable_sysfs: bool | None
        if disable_sysfs:
            enable_sysfs = False
        elif sysfs_opt is not None:
            enable_sysfs = bool(sysfs_opt)
        else:
            enable_sysfs = None
        servers.append(
            ServerConfig(
                name=name,
                url=url,
                backend=normalize_backend(
                    str(item["backend"]) if item.get("backend") is not None else None
                ),
                gpu_agent=gpu_agent,
                api_key_env=str(item["api_key_env"]).strip() if item.get("api_key_env") else None,
                api_key_file=str(item["api_key_file"]).strip() if item.get("api_key_file") else None,
                gpu_agent_token_env=(
                    str(item["gpu_agent_token_env"]).strip()
                    if item.get("gpu_agent_token_env")
                    else None
                ),
                jobs_url=jobs_url,
                jobs_token_env=(
                    str(item["jobs_token_env"]).strip() if item.get("jobs_token_env") else None
                ),
                jobs_token_file=(
                    str(item["jobs_token_file"]).strip() if item.get("jobs_token_file") else None
                ),
                enable_sysfs=enable_sysfs,
            )
        )

    return AppConfig(servers=servers, interval=interval)
