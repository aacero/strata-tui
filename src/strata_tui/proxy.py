"""Stdlib-only logging reverse proxy for per-job client and query telemetry.

Places a transparent streaming HTTP proxy in front of llama-server, gufo, Ollama,
vLLM, or Strata and exposes active/recent job metadata at GET /_strata/jobs
(and GET /v1/jobs). Zero third-party dependencies required.
"""

from __future__ import annotations

import argparse
import hmac
import http.client
import ipaddress
import json
import os
import secrets
import socket
import subprocess
import sys
import threading
import time
from collections import deque
from dataclasses import asdict, dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from strata_tui import __version__

DEFAULT_INFERENCE_PATHS: tuple[str, ...] = (
    "/v1/chat/completions",
    "/v1/completions",
    "/v1/responses",
    "/v1/embeddings",
    "/v1/messages",
    "/chat/completions",
    "/completions",
    "/completion",
    "/infill",
    "/embedding",
    "/embeddings",
    "/api/chat",
    "/api/generate",
    "/api/embed",
    "/api/embeddings",
)

_HOP_BY_HOP_HEADERS = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailers",
        "transfer-encoding",
        "upgrade",
    }
)

_MAX_REQUEST_INSPECT_BYTES = 8 * 1024 * 1024  # 8 MiB max buffered for JSON request parsing
_MAX_RESPONSE_INSPECT_BYTES = 1 * 1024 * 1024  # 1 MiB max buffered for non-stream JSON usage
_STREAM_CHUNK_SIZE = 16384


def _clean_preview(text: str, max_chars: int) -> str:
    collapsed = " ".join(text.split())
    if max_chars <= 0:
        return ""
    if len(collapsed) > max_chars:
        return collapsed[: max(0, max_chars - 1)] + "…"
    return collapsed


def _extract_content_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                itype = item.get("type")
                if itype in (None, "text", "input_text") and isinstance(item.get("text"), str):
                    parts.append(item["text"])
                elif itype in ("image_url", "input_image", "image"):
                    parts.append("[image]")
        return " ".join(parts)
    return ""


def extract_request_metadata(
    body: bytes,
    *,
    capture_prompts: bool = False,
    max_prompt_chars: int = 240,
) -> tuple[str | None, bool, str | None]:
    """Extract (model, stream, prompt_preview) from a JSON inference request body."""
    if not body:
        return None, False, None
    try:
        data = json.loads(body)
    except (ValueError, UnicodeDecodeError):
        return None, False, None
    if not isinstance(data, dict):
        return None, False, None

    model_raw = data.get("model")
    model = str(model_raw).strip() if model_raw else None
    stream = bool(data.get("stream", False))

    prompt_preview: str | None = None
    if capture_prompts and max_prompt_chars > 0:
        raw_text = ""
        messages = data.get("messages")
        if isinstance(messages, list) and messages:
            # Prefer the last user message; fall back to the last message with text.
            for msg in reversed(messages):
                if isinstance(msg, dict) and msg.get("role") == "user":
                    raw_text = _extract_content_text(msg.get("content"))
                    if raw_text:
                        break
            if not raw_text:
                for msg in reversed(messages):
                    if isinstance(msg, dict):
                        raw_text = _extract_content_text(msg.get("content"))
                        if raw_text:
                            break
        if not raw_text and isinstance(data.get("prompt"), str):
            raw_text = data["prompt"]
        if not raw_text and data.get("input") is not None:
            inp = data["input"]
            if isinstance(inp, str):
                raw_text = inp
            elif isinstance(inp, list) and inp:
                first = inp[-1]
                if isinstance(first, str):
                    raw_text = first
                elif isinstance(first, dict):
                    raw_text = _extract_content_text(first.get("content") or first.get("text"))
        if raw_text:
            prompt_preview = _clean_preview(raw_text, max_prompt_chars)

    return model, stream, prompt_preview


def _opt_int(val: Any) -> int | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def _opt_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def extract_usage_from_payload(data: dict[str, Any]) -> dict[str, Any]:
    """Extract normalized token/timing stats from OpenAI, llama-server, or Ollama JSON."""
    out: dict[str, Any] = {}
    if isinstance(data.get("model"), str) and data["model"]:
        out["model"] = data["model"]

    usage = data.get("usage")
    if isinstance(usage, dict):
        p_tok = _opt_int(usage.get("prompt_tokens") or usage.get("input_tokens"))
        o_tok = _opt_int(usage.get("completion_tokens") or usage.get("output_tokens"))
        if p_tok is not None:
            out["prompt_tokens"] = p_tok
        if o_tok is not None:
            out["output_tokens"] = o_tok
        details = usage.get("prompt_tokens_details")
        if isinstance(details, dict):
            cached = _opt_int(details.get("cached_tokens"))
            if cached is not None:
                out["reused_tokens"] = cached
        if "reused_tokens" not in out:
            cached = _opt_int(usage.get("cache_read_input_tokens"))
            if cached is not None:
                out["reused_tokens"] = cached

    timings = data.get("timings")
    if isinstance(timings, dict):
        p_tok = _opt_int(timings.get("prompt_n"))
        cached = _opt_int(timings.get("cache_n"))
        o_tok = _opt_int(timings.get("predicted_n"))
        dec_tps = _opt_float(timings.get("predicted_per_second"))
        if p_tok is not None:
            total_p = p_tok + (cached or 0)
            out.setdefault("prompt_tokens", total_p)
        if cached is not None:
            out.setdefault("reused_tokens", cached)
        if o_tok is not None:
            out.setdefault("output_tokens", o_tok)
        if dec_tps is not None:
            out["decode_tok_s"] = dec_tps

    # Ollama non-streaming/final chunk fields
    if "prompt_eval_count" in data:
        p_tok = _opt_int(data.get("prompt_eval_count"))
        if p_tok is not None:
            out.setdefault("prompt_tokens", p_tok)
    if "eval_count" in data:
        o_tok = _opt_int(data.get("eval_count"))
        if o_tok is not None:
            out.setdefault("output_tokens", o_tok)
    eval_dur = _opt_float(data.get("eval_duration"))
    eval_cnt = _opt_int(data.get("eval_count"))
    if eval_dur and eval_dur > 0 and eval_cnt and eval_cnt > 0:
        out.setdefault("decode_tok_s", eval_cnt / (eval_dur / 1_000_000_000.0))

    # Finish reason
    choices = data.get("choices")
    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
        fr = choices[0].get("finish_reason")
        if isinstance(fr, str) and fr:
            out["finish_reason"] = fr
    if data.get("done_reason") and isinstance(data["done_reason"], str):
        out.setdefault("finish_reason", data["done_reason"])
    if data.get("stop_type") and isinstance(data["stop_type"], str):
        out.setdefault("finish_reason", data["stop_type"])

    return out


class ClientResolver:
    """Resolves client IPs to friendly Tailscale hostnames (and optional reverse DNS)."""

    def __init__(
        self,
        *,
        use_tailscale: bool = True,
        use_rdns: bool = False,
        ttl_s: float = 60.0,
    ) -> None:
        self._use_tailscale = use_tailscale
        self._use_rdns = use_rdns
        self._ttl_s = ttl_s
        self._lock = threading.Lock()
        self._ts_map: dict[str, str] = {}
        self._ts_loaded_at = 0.0
        self._rdns_cache: dict[str, tuple[float, str | None]] = {}

    def resolve(self, ip: str | None) -> str | None:
        if not ip:
            return None
        cleaned = ip.strip()
        if cleaned in ("127.0.0.1", "::1", "localhost"):
            return socket.gethostname().split(".", 1)[0]

        if self._use_tailscale:
            self._maybe_refresh_tailscale()
            with self._lock:
                host = self._ts_map.get(cleaned)
            if host:
                return host

        if self._use_rdns:
            now = time.monotonic()
            with self._lock:
                cached = self._rdns_cache.get(cleaned)
            if cached is not None and (now - cached[0]) < self._ttl_s * 5:
                return cached[1]
            resolved: str | None = None
            try:
                resolved = socket.gethostbyaddr(cleaned)[0].split(".", 1)[0]
            except OSError:
                resolved = None
            with self._lock:
                self._rdns_cache[cleaned] = (now, resolved)
            if resolved:
                return resolved

        return None

    def _maybe_refresh_tailscale(self) -> None:
        now = time.monotonic()
        with self._lock:
            if self._ts_loaded_at > 0 and (now - self._ts_loaded_at) < self._ttl_s:
                return
            # Set early to prevent concurrent subprocess stampedes
            self._ts_loaded_at = now
        mapping: dict[str, str] = {}
        try:
            proc = subprocess.run(
                ["tailscale", "status", "--json"],
                capture_output=True,
                text=True,
                timeout=2.0,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout:
                data = json.loads(proc.stdout)
                if isinstance(data, dict):
                    nodes: list[dict[str, Any]] = []
                    if isinstance(data.get("Self"), dict):
                        nodes.append(data["Self"])
                    peers = data.get("Peer")
                    if isinstance(peers, dict):
                        nodes.extend(p for p in peers.values() if isinstance(p, dict))
                    for node in nodes:
                        dns_name = str(node.get("DNSName") or "").rstrip(".")
                        host_name = str(node.get("HostName") or "").strip()
                        label = dns_name.split(".", 1)[0] if dns_name else host_name
                        if not label:
                            continue
                        for tip in node.get("TailscaleIPs") or []:
                            if isinstance(tip, str) and tip:
                                mapping[tip] = label
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
        if mapping:
            with self._lock:
                self._ts_map = mapping


@dataclass
class ProxyJob:
    """In-flight or completed HTTP inference job observed by the proxy."""

    id: str
    state: str  # "running" | "done" | "error" | "cancelled"
    method: str
    path: str
    started_at: float
    client_ip: str | None = None
    client_host: str | None = None
    client_user: str | None = None
    user_agent: str | None = None
    model: str | None = None
    stream: bool = False
    prompt_preview: str | None = None
    finished_at: float | None = None
    duration_s: float | None = None
    first_byte_s: float | None = None
    status_code: int | None = None
    finish_reason: str | None = None
    prompt_tokens: int | None = None
    reused_tokens: int | None = None
    output_tokens: int | None = None
    decode_tok_s: float | None = None
    bytes_in: int = 0
    bytes_out: int = 0
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class JobRegistry:
    """Thread-safe registry of active and recent jobs."""

    def __init__(self, max_recent: int = 200) -> None:
        self._lock = threading.Lock()
        self._active: dict[str, ProxyJob] = {}
        self._recent: deque[ProxyJob] = deque(maxlen=max_recent)
        self._total = 0

    def start(self, job: ProxyJob) -> None:
        with self._lock:
            self._active[job.id] = job
            self._total += 1

    def update(self, job_id: str, **fields: Any) -> None:
        with self._lock:
            job = self._active.get(job_id)
            if job is None:
                return
            for key, val in fields.items():
                if val is not None and hasattr(job, key):
                    setattr(job, key, val)

    def finish(
        self,
        job_id: str,
        *,
        state: str,
        status_code: int | None = None,
        error: str | None = None,
        bytes_out: int | None = None,
        extra: dict[str, Any] | None = None,
    ) -> None:
        now = time.time()
        with self._lock:
            job = self._active.pop(job_id, None)
            if job is None:
                return
            job.state = state
            job.finished_at = now
            job.duration_s = max(0.0, now - job.started_at)
            if status_code is not None:
                job.status_code = status_code
            if error is not None:
                job.error = error
            if bytes_out is not None:
                job.bytes_out = bytes_out
            if extra:
                for key, val in extra.items():
                    if val is not None and hasattr(job, key):
                        setattr(job, key, val)
            self._recent.appendleft(job)

    def snapshot(self, limit: int = 100) -> dict[str, Any]:
        clamped = max(1, min(500, limit))
        now = time.time()
        with self._lock:
            active_list = []
            for job in sorted(self._active.values(), key=lambda j: j.started_at, reverse=True):
                d = job.to_dict()
                d["duration_s"] = max(0.0, now - job.started_at)
                active_list.append(d)
            recent_list = [job.to_dict() for job in list(self._recent)[:clamped]]
            total = self._total
        return {
            "active": active_list,
            "recent": recent_list,
            "total_jobs": total,
        }


def _parse_host_port(spec: str) -> tuple[str, int]:
    if spec.startswith("["):
        # IPv6 literal like [::1]:18081
        host_part, _, rest = spec[1:].partition("]")
        port = int(rest.lstrip(":"))
        return host_part, port
    host_part, sep, port_part = spec.rpartition(":")
    if not sep:
        raise ValueError(f"Expected HOST:PORT, got {spec!r}")
    return host_part or "127.0.0.1", int(port_part)


def _extract_client_ip(headers: Any, socket_ip: str) -> str:
    xff = headers.get("X-Forwarded-For", "")
    if xff:
        candidate = xff.split(",", 1)[0].strip()
        try:
            ipaddress.ip_address(candidate)
            return candidate
        except ValueError:
            pass
    xri = headers.get("X-Real-Ip", "").strip()
    if xri:
        try:
            ipaddress.ip_address(xri)
            return xri
        except ValueError:
            pass
    return socket_ip


def _read_chunked_body(rfile: Any, max_bytes: int) -> tuple[bytes, int]:
    """Decode an HTTP Transfer-Encoding: chunked request body."""
    chunks: list[bytes] = []
    total = 0
    while True:
        size_line = rfile.readline(65536)
        if not size_line:
            break
        size_str = size_line.split(b";", 1)[0].strip()
        if not size_str:
            continue
        chunk_len = int(size_str, 16)
        if chunk_len == 0:
            # Consume optional trailing headers until blank line
            while True:
                trailer = rfile.readline(65536)
                if not trailer or trailer in (b"\r\n", b"\n"):
                    break
            break
        remaining = chunk_len
        while remaining > 0:
            piece = rfile.read(min(remaining, _STREAM_CHUNK_SIZE))
            if not piece:
                break
            total += len(piece)
            if total <= max_bytes:
                chunks.append(piece)
            remaining -= len(piece)
        # Consume trailing CRLF after chunk payload
        rfile.readline(4)
    return b"".join(chunks), total


class _JobProxyHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def handle_error(self, request: Any, client_address: Any) -> None:
        exc = sys.exc_info()[1]
        if isinstance(exc, (BrokenPipeError, ConnectionResetError)):
            return
        super().handle_error(request, client_address)


def create_job_proxy_server(
    listen_host: str,
    listen_port: int,
    upstream_url: str,
    *,
    capture_prompts: bool = False,
    max_prompt_chars: int = 240,
    max_jobs: int = 200,
    token: str | None = None,
    use_tailscale: bool = True,
    use_rdns: bool = False,
    upstream_timeout: float = 600.0,
    inference_paths: tuple[str, ...] = DEFAULT_INFERENCE_PATHS,
) -> ThreadingHTTPServer:
    """Create a streaming HTTP reverse proxy recording per-job metadata."""
    parsed = urlparse(upstream_url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError(f"Invalid upstream URL: {upstream_url!r}")
    upstream_scheme = parsed.scheme
    upstream_host = parsed.hostname
    upstream_port = parsed.port or (443 if upstream_scheme == "https" else 80)
    upstream_base_path = parsed.path.rstrip("/")
    upstream_label = f"{upstream_scheme}://{upstream_host}:{upstream_port}{upstream_base_path}"
    tracked_paths = frozenset(p.rstrip("/") for p in inference_paths)

    registry = JobRegistry(max_recent=max_jobs)
    resolver = ClientResolver(use_tailscale=use_tailscale, use_rdns=use_rdns)
    hostname = socket.gethostname().split(".", 1)[0]

    class JobProxyHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        server_version = f"strata-job-proxy/{__version__}"

        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, status: int, body: dict[str, Any]) -> None:
            raw = json.dumps(body).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(raw)

        def _authorized(self) -> bool:
            if not token:
                return True
            auth = self.headers.get("Authorization", "")
            if not auth.startswith("Bearer "):
                return False
            supplied = auth[len("Bearer ") :].strip()
            return hmac.compare_digest(supplied, token)

        def _handle_meta(self, path: str, query: str) -> bool:
            if path == "/_strata/health":
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "status": "ok",
                        "service": "strata-job-proxy",
                        "version": __version__,
                        "hostname": hostname,
                        "upstream": upstream_label,
                        "capture_prompts": capture_prompts,
                    },
                )
                return True

            if path in ("/_strata/jobs", "/v1/jobs"):
                if not self._authorized():
                    self._send_json(HTTPStatus.UNAUTHORIZED, {"error": "unauthorized"})
                    return True
                qs = parse_qs(query)
                try:
                    limit = int(qs.get("limit", ["100"])[0])
                except ValueError:
                    limit = 100
                snap = registry.snapshot(limit=limit)
                snap.update(
                    {
                        "service": "strata-job-proxy",
                        "version": __version__,
                        "hostname": hostname,
                        "upstream": upstream_label,
                        "capture_prompts": capture_prompts,
                        "sampled_at": time.time(),
                    }
                )
                self._send_json(HTTPStatus.OK, snap)
                return True

            return False

        def _open_upstream(self) -> http.client.HTTPConnection:
            if upstream_scheme == "https":
                return http.client.HTTPSConnection(upstream_host, upstream_port, timeout=upstream_timeout)
            return http.client.HTTPConnection(upstream_host, upstream_port, timeout=upstream_timeout)

        def _proxy_request(self) -> None:
            parsed_req = urlparse(self.path)
            path = parsed_req.path
            if self._handle_meta(path, parsed_req.query):
                return

            norm_path = path.rstrip("/") or "/"
            should_track = self.command == "POST" and norm_path in tracked_paths

            # Read request body
            te = self.headers.get("Transfer-Encoding", "").lower()
            if "chunked" in te:
                req_body, bytes_in = _read_chunked_body(self.rfile, _MAX_REQUEST_INSPECT_BYTES)
            else:
                cl_raw = self.headers.get("Content-Length")
                try:
                    cl = int(cl_raw) if cl_raw else 0
                except ValueError:
                    cl = 0
                req_body = self.rfile.read(cl) if cl > 0 else b""
                bytes_in = len(req_body)

            job_id: str | None = None
            started_at = time.time()
            started_mono = time.monotonic()
            if should_track:
                socket_ip = self.client_address[0]
                client_ip = _extract_client_ip(self.headers, socket_ip)
                client_host = resolver.resolve(client_ip)
                client_user = (self.headers.get("Tailscale-User-Login") or "").strip() or None
                ua_raw = (self.headers.get("User-Agent") or "").strip()
                user_agent = ua_raw[:120] if ua_raw else None
                model, stream, prompt_preview = extract_request_metadata(
                    req_body,
                    capture_prompts=capture_prompts,
                    max_prompt_chars=max_prompt_chars,
                )
                job_id = secrets.token_hex(5)
                registry.start(
                    ProxyJob(
                        id=job_id,
                        state="running",
                        method=self.command,
                        path=norm_path,
                        started_at=started_at,
                        client_ip=client_ip,
                        client_host=client_host,
                        client_user=client_user,
                        user_agent=user_agent,
                        model=model,
                        stream=stream,
                        prompt_preview=prompt_preview,
                        bytes_in=bytes_in,
                    )
                )

            # Build forwarded headers
            fwd_headers: dict[str, str] = {}
            for key, val in self.headers.items():
                lk = key.lower()
                if lk in _HOP_BY_HOP_HEADERS or lk in ("host", "content-length"):
                    continue
                fwd_headers[key] = val
            # Explicitly prevent compressed upstream responses when inspecting usage JSON
            if should_track:
                fwd_headers["Accept-Encoding"] = "identity"
            fwd_headers["Host"] = (
                f"{upstream_host}:{upstream_port}"
                if upstream_port not in (80, 443)
                else upstream_host
            )
            socket_ip = self.client_address[0]
            existing_xff = self.headers.get("X-Forwarded-For", "").strip()
            fwd_headers["X-Forwarded-For"] = f"{existing_xff}, {socket_ip}" if existing_xff else socket_ip
            fwd_headers.setdefault("X-Forwarded-Proto", "http")
            if req_body or self.command in ("POST", "PUT", "PATCH"):
                fwd_headers["Content-Length"] = str(len(req_body))

            upstream_path = f"{upstream_base_path}{self.path}" or "/"
            conn: http.client.HTTPConnection | None = None
            bytes_out = 0
            status_code: int | None = None
            extra: dict[str, Any] = {}
            first_byte_recorded = False

            try:
                conn = self._open_upstream()
                conn.request(
                    self.command,
                    upstream_path,
                    body=req_body if req_body else None,
                    headers=fwd_headers,
                )
                resp = conn.getresponse()
                status_code = resp.status
                ctype = (resp.getheader("Content-Type") or "").lower()
                is_sse = "text/event-stream" in ctype
                is_json = "application/json" in ctype
                is_ndjson = "ndjson" in ctype

                if job_id is not None:
                    registry.update(job_id, status_code=status_code)

                self.send_response(resp.status, resp.reason)
                for hkey, hval in resp.getheaders():
                    if hkey.lower() in _HOP_BY_HOP_HEADERS or hkey.lower() == "content-length":
                        continue
                    self.send_header(hkey, hval)

                # For non-streaming responses with a known Content-Length, preserve it so
                # standard HTTP/1.1 clients know the exact length. Otherwise close on EOF.
                upstream_cl = resp.getheader("Content-Length")
                if self.command == "HEAD" or resp.status in (204, 304):
                    self.send_header("Content-Length", "0")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    if job_id is not None:
                        state = "done" if status_code < 400 else "error"
                        registry.finish(job_id, state=state, status_code=status_code, bytes_out=0)
                    return

                use_chunked = False
                if upstream_cl is not None:
                    self.send_header("Content-Length", upstream_cl)
                    self.send_header("Connection", "close")
                else:
                    use_chunked = True
                    self.send_header("Transfer-Encoding", "chunked")
                    self.send_header("Connection", "close")
                self.end_headers()

                json_buf = bytearray() if (job_id and is_json and not is_sse) else None
                line_buf = bytearray() if (job_id and (is_sse or is_ndjson)) else None

                while True:
                    chunk = resp.read1(_STREAM_CHUNK_SIZE)
                    if not chunk:
                        break
                    if job_id is not None and not first_byte_recorded:
                        first_byte_recorded = True
                        fb = max(0.0, time.monotonic() - started_mono)
                        registry.update(job_id, first_byte_s=fb)

                    if use_chunked:
                        self.wfile.write(f"{len(chunk):x}\r\n".encode("ascii"))
                        self.wfile.write(chunk)
                        self.wfile.write(b"\r\n")
                    else:
                        self.wfile.write(chunk)
                    self.wfile.flush()
                    bytes_out += len(chunk)

                    if json_buf is not None and len(json_buf) < _MAX_RESPONSE_INSPECT_BYTES:
                        json_buf.extend(chunk[: _MAX_RESPONSE_INSPECT_BYTES - len(json_buf)])

                    if line_buf is not None:
                        line_buf.extend(chunk)
                        while b"\n" in line_buf:
                            nl = line_buf.index(b"\n")
                            raw_line = bytes(line_buf[:nl]).strip()
                            del line_buf[: nl + 1]
                            _inspect_stream_line(raw_line, is_sse=is_sse, extra=extra)
                        # Bound partial line length to avoid unbounded memory growth
                        if len(line_buf) > 131072:
                            line_buf.clear()

                if use_chunked:
                    self.wfile.write(b"0\r\n\r\n")
                    self.wfile.flush()

                if job_id is not None:
                    if json_buf is not None and bytes_out <= _MAX_RESPONSE_INSPECT_BYTES:
                        try:
                            payload = json.loads(json_buf)
                            if isinstance(payload, dict):
                                extra.update(extract_usage_from_payload(payload))
                        except (ValueError, UnicodeDecodeError):
                            pass
                    if line_buf:
                        _inspect_stream_line(bytes(line_buf).strip(), is_sse=is_sse, extra=extra)
                    state = "done" if status_code < 400 else "error"
                    registry.finish(
                        job_id,
                        state=state,
                        status_code=status_code,
                        bytes_out=bytes_out,
                        extra=extra,
                    )

            except (BrokenPipeError, ConnectionResetError):
                if job_id is not None:
                    registry.finish(
                        job_id,
                        state="cancelled",
                        status_code=status_code,
                        bytes_out=bytes_out,
                        error="client disconnected",
                        extra=extra,
                    )
            except (OSError, http.client.HTTPException) as exc:
                err_msg = str(exc)[:160]
                if status_code is None:
                    try:
                        self._send_json(
                            HTTPStatus.BAD_GATEWAY,
                            {"error": f"upstream error: {err_msg}"},
                        )
                    except OSError:
                        pass
                if job_id is not None:
                    registry.finish(
                        job_id,
                        state="error",
                        status_code=status_code or HTTPStatus.BAD_GATEWAY,
                        bytes_out=bytes_out,
                        error=err_msg,
                        extra=extra,
                    )
            finally:
                if conn is not None:
                    try:
                        conn.close()
                    except OSError:
                        pass

        def do_GET(self) -> None:  # noqa: N802
            self._proxy_request()

        def do_POST(self) -> None:  # noqa: N802
            self._proxy_request()

        def do_PUT(self) -> None:  # noqa: N802
            self._proxy_request()

        def do_DELETE(self) -> None:  # noqa: N802
            self._proxy_request()

        def do_PATCH(self) -> None:  # noqa: N802
            self._proxy_request()

        def do_HEAD(self) -> None:  # noqa: N802
            self._proxy_request()

        def do_OPTIONS(self) -> None:  # noqa: N802
            self._proxy_request()

    return _JobProxyHTTPServer((listen_host, listen_port), JobProxyHandler)


def _inspect_stream_line(raw_line: bytes, *, is_sse: bool, extra: dict[str, Any]) -> None:
    if not raw_line:
        return
    if is_sse:
        if not raw_line.startswith(b"data:"):
            return
        payload_bytes = raw_line[5:].strip()
        if not payload_bytes or payload_bytes == b"[DONE]":
            return
    else:
        payload_bytes = raw_line
    # Cheap filter before parsing JSON on every streamed token delta
    if not any(
        marker in payload_bytes
        for marker in (
            b'"usage"',
            b'"timings"',
            b'"finish_reason"',
            b'"eval_count"',
            b'"done_reason"',
            b'"stop_type"',
        )
    ):
        return
    try:
        data = json.loads(payload_bytes)
    except (ValueError, UnicodeDecodeError):
        return
    if isinstance(data, dict):
        extra.update(extract_usage_from_payload(data))


def _resolve_token(token_env: str | None, token_file: str | None) -> str | None:
    if token_env:
        val = os.environ.get(token_env, "").strip()
        if val:
            return val
    if token_file:
        try:
            val = Path(token_file).expanduser().read_text(encoding="utf-8").strip()
            if val:
                return val
        except OSError:
            pass
    return None


def run_job_proxy(
    listen: str = "127.0.0.1:18081",
    upstream: str = "http://127.0.0.1:8081",
    *,
    capture_prompts: bool = False,
    max_prompt_chars: int = 240,
    max_jobs: int = 200,
    token_env: str | None = None,
    token_file: str | None = None,
    use_tailscale: bool = True,
    use_rdns: bool = False,
    upstream_timeout: float = 600.0,
) -> None:
    """Run the logging reverse proxy in the foreground."""
    host, port = _parse_host_port(listen)
    token = _resolve_token(token_env, token_file)
    httpd = create_job_proxy_server(
        listen_host=host,
        listen_port=port,
        upstream_url=upstream,
        capture_prompts=capture_prompts,
        max_prompt_chars=max_prompt_chars,
        max_jobs=max_jobs,
        token=token,
        use_tailscale=use_tailscale,
        use_rdns=use_rdns,
        upstream_timeout=upstream_timeout,
    )
    prompt_note = f"prompts=on (max {max_prompt_chars} chars)" if capture_prompts else "prompts=off"
    auth_note = "auth=bearer" if token else "auth=none"
    print(
        f"strata-job-proxy v{__version__} listening on http://{host}:{port} -> {upstream} "
        f"({prompt_note}, {auth_note}, jobs=/_strata/jobs)",
        flush=True,
    )
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()


def main(argv: list[str] | None = None) -> None:
    """Stdlib-only CLI entrypoint (`python3 -m strata_tui.proxy`)."""
    p = argparse.ArgumentParser(description="Logging reverse proxy exposing per-job metadata")
    p.add_argument(
        "--listen",
        default="127.0.0.1:18081",
        help="Listen HOST:PORT (default: 127.0.0.1:18081)",
    )
    p.add_argument(
        "--upstream",
        default="http://127.0.0.1:8081",
        help="Upstream inference server URL (default: http://127.0.0.1:8081)",
    )
    p.add_argument(
        "--capture-prompts",
        action="store_true",
        help="Record truncated prompt/query previews (default: off for privacy)",
    )
    p.add_argument(
        "--max-prompt-chars",
        type=int,
        default=240,
        help="Max characters stored per prompt preview (default: 240)",
    )
    p.add_argument(
        "--max-jobs",
        type=int,
        default=200,
        help="Max completed jobs kept in memory (default: 200)",
    )
    p.add_argument(
        "--jobs-token-env",
        default=None,
        help="Env var holding optional Bearer token for /_strata/jobs and /v1/jobs",
    )
    p.add_argument(
        "--jobs-token-file",
        default=None,
        help="File path holding optional Bearer token for /_strata/jobs and /v1/jobs",
    )
    p.add_argument(
        "--no-tailscale-names",
        action="store_true",
        help="Disable IP->hostname lookup via `tailscale status --json`",
    )
    p.add_argument(
        "--rdns",
        action="store_true",
        help="Enable reverse DNS fallback for client hostnames",
    )
    p.add_argument(
        "--timeout",
        type=float,
        default=600.0,
        help="Upstream socket timeout in seconds (default: 600)",
    )
    args = p.parse_args(argv)
    run_job_proxy(
        listen=args.listen,
        upstream=args.upstream,
        capture_prompts=args.capture_prompts,
        max_prompt_chars=args.max_prompt_chars,
        max_jobs=args.max_jobs,
        token_env=args.jobs_token_env,
        token_file=args.jobs_token_file,
        use_tailscale=not args.no_tailscale_names,
        use_rdns=args.rdns,
        upstream_timeout=args.timeout,
    )


if __name__ == "__main__":
    main()
