"""Tiny read-only HTTP server exposing local DRM/AMDGPU sysfs metrics for remote dashboards."""

from __future__ import annotations

import argparse
import hmac
import json
import os
import socket
import sys
import time
from dataclasses import asdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from strata_tui import __version__
from strata_tui.hardware import HostMetricsReader, read_local_hardware


def build_gpu_payload(
    drm_root: Path = Path("/sys/class/drm"),
    host_reader: HostMetricsReader | None = None,
    *,
    include_nvidia: bool = True,
) -> dict[str, Any]:
    """Build JSON-serializable GPU/GTT + host CPU/RAM/disk telemetry payload."""
    info = read_local_hardware(
        drm_root=drm_root,
        host_reader=host_reader,
        include_nvidia=include_nvidia,
    )
    payload: dict[str, Any] = {
        "service": "strata-gpu-agent",
        "version": __version__,
        "hostname": socket.gethostname(),
        "sampled_at": time.time(),
        "available": info is not None,
    }
    if info is not None:
        payload.update(asdict(info))
    return payload


class _GpuAgentHTTPServer(ThreadingHTTPServer):
    """ThreadingHTTPServer that suppresses noisy tracebacks on client disconnect."""

    allow_reuse_address = True
    daemon_threads = True

    def handle_error(self, request: Any, client_address: Any) -> None:
        exc = sys.exc_info()[1]
        if isinstance(exc, (BrokenPipeError, ConnectionResetError)):
            return
        super().handle_error(request, client_address)


def create_gpu_agent_server(
    host: str = "0.0.0.0",
    port: int = 8089,
    *,
    token: str | None = None,
    drm_root: Path = Path("/sys/class/drm"),
    proc_root: Path = Path("/proc"),
) -> ThreadingHTTPServer:
    """Create a read-only ThreadingHTTPServer exposing /gpu, /host, and /health."""
    host_reader = HostMetricsReader(proc_root=proc_root)
    # Prime CPU/disk baseline so the very first HTTP poll has delta metrics if possible
    host_reader.read()

    class GpuAgentHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        server_version = f"strata-gpu-agent/{__version__}"

        def log_message(self, format: str, *args: Any) -> None:
            # Keep stdout/stderr quiet unless errors occur
            return

        def _send_json(self, status: int, body: dict[str, Any]) -> None:
            raw = json.dumps(body).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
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

        def do_GET(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            if path == "/health":
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "status": "ok",
                        "service": "strata-gpu-agent",
                        "version": __version__,
                        "hostname": socket.gethostname(),
                    },
                )
                return

            if path in ("/gpu", "/host", "/v1/gpu", "/"):
                if not self._authorized():
                    self._send_json(HTTPStatus.UNAUTHORIZED, {"error": "unauthorized"})
                    return
                self._send_json(
                    HTTPStatus.OK,
                    build_gpu_payload(drm_root=drm_root, host_reader=host_reader),
                )
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})

    return _GpuAgentHTTPServer((host, port), GpuAgentHandler)


def run_gpu_agent(
    host: str = "0.0.0.0",
    port: int = 8089,
    *,
    token_env: str | None = None,
) -> None:
    """Run the read-only GPU sysfs HTTP agent in the foreground."""
    token = os.environ.get(token_env, "").strip() if token_env else None
    httpd = create_gpu_agent_server(host=host, port=port, token=token or None)
    auth_note = f" (Bearer auth via ${token_env})" if token else " (unauthenticated read-only)"
    print(f"strata-gpu-agent v{__version__} listening on http://{host}:{port}/gpu{auth_note}", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()


def main(argv: list[str] | None = None) -> None:
    """Stdlib-only CLI entrypoint (`python3 -m strata_tui.agent`) for hosts without uv/httpx."""
    p = argparse.ArgumentParser(description="Read-only GPU/host telemetry HTTP exporter")
    p.add_argument("--host", default="0.0.0.0", help="Bind address (default: 0.0.0.0)")
    p.add_argument("--port", type=int, default=8089, help="Bind port (default: 8089)")
    p.add_argument("--token-env", default=None, help="Env var holding optional Bearer token")
    args = p.parse_args(argv)
    run_gpu_agent(host=args.host, port=args.port, token_env=args.token_env)


if __name__ == "__main__":
    main()
