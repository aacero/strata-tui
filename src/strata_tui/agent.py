"""Tiny read-only HTTP server exposing local DRM/AMDGPU sysfs metrics for remote dashboards."""

from __future__ import annotations

import hmac
import json
import os
import socket
import time
from dataclasses import asdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from strata_tui import __version__
from strata_tui.hardware import read_sysfs_gpu


def build_gpu_payload(drm_root: Path = Path("/sys/class/drm")) -> dict[str, Any]:
    """Build JSON-serializable GPU/GTT telemetry payload from Linux DRM/hwmon sysfs."""
    info = read_sysfs_gpu(drm_root=drm_root)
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


def create_gpu_agent_server(
    host: str = "0.0.0.0",
    port: int = 8089,
    *,
    token: str | None = None,
    drm_root: Path = Path("/sys/class/drm"),
) -> ThreadingHTTPServer:
    """Create a read-only ThreadingHTTPServer exposing /gpu and /health."""

    class GpuAgentHandler(BaseHTTPRequestHandler):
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

            if path in ("/gpu", "/v1/gpu", "/"):
                if not self._authorized():
                    self._send_json(HTTPStatus.UNAUTHORIZED, {"error": "unauthorized"})
                    return
                self._send_json(HTTPStatus.OK, build_gpu_payload(drm_root=drm_root))
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})

    return ThreadingHTTPServer((host, port), GpuAgentHandler)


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
