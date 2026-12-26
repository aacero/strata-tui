"""Tests for strata-job-proxy, jobs config/polling, and TUI job display."""

from __future__ import annotations

import json
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import httpx
import pytest
from textual.widgets import DataTable

from strata_tui.app import StrataDashboardApp
from strata_tui.client import StrataPoller
from strata_tui.config import ServerConfig, load_toml_config, parse_server_spec
from strata_tui.modals import RequestDetailModal
from strata_tui.models import JobRecord, StrataSnapshot
from strata_tui.proxy import (
    create_job_proxy_server,
    extract_request_metadata,
    extract_usage_from_payload,
)
from strata_tui.widgets import FleetActivityPanel


def test_extract_request_metadata_privacy_default() -> None:
    body = json.dumps(
        {
            "model": "qwen4-35b",
            "stream": True,
            "messages": [
                {"role": "system", "content": "You are helpful."},
                {"role": "user", "content": "secret question here"},
            ],
        }
    ).encode()
    model, stream, preview = extract_request_metadata(body, capture_prompts=False)
    assert model == "qwen4-35b"
    assert stream is True
    assert preview is None

    model2, stream2, preview2 = extract_request_metadata(
        body, capture_prompts=True, max_prompt_chars=12
    )
    assert model2 == "qwen4-35b"
    assert stream2 is True
    assert preview2 == "secret ques…"


def test_extract_request_metadata_formats() -> None:
    multimodal = json.dumps(
        {
            "model": "vision-m",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "describe   this\nphoto"},
                        {"type": "image_url", "image_url": {"url": "data:image/png;base64,abc"}},
                    ],
                }
            ],
        }
    ).encode()
    _, _, prev = extract_request_metadata(multimodal, capture_prompts=True)
    assert prev == "describe this photo [image]"

    completion = json.dumps({"model": "c-m", "prompt": "once upon a time"}).encode()
    model, stream, prev = extract_request_metadata(completion, capture_prompts=True)
    assert (model, stream, prev) == ("c-m", False, "once upon a time")

    responses_api = json.dumps({"model": "r-m", "input": "hello responses"}).encode()
    model, _, prev = extract_request_metadata(responses_api, capture_prompts=True)
    assert (model, prev) == ("r-m", "hello responses")


def test_extract_usage_from_payload_variants() -> None:
    openai_payload = {
        "model": "gpt-local",
        "choices": [{"finish_reason": "stop"}],
        "usage": {
            "prompt_tokens": 120,
            "completion_tokens": 45,
            "prompt_tokens_details": {"cached_tokens": 80},
        },
        "timings": {"predicted_per_second": 64.2},
    }
    stats = extract_usage_from_payload(openai_payload)
    assert stats["prompt_tokens"] == 120
    assert stats["reused_tokens"] == 80
    assert stats["output_tokens"] == 45
    assert stats["decode_tok_s"] == pytest.approx(64.2)
    assert stats["finish_reason"] == "stop"

    ollama_payload = {
        "model": "qwen:latest",
        "prompt_eval_count": 50,
        "eval_count": 20,
        "eval_duration": 500_000_000,
        "done_reason": "stop",
    }
    ostats = extract_usage_from_payload(ollama_payload)
    assert ostats["prompt_tokens"] == 50
    assert ostats["output_tokens"] == 20
    assert ostats["decode_tok_s"] == pytest.approx(40.0)
    assert ostats["finish_reason"] == "stop"


def _make_mock_upstream() -> ThreadingHTTPServer:
    class MockHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/props":
                raw = json.dumps({"model_alias": "mock-qwen", "total_slots": 2}).encode()
            elif self.path == "/slots":
                raw = json.dumps([{"id": 0, "n_ctx": 4096, "is_processing": False}]).encode()
            else:
                self.send_response(HTTPStatus.NOT_FOUND)
                self.end_headers()
                return
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_POST(self) -> None:  # noqa: N802
            cl = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(cl) or b"{}")
            if body.get("stream"):
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.end_headers()
                chunks = [
                    b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\n',
                    (
                        b'data: {"choices":[{"delta":{},"finish_reason":"stop"}],'
                        b'"usage":{"prompt_tokens":15,"completion_tokens":3},'
                        b'"timings":{"predicted_per_second":55.5}}\n\n'
                    ),
                    b"data: [DONE]\n\n",
                ]
                for ch in chunks:
                    self.wfile.write(ch)
                    self.wfile.flush()
                    time.sleep(0.01)
                return

            raw = json.dumps(
                {
                    "id": "chatcmpl-1",
                    "model": body.get("model") or "mock-qwen",
                    "choices": [
                        {"message": {"role": "assistant", "content": "pong"}, "finish_reason": "stop"}
                    ],
                    "usage": {
                        "prompt_tokens": 12,
                        "completion_tokens": 4,
                        "prompt_tokens_details": {"cached_tokens": 8},
                    },
                    "timings": {"predicted_per_second": 77.7},
                }
            ).encode()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    return ThreadingHTTPServer(("127.0.0.1", 0), MockHandler)


def test_proxy_end_to_end_streaming_and_auth() -> None:
    upstream = _make_mock_upstream()
    u_port = upstream.server_address[1]
    u_thread = threading.Thread(target=upstream.serve_forever, daemon=True)
    u_thread.start()

    proxy = create_job_proxy_server(
        "127.0.0.1",
        0,
        f"http://127.0.0.1:{u_port}",
        capture_prompts=True,
        max_prompt_chars=100,
        token="secret-tok",
        use_tailscale=False,
    )
    p_port = proxy.server_address[1]
    p_thread = threading.Thread(target=proxy.serve_forever, daemon=True)
    p_thread.start()

    base = f"http://127.0.0.1:{p_port}"
    try:
        with httpx.Client(timeout=5.0) as client:
            # Polling endpoints pass through and are not tracked as jobs
            r_props = client.get(f"{base}/props")
            assert r_props.status_code == 200
            assert r_props.json()["model_alias"] == "mock-qwen"

            # Non-streaming chat request
            r1 = client.post(
                f"{base}/v1/chat/completions",
                headers={
                    "X-Forwarded-For": "100.69.69.99",
                    "Tailscale-User-Login": "tony@example.com",
                    "User-Agent": "opencode/1.0",
                },
                json={
                    "model": "mock-qwen",
                    "messages": [{"role": "user", "content": "ping test query"}],
                },
            )
            assert r1.status_code == 200
            assert r1.json()["choices"][0]["message"]["content"] == "pong"

            # Streaming SSE chat request
            with client.stream(
                "POST",
                f"{base}/v1/chat/completions",
                headers={"X-Forwarded-For": "100.69.69.100", "User-Agent": "curl/8.0"},
                json={
                    "model": "mock-qwen",
                    "stream": True,
                    "messages": [{"role": "user", "content": "stream me please"}],
                },
            ) as rs:
                assert rs.status_code == 200
                streamed = rs.read().decode()
                assert "[DONE]" in streamed

            # Auth required on /_strata/jobs and /v1/jobs
            assert client.get(f"{base}/_strata/jobs").status_code == 401
            assert client.get(f"{base}/v1/jobs").status_code == 401
            # Health is public
            assert client.get(f"{base}/_strata/health").status_code == 200

            rj = client.get(
                f"{base}/_strata/jobs",
                headers={"Authorization": "Bearer secret-tok"},
            )
            assert rj.status_code == 200
            data = rj.json()
            assert data["service"] == "strata-job-proxy"
            assert data["total_jobs"] == 2
            assert data["active"] == []
            recent = data["recent"]
            assert len(recent) == 2

            # Newest first: streaming request, then non-streaming request
            s_job, n_job = recent[0], recent[1]
            assert s_job["stream"] is True
            assert s_job["client_ip"] == "100.69.69.100"
            assert s_job["prompt_preview"] == "stream me please"
            assert s_job["prompt_tokens"] == 15
            assert s_job["output_tokens"] == 3
            assert s_job["decode_tok_s"] == pytest.approx(55.5)
            assert s_job["finish_reason"] == "stop"

            assert n_job["stream"] is False
            assert n_job["client_ip"] == "100.69.69.99"
            assert n_job["client_user"] == "tony@example.com"
            assert n_job["user_agent"] == "opencode/1.0"
            assert n_job["prompt_preview"] == "ping test query"
            assert n_job["prompt_tokens"] == 12
            assert n_job["reused_tokens"] == 8
            assert n_job["output_tokens"] == 4
            assert n_job["decode_tok_s"] == pytest.approx(77.7)
    finally:
        proxy.shutdown()
        proxy.server_close()
        upstream.shutdown()
        upstream.server_close()


def test_config_jobs_options(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TEST_JOBS_TOK", "tok-123")
    spec = parse_server_spec(
        "box=http://100.64.0.1:8081,backend=llamacpp,jobs=http://100.64.0.1:18081,jobs_token=TEST_JOBS_TOK"
    )
    assert spec.jobs_url == "http://100.64.0.1:18081"
    assert spec.resolve_jobs_token() == "tok-123"

    toml_file = tmp_path / "servers.toml"
    toml_file.write_text(
        """
interval = 2.0
[[servers]]
name = "alpaca"
url = "http://100.64.0.2:8081"
backend = "llamacpp"
jobs_url = "http://100.64.0.2:18081"
jobs_token_env = "TEST_JOBS_TOK"
"""
    )
    cfg = load_toml_config(toml_file)
    assert cfg.servers[0].jobs_url == "http://100.64.0.2:18081"
    assert cfg.servers[0].resolve_jobs_token() == "tok-123"


@pytest.mark.asyncio
async def test_poller_auto_detects_jobs_on_proxy() -> None:
    upstream = _make_mock_upstream()
    u_port = upstream.server_address[1]
    threading.Thread(target=upstream.serve_forever, daemon=True).start()

    proxy = create_job_proxy_server(
        "127.0.0.1",
        0,
        f"http://127.0.0.1:{u_port}",
        capture_prompts=True,
        use_tailscale=False,
    )
    p_port = proxy.server_address[1]
    threading.Thread(target=proxy.serve_forever, daemon=True).start()

    base = f"http://127.0.0.1:{p_port}"
    try:
        async with httpx.AsyncClient() as client:
            await client.post(
                f"{base}/v1/chat/completions",
                headers={"X-Forwarded-For": "100.69.69.42"},
                json={"model": "mock-qwen", "messages": [{"role": "user", "content": "hi proxy"}]},
            )
        async with StrataPoller(base, name="proxied", backend="llamacpp", enable_sysfs=False) as poller:
            snap = await poller.poll()
            assert snap.connected is True
            assert snap.has_cap("jobs")
            assert len(snap.jobs) == 1
            job = snap.jobs[0]
            assert job.client_ip == "100.69.69.42"
            assert job.prompt_preview == "hi proxy"
            assert job.output_tokens == 4
    finally:
        proxy.shutdown()
        proxy.server_close()
        upstream.shutdown()
        upstream.server_close()


@pytest.mark.asyncio
async def test_tui_renders_jobs_and_detail_modal() -> None:
    now = time.time()
    job = JobRecord(
        id="deadbeef01",
        state="done",
        method="POST",
        path="/v1/chat/completions",
        started_at=now - 5.0,
        finished_at=now - 1.0,
        duration_s=4.0,
        first_byte_s=0.42,
        client_ip="100.69.69.1",
        client_host="pelican-omarchy",
        client_user="tony@example.com",
        user_agent="opencode/1.0",
        model="qwen4-35b",
        stream=True,
        prompt_preview="Explain Strix Halo GTT pool sizing",
        status_code=200,
        finish_reason="stop",
        prompt_tokens=150,
        reused_tokens=50,
        output_tokens=80,
        decode_tok_s=62.5,
        bytes_in=1024,
        bytes_out=2048,
    )
    snap = StrataSnapshot(
        url="http://127.0.0.1:18081",
        server_name="alpaca",
        backend="llamacpp",
        connected=True,
        sampled_at=now,
        engine={"model": "qwen4-35b"},
        jobs=[job],
    )

    # Check RequestDetailModal text
    modal = RequestDetailModal(job)
    body = modal._render_body().plain
    assert "pelican-omarchy" in body
    assert "100.69.69.1" in body
    assert "Explain Strix Halo GTT pool sizing" in body
    assert "opencode/1.0" in body

    # Check FleetActivityPanel text & Dashboard requests table
    app = StrataDashboardApp(
        servers=[ServerConfig(name="alpaca", url=snap.url, enable_sysfs=False)],
        interval=60.0,
    )

    async def fake_poll() -> StrataSnapshot:
        return snap

    app._poller.poll = fake_poll  # type: ignore[method-assign]

    async with app.run_test(size=(140, 40)) as pilot:
        await pilot.pause(0.1)

        table = app.query_one("#requests-table", DataTable)
        assert table.row_count == 1
        row_key = next(iter(app._row_map.keys()))
        assert row_key == "job:deadbeef01"

        await pilot.press("enter")
        await pilot.pause(0.05)
        assert isinstance(app.screen, RequestDetailModal)
        await pilot.press("escape")
        await pilot.pause(0.05)

        panel = FleetActivityPanel()
        await app.mount(panel)
        panel.update_fleet([snap])
        rendered = panel.render().plain
        assert "@pelican-omarchy" in rendered
        assert "Explain Strix Halo GTT pool sizing" in rendered
