"""Modal screens for Request Detail, Activity Events, and Help."""

from __future__ import annotations

from rich.text import Text
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Vertical
from textual.screen import ModalScreen
from textual.widgets import Static

from strata_tui.models import (
    APP_ACRONYM,
    ActiveRequest,
    ActivityEvent,
    CompletedRequest,
    JobRecord,
    fmt_clock,
    fmt_duration,
)


def _fmt_ts(ts: float | None) -> str:
    return fmt_clock(ts)


def _fmt_bytes_short(n: int) -> str:
    if n >= 1024 * 1024:
        return f"{n / (1024 * 1024):.1f} MiB"
    if n >= 1024:
        return f"{n / 1024:.1f} KiB"
    return f"{n} B"


class RequestDetailModal(ModalScreen[None]):
    """Displays full telemetry breakdown for a single completed, active, or proxied job."""

    BINDINGS = [
        Binding("escape", "dismiss", "Close"),
        Binding("q", "dismiss", "Close"),
        Binding("enter", "dismiss", "Close"),
    ]

    def __init__(self, req: CompletedRequest | ActiveRequest | JobRecord) -> None:
        super().__init__()
        self._req = req

    def compose(self) -> ComposeResult:
        with Vertical(classes="modal-box"):
            yield Static(self._render_body())
            yield Static("Press Esc / Enter / q to close", classes="modal-hint")

    def _render_body(self) -> Text:
        req = self._req
        out = Text()

        if isinstance(req, JobRecord):
            out.append(f"Job Detail  {req.id}\n\n", style="bold #58a6ff")
            reuse_str = (
                f"{req.reused_tokens:,} ({req.reuse_pct:.1f}%)"
                if req.reuse_pct is not None and req.reused_tokens is not None
                else (f"{req.reused_tokens:,}" if req.reused_tokens is not None else "—")
            )
            client_str = req.client_host or "—"
            if req.client_ip and req.client_ip != req.client_host:
                client_str = f"{client_str} ({req.client_ip})" if req.client_host else req.client_ip
            rows = [
                ("State", req.state.upper()),
                ("Client Machine", client_str),
                ("Client User", req.client_user or "—"),
                ("User-Agent", req.user_agent or "—"),
                ("Endpoint", f"{req.method} {req.path}" if req.path else "—"),
                ("Model", req.model or "—"),
                ("HTTP Status", str(req.status_code) if req.status_code is not None else "—"),
                ("Streaming", "yes" if req.stream else "no"),
                ("Started At", _fmt_ts(req.started_at)),
                ("Finished At", _fmt_ts(req.finished_at)),
                ("Duration", fmt_duration(req.duration_s)),
                ("TTFT (1st byte)", f"{req.first_byte_s:.3f}s" if req.first_byte_s is not None else "—"),
                ("Finish Reason", req.finish_reason or "—"),
                ("Prompt Tokens", f"{req.prompt_tokens:,}" if req.prompt_tokens is not None else "—"),
                ("Prompt Reused (KV)", reuse_str),
                ("Output Tokens", f"{req.output_tokens:,}" if req.output_tokens is not None else "—"),
                ("Decode Speed", f"{req.decode_tok_s:.1f} tok/s" if req.decode_tok_s is not None else "—"),
                ("Bytes In / Out", f"{_fmt_bytes_short(req.bytes_in)}  /  {_fmt_bytes_short(req.bytes_out)}"),
            ]
            if req.error:
                rows.append(("Error", req.error))
            for label, val in rows:
                out.append(f"{label:<24}", style="#8b949e")
                out.append(f"{val}\n", style="#f85149" if label == "Error" else "#e6edf3")
            out.append("\nQuery Preview\n", style="bold #58a6ff")
            if req.prompt_preview:
                out.append(req.prompt_preview + "\n", style="#e6edf3")
            else:
                out.append("(not captured — start proxy with --capture-prompts)\n", style="italic #6e7681")
            return out

        if isinstance(req, ActiveRequest):
            out.append(f"Active Request  {req.id}\n\n", style="bold #58a6ff")
            rows = [
                ("State", req.state.upper()),
                ("Queued At", _fmt_ts(req.queued_at)),
                ("Admitted At", _fmt_ts(req.admitted_at)),
                ("Prompt Tokens", f"{req.prompt_tokens:,}" if req.prompt_tokens is not None else "—"),
                ("Prompt Read", f"{req.prompt_read:,}" if req.prompt_read is not None else "—"),
                ("Generated", f"{req.generated:,}" if req.generated is not None else "—"),
                (
                    "First Engine Token",
                    f"{req.first_engine_token_s:.3f}s" if req.first_engine_token_s is not None else "—",
                ),
            ]
        else:
            out.append(f"Completed Request  {req.id}\n\n", style="bold #58a6ff")
            reuse_str = (
                f"{req.reused:,} ({req.reuse_pct:.1f}%)"
                if req.reuse_pct is not None
                else f"{req.reused:,}"
            )
            draft_str = (
                f"{req.drafts_accepted:,} / {req.drafts_offered:,} ({req.draft_accept_pct:.1f}%)"
                if req.draft_accept_pct is not None
                else "—"
            )
            prefill_str = f"{req.prefill_tok_s:,.1f} tok/s" if req.prefill_tok_s is not None else "—"
            decode_str = f"{req.decode_tok_s:.1f} tok/s" if req.decode_tok_s is not None else "—"
            hit_str = (
                f"{(req.hit_rate * 100.0 if req.hit_rate <= 1.0 else req.hit_rate):.1f}%"
                if req.hit_rate is not None
                else "100% resident (N/A)"
            )
            pcie_str = (
                f"{(req.pcie_share * 100.0 if req.pcie_share <= 1.0 else req.pcie_share):.1f}%"
                if req.pcie_share is not None
                else "—"
            )
            rows = [
                ("Finished At", _fmt_ts(req.time)),
                ("Finish Reason", req.finish or "—"),
                ("Duration", fmt_duration(req.duration_s)),
                ("Prompt Tokens", f"{req.prompt_tokens:,}"),
                ("Prompt Reused (KV)", reuse_str),
                ("Prompt Read", f"{req.prompt_read:,}" if req.prompt_read is not None else "—"),
                ("Output Tokens", f"{req.output_tokens:,}"),
                (
                    "TTFT (First Token)",
                    f"{req.first_engine_token_s:.3f}s" if req.first_engine_token_s is not None else "—",
                ),
                ("Prompt Time / Speed", f"{req.prompt_ms:.1f} ms  ({prefill_str})" if req.prompt_ms else "—"),
                ("Decode Time / Speed", f"{req.decode_ms:.1f} ms  ({decode_str})" if req.decode_ms else "—"),
                ("Speculative Drafts", draft_str),
                ("Expert Cache Hit Rate", hit_str),
                ("PCIe Share", pcie_str),
                (
                    "Expert Blobs",
                    f"RAM: {req.ram_blobs or 0}  ·  File: {req.file_blobs or 0} ({req.file_mb or 0:.1f} MB)",
                ),
                (
                    "Reasoning Recoveries",
                    f"{req.reasoning_recoveries}  (repeat cov: {req.reasoning_repeat_coverage:.1%})",
                ),
            ]

        for label, val in rows:
            out.append(f"{label:<24}", style="#8b949e")
            out.append(f"{val}\n", style="#e6edf3")
        return out


class EventsModal(ModalScreen[None]):
    """Displays recent /v1/telemetry activity events."""

    BINDINGS = [
        Binding("escape", "dismiss", "Close"),
        Binding("q", "dismiss", "Close"),
        Binding("e", "dismiss", "Close"),
    ]

    def __init__(self, events: list[ActivityEvent]) -> None:
        super().__init__()
        self._events = events

    def compose(self) -> ComposeResult:
        with Vertical(classes="modal-box"):
            yield Static(self._render_events())
            yield Static("Press Esc / e / q to close", classes="modal-hint")

    def _render_events(self) -> Text:
        out = Text()
        out.append("Recent Telemetry Activity Events (newest first)\n\n", style="bold #58a6ff")
        if not self._events:
            out.append("No telemetry events recorded yet.\n", style="#8b949e")
            return out

        for ev in self._events[:35]:
            out.append(f"#{ev.seq:<5} ", style="#6e7681")
            out.append(f"{_fmt_ts(ev.at)}  ", style="#8b949e")
            out.append(f"{ev.request_id[:12]:<13}", style="#39c5cf")
            color = {
                "queued": "#d29922",
                "admitted": "#58a6ff",
                "first_token": "#a371f7",
                "finished": "#3fb950",
                "cancelled": "#f85149",
            }.get(ev.event, "#e6edf3")
            out.append(f"{ev.event:<13}", style=f"bold {color}")
            if ev.outcome:
                out.append(f"({ev.outcome})", style="#8b949e")
            out.append("\n")
        return out


class HelpModal(ModalScreen[None]):
    """Keyboard shortcuts and panel legend."""

    BINDINGS = [
        Binding("escape", "dismiss", "Close"),
        Binding("q", "dismiss", "Close"),
        Binding("question_mark", "dismiss", "Close"),
    ]

    def compose(self) -> ComposeResult:
        out = Text()
        out.append("STRATA-TUI", style="bold #39c5cf")
        out.append(f" — {APP_ACRONYM}\n", style="#8b949e")
        out.append("Keyboard Shortcuts\n\n", style="bold #58a6ff")
        shortcuts = [
            ("q / Ctrl+C", "Quit dashboard"),
            ("0 / f", "Fleet Overview (when monitoring 2+ servers)"),
            ("1 – 9", "Switch directly to server #1 – #9"),
            ("← / → / < / > / Tab", "Cycle previous / next view (also [ / ] or /)"),
            ("Space", "Pause / resume live polling"),
            ("r", "Force immediate refresh"),
            ("t", "Toggle Live Output Tail panel"),
            ("e", "Open Telemetry Activity Events log"),
            ("Enter", "Drill into server (Fleet) or inspect request (Node)"),
            ("↑ / ↓ / PgUp / PgDn", "Scroll table"),
            ("+ / -", "Faster / slower polling interval (0.5s – 30s)"),
            ("?", "Toggle this help screen"),
        ]
        for key, desc in shortcuts:
            out.append(f"  {key:<22}", style="bold #39c5cf")
            out.append(f"{desc}\n", style="#e6edf3")
        out.append("\nData Sources\n", style="bold #58a6ff")
        out.append(
            "  • Backends (auto-detected): Strata (/metrics, /status, /v1/telemetry),\n"
            "    llama.cpp (/props, /slots, /metrics), vLLM/SGLang (/metrics), Ollama (/api/ps)\n"
            "  • Host & GPU telemetry: AMDGPU sysfs, NVIDIA SMI, Linux /proc, or --gpu-agent\n"
            "  • Per-job client/query info: optional --job-proxy exposing /_strata/jobs\n",
            style="#8b949e",
        )
        with Vertical(classes="modal-box"):
            yield Static(out)
            yield Static("Press Esc / ? / q to close", classes="modal-hint")
