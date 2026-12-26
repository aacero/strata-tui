"""Main Textual application for single-node and multi-server inference fleet monitoring."""

from __future__ import annotations

from pathlib import Path

from rich.text import Text
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.timer import Timer
from textual.widgets import DataTable, Footer

from strata_tui.client import FleetPoller
from strata_tui.config import ServerConfig, infer_server_name
from strata_tui.demo import DEMO_SERVERS, DemoFleetPoller
from strata_tui.modals import EventsModal, HelpModal, RequestDetailModal
from strata_tui.models import (
    ActiveRequest,
    CompletedRequest,
    JobRecord,
    StrataSnapshot,
    fmt_age,
    fmt_backend_label,
    fmt_duration,
    fmt_mib_auto,
)
from strata_tui.widgets import (
    ConvCacheCard,
    ExpertTotalsCard,
    FleetActivityPanel,
    FleetCacheCard,
    FleetHardwareCard,
    FleetThroughputCard,
    HardwarePanel,
    LiveInferencePanel,
    OutputTailPanel,
    ServerTabBar,
    SparklinesPanel,
    SpeculationCard,
    TopBar,
)

POLL_INTERVALS = [0.5, 1.0, 2.0, 5.0, 10.0, 30.0]


class StrataDashboardApp(App[None]):
    """Real-time TUI dashboard for monitoring one or many inference servers."""

    TITLE = "strata-tui"
    CSS_PATH = Path(__file__).parent / "styles.tcss"

    BINDINGS = [
        Binding("q", "quit", "Quit"),
        Binding("0", "show_fleet", "Fleet", show=False),
        Binding("f", "show_fleet", "Fleet"),
        Binding("1", "select_server(0)", "Node 1", show=False),
        Binding("2", "select_server(1)", "Node 2", show=False),
        Binding("3", "select_server(2)", "Node 3", show=False),
        Binding("4", "select_server(3)", "Node 4", show=False),
        Binding("5", "select_server(4)", "Node 5", show=False),
        Binding("6", "select_server(5)", "Node 6", show=False),
        Binding("7", "select_server(6)", "Node 7", show=False),
        Binding("8", "select_server(7)", "Node 8", show=False),
        Binding("9", "select_server(8)", "Node 9", show=False),
        Binding("left_square_bracket,less_than_sign", "prev_view", "Prev", show=False),
        Binding("right_square_bracket,greater_than_sign", "next_view", "Next", show=False),
        Binding("left", "prev_view", "Prev", show=False, priority=True),
        Binding("right", "next_view", "Next", show=False, priority=True),
        Binding("tab", "next_view", "Next", show=False, priority=True),
        Binding("shift+tab", "prev_view", "Prev", show=False, priority=True),
        Binding("slash", "next_view", "Next", show=False),
        Binding("space", "toggle_pause", "Pause"),
        Binding("r", "refresh_now", "Refresh"),
        Binding("t", "toggle_tail", "Tail"),
        Binding("e", "show_events", "Events"),
        Binding("plus,equal", "faster_poll", "Faster", show=False),
        Binding("minus,underscore", "slower_poll", "Slower", show=False),
        Binding("question_mark", "show_help", "Help"),
    ]

    def __init__(
        self,
        url: str = "http://127.0.0.1:8081",
        *,
        servers: list[ServerConfig] | None = None,
        interval: float = 1.0,
        enable_sysfs: bool | None = None,
        gpu_agent_url: str | None = None,
        demo: bool = False,
    ) -> None:
        super().__init__()
        self._demo = demo
        if demo:
            self._servers = list(DEMO_SERVERS)
            self._fleet: FleetPoller | DemoFleetPoller = DemoFleetPoller(self._servers)
            self._poller = None
        else:
            if servers:
                self._servers = servers
            else:
                self._servers = [
                    ServerConfig(
                        name=infer_server_name(url),
                        url=url.rstrip("/"),
                        gpu_agent=gpu_agent_url.rstrip("/") if gpu_agent_url else None,
                        enable_sysfs=enable_sysfs,
                    )
                ]
            self._fleet = FleetPoller(self._servers)
            self._poller = self._fleet.pollers[0]

        self._interval = interval
        self._paused = False
        self._poll_in_flight = False
        self._poll_timer: Timer | None = None

        # selected_index: None = Fleet Overview (multi-server), int = index into _servers
        self._selected: int | None = None if len(self._servers) > 1 else 0
        self._snapshots: list[StrataSnapshot] = []
        self._row_map: dict[str, CompletedRequest | ActiveRequest | JobRecord] = {}

    @property
    def _is_multi(self) -> bool:
        return len(self._servers) > 1

    @property
    def _snapshot(self) -> StrataSnapshot | None:
        if not self._snapshots:
            return None
        idx = self._selected if self._selected is not None else 0
        if 0 <= idx < len(self._snapshots):
            return self._snapshots[idx]
        return None

    def compose(self) -> ComposeResult:
        yield TopBar(id="top-bar")
        yield ServerTabBar(id="server-tabs")

        # Multi-server Fleet Overview
        with VerticalScroll(id="fleet-view"):
            with Horizontal(id="row-fleet-summary", classes="row"):
                yield FleetThroughputCard(id="fleet-throughput-card")
                yield FleetHardwareCard(id="fleet-hw-card")
                yield FleetCacheCard(id="fleet-cache-card")
            with Vertical(id="fleet-table-container"):
                yield DataTable(id="fleet-table", cursor_type="row", zebra_stripes=True)
            yield FleetActivityPanel(id="fleet-activity")

        # Single-server Detailed Dashboard
        with VerticalScroll(id="main-scroll"):
            with Horizontal(id="row-live", classes="row"):
                yield LiveInferencePanel(id="live-panel")
                yield OutputTailPanel(id="tail-panel")
            with Horizontal(id="row-hw", classes="row"):
                yield SparklinesPanel(id="sparklines-panel")
                yield HardwarePanel(id="hardware-panel")
            with Horizontal(id="row-internals", classes="row"):
                yield SpeculationCard(id="spec-card")
                yield ConvCacheCard(id="cache-card")
                yield ExpertTotalsCard(id="expert-card")
            with Vertical(id="requests-container"):
                yield DataTable(id="requests-table", cursor_type="row", zebra_stripes=True)
        yield Footer()

    def on_mount(self) -> None:
        tabs = self.query_one("#server-tabs", ServerTabBar)
        if not self._is_multi:
            tabs.add_class("hidden")

        fleet_box = self.query_one("#fleet-table-container", Vertical)
        fleet_box.border_title = "Inference Servers (Enter to inspect)"
        fleet_table = self.query_one("#fleet-table", DataTable)
        fleet_table.add_columns(
            "#",
            "Server",
            "Engine",
            "Status",
            "Model",
            "Phase",
            "Decode",
            "Q",
            "GPU%",
            "Temp",
            "Power",
            "GPU Mem",
            "RAM",
            "Draft",
            "Reuse",
            "Reqs",
            "Src",
        )

        req_box = self.query_one("#requests-container", Vertical)
        req_box.border_title = "Requests (Enter for detail)"
        table = self.query_one("#requests-table", DataTable)
        table.add_columns(
            "ID",
            "Age",
            "State",
            "Client",
            "Prompt",
            "Reuse",
            "Out",
            "TTFT",
            "Prefill",
            "Decode",
            "Draft%",
            "Dur",
        )

        self._apply_view_visibility()
        self._start_timer()
        self.run_worker(self._do_poll(), exclusive=False)

    async def on_unmount(self) -> None:
        await self._fleet.close()

    def _apply_view_visibility(self) -> None:
        fleet_view = self.query_one("#fleet-view", VerticalScroll)
        node_view = self.query_one("#main-scroll", VerticalScroll)
        if self._selected is None:
            fleet_view.remove_class("hidden")
            node_view.add_class("hidden")
            self.query_one("#fleet-table", DataTable).focus()
        else:
            fleet_view.add_class("hidden")
            node_view.remove_class("hidden")
            self.query_one("#requests-table", DataTable).focus()

    def _start_timer(self) -> None:
        if self._poll_timer is not None:
            self._poll_timer.stop()
        self._poll_timer = self.set_interval(self._interval, self._on_timer)

    def _on_timer(self) -> None:
        if self._paused or self._poll_in_flight:
            return
        self.run_worker(self._do_poll(), exclusive=False)

    async def _do_poll(self) -> None:
        if self._poll_in_flight:
            return
        self._poll_in_flight = True
        try:
            self._snapshots = await self._fleet.poll_all()
            self._render_all()
        finally:
            self._poll_in_flight = False

    def _render_all(self) -> None:
        if not self._snapshots:
            return

        if self._is_multi:
            self.query_one("#server-tabs", ServerTabBar).update_tabs(
                self._snapshots, self._selected
            )

        if self._selected is None:
            self._render_fleet(self._snapshots)
        else:
            snap = self._snapshots[self._selected]
            self._render_snapshot(snap)

    def _render_fleet(self, snapshots: list[StrataSnapshot]) -> None:
        self.query_one("#top-bar", TopBar).update_fleet(
            snapshots, paused=self._paused, interval=self._interval, demo=self._demo
        )
        self.query_one("#fleet-throughput-card", FleetThroughputCard).update_fleet(snapshots)
        self.query_one("#fleet-hw-card", FleetHardwareCard).update_fleet(snapshots)
        self.query_one("#fleet-cache-card", FleetCacheCard).update_fleet(snapshots)
        self.query_one("#fleet-activity", FleetActivityPanel).update_fleet(snapshots)
        self._update_fleet_table(snapshots)

    def _update_fleet_table(self, snapshots: list[StrataSnapshot]) -> None:
        table = self.query_one("#fleet-table", DataTable)

        selected_row = table.cursor_row if table.row_count > 0 else 0
        table.clear(columns=False)

        for idx, snap in enumerate(snapshots):
            key = f"srv:{idx}"
            if not snap.connected:
                table.add_row(
                    str(idx + 1),
                    Text(snap.server_name, style="bold #e6edf3"),
                    Text(fmt_backend_label(snap.backend), style="#8b949e"),
                    Text("✕ OFFLINE", style="bold #f85149"),
                    Text((snap.error or "unreachable")[:26], style="#f85149"),
                    "—",
                    "—",
                    "—",
                    "—",
                    "—",
                    "—",
                    "—",
                    "—",
                    "—",
                    "—",
                    "—",
                    "—",
                    key=key,
                )
                continue

            live = snap.live
            st = snap.status
            state = str(live.get("state") or ("generating" if st.get("busy") else "idle")).lower()
            phase = str(live.get("phase") or st.get("phase") or "").lower()
            busy = state != "idle" or bool(st.get("busy"))

            status_txt = (
                Text("⚡ BUSY", style="bold #3fb950")
                if busy
                else Text("● READY", style="#39c5cf")
            )
            model = str(snap.engine.get("model") or snap.v1_status.get("model") or "—")
            if len(model) > 13:
                model = model[:12] + "…"

            phase_txt = (
                Text(phase or state, style="bold #d29922" if phase == "thinking" else "#3fb950")
                if busy
                else Text("idle", style="#6e7681")
            )

            tok_s = float(live.get("tok_s") or 0.0)
            decode_txt = (
                Text(f"{tok_s:.1f}", style="bold #3fb950")
                if tok_s > 0.1
                else Text("—", style="#6e7681")
            )
            queued = int(live.get("queued") or 0)
            q_txt = Text(str(queued), style="bold #d29922") if queued > 0 else Text("0", style="#6e7681")

            sysfs = snap.sysfs_gpu
            hw = snap.hardware
            util = sysfs.gpu_busy_pct if (sysfs and sysfs.gpu_busy_pct is not None) else hw.get("gpu_util")
            temp = sysfs.temp_c if (sysfs and sysfs.temp_c is not None) else hw.get("gpu_temp")
            power = sysfs.power_w if (sysfs and sysfs.power_w is not None) else hw.get("gpu_power")

            util_s = f"{float(util):.0f}%" if util is not None else "—"
            temp_s = f"{float(temp):.0f}°C" if temp is not None else "—"
            pwr_s = f"{float(power):.0f}W" if power is not None else "—"

            if sysfs and sysfs.gtt_used_bytes is not None and sysfs.gtt_total_bytes:
                gtt_s = f"{sysfs.gtt_used_bytes/(1024**3):.0f}/{sysfs.gtt_total_bytes/(1024**3):.0f}G"
            elif (
                hw.get("gpu_mem_used") is not None
                and hw.get("gpu_mem_total") is not None
                and float(hw["gpu_mem_total"]) > 2 * (1024**3)
            ):
                gtt_s = (
                    f"{float(hw['gpu_mem_used'])/(1024**3):.1f}/"
                    f"{float(hw['gpu_mem_total'])/(1024**3):.0f}G"
                )
            else:
                vfree = snap.engine.get("vram_free_mib")
                gtt_s = f"free {fmt_mib_auto(vfree)}" if vfree is not None else "—"

            ram_u = hw.get("ram_used")
            ram_t = hw.get("ram_total")
            ram_s = (
                f"{float(ram_u)/(1024**3):.0f}/{float(ram_t)/(1024**3):.0f}G"
                if ram_u is not None and ram_t
                else "—"
            )

            off = int(snap.totals.get("drafts_offered") or 0)
            acc = int(snap.totals.get("drafts_accepted") or 0)
            draft_s = f"{acc/off*100:.0f}%" if off > 0 else "—"

            cc_p = int(snap.conversation_cache.get("prompt_tokens") or 0)
            cc_r = int(snap.conversation_cache.get("reused_tokens") or 0)
            reuse_s = f"{cc_r/cc_p*100:.0f}%" if cc_p > 0 else "—"

            reqs_s = f"{int(snap.totals.get('requests') or 0):,}"
            src_s = {
                "sysfs": "sysfs",
                "gpu-agent": "agent",
                "strata": "api",
                "nvidia-smi": "nv-smi",
                "host": "host",
            }.get(snap.gpu_source, snap.gpu_source)

            table.add_row(
                str(idx + 1),
                Text(snap.server_name, style="bold #58a6ff"),
                Text(fmt_backend_label(snap.backend), style="#8b949e"),
                status_txt,
                model,
                phase_txt,
                decode_txt,
                q_txt,
                util_s,
                temp_s,
                pwr_s,
                gtt_s,
                ram_s,
                draft_s,
                reuse_s,
                reqs_s,
                Text(src_s, style="#8b949e"),
                key=key,
            )

        if table.row_count > 0:
            table.move_cursor(row=min(selected_row, table.row_count - 1))

    def _render_snapshot(self, snap: StrataSnapshot) -> None:
        self.query_one("#top-bar", TopBar).update_snapshot(
            snap, paused=self._paused, interval=self._interval, demo=self._demo
        )
        self.query_one("#live-panel", LiveInferencePanel).update_snapshot(snap)
        self.query_one("#tail-panel", OutputTailPanel).update_snapshot(snap)
        self.query_one("#sparklines-panel", SparklinesPanel).update_snapshot(snap)
        self.query_one("#hardware-panel", HardwarePanel).update_snapshot(snap)
        self.query_one("#spec-card", SpeculationCard).update_snapshot(snap)
        self.query_one("#cache-card", ConvCacheCard).update_snapshot(snap)
        self.query_one("#expert-card", ExpertTotalsCard).update_snapshot(snap)
        self._update_requests_table(snap)

    def _update_requests_table(self, snap: StrataSnapshot) -> None:
        table = self.query_one("#requests-table", DataTable)
        req_box = self.query_one("#requests-container", Vertical)

        selected_key: str | None = None
        if table.row_count > 0 and table.cursor_row is not None:
            try:
                coord = table.cursor_coordinate
                row_key = table.coordinate_to_cell_key(coord).row_key
                if row_key.value is not None:
                    selected_key = str(row_key.value)
            except Exception:
                selected_key = None

        table.clear(columns=False)
        self._row_map.clear()

        now = snap.sampled_at
        use_jobs = bool(snap.jobs) and (
            snap.backend != "strata" or (not snap.active_requests and not snap.completed_requests)
        )
        keys_in_order: list[str] = []

        if use_jobs:
            active_jobs = [j for j in snap.jobs if j.state == "running"]
            done_jobs = [j for j in snap.jobs if j.state != "running"]
            req_box.border_title = (
                f"Requests (proxy) — {len(active_jobs)} active · {len(done_jobs)} recent (Enter for detail)"
            )
            for job in snap.jobs[:100]:
                key = f"job:{job.id}"
                self._row_map[key] = job
                keys_in_order.append(key)

                if job.state == "running":
                    state_txt = Text("▶ RUN", style="bold #3fb950")
                elif job.state == "done":
                    state_txt = Text(job.finish_reason or "done", style="#3fb950")
                elif job.state == "cancelled":
                    state_txt = Text("cancel", style="#d29922")
                else:
                    label = str(job.status_code) if job.status_code else "error"
                    state_txt = Text(label, style="#f85149")

                age_ref = job.finished_at or job.started_at
                client_txt = Text(job.client_label[:16], style="#a371f7" if job.client_label != "—" else "#6e7681")
                prompt_s = f"{job.prompt_tokens:,}" if job.prompt_tokens is not None else "—"
                reuse_s = f"{job.reuse_pct:.0f}%" if job.reuse_pct is not None else "—"
                out_s = f"{job.output_tokens:,}" if job.output_tokens is not None else ("…" if job.state == "running" else "—")
                ttft_s = f"{job.first_byte_s:.2f}s" if job.first_byte_s is not None else "—"
                decode_txt = (
                    Text(f"{job.decode_tok_s:.1f}", style="bold #39c5cf")
                    if job.decode_tok_s is not None
                    else Text("—", style="#6e7681")
                )
                dur_s = fmt_duration(job.duration_s if job.duration_s is not None else (now - job.started_at))

                table.add_row(
                    Text(job.id[:10], style="bold #58a6ff" if job.state == "running" else "#c9d1d9"),
                    fmt_age(age_ref, now),
                    state_txt,
                    client_txt,
                    prompt_s,
                    reuse_s,
                    out_s,
                    ttft_s,
                    "—",
                    decode_txt,
                    "—",
                    dur_s,
                    key=key,
                )

            if selected_key and selected_key in keys_in_order:
                idx = keys_in_order.index(selected_key)
                table.move_cursor(row=idx)
            return

        active_count = len(snap.active_requests)
        completed_count = len(snap.completed_requests)
        req_box.border_title = (
            f"Requests — {active_count} active/queued · {completed_count} recent (Enter for detail)"
        )

        for req in snap.active_requests:
            key = f"active:{req.id}"
            self._row_map[key] = req
            keys_in_order.append(key)

            is_admitted = req.state == "admitted"
            state_txt = Text(
                "▶ RUN" if is_admitted else "◌ QUEUE",
                style="bold #3fb950" if is_admitted else "bold #d29922",
            )
            age_ref = req.admitted_at if (is_admitted and req.admitted_at) else req.queued_at
            ttft = f"{req.first_engine_token_s:.2f}s" if req.first_engine_token_s else "—"
            prompt = f"{req.prompt_tokens:,}" if req.prompt_tokens is not None else "—"

            reuse = "—"
            out_tok = f"{req.generated:,}" if req.generated is not None else "…"
            prefill = "—"
            decode: Text | str = "—"
            if is_admitted and snap.live:
                if req.generated is None:
                    live_gen = snap.live.get("generated")
                    if live_gen is not None:
                        out_tok = f"{int(live_gen):,}"
                    live_reused = snap.live.get("reused")
                    live_ptok = snap.live.get("prompt_tokens") or req.prompt_tokens
                    if live_reused is not None and live_ptok and int(live_ptok) > 0:
                        rpct = min(100.0, int(live_reused) / int(live_ptok) * 100.0)
                        reuse = f"{rpct:.0f}%"
                elif req.prompt_tokens and req.prompt_read is not None:
                    cached = max(0, req.prompt_tokens - req.prompt_read)
                    if cached > 0:
                        reuse = f"{min(100.0, cached / req.prompt_tokens * 100.0):.0f}%"
                live_pf = snap.live.get("prefill_tok_s_mean")
                if live_pf is not None and float(live_pf) > 0:
                    prefill = f"{float(live_pf):,.0f}"
                live_tok_s = snap.live.get("tok_s")
                if live_tok_s is not None and float(live_tok_s) > 0 and len(snap.active_requests) == 1:
                    decode = Text(f"{float(live_tok_s):.1f}", style="bold #3fb950")

            dur = fmt_duration(now - req.queued_at) if req.queued_at else "—"

            table.add_row(
                Text(req.id[:10], style="bold #58a6ff"),
                fmt_age(age_ref, now),
                state_txt,
                Text("—", style="#6e7681"),
                prompt,
                reuse,
                out_tok,
                ttft,
                prefill,
                decode,
                "—",
                dur,
                key=key,
            )

        for req in snap.completed_requests[:100]:
            key = f"done:{req.id}"
            self._row_map[key] = req
            keys_in_order.append(key)

            finish = req.finish or "done"
            finish_style = {
                "stop": "#3fb950",
                "tool_calls": "#a371f7",
                "length": "#d29922",
                "cancelled": "#f85149",
                "error": "#f85149",
            }.get(finish, "#c9d1d9")

            reuse = f"{req.reuse_pct:.0f}%" if req.reuse_pct is not None else "—"
            ttft = f"{req.first_engine_token_s:.2f}s" if req.first_engine_token_s is not None else "—"
            prefill = f"{req.prefill_tok_s:,.0f}" if req.prefill_tok_s is not None else "—"
            decode = (
                Text(f"{req.decode_tok_s:.1f}", style="bold #39c5cf")
                if req.decode_tok_s is not None
                else Text("—", style="#6e7681")
            )
            draft = f"{req.draft_accept_pct:.0f}%" if req.draft_accept_pct is not None else "—"

            table.add_row(
                Text(req.id[:10], style="#c9d1d9"),
                fmt_age(req.time, now),
                Text(finish, style=finish_style),
                Text("—", style="#6e7681"),
                f"{req.prompt_tokens:,}",
                reuse,
                f"{req.output_tokens:,}",
                ttft,
                prefill,
                decode,
                draft,
                fmt_duration(req.duration_s),
                key=key,
            )

        if selected_key and selected_key in keys_in_order:
            idx = keys_in_order.index(selected_key)
            table.move_cursor(row=idx)

    def on_data_table_row_selected(self, event: DataTable.RowSelected) -> None:
        key = str(event.row_key.value) if event.row_key.value is not None else ""
        if event.data_table.id == "fleet-table" and key.startswith("srv:"):
            idx = int(key.split(":", 1)[1])
            self.action_select_server(idx)
            return
        req = self._row_map.get(key)
        if req is not None:
            self.push_screen(RequestDetailModal(req))

    def action_show_fleet(self) -> None:
        if not self._is_multi:
            return
        self._selected = None
        self._apply_view_visibility()
        self._render_all()

    def action_select_server(self, index: int) -> None:
        if 0 <= index < len(self._servers):
            self._selected = index
            self._apply_view_visibility()
            self._render_all()

    def action_prev_view(self) -> None:
        if not self._is_multi or len(self.screen_stack) > 1:
            return
        if self._selected is None:
            self._selected = len(self._servers) - 1
        elif self._selected == 0:
            self._selected = None
        else:
            self._selected -= 1
        self._apply_view_visibility()
        self._render_all()

    def action_next_view(self) -> None:
        if not self._is_multi or len(self.screen_stack) > 1:
            return
        if self._selected is None:
            self._selected = 0
        elif self._selected >= len(self._servers) - 1:
            self._selected = None
        else:
            self._selected += 1
        self._apply_view_visibility()
        self._render_all()

    def action_toggle_pause(self) -> None:
        self._paused = not self._paused
        self._render_all()
        self.notify("Polling paused" if self._paused else "Polling resumed", timeout=1.5)

    def action_refresh_now(self) -> None:
        self.run_worker(self._do_poll(), exclusive=False)

    def action_toggle_tail(self) -> None:
        if self._selected is None:
            return
        tail = self.query_one("#tail-panel", OutputTailPanel)
        tail.toggle_class("hidden")

    def action_show_events(self) -> None:
        snap = self._snapshot
        events = snap.events if snap else []
        self.push_screen(EventsModal(events))

    def action_show_help(self) -> None:
        self.push_screen(HelpModal())

    def action_faster_poll(self) -> None:
        smaller = [v for v in POLL_INTERVALS if v < self._interval]
        if smaller:
            self._interval = smaller[-1]
            self._start_timer()
            self._render_all()
            self.notify(f"Poll interval: {self._interval:.1f}s", timeout=1.5)

    def action_slower_poll(self) -> None:
        larger = [v for v in POLL_INTERVALS if v > self._interval]
        if larger:
            self._interval = larger[0]
            self._start_timer()
            self._render_all()
            self.notify(f"Poll interval: {self._interval:.1f}s", timeout=1.5)
