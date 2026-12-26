"""Custom Textual dashboard widgets for STRATA-TUI."""

from __future__ import annotations

from rich.text import Text
from textual.app import ComposeResult
from textual.containers import Vertical
from textual.widgets import Sparkline, Static

from strata_tui.models import (
    CompletedRequest,
    JobRecord,
    SlotInfo,
    StrataSnapshot,
    fmt_backend_label,
    fmt_bytes_gib,
    fmt_clock,
    fmt_compact_int,
    fmt_duration,
    fmt_mib_auto,
    render_bar,
)


def _pct_color(pct: float, warn: float = 75.0, crit: float = 90.0) -> str:
    if pct >= crit:
        return "bold #f85149"
    if pct >= warn:
        return "bold #d29922"
    return "#3fb950"


def _temp_color(temp_c: float | None) -> str:
    if temp_c is None:
        return "#8b949e"
    if temp_c >= 85.0:
        return "bold #f85149"
    if temp_c >= 72.0:
        return "bold #d29922"
    return "#3fb950"


class TopBar(Static):
    """Top status strip showing connection, backend, model, engine config, and uptime."""

    def update_snapshot(
        self,
        snap: StrataSnapshot,
        *,
        paused: bool = False,
        interval: float = 1.0,
        demo: bool = False,
    ) -> None:
        line1 = Text()
        line1.append("◆ STRATA-TUI  ", style="bold #39c5cf")
        badge = fmt_backend_label(snap.backend)
        line1.append(f" [{badge}] ", style="bold #0d1117 on #58a6ff")
        line1.append(" ", style="")

        if paused:
            line1.append(" ⏸ PAUSED ", style="bold #0d1117 on #d29922")
        elif demo:
            line1.append(" ● DEMO ", style="bold #0d1117 on #a371f7")
        elif snap.connected:
            line1.append(" ● LIVE ", style="bold #0d1117 on #3fb950")
        else:
            line1.append(" ✕ OFFLINE ", style="bold #ffffff on #f85149")

        if snap.server_name:
            line1.append(f"  {snap.server_name}", style="bold #e6edf3")
            line1.append(f" ({snap.url})", style="#8b949e")
        else:
            line1.append(f"  {snap.url}", style="#8b949e")

        if snap.connected:
            uptime = snap.v1_status.get("uptime_s")
            reqs = snap.totals.get("requests")
            out_tok = snap.totals.get("output_tokens")
            meta_bits: list[str] = []
            if uptime is not None:
                meta_bits.append(f"up {fmt_duration(uptime)}")
            if reqs is not None and (snap.backend == "strata" or int(reqs) > 0):
                meta_bits.append(f"{reqs:,} reqs")
            if out_tok is not None and (snap.backend == "strata" or int(out_tok) > 0):
                meta_bits.append(f"{fmt_compact_int(out_tok)} out tok")
            line1.append("  │  ", style="#30363d")
            if meta_bits:
                line1.append("  ·  ".join(meta_bits), style="#c9d1d9")
                line1.append(
                    f"  ·  poll {interval:.1f}s ({snap.poll_latency_ms:.0f}ms)",
                    style="#8b949e",
                )
            else:
                line1.append(
                    f"poll {interval:.1f}s ({snap.poll_latency_ms:.0f}ms)",
                    style="#8b949e",
                )
        elif snap.error:
            line1.append(f"  │  {snap.error[:70]}", style="#f85149")

        line2 = Text()
        model = snap.engine.get("model") or snap.v1_status.get("model") or "—"
        ver = snap.engine.get("version") or snap.v1_status.get("engine") or "—"
        ctx = snap.engine.get("max_context") or snap.engine.get("context")
        kv = snap.engine.get("kv") or "—"
        draft = snap.engine.get("drafting") or "none"
        spec = snap.engine.get("spec")
        total_slots = snap.engine.get("total_slots")

        line2.append("Model: ", style="#8b949e")
        line2.append(str(model), style="bold #e6edf3")
        ver_str = str(ver)
        if ver_str and ver_str != "—" and not ver_str.startswith(("v", "b", "vLLM", "SGLang", "ollama")):
            ver_str = f"v{ver_str}"
        line2.append(f"  {ver_str}", style="#58a6ff")
        if ctx:
            ctx_k = f"{int(ctx) // 1024}K" if int(ctx) % 1024 == 0 else f"{int(ctx):,}"
            line2.append(f"  ·  {ctx_k} ctx", style="#c9d1d9")
        if total_slots:
            line2.append(f"  ·  {int(total_slots)} slots", style="#c9d1d9")
        if kv and kv != "—":
            line2.append(f"  ·  KV {kv}", style="#c9d1d9")
        if draft and draft != "none":
            spec_str = f" (spec={spec})" if spec else ""
            line2.append(f"  ·  {draft}{spec_str}", style="#a371f7")

        self.update(Text.assemble(line1, "\n", line2))

    def update_fleet(
        self,
        snapshots: list[StrataSnapshot],
        *,
        paused: bool = False,
        interval: float = 1.0,
        demo: bool = False,
    ) -> None:
        total = len(snapshots)
        online = [s for s in snapshots if s.connected]
        busy = [
            s
            for s in online
            if str(s.live.get("state") or "idle").lower() != "idle" or bool(s.status.get("busy"))
        ]
        total_tok_s = sum(float(s.live.get("tok_s") or 0.0) for s in online)
        total_queued = sum(int(s.live.get("queued") or 0) for s in online)
        total_reqs = sum(int(s.totals.get("requests") or 0) for s in online)
        total_out = sum(int(s.totals.get("output_tokens") or 0) for s in online)

        line1 = Text()
        line1.append("◆ STRATA-TUI FLEET  ", style="bold #39c5cf")
        if paused:
            line1.append(" ⏸ PAUSED ", style="bold #0d1117 on #d29922")
        elif demo:
            line1.append(f" ● DEMO {len(online)}/{total} ", style="bold #0d1117 on #a371f7")
        elif len(online) == total and total > 0:
            line1.append(f" ● {len(online)}/{total} ONLINE ", style="bold #0d1117 on #3fb950")
        elif online:
            line1.append(f" ▲ {len(online)}/{total} ONLINE ", style="bold #0d1117 on #d29922")
        else:
            line1.append(f" ✕ 0/{total} ONLINE ", style="bold #ffffff on #f85149")

        line1.append("  │  ", style="#30363d")
        line1.append(f"{total_tok_s:.1f} tok/s", style="bold #3fb950")
        line1.append(f"  ·  {len(busy)} busy · {total_queued} queued", style="#c9d1d9")
        line1.append(f"  ·  {total_reqs:,} reqs · {fmt_compact_int(total_out)} out tok", style="#c9d1d9")
        line1.append(f"  ·  poll {interval:.1f}s", style="#8b949e")

        line2 = Text()
        line2.append("Nodes: ", style="#8b949e")
        for i, s in enumerate(snapshots):
            if i > 0:
                line2.append("  ·  ", style="#30363d")
            dot = "●" if s.connected else "✕"
            dot_style = "#3fb950" if s.connected else "#f85149"
            line2.append(f"{dot} ", style=dot_style)
            line2.append(s.server_name or s.url, style="bold #e6edf3" if s.connected else "#8b949e")
            if s.connected:
                m = str(s.engine.get("model") or s.v1_status.get("model") or "—")
                if len(m) > 26:
                    m = m[:23] + "…"
                line2.append(f" ({m})", style="#8b949e")
        self.update(Text.assemble(line1, "\n", line2))


class ServerTabBar(Static):
    """Single-line navigation strip for switching between Fleet and individual servers."""

    def update_tabs(self, snapshots: list[StrataSnapshot], selected: int | None) -> None:
        out = Text()
        online_n = sum(1 for s in snapshots if s.connected)
        fleet_label = f" 0 Fleet ({online_n}/{len(snapshots)}) "
        if selected is None:
            out.append(fleet_label, style="bold #0d1117 on #39c5cf")
        else:
            out.append(fleet_label, style="#c9d1d9 on #21262d")

        for idx, snap in enumerate(snapshots):
            out.append(" ", style="")
            is_sel = selected == idx
            if not snap.connected:
                dot = "✕"
                summary = "OFF"
            else:
                state = str(snap.live.get("state") or "idle").lower()
                tok_s = float(snap.live.get("tok_s") or 0.0)
                if state != "idle" or tok_s > 0.5:
                    dot = "⚡"
                    summary = f"{tok_s:.0f}t/s"
                else:
                    dot = "●"
                    summary = "idle"
            label = f" {idx + 1} {dot} {snap.server_name or f'node{idx+1}'} {summary} "
            if is_sel:
                out.append(label, style="bold #0d1117 on #58a6ff")
            elif not snap.connected:
                out.append(label, style="#f85149 on #21262d")
            else:
                out.append(label, style="#c9d1d9 on #21262d")

        out.append("  (0 fleet · 1-9 node · ←/→ Tab)", style="#6e7681")
        self.update(out)


class LiveInferencePanel(Static):
    """Live generation state, phase, speeds, token progress, and queue."""

    def on_mount(self) -> None:
        self.border_title = "Live Inference"

    def update_snapshot(self, snap: StrataSnapshot) -> None:
        if not snap.connected:
            t = Text("Waiting for inference server...\n", style="bold #f85149")
            if snap.error:
                t.append(snap.error, style="#8b949e")
            self.update(t)
            return

        live = snap.live
        st = snap.status
        state = str(live.get("state") or ("generating" if st.get("busy") else "idle")).lower()
        phase = str(live.get("phase") or st.get("phase") or "").lower()
        queued = int(live.get("queued") or st.get("queued") or 0)
        tool = st.get("tool")
        recoveries = int(st.get("reasoning_recoveries") or 0)

        out = Text()

        # Status badge row
        if state == "idle" and not st.get("busy"):
            out.append(" ○ IDLE ", style="bold #8b949e on #21262d")
        elif phase == "thinking":
            out.append(" ⚡ GENERATING · THINKING ", style="bold #0d1117 on #d29922")
        elif phase in ("prefill", "reading"):
            out.append(" ⟳ PREFILLING ", style="bold #0d1117 on #58a6ff")
        else:
            label = f" ⚡ {state.upper()}" + (f" · {phase.upper()}" if phase else "") + " "
            out.append(label, style="bold #0d1117 on #3fb950")

        if queued > 0:
            out.append(f"  +{queued} queued", style="bold #d29922")
        else:
            out.append("  0 queued", style="#8b949e")

        if tool:
            out.append(f"  🔧 {tool}", style="bold #a371f7")
        if recoveries > 0:
            out.append(f"  ↺ {recoveries} rec", style="bold #f85149")
        out.append("\n")

        # Hero metrics
        tok_s = live.get("tok_s")
        tok_s_mean = live.get("tok_s_mean") or st.get("tokens_per_s_mean")
        prefill_s = live.get("prefill_tok_s_mean")
        prompt_tok = live.get("prompt_tokens") or st.get("prompt_tokens")
        reused = live.get("reused")
        generated = live.get("generated") if live.get("generated") is not None else st.get("generated")
        max_tok = live.get("max_tokens") or st.get("max_tokens")
        think_budget = st.get("thinking_budget")
        elapsed = live.get("elapsed_s") if live.get("elapsed_s") is not None else st.get("elapsed_s")

        out.append("\nDecode  ", style="#8b949e")
        if tok_s is not None and (state != "idle" or float(tok_s) > 0):
            out.append(f"{float(tok_s):5.1f} tok/s", style="bold #3fb950")
        else:
            out.append("   —  tok/s", style="#8b949e")
        if tok_s_mean is not None:
            out.append(f"  (mean {float(tok_s_mean):.1f})", style="#8b949e")

        out.append("    Prefill  ", style="#8b949e")
        if prefill_s is not None and float(prefill_s) > 0:
            out.append(f"{float(prefill_s):,.0f} tok/s\n", style="bold #39c5cf")
        else:
            out.append("—\n", style="#8b949e")

        # Prompt + Reuse + Elapsed
        out.append("Prompt  ", style="#8b949e")
        if prompt_tok is not None:
            out.append(f"{int(prompt_tok):,}", style="bold #e6edf3")
            if reused is not None and int(prompt_tok) > 0:
                if int(reused) <= int(prompt_tok):
                    rpct = (int(reused) / int(prompt_tok)) * 100.0
                    out.append(f" ({int(reused):,} reused · {rpct:.0f}%)", style="#39c5cf")
                else:
                    out.append(f" ({int(reused):,} KV cached)", style="#39c5cf")
        else:
            out.append("—", style="#8b949e")

        out.append("    Elapsed  ", style="#8b949e")
        out.append(f"{fmt_duration(elapsed)}\n", style="#e6edf3")

        # Generated + Thinking budget bar
        out.append("Output  ", style="#8b949e")
        if generated is not None:
            out.append(f"{int(generated):,}", style="bold #e6edf3")
            if max_tok:
                out.append(f" / {int(max_tok):,}", style="#8b949e")
            if phase == "thinking" and think_budget and int(think_budget) > 0:
                pct = min(100.0, (int(generated) / int(think_budget)) * 100.0)
                out.append("   Think ", style="#8b949e")
                out.append(render_bar(pct, 14), style="#d29922")
                out.append(f" {int(generated):,}/{int(think_budget):,}", style="#d29922")
            elif max_tok and int(max_tok) > 0:
                pct = min(100.0, (int(generated) / int(max_tok)) * 100.0)
                out.append("   ", style="")
                out.append(render_bar(pct, 14), style="#3fb950")
                out.append(f" {pct:.1f}%", style="#8b949e")
        else:
            out.append("—", style="#8b949e")
        out.append("\n")

        # Active & queued queue summary from /v1/telemetry
        if snap.active_requests:
            admitted = [r for r in snap.active_requests if r.state == "admitted"]
            waiting = [r for r in snap.active_requests if r.state != "admitted"]
            out.append("\nQueue   ", style="#8b949e")
            if admitted:
                r = admitted[0]
                ttft = f" · TTFT {r.first_engine_token_s:.2f}s" if r.first_engine_token_s else ""
                out.append(f"▶ {r.id[:8]}", style="bold #3fb950")
                if r.prompt_tokens:
                    out.append(f" ({r.prompt_tokens:,} in{ttft})", style="#c9d1d9")
            if waiting:
                out.append(f"  │  {len(waiting)} waiting: ", style="#d29922")
                preview = ", ".join(
                    f"{w.id[:6]}({fmt_compact_int(w.prompt_tokens)})" for w in waiting[:3]
                )
                if len(waiting) > 3:
                    preview += f" +{len(waiting) - 3}"
                out.append(preview, style="#8b949e")
        else:
            last_t = snap.v1_status.get("last_timings") or {}
            if last_t:
                out.append("\nLast    ", style="#8b949e")
                out.append(
                    f"in {int(last_t.get('prompt_n') or 0):,} @ {float(last_t.get('prompt_per_second') or 0):.0f} tok/s  ·  "
                    f"out {int(last_t.get('predicted_n') or 0):,} @ {float(last_t.get('predicted_per_second') or 0):.1f} tok/s",
                    style="#8b949e",
                )

        self.update(out)


class OutputTailPanel(Static):
    """Live generation/thinking tail (Strata) OR live slot table / engine detail (llama.cpp, vLLM, Ollama)."""

    def on_mount(self) -> None:
        self.border_title = "Live Output Tail"

    def update_snapshot(self, snap: StrataSnapshot) -> None:
        if not snap.connected:
            self.border_title = "Live Output Tail" if snap.has_cap("tail") else "Active Slots"
            self.update(Text("Disconnected.", style="#8b949e"))
            return

        if snap.slots and not snap.has_cap("tail"):
            self._render_slots(snap)
            return

        if snap.backend == "vllm":
            self.border_title = "vLLM / SGLang Engine Status"
            kv_pct = snap.conversation_cache.get("kv_cache_pct")
            running = int(snap.engine.get("active_slots") or 0)
            queued = int(snap.live.get("queued") or 0)
            out = Text()
            out.append("Running ", style="#8b949e")
            out.append(f"{running} active", style="bold #3fb950" if running else "#8b949e")
            out.append(f"  ·  {queued} waiting\n", style="#d29922" if queued else "#8b949e")
            if kv_pct is not None:
                out.append("KV Pool ", style="#8b949e")
                out.append(render_bar(float(kv_pct), 18), style=_pct_color(float(kv_pct), 75, 90))
                out.append(f" {float(kv_pct):.1f}% used\n", style="#e6edf3")
            out.append("\n(Live text tail is only available on Strata backends.)", style="italic #6e7681")
            self.update(out)
            return

        if snap.backend == "ollama":
            self.border_title = "Ollama Loaded Residency"
            size_tot = int(snap.engine.get("size_bytes") or 0)
            size_vram = int(snap.engine.get("size_vram_bytes") or 0)
            out = Text()
            if size_tot > 0:
                vram_pct = (size_vram / size_tot) * 100.0
                out.append("Footprint ", style="#8b949e")
                out.append(f"{fmt_bytes_gib(size_tot)} total\n", style="bold #e6edf3")
                out.append("VRAM      ", style="#8b949e")
                out.append(render_bar(vram_pct, 18), style="#39c5cf")
                out.append(f" {fmt_bytes_gib(size_vram)} ({vram_pct:.0f}% GPU)\n", style="#39c5cf")
            else:
                out.append("No model currently resident in memory.", style="italic #6e7681")
            self.update(out)
            return

        st = snap.status
        phase = str(st.get("phase") or snap.live.get("phase") or "").lower()
        busy = bool(st.get("busy")) or str(snap.live.get("state") or "").lower() != "idle"
        tail = st.get("tail") or ""
        tool = st.get("tool")

        if phase == "thinking":
            self.border_title = "Live Tail · Thinking"
        elif tool:
            self.border_title = f"Live Tail · Tool: {tool}"
        elif busy:
            self.border_title = "Live Tail · Answering"
        else:
            self.border_title = "Live Output Tail (Idle)"

        if not tail:
            if busy:
                self.update(Text("Prefilling prompt / waiting for first token...", style="italic #8b949e"))
            else:
                self.update(Text("No active generation. Tail will appear here when server is busy.", style="italic #6e7681"))
            return

        # Clean leading partial-word artifact slightly only by stripping leading newlines
        cleaned = tail.strip("\n")
        style = "italic #d29922" if phase == "thinking" else "#e6edf3"
        txt = Text()
        if len(cleaned) > 650:
            txt.append("…", style="#6e7681")
            txt.append(cleaned[-650:], style=style)
        else:
            txt.append(cleaned, style=style)
        self.update(txt)

    def _render_slots(self, snap: StrataSnapshot) -> None:
        busy_n = sum(1 for s in snap.slots if s.is_processing)
        self.border_title = f"Active & Idle Slots ({busy_n}/{len(snap.slots)} busy)"
        out = Text()
        for s in snap.slots[:8]:
            out.append(f"Slot {s.id:<2} ", style="#8b949e")
            if s.is_processing:
                out.append("▶ RUN  ", style="bold #3fb950")
                task_str = f"#{s.id_task}" if s.id_task is not None else ""
                out.append(f"{task_str:<8} ", style="#58a6ff")
                cache_note = f" ({s.prompt_cached:,} kv)" if s.prompt_cached > 0 else ""
                out.append(f"in {s.prompt_tokens:,}{cache_note}", style="#c9d1d9")
                out.append(f" → out {s.decoded:,}", style="bold #e6edf3")
                if s.n_ctx > 0:
                    used = s.prompt_tokens + s.decoded
                    pct = min(100.0, (used / s.n_ctx) * 100.0)
                    out.append(f"  {pct:4.1f}% ctx", style="#39c5cf")
            else:
                out.append("○ IDLE ", style="#6e7681")
                if s.n_ctx > 0:
                    ctx_k = f"{s.n_ctx // 1024}K" if s.n_ctx % 1024 == 0 else f"{s.n_ctx:,}"
                    out.append(f"ready ({ctx_k} ctx)", style="#6e7681")
            out.append("\n")
        if len(snap.slots) > 8:
            out.append(f"… +{len(snap.slots) - 8} more slots", style="#6e7681")
        self.update(out)


class SparklinesPanel(Vertical):
    """Real-time sparklines for throughput, GPU utilization, power, temp, and memory."""

    def on_mount(self) -> None:
        self.border_title = "Live Trends (60–90s)"

    def compose(self) -> ComposeResult:
        yield Static("Decode tok/s", id="lbl-tok", classes="spark-label")
        yield Sparkline([], id="sp-tok", classes="spark-tok")
        yield Static("GPU Util %", id="lbl-gpu", classes="spark-label")
        yield Sparkline([], id="sp-gpu", classes="spark-gpu")
        yield Static("GPU Power (W)", id="lbl-pwr", classes="spark-label")
        yield Sparkline([], id="sp-pwr", classes="spark-pwr")
        yield Static("GPU Temp (°C)", id="lbl-tmp", classes="spark-label")
        yield Sparkline([], id="sp-tmp", classes="spark-tmp")
        yield Static("Memory (GiB)", id="lbl-mem", classes="spark-label")
        yield Sparkline([], id="sp-mem", classes="spark-mem")

    def update_snapshot(self, snap: StrataSnapshot) -> None:
        self._set_series(
            "lbl-tok", "sp-tok", "Decode  ", snap.hist_tok_s, "tok/s", "#3fb950"
        )
        self._set_series(
            "lbl-gpu", "sp-gpu", "GPU     ", snap.hist_gpu_util, "%", "#a371f7"
        )
        self._set_series(
            "lbl-pwr", "sp-pwr", "Power   ", snap.hist_gpu_power, "W", "#d29922"
        )
        self._set_series(
            "lbl-tmp", "sp-tmp", "Temp    ", snap.hist_gpu_temp, "°C", "#f85149"
        )
        # Prefer GTT GiB if we have >= 2 points, else System RAM GiB
        if len(snap.hist_gtt_gib) >= 2:
            self._set_series(
                "lbl-mem", "sp-mem", "GTT     ", snap.hist_gtt_gib, "GiB", "#39c5cf"
            )
        else:
            self._set_series(
                "lbl-mem", "sp-mem", "RAM     ", snap.hist_ram_gib, "GiB", "#39c5cf"
            )

    def _set_series(
        self,
        label_id: str,
        spark_id: str,
        title: str,
        data: list[float],
        unit: str,
        accent: str,
    ) -> None:
        lbl = self.query_one(f"#{label_id}", Static)
        sp = self.query_one(f"#{spark_id}", Sparkline)
        t = Text()
        t.append(title, style="#8b949e")
        if data:
            cur = data[-1]
            peak = max(data)
            avg = sum(data) / len(data)
            t.append(f"{cur:6.1f} {unit}", style=f"bold {accent}")
            t.append(f"   avg {avg:.1f}  peak {peak:.1f}", style="#6e7681")
            sp.data = data
        else:
            t.append("—", style="#6e7681")
            sp.data = [0.0]
        lbl.update(t)


class HardwarePanel(Static):
    """Strix Halo / AMDGPU GTT + System RAM + CPU + PCIe telemetry."""

    def on_mount(self) -> None:
        self.border_title = "Hardware & Unified Memory"

    def update_snapshot(self, snap: StrataSnapshot) -> None:
        hw = snap.hardware
        hws = snap.hardware_static
        sysfs = snap.sysfs_gpu

        src_label = {
            "sysfs": "local sysfs",
            "gpu-agent": "gpu-agent",
            "strata": "strata api",
            "nvidia-smi": "nvidia-smi",
            "host": "host /proc",
            "api": "engine api",
        }.get(snap.gpu_source, snap.gpu_source)
        self.border_title = f"Hardware & Unified Memory ({src_label})"

        out = Text()

        # GPU Header
        gpu_name = hws.get("gpu_name") or "GPU"
        cpu_name = str(hws.get("cpu_name") or "CPU")
        # Extract friendly Radeon name from CPU name on Strix Halo APUs (e.g. "... w/ Radeon 8060S")
        if gpu_name == "AMD Radeon" and "Radeon " in cpu_name:
            gpu_name = "AMD " + cpu_name[cpu_name.index("Radeon ") :].strip()

        out.append(gpu_name, style="bold #e6edf3")
        if sysfs and sysfs.sclk_mhz is not None:
            out.append(f"  {sysfs.sclk_mhz:.0f} MHz", style="#39c5cf")
        pcie_gen = hw.get("gpu_pcie_gen")
        pcie_w = hw.get("gpu_pcie_width")
        if pcie_gen and pcie_w:
            out.append(f"  ·  PCIe Gen{pcie_gen} x{pcie_w}", style="#8b949e")
        out.append("\n")

        # GPU Util / Temp / Power chips
        util = sysfs.gpu_busy_pct if (sysfs and sysfs.gpu_busy_pct is not None) else hw.get("gpu_util")
        temp = sysfs.temp_c if (sysfs and sysfs.temp_c is not None) else hw.get("gpu_temp")
        power = sysfs.power_w if (sysfs and sysfs.power_w is not None) else hw.get("gpu_power")
        pwr_lim = hw.get("gpu_power_limit")

        out.append("GPU     ", style="#8b949e")
        if util is not None:
            u = float(util)
            out.append(render_bar(u, 14), style="#a371f7")
            out.append(f" {u:5.0f}%", style="bold #e6edf3")
        else:
            out.append("—", style="#6e7681")
        if temp is not None:
            out.append(f"   {float(temp):.1f}°C", style=_temp_color(float(temp)))
        if power is not None:
            lim_str = f"/{float(pwr_lim):.0f}W" if pwr_lim else " W"
            out.append(f"   {float(power):.1f}{lim_str}", style="#d29922")
        out.append("\n\n")

        # GPU Memory: GTT unified pool (AMDGPU sysfs/agent) vs discrete VRAM vs APU carveout
        vram_u = (
            sysfs.vram_used_bytes
            if (sysfs and sysfs.vram_used_bytes is not None)
            else hw.get("gpu_mem_used")
        )
        vram_t = (
            sysfs.vram_total_bytes
            if (sysfs and sysfs.vram_total_bytes is not None)
            else hw.get("gpu_mem_total")
        )
        vfree = snap.engine.get("vram_free_mib")
        is_discrete_vram = (
            (sysfs is None or sysfs.gtt_total_bytes is None)
            and vram_u is not None
            and vram_t is not None
            and float(vram_t) > 2 * (1024**3)
        )

        if sysfs and sysfs.gtt_used_bytes is not None and sysfs.gtt_total_bytes:
            gtt_pct = (sysfs.gtt_used_bytes / sysfs.gtt_total_bytes) * 100.0
            out.append("GTT     ", style="#8b949e")
            out.append(render_bar(gtt_pct, 18), style=_pct_color(gtt_pct, 75, 90))
            out.append(
                f" {fmt_bytes_gib(sysfs.gtt_used_bytes)} / {fmt_bytes_gib(sysfs.gtt_total_bytes)}",
                style="bold #e6edf3",
            )
            out.append(f" ({gtt_pct:.1f}%)\n", style="#8b949e")
        elif is_discrete_vram:
            vram_pct = (float(vram_u) / float(vram_t)) * 100.0
            out.append("VRAM    ", style="#8b949e")
            out.append(render_bar(vram_pct, 18), style=_pct_color(vram_pct, 80, 93))
            out.append(
                f" {fmt_bytes_gib(vram_u)} / {fmt_bytes_gib(vram_t)}",
                style="bold #e6edf3",
            )
            out.append(f" ({vram_pct:.1f}%)\n", style="#8b949e")
        else:
            out.append("GPU Mem ", style="#8b949e")
            if vfree is not None:
                out.append(f"Engine free: {fmt_mib_auto(vfree)}", style="bold #39c5cf")
                out.append(" (add gpu-agent for APU GTT)\n", style="#6e7681")
            else:
                out.append("—", style="#6e7681")
                if not sysfs:
                    out.append(" (add gpu-agent for GPU telemetry)", style="#6e7681")
                out.append("\n")

        # System RAM
        ram_used = hw.get("ram_used")
        ram_total = hw.get("ram_total")
        out.append("Sys RAM ", style="#8b949e")
        if ram_used is not None and ram_total:
            ram_pct = (float(ram_used) / float(ram_total)) * 100.0
            out.append(render_bar(ram_pct, 18), style=_pct_color(ram_pct, 82, 93))
            out.append(
                f" {fmt_bytes_gib(ram_used)} / {fmt_bytes_gib(ram_total)}",
                style="bold #e6edf3",
            )
            out.append(f" ({ram_pct:.1f}%)\n", style="#8b949e")
        else:
            out.append("—\n", style="#6e7681")

        # Secondary memory line: Carveout + Engine Free (for APU) or Engine VRAM free (for discrete)
        if is_discrete_vram:
            out.append("Free    ", style="#8b949e")
            if vfree is not None:
                out.append(f"Engine VRAM free {fmt_mib_auto(vfree)}", style="bold #39c5cf")
            else:
                out.append("—", style="#6e7681")
        else:
            out.append("Carveout", style="#8b949e")
            if vram_u is not None and vram_t:
                out.append(
                    f" {float(vram_u) / (1024**2):.0f}/{float(vram_t) / (1024**2):.0f} MiB",
                    style="#c9d1d9",
                )
            else:
                out.append(" —", style="#6e7681")
            if vfree is not None:
                out.append("   Engine Free ", style="#8b949e")
                out.append(f"{fmt_mib_auto(vfree)}", style="bold #39c5cf")
        out.append("\n\n")

        # CPU + Disk I/O
        cpu_pct = hw.get("cpu")
        cores = hws.get("cores")
        threads = hws.get("threads")
        out.append("CPU     ", style="#8b949e")
        if cpu_pct is not None:
            cp = float(cpu_pct)
            out.append(render_bar(cp, 14), style=_pct_color(cp, 70, 90))
            out.append(f" {cp:5.1f}%", style="bold #e6edf3")
        else:
            out.append("—", style="#6e7681")
        if cores and threads:
            out.append(f"   {cores}C/{threads}T", style="#8b949e")

        dr = hw.get("disk_read_mb")
        dw = hw.get("disk_write_mb")
        if dr is not None or dw is not None:
            out.append(f"   Disk R:{float(dr or 0):.1f} W:{float(dw or 0):.1f} MB/s", style="#8b949e")

        self.update(out)


class SpeculationCard(Static):
    """Speculative decoding (dflash2 / MTP / llama.cpp) or engine capabilities card."""

    def on_mount(self) -> None:
        self.border_title = "Speculative Decoding"

    def update_snapshot(self, snap: StrataSnapshot) -> None:
        eng = snap.engine
        tot = snap.totals
        offered = int(tot.get("drafts_offered") or 0)
        accepted = int(tot.get("drafts_accepted") or 0)

        if snap.backend != "strata" and not snap.has_cap("speculation") and offered == 0:
            self.border_title = "Engine & Capabilities"
            out = Text()
            out.append("Backend ", style="#8b949e")
            out.append(fmt_backend_label(snap.backend), style="bold #58a6ff")
            if eng.get("version"):
                out.append(f"  ({eng['version']})", style="#8b949e")
            out.append("\n\n")

            if snap.backend == "llamacpp":
                mods = eng.get("modalities") or []
                mod_str = " · ".join(str(m) for m in mods) if mods else "text"
                out.append("Modes   ", style="#8b949e")
                out.append(f"{mod_str}\n", style="#e6edf3")
                out.append("Metrics ", style="#8b949e")
                if eng.get("metrics_enabled"):
                    out.append("Prometheus /metrics active", style="bold #3fb950")
                else:
                    out.append("disabled (add --metrics)", style="#d29922")
            elif snap.backend == "vllm":
                out.append("Metrics ", style="#8b949e")
                out.append("Prometheus /metrics active", style="bold #3fb950")
            elif snap.backend == "ollama":
                out.append("Loaded  ", style="#8b949e")
                out.append(f"{int(eng.get('loaded_models') or 0)} model(s)", style="#e6edf3")
            self.update(out)
            return

        self.border_title = "Speculative Decoding"
        drafter = eng.get("drafting") or "none"
        spec = eng.get("spec")
        mtp = eng.get("mtp_max")
        lookup = eng.get("lookup")

        out = Text()
        out.append("Engine  ", style="#8b949e")
        out.append(str(drafter), style="bold #a371f7")
        extras = []
        if spec is not None:
            extras.append(f"spec={spec}")
        if mtp is not None:
            extras.append(f"mtp={mtp}")
        if lookup is not None:
            extras.append(f"lookup={lookup}")
        if extras:
            out.append("  " + " · ".join(extras), style="#8b949e")
        out.append("\n\n")

        if offered > 0:
            pct = (accepted / offered) * 100.0
            out.append("Accept  ", style="#8b949e")
            out.append(render_bar(pct, 16), style="#a371f7")
            out.append(f" {pct:5.1f}%\n", style="bold #e6edf3")
            out.append("Totals  ", style="#8b949e")
            out.append(
                f"{fmt_compact_int(accepted)} / {fmt_compact_int(offered)} drafts\n",
                style="#c9d1d9",
            )
        else:
            out.append("Accept  ", style="#8b949e")
            out.append("No draft samples yet\n\n", style="#6e7681")

        # Latest request + recent mean
        recent_pcts = [
            r.draft_accept_pct
            for r in snap.completed_requests[:10]
            if r.draft_accept_pct is not None
        ]
        if recent_pcts:
            latest = recent_pcts[0]
            mean10 = sum(recent_pcts) / len(recent_pcts)
            out.append("Recent  ", style="#8b949e")
            out.append(f"last {latest:.1f}%", style="bold #39c5cf")
            out.append(f"  ·  avg({len(recent_pcts)}) {mean10:.1f}%", style="#8b949e")
        else:
            out.append("Recent  ", style="#8b949e")
            out.append("—", style="#6e7681")

        self.update(out)


class ConvCacheCard(Static):
    """Conversation KV cache (Strata) OR Prompt Cache & Slots (llama.cpp / vLLM / Ollama)."""

    def on_mount(self) -> None:
        self.border_title = "Conversation KV Cache"

    def update_snapshot(self, snap: StrataSnapshot) -> None:
        cc = snap.conversation_cache
        if snap.backend == "llamacpp":
            self.border_title = "Prompt Cache & Slots"
            slots = int(cc.get("slots") or len(snap.slots) or 0)
            active = int(cc.get("parked") or 0)
            out = Text()
            slot_pct = (active / slots * 100.0) if slots > 0 else 0.0
            out.append("Slots   ", style="#8b949e")
            out.append(render_bar(slot_pct, 14), style="#39c5cf")
            out.append(f" {active}/{slots} active\n", style="bold #e6edf3")

            p_tok = int(cc.get("prompt_tokens") or 0)
            r_tok = int(cc.get("reused_tokens") or 0)
            if p_tok == 0 and snap.slots:
                p_tok = sum(s.prompt_tokens for s in snap.slots if s.is_processing)
                r_tok = sum(s.prompt_cached for s in snap.slots if s.is_processing)
            out.append("Reuse   ", style="#8b949e")
            if p_tok > 0:
                reuse_pct = (r_tok / p_tok) * 100.0
                out.append(f"{reuse_pct:.1f}% tokens", style="bold #3fb950")
                out.append(f" ({fmt_compact_int(r_tok)}/{fmt_compact_int(p_tok)})\n", style="#8b949e")
            else:
                out.append("—\n", style="#6e7681")

            n_max = cc.get("n_tokens_max")
            busy_dec = cc.get("busy_slots_per_decode")
            out.append("Detail  ", style="#8b949e")
            bits = []
            if n_max:
                bits.append(f"peak {fmt_compact_int(n_max)} tok")
            if busy_dec is not None:
                bits.append(f"{float(busy_dec):.2f} slots/dec")
            out.append(" · ".join(bits) if bits else "live /slots cache tracking", style="#c9d1d9")
            self.update(out)
            return

        if snap.backend == "vllm":
            self.border_title = "KV Cache & Prefix Reuse"
            kv_pct = cc.get("kv_cache_pct")
            out = Text()
            out.append("KV Used ", style="#8b949e")
            if kv_pct is not None:
                out.append(render_bar(float(kv_pct), 14), style=_pct_color(float(kv_pct), 75, 90))
                out.append(f" {float(kv_pct):.1f}%\n", style="bold #e6edf3")
            else:
                out.append("—\n", style="#6e7681")
            p_tok = int(cc.get("prompt_tokens") or 0)
            r_tok = int(cc.get("reused_tokens") or 0)
            out.append("Prefix  ", style="#8b949e")
            if p_tok > 0:
                out.append(f"{r_tok / p_tok * 100:.1f}% hit", style="bold #3fb950")
            else:
                out.append("—", style="#6e7681")
            self.update(out)
            return

        if snap.backend == "ollama":
            self.border_title = "Model Residency"
            size_tot = int(snap.engine.get("size_bytes") or 0)
            size_vram = int(snap.engine.get("size_vram_bytes") or 0)
            out = Text()
            out.append("Total   ", style="#8b949e")
            out.append(f"{fmt_bytes_gib(size_tot)}\n", style="bold #e6edf3")
            out.append("VRAM    ", style="#8b949e")
            if size_tot > 0:
                pct = size_vram / size_tot * 100.0
                out.append(render_bar(pct, 14), style="#39c5cf")
                out.append(f" {fmt_bytes_gib(size_vram)} ({pct:.0f}%)", style="#39c5cf")
            else:
                out.append("—", style="#6e7681")
            self.update(out)
            return

        self.border_title = "Conversation KV Cache"
        if not cc or not cc.get("enabled", True):
            self.update(Text("Conversation cache disabled or unavailable.", style="#6e7681"))
            return

        slots = int(cc.get("slots") or 0)
        parked = int(cc.get("parked") or 0)
        budget_mib = float(cc.get("budget_mib") or 0.0)
        used_bytes = float(cc.get("bytes") or 0.0)
        used_mib = used_bytes / (1024**2)

        out = Text()
        # Slots bar
        slot_pct = (parked / slots * 100.0) if slots > 0 else 0.0
        out.append("Slots   ", style="#8b949e")
        out.append(render_bar(slot_pct, 14), style="#39c5cf")
        out.append(f" {parked}/{slots} parked\n", style="bold #e6edf3")

        # Memory bar
        mem_pct = (used_mib / budget_mib * 100.0) if budget_mib > 0 else 0.0
        out.append("Memory  ", style="#8b949e")
        out.append(render_bar(mem_pct, 14), style=_pct_color(mem_pct, 80, 95))
        out.append(f" {fmt_mib_auto(used_mib)} / {fmt_mib_auto(budget_mib)}\n", style="bold #e6edf3")

        # Reuse efficiency
        p_tok = int(cc.get("prompt_tokens") or 0)
        r_tok = int(cc.get("reused_tokens") or 0)
        reqs = int(cc.get("requests") or 0)
        reqs_r = int(cc.get("requests_reused") or 0)
        out.append("Reuse   ", style="#8b949e")
        if p_tok > 0:
            reuse_pct = (r_tok / p_tok) * 100.0
            out.append(f"{reuse_pct:.1f}% tokens", style="bold #3fb950")
            out.append(f" ({reqs_r}/{reqs} reqs)\n", style="#8b949e")
        else:
            out.append("—\n", style="#6e7681")

        # Churn counters
        parks = int(cc.get("parks") or 0)
        restores = int(cc.get("restores") or 0)
        evictions = int(cc.get("evictions") or 0)
        refused = int(cc.get("refused_total") or 0)
        out.append("Churn   ", style="#8b949e")
        out.append(f"{parks}p · {restores}r · {evictions}ev", style="#c9d1d9")
        if refused > 0:
            out.append(f" · {refused}ref", style="#d29922")

        self.update(out)


class ExpertTotalsCard(Static):
    """Expert cache allocation & session totals (Strata) OR Session Totals & Rates (other engines)."""

    def on_mount(self) -> None:
        self.border_title = "Expert Cache & Totals"

    def update_snapshot(self, snap: StrataSnapshot) -> None:
        eng = snap.engine
        tot = snap.totals
        work = snap.work

        if snap.backend != "strata" and not snap.has_cap("expert_cache"):
            self.border_title = "Session Totals & Rates"
            reqs = int(tot.get("requests") or 0)
            p_tok = int(tot.get("prompt_tokens") or 0)
            o_tok = int(tot.get("output_tokens") or 0)
            dec_ms = float(tot.get("decode_ms") or 0.0)
            avg_dec = (o_tok / (dec_ms / 1000.0)) if dec_ms > 0 else 0.0
            if avg_dec == 0.0 and snap.live.get("tok_s_mean"):
                avg_dec = float(snap.live["tok_s_mean"])
            pf_mean = snap.live.get("prefill_tok_s_mean")

            out = Text()
            out.append("Session ", style="#8b949e")
            out.append(f"{reqs:,} reqs", style="bold #e6edf3")
            out.append(f" · {fmt_compact_int(p_tok)} in · {fmt_compact_int(o_tok)} out\n\n", style="#c9d1d9")

            out.append("AvgDec  ", style="#8b949e")
            if avg_dec > 0:
                out.append(f"{avg_dec:.1f} tok/s\n", style="bold #39c5cf")
            else:
                out.append("—\n", style="#6e7681")

            out.append("Prefill ", style="#8b949e")
            if pf_mean and float(pf_mean) > 0:
                out.append(f"{float(pf_mean):,.0f} tok/s", style="bold #3fb950")
            else:
                out.append("—", style="#6e7681")
            self.update(out)
            return

        self.border_title = "Expert Cache & Totals"
        slots = eng.get("expert_slots")
        cache_mib = eng.get("expert_cache_mib")
        workers = eng.get("pool_workers")

        out = Text()
        out.append("Experts ", style="#8b949e")
        if slots is not None:
            out.append(f"{int(slots):,} slots", style="bold #e6edf3")
            if cache_mib is not None:
                out.append(f" ({fmt_mib_auto(cache_mib)})", style="#39c5cf")
            if workers is not None:
                out.append(f" · {workers}w", style="#8b949e")
        else:
            out.append("—", style="#6e7681")
        out.append("\n")

        # Expert hit rate / PCIe share from completed requests
        hit_rates = [r.hit_rate for r in snap.completed_requests[:10] if r.hit_rate is not None]
        pcie_shares = [r.pcie_share for r in snap.completed_requests[:10] if r.pcie_share is not None]
        out.append("HitRate ", style="#8b949e")
        if hit_rates:
            avg_hit = sum(hit_rates) / len(hit_rates)
            # Strata may report 0..1 or 0..100
            pct = avg_hit * 100.0 if avg_hit <= 1.0 else avg_hit
            out.append(f"{pct:.1f}%", style="bold #3fb950")
            if pcie_shares:
                avg_pcie = sum(pcie_shares) / len(pcie_shares)
                ppct = avg_pcie * 100.0 if avg_pcie <= 1.0 else avg_pcie
                out.append(f"  ·  PCIe {ppct:.1f}%", style="#d29922")
        else:
            out.append("100% resident (no misses)", style="#3fb950")
        out.append("\n\n")

        # Lifetime totals
        reqs = int(tot.get("requests") or 0)
        p_tok = int(tot.get("prompt_tokens") or 0)
        o_tok = int(tot.get("output_tokens") or 0)
        dec_ms = float(tot.get("decode_ms") or 0.0)
        avg_dec = (o_tok / (dec_ms / 1000.0)) if dec_ms > 0 else 0.0
        cancels = int(work.get("client_disconnect_cancels") or 0)

        out.append("Session ", style="#8b949e")
        out.append(f"{reqs:,} reqs", style="bold #e6edf3")
        out.append(f" · {fmt_compact_int(p_tok)} in · {fmt_compact_int(o_tok)} out\n", style="#c9d1d9")

        out.append("AvgRate ", style="#8b949e")
        if avg_dec > 0:
            out.append(f"{avg_dec:.1f} tok/s decode", style="bold #39c5cf")
        else:
            out.append("—", style="#6e7681")
        if cancels > 0:
            out.append(f"  ·  {cancels} cancels", style="#d29922")

        self.update(out)


class FleetThroughputCard(Static):
    """Aggregate live throughput and queue load across all fleet servers."""

    def on_mount(self) -> None:
        self.border_title = "Fleet Throughput"

    def update_fleet(self, snapshots: list[StrataSnapshot]) -> None:
        online = [s for s in snapshots if s.connected]
        busy = [
            s
            for s in online
            if str(s.live.get("state") or "idle").lower() != "idle" or bool(s.status.get("busy"))
        ]
        tot_tok = sum(float(s.live.get("tok_s") or 0.0) for s in online)
        tot_mean = sum(float(s.live.get("tok_s_mean") or 0.0) for s in online)
        tot_prefill = sum(float(s.live.get("prefill_tok_s_mean") or 0.0) for s in online)
        tot_queued = sum(int(s.live.get("queued") or 0) for s in online)
        tot_active = sum(
            len([r for r in s.active_requests if r.state == "admitted"]) or (1 if s in busy else 0)
            for s in online
        )

        out = Text()
        out.append("Decode  ", style="#8b949e")
        out.append(f"{tot_tok:6.1f} tok/s", style="bold #3fb950")
        out.append(f"  (mean {tot_mean:.1f})\n", style="#8b949e")

        out.append("Prefill ", style="#8b949e")
        out.append(f"{tot_prefill:,.0f} tok/s\n", style="bold #39c5cf")

        out.append("Nodes   ", style="#8b949e")
        out.append(f"{len(online)}/{len(snapshots)} online", style="bold #e6edf3")
        out.append(f"  ·  {len(busy)} busy\n", style="#d29922" if busy else "#8b949e")

        out.append("Work    ", style="#8b949e")
        out.append(f"{tot_active} active", style="bold #3fb950" if tot_active else "#8b949e")
        out.append(
            f"  ·  {tot_queued} queued",
            style="bold #d29922" if tot_queued else "#8b949e",
        )
        self.update(out)


class FleetHardwareCard(Static):
    """Aggregate GPU power, peak thermals, and unified memory across the fleet."""

    def on_mount(self) -> None:
        self.border_title = "Fleet Hardware & Power"

    def update_fleet(self, snapshots: list[StrataSnapshot]) -> None:
        online = [s for s in snapshots if s.connected]
        if not online:
            self.update(Text("No online servers.", style="#f85149"))
            return

        utils: list[float] = []
        temps: list[float] = []
        powers: list[float] = []
        gtt_used = 0
        gtt_total = 0
        vram_used = 0.0
        vram_total = 0.0
        ram_used = 0.0
        ram_total = 0.0

        for s in online:
            sysfs = s.sysfs_gpu
            hw = s.hardware
            u = sysfs.gpu_busy_pct if (sysfs and sysfs.gpu_busy_pct is not None) else hw.get("gpu_util")
            t = sysfs.temp_c if (sysfs and sysfs.temp_c is not None) else hw.get("gpu_temp")
            p = sysfs.power_w if (sysfs and sysfs.power_w is not None) else hw.get("gpu_power")
            if u is not None:
                utils.append(float(u))
            if t is not None:
                temps.append(float(t))
            if p is not None:
                powers.append(float(p))
            if sysfs and sysfs.gtt_used_bytes is not None and sysfs.gtt_total_bytes:
                gtt_used += sysfs.gtt_used_bytes
                gtt_total += sysfs.gtt_total_bytes
            elif (
                hw.get("gpu_mem_used") is not None
                and hw.get("gpu_mem_total") is not None
                and float(hw["gpu_mem_total"]) > 2 * (1024**3)
            ):
                vram_used += float(hw["gpu_mem_used"])
                vram_total += float(hw["gpu_mem_total"])
            if hw.get("ram_used") is not None and hw.get("ram_total"):
                ram_used += float(hw["ram_used"])
                ram_total += float(hw["ram_total"])

        out = Text()
        out.append("Power   ", style="#8b949e")
        if powers:
            out.append(f"{sum(powers):.1f} W total", style="bold #d29922")
            out.append(f"  (peak {max(powers):.0f} W)\n", style="#8b949e")
        else:
            out.append("—\n", style="#6e7681")

        out.append("GPU     ", style="#8b949e")
        if utils:
            out.append(f"avg {sum(utils)/len(utils):.0f}%", style="bold #a371f7")
        else:
            out.append("—", style="#6e7681")
        if temps:
            peak_t = max(temps)
            out.append(f"   peak {peak_t:.1f}°C\n", style=_temp_color(peak_t))
        else:
            out.append("\n")

        if gtt_total > 0 and vram_total > 0:
            comb_u = gtt_used + vram_used
            comb_t = gtt_total + vram_total
            pct = comb_u / comb_t * 100.0
            out.append("GPU Mem ", style="#8b949e")
            out.append(f"{fmt_bytes_gib(comb_u)} / {fmt_bytes_gib(comb_t)}", style="bold #e6edf3")
            out.append(f" ({pct:.0f}%)\n", style="#8b949e")
        elif gtt_total > 0:
            pct = gtt_used / gtt_total * 100.0
            out.append("GTT     ", style="#8b949e")
            out.append(f"{fmt_bytes_gib(gtt_used)} / {fmt_bytes_gib(gtt_total)}", style="bold #e6edf3")
            out.append(f" ({pct:.0f}%)\n", style="#8b949e")
        elif vram_total > 0:
            pct = vram_used / vram_total * 100.0
            out.append("VRAM    ", style="#8b949e")
            out.append(f"{fmt_bytes_gib(vram_used)} / {fmt_bytes_gib(vram_total)}", style="bold #e6edf3")
            out.append(f" ({pct:.0f}%)\n", style="#8b949e")
        else:
            out.append("GTT     ", style="#8b949e")
            out.append("— (enable gpu-agent for remote GTT)\n", style="#6e7681")

        out.append("Sys RAM ", style="#8b949e")
        if ram_total > 0:
            pct = ram_used / ram_total * 100.0
            out.append(f"{fmt_bytes_gib(ram_used)} / {fmt_bytes_gib(ram_total)}", style="bold #e6edf3")
            out.append(f" ({pct:.0f}%)", style="#8b949e")
        else:
            out.append("—", style="#6e7681")

        self.update(out)


class FleetCacheCard(Static):
    """Fleet-wide session totals, draft acceptance, and KV reuse."""

    def on_mount(self) -> None:
        self.border_title = "Fleet Totals & Efficiency"

    def update_fleet(self, snapshots: list[StrataSnapshot]) -> None:
        online = [s for s in snapshots if s.connected]
        reqs = sum(int(s.totals.get("requests") or 0) for s in online)
        in_tok = sum(int(s.totals.get("prompt_tokens") or 0) for s in online)
        out_tok = sum(int(s.totals.get("output_tokens") or 0) for s in online)
        off = sum(int(s.totals.get("drafts_offered") or 0) for s in online)
        acc = sum(int(s.totals.get("drafts_accepted") or 0) for s in online)
        cc_prompt = sum(int(s.conversation_cache.get("prompt_tokens") or 0) for s in online)
        cc_reused = sum(int(s.conversation_cache.get("reused_tokens") or 0) for s in online)
        cancels = sum(int(s.work.get("client_disconnect_cancels") or 0) for s in online)

        out = Text()
        out.append("Session ", style="#8b949e")
        out.append(f"{reqs:,} reqs\n", style="bold #e6edf3")

        out.append("Tokens  ", style="#8b949e")
        out.append(f"{fmt_compact_int(in_tok)} in · {fmt_compact_int(out_tok)} out\n", style="#c9d1d9")

        out.append("Drafts  ", style="#8b949e")
        if off > 0:
            pct = acc / off * 100.0
            out.append(f"{pct:.1f}% accepted", style="bold #a371f7")
            out.append(f" ({fmt_compact_int(acc)}/{fmt_compact_int(off)})\n", style="#8b949e")
        else:
            out.append("—\n", style="#6e7681")

        out.append("KVReuse ", style="#8b949e")
        if cc_prompt > 0:
            pct = cc_reused / cc_prompt * 100.0
            out.append(f"{pct:.1f}% tokens", style="bold #3fb950")
        else:
            out.append("—", style="#6e7681")
        if cancels > 0:
            out.append(f"  ·  {cancels} cancels", style="#d29922")

        self.update(out)


def _active_timing(snap: StrataSnapshot) -> tuple[float | None, float | None]:
    """Return (start_ts, elapsed_s) for a busy node's current activity."""
    raw_elapsed = snap.live.get("elapsed_s")
    if raw_elapsed is None:
        raw_elapsed = snap.status.get("elapsed_s")
    elapsed_s: float | None = None
    if raw_elapsed is not None:
        try:
            elapsed_s = max(0.0, float(raw_elapsed))
        except (TypeError, ValueError):
            elapsed_s = None

    admitted = [r for r in snap.active_requests if r.state == "admitted"]
    candidates = admitted or snap.active_requests
    starts = [
        ts
        for r in candidates
        for ts in (r.admitted_at if (r.admitted_at and r.admitted_at > 0) else r.queued_at,)
        if ts is not None and ts > 0
    ]
    start_ts: float | None = min(starts) if starts else None

    if start_ts is not None:
        if (elapsed_s is None or len(candidates) > 1) and snap.sampled_at > 0:
            elapsed_s = max(0.0, snap.sampled_at - start_ts)
    elif elapsed_s is not None and snap.sampled_at > 0:
        start_ts = max(0.0, snap.sampled_at - elapsed_s)

    return start_ts, elapsed_s


def _slot_timing(snap: StrataSnapshot, slot: SlotInfo) -> tuple[float | None, float | None]:
    """Return (start_ts, elapsed_s) for a specific processing slot when available."""
    exact_id = f"s{slot.id}:{slot.id_task}" if slot.id_task is not None else f"slot-{slot.id}"
    prefix = f"s{slot.id}:"
    req = next((r for r in snap.active_requests if r.id == exact_id), None)
    if req is None:
        req = next(
            (r for r in snap.active_requests if r.id.startswith(prefix) or r.id == f"slot-{slot.id}"),
            None,
        )
    if req is None:
        return None, None
    start_ts = req.admitted_at if (req.admitted_at and req.admitted_at > 0) else req.queued_at
    if start_ts is not None and start_ts > 0:
        dur = max(0.0, snap.sampled_at - start_ts) if snap.sampled_at > 0 else None
        return start_ts, dur
    return None, None


def _append_timing(
    out: Text,
    start_ts: float | None,
    stop_ts: float | None,
    duration_s: float | None,
    *,
    active: bool,
) -> int:
    """Append 'HH:MM:SS–HH:MM:SS   31.6s  ' (or 'HH:MM:SS–running   12.4s  ') and return width."""
    if active:
        if start_ts is not None and start_ts > 0:
            out.append(fmt_clock(start_ts), style="#8b949e")
            out.append("–", style="#6e7681")
            out.append(f"{'running':<8}", style="#3fb950")
        else:
            out.append(f"{'running':<17}", style="#3fb950")
    else:
        if start_ts is not None and start_ts > 0 and stop_ts is not None and stop_ts > 0:
            out.append(fmt_clock(start_ts), style="#8b949e")
            out.append("–", style="#6e7681")
            out.append(fmt_clock(stop_ts), style="#8b949e")
        else:
            out.append(f"{'—':<17}", style="#6e7681")

    dur_str = fmt_duration(duration_s)
    dur_col = f" {dur_str:>7}  "
    out.append(dur_col, style="#e6edf3" if active else "#c9d1d9")
    return 17 + len(dur_col)


class FleetActivityPanel(Static):
    """Live tails from busy nodes plus latest completed requests across the fleet."""

    def on_mount(self) -> None:
        self.border_title = "Fleet Live Activity"

    def update_fleet(self, snapshots: list[StrataSnapshot]) -> None:
        out = Text()
        lines = 0

        # Collect active jobs / nodes and recent completed entries first so server columns align
        active_jobs: list[tuple[StrataSnapshot, JobRecord]] = []
        active_entries: list[tuple[StrataSnapshot, str, list[SlotInfo]]] = []
        for s in snapshots:
            if not s.connected:
                continue
            running_jobs = [j for j in s.jobs if j.state == "running"]
            if running_jobs:
                for j in running_jobs[:4]:
                    active_jobs.append((s, j))
                continue
            tail = (s.status.get("tail") or "").strip()
            state = str(s.live.get("state") or ("generating" if s.status.get("busy") else "idle")).lower()
            busy = bool(s.status.get("busy")) or state not in ("idle", "ready")
            if not busy:
                continue
            running_slots = [sl for sl in s.slots if sl.is_processing] if s.slots else []
            active_entries.append((s, tail, running_slots))

        recent_all: list[tuple[float, str, CompletedRequest | JobRecord]] = []
        for s in snapshots:
            done_jobs = [j for j in s.jobs if j.state != "running"]
            if done_jobs and s.backend != "strata":
                for j in done_jobs[:50]:
                    recent_all.append((j.finished_at or j.started_at, s.server_name, j))
            else:
                for r in s.completed_requests[:50]:
                    recent_all.append((r.time, s.server_name, r))
        recent_all.sort(key=lambda x: x[0], reverse=True)
        visible_recent = recent_all[:50]

        visible_names = (
            [s.server_name for s, _ in active_jobs]
            + [s.server_name for s, _, _ in active_entries]
            + [sname for _, sname, _ in visible_recent]
        )
        tag_w = max((len(n) + 2 for n in visible_names), default=0)

        # Active jobs captured by strata-job-proxy (includes client + query preview)
        for s, job in active_jobs:
            tag = f"{f'[{s.server_name}]':<{tag_w}}  "
            out.append(tag, style="bold #39c5cf")
            timing_w = _append_timing(out, job.started_at, None, job.duration_s, active=True)
            client = f"@{job.client_label}" if job.client_label != "—" else ""
            meta = f"{client:<14} " if client else ""
            out.append(meta, style="bold #a371f7")
            out.append("RUN ", style="bold #3fb950")
            if job.prompt_preview:
                prefix_len = len(tag) + timing_w + len(meta) + 4
                avail = (
                    max(20, self.content_size.width - prefix_len)
                    if self.content_size.width > 0
                    else 60
                )
                snippet = job.prompt_preview
                if len(snippet) > avail:
                    snippet = snippet[: avail - 1] + "…"
                out.append(f'"{snippet}"\n', style="#e6edf3")
            elif job.model:
                out.append(f"{job.model}\n", style="#c9d1d9")
            else:
                out.append(f"{job.path}\n", style="#c9d1d9")
            lines += 1

        # Active tails or live slot activity from busy nodes without proxy jobs
        for s, tail, running in active_entries:
            start_ts, elapsed_s = _active_timing(s)
            tag = f"{f'[{s.server_name}]':<{tag_w}}  "
            if tail:
                phase = str(s.status.get("phase") or s.live.get("phase") or "gen").upper()
                phase_col = f"{phase:<9} "
                out.append(tag, style="bold #39c5cf")
                timing_w = _append_timing(out, start_ts, None, elapsed_s, active=True)
                out.append(
                    phase_col,
                    style="bold #d29922" if phase == "THINKING" else "bold #3fb950",
                )
                snippet = " ".join(tail.splitlines())
                prefix_len = len(tag) + timing_w + len(phase_col)
                avail = (
                    max(20, self.content_size.width - prefix_len)
                    if self.content_size.width > 0
                    else 80
                )
                if len(snippet) > avail:
                    snippet = "…" + snippet[-(avail - 1) :]
                out.append(snippet + "\n", style="italic #c9d1d9" if phase == "THINKING" else "#e6edf3")
                lines += 1
            elif running:
                slot_parts: list[str] = []
                for sl in running[:3]:
                    part = f"s{sl.id}: in {sl.prompt_tokens:,} → out {sl.decoded:,}"
                    if len(running) > 1:
                        _, sl_dur = _slot_timing(s, sl)
                        if sl_dur is not None:
                            part += f" ({fmt_duration(sl_dur)})"
                    slot_parts.append(part)
                slot_desc = ", ".join(slot_parts)
                if len(running) > 3:
                    slot_desc += f" +{len(running) - 3}"
                out.append(tag, style="bold #39c5cf")
                _append_timing(out, start_ts, None, elapsed_s, active=True)
                out.append(f"{len(running)}/{len(s.slots)} slots ", style="bold #3fb950")
                out.append(slot_desc + "\n", style="#e6edf3")
                lines += 1
            else:
                phase = str(s.status.get("phase") or s.live.get("phase") or s.live.get("state") or "busy").upper()
                out.append(tag, style="bold #39c5cf")
                _append_timing(out, start_ts, None, elapsed_s, active=True)
                out.append(
                    f"{phase:<9} ",
                    style="bold #d29922" if phase == "THINKING" else "bold #3fb950",
                )
                details: list[str] = []
                ptok = s.live.get("prompt_tokens")
                gen = s.live.get("generated")
                tok_s = float(s.live.get("tok_s") or 0.0)
                active_slots = int(s.engine.get("active_slots") or 0)
                if ptok is not None and gen is not None:
                    details.append(f"in {int(ptok):,} → out {int(gen):,}")
                elif ptok is not None:
                    details.append(f"in {int(ptok):,} tokens")
                elif active_slots > 0:
                    details.append(f"{active_slots} active")
                if tok_s > 0.1:
                    details.append(f"{tok_s:.1f} t/s")
                out.append((" · ".join(details) if details else "in progress…") + "\n", style="#e6edf3")
                lines += 1

        # Most recent completed requests / proxied jobs across all nodes
        if visible_recent:
            if lines > 0:
                out.append("\n")
            for _, sname, item in visible_recent:
                tag = f"{f'[{sname}]':<{tag_w}}  "
                if isinstance(item, JobRecord):
                    out.append(tag, style="#58a6ff")
                    timing_w = _append_timing(
                        out, item.started_at, item.finished_at, item.duration_s, active=False
                    )
                    client_s = f"@{item.client_label}" if item.client_label != "—" else "—"
                    client_col = f"{client_s[:16]:<16} "
                    out.append(client_col, style="#a371f7")
                    status_label = item.finish_reason or (
                        str(item.status_code) if item.status_code else item.state
                    )
                    st_style = "#3fb950" if item.state == "done" else "#f85149"
                    st_col = f"{status_label[:6]:<6} "
                    out.append(st_col, style=st_style)
                    tok_parts = []
                    if item.prompt_tokens is not None or item.output_tokens is not None:
                        p_s = f"{item.prompt_tokens:,}" if item.prompt_tokens is not None else "—"
                        o_s = f"{item.output_tokens:,}" if item.output_tokens is not None else "—"
                        tok_parts.append(f"in {p_s} → out {o_s}")
                    if item.decode_tok_s:
                        tok_parts.append(f"{item.decode_tok_s:.1f} t/s")
                    summary = " · ".join(tok_parts)
                    if summary:
                        out.append(summary, style="#c9d1d9")
                    if item.prompt_preview:
                        used_w = len(tag) + timing_w + len(client_col) + len(st_col) + len(summary) + 3
                        avail = (
                            max(12, self.content_size.width - used_w)
                            if self.content_size.width > 0
                            else 40
                        )
                        if avail >= 12:
                            snippet = item.prompt_preview
                            if len(snippet) > avail:
                                snippet = snippet[: avail - 1] + "…"
                            out.append(f'  "{snippet}"', style="#8b949e")
                    out.append("\n")
                    lines += 1
                    continue

                req = item
                dec = f"{req.decode_tok_s:.1f} t/s" if req.decode_tok_s else "—"
                draft = f"draft {req.draft_accept_pct:.0f}%" if req.draft_accept_pct is not None else ""
                out.append(tag, style="#58a6ff")
                _append_timing(out, req.started_at, req.time, req.duration_s, active=False)
                out.append(f"{req.id[:8]:<8} ", style="#8b949e")
                out.append(f"{req.finish or 'done':<6} ", style="#3fb950" if req.finish == "stop" else "#d29922")
                out.append(
                    f"in {req.prompt_tokens:,} → out {req.output_tokens:,} · {dec}",
                    style="#c9d1d9",
                )
                if draft:
                    out.append(f" · {draft}", style="#a371f7")
                out.append("\n")
                lines += 1

        if lines == 0:
            out.append("All fleet nodes idle. Live tails and completed requests will appear here.", style="italic #6e7681")

        self.update(out)
