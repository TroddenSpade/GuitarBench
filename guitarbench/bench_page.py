"""Interactive guided test bench."""

from __future__ import annotations

from queue import Empty, Queue
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import wave

import numpy as np

from .analysis import average_captures
from . import theme
from .theme import COLORS
from .validators import STATUS_LABELS, TestDefinition, TestResult
from .widgets import LevelMeter, PageHeader, SignalScope, StatusBadge


class BenchPage(ttk.Frame):
    def __init__(self, master, controller):
        super().__init__(master, padding=(28, 24))
        self.controller = controller
        self._test_by_item: dict[str, TestDefinition] = {}
        self._category_items: set[str] = set()
        self._selected_test_id: str | None = None
        self._capture_queue: Queue = Queue()
        self._capturing = False
        self._capture_thread: threading.Thread | None = None
        self._capture_generation = 0
        self._poll_job = None
        self._last_capture = None
        self._visible_result: TestResult | None = None
        self._pending_advance = False
        self._updating_selection = False
        self._rendered_current: tuple[str, str] | None = None

        header = ttk.Frame(self)
        header.pack(fill="x", pady=(0, 16))
        header.columnconfigure(0, weight=1)
        PageHeader(
            header,
            "Test bench",
            "Connect an input, follow each instruction, and capture a consistent chord for every step.",
            kicker="Test bench  /  Guided measurement",
        ).grid(row=0, column=0, sticky="w")
        header_actions = ttk.Frame(header)
        header_actions.grid(row=0, column=1, sticky="e")
        self.run_all_button = ttk.Button(header_actions, text="Run full bench", style="Accent.TButton", command=self.run_all)
        self.run_all_button.pack(side="left")
        self.baseline_button = ttk.Button(header_actions, text="Save baseline", command=self.save_baseline)
        self.baseline_button.pack(side="left", padx=(7, 0))
        self.readout_button = ttk.Button(header_actions, text="Build live readout", command=self.build_readout)
        self.readout_button.pack(side="left", padx=(7, 0))
        self.stop_header_button = ttk.Button(header_actions, text="Stop", command=self.stop_run)
        self.stop_header_button.pack(side="left", padx=(7, 0))

        body = ttk.Frame(self)
        body.pack(fill="both", expand=True)
        body.columnconfigure(1, weight=1)
        body.rowconfigure(0, weight=1)

        plan_card = tk.Frame(body, bg=COLORS["panel"], highlightthickness=1,
                             highlightbackground=COLORS["border"], padx=14, pady=14, width=352)
        plan_card.grid(row=0, column=0, sticky="nsew", padx=(0, 12))
        plan_card.grid_propagate(False)
        plan_card.columnconfigure(0, weight=1)
        plan_card.rowconfigure(2, weight=1)
        ttk.Label(plan_card, text="TEST PLAN", style="PanelMuted.TLabel", font=(theme.FONT, 8, "bold")).grid(row=0, column=0, sticky="w")
        self.plan_summary = ttk.Label(plan_card, text="", style="Panel.TLabel", font=(theme.FONT, 10, "bold"))
        self.plan_summary.grid(row=1, column=0, sticky="w", pady=(3, 8))
        tree_wrap = ttk.Frame(plan_card, style="Panel.TFrame")
        tree_wrap.grid(row=2, column=0, sticky="nsew")
        tree_wrap.columnconfigure(0, weight=1)
        tree_wrap.rowconfigure(0, weight=1)
        self.tree = ttk.Treeview(tree_wrap, columns=("status",), show="tree headings", selectmode="browse")
        self.tree.heading("#0", text="Component")
        self.tree.heading("status", text="Result")
        self.tree.column("#0", width=205, minwidth=150)
        self.tree.column("status", width=82, anchor="center", stretch=False)
        self.tree.grid(row=0, column=0, sticky="nsew")
        scroll = ttk.Scrollbar(tree_wrap, orient="vertical", command=self.tree.yview)
        scroll.grid(row=0, column=1, sticky="ns")
        self.tree.configure(yscrollcommand=scroll.set)
        self.tree.bind("<<TreeviewSelect>>", self._on_select)
        self.tree.tag_configure("pass", foreground=COLORS["green"])
        self.tree.tag_configure("warn", foreground=COLORS["yellow"])
        self.tree.tag_configure("fail", foreground=COLORS["red"])
        self.tree.tag_configure("skipped", foreground=COLORS["muted"])
        self.tree.tag_configure("not_tested", foreground=COLORS["muted"])
        self.tree.tag_configure("category", foreground=COLORS["faint"], font=(theme.FONT, 9, "bold"))
        self.progress_label = ttk.Label(plan_card, text="0 / 0 tests complete", style="PanelMuted.TLabel")
        self.progress_label.grid(row=3, column=0, sticky="w", pady=(9, 3))
        self.overall_progress = ttk.Progressbar(plan_card, mode="determinate", maximum=100)
        self.overall_progress.grid(row=4, column=0, sticky="ew")

        self.detail_card = tk.Frame(body, bg=COLORS["panel"], highlightthickness=1,
                                    highlightbackground=COLORS["border"], padx=20, pady=18)
        self.detail_card.grid(row=0, column=1, sticky="nsew")
        self.detail_card.columnconfigure(0, weight=1)
        self.detail_card.rowconfigure(4, weight=1)

        top = ttk.Frame(self.detail_card, style="Panel.TFrame")
        top.grid(row=0, column=0, sticky="ew")
        top.columnconfigure(0, weight=1)
        self.category_label = ttk.Label(top, text="SELECT A TEST", style="PanelMuted.TLabel", font=(theme.FONT, 8, "bold"))
        self.category_label.grid(row=0, column=0, sticky="w")
        self.connection_hint = ttk.Label(top, text="", style="PanelMuted.TLabel")
        self.connection_hint.grid(row=0, column=1, sticky="e", padx=(0, 10))
        self.badge = StatusBadge(top, status="not_tested")
        self.badge.grid(row=0, column=2, sticky="e")
        self.title_label = ttk.Label(self.detail_card, text="Ready for the bench", style="PanelTitle.TLabel", font=(theme.FONT, 20, "bold"), wraplength=520)
        self.title_label.grid(row=1, column=0, sticky="w", pady=(7, 4))
        self.description_label = ttk.Label(self.detail_card, text="Choose a test from the plan or run the full bench.", style="PanelMuted.TLabel", wraplength=530, justify="left")
        self.description_label.grid(row=2, column=0, sticky="w")

        instruction_panel = tk.Frame(self.detail_card, bg=COLORS["panel_alt"], padx=17, pady=14,
                                     highlightthickness=1, highlightbackground=COLORS["border"])
        instruction_panel.grid(row=3, column=0, sticky="ew", pady=(16, 13))
        tk.Frame(instruction_panel, bg=COLORS["accent"], height=2).pack(fill="x", pady=(0, 9))
        self.step_number = tk.Label(instruction_panel, text="STEP 1 OF 1", bg=COLORS["panel_alt"], fg=COLORS["accent"], font=(theme.FONT, 8, "bold"))
        self.step_number.pack(anchor="w")
        self.step_title = tk.Label(instruction_panel, text="Press Run full bench to begin.", bg=COLORS["panel_alt"], fg=COLORS["text"], font=(theme.FONT, 13, "bold"), justify="left", anchor="w")
        self.step_title.pack(anchor="w", pady=(5, 5))
        self.instruction_label = tk.Label(
            instruction_panel,
            text="The demo input lets you try the workflow without hardware. Select a real audio interface in the sidebar to test a guitar.",
            bg=COLORS["panel_alt"],
            fg=COLORS["muted"],
            font=(theme.FONT, 10),
            wraplength=530,
            justify="left",
            anchor="w",
        )
        self.instruction_label.pack(fill="x")

        scroll_content = tk.Frame(self.detail_card, bg=COLORS["panel"])
        scroll_content.grid(row=4, column=0, sticky="nsew")
        self.meter = LevelMeter(scroll_content, height=92)
        self.meter.pack(fill="x", pady=(0, 8))
        self.scope = SignalScope(scroll_content, height=110)
        self.scope.pack(fill="both", expand=True)

        self.result_text = tk.Text(
            self.detail_card,
            height=7,
            bg=COLORS["paper"],
            fg=COLORS["ink"],
            insertbackground=COLORS["ink"],
            relief="flat",
            padx=12,
            pady=9,
            wrap="word",
            font=(theme.MONO, 9),
            highlightthickness=1,
            highlightbackground=COLORS["paper_line"],
            state="disabled",
        )
        self.result_text.grid(row=5, column=0, sticky="ew", pady=(10, 10))
        self.result_text.grid_remove()

        actions = ttk.Frame(self.detail_card, style="Panel.TFrame")
        actions.grid(row=6, column=0, sticky="ew")
        self.start_button = ttk.Button(actions, text="Run this test", command=self.run_selected)
        self.start_button.pack(side="left")
        self.capture_button = ttk.Button(actions, text="Capture sample", style="Accent.TButton", command=self.capture)
        self.capture_button.pack(side="left")
        self.skip_button = ttk.Button(actions, text="Skip test", command=self.skip)
        self.skip_button.pack(side="left", padx=(7, 0))
        self.wav_button = ttk.Button(actions, text="Save WAV...", command=self.save_wav)
        self.wav_button.pack(side="left", padx=(7, 0))
        self.stop_button = ttk.Button(actions, text="Stop", command=self.stop_run)
        self.stop_button.pack(side="left", padx=(7, 0))

        self.refresh_plan()
        self._show_idle()

    # ---------- plan rendering ----------

    def refresh_plan(self) -> None:
        session = self.controller.session
        selected = self._selected_test_id
        for item in self.tree.get_children():
            self.tree.delete(item)
        self._test_by_item.clear()
        self._category_items.clear()
        categories: list[str] = []
        for test in session.plan:
            if test.category not in categories:
                categories.append(test.category)
        category_ids = {}
        for category in categories:
            slug = "cat_" + str(len(category_ids))
            category_ids[category] = slug
            self.tree.insert("", "end", iid=slug, text=category.upper(), values=("",), tags=("category",), open=True)
            self._category_items.add(slug)
        for test in session.plan:
            result = session.results.get(test.id)
            status = result.status if result else "not_tested"
            label = STATUS_LABELS.get(status, status.title())
            self.tree.insert(
                category_ids[test.category],
                "end",
                iid=test.id,
                text=test.title,
                values=(label,),
                tags=(status,),
            )
            self._test_by_item[test.id] = test
        counts = session.status_counts()
        tested = len(session.results)
        self.plan_summary.configure(text=f"{len(session.plan)} tests - {counts['pass']} pass - {counts['warn']} check - {counts['fail']} fail")
        done = counts["pass"] + counts["warn"] + counts["fail"] + counts["skipped"]
        self.progress_label.configure(text=f"{done} / {len(session.plan)} tests complete")
        self.overall_progress["value"] = (done / len(session.plan) * 100) if session.plan else 0
        if selected in self._test_by_item:
            self._select_tree(selected)
        elif session.current_test is not None:
            self._selected_test_id = session.current_test.id
            self._select_tree(session.current_test.id)

    def _select_tree(self, item_id: str):
        self._updating_selection = True
        try:
            self.tree.selection_set(item_id)
            self.tree.see(item_id)
        finally:
            self._updating_selection = False

    def _on_select(self, _event=None):
        if self._updating_selection:
            return
        selection = self.tree.selection()
        if not selection or selection[0] not in self._test_by_item:
            return
        if selection[0] == self._selected_test_id:
            # A TreeviewSelect event can be queued by the programmatic
            # re-selection inside refresh_plan().  Ignore it: the selected test
            # has not changed, so it must not replace the current review /
            # instruction panel or disable the Continue button.
            return
        self._selected_test_id = selection[0]
        current = self.controller.session.current_test
        if current and current.id == self._selected_test_id:
            step = self.controller.session.current_step
            key = (current.id, step.key if step else "")
            if key == self._rendered_current:
                return
            self._show_current()
        else:
            result = self.controller.session.results.get(self._selected_test_id)
            test = self._test_by_item[self._selected_test_id]
            self._show_preview(test, result)

    def _show_idle(self):
        self._rendered_current = None
        if self._selected_test_id and self._selected_test_id in self._test_by_item:
            test = self._test_by_item[self._selected_test_id]
            self._show_preview(test, self.controller.session.results.get(test.id))
            return
        self.category_label.configure(text="SELECT A TEST")
        self.title_label.configure(text="Ready for the bench")
        self.description_label.configure(text="Choose a test from the plan or run the full bench.")
        self.step_number.configure(text="STEP 1 OF 1")
        self.step_title.configure(text="Press Run full bench to begin.")
        self.instruction_label.configure(text="The demo input lets you try the workflow without hardware. Select a real audio interface in the sidebar to test a guitar.")
        self.badge.set("not_tested")
        self._set_buttons("idle")
        self._hide_result()
        self.meter.reset()
        self.scope.clear()

    def _show_preview(self, test: TestDefinition, result: TestResult | None):
        self._rendered_current = None
        step = test.steps[0]
        self.category_label.configure(text=test.category.upper())
        self.title_label.configure(text=test.title)
        self.description_label.configure(text=test.description)
        self.step_number.configure(text=f"STEP 1 OF {len(test.steps)}")
        self.step_title.configure(text=step.title)
        self.instruction_label.configure(text=step.instruction)
        if result:
            self.badge.set(result.status)
            self._show_result(result)
            self._set_buttons("result")
        else:
            self.badge.set("not_tested")
            self._hide_result()
            self._set_buttons("idle")
        self.meter.reset()
        self.scope.clear()

    def _show_current(self):
        session = self.controller.session
        test = session.current_test
        step = session.current_step
        if test is None or step is None:
            if session.completed:
                self._show_finished()
            else:
                self._show_idle()
            return
        self._pending_advance = False
        self.capture_button.configure(text="Capture sample")
        self._selected_test_id = test.id
        self._rendered_current = (test.id, step.key)
        try:
            self._select_tree(test.id)
        except tk.TclError:
            pass
        step_index, step_total = session.current_step_number
        self.category_label.configure(text=f"{test.category.upper()}  -  TEST {session.overall_progress[0] + 1} OF {session.overall_progress[1]}")
        self.title_label.configure(text=test.title)
        self.description_label.configure(text=test.description)
        self.step_number.configure(text=f"STEP {step_index} OF {step_total}")
        self.step_title.configure(text=step.title)
        self.instruction_label.configure(text=step.instruction)
        self.badge.set("running")
        self._hide_result()
        self._set_buttons("active")
        self.meter.reset()
        self.scope.clear(getattr(self.controller.audio.connected_device, "is_demo", False) and "Demo input - press Capture sample" or "Press Capture sample, then play")

    def _show_result(self, result: TestResult):
        self._visible_result = result
        if result.status != "running":
            self.badge.set(result.status)
        self.result_text.grid()
        body = f"{result.summary}"
        if result.details:
            body += "\n\n" + result.details
        self.result_text.configure(state="normal")
        self.result_text.delete("1.0", "end")
        self.result_text.insert("1.0", body)
        self.result_text.configure(state="disabled")

    def _hide_result(self):
        self._visible_result = None
        self.result_text.grid_remove()

    def _show_finished(self):
        self._pending_advance = False
        self._rendered_current = None
        self.capture_button.configure(text="Capture sample")
        session = self.controller.session
        counts = session.status_counts()
        self.category_label.configure(text="BENCH COMPLETE")
        self.title_label.configure(text="Validation run finished")
        self.description_label.configure(text="Review the plan, inspect any CHECK or FAIL rows, and export a report if needed.")
        self.step_number.configure(text="SUMMARY")
        self.step_title.configure(text=f"{counts['pass']} passed - {counts['warn']} need checking - {counts['fail']} failed")
        self.instruction_label.configure(text="A CHECK is not a failure, but it should be repeated or inspected. A skipped component is not a pass.")
        self.badge.set("fail" if counts["fail"] else "warn" if counts["warn"] else "pass", text="COMPLETE")
        self._set_buttons("finished")
        self._hide_result()
        self.scope.clear("Run complete")
        self.meter.reset()
        self.refresh_plan()
        self.controller.on_session_finished()

    def _set_buttons(self, mode: str):
        active = mode == "active"
        if self._pending_advance:
            # Continue belongs to the active run, not to whichever plan row is
            # being previewed.  Keep it usable while a result is under review.
            self.capture_button.configure(
                text="Continue ->",
                state="normal" if not self._worker_active() else "disabled",
            )
            self.skip_button.configure(state="disabled")
        else:
            self.capture_button.configure(text="Capture sample", state="normal" if active and not self._capturing else "disabled")
            self.skip_button.configure(state="normal" if active and not self._capturing else "disabled")
        self.stop_button.configure(state="normal" if active else "disabled")
        self.wav_button.configure(state="normal" if self._last_capture is not None and not self._capturing else "disabled")
        self.stop_header_button.configure(state="normal" if active else "disabled")
        self.start_button.configure(state="normal" if mode in {"idle", "result", "finished"} and not self._worker_active() else "disabled")
        self.run_all_button.configure(state="disabled" if self._worker_active() else "normal")
        has_results = bool(self.controller.session.results)
        self.baseline_button.configure(state="normal" if has_results and not self._worker_active() else "disabled")
        self.readout_button.configure(state="normal" if has_results and not self._worker_active() else "disabled")
        device = self.controller.audio.connected_device
        self.connection_hint.configure(text=("Demo input" if device.is_demo else "Hardware input") if device else "No input")

    # ---------- run control ----------

    def _worker_active(self) -> bool:
        return self._capturing or bool(self._capture_thread and self._capture_thread.is_alive())

    def _begin(self, ids: list[str] | None):
        if self._worker_active():
            messagebox.showinfo("Capture in progress", "Wait for the current capture to stop before starting another run.")
            return
        if self.controller.session.active:
            messagebox.showinfo("Test in progress", "Stop or finish the current run before starting another.")
            return
        try:
            self.controller.prepare_for_tests()
        except Exception as exc:
            messagebox.showerror("Cannot start test", str(exc))
            return
        session = self.controller.session
        device = self.controller.audio.connected_device
        if device is None:
            messagebox.showwarning("No input", "Connect an audio input in the sidebar before capturing.")
            return
        live = self.controller.pages.get("live") if hasattr(self.controller, "pages") else None
        if live is not None and getattr(live, "_running", False):
            live.stop()
        self._pending_advance = False
        first = session.start(
            ids,
            clear=ids is None,
            input_id=device.id,
            input_name=device.display_name,
            input_is_demo=device.is_demo,
        )
        if first is None:
            messagebox.showinfo("No tests", "No tests match the selected component.")
            return
        self.refresh_plan()
        self._show_current()

    def run_all(self):
        self._begin(None)

    def run_selected(self):
        if not self._selected_test_id:
            selection = self.tree.selection()
            selection = [item for item in selection if item in self._test_by_item]
            if not selection:
                return
            self._selected_test_id = selection[0]
        self._begin([self._selected_test_id])

    def capture(self):
        if self._pending_advance:
            self._advance_after_result()
            return
        session = self.controller.session
        step = session.current_step
        test = session.current_test
        if step is None or test is None or self._capturing:
            return
        device = self.controller.audio.connected_device
        if device is None:
            messagebox.showwarning("No input", "Connect an audio input in the sidebar before capturing.")
            return
        self._capturing = True
        self._set_buttons("active")
        self.capture_button.configure(text="Capturing...")
        self.meter.reset()
        self.scope.clear("Listening...")
        self._queue_drain()
        action = dict(step.action)
        duration = self.controller.settings.capture_duration
        self._capture_generation += 1
        generation = self._capture_generation
        self._capture_thread = threading.Thread(
            target=self._capture_worker,
            args=(generation, duration, action),
            daemon=True,
        )
        self._capture_thread.start()
        self._poll_captures()

    def _capture_worker(self, generation: int, duration: float, action: dict):
        try:
            last = [0.0]
            last_preview = [0.0]
            takes = max(1, int(getattr(self.controller.settings, "capture_takes", 1)))
            rate = self.controller.audio.active_sample_rate or 44100
            window = max(1024, int(rate))  # ~1 s of recent audio shown live
            rolling = [np.zeros(0, dtype=np.float64)]

            def progress(fraction: float, dbfs: float, take: int = 0):
                now = time.monotonic()
                overall = (take + fraction) / takes
                if now - last[0] >= 0.06 or fraction >= 1.0:
                    last[0] = now
                    self._capture_queue.put(("progress", generation, overall, dbfs))

            def preview(chunk):
                data = np.asarray(chunk, dtype=np.float64)
                if data.size == 0:
                    return
                rolling[0] = np.concatenate((rolling[0], data))[-window:]
                now = time.monotonic()
                if now - last_preview[0] < 0.08:
                    return
                last_preview[0] = now
                buffer = rolling[0]
                step = max(1, buffer.size // 3000)
                self._capture_queue.put(("preview", generation, buffer[::step]))

            captures = []
            for take in range(takes):
                captures.append(
                    self.controller.audio.record(
                        duration,
                        action,
                        progress=lambda f, d, t=take: progress(f, d, t),
                        preview=preview,
                    )
                )
            capture = average_captures(captures, action) if takes > 1 else captures[0]
            self._capture_queue.put(("done", generation, capture))
        except Exception as exc:
            self._capture_queue.put(("error", generation, str(exc)))

    def _poll_captures(self):
        self._poll_job = None
        if not self._capturing:
            return
        try:
            while True:
                message = self._capture_queue.get_nowait()
                kind, generation = message[0], message[1]
                if generation != self._capture_generation:
                    # A stopped worker must never write into a newer session.
                    continue
                if kind == "progress":
                    self.meter.set(progress=message[2], dbfs=message[3])
                elif kind == "preview":
                    self.scope.set_samples(message[2])
                elif kind == "done":
                    self._capture_done(message[2])
                    return
                elif kind == "error":
                    self._capture_failed(message[2])
                    return
        except Empty:
            pass
        self._poll_job = self.after(60, self._poll_captures)

    def _queue_drain(self):
        while True:
            try:
                self._capture_queue.get_nowait()
            except Empty:
                return

    def stop_capture(self, wait: bool = True) -> bool:
        """Invalidate and, when requested, join the active capture worker."""
        self._capture_generation += 1
        self.controller.audio.cancel_capture()
        self._capturing = False
        if self._poll_job is not None:
            try:
                self.after_cancel(self._poll_job)
            except tk.TclError:
                pass
            self._poll_job = None
        thread = self._capture_thread
        if wait and thread and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=3.0)
        alive = bool(thread and thread.is_alive())
        if not alive:
            self._capture_thread = None
        self._queue_drain()
        return not alive

    def _capture_done(self, capture):
        self._capturing = False
        self._capture_thread = None
        self.capture_button.configure(text="Capture sample")
        self._last_capture = capture
        self.scope.set_samples(capture.samples)
        self.meter.set(progress=1.0, dbfs=capture.metrics.dbfs)
        try:
            result = self.controller.session.add_capture(capture)
        except Exception as exc:
            self._set_buttons("active")
            messagebox.showerror("Could not evaluate capture", str(exc))
            return
        if result is not None:
            self.refresh_plan()
            self._show_result(result)
            self._pending_advance = True
            self._set_buttons("active")
            self.instruction_label.configure(
                text="Review the finding above. Press Continue for the next step; your result remains available in Reports."
            )
        else:
            self._set_buttons("active")
            self._show_current()
        self.controller.refresh_dashboard()
        self.controller.refresh_reports()

    def _capture_failed(self, message: str):
        self._capturing = False
        self._capture_thread = None
        self.capture_button.configure(text="Capture sample")
        self.scope.clear("Capture failed")
        self._set_buttons("active")
        messagebox.showerror("Audio capture failed", message + "\n\nCheck the input selection and interface gain, then try again.")

    def _advance_after_result(self):
        self._pending_advance = False
        self.capture_button.configure(text="Capture sample")
        session = self.controller.session
        if session.current_test is not None:
            self._show_current()
        elif session.completed:
            self._show_finished()
        else:
            self._show_idle()

    def save_baseline(self):
        results = self.controller.session.ordered_results()
        if not results:
            messagebox.showinfo("No results", "Run at least one test before saving a baseline.")
            return
        if not messagebox.askyesno(
            "Save this run as the baseline?",
            "This stores the measured values for the current guitar profile. "
            "A later run can then be compared against it. Existing baseline values for this profile are replaced.",
        ):
            return
        try:
            self.controller.save_baseline()
        except Exception as exc:
            messagebox.showerror("Could not save baseline", str(exc))

    def build_readout(self):
        if not messagebox.askyesno(
            "Build the live readout?",
            "This learns a per-profile model from the current run so the Live monitor can estimate "
            "the pickup, VariCoil, tone, and volume. It is descriptive only; the bench verdict stays "
            "authoritative. Rebuild it whenever the guitar changes.",
        ):
            return
        try:
            self.controller.build_readout_model()
        except Exception as exc:
            messagebox.showerror("Could not build the readout model", str(exc))

    def save_wav(self):
        capture = self._last_capture
        if capture is None:
            messagebox.showinfo("No capture", "Capture a sample before exporting audio.")
            return
        device_name = self.controller.device_display_name()
        safe = "".join(character if character.isalnum() or character in "._-" else "-" for character in device_name).strip("-")
        path = filedialog.asksaveasfilename(
            title="Save the last capture as WAV",
            defaultextension=".wav",
            initialfile=f"guitarbench-{safe or 'capture'}.wav",
            filetypes=[("WAV audio", "*.wav")],
        )
        if not path:
            return
        samples = np.nan_to_num(np.asarray(capture.samples, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        pcm = (np.clip(samples, -1.0, 1.0) * 32767.0).astype(np.int16)
        try:
            with wave.open(path, "wb") as handle:
                handle.setnchannels(1)
                handle.setsampwidth(2)
                handle.setframerate(int(capture.sample_rate))
                handle.writeframes(pcm.tobytes())
        except Exception as exc:
            messagebox.showerror("Could not save WAV", str(exc))
            return
        messagebox.showinfo("Capture saved", f"Mono 16-bit WAV saved to:\n{path}")

    def skip(self):
        if self._capturing:
            return
        session = self.controller.session
        if session.current_test is None:
            return
        if not messagebox.askyesno("Skip this test?", "This component will be marked SKIPPED, not passed. You can run it again later."):
            return
        result = session.skip_current()
        self.refresh_plan()
        self.controller.refresh_dashboard()
        self.controller.refresh_reports()
        if result:
            self._show_result(result)
            self._pending_advance = True
            self._set_buttons("active")
            self.instruction_label.configure(text="This test was skipped, not passed. Press Continue when you are ready for the next step.")

    def stop_run(self):
        if self._worker_active():
            if not messagebox.askyesno("Stop run?", "Stop the run and discard the capture in progress?"):
                return
        stopped = self.stop_capture(wait=True)
        self.controller.session.stop()
        self._pending_advance = False
        self.capture_button.configure(text="Capture sample")
        self.refresh_plan()
        self._show_idle()
        self.controller.refresh_dashboard()
        if not stopped:
            messagebox.showwarning("Capture stopping", "The audio worker is still stopping. Wait a moment before starting another run or changing inputs.")

    def sync(self):
        """Called after a profile/configuration change."""
        self.stop_capture(wait=True)
        if self.controller.session.active:
            self.controller.session.stop()
        self._pending_advance = False
        self._selected_test_id = None
        self.refresh_plan()
        self._show_idle()
