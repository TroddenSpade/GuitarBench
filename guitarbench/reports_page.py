"""Validation results and report export view."""

from __future__ import annotations

import math
import re
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from .reporting import save_report
from . import theme
from .theme import COLORS
from .validators import STATUS_LABELS, TestResult
from .widgets import PageHeader, StatCard, StatusBadge


class ReportsPage(ttk.Frame):
    def __init__(self, master, controller):
        super().__init__(master, padding=(28, 24))
        self.controller = controller
        self._results: dict[str, TestResult] = {}
        self._baseline: dict | None = None
        header = ttk.Frame(self)
        header.pack(fill="x", pady=(0, 16))
        header.columnconfigure(0, weight=1)
        PageHeader(
            header,
            "Reports",
            "Review measured findings and export a record of the bench session.",
            kicker="Reports  /  Service record",
        ).grid(row=0, column=0, sticky="w")
        actions = ttk.Frame(header)
        actions.grid(row=0, column=1, sticky="e")
        ttk.Button(actions, text="Export HTML...", style="Accent.TButton", command=lambda: self.export("html")).pack(side="left")
        ttk.Button(actions, text="JSON", command=lambda: self.export("json")).pack(side="left", padx=(6, 0))
        ttk.Button(actions, text="CSV", command=lambda: self.export("csv")).pack(side="left", padx=(6, 0))

        stats = ttk.Frame(self)
        stats.pack(fill="x", pady=(0, 12))
        for index in range(4):
            stats.columnconfigure(index, weight=1, uniform="stat")
        self.stat_pass = StatCard(stats, "Passed", "0", "Components responded as expected")
        self.stat_pass.grid(row=0, column=0, sticky="nsew", padx=(0, 6))
        self.stat_warn = StatCard(stats, "Needs check", "0", "Repeat or inspect")
        self.stat_warn.grid(row=0, column=1, sticky="nsew", padx=6)
        self.stat_fail = StatCard(stats, "Failed", "0", "No expected response")
        self.stat_fail.grid(row=0, column=2, sticky="nsew", padx=6)
        self.stat_skip = StatCard(stats, "Skipped", "0", "Not tested, not passed")
        self.stat_skip.grid(row=0, column=3, sticky="nsew", padx=(6, 0))

        self.note = ttk.Label(self, text="Reports contain setup information and measurements - not audio recordings.", style="Muted.TLabel")
        self.note.pack(side="bottom", anchor="w", pady=(10, 0))
        body = ttk.Frame(self)
        body.pack(fill="both", expand=True)
        body.columnconfigure(1, weight=1)
        body.rowconfigure(0, weight=1)
        table_card = tk.Frame(body, bg=COLORS["panel"], highlightthickness=1,
                              highlightbackground=COLORS["border"], padx=13, pady=13, width=430)
        table_card.grid(row=0, column=0, sticky="nsew", padx=(0, 12))
        table_card.grid_propagate(False)
        table_card.rowconfigure(1, weight=1)
        table_card.columnconfigure(0, weight=1)
        top = ttk.Frame(table_card, style="Panel.TFrame")
        top.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 8))
        ttk.Label(top, text="RECORDED TESTS", style="PanelMuted.TLabel", font=(theme.FONT, 8, "bold")).pack(side="left")
        ttk.Button(top, text="Clear", style="Danger.TButton", command=self.clear).pack(side="right")
        self.tree = ttk.Treeview(table_card, columns=("category", "status"), show="headings", selectmode="browse")
        self.tree.heading("category", text="Component")
        self.tree.heading("status", text="Result")
        self.tree.column("category", width=270)
        self.tree.column("status", width=95, anchor="center")
        self.tree.grid(row=1, column=0, sticky="nsew")
        scroll = ttk.Scrollbar(table_card, orient="vertical", command=self.tree.yview)
        scroll.grid(row=1, column=1, sticky="ns")
        self.tree.configure(yscrollcommand=scroll.set)
        self.tree.tag_configure("pass", foreground=COLORS["green"])
        self.tree.tag_configure("warn", foreground=COLORS["yellow"])
        self.tree.tag_configure("fail", foreground=COLORS["red"])
        self.tree.tag_configure("skipped", foreground=COLORS["muted"])
        self.tree.bind("<<TreeviewSelect>>", self._select)

        detail_card = tk.Frame(body, bg=COLORS["panel"], highlightthickness=1,
                               highlightbackground=COLORS["border"], padx=20, pady=18)
        detail_card.grid(row=0, column=1, sticky="nsew")
        detail_card.columnconfigure(0, weight=1)
        detail_card.rowconfigure(4, weight=1)
        detail_top = ttk.Frame(detail_card, style="Panel.TFrame")
        detail_top.grid(row=0, column=0, sticky="ew")
        detail_top.columnconfigure(0, weight=1)
        self.detail_category = ttk.Label(detail_top, text="NO TEST SELECTED", style="PanelMuted.TLabel", font=(theme.FONT, 8, "bold"))
        self.detail_category.grid(row=0, column=0, sticky="w")
        self.badge = StatusBadge(detail_top, status="not_tested")
        self.badge.grid(row=0, column=1, sticky="e")
        self.detail_title = ttk.Label(detail_card, text="Run the test bench to collect findings.", style="PanelTitle.TLabel", font=(theme.FONT, 18, "bold"), wraplength=400)
        self.detail_title.grid(row=1, column=0, sticky="w", pady=(7, 5))
        self.summary = ttk.Label(detail_card, text="", style="Panel.TLabel", wraplength=410, justify="left")
        self.summary.grid(row=2, column=0, sticky="w", pady=(0, 10))
        ttk.Label(detail_card, text="MEASUREMENTS  /  NOTES", style="PanelEyebrow.TLabel").grid(
            row=3, column=0, sticky="w", pady=(0, 6)
        )
        text_wrap = ttk.Frame(detail_card, style="Panel.TFrame")
        text_wrap.grid(row=4, column=0, sticky="nsew")
        text_wrap.columnconfigure(0, weight=1)
        text_wrap.rowconfigure(0, weight=1)
        self.detail = tk.Text(
            text_wrap,
            bg=COLORS["paper"],
            fg=COLORS["ink"],
            insertbackground=COLORS["ink"],
            relief="flat",
            padx=15,
            pady=13,
            wrap="word",
            font=(theme.MONO, 9),
            highlightthickness=1,
            highlightbackground=COLORS["paper_line"],
            state="disabled",
        )
        self.detail.grid(row=0, column=0, sticky="nsew")
        detail_scroll = ttk.Scrollbar(text_wrap, orient="vertical", command=self.detail.yview)
        detail_scroll.grid(row=0, column=1, sticky="ns")
        self.detail.configure(yscrollcommand=detail_scroll.set)
        self.refresh()

    def refresh(self):
        session = self.controller.session
        results = session.ordered_results()
        self._results = {result.id: result for result in results}
        try:
            self._baseline = self.controller.current_baseline()
        except Exception:
            self._baseline = None
        selected = self.tree.selection()
        selected_id = selected[0] if selected else None
        self.tree.delete(*self.tree.get_children())
        for result in results:
            self.tree.insert("", "end", iid=result.id, values=(result.title, STATUS_LABELS.get(result.status, result.status)), tags=(result.status,))
        counts = session.status_counts()
        self.stat_pass.set(str(counts["pass"]))
        self.stat_warn.set(str(counts["warn"]))
        self.stat_fail.set(str(counts["fail"]))
        self.stat_skip.set(str(counts["skipped"]))
        if selected_id in self._results:
            self.tree.selection_set(selected_id)
            self.tree.see(selected_id)
        elif results:
            self.tree.selection_set(results[0].id)
            self._select()
        else:
            self._clear_detail()

    def _select(self, _event=None):
        selection = self.tree.selection()
        if not selection or selection[0] not in self._results:
            return
        result = self._results[selection[0]]
        self.detail_category.configure(text=f"{result.category.upper()}  -  {result.timestamp.replace('T', ' ')[:19]} UTC")
        self.detail_title.configure(text=result.title)
        self.summary.configure(text=result.summary)
        self.badge.set(result.status)
        self.detail.configure(state="normal")
        self.detail.delete("1.0", "end")
        self.detail.insert("1.0", result.details or "No additional measurements are available.")
        baseline_lines = self._baseline_lines(result)
        if baseline_lines:
            self.detail.insert("end", baseline_lines)
        self.detail.configure(state="disabled")

    @staticmethod
    def _flatten_numeric(prefix: str, value, output: dict[str, float]):
        if isinstance(value, dict):
            for key, item in value.items():
                name = f"{prefix}.{key}" if prefix else str(key)
                ReportsPage._flatten_numeric(name, item, output)
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            try:
                number = float(value)
            except (TypeError, ValueError):
                return
            if math.isfinite(number):
                output[prefix] = number

    def _baseline_lines(self, result: TestResult) -> str:
        if not isinstance(self._baseline, dict):
            return ""
        records = self._baseline.get("results", [])
        old = next((record for record in records if isinstance(record, dict) and record.get("id") == result.id), None)
        if old is None:
            return ""
        old_values: dict[str, float] = {}
        new_values: dict[str, float] = {}
        self._flatten_numeric("", old.get("metrics", {}), old_values)
        self._flatten_numeric("", result.metrics, new_values)
        changes: list[str] = []
        for key in sorted(new_values):
            if key not in old_values:
                continue
            if any(token in key for token in ("band_levels", "clipped", "reference", "curve", "warnings")):
                continue
            before, after = old_values[key], new_values[key]
            delta = after - before
            if "hz" in key:
                threshold = 25.0
            elif "ratio" in key:
                threshold = 0.02
            elif "db" in key:
                threshold = 1.0
            else:
                threshold = 0.05
            if abs(delta) >= threshold:
                changes.append(f"{key}: {before:.2f} -> {after:.2f} ({delta:+.2f})")
            if len(changes) >= 12:
                break
        if not changes:
            return "\n\nBASELINE COMPARISON\nNo value changed beyond the reporting tolerance."
        created = str(self._baseline.get("created_at", "")).replace("T", " ")[:19]
        return (
            f"\n\nBASELINE COMPARISON  ({created} UTC)\n"
            + "\n".join(changes)
            + "\nThese are measurement deltas, not proof of a fault. Small changes can come from "
            "pick attack, pickup height, or input gain."
        )

    def _clear_detail(self):
        self.detail_category.configure(text="NO TEST SELECTED")
        self.detail_title.configure(text="Run the test bench to collect findings.")
        self.summary.configure(text="")
        self.badge.set("not_tested")
        self.detail.configure(state="normal")
        self.detail.delete("1.0", "end")
        self.detail.configure(state="disabled")

    def export(self, extension: str):
        session = self.controller.session
        results = session.ordered_results()
        if not results:
            messagebox.showinfo("Nothing to export", "Run at least one test before exporting a report.")
            return
        config = self.controller.current_config
        safe_name = re.sub(r"[^A-Za-z0-9._-]+", "-", config.name).strip("-") or "guitar"
        path = filedialog.asksaveasfilename(
            title="Export validation report",
            defaultextension=f".{extension}",
            initialfile=f"{safe_name}-report.{extension}",
            filetypes=[(f"{extension.upper()} report", f"*.{extension}")],
        )
        if not path:
            return
        try:
            written = save_report(
                path,
                config,
                results,
                self.controller.device_display_name(),
                baseline=self._baseline,
            )
        except Exception as exc:
            messagebox.showerror("Could not export report", str(exc))
            return
        messagebox.showinfo("Report exported", f"Validation report saved to:\n{written}")
        self.note.configure(text=f"Last export: {written}")

    def clear(self):
        if self.controller.session.active:
            messagebox.showinfo("Test in progress", "Stop or finish the current run before clearing its results.")
            return
        if not self.controller.session.results:
            return
        if not messagebox.askyesno("Clear results", "Clear all recorded validation results? Exported reports are not affected."):
            return
        self.controller.session.results.clear()
        self.controller.session.references.clear()
        self.controller.refresh_dashboard()
        self.controller.refresh_bench()
        self.refresh()
