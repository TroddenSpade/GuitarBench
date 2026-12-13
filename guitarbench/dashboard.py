"""Overview dashboard."""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk

from . import __version__
from . import theme
from .theme import COLORS, status_colors
from .widgets import Card, GuitarDiagram, PageHeader, ScrollFrame, StatCard, StatusBadge, WoodFrame


class DashboardPage(ttk.Frame):
    def __init__(self, master, controller):
        super().__init__(master, padding=(30, 24))
        self.controller = controller
        self.hero_title = tk.StringVar()
        PageHeader(
            self,
            "GuitarBench",
            "Component-by-component validation for the electronics in your guitar.",
            kicker="Shop floor  /  Instrument overview",
        ).pack(anchor="w", pady=(0, 16))
        scroll = ScrollFrame(self)
        scroll.pack(fill="both", expand=True)
        content = scroll.content

        hero = WoodFrame(content, height=292, pad=(28, 24))
        hero.pack(fill="x", pady=(0, 14))
        left = tk.Frame(hero.body, bg=COLORS["wood"])
        left.pack(side="left", fill="both", expand=True)
        tk.Label(
            left, text="INSTRUMENT IN SERVICE  ·  ACOUSTIC VALIDATION",
            bg=COLORS["wood"], fg=COLORS["accent"], font=(theme.FONT, 8, "bold"),
        ).pack(anchor="w")
        tk.Label(
            left, textvariable=self.hero_title, bg=COLORS["wood"], fg=COLORS["text"],
            font=(theme.DISPLAY, 25, "bold"), anchor="w", justify="left", wraplength=540,
        ).pack(anchor="w", pady=(7, 7))
        self.hero_text = tk.Label(
            left, text="", bg=COLORS["wood"], fg="#d3c1a3",
            font=(theme.FONT, 10), anchor="w", justify="left", wraplength=520,
        )
        self.hero_text.pack(anchor="w", pady=(0, 15))
        buttons = tk.Frame(left, bg=COLORS["wood"])
        buttons.pack(anchor="w")
        ttk.Button(buttons, text="Open test bench  ->", style="Accent.TButton",
                   command=lambda: self.controller.show_page("bench")).pack(side="left")
        ttk.Button(buttons, text="Edit guitar setup",
                   command=lambda: self.controller.show_page("setup")).pack(side="left", padx=(8, 0))

        right = tk.Frame(hero.body, bg=COLORS["wood"], width=342)
        right.pack(side="right", fill="y", padx=(26, 0))
        right.pack_propagate(False)
        tk.Label(
            right, text="SCHEMATIC", bg=COLORS["wood"], fg=COLORS["brass_dim"],
            font=(theme.MONO, 7, "bold"),
        ).pack(anchor="e")
        self.diagram = GuitarDiagram(right, width=330, height=172, bg=COLORS["wood"])
        self.diagram.pack(fill="both", expand=True)

        stats = ttk.Frame(content)
        stats.pack(fill="x", pady=(0, 14))
        for index in range(4):
            stats.columnconfigure(index, weight=1, uniform="stat")
        self.card_pickups = StatCard(stats, "Pickups", "0", "")
        self.card_pickups.grid(row=0, column=0, sticky="nsew", padx=(0, 5))
        self.card_controls = StatCard(stats, "Controls", "0", "")
        self.card_controls.grid(row=0, column=1, sticky="nsew", padx=5)
        self.card_tests = StatCard(stats, "Planned tests", "0", "")
        self.card_tests.grid(row=0, column=2, sticky="nsew", padx=5)
        self.card_findings = StatCard(stats, "Needs attention", "0", "")
        self.card_findings.grid(row=0, column=3, sticky="nsew", padx=(5, 0))

        grid = ttk.Frame(content)
        grid.pack(fill="both", expand=True)
        grid.columnconfigure(0, weight=3, uniform="main")
        grid.columnconfigure(1, weight=2, uniform="main")

        instrument = Card(grid)
        instrument.grid(row=0, column=0, sticky="nsew", padx=(0, 6), pady=(0, 10))
        ttk.Label(instrument, text="INSTRUMENT ON THE BENCH", style="PanelEyebrow.TLabel").grid(
            row=0, column=0, sticky="w"
        )
        self.profile_name = ttk.Label(instrument, text="", style="PanelMuted.TLabel", font=(theme.MONO, 8))
        self.profile_name.grid(row=0, column=1, sticky="e")
        ttk.Label(instrument, text="Current instrument", style="PanelTitle.TLabel", font=(theme.DISPLAY, 17, "bold")).grid(
            row=1, column=0, columnspan=2, sticky="w", pady=(4, 10)
        )
        self.pickup_list = ttk.Frame(instrument, style="Panel.TFrame")
        self.pickup_list.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(0, 9))
        self.feature_list = ttk.Frame(instrument, style="Panel.TFrame")
        self.feature_list.grid(row=3, column=0, columnspan=2, sticky="ew")
        ttk.Separator(instrument, orient="horizontal").grid(row=4, column=0, columnspan=2, sticky="ew", pady=12)
        self.selector_label = ttk.Label(instrument, text="", style="PanelMuted.TLabel", wraplength=520, justify="left")
        self.selector_label.grid(row=5, column=0, columnspan=2, sticky="w")
        ttk.Separator(instrument, orient="horizontal").grid(row=6, column=0, columnspan=2, sticky="ew", pady=11)
        self.instrument_note = ttk.Label(instrument, text="", style="PanelMuted.TLabel", wraplength=520, justify="left")
        self.instrument_note.grid(row=7, column=0, columnspan=2, sticky="w")

        readiness = Card(grid)
        readiness.grid(row=0, column=1, sticky="nsew", padx=(6, 0), pady=(0, 10))
        ttk.Label(readiness, text="SIGNAL PATH", style="PanelEyebrow.TLabel").pack(anchor="w")
        ttk.Label(readiness, text="Signal readiness", style="PanelTitle.TLabel", font=(theme.DISPLAY, 15, "bold")).pack(
            anchor="w", pady=(3, 0)
        )
        self.input_name = ttk.Label(readiness, text="", style="Panel.TLabel", font=(theme.FONT, 10, "bold"), wraplength=340)
        self.input_name.pack(anchor="w", pady=(8, 3))
        self.input_detail = ttk.Label(readiness, text="", style="PanelMuted.TLabel", wraplength=340)
        self.input_detail.pack(anchor="w")
        self.input_badge = StatusBadge(readiness)
        self.input_badge.pack(anchor="w", pady=(10, 10))
        ttk.Button(readiness, text="Rescan inputs", command=self.controller.refresh_devices).pack(anchor="w")
        ttk.Separator(readiness, orient="horizontal").pack(fill="x", pady=12)
        self.check_readiness = ttk.Label(readiness, text="", style="PanelMuted.TLabel", wraplength=340, justify="left")
        self.check_readiness.pack(anchor="w")

        recent = Card(grid)
        recent.grid(row=1, column=0, sticky="nsew", padx=(0, 6), pady=(0, 10))
        top = ttk.Frame(recent, style="Panel.TFrame")
        top.pack(fill="x")
        ttk.Label(top, text="LATEST FINDINGS", style="PanelEyebrow.TLabel").pack(side="left", pady=(4, 0))
        ttk.Button(top, text="All reports  ->", style="PanelLink.TButton",
                   command=lambda: self.controller.show_page("reports")).pack(side="right")
        self.findings_frame = ttk.Frame(recent, style="Panel.TFrame")
        self.findings_frame.pack(fill="x", pady=(10, 0))

        workflow = Card(grid)
        workflow.grid(row=1, column=1, sticky="nsew", padx=(6, 0), pady=(0, 10))
        ttk.Label(workflow, text="THE BENCH ROUTINE", style="PanelEyebrow.TLabel").pack(anchor="w")
        ttk.Label(workflow, text="How a run works", style="PanelTitle.TLabel", font=(theme.DISPLAY, 15, "bold")).pack(
            anchor="w", pady=(3, 4)
        )
        for number, title, body in (
            ("01", "Set the controls", "Follow the exact setting shown for each step."),
            ("02", "Play & capture", "Use a consistent chord and pick attack."),
            ("03", "Read the finding", "Pass, check, or fail with measured evidence."),
        ):
            row = ttk.Frame(workflow, style="Panel.TFrame")
            row.pack(fill="x", pady=6)
            tk.Label(row, text=number, bg=COLORS["panel"], fg=COLORS["accent"],
                     font=(theme.DISPLAY, 14, "bold"), width=3, anchor="nw").pack(side="left", anchor="n")
            text = ttk.Frame(row, style="Panel.TFrame")
            text.pack(side="left", fill="x", expand=True)
            ttk.Label(text, text=title, style="Panel.TLabel", font=(theme.FONT, 10, "bold")).pack(anchor="w")
            ttk.Label(text, text=body, style="PanelMuted.TLabel", wraplength=310).pack(anchor="w")

        footer = ttk.Label(
            content,
            text=f"GuitarBench v{__version__}  ·  Acoustic validation, not a component identifier or electrical safety tester.",
            style="Muted.TLabel",
        )
        footer.pack(anchor="w", pady=(6, 20))

    def refresh(self):
        config = self.controller.current_config
        session = self.controller.session
        self.diagram.set_pickups([pickup.kind for pickup in config.pickups], config.body_style)
        display_name = config.name if len(config.name) <= 38 else config.name[:37].rstrip() + "..."
        self.hero_title.set(f"Validate “{display_name}” one control at a time.")
        counts = session.status_counts()
        done = counts["pass"] + counts["warn"] + counts["fail"] + counts["skipped"]
        attention = counts["warn"] + counts["fail"]
        if done:
            self.hero_text.configure(
                text=f"{done} of {len(session.plan)} planned tests have results. "
                f"{counts['pass']} passed, {counts['warn']} need a check, and {counts['fail']} failed."
            )
        else:
            self.hero_text.configure(
                text="Your current profile is ready. Connect a Hi-Z instrument input or use the Demo Guitar to rehearse the full workflow."
            )
        self.card_pickups.set(str(len(config.pickups)), f"{len(set(p.kind for p in config.pickups))} pickup type(s)")
        self.card_controls.set(str(len(config.enabled_features())), "Master, pickup, split & switches")
        self.card_tests.set(str(len(session.plan)), f"{done} completed")
        self.card_findings.set(str(attention), f"{counts['fail']} failed  ·  {counts['warn']} check")
        pickup_word = "pickup" if len(config.pickups) == 1 else "pickups"
        self.profile_name.configure(text=f"{len(config.pickups)} {pickup_word}  ·  {config.selector_positions}-WAY")

        for child in self.pickup_list.winfo_children():
            child.destroy()
        for index, pickup in enumerate(config.pickups):
            row = ttk.Frame(self.pickup_list, style="Panel.TFrame")
            row.pack(fill="x", pady=(0, 6))
            tk.Label(row, text=f"{index + 1:02}", bg=COLORS["panel"], fg=COLORS["faint"],
                     font=(theme.MONO, 8), width=3, anchor="w").pack(side="left")
            tk.Label(row, text=pickup.label, bg=COLORS["panel"], fg=COLORS["muted"],
                     font=(theme.FONT, 9), width=15, anchor="w").pack(side="left")
            tk.Label(row, text=pickup.kind_label, bg=COLORS["panel"], fg=COLORS["text"],
                     font=(theme.FONT, 10, "bold")).pack(side="left")
            if pickup.splittable:
                tk.Label(row, text="SPLITTABLE", bg=COLORS["blue_bg"], fg=COLORS["blue"],
                         font=(theme.FONT, 7, "bold"), padx=6, pady=2).pack(side="right")
        for child in self.feature_list.winfo_children():
            child.destroy()
        features = config.enabled_features()
        if features:
            for feature in features:
                tk.Label(self.feature_list, text=feature, bg=COLORS["panel_alt"], fg=COLORS["muted"],
                         font=(theme.FONT, 8), padx=7, pady=3,
                         highlightthickness=1, highlightbackground=COLORS["border"]).pack(
                    side="left", padx=(0, 5), pady=2
                )
        else:
            ttk.Label(self.feature_list, text="No volume, tone, or switching controls enabled.",
                      style="PanelMuted.TLabel").pack(anchor="w")
        selector = "  ·  ".join(f"{index + 1}: {item.label}" for index, item in enumerate(config.selector_map))
        self.selector_label.configure(text=f"Selector map  ·  {selector}" if selector else "No selector configured.")
        note = config.notes.strip()
        self.instrument_note.configure(
            text=f"Bench note  ·  {note}" if note else
            "Bench note  ·  Keep a consistent pick attack between throws. Level jumps between selector positions are where wiring faults show up."
        )

        device = self.controller.audio.connected_device
        if device:
            self.input_name.configure(text=device.name)
            mode = "Virtual/demo input - all measurements are simulated" if device.is_demo else f"{device.host_api} - {device.details}"
            self.input_detail.configure(text=mode)
            self.input_badge.set("warn" if device.is_demo else "pass", text="DEMO MODE" if device.is_demo else "CONNECTED")
            self.check_readiness.configure(
                text=("Profile is ready. The demo input exercises every validator with synthetic signals.\n\n"
                      "Choose a real Hi-Z interface input in the sidebar to validate physical electronics.")
                if device.is_demo else
                ("Profile is ready. Gain should peak around -18 to -6 dBFS.\n\nTurn off amp sims, noise gates, and AGC before testing.")
            )
        else:
            self.input_name.configure(text="No input selected")
            self.input_detail.configure(text="Choose an audio input in the sidebar, or use the Demo Guitar.")
            self.input_badge.set("fail", text="NOT CONNECTED")
            self.check_readiness.configure(text="Connect an input before running a bench test.")

        for child in self.findings_frame.winfo_children():
            child.destroy()
        results = [result for result in session.ordered_results() if result.status in {"fail", "warn"}]
        if not results:
            empty = ttk.Frame(self.findings_frame, style="Panel.TFrame")
            empty.pack(fill="x", pady=(7, 2))
            tk.Label(empty, text="●", bg=COLORS["panel"], fg=COLORS["brass_dim"],
                     font=(theme.FONT, 12)).pack(side="left", padx=(0, 10))
            ttk.Label(
                empty,
                text="No failures or checks recorded yet. Results appear here after a bench run.",
                style="PanelMuted.TLabel", wraplength=560, justify="left",
            ).pack(side="left", anchor="w")
        else:
            for result in results[:3]:
                fg, _bg = status_colors(result.status)
                row = ttk.Frame(self.findings_frame, style="Panel.TFrame")
                row.pack(fill="x", pady=4)
                tk.Label(row, text=result.title, bg=COLORS["panel"], fg=COLORS["text"],
                         font=(theme.FONT, 9, "bold")).pack(side="left")
                tk.Label(row, text=STATUS_DISPLAY.get(result.status, result.status), bg=COLORS["panel"], fg=fg,
                         font=(theme.FONT, 8, "bold")).pack(side="right")
                ttk.Label(row, text=result.summary, style="PanelMuted.TLabel", wraplength=620).pack(
                    anchor="w", pady=(1, 0)
                )


STATUS_DISPLAY = {"warn": "CHECK", "fail": "FAIL", "pass": "PASS"}
