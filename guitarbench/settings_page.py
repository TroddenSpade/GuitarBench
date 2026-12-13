"""Audio capture and local-data preferences."""

from __future__ import annotations

import math
import tkinter as tk
from tkinter import messagebox, ttk

from .widgets import Card, PageHeader, ScrollFrame


class SettingsPage(ttk.Frame):
    def __init__(self, master, controller):
        super().__init__(master, padding=(28, 24))
        self.controller = controller
        PageHeader(
            self,
            "Settings",
            "Input defaults, capture timing, and local application data.",
            kicker="Settings  /  Bench configuration",
        ).pack(anchor="w", pady=(0, 20))

        scroll = ScrollFrame(self)
        scroll.pack(fill="both", expand=True)
        container = scroll.content

        audio = Card(container)
        audio.pack(fill="x", pady=(0, 12))
        ttk.Label(audio, text="Audio capture", style="PanelTitle.TLabel").grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 14))
        ttk.Label(audio, text="Sample rate", style="Panel.TLabel").grid(row=1, column=0, sticky="w", pady=7)
        self.rate_var = tk.StringVar()
        self.rate = ttk.Combobox(audio, textvariable=self.rate_var, state="readonly", values=("44100 Hz", "48000 Hz", "96000 Hz", "22050 Hz"), width=22)
        self.rate.grid(row=1, column=1, sticky="w", padx=(24, 0), pady=7)
        ttk.Label(audio, text="Capture length", style="Panel.TLabel").grid(row=2, column=0, sticky="w", pady=7)
        self.duration_var = tk.StringVar()
        self.duration = ttk.Spinbox(audio, from_=0.6, to=4.0, increment=0.2, textvariable=self.duration_var, width=23)
        self.duration.grid(row=2, column=1, sticky="w", padx=(24, 0), pady=7)
        ttk.Label(audio, text="seconds per step - 1.2-1.8 seconds works well for most tests", style="PanelMuted.TLabel").grid(row=3, column=0, columnspan=2, sticky="w", pady=(0, 12))
        ttk.Button(audio, text="Apply audio settings", style="Accent.TButton", command=self.apply).grid(row=4, column=0, columnspan=2, sticky="w", pady=(4, 0))

        storage = Card(container)
        storage.pack(fill="x", pady=(0, 12))
        ttk.Label(storage, text="Local data", style="PanelTitle.TLabel").pack(anchor="w")
        ttk.Label(storage, text="Profiles and preferences are stored on this computer. Audio is analyzed in memory and is not saved by the application.", style="PanelMuted.TLabel", wraplength=720).pack(anchor="w", pady=(6, 10))
        self.path_label = ttk.Label(storage, text="", style="Mono.TLabel", wraplength=750)
        self.path_label.pack(anchor="w", pady=(0, 10))
        ttk.Button(storage, text="Open data folder", command=self.controller.open_data_folder).pack(anchor="w")

        hardware = Card(container)
        hardware.pack(fill="x")
        ttk.Label(hardware, text="Hardware support", style="PanelTitle.TLabel").pack(anchor="w")
        self.hardware_label = ttk.Label(hardware, text="", style="PanelMuted.TLabel", wraplength=760, justify="left")
        self.hardware_label.pack(anchor="w", pady=(7, 10))
        ttk.Button(hardware, text="Rescan input devices", command=self.controller.refresh_devices).pack(anchor="w")

    def refresh(self):
        settings = self.controller.settings
        self.rate_var.set(f"{settings.sample_rate} Hz")
        self.duration_var.set(f"{settings.capture_duration:.1f}")
        self.path_label.configure(text=str(self.controller.settings_store.directory))
        errors = getattr(self.controller.audio, "last_errors", [])
        if errors:
            text = "The demo input is available. Hardware discovery reported:\n" + "\n".join(f"- {error}" for error in errors)
            text += "\n\nInstall sounddevice and its PortAudio system dependency, then rescan."
        else:
            text = "Hardware discovery is ready. Available mono input devices appear in the sidebar selector. The Demo Guitar remains available for offline evaluation."
        self.hardware_label.configure(text=text)

    def apply(self):
        try:
            rate = int(self.rate_var.get().split()[0])
            duration = float(self.duration_var.get())
        except ValueError:
            messagebox.showwarning("Invalid capture length", "Enter a capture length from 0.6 to 4.0 seconds.")
            return
        if rate not in {22050, 44100, 48000, 96000} or not math.isfinite(duration) or not 0.6 <= duration <= 4.0:
            messagebox.showwarning("Invalid audio settings", "Choose a supported sample rate and a capture length from 0.6 to 4.0 seconds.")
            return
        self.controller.apply_settings(rate, duration)
