"""In-app connection and validation guide."""

from __future__ import annotations

import re
import tkinter as tk
from tkinter import ttk

from . import theme
from .theme import COLORS
from .widgets import PageHeader, ScrollFrame


SECTIONS = [
    (
        "1  Connect the instrument",
        "Use a 1/4-inch instrument cable between the guitar and a Hi-Z instrument input on a USB audio interface. "
        "An interface, USB guitar cable, or compatible digital guitar input is required: a passive guitar does not "
        "appear as a USB device on its own. Select that input in the sidebar, choose one mono channel, and avoid "
        "microphone inputs or speaker outputs.\n\n"
        "Set the interface gain so a firm strum peaks around -18 to -6 dBFS. Turn off amp simulators, effects, "
        "noise gates, automatic gain control, and exclusive audio-device modes while testing. Direct monitoring "
        "can remain on, but keep speakers at a safe level to prevent feedback.",
    ),
    (
        "2  Describe your guitar",
        "Choose the number and type of pickups, then enable only the controls actually fitted. Edit each selector "
        "position so its expected active pickups match your wiring. The standard 2-pickup 3-way and 3-pickup 5-way "
        "maps are filled in automatically; custom and modified guitars can be mapped manually.\n\n"
        "DC resistance is optional. It is stored as reference information only; an audio interface cannot measure "
        "the DC resistance of a pickup. Save the profile before running a bench session.",
    ),
    (
        "3  Run the guided tests",
        "Connect the input, open Test bench, and choose Run all or select one test. For every step, set the control "
        "exactly as instructed and play a similar open chord with a consistent pick attack. Press Capture sample "
        "after making the change. Do not change other controls during a paired test.\n\n"
        "The app records dry input audio and compares output level, background noise, clipping, spectral balance, "
        "and relative response between settings. Pickup reference captures are also used to check selector routing. "
        "Stop remains available during capture; closing the app disconnects the input.",
    ),
    (
        "4  Interpret the result",
        "PASS means the measured response met the test criteria. CHECK means there was a response or some uncertainty "
        "that needs a repeat measurement or manual inspection. FAIL means the expected response was absent or well "
        "outside the acceptance range. SKIPPED is not a pass.\n\n"
        "For a failed control, repeat its individual test with fresh strings and consistent strums. Check interface "
        "gain and cable connections before opening the instrument. Export an HTML report for a readable summary or "
        "JSON/CSV for further analysis.",
    ),
    (
        "What acoustic validation can and cannot prove",
        "Audio tests can establish that a pickup produces signal, a volume control attenuates, a tone control changes "
        "high-frequency content, and switching changes the routing or response. They cannot reliably identify a pickup "
        "manufacturer, confirm its exact model or DC resistance, measure potentiometer ohms, or distinguish every wiring "
        "fault from differences in playing. Those measurements require a multimeter or a dedicated resistance/test fixture.\n\n"
        "Selector verification is strongest after all individual pickup tests pass. Some coil taps, VariCoil circuits, "
        "active electronics, and out-of-phase combinations respond differently by design, so borderline results are "
        "reported as CHECK rather than declared faulty.",
    ),
    (
        "Safety",
        "This application is for low-voltage guitar electronics only. Never connect it to amplifier speaker outputs, "
        "mains voltage, tube-amplifier circuitry, or unknown high-voltage equipment. Disconnect the instrument cable "
        "before inspecting solder joints. If an active pickup uses a battery, follow the manufacturer's service guidance.",
    ),
]


class GuidePage(ttk.Frame):
    def __init__(self, master):
        super().__init__(master, padding=(30, 24))
        PageHeader(
            self,
            "Workbench guide",
            "A reliable signal path and consistent playing produce the most useful results.",
            kicker="Reference  /  Bench practice",
        ).pack(anchor="w", pady=(0, 18))
        scroll = ScrollFrame(self)
        scroll.pack(fill="both", expand=True)
        for index, (title, body) in enumerate(SECTIONS, start=1):
            clean_title = re.sub(r"^\d+\s+", "", title)
            card = tk.Frame(
                scroll.content, bg=COLORS["panel"], highlightthickness=1,
                highlightbackground=COLORS["border"], padx=20, pady=18,
            )
            card.pack(fill="x", pady=(0, 12))
            tk.Label(
                card, text=f"{index:02}", bg=COLORS["panel"], fg=COLORS["accent"],
                font=(theme.DISPLAY, 20, "bold"), width=3, anchor="nw",
            ).pack(side="left", anchor="n", padx=(0, 14))
            text = ttk.Frame(card, style="Panel.TFrame")
            text.pack(side="left", fill="x", expand=True)
            ttk.Label(text, text=clean_title, style="PanelTitle.TLabel",
                      font=(theme.DISPLAY, 16, "bold")).pack(anchor="w")
            ttk.Label(text, text=body, style="PanelMuted.TLabel", wraplength=850, justify="left").pack(
                anchor="w", pady=(8, 0)
            )
        note = tk.Label(
            scroll.content,
            text="Tip: use the Demo Guitar input to rehearse the complete workflow before connecting hardware.",
            bg=COLORS["blue_bg"], fg=COLORS["blue"], font=(theme.FONT, 10),
            padx=16, pady=13, anchor="w", justify="left",
            highlightthickness=1, highlightbackground=COLORS["blue"],
        )
        note.pack(fill="x", pady=(2, 12))
