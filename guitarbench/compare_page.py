"""In-app multi-recording audio comparison workspace.

The page lives inside the existing GuitarBench desktop shell.  Core analysis
lives in ``guitarbench.compare`` so it can be tested without Tk and reused by
other front ends.
"""

from __future__ import annotations

import base64
from io import BytesIO
import math
import os
from pathlib import Path
from queue import Empty, Queue
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import uuid
import webbrowser

import numpy as np
from PIL import Image

from . import theme
from .compare.comparison import compare_all_pairs
from .compare.features import extract_features
from .compare.listening_tests import ListeningSession, PlaybackEngine, PlaybackError, summarize_saved_trials
from .compare.loader import SUPPORTED_EXTENSIONS, AudioLoadError, load_audio, store_original
from .compare.models import MAX_RECORDINGS, MIN_RECORDINGS, PreprocessSettings, ProjectState, ProjectStore, RecordingMeta
from .compare.perceptual_analysis import attach_pair_context, interpret_pair
from .compare.preprocessing import prepare_audio
from .compare.reporting import generate_html, generate_pdf
from .storage import data_directory
from .theme import COLORS, status_colors
from .widgets import PageHeader, ScrollFrame

PALETTE = ("#d9a64d", "#65b3d9", "#c77d5a", "#8fbf74", "#c58ac9", "#e0d06f", "#7ac7be", "#d68897", "#9ca7df", "#d2a17d")

DETAIL_CHARTS = (
    ("Waveform overlay", "wave"),
    ("Overlaid spectra (shape view, relative dB)", "spectra"),
    ("Average PSD (dBFS power)", "psd"),
    ("Spectrogram (A top / B bottom)", "spectrogram"),
    ("Guitar band energy (loudness matched)", "bands"),
    ("Harmonic amplitudes (relative dB)", "harmonics"),
    ("RMS over time", "rms"),
    ("Spectral centroid over time", "centroid"),
    ("Short-time RMS envelope", "env"),
    ("Attack / decay note envelope", "attackdecay"),
    ("Noise-floor spectrum", "noise"),
    ("Similarity matrix (distance, lower = closer)", "matrix"),
    ("Pairwise metric heatmap", "heatmap"),
)
DETAIL_TIMED = {"wave", "rms", "env", "attackdecay", "centroid", "spectrogram"}
DETAIL_FREQ = {"spectra", "psd", "noise"}
DETAIL_FIXED = {"bands", "harmonics", "matrix", "heatmap"}


class _StepButton(tk.Frame):
    """One clickable step in the comparison workflow rail."""

    def __init__(self, master, number: int, title: str, command):
        super().__init__(
            master, bg=COLORS["panel"], highlightthickness=1,
            highlightbackground=COLORS["border_soft"], padx=12, pady=8, cursor="hand2",
        )
        self.command = command
        self._active = False
        top = tk.Frame(self, bg=COLORS["panel"], height=2)
        top.pack(fill="x", pady=(0, 7))
        row = tk.Frame(self, bg=COLORS["panel"])
        row.pack(fill="x")
        self.number = tk.Label(
            row, text=str(number), bg=COLORS["panel_alt"], fg=COLORS["muted"],
            font=(theme.FONT, 8, "bold"), width=2, pady=1,
        )
        self.number.pack(side="left")
        self.title = tk.Label(
            row, text=title, bg=COLORS["panel"], fg=COLORS["text"],
            font=(theme.FONT, 10, "bold"), anchor="w",
        )
        self.title.pack(side="left", padx=(8, 0))
        self.status = tk.Label(
            self, text="", bg=COLORS["panel"], fg=COLORS["faint"],
            font=(theme.FONT, 8), anchor="w",
        )
        self.status.pack(fill="x", padx=(30, 0), pady=(1, 0))
        self._widgets = [self, top, row, self.number, self.title, self.status]
        for widget in self._widgets:
            widget.bind("<Button-1>", self._click)
            widget.bind("<Enter>", self._enter)
            widget.bind("<Leave>", self._leave)

    def _click(self, _event=None) -> None:
        self.command()

    def _enter(self, _event=None) -> None:
        if not self._active:
            self._paint(COLORS["panel_hover"])

    def _leave(self, _event=None) -> None:
        if not self._active:
            self._paint(COLORS["panel"])

    def _paint(self, bg: str) -> None:
        for widget in self._widgets:
            try:
                widget.configure(bg=bg)
            except tk.TclError:
                pass

    def set_active(self, active: bool) -> None:
        self._active = active
        bg = COLORS["panel_alt"] if active else COLORS["panel"]
        self._paint(bg)
        self.configure(highlightbackground=COLORS["accent"] if active else COLORS["border_soft"])
        self._widgets[1].configure(bg=COLORS["accent"] if active else bg)
        self.number.configure(
            bg=COLORS["accent"] if active else COLORS["panel"],
            fg=COLORS["accent_text"] if active else COLORS["muted"],
        )
        self.title.configure(fg=COLORS["text"] if active else COLORS["muted"])
        self.status.configure(fg=COLORS["accent"] if active else COLORS["faint"])

    def set_status(self, text: str) -> None:
        self.status.configure(text=text)


class _RecordingRow(tk.Frame):
    """A friendly, selectable row for one uploaded recording."""

    def __init__(self, master, rec: RecordingMeta, color: str, selected: bool, on_select, on_play):
        bg = COLORS["panel_alt"] if selected else COLORS["panel"]
        super().__init__(
            master, bg=bg, highlightthickness=1,
            highlightbackground=COLORS["accent"] if selected else COLORS["border_soft"],
            padx=12, pady=9, cursor="hand2",
        )
        self.rec_id = rec.id
        self._on_select = on_select
        self._surfaces: list[tk.Misc] = [self]
        dot = tk.Canvas(self, width=12, height=12, bg=bg, highlightthickness=0)
        dot.create_oval(2, 2, 10, 10, fill=color, outline="")
        dot.pack(side="left", padx=(0, 10))
        self._surfaces.append(dot)
        body = tk.Frame(self, bg=bg)
        body.pack(side="left", fill="x", expand=True)
        self._surfaces.append(body)
        name_row = tk.Frame(body, bg=bg)
        name_row.pack(anchor="w")
        self._surfaces.append(name_row)
        name = tk.Label(name_row, text=rec.name, bg=bg, fg=COLORS["text"], font=(theme.FONT, 10, "bold"))
        name.pack(side="left")
        self._surfaces.append(name)
        if rec.is_reference:
            ref = tk.Label(
                name_row, text="★ REFERENCE", bg=COLORS["accent"], fg=COLORS["accent_text"],
                font=(theme.FONT, 7, "bold"), padx=6, pady=1,
            )
            ref.pack(side="left", padx=(8, 0))
        meta = tk.Label(
            body,
            text=f"{rec.original_format or 'audio'} · {rec.sample_rate} Hz · {rec.channels} ch · {rec.duration_s:.2f} s",
            bg=bg, fg=COLORS["muted"], font=(theme.FONT, 9),
        )
        meta.pack(anchor="w", pady=(2, 0))
        self._surfaces.append(meta)
        detail = rec.description or rec.conditions
        if detail:
            note = tk.Label(body, text=detail[:64], bg=bg, fg=COLORS["faint"], font=(theme.FONT, 8))
            note.pack(anchor="w")
            self._surfaces.append(note)
        play = tk.Label(self, text="▶", bg=bg, fg=COLORS["accent"], font=(theme.FONT, 13), cursor="hand2", padx=8)
        play.pack(side="right")
        play.bind("<Button-1>", lambda _e: on_play(rec))
        for widget in self._surfaces:
            widget.bind("<Button-1>", lambda _e: on_select(self.rec_id))

    def set_selected(self, selected: bool) -> None:
        bg = COLORS["panel_alt"] if selected else COLORS["panel"]
        for widget in self._surfaces:
            try:
                widget.configure(bg=bg)
            except tk.TclError:
                pass
        self.configure(highlightbackground=COLORS["accent"] if selected else COLORS["border_soft"])


class _ModeCard(tk.Frame):
    """A selectable listening-test mode card."""

    def __init__(self, master, title: str, description: str, tag: str, value: str, command):
        super().__init__(
            master, bg=COLORS["panel"], highlightthickness=1,
            highlightbackground=COLORS["border_soft"], padx=14, pady=12, cursor="hand2",
        )
        self.value = value
        self._command = command
        top = tk.Frame(self, bg=COLORS["panel"])
        top.pack(fill="x")
        self.title = tk.Label(
            top, text=title, bg=COLORS["panel"], fg=COLORS["text"],
            font=(theme.DISPLAY, 14, "bold"), anchor="w",
        )
        self.title.pack(side="left")
        self.tag = tk.Label(
            top, text=tag, bg=COLORS["panel_alt"], fg=COLORS["muted"],
            font=(theme.FONT, 7, "bold"), padx=6, pady=2,
        )
        self.tag.pack(side="right")
        self.desc = tk.Label(
            self, text=description, bg=COLORS["panel"], fg=COLORS["muted"],
            font=(theme.FONT, 9), wraplength=260, justify="left", anchor="w",
        )
        self.desc.pack(anchor="w", pady=(6, 0))
        self._widgets = [self, top, self.title, self.tag, self.desc]
        for widget in self._widgets:
            widget.bind("<Button-1>", self._click)

    def _click(self, _event=None) -> None:
        self._command(self.value)

    def set_selected(self, selected: bool) -> None:
        bg = COLORS["panel_alt"] if selected else COLORS["panel"]
        for widget in self._widgets:
            try:
                widget.configure(bg=bg)
            except tk.TclError:
                pass
        self.configure(highlightbackground=COLORS["accent"] if selected else COLORS["border_soft"])
        self.title.configure(fg=COLORS["text"] if selected else COLORS["muted"])
        self.tag.configure(
            bg=COLORS["accent"] if selected else COLORS["panel_alt"],
            fg=COLORS["accent_text"] if selected else COLORS["muted"],
        )


class SegmentedControl(tk.Frame):
    """A small pill-style segmented switch used for sub-views."""

    def __init__(self, master, options, command=None, value: str | None = None, bg: str | None = None):
        self._choices = list(options)
        self._command = command
        self._value = value or self._choices[0][0]
        self._base = bg or COLORS["bg"]
        super().__init__(
            master, bg=self._base, highlightthickness=1,
            highlightbackground=COLORS["border"], padx=3, pady=3,
        )
        self._labels: dict[str, tk.Label] = {}
        for key, label in self._choices:
            lbl = tk.Label(
                self, text=label, bg=self._base, fg=COLORS["muted"],
                font=(theme.FONT, 9, "bold"), padx=12, pady=5, cursor="hand2",
            )
            lbl.pack(side="left", padx=1)
            lbl.bind("<Button-1>", lambda _e, k=key: self.set(k, notify=True))
            self._labels[key] = lbl
        self._paint()

    def set(self, key: str, notify: bool = False) -> None:
        if key not in self._labels:
            return
        self._value = key
        self._paint()
        if notify and self._command is not None:
            self._command(key)

    def get(self) -> str:
        return self._value

    def _paint(self) -> None:
        for key, lbl in self._labels.items():
            if key == self._value:
                lbl.configure(bg=COLORS["accent"], fg=COLORS["accent_text"])
            else:
                lbl.configure(bg=self._base, fg=COLORS["muted"])


class ComparePage(ttk.Frame):
    STEPS = (
        ("recordings", "Recordings"),
        ("analyse", "Analyse"),
        ("compare", "Compare"),
        ("listen", "Listen"),
        ("report", "Report"),
    )
    KEY_METRICS = (
        "RMS (dBFS)", "Integrated LUFS", "Spectral shape diff (dB)", "Centroid diff %",
        "Noise floor (dBFS)", "SNR (dB)", "Hum (dB)", "THD (%)",
        "Attack time (ms)", "Decay time (s)", "Waveform corr", "Composite distance",
    )

    def __init__(self, master, controller):
        super().__init__(master)
        self.controller = controller
        self.store = ProjectStore()
        self.project = ProjectState()
        self.analyses: dict[str, dict] = {}
        self.pair_results: list[dict] = []
        self.interpretations: dict[int, dict] = {}
        self.selected_pair_index: int | None = None
        self.player = PlaybackEngine()
        self.active_listening: ListeningSession | None = None
        self._listening_trial_active = False
        self._analysis_queue: Queue = Queue()
        self._analysis_running = False
        self._analysis_generation = 0
        self._preview_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self._pair_labels: list[str] = []
        self._spectrogram_cache: dict[tuple[str, int, int], dict] = {}
        self.detail_chart_key = "wave"
        self.view_range: tuple[float, float] = (0.0, 1.0)
        self.selected_region: tuple[float, float] | None = None
        self._drag_start_px: float | None = None
        self._drag_region: tuple[float, float] | None = None
        self._detail_time_axis: tuple[float, float, float, int, int] | None = None
        self._detail_plot_box: tuple[int, int, int, int] | None = None
        self._detail_photo = None
        self._build_ui()
        self._refresh_all()

    # ------------------------------------------------------------------ UI
    def _build_ui(self) -> None:
        self.columnconfigure(0, weight=1)
        self.rowconfigure(3, weight=1)
        PageHeader(
            self,
            "Audio compare",
            "Compare two to ten recordings side by side, see what actually differs, then confirm it with a blind listening test.",
            kicker="Audio comparison  /  Multi-recording analysis",
        ).grid(row=0, column=0, sticky="ew", padx=(28, 28), pady=(18, 6))

        project_bar = tk.Frame(
            self, bg=COLORS["panel"], highlightthickness=1,
            highlightbackground=COLORS["border"], padx=14, pady=7,
        )
        project_bar.grid(row=1, column=0, sticky="ew", padx=28, pady=(0, 10))
        tk.Label(
            project_bar, text="PROJECT", bg=COLORS["panel"], fg=COLORS["accent"],
            font=(theme.FONT, 8, "bold"),
        ).pack(side="left", padx=(0, 8))
        self.project_name_var = tk.StringVar(value=self.project.name)
        name_entry = ttk.Entry(project_bar, textvariable=self.project_name_var, width=32)
        name_entry.pack(side="left")
        name_entry.bind("<FocusOut>", self._on_project_name)
        name_entry.bind("<Return>", self._on_project_name)
        ttk.Button(project_bar, text="Save", command=self._save_project).pack(side="left", padx=(8, 2))
        ttk.Button(project_bar, text="Load", command=self._load_project).pack(side="left", padx=2)
        tk.Label(
            project_bar, text="Original files are copied byte-for-byte and never modified.",
            bg=COLORS["panel"], fg=COLORS["faint"], font=(theme.FONT, 9),
        ).pack(side="right")

        rail = tk.Frame(self, bg=COLORS["bg"])
        rail.grid(row=2, column=0, sticky="ew", padx=28, pady=(0, 10))
        for index in range(len(self.STEPS)):
            rail.columnconfigure(index, weight=1, uniform="step")
        self._step_buttons: dict[str, _StepButton] = {}
        for index, (key, title) in enumerate(self.STEPS, start=1):
            button = _StepButton(rail, index, title, lambda k=key: self._go_step(k))
            button.grid(row=0, column=index - 1, sticky="ew", padx=(0 if index == 1 else 4, 0))
            self._step_buttons[key] = button

        self._step_host = tk.Frame(self, bg=COLORS["bg"])
        self._step_host.grid(row=3, column=0, sticky="nsew", padx=28, pady=(0, 6))
        self._step_host.columnconfigure(0, weight=1)
        self._step_host.rowconfigure(0, weight=1)
        self._step_frames: dict[str, ScrollFrame] = {}

        self._build_recordings_step()
        self._build_analyse_step()
        self._build_compare_step()
        self._build_listening_step()
        self._build_report_step()

        footer = tk.Frame(self, bg=COLORS["bg"])
        footer.grid(row=4, column=0, sticky="ew", padx=28, pady=(0, 10))
        tk.Label(footer, text="●", bg=COLORS["bg"], fg=COLORS["accent"], font=(theme.FONT, 8)).pack(side="left")
        self.status_var = tk.StringVar(value="Add at least two recordings to begin.")
        ttk.Label(footer, textvariable=self.status_var, style="Muted.TLabel").pack(side="left", padx=(6, 0))
        self._go_step("recordings")

    def _add_step(self, key: str, status: str = "") -> ttk.Frame:
        scroll = ScrollFrame(self._step_host)
        scroll.grid(row=0, column=0, sticky="nsew")
        self._step_frames[key] = scroll
        self._step_buttons[key].set_status(status)
        content = scroll.content
        content.columnconfigure(0, weight=1)
        return content

    def _go_step(self, key: str) -> None:
        if key not in self._step_frames:
            return
        self._current_step = key
        for name, button in self._step_buttons.items():
            button.set_active(name == key)
        self._step_frames[key].tkraise()
        if key == "recordings":
            self._draw_preview()
        elif key == "compare":
            for chart_key in self.chart_canvases:
                self._redraw_chart(chart_key)
            self._redraw_detail()

    def _refresh_steps(self) -> None:
        recs = self.project.recordings
        ref = self.project.reference()
        if not recs:
            rec_status = "No recordings yet"
        else:
            take_word = "take" if len(recs) == 1 else "takes"
            rec_status = f"{len(recs)} {take_word}"
            if ref is not None:
                ref_name = ref.name if len(ref.name) <= 18 else ref.name[:16].rstrip() + "…"
                rec_status += f" · ★ {ref_name}"
        self._step_buttons["recordings"].set_status(rec_status)
        if self._analysis_running:
            analyse_status = "Analysing…"
        elif self.analyses:
            analyse_status = f"{len(self.analyses)} analysed"
        else:
            analyse_status = "Not run yet"
        self._step_buttons["analyse"].set_status(analyse_status)
        if self.pair_results:
            compare_status = f"{len(self.pair_results)} pair{'s' if len(self.pair_results) != 1 else ''} ready"
        elif self.analyses:
            compare_status = "No pairs yet"
        else:
            compare_status = "Run analysis first"
        self._step_buttons["compare"].set_status(compare_status)
        trials = len(self.project.listening_results)
        self._step_buttons["listen"].set_status(
            f"{trials} trial record{'s' if trials != 1 else ''}" if trials else "Not started"
        )
        reports = len(self.report_paths) if hasattr(self, "report_paths") else 0
        self._step_buttons["report"].set_status(
            f"{reports} report{'s' if reports != 1 else ''} ready" if reports else "Not generated"
        )

    def _panel(self, master, padx: int = 18, pady: int = 16) -> tk.Frame:
        return tk.Frame(
            master, bg=COLORS["panel"], highlightthickness=1,
            highlightbackground=COLORS["border"], padx=padx, pady=pady,
        )

    def _heading(self, master, title: str, subtitle: str = "", eyebrow: str = "", wraplength: int = 760) -> tk.Frame:
        frame = tk.Frame(master, bg=COLORS["bg"])
        if eyebrow:
            tk.Label(
                frame, text=eyebrow.upper(), bg=COLORS["bg"], fg=COLORS["accent"],
                font=(theme.FONT, 8, "bold"),
            ).pack(anchor="w")
        tk.Label(
            frame, text=title, bg=COLORS["bg"], fg=COLORS["text"],
            font=(theme.DISPLAY, 19, "bold"),
        ).pack(anchor="w", pady=(2, 0))
        if subtitle:
            tk.Label(
                frame, text=subtitle, bg=COLORS["bg"], fg=COLORS["muted"],
                font=(theme.FONT, 10), justify="left", wraplength=wraplength,
            ).pack(anchor="w", pady=(4, 0))
        return frame

    def _panel_heading(self, master, eyebrow: str, title: str, subtitle: str = "") -> None:
        tk.Label(
            master, text=eyebrow.upper(), bg=COLORS["panel"], fg=COLORS["accent"],
            font=(theme.FONT, 8, "bold"),
        ).pack(anchor="w")
        tk.Label(
            master, text=title, bg=COLORS["panel"], fg=COLORS["text"],
            font=(theme.DISPLAY, 16, "bold"),
        ).pack(anchor="w", pady=(2, 0))
        if subtitle:
            tk.Label(
                master, text=subtitle, bg=COLORS["panel"], fg=COLORS["muted"],
                font=(theme.FONT, 9), justify="left", wraplength=780,
            ).pack(anchor="w", pady=(3, 0))

    # ------------------------------------------------------------- step 1
    def _build_recordings_step(self) -> None:
        c = self._add_step("recordings", "No recordings yet")
        c.columnconfigure(0, weight=1)

        head = tk.Frame(c, bg=COLORS["bg"])
        head.grid(row=0, column=0, sticky="ew", pady=(6, 12))
        head.columnconfigure(0, weight=1)
        self._heading(
            head, "Add your recordings",
            "Two to ten takes of the same performance through the same chain. Name them, note the conditions, and trim only if needed.",
            eyebrow="Step 1 · Recordings",
            wraplength=590,
        ).grid(row=0, column=0, sticky="w")
        actions = tk.Frame(head, bg=COLORS["bg"])
        actions.grid(row=0, column=1, sticky="e")
        ttk.Button(actions, text="+ Add recordings", style="Accent.TButton", command=self._add_files).pack(side="left")
        ttk.Button(actions, text="Clear project", style="Danger.TButton", command=self._clear_all).pack(side="left", padx=(8, 0))

        self.rec_empty = self._panel(c, padx=26, pady=28)
        self.rec_empty.grid(row=1, column=0, sticky="ew")
        tk.Frame(self.rec_empty, bg=COLORS["accent"], height=3, width=54).pack(anchor="w", pady=(0, 12))
        tk.Label(
            self.rec_empty, text="No recordings yet", bg=COLORS["panel"], fg=COLORS["text"],
            font=(theme.DISPLAY, 22, "bold"),
        ).pack(anchor="w")
        tk.Label(
            self.rec_empty,
            text="Add two or more takes to compare. WAV, FLAC, MP3, AIFF and OGG are supported. "
                 "The original files stay untouched in managed storage.",
            bg=COLORS["panel"], fg=COLORS["muted"], font=(theme.FONT, 10),
            wraplength=620, justify="left",
        ).pack(anchor="w", pady=(6, 16))
        ttk.Button(self.rec_empty, text="Choose recordings…", style="Accent.TButton", command=self._add_files).pack(anchor="w")

        self.rec_body = tk.Frame(c, bg=COLORS["bg"])
        self.rec_body.grid(row=1, column=0, sticky="nsew")
        self.rec_body.columnconfigure(0, weight=5, uniform="rec")
        self.rec_body.columnconfigure(1, weight=6, uniform="rec")
        self.rec_body.rowconfigure(0, weight=1)

        list_card = self._panel(self.rec_body)
        list_card.grid(row=0, column=0, sticky="nsew", padx=(0, 6))
        list_head = tk.Frame(list_card, bg=COLORS["panel"])
        list_head.pack(fill="x")
        tk.Label(
            list_head, text="RECORDINGS", bg=COLORS["panel"], fg=COLORS["accent"],
            font=(theme.FONT, 8, "bold"),
        ).pack(side="left")
        self.rec_count_label = tk.Label(
            list_head, text="", bg=COLORS["panel"], fg=COLORS["muted"], font=(theme.FONT, 9),
        )
        self.rec_count_label.pack(side="right")
        tk.Label(
            list_card,
            text="Click a take to edit it. ★ marks the reference used for loudness matching.",
            bg=COLORS["panel"], fg=COLORS["muted"], font=(theme.FONT, 9),
            wraplength=380, justify="left",
        ).pack(anchor="w", pady=(4, 8))
        self.rec_list = tk.Frame(list_card, bg=COLORS["panel"])
        self.rec_list.pack(fill="both", expand=True)
        self._rec_rows: dict[str, _RecordingRow] = {}
        self._rec_selected_id: str | None = None

        detail_card = self._panel(self.rec_body)
        detail_card.grid(row=0, column=1, sticky="nsew", padx=(6, 0))
        detail_head = tk.Frame(detail_card, bg=COLORS["panel"])
        detail_head.pack(fill="x")
        tk.Label(
            detail_head, text="SELECTED TAKE", bg=COLORS["panel"], fg=COLORS["accent"],
            font=(theme.FONT, 8, "bold"),
        ).pack(side="left")
        self.detail_badge = tk.Label(
            detail_head, text="", bg=COLORS["panel_alt"], fg=COLORS["muted"],
            font=(theme.FONT, 8, "bold"), padx=8, pady=3,
        )
        self.detail_badge.pack(side="right")
        self.detail_title = tk.Label(
            detail_card, text="No take selected", bg=COLORS["panel"], fg=COLORS["text"],
            font=(theme.DISPLAY, 17, "bold"), anchor="w",
        )
        self.detail_title.pack(anchor="w", pady=(4, 0))
        self.detail_meta = tk.Label(
            detail_card, text="", bg=COLORS["panel"], fg=COLORS["muted"],
            font=(theme.FONT, 9), anchor="w",
        )
        self.detail_meta.pack(anchor="w", pady=(2, 8))

        form = tk.Frame(detail_card, bg=COLORS["panel"])
        form.pack(fill="x")
        form.columnconfigure(1, weight=1)
        self.detail_vars = {
            "name": tk.StringVar(), "description": tk.StringVar(), "conditions": tk.StringVar(),
            "trim_start": tk.StringVar(value="0.0"), "trim_end": tk.StringVar(value=""),
        }
        for row, (label, key) in enumerate((("Name", "name"), ("Description", "description"), ("Conditions / chain", "conditions"))):
            tk.Label(
                form, text=label, bg=COLORS["panel"], fg=COLORS["muted"], font=(theme.FONT, 9),
            ).grid(row=row, column=0, sticky="w", padx=(0, 8), pady=3)
            ttk.Entry(form, textvariable=self.detail_vars[key]).grid(row=row, column=1, sticky="ew", pady=3)
        trim = tk.Frame(form, bg=COLORS["panel"])
        trim.grid(row=3, column=0, columnspan=2, sticky="w", pady=(4, 0))
        tk.Label(trim, text="Trim", bg=COLORS["panel"], fg=COLORS["muted"], font=(theme.FONT, 9)).pack(side="left", padx=(0, 8))
        ttk.Entry(trim, textvariable=self.detail_vars["trim_start"], width=8).pack(side="left")
        tk.Label(trim, text="to", bg=COLORS["panel"], fg=COLORS["faint"], font=(theme.FONT, 9)).pack(side="left", padx=6)
        ttk.Entry(trim, textvariable=self.detail_vars["trim_end"], width=8).pack(side="left")
        tk.Label(trim, text="seconds (blank = end)", bg=COLORS["panel"], fg=COLORS["faint"], font=(theme.FONT, 8)).pack(side="left", padx=(6, 0))

        tk.Label(
            detail_card, text="Waveform · trim region outlined", bg=COLORS["panel"],
            fg=COLORS["muted"], font=(theme.FONT, 9, "bold"),
        ).pack(anchor="w", pady=(10, 4))
        self.preview_canvas = tk.Canvas(
            detail_card, height=112, bg=COLORS["panel_alt"],
            highlightthickness=1, highlightbackground=COLORS["border_soft"],
        )
        self.preview_canvas.pack(fill="x")
        self.preview_canvas.bind("<Configure>", lambda _e: self._draw_preview())

        action_row = tk.Frame(detail_card, bg=COLORS["panel"])
        action_row.pack(fill="x", pady=(10, 0))
        ttk.Button(action_row, text="Apply changes", style="Accent.TButton", command=self._apply_details).pack(side="left")
        ttk.Button(action_row, text="Set as reference", command=self._set_reference).pack(side="left", padx=(6, 0))
        ttk.Button(action_row, text="▶ Play", command=self._play_selected).pack(side="left", padx=(6, 0))
        ttk.Button(action_row, text="Remove", style="Danger.TButton", command=self._remove_selected).pack(side="right")
        tk.Label(
            detail_card,
            text="Keep the take, playing and gain identical across recordings. Trim only silence or a bad start; "
                 "alignment is cross-correlation based.",
            bg=COLORS["panel"], fg=COLORS["faint"], font=(theme.FONT, 8),
            wraplength=470, justify="left",
        ).pack(anchor="w", pady=(8, 0))

    # ------------------------------------------------------------- step 2
    def _build_analyse_step(self) -> None:
        c = self._add_step("analyse", "Add 2+ recordings")
        c.columnconfigure(0, weight=1)

        head = tk.Frame(c, bg=COLORS["bg"])
        head.grid(row=0, column=0, sticky="ew", pady=(6, 12))
        head.columnconfigure(0, weight=1)
        self._heading(
            head, "Analyse the takes",
            "One deterministic pass measures level, loudness, tone, noise, timing and harmonic content. "
            "No denoise, EQ, compression, gate or AGC is applied to the primary analysis.",
            eyebrow="Step 2 · Analyse",
        ).grid(row=0, column=0, sticky="w")
        self.settings_toggle_btn = ttk.Button(head, text="Analysis settings", command=self._toggle_settings)
        self.settings_toggle_btn.grid(row=0, column=1, sticky="e")

        plan = self._panel(c)
        plan.grid(row=1, column=0, sticky="ew", pady=(0, 10))
        plan.columnconfigure(0, weight=1)
        left = tk.Frame(plan, bg=COLORS["panel"])
        left.grid(row=0, column=0, sticky="w")
        tk.Label(
            left, text="READY TO ANALYSE", bg=COLORS["panel"], fg=COLORS["accent"],
            font=(theme.FONT, 8, "bold"),
        ).pack(anchor="w")
        tk.Label(
            left, text="One pass, all recordings", bg=COLORS["panel"], fg=COLORS["text"],
            font=(theme.DISPLAY, 17, "bold"),
        ).pack(anchor="w", pady=(2, 0))
        self.settings_summary_var = tk.StringVar(value="")
        tk.Label(
            left, textvariable=self.settings_summary_var, bg=COLORS["panel"], fg=COLORS["muted"],
            font=(theme.FONT, 9), wraplength=560, justify="left",
        ).pack(anchor="w", pady=(4, 0))
        right = tk.Frame(plan, bg=COLORS["panel"])
        right.grid(row=0, column=1, sticky="e")
        self.analyse_button = ttk.Button(right, text="Analyse recordings", style="Accent.TButton", command=self._start_analysis)
        self.analyse_button.pack()
        self.analyse_next_btn = ttk.Button(right, text="Go to Compare →", command=lambda: self._go_step("compare"))
        self.analyse_next_btn.pack(pady=(6, 0))
        status_row = tk.Frame(plan, bg=COLORS["panel"])
        status_row.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(12, 0))
        self.analysis_status_var = tk.StringVar(value="No analysis run yet.")
        tk.Label(
            status_row, textvariable=self.analysis_status_var, bg=COLORS["panel"],
            fg=COLORS["muted"], font=(theme.FONT, 9),
        ).pack(side="left")
        self.analysis_progress = ttk.Progressbar(status_row, mode="indeterminate", length=180)

        self.settings_panel = self._panel(c)
        self.settings_panel.grid(row=2, column=0, sticky="ew", pady=(0, 10))
        self.settings_panel.grid_remove()
        self._panel_heading(
            self.settings_panel, "Advanced", "Analysis settings",
            "Saved with the project and recorded in the report. Change these only if you know why.",
        )
        form = tk.Frame(self.settings_panel, bg=COLORS["panel"])
        form.pack(fill="x", pady=(10, 0))
        self.settings_vars: dict[str, tk.StringVar] = {}
        entries = [
            ("Target sample rate (Hz)", "target_sample_rate", "48000"),
            ("Mains frequency (50/60 Hz)", "mains_frequency", "50"),
            ("Active threshold (dBFS)", "active_threshold_db", "-55"),
            ("Silence floor (dBFS)", "silence_floor_db", "-70"),
            ("Frame (ms)", "frame_ms", "20"),
            ("Hop (ms)", "hop_ms", "10"),
            ("FFT size", "fft_size", "4096"),
            ("Max analysis frames", "max_analysis_frames", "240"),
            ("Onset rise (dB)", "onset_rise_db", "6"),
            ("Onset min gap (s)", "onset_min_gap_s", "0.08"),
            ("F0 min (Hz)", "f0_min_hz", "60"),
            ("F0 max (Hz)", "f0_max_hz", "1200"),
            ("Harmonic count (2-32)", "harmonic_count", "10"),
            ("Hum harmonics (1-16)", "hum_harmonics_count", "4"),
            ("Alignment max seconds", "alignment_max_seconds", "30"),
            ("Alignment min correlation", "alignment_min_correlation", "0.20"),
            ("DTW max frames (16-600)", "dtw_max_frames", "120"),
            ("Optional high-pass (Hz, 0=off)", "highpass_hz", "0"),
            ("Optional low-pass (Hz, 0=off)", "lowpass_hz", "0"),
            ("Guitar band edges (Hz, comma)", "band_edges_hz", "20,60,150,400,1000,3000,6000,12000,20000"),
        ]
        for idx, (label, key, default) in enumerate(entries):
            row, col = divmod(idx, 2)
            cell = tk.Frame(form, bg=COLORS["panel"])
            cell.grid(row=row, column=col, sticky="ew", padx=(0, 22), pady=3)
            tk.Label(cell, text=label, bg=COLORS["panel"], fg=COLORS["muted"], font=(theme.FONT, 8)).pack(anchor="w")
            var = tk.StringVar(value=default)
            self.settings_vars[key] = var
            ttk.Entry(cell, textvariable=var, width=42 if key == "band_edges_hz" else 16).pack(anchor="w", pady=(1, 0))
        form.columnconfigure(0, weight=1)
        form.columnconfigure(1, weight=1)

        quality = self._panel(c)
        quality.grid(row=3, column=0, sticky="ew", pady=(0, 10))
        qhead = tk.Frame(quality, bg=COLORS["panel"])
        qhead.pack(fill="x")
        tk.Label(
            qhead, text="RECORDING QUALITY", bg=COLORS["panel"], fg=COLORS["accent"],
            font=(theme.FONT, 8, "bold"),
        ).pack(side="left")
        self.quality_count_label = tk.Label(
            qhead, text="", bg=COLORS["panel"], fg=COLORS["muted"], font=(theme.FONT, 9),
        )
        self.quality_count_label.pack(side="right")
        self.quality_hint = tk.Label(
            quality, text="Run the analysis to see level, loudness, silence and clipping checks.",
            bg=COLORS["panel"], fg=COLORS["muted"], font=(theme.FONT, 9),
        )
        self.quality_hint.pack(anchor="w", pady=(4, 6))
        self.quality_list = tk.Frame(quality, bg=COLORS["panel"])
        self.quality_list.pack(fill="x")

        warnings_card = self._panel(c)
        warnings_card.grid(row=4, column=0, sticky="ew", pady=(0, 10))
        self._panel_heading(
            warnings_card, "Checks", "Quality warnings",
            "Anything that can weaken a measurement is listed here and in the report.",
        )
        self.warnings_text = tk.Text(
            warnings_card, height=5, wrap="word", bg=COLORS["panel_alt"], fg=COLORS["text"],
            relief="flat", highlightthickness=0, padx=12, pady=8, font=(theme.FONT, 9),
        )
        self.warnings_text.pack(fill="x", pady=(8, 0))
        self.warnings_text.configure(state="disabled")

    def _toggle_settings(self) -> None:
        if self.settings_panel.winfo_ismapped():
            self.settings_panel.grid_remove()
            self.settings_toggle_btn.configure(text="Analysis settings")
        else:
            self.settings_panel.grid()
            self.settings_toggle_btn.configure(text="Hide settings")

    def _update_settings_summary(self) -> None:
        s = self.project.settings
        self.settings_summary_var.set(
            f"{s.target_sample_rate} Hz common rate  ·  {s.mains_frequency:g} Hz mains  ·  {s.fft_size} FFT  ·  "
            f"{s.active_threshold_db:g} dBFS active threshold  ·  {s.harmonic_count} harmonics  ·  "
            f"{len(s.bands())} guitar bands"
        )

    # ------------------------------------------------------------- step 3
    def _build_compare_step(self) -> None:
        c = self._add_step("compare", "Run analysis first")
        c.columnconfigure(0, weight=1)

        head = tk.Frame(c, bg=COLORS["bg"])
        head.grid(row=0, column=0, sticky="ew", pady=(6, 10))
        head.columnconfigure(0, weight=1)
        self._heading(
            head, "Compare the takes",
            "Pick a pair, read the plain-English verdict, then explore the measurements behind it.",
            eyebrow="Step 3 · Compare",
            wraplength=500,
        ).grid(row=0, column=0, sticky="w")
        picker = tk.Frame(head, bg=COLORS["bg"])
        picker.grid(row=0, column=1, sticky="e")
        tk.Label(picker, text="PAIR", bg=COLORS["bg"], fg=COLORS["accent"], font=(theme.FONT, 8, "bold")).pack(side="left", padx=(0, 6))
        self.pair_var = tk.StringVar()
        self.pair_combo = ttk.Combobox(picker, textvariable=self.pair_var, state="readonly", width=36)
        self.pair_combo.pack(side="left")
        self.pair_combo.bind("<<ComboboxSelected>>", self._on_pair_selected)
        ttk.Button(picker, text="Recompute", command=self._recompute_comparisons).pack(side="left", padx=(6, 0))

        hero = self._panel(c)
        hero.grid(row=1, column=0, sticky="ew", pady=(0, 10))
        hero.columnconfigure(0, weight=1)
        hero.columnconfigure(2, weight=1)
        a_side = tk.Frame(hero, bg=COLORS["panel"])
        a_side.grid(row=0, column=0, sticky="w")
        a_row = tk.Frame(a_side, bg=COLORS["panel"])
        a_row.pack(anchor="w")
        self.pair_a_dot = tk.Canvas(a_row, width=12, height=12, bg=COLORS["panel"], highlightthickness=0)
        self.pair_a_dot.pack(side="left", padx=(0, 8))
        self.pair_a_name = tk.Label(a_row, text="Take A", bg=COLORS["panel"], fg=COLORS["text"], font=(theme.DISPLAY, 16, "bold"))
        self.pair_a_name.pack(side="left")
        self.pair_a_meta = tk.Label(a_side, text="", bg=COLORS["panel"], fg=COLORS["muted"], font=(theme.FONT, 9))
        self.pair_a_meta.pack(anchor="w", pady=(2, 0))
        ttk.Button(a_side, text="▶ Play A", command=lambda: self._play_pair_side("a")).pack(anchor="w", pady=(6, 0))
        tk.Label(hero, text="vs", bg=COLORS["panel"], fg=COLORS["accent"], font=(theme.DISPLAY, 15, "bold")).grid(row=0, column=1, padx=26)
        b_side = tk.Frame(hero, bg=COLORS["panel"])
        b_side.grid(row=0, column=2, sticky="w")
        b_row = tk.Frame(b_side, bg=COLORS["panel"])
        b_row.pack(anchor="w")
        self.pair_b_dot = tk.Canvas(b_row, width=12, height=12, bg=COLORS["panel"], highlightthickness=0)
        self.pair_b_dot.pack(side="left", padx=(0, 8))
        self.pair_b_name = tk.Label(b_row, text="Take B", bg=COLORS["panel"], fg=COLORS["text"], font=(theme.DISPLAY, 16, "bold"))
        self.pair_b_name.pack(side="left")
        self.pair_b_meta = tk.Label(b_side, text="", bg=COLORS["panel"], fg=COLORS["muted"], font=(theme.FONT, 9))
        self.pair_b_meta.pack(anchor="w", pady=(2, 0))
        ttk.Button(b_side, text="▶ Play B", command=lambda: self._play_pair_side("b")).pack(anchor="w", pady=(6, 0))
        self.pair_confidence = tk.Label(
            hero, text="", bg=COLORS["panel_alt"], fg=COLORS["muted"],
            font=(theme.FONT, 8, "bold"), padx=10, pady=4,
        )
        self.pair_confidence.grid(row=0, column=3, sticky="e", padx=(20, 0))

        view_row = tk.Frame(c, bg=COLORS["bg"])
        view_row.grid(row=2, column=0, sticky="ew", pady=(0, 8))
        self.compare_seg = SegmentedControl(
            view_row,
            [("summary", "Summary"), ("charts", "Charts"), ("explore", "Explore")],
            command=self._set_compare_view,
            value="summary",
        )
        self.compare_seg.pack(side="left")
        self.compare_next_btn = ttk.Button(view_row, text="Listening tests →", command=lambda: self._go_step("listen"))
        self.compare_next_btn.pack(side="right")

        self.compare_views: dict[str, tk.Frame] = {}
        summary_view = tk.Frame(c, bg=COLORS["bg"])
        summary_view.grid(row=3, column=0, sticky="nsew")
        summary_view.columnconfigure(0, weight=1)
        self.compare_views["summary"] = summary_view

        verdicts = tk.Frame(summary_view, bg=COLORS["bg"])
        verdicts.grid(row=0, column=0, sticky="ew", pady=(0, 10))
        for index in range(4):
            verdicts.columnconfigure(index, weight=1, uniform="verdict")
        self.verdict_values: dict[str, tk.Label] = {}
        self.verdict_notes: dict[str, tk.Label] = {}
        for index, (key, title) in enumerate((
            ("overall", "Overall difference"),
            ("tone", "Tonal balance"),
            ("level", "Level"),
            ("confidence", "Confidence"),
        )):
            card = self._panel(verdicts, padx=14, pady=12)
            card.grid(row=0, column=index, sticky="nsew", padx=(0 if index == 0 else 5, 0))
            tk.Frame(card, bg=COLORS["accent"], height=2).pack(fill="x", pady=(0, 8))
            value = tk.Label(card, text="—", bg=COLORS["panel"], fg=COLORS["text"], font=(theme.DISPLAY, 21, "bold"), anchor="w")
            value.pack(anchor="w")
            tk.Label(card, text=title.upper(), bg=COLORS["panel"], fg=COLORS["accent"], font=(theme.FONT, 7, "bold")).pack(anchor="w", pady=(2, 2))
            note = tk.Label(card, text="", bg=COLORS["panel"], fg=COLORS["muted"], font=(theme.FONT, 9), wraplength=205, justify="left", anchor="w")
            note.pack(anchor="w")
            self.verdict_values[key] = value
            self.verdict_notes[key] = note

        findings = self._panel(summary_view)
        findings.grid(row=1, column=0, sticky="ew", pady=(0, 10))
        self._panel_heading(findings, "Reading", "What stands out", "Plain-language cues for listening, not proof of audibility.")
        self.findings_list = tk.Frame(findings, bg=COLORS["panel"])
        self.findings_list.pack(fill="x", pady=(10, 0))

        summary_card = self._panel(summary_view)
        summary_card.grid(row=2, column=0, sticky="ew", pady=(0, 10))
        self._panel_heading(summary_card, "Summary", "Measurement summary")
        self.compare_summary = tk.Text(
            summary_card, height=4, wrap="word", bg=COLORS["panel_alt"], fg=COLORS["text"],
            relief="flat", highlightthickness=0, padx=12, pady=10, font=(theme.FONT, 10),
        )
        self.compare_summary.pack(fill="x", pady=(8, 0))
        self.compare_summary.configure(state="disabled")

        tables = tk.Frame(summary_view, bg=COLORS["bg"])
        tables.grid(row=3, column=0, sticky="ew")
        tables.columnconfigure(0, weight=3, uniform="cmp")
        tables.columnconfigure(1, weight=2, uniform="cmp")

        metrics_card = self._panel(tables)
        metrics_card.grid(row=0, column=0, sticky="nsew", padx=(0, 6))
        mhead = tk.Frame(metrics_card, bg=COLORS["panel"])
        mhead.pack(fill="x")
        tk.Label(mhead, text="KEY METRICS", bg=COLORS["panel"], fg=COLORS["accent"], font=(theme.FONT, 8, "bold")).pack(side="left")
        self.metrics_toggle_btn = ttk.Button(mhead, text="Show all", command=self._toggle_metrics)
        self.metrics_toggle_btn.pack(side="right")
        tree_wrap = tk.Frame(metrics_card, bg=COLORS["panel"])
        tree_wrap.pack(fill="both", expand=True, pady=(8, 0))
        m_cols = ("metric", "a", "b", "diff", "mode")
        self.metrics_tree = ttk.Treeview(tree_wrap, columns=m_cols, show="headings", height=13)
        for col, text, width in (("metric", "Metric", 160), ("a", "A", 74), ("b", "B", 74), ("diff", "A − B", 74), ("mode", "Basis", 76)):
            self.metrics_tree.heading(col, text=text, anchor="w")
            self.metrics_tree.column(col, width=width, anchor="w", stretch=col == "metric")
        metrics_sb = ttk.Scrollbar(tree_wrap, orient="vertical", command=self.metrics_tree.yview)
        self.metrics_tree.configure(yscrollcommand=metrics_sb.set)
        self.metrics_tree.pack(side="left", fill="both", expand=True)
        metrics_sb.pack(side="right", fill="y")
        self._all_metric_rows: list[tuple] = []
        self._metrics_show_all = False

        bands_card = self._panel(tables)
        bands_card.grid(row=0, column=1, sticky="nsew", padx=(6, 0))
        tk.Label(bands_card, text="FREQUENCY BANDS", bg=COLORS["panel"], fg=COLORS["accent"], font=(theme.FONT, 8, "bold")).pack(anchor="w")
        tk.Label(
            bands_card, text="Loudness-matched band energy, A vs B.",
            bg=COLORS["panel"], fg=COLORS["muted"], font=(theme.FONT, 9),
        ).pack(anchor="w", pady=(2, 6))
        band_wrap = tk.Frame(bands_card, bg=COLORS["panel"])
        band_wrap.pack(fill="both", expand=True)
        b_cols = ("band", "a_db", "a_pct", "b_db", "b_pct", "diff_db", "diff_pct")
        self.band_tree = ttk.Treeview(band_wrap, columns=b_cols, show="headings", height=11)
        for col, text, width in (
            ("band", "Band Hz", 76), ("a_db", "A dB", 54), ("a_pct", "A %", 48),
            ("b_db", "B dB", 54), ("b_pct", "B %", 48), ("diff_db", "Δ dB", 56), ("diff_pct", "Δ rel%", 60),
        ):
            self.band_tree.heading(col, text=text, anchor="w")
            self.band_tree.column(col, width=width, anchor="w")
        band_sb = ttk.Scrollbar(band_wrap, orient="vertical", command=self.band_tree.yview)
        self.band_tree.configure(yscrollcommand=band_sb.set)
        self.band_tree.pack(side="left", fill="both", expand=True)
        band_sb.pack(side="right", fill="y")

        charts_view = tk.Frame(c, bg=COLORS["bg"])
        charts_view.grid(row=3, column=0, sticky="nsew")
        charts_view.grid_remove()
        charts_view.columnconfigure(0, weight=1)
        charts_view.columnconfigure(1, weight=1)
        self.compare_views["charts"] = charts_view
        self.chart_canvases: dict[str, tk.Canvas] = {}
        chart_specs = [
            ("wave", "Waveform overlay"),
            ("spec", "Average spectrum"),
            ("bands", "Band difference (A − B)"),
            ("env", "Level over time"),
        ]
        for index, (key, title) in enumerate(chart_specs):
            cell = self._panel(charts_view, padx=12, pady=10)
            cell.grid(
                row=index // 2, column=index % 2, sticky="nsew",
                padx=(0 if index % 2 == 0 else 6, 6 if index % 2 == 0 else 0), pady=(0, 6),
            )
            tk.Label(cell, text=title.upper(), bg=COLORS["panel"], fg=COLORS["accent"], font=(theme.FONT, 8, "bold")).pack(anchor="w")
            canvas = tk.Canvas(cell, height=190, bg=COLORS["panel_alt"], highlightthickness=0)
            canvas.pack(fill="x", expand=True, pady=(6, 0))
            canvas.bind("<Configure>", lambda _e, k=key: self._redraw_chart(k))
            self.chart_canvases[key] = canvas

        explore = tk.Frame(c, bg=COLORS["bg"])
        explore.grid(row=3, column=0, sticky="nsew")
        explore.grid_remove()
        explore.columnconfigure(0, weight=1)
        self.compare_views["explore"] = explore
        bar = self._panel(explore, padx=12, pady=10)
        bar.grid(row=0, column=0, sticky="ew")
        tk.Label(bar, text="VIEW", bg=COLORS["panel"], fg=COLORS["accent"], font=(theme.FONT, 8, "bold")).pack(side="left")
        self.detail_chart_var = tk.StringVar(value=DETAIL_CHARTS[0][0])
        self.detail_combo = ttk.Combobox(
            bar, textvariable=self.detail_chart_var, state="readonly", width=44,
            values=[label for label, _ in DETAIL_CHARTS],
        )
        self.detail_combo.pack(side="left", padx=(6, 10))
        self.detail_combo.bind("<<ComboboxSelected>>", self._on_detail_chart_changed)
        for text, command in (
            ("Zoom in", lambda: self._zoom_detail(0.75)),
            ("Zoom out", lambda: self._zoom_detail(1.33)),
            ("Pan left", lambda: self._pan_detail(-1)),
            ("Pan right", lambda: self._pan_detail(1)),
            ("Reset", self._reset_detail_view),
        ):
            ttk.Button(bar, text=text, command=command).pack(side="left", padx=2)
        self.region_var = tk.StringVar(value="Selected time region: none (drag on a time chart to select one).")
        tk.Label(
            explore, textvariable=self.region_var, bg=COLORS["bg"], fg=COLORS["muted"],
            font=(theme.FONT, 9), wraplength=900, justify="left",
        ).grid(row=1, column=0, sticky="w", pady=(6, 4))
        trim_row = tk.Frame(explore, bg=COLORS["bg"])
        trim_row.grid(row=2, column=0, sticky="w", pady=(0, 4))
        self.trim_a_btn = ttk.Button(trim_row, text="Trim A to selection", command=lambda: self._apply_region_trim("a"))
        self.trim_a_btn.pack(side="left", padx=(0, 6))
        self.trim_b_btn = ttk.Button(trim_row, text="Trim B to selection", command=lambda: self._apply_region_trim("b"))
        self.trim_b_btn.pack(side="left", padx=(0, 6))
        tk.Label(
            trim_row, text="Trimming marks the analysis stale; re-run Analyse afterwards.",
            bg=COLORS["bg"], fg=COLORS["faint"], font=(theme.FONT, 8),
        ).pack(side="left", padx=(8, 0))
        self.detail_canvas = tk.Canvas(
            explore, height=360, bg=COLORS["panel_alt"], cursor="crosshair",
            highlightthickness=1, highlightbackground=COLORS["border"],
        )
        self.detail_canvas.grid(row=3, column=0, sticky="ew", pady=(4, 10))
        self.detail_canvas.bind("<Configure>", lambda _e: self._redraw_detail())
        self.detail_canvas.bind("<ButtonPress-1>", self._on_detail_press)
        self.detail_canvas.bind("<B1-Motion>", self._on_detail_drag)
        self.detail_canvas.bind("<ButtonRelease-1>", self._on_detail_release)
        self.detail_canvas.bind("<MouseWheel>", self._on_detail_wheel)
        self.detail_canvas.bind("<Button-4>", lambda e: self._on_detail_wheel(e, direction=1))
        self.detail_canvas.bind("<Button-5>", lambda e: self._on_detail_wheel(e, direction=-1))
        self._update_trim_buttons()

    def _set_compare_view(self, key: str) -> None:
        self.compare_seg.set(key)
        for name, frame in self.compare_views.items():
            if name == key:
                frame.grid()
                frame.tkraise()
            else:
                frame.grid_remove()
        if key == "charts":
            for chart_key in self.chart_canvases:
                self._redraw_chart(chart_key)
        elif key == "explore":
            self._redraw_detail()

    def _toggle_metrics(self) -> None:
        self._metrics_show_all = not self._metrics_show_all
        self.metrics_toggle_btn.configure(text="Show key" if self._metrics_show_all else "Show all")
        self._fill_metrics_tree()

    def _fill_metrics_tree(self) -> None:
        for item in self.metrics_tree.get_children():
            self.metrics_tree.delete(item)
        rows = self._all_metric_rows
        if not self._metrics_show_all:
            rows = [row for row in rows if row[0] in self.KEY_METRICS]
        for metric, va, vb, diff, mode in rows:
            self.metrics_tree.insert(
                "", "end",
                values=(metric, self._fmt_cell(va, 3), self._fmt_cell(vb, 3), self._fmt_cell(diff, 3), mode),
            )

    def _play_pair_side(self, which: str) -> None:
        pair = self._current_pair()
        if pair is None:
            messagebox.showinfo("Audio compare", "Run the analysis and select a pair first.")
            return
        rid = pair["a_id"] if which == "a" else pair["b_id"]
        analysis = self.analyses.get(rid)
        if analysis is None:
            return
        prepared = analysis["prepared"]
        samples = prepared.channels.copy()
        if samples.ndim == 2 and samples.shape[1] == 1:
            samples = samples[:, 0]
        try:
            self.player.play(samples, prepared.sample_rate)
            name = pair["a_name"] if which == "a" else pair["b_name"]
            self._set_status(f"Playing {name} (original level, trimmed).")
        except PlaybackError as exc:
            messagebox.showerror("Playback", str(exc))

    # ------------------------------------------------------------- step 4
    def _build_listening_step(self) -> None:
        c = self._add_step("listen", "Not started")
        c.columnconfigure(0, weight=1)

        head = tk.Frame(c, bg=COLORS["bg"])
        head.grid(row=0, column=0, sticky="ew", pady=(6, 12))
        self._heading(
            head, "Listen blind",
            "Measurements tell you what changed; a blind test tells you whether you can hear it. "
            "Original-level and loudness-matched trials are stored separately.",
            eyebrow="Step 4 · Listening tests",
        ).grid(row=0, column=0, sticky="w")

        setup = self._panel(c)
        setup.grid(row=1, column=0, sticky="ew", pady=(0, 10))
        top = tk.Frame(setup, bg=COLORS["panel"])
        top.pack(fill="x")
        tk.Label(top, text="PAIR", bg=COLORS["panel"], fg=COLORS["accent"], font=(theme.FONT, 8, "bold")).pack(side="left", padx=(0, 6))
        self.listen_pair_var = tk.StringVar()
        self.listen_pair_combo = ttk.Combobox(top, textvariable=self.listen_pair_var, state="readonly", width=38)
        self.listen_pair_combo.pack(side="left", padx=(0, 20))
        self.listen_pair_combo.bind("<<ComboboxSelected>>", self._on_listening_config_changed)
        tk.Label(top, text="PLAYBACK", bg=COLORS["panel"], fg=COLORS["accent"], font=(theme.FONT, 8, "bold")).pack(side="left", padx=(0, 6))
        self.listen_mode_var = tk.StringVar(value="Original-level")
        self.playback_seg = SegmentedControl(
            top,
            [("Original-level", "Original level"), ("Loudness-matched", "Loudness matched")],
            command=self._on_playback_mode_changed,
            value="Original-level",
            bg=COLORS["panel"],
        )
        self.playback_seg.pack(side="left")
        tk.Label(
            setup,
            text="Original level keeps the real gain difference. Loudness matched removes it so you compare tone and character.",
            bg=COLORS["panel"], fg=COLORS["muted"], font=(theme.FONT, 9),
        ).pack(anchor="w", pady=(8, 0))

        modes = tk.Frame(c, bg=COLORS["bg"])
        modes.grid(row=2, column=0, sticky="ew", pady=(0, 10))
        for index in range(3):
            modes.columnconfigure(index, weight=1, uniform="mode")
        self.mode_cards: dict[str, _ModeCard] = {}
        mode_specs = [
            ("A/B (open listening)", "Open A/B", "Play both takes as long as you like. Unscored — a good way to get familiar.", "UNSCORED"),
            ("Blind A/B preference", "Blind A/B", "Hear two randomised takes and pick the one you prefer.", "SCORED"),
            ("ABX", "ABX", "Hear A, B and a hidden X, then say which one X matches.", "SCORED"),
        ]
        for index, (value, title, description, tag) in enumerate(mode_specs):
            card = _ModeCard(modes, title, description, tag, value, self._on_mode_selected)
            card.grid(row=0, column=index, sticky="nsew", padx=(0 if index == 0 else 5, 0))
            self.mode_cards[value] = card
        self.listen_type_var = tk.StringVar(value="A/B (open listening)")
        self._refresh_mode_cards()

        trial = self._panel(c)
        trial.grid(row=3, column=0, sticky="ew", pady=(0, 10))
        self._panel_heading(trial, "Trial", "Your listening test")
        self.listen_trial_label = tk.Label(
            trial,
            text="No active trial. Choose a pair and a mode, then press New trial.",
            bg=COLORS["panel"], fg=COLORS["text"], font=(theme.FONT, 10),
            wraplength=820, justify="left",
        )
        self.listen_trial_label.pack(anchor="w", pady=(8, 10))
        transport = tk.Frame(trial, bg=COLORS["panel"])
        transport.pack(fill="x")
        self.listen_new_btn = ttk.Button(transport, text="New trial", style="Accent.TButton", command=self._new_listening_trial)
        self.listen_new_btn.pack(side="left", padx=(0, 14))
        self.transport_known = tk.Frame(transport, bg=COLORS["panel"])
        self.play_a_btn = ttk.Button(self.transport_known, text="▶ Play A", command=lambda: self._play_listening("A"))
        self.play_a_btn.pack(side="left", padx=2)
        self.play_b_btn = ttk.Button(self.transport_known, text="▶ Play B", command=lambda: self._play_listening("B"))
        self.play_b_btn.pack(side="left", padx=2)
        self.transport_x = tk.Frame(transport, bg=COLORS["panel"])
        self.play_x_btn = ttk.Button(self.transport_x, text="▶ Play X", command=lambda: self._play_listening("X"))
        self.play_x_btn.pack(side="left", padx=2)
        self.transport_blind = tk.Frame(transport, bg=COLORS["panel"])
        self.play_first_btn = ttk.Button(self.transport_blind, text="▶ Play first", command=lambda: self._play_listening("first"))
        self.play_first_btn.pack(side="left", padx=2)
        self.play_second_btn = ttk.Button(self.transport_blind, text="▶ Play second", command=lambda: self._play_listening("second"))
        self.play_second_btn.pack(side="left", padx=2)
        self.stop_btn = ttk.Button(transport, text="■ Stop", command=self._stop_playback)
        self.stop_btn.pack(side="left", padx=(12, 0))

        answer = tk.Frame(trial, bg=COLORS["panel"])
        answer.pack(fill="x", pady=(10, 0))
        tk.Label(answer, text="CONFIDENCE", bg=COLORS["panel"], fg=COLORS["accent"], font=(theme.FONT, 8, "bold")).pack(side="left", padx=(0, 6))
        self.confidence_var = tk.StringVar(value="3")
        ttk.Spinbox(answer, from_=1, to=5, width=4, textvariable=self.confidence_var).pack(side="left", padx=(0, 16))
        self.answer_ab = tk.Frame(answer, bg=COLORS["panel"])
        self.answer_a_btn = ttk.Button(self.answer_ab, text="X was A", command=lambda: self._submit_listening("A"))
        self.answer_a_btn.pack(side="left", padx=2)
        self.answer_b_btn = ttk.Button(self.answer_ab, text="X was B", command=lambda: self._submit_listening("B"))
        self.answer_b_btn.pack(side="left", padx=2)
        self.answer_pref = tk.Frame(answer, bg=COLORS["panel"])
        self.answer_first_btn = ttk.Button(self.answer_pref, text="Prefer first", command=lambda: self._submit_listening("first"))
        self.answer_first_btn.pack(side="left", padx=2)
        self.answer_second_btn = ttk.Button(self.answer_pref, text="Prefer second", command=lambda: self._submit_listening("second"))
        self.answer_second_btn.pack(side="left", padx=2)
        tk.Label(answer, text="1 = guessing · 5 = certain", bg=COLORS["panel"], fg=COLORS["faint"], font=(theme.FONT, 8)).pack(side="right")

        results = self._panel(c)
        results.grid(row=4, column=0, sticky="ew", pady=(0, 10))
        rhead = tk.Frame(results, bg=COLORS["panel"])
        rhead.pack(fill="x")
        tk.Label(rhead, text="SAVED RESULTS", bg=COLORS["panel"], fg=COLORS["accent"], font=(theme.FONT, 8, "bold")).pack(side="left")
        ttk.Button(rhead, text="Clear trials", style="Danger.TButton", command=self._clear_listening).pack(side="right")
        self.listen_result = tk.Text(
            results, height=9, wrap="word", bg=COLORS["panel_alt"], fg=COLORS["text"],
            relief="flat", highlightthickness=0, padx=12, pady=10, font=(theme.FONT, 10),
        )
        self.listen_result.pack(fill="x", pady=(8, 0))
        self.listen_result.configure(state="disabled")
        self._update_listening_controls()

    def _on_playback_mode_changed(self, key: str) -> None:
        self.listen_mode_var.set(key)
        self.playback_seg.set(key)
        self._on_listening_config_changed()

    def _on_mode_selected(self, value: str) -> None:
        self.listen_type_var.set(value)
        self._refresh_mode_cards()
        self._on_listening_config_changed()

    def _refresh_mode_cards(self) -> None:
        selected = self.listen_type_var.get()
        for value, card in self.mode_cards.items():
            card.set_selected(value == selected)

    # ------------------------------------------------------------- step 5
    def _build_report_step(self) -> None:
        c = self._add_step("report", "Not generated")
        c.columnconfigure(0, weight=1)

        head = tk.Frame(c, bg=COLORS["bg"])
        head.grid(row=0, column=0, sticky="ew", pady=(6, 12))
        self._heading(
            head, "Export the evidence",
            "A self-contained report with metadata, preprocessing, warnings, measurements, listening results, "
            "plain-English interpretation and limitations.",
            eyebrow="Step 5 · Report",
        ).grid(row=0, column=0, sticky="w")

        export = self._panel(c)
        export.grid(row=1, column=0, sticky="ew", pady=(0, 10))
        export.columnconfigure(0, weight=1)
        left = tk.Frame(export, bg=COLORS["panel"])
        left.grid(row=0, column=0, sticky="w")
        tk.Label(left, text="REPORT", bg=COLORS["panel"], fg=COLORS["accent"], font=(theme.FONT, 8, "bold")).pack(anchor="w")
        tk.Label(left, text="Ready when the analysis is", bg=COLORS["panel"], fg=COLORS["text"], font=(theme.DISPLAY, 17, "bold")).pack(anchor="w", pady=(2, 0))
        tk.Label(
            left, text="HTML opens in your browser. PDF is ready to print or share.",
            bg=COLORS["panel"], fg=COLORS["muted"], font=(theme.FONT, 9),
        ).pack(anchor="w", pady=(4, 0))
        self.report_status_var = tk.StringVar(value="Run the analysis first, then generate a report.")
        tk.Label(
            left, textvariable=self.report_status_var, bg=COLORS["panel"], fg=COLORS["muted"],
            font=(theme.FONT, 9), wraplength=560, justify="left",
        ).pack(anchor="w", pady=(8, 0))
        right = tk.Frame(export, bg=COLORS["panel"])
        right.grid(row=0, column=1, sticky="e")
        ttk.Button(right, text="Generate HTML", style="Accent.TButton", command=lambda: self._generate_report("html")).pack(fill="x")
        ttk.Button(right, text="Generate PDF", command=lambda: self._generate_report("pdf")).pack(fill="x", pady=(6, 0))
        open_row = tk.Frame(right, bg=COLORS["panel"])
        open_row.pack(fill="x", pady=(8, 0))
        ttk.Button(open_row, text="Open HTML", command=lambda: self._open_report("html")).pack(side="left")
        ttk.Button(open_row, text="Open PDF", command=lambda: self._open_report("pdf")).pack(side="left", padx=(4, 0))
        ttk.Button(right, text="Open reports folder", style="PanelLink.TButton", command=self._open_reports_folder).pack(anchor="e", pady=(6, 0))
        self.report_paths: dict[str, str] = {}

        sections = self._panel(c)
        sections.grid(row=2, column=0, sticky="ew", pady=(0, 10))
        self._panel_heading(sections, "Contents", "What the report includes")
        grid = tk.Frame(sections, bg=COLORS["panel"])
        grid.pack(fill="x", pady=(10, 0))
        grid.columnconfigure(0, weight=1)
        grid.columnconfigure(1, weight=1)
        bullets = [
            "Recording metadata and SHA-256 fingerprints",
            "Preprocessing steps and quality warnings",
            "Original-level output differences",
            "Loudness-matched tone and band comparison",
            "Harmonics, attack/decay, noise and hum",
            "Musical features and similarity descriptors",
            "Listening-test results, kept separate by mode",
            "Plain-English interpretation and confidence",
            "Limitations and scientific guardrails",
            "Settings recorded for reproducibility",
        ]
        for index, text in enumerate(bullets):
            tk.Label(
                grid, text=f"•  {text}", bg=COLORS["panel"], fg=COLORS["muted"],
                font=(theme.FONT, 9), anchor="w",
            ).grid(row=index // 2, column=index % 2, sticky="w", pady=2)

        preview = self._panel(c)
        preview.grid(row=3, column=0, sticky="ew", pady=(0, 10))
        self._panel_heading(preview, "Preview", "Report outline")
        self.report_preview = tk.Text(
            preview, height=10, wrap="word", bg=COLORS["panel_alt"], fg=COLORS["text"],
            relief="flat", highlightthickness=0, padx=12, pady=10, font=(theme.FONT, 10),
        )
        self.report_preview.pack(fill="x", pady=(8, 0))
        self.report_preview.configure(state="disabled")

    # ----------------------------------------------------------- utilities
    def _set_status(self, text: str) -> None:
        self.status_var.set(text)

    def _refresh_all(self) -> None:
        self._refresh_settings_form()
        self._refresh_recordings_table()
        self._refresh_preprocess_table()
        self._refresh_combos()
        self._refresh_dashboard()
        self._refresh_listening_result()
        self._refresh_report_preview()
        self._update_listening_controls()
        self._refresh_steps()

    def _on_project_name(self, _event=None) -> None:
        name = self.project_name_var.get().strip() or "Untitled audio comparison"
        self.project.name = name
        self._refresh_dashboard()

    def _selected_record(self) -> RecordingMeta | None:
        if not self._rec_selected_id:
            return None
        for rec in self.project.recordings:
            if rec.id == self._rec_selected_id:
                return rec
        return None

    def _select_record_id(self, rid: str) -> None:
        if rid not in self._rec_rows:
            return
        self._rec_selected_id = rid
        for key, row in self._rec_rows.items():
            row.set_selected(key == rid)
        self._on_recording_select()

    def _play_recording(self, rec: RecordingMeta) -> None:
        self._select_record_id(rec.id)
        self._play_selected()

    def _record_color(self, index: int) -> str:
        return PALETTE[index % len(PALETTE)]

    # ---------------------------------------------------------- recordings
    def _refresh_recordings_table(self) -> None:
        for child in self.rec_list.winfo_children():
            child.destroy()
        self._rec_rows = {}
        ids = [rec.id for rec in self.project.recordings]
        if self._rec_selected_id not in ids:
            reference = self.project.reference()
            self._rec_selected_id = reference.id if reference is not None else (ids[0] if ids else None)
        for index, rec in enumerate(self.project.recordings):
            row = _RecordingRow(
                self.rec_list, rec, self._record_color(index),
                rec.id == self._rec_selected_id, self._select_record_id, self._play_recording,
            )
            row.pack(fill="x", pady=(0, 6))
            self._rec_rows[rec.id] = row
        self.rec_count_label.configure(text=f"{len(ids)} of {MAX_RECORDINGS} added")
        if ids:
            self.rec_empty.grid_remove()
            self.rec_body.grid()
        else:
            self.rec_body.grid_remove()
            self.rec_empty.grid()
        self._refresh_combos()
        self._on_recording_select()
        self._refresh_steps()

    def _on_recording_select(self, _event=None) -> None:
        rec = self._selected_record()
        if rec is None:
            self.detail_title.configure(text="No take selected")
            self.detail_meta.configure(text="Add a recording to get started.")
            self.detail_badge.configure(text="", bg=COLORS["panel_alt"], fg=COLORS["muted"])
            for key in ("name", "description", "conditions"):
                self.detail_vars[key].set("")
            self.detail_vars["trim_start"].set("0.0")
            self.detail_vars["trim_end"].set("")
            self._draw_preview()
            return
        self.detail_vars["name"].set(rec.name)
        self.detail_vars["description"].set(rec.description)
        self.detail_vars["conditions"].set(rec.conditions)
        self.detail_vars["trim_start"].set(f"{rec.trim_start_s:g}")
        self.detail_vars["trim_end"].set("" if rec.trim_end_s is None else f"{rec.trim_end_s:g}")
        end_text = "end" if rec.trim_end_s is None else f"{rec.trim_end_s:g} s"
        self.detail_title.configure(text=rec.name)
        self.detail_meta.configure(
            text=f"{rec.original_format} · {rec.sample_rate} Hz · {rec.channels} ch · "
                 f"{rec.duration_s:.2f} s · trim {rec.trim_start_s:g}–{end_text}"
        )
        if rec.is_reference:
            self.detail_badge.configure(text="REFERENCE", bg=COLORS["accent"], fg=COLORS["accent_text"])
        else:
            self.detail_badge.configure(text="TAKE", bg=COLORS["panel_alt"], fg=COLORS["muted"])
        self._draw_preview()

    def _envelope_preview(self, rec: RecordingMeta) -> tuple[np.ndarray, np.ndarray] | None:
        path = rec.stored_path or rec.source_path
        if not path or not Path(path).exists():
            return None
        try:
            loaded = load_audio(path)
        except Exception:
            return None
        mono = np.mean(loaded.samples, axis=1) if loaded.samples.ndim == 2 else loaded.samples
        if len(mono) == 0:
            return None
        bins = 900
        edges = np.linspace(0, len(mono), bins + 1, dtype=int)
        lows = np.zeros(bins)
        highs = np.zeros(bins)
        for i in range(bins):
            seg = mono[edges[i]:max(edges[i] + 1, edges[i + 1])]
            if len(seg):
                lows[i] = float(np.min(seg))
                highs[i] = float(np.max(seg))
        return lows, highs

    def _draw_preview(self) -> None:
        canvas = self.preview_canvas
        canvas.delete("all")
        w = max(200, canvas.winfo_width())
        h = max(90, canvas.winfo_height())
        rec = self._selected_record()
        if rec is None:
            canvas.create_text(w / 2, h / 2, text="Select a take to preview its waveform.", fill=COLORS["muted"])
            return
        if rec.id not in self._preview_cache:
            env = self._envelope_preview(rec)
            if env is None:
                canvas.create_text(w / 2, h / 2, text="Preview unavailable (file missing).", fill=COLORS["muted"])
                return
            self._preview_cache[rec.id] = env
        lows, highs = self._preview_cache[rec.id]
        left, top, right, bottom = 16, 14, w - 16, h - 14
        canvas.create_line(left, (top + bottom) / 2, right, (top + bottom) / 2, fill=COLORS["border"])
        bins = len(lows)
        for i in range(bins):
            if bins > (right - left):
                if i % max(1, bins // (right - left)) != 0:
                    continue
            x = left + (i / max(1, bins - 1)) * (right - left)
            y1 = (top + bottom) / 2 - highs[i] * (bottom - top) / 2
            y2 = (top + bottom) / 2 - lows[i] * (bottom - top) / 2
            canvas.create_line(x, max(top, y1), x, min(bottom, y2), fill=COLORS["accent"])
        dur = rec.duration_s or 1.0
        start = max(0.0, min(rec.trim_start_s or 0.0, dur))
        end = dur if rec.trim_end_s is None else max(start, min(rec.trim_end_s, dur))
        if end < dur or start > 0:
            x1 = left + start / dur * (right - left)
            x2 = left + end / dur * (right - left)
            canvas.create_rectangle(x1, top, x2, bottom, outline=COLORS["copper"], width=2)
        canvas.create_text(left, top, text="full waveform", fill=COLORS["muted"], anchor="nw", font=(theme.FONT, 8))
        canvas.create_text(right, bottom, text=f"{dur:.2f} s", fill=COLORS["muted"], anchor="se", font=(theme.FONT, 8))

    def _add_files(self) -> None:
        patterns = " ".join(f"*{ext}" for ext in SUPPORTED_EXTENSIONS)
        paths = filedialog.askopenfilenames(
            title="Add recordings for comparison",
            filetypes=[("Audio files", patterns), ("All files", "*.*")],
        )
        if not paths:
            return
        remaining = MAX_RECORDINGS - len(self.project.recordings)
        if remaining <= 0:
            messagebox.showwarning("Recording limit", f"A comparison project supports at most {MAX_RECORDINGS} recordings. Remove one before adding more.")
            return
        errors = []
        added = 0
        for raw in paths:
            if added >= remaining:
                errors.append(f"{Path(raw).name}: skipped — project limit of {MAX_RECORDINGS} recordings reached")
                continue
            try:
                stored, digest, size = store_original(raw, self.store.directory)
                loaded = load_audio(stored)
                info = loaded.metadata
                stem = Path(raw).stem
                name = stem
                n = 2
                existing = {r.name for r in self.project.recordings}
                while name in existing:
                    name = f"{stem} ({n})"
                    n += 1
                rec = RecordingMeta(
                    id=uuid.uuid4().hex[:12],
                    name=name,
                    source_path=str(Path(raw).resolve()),
                    stored_path=str(stored),
                    description="",
                    conditions="",
                    original_format=str(info.get("format", Path(raw).suffix.lstrip(".").upper())),
                    sample_rate=int(info.get("sample_rate", loaded.sample_rate)),
                    channels=int(info.get("channels", loaded.samples.shape[1] if loaded.samples.ndim == 2 else 1)),
                    frames=int(info.get("frames", len(loaded.samples))),
                    duration_s=float(info.get("duration_s", len(loaded.samples) / max(1, loaded.sample_rate))),
                    subtype=str(info.get("subtype", "")),
                    file_size=int(size),
                    sha256=digest,
                    color=self._record_color(len(self.project.recordings)),
                )
                self.project.recordings.append(rec)
                added += 1
            except (AudioLoadError, OSError, ValueError) as exc:
                errors.append(f"{Path(raw).name}: {exc}")
        if added and not any(r.is_reference for r in self.project.recordings):
            self.project.recordings[-1].is_reference = True
        self._invalidate_analysis("Recordings changed — run Analyse recordings again.")
        self._refresh_all()
        if added:
            self._select_record_id(self.project.recordings[-1].id)
        if errors:
            messagebox.showwarning("Some files could not be added", "\n".join(errors))
        self._set_status(f"Added {added} recording(s). {len(self.project.recordings)} total.")

    def _apply_details(self) -> None:
        rec = self._selected_record()
        if rec is None:
            messagebox.showinfo("Audio compare", "Select a recording first.")
            return
        old_trim = (rec.trim_start_s, rec.trim_end_s)
        name = self.detail_vars["name"].get().strip() or rec.name
        try:
            start = float(self.detail_vars["trim_start"].get().strip() or "0")
            end_text = self.detail_vars["trim_end"].get().strip()
            end = None if end_text == "" else float(end_text)
        except ValueError:
            messagebox.showerror("Invalid trim", "Trim values must be numbers in seconds (or blank for end).")
            return
        if start < 0 or (end is not None and end <= start):
            messagebox.showerror("Invalid trim", "Trim start must be >= 0 and trim end must be greater than start.")
            return
        if end is not None and rec.duration_s and end > rec.duration_s + 0.01:
            messagebox.showerror("Invalid trim", f"Trim end ({end:.3f} s) is beyond the recording duration ({rec.duration_s:.3f} s).")
            return
        rec.name = name
        rec.description = self.detail_vars["description"].get().strip()
        rec.conditions = self.detail_vars["conditions"].get().strip()
        rec.trim_start_s = max(0.0, start)
        rec.trim_end_s = end
        if (rec.trim_start_s, rec.trim_end_s) != old_trim:
            self._invalidate_analysis("Trim changed — run Analyse recordings again.")
        self._refresh_all()
        self._set_status("Recording details updated.")

    def _set_reference(self) -> None:
        rec = self._selected_record()
        if rec is None:
            messagebox.showinfo("Audio compare", "Select the recording you want to use as reference.")
            return
        self.project.set_reference(rec.id)
        self._refresh_all()
        if self.analyses:
            self._recompute_comparisons()
        self._set_status(f"Reference set to {rec.name}.")

    def _play_selected(self) -> None:
        rec = self._selected_record()
        if rec is None:
            messagebox.showinfo("Audio compare", "Select a recording to play.")
            return
        path = rec.stored_path or rec.source_path
        try:
            loaded = load_audio(path)
        except Exception as exc:
            messagebox.showerror("Playback", str(exc))
            return
        samples = loaded.samples
        if samples.ndim == 2 and samples.shape[1] > 2:
            samples = samples[:, :2]
        sr = loaded.sample_rate
        i0 = max(0, int(rec.trim_start_s * sr))
        i1 = len(samples) if rec.trim_end_s is None else min(len(samples), int(rec.trim_end_s * sr))
        samples = samples[i0:i1]
        try:
            self.player.play(samples, sr)
            self._set_status(f"Playing {rec.name} (original-level source, trimmed).")
        except PlaybackError as exc:
            messagebox.showerror("Playback", str(exc))

    def _stop_playback(self) -> None:
        self.player.stop()
        self._set_status("Playback stopped.")

    def _remove_selected(self) -> None:
        rec = self._selected_record()
        if rec is None:
            return
        if not messagebox.askyesno("Remove recording", f"Remove '{rec.name}' from this project?\nThe original file on disk is not deleted."):
            return
        self.project.recordings = [r for r in self.project.recordings if r.id != rec.id]
        if self.project.recordings and not any(r.is_reference for r in self.project.recordings):
            self.project.recordings[0].is_reference = True
        self._invalidate_analysis("Recording removed — run Analyse recordings again.")
        self._refresh_all()
        self._set_status("Recording removed from project.")

    def _clear_all(self) -> None:
        if not self.project.recordings:
            return
        if not messagebox.askyesno("Clear audio compare project", "Remove all recordings, analysis results and listening trials from this project?\nOriginal files on disk are not deleted."):
            return
        seed = self.project.name
        self.project = ProjectState(name=seed if seed != "Untitled audio comparison" else "Untitled audio comparison")
        self.project.settings = PreprocessSettings()
        self._invalidate_analysis("Project cleared.")
        self._preview_cache.clear()
        self.listen_result.configure(state="normal")
        self.listen_result.delete("1.0", "end")
        self.listen_result.configure(state="disabled")
        self.active_listening = None
        self.report_paths = {}
        self.report_status_var.set("Run the analysis first, then generate a report.")
        self.report_preview.configure(state="normal")
        self.report_preview.delete("1.0", "end")
        self.report_preview.configure(state="disabled")
        self._refresh_all()
        self._set_status("Project cleared.")

    # --------------------------------------------------------- settings etc.
    def _read_settings_form(self) -> PreprocessSettings | None:
        current = self.project.settings
        values: dict[str, object] = {}
        try:
            values["target_sample_rate"] = int(float(self.settings_vars["target_sample_rate"].get()))
            values["mains_frequency"] = float(self.settings_vars["mains_frequency"].get())
            values["active_threshold_db"] = float(self.settings_vars["active_threshold_db"].get())
            values["silence_floor_db"] = float(self.settings_vars["silence_floor_db"].get())
            values["frame_ms"] = float(self.settings_vars["frame_ms"].get())
            values["hop_ms"] = float(self.settings_vars["hop_ms"].get())
            values["fft_size"] = int(float(self.settings_vars["fft_size"].get()))
            values["max_analysis_frames"] = int(float(self.settings_vars["max_analysis_frames"].get()))
            values["onset_rise_db"] = float(self.settings_vars["onset_rise_db"].get())
            values["onset_min_gap_s"] = float(self.settings_vars["onset_min_gap_s"].get())
            values["f0_min_hz"] = float(self.settings_vars["f0_min_hz"].get())
            values["f0_max_hz"] = float(self.settings_vars["f0_max_hz"].get())
            values["harmonic_count"] = int(float(self.settings_vars["harmonic_count"].get()))
            values["hum_harmonics_count"] = int(float(self.settings_vars["hum_harmonics_count"].get()))
            values["alignment_max_seconds"] = float(self.settings_vars["alignment_max_seconds"].get())
            values["alignment_min_correlation"] = float(self.settings_vars["alignment_min_correlation"].get())
            values["dtw_max_frames"] = int(float(self.settings_vars["dtw_max_frames"].get()))
            values["highpass_hz"] = float(self.settings_vars["highpass_hz"].get())
            values["lowpass_hz"] = float(self.settings_vars["lowpass_hz"].get())
            raw = self.settings_vars["band_edges_hz"].get().replace(";", ",")
            edges = sorted({float(x.strip()) for x in raw.split(",") if x.strip()})
            if len(edges) < 2 or edges[0] <= 0:
                raise ValueError("Band edges need at least two positive numbers.")
            values["band_edges_hz"] = edges
        except (ValueError, KeyError) as exc:
            messagebox.showerror("Invalid settings", f"Could not parse settings: {exc}")
            return None
        if not (8000 <= int(values["target_sample_rate"]) <= 192000):
            messagebox.showerror("Invalid settings", "Target sample rate must be between 8000 and 192000 Hz.")
            return None
        if values["mains_frequency"] not in (50.0, 60.0):
            messagebox.showerror("Invalid settings", "Mains frequency must be 50 or 60 Hz.")
            return None
        if values["frame_ms"] <= 0 or values["hop_ms"] <= 0 or values["fft_size"] < 512 or values["fft_size"] > 32768:
            messagebox.showerror("Invalid settings", "Frame/hop must be positive and FFT size between 512 and 32768.")
            return None
        if values["highpass_hz"] < 0 or values["lowpass_hz"] < 0:
            messagebox.showerror("Invalid settings", "Filter frequencies must be >= 0 (0 disables).")
            return None
        if values["highpass_hz"] > 0 and values["lowpass_hz"] > 0 and values["highpass_hz"] >= values["lowpass_hz"]:
            messagebox.showerror("Invalid settings", "High-pass must be below low-pass when both are enabled.")
            return None
        if values["onset_rise_db"] <= 0 or values["onset_min_gap_s"] < 0:
            messagebox.showerror("Invalid settings", "Onset rise must be > 0 dB and onset min gap >= 0 s.")
            return None
        if values["f0_min_hz"] <= 0 or values["f0_max_hz"] <= values["f0_min_hz"]:
            messagebox.showerror("Invalid settings", "F0 minimum must be > 0 and F0 maximum must exceed F0 minimum.")
            return None
        if not (2 <= values["harmonic_count"] <= 32):
            messagebox.showerror("Invalid settings", "Harmonic count must be between 2 and 32.")
            return None
        if not (1 <= values["hum_harmonics_count"] <= 16):
            messagebox.showerror("Invalid settings", "Hum harmonics count must be between 1 and 16.")
            return None
        if not (16 <= values["dtw_max_frames"] <= 600):
            messagebox.showerror("Invalid settings", "DTW max frames must be between 16 and 600.")
            return None
        values["fft_size"] = min(32768, max(512, int(values["fft_size"])))
        values["max_analysis_frames"] = max(16, min(2000, int(values["max_analysis_frames"])))
        new_settings = PreprocessSettings(**values)
        return new_settings

    def _refresh_settings_form(self) -> None:
        s = self.project.settings
        mapping = {
            "target_sample_rate": f"{s.target_sample_rate}", "mains_frequency": f"{s.mains_frequency:g}",
            "active_threshold_db": f"{s.active_threshold_db:g}", "silence_floor_db": f"{s.silence_floor_db:g}",
            "frame_ms": f"{s.frame_ms:g}", "hop_ms": f"{s.hop_ms:g}", "fft_size": f"{s.fft_size}",
            "max_analysis_frames": f"{s.max_analysis_frames}", "onset_rise_db": f"{s.onset_rise_db:g}",
            "onset_min_gap_s": f"{s.onset_min_gap_s:g}", "f0_min_hz": f"{s.f0_min_hz:g}", "f0_max_hz": f"{s.f0_max_hz:g}",
            "harmonic_count": f"{s.harmonic_count}", "hum_harmonics_count": f"{s.hum_harmonics_count}",
            "alignment_max_seconds": f"{s.alignment_max_seconds:g}",
            "alignment_min_correlation": f"{s.alignment_min_correlation:g}", "dtw_max_frames": f"{s.dtw_max_frames}",
            "highpass_hz": f"{s.highpass_hz:g}",
            "lowpass_hz": f"{s.lowpass_hz:g}", "band_edges_hz": ",".join(f"{v:g}" for v in s.band_edges_hz),
        }
        for key, val in mapping.items():
            if key in self.settings_vars:
                self.settings_vars[key].set(val)
        self._update_settings_summary()

    # ------------------------------------------------------------ analysis
    def _invalidate_analysis(self, message: str) -> None:
        self.analyses = {}
        self.pair_results = []
        self.interpretations = {}
        self.selected_pair_index = None
        self._pair_labels = []
        self.pair_combo.configure(values=[])
        self.pair_var.set("")
        self.listen_pair_combo.configure(values=[])
        self.listen_pair_var.set("")
        self.active_listening = None
        self._listening_trial_active = False
        self._spectrogram_cache.clear()
        self.selected_region = None
        self.view_range = (0.0, 1.0)
        self._drag_start_px = None
        self._drag_region = None
        if hasattr(self, "region_var"):
            self.region_var.set("Selected time region: none (drag on a time chart to select one).")
        if hasattr(self, "analysis_progress"):
            self.analysis_progress.stop()
            self.analysis_progress.pack_forget()
        self.analysis_status_var.set(message)
        self._clear_compare_views()
        self._clear_preprocess_rows()
        if hasattr(self, "_step_buttons"):
            self._refresh_steps()

    def _clear_preprocess_rows(self) -> None:
        for child in self.quality_list.winfo_children():
            child.destroy()
        self.warnings_text.configure(state="normal")
        self.warnings_text.delete("1.0", "end")
        self.warnings_text.configure(state="disabled")

    def _clear_compare_views(self) -> None:
        for widget in (self.compare_summary,):
            widget.configure(state="normal")
            widget.delete("1.0", "end")
            widget.configure(state="disabled")
        for item in self.metrics_tree.get_children():
            self.metrics_tree.delete(item)
        for item in self.band_tree.get_children():
            self.band_tree.delete(item)
        self._all_metric_rows = []
        for label in self.verdict_values.values():
            label.configure(text="—")
        for label in self.verdict_notes.values():
            label.configure(text="")
        for child in self.findings_list.winfo_children():
            child.destroy()
        self.pair_confidence.configure(text="", bg=COLORS["panel_alt"], fg=COLORS["muted"])
        self.pair_a_name.configure(text="Take A")
        self.pair_b_name.configure(text="Take B")
        self.pair_a_meta.configure(text="")
        self.pair_b_meta.configure(text="")
        for dot in (self.pair_a_dot, self.pair_b_dot):
            dot.delete("all")
        for canvas in self.chart_canvases.values():
            canvas.delete("all")
        if hasattr(self, "detail_canvas"):
            self.detail_canvas.delete("all")
            self._detail_photo = None
            self._detail_plot_box = None
            self._detail_time_axis = None
            self._redraw_detail()
            self._update_trim_buttons()

    def _start_analysis(self) -> None:
        if self._analysis_running:
            return
        if not self.project.recordings:
            messagebox.showinfo("Audio compare", "Add recordings first.")
            return
        if len(self.project.recordings) < 2:
            messagebox.showwarning("Audio compare", "Add at least two recordings to compare.")
            return
        new_settings = self._read_settings_form()
        if new_settings is None:
            return
        self.project.settings = new_settings
        self._invalidate_analysis("Analysing…")
        self._analysis_running = True
        self._analysis_generation += 1
        generation = self._analysis_generation
        self.analyse_button.configure(state="disabled")
        self.analysis_status_var.set("Analysing recordings in background…")
        self.analysis_progress.pack(side="left", padx=(12, 0))
        self.analysis_progress.start(12)
        self._refresh_steps()
        recordings = [RecordingMeta.from_dict(r.to_dict()) for r in self.project.recordings]
        reference = None
        for r, rec in zip(self.project.recordings, recordings):
            if r.is_reference:
                reference = rec
                break
        if reference is None and recordings:
            recordings[0].is_reference = True
            reference = recordings[0]
        reference_id = reference.id if reference else None

        def worker():
            try:
                analyses = {}
                for idx, rec in enumerate(recordings):
                    self._analysis_queue.put(("progress", f"Preprocessing {idx + 1}/{len(recordings)}: {rec.name}"))
                    path = rec.stored_path or rec.source_path
                    loaded = load_audio(path)
                    prepared = prepare_audio(loaded.samples, loaded.sample_rate, rec, new_settings)
                    self._analysis_queue.put(("progress", f"Extracting features {idx + 1}/{len(recordings)}: {rec.name}"))
                    features = extract_features(prepared, new_settings)
                    # Use the live metadata object so name/description edits are reflected immediately.
                    live = next((r for r in self.project.recordings if r.id == rec.id), rec)
                    analyses[rec.id] = {"meta": live, "prepared": prepared, "features": features}
                self._analysis_queue.put(("progress", "Comparing pairs…"))
                pairs = compare_all_pairs(analyses, new_settings, reference_id)
                interps = {}
                for i, pair in enumerate(pairs):
                    context = attach_pair_context(pair, analyses)
                    interps[i] = interpret_pair(context)
                self._analysis_queue.put(("done", (generation, analyses, pairs, interps)))
            except Exception as exc:  # send error to UI thread
                self._analysis_queue.put(("error", (generation, str(exc))))

        threading.Thread(target=worker, daemon=True).start()
        self.after(120, self._poll_analysis_queue)

    def _poll_analysis_queue(self) -> None:
        try:
            while True:
                kind, payload = self._analysis_queue.get_nowait()
                if kind == "progress":
                    self.analysis_status_var.set(str(payload))
                    self._set_status(str(payload))
                elif kind == "done":
                    generation, analyses, pairs, interps = payload
                    if generation != self._analysis_generation:
                        continue
                    self.analyses = analyses
                    self.pair_results = pairs
                    self.interpretations = interps
                    self._analysis_running = False
                    self.analysis_progress.stop()
                    self.analysis_progress.pack_forget()
                    self.analyse_button.configure(state="normal")
                    self.analysis_status_var.set(f"Analysis complete for {len(analyses)} recording(s), {len(pairs)} pair(s).")
                    self._refresh_preprocess_table()
                    self._refresh_combos()
                    self._select_default_pair()
                    self._refresh_dashboard()
                    self._refresh_report_preview()
                    self._update_listening_controls()
                    self._refresh_steps()
                    self._set_status("Analysis complete. Review the comparison, then run a listening test.")
                    return
                elif kind == "error":
                    generation, message = payload
                    if generation != self._analysis_generation:
                        continue
                    self._analysis_running = False
                    self.analysis_progress.stop()
                    self.analysis_progress.pack_forget()
                    self.analyse_button.configure(state="normal")
                    self.analysis_status_var.set("Analysis failed.")
                    self._set_status("Analysis failed.")
                    messagebox.showerror("Analysis failed", message)
                    return
        except Empty:
            pass
        if self._analysis_running:
            self.after(120, self._poll_analysis_queue)

    def _refresh_preprocess_table(self) -> None:
        for child in self.quality_list.winfo_children():
            child.destroy()
        warning_lines: list[str] = []
        for rec in self.project.recordings:
            a = self.analyses.get(rec.id)
            card = tk.Frame(
                self.quality_list, bg=COLORS["panel_alt"], highlightthickness=1,
                highlightbackground=COLORS["border_soft"], padx=12, pady=8,
            )
            card.pack(fill="x", pady=(0, 6))
            head = tk.Frame(card, bg=COLORS["panel_alt"])
            head.pack(fill="x")
            dot = tk.Canvas(head, width=10, height=10, bg=COLORS["panel_alt"], highlightthickness=0)
            dot.create_oval(1, 1, 9, 9, fill=rec.color, outline="")
            dot.pack(side="left", padx=(0, 8))
            tk.Label(
                head, text=rec.name, bg=COLORS["panel_alt"], fg=COLORS["text"],
                font=(theme.FONT, 10, "bold"),
            ).pack(side="left")
            if not a:
                tk.Label(
                    head, text="NOT ANALYSED", bg=COLORS["panel"], fg=COLORS["muted"],
                    font=(theme.FONT, 7, "bold"), padx=7, pady=2,
                ).pack(side="right")
                tk.Label(
                    card, text="Run the analysis to check this take.",
                    bg=COLORS["panel_alt"], fg=COLORS["faint"], font=(theme.FONT, 9),
                ).pack(anchor="w", pady=(4, 0))
                continue
            prep = a["prepared"]
            info = prep.info
            warnings = prep.warnings + a["features"].get("warnings", [])
            warnings = list(dict.fromkeys(warnings))
            for w in warnings:
                warning_lines.append(f"{rec.name}: {w}")
            tone, tone_bg = status_colors("warn" if warnings else "pass")
            tk.Label(
                head, text="CHECK" if warnings else "OK", bg=tone_bg, fg=tone,
                font=(theme.FONT, 7, "bold"), padx=7, pady=2,
            ).pack(side="right")
            metrics = (
                f"Peak {info.get('peak_dbfs', 0):.1f} dBFS   ·   RMS {info.get('rms_dbfs', 0):.1f} dBFS   ·   "
                f"LUFS {info.get('lufs', 0):.1f}   ·   Silence {prep.segmentation.get('silence_pct', 0):.0f}%   ·   "
                f"DC {info.get('dc_offset_max', 0):.4f}   ·   Clipping {info.get('clipping_pct', 0):.2f}%"
            )
            tk.Label(
                card, text=metrics, bg=COLORS["panel_alt"], fg=COLORS["muted"],
                font=(theme.MONO, 8), justify="left",
            ).pack(anchor="w", pady=(5, 0))
            if warnings:
                tk.Label(
                    card, text=" · ".join(warnings)[:200], bg=COLORS["panel_alt"], fg=COLORS["yellow"],
                    font=(theme.FONT, 8), wraplength=760, justify="left",
                ).pack(anchor="w", pady=(3, 0))
        self.quality_count_label.configure(text=f"{len(self.analyses)} of {len(self.project.recordings)} analysed")
        if not self.project.recordings:
            self.quality_hint.configure(text="Add recordings first, then run the analysis.")
        elif not self.analyses:
            self.quality_hint.configure(text="Run the analysis to see level, loudness, silence and clipping checks.")
        else:
            self.quality_hint.configure(text="Level, loudness, silence and clipping checks for each take.")
        self.warnings_text.configure(state="normal")
        self.warnings_text.delete("1.0", "end")
        if warning_lines:
            self.warnings_text.insert("1.0", "\n".join(warning_lines))
        else:
            self.warnings_text.insert(
                "1.0",
                "No recording-quality warnings raised by preprocessing." if self.analyses
                else "Run the analysis to see quality warnings.",
            )
        self.warnings_text.configure(state="disabled")

    def _refresh_combos(self) -> None:
        names = [r.name for r in self.project.recordings]
        labels = []
        self._pair_labels = []
        for pair in self.pair_results:
            label = f"{pair['a_name']}  ↔  {pair['b_name']}"
            labels.append(label)
            names_pair = label
            self._pair_labels.append(names_pair)
        self.pair_combo.configure(values=labels)
        self.listen_pair_combo.configure(values=labels)
        if labels:
            if self.pair_var.get() not in labels:
                self.pair_var.set(labels[0] if self.selected_pair_index is None else labels[min(self.selected_pair_index, len(labels) - 1)])
            if self.listen_pair_var.get() not in labels:
                self.listen_pair_var.set(labels[0])
        else:
            self.pair_var.set("")
            self.listen_pair_var.set("")

    def _select_default_pair(self) -> None:
        if not self.pair_results:
            self.selected_pair_index = None
            self._clear_compare_views()
            return
        ref = self.project.reference()
        idx = 0
        if ref is not None:
            for i, pair in enumerate(self.pair_results):
                if ref.id in (pair["a_id"], pair["b_id"]):
                    idx = i
                    break
        self.selected_pair_index = idx
        label = self._pair_labels[idx] if idx < len(self._pair_labels) else ""
        self.pair_var.set(label)
        self._show_pair(idx)

    def _on_pair_selected(self, _event=None) -> None:
        try:
            idx = self._pair_labels.index(self.pair_var.get())
        except ValueError:
            return
        self.selected_pair_index = idx
        self._show_pair(idx)

    def _recompute_comparisons(self) -> None:
        if not self.analyses:
            messagebox.showinfo("Audio compare", "Run the analysis first.")
            return
        ref = self.project.reference()
        ref_id = ref.id if ref else None
        # Update stored meta references to live objects and names.
        for rid, a in self.analyses.items():
            live = next((r for r in self.project.recordings if r.id == rid), None)
            if live is not None:
                a["meta"] = live
        self.pair_results = compare_all_pairs(self.analyses, self.project.settings, ref_id)
        self.interpretations = {}
        for i, pair in enumerate(self.pair_results):
            self.interpretations[i] = interpret_pair(attach_pair_context(pair, self.analyses))
        self._refresh_combos()
        self._select_default_pair()
        self._refresh_dashboard()
        self._refresh_report_preview()
        self._set_status(f"Recomputed {len(self.pair_results)} pair(s) using the selected reference.")

    # ------------------------------------------------------------- compare
    def _current_pair(self) -> dict | None:
        if self.selected_pair_index is None or self.selected_pair_index >= len(self.pair_results):
            return None
        return self.pair_results[self.selected_pair_index]

    def _show_pair(self, index: int) -> None:
        if index < 0 or index >= len(self.pair_results):
            self.selected_pair_index = None
            self._clear_compare_views()
            return
        pair = self.pair_results[index]
        context = attach_pair_context(pair, self.analyses)
        interp = self.interpretations.get(index) or interpret_pair(context)
        self.interpretations[index] = interp
        lines = [interp["summary"]]
        if interp["warnings"]:
            lines.append("Warnings: " + " | ".join(interp["warnings"]))
        aligned = pair.get("alignment", {})
        lines.append(
            f"Alignment: lag {((aligned.get('lag_s') or 0.0) * 1000):+.1f} ms, correlation {aligned.get('correlation', 0.0):.3f}, "
            f"duration ratio {aligned.get('duration_ratio', 0.0):.2f}, comparable performance: {'yes' if aligned.get('comparable_performance') else 'no'}."
        )
        self.compare_summary.configure(state="normal")
        self.compare_summary.delete("1.0", "end")
        self.compare_summary.insert("1.0", "\n".join(lines))
        self.compare_summary.configure(state="disabled")

        # Pair header: names, colours, metadata and confidence.
        a_meta = self.analyses[pair["a_id"]]["meta"]
        b_meta = self.analyses[pair["b_id"]]["meta"]
        self.pair_a_name.configure(text=pair["a_name"])
        self.pair_b_name.configure(text=pair["b_name"])
        self.pair_a_meta.configure(text=f"{a_meta.original_format} · {a_meta.sample_rate} Hz · {a_meta.duration_s:.2f} s")
        self.pair_b_meta.configure(text=f"{b_meta.original_format} · {b_meta.sample_rate} Hz · {b_meta.duration_s:.2f} s")
        self.pair_a_dot.delete("all")
        self.pair_a_dot.create_oval(2, 2, 10, 10, fill=a_meta.color, outline="")
        self.pair_b_dot.delete("all")
        self.pair_b_dot.create_oval(2, 2, 10, 10, fill=b_meta.color, outline="")
        confidence = str(interp.get("confidence", "—"))
        tone, tone_bg = status_colors({"High": "pass", "Medium": "warn", "Low": "fail"}.get(confidence, "running"))
        self.pair_confidence.configure(text=f"{confidence.upper()} CONFIDENCE", bg=tone_bg, fg=tone)

        # Verdict cards.
        orig = pair["original"]
        matched = pair["matched"]
        self.verdict_values["overall"].configure(text=self._fmt_cell(pair.get("composite_distance"), 2))
        self.verdict_notes["overall"].configure(text="Unitless composite distance · lower = closer")
        shape = matched["tone"].get("spectral_shape_diff_db")
        self.verdict_values["tone"].configure(
            text="—" if shape is None else f"{abs(float(shape)):.2f} dB"
        )
        self.verdict_notes["tone"].configure(text="Mean spectral-shape difference, loudness matched")
        rms = orig["levels"].get("rms_diff_db")
        if rms is None:
            self.verdict_values["level"].configure(text="—")
            self.verdict_notes["level"].configure(text="RMS difference unavailable")
        else:
            self.verdict_values["level"].configure(text=f"{float(rms):+.1f} dB")
            louder = pair["a_name"] if float(rms) > 0 else pair["b_name"]
            self.verdict_notes["level"].configure(text=f"{louder} is louder at the original level")
        self.verdict_values["confidence"].configure(text=confidence, fg=tone)
        reason = str(interp.get("confidence_reason", ""))
        if len(reason) > 110:
            reason = reason[:110].rsplit(" ", 1)[0].rstrip(" ,.;:") + "…"
        self.verdict_notes["confidence"].configure(text=reason)

        # Plain-language findings.
        for child in self.findings_list.winfo_children():
            child.destroy()
        findings = interp.get("findings", [])[:4]
        if not findings:
            tk.Label(
                self.findings_list,
                text="No differences above the reporting thresholds. These takes measure very close.",
                bg=COLORS["panel"], fg=COLORS["muted"], font=(theme.FONT, 9),
            ).pack(anchor="w")
        for finding in findings:
            row = tk.Frame(self.findings_list, bg=COLORS["panel_alt"], padx=12, pady=8)
            row.pack(fill="x", pady=(0, 5))
            top_row = tk.Frame(row, bg=COLORS["panel_alt"])
            top_row.pack(fill="x")
            tk.Label(
                top_row, text=str(finding.get("category", "")).upper(), bg=COLORS["panel_alt"],
                fg=COLORS["accent"], font=(theme.FONT, 7, "bold"),
            ).pack(side="left")
            tk.Label(
                top_row, text=str(finding.get("what", "")), bg=COLORS["panel_alt"],
                fg=COLORS["text"], font=(theme.FONT, 10, "bold"),
            ).pack(side="left", padx=(8, 0))
            tk.Label(
                row, text=str(finding.get("amount", "")), bg=COLORS["panel_alt"],
                fg=COLORS["muted"], font=(theme.FONT, 9), wraplength=820, justify="left",
            ).pack(anchor="w", pady=(2, 0))

        # Metrics tree: original-level and matched kept explicit.
        self._all_metric_rows = []
        a = pair["a_id"]
        b = pair["b_id"]
        fa = self.analyses[a]["features"]
        fb = self.analyses[b]["features"]
        rows = [
            ("RMS (dBFS)", fa["signal"]["rms_dbfs"], fb["signal"]["rms_dbfs"], orig["levels"].get("rms_diff_db"), "original"),
            ("Peak (dBFS)", fa["signal"]["peak_dbfs"], fb["signal"]["peak_dbfs"], orig["levels"].get("peak_diff_db"), "original"),
            ("Integrated LUFS", fa["signal"]["lufs"], fb["signal"]["lufs"], orig["levels"].get("lufs_diff_db"), "original"),
            ("Crest (dB)", fa["signal"]["crest_db"], fb["signal"]["crest_db"], orig["levels"].get("crest_diff_db"), "original"),
            ("Dynamic range (dB)", fa["signal"]["dynamic_range_db"], fb["signal"]["dynamic_range_db"], orig["levels"].get("dynamic_range_diff_db"), "original"),
            ("Spectral shape diff (dB)", "", "", matched["tone"].get("spectral_shape_diff_db"), "matched"),
            ("Log-spectral distance (dB)", "", "", matched["tone"].get("log_spectral_distance_db"), "matched"),
            ("Centroid (Hz)", fa["spectral"]["centroid_hz"], fb["spectral"]["centroid_hz"], matched["tone"].get("centroid_diff_hz"), "matched"),
            ("Centroid diff %", "", "", matched["tone"].get("centroid_diff_pct"), "matched"),
            ("MFCC distance", "", "", matched.get("mfcc_distance"), "matched"),
            ("Chroma cosine", "", "", matched.get("chroma_similarity"), "matched"),
            ("DTW distance", "", "", matched.get("dtw_distance"), "matched"),
            ("Noise floor (dBFS)", matched["noise"].get("a_noise_floor_dbfs"), matched["noise"].get("b_noise_floor_dbfs"), matched["noise"].get("noise_floor_diff_db"), "matched"),
            ("Broadband noise (dBFS)", matched["noise"].get("a_broadband_noise_dbfs"), matched["noise"].get("b_broadband_noise_dbfs"), matched["noise"].get("broadband_noise_diff_db"), "matched"),
            ("SNR (dB)", matched["noise"].get("a_snr_db"), matched["noise"].get("b_snr_db"), matched["noise"].get("snr_diff_db"), "matched"),
            ("Hum (dBFS)", matched["noise"].get("a_hum_dbfs"), matched["noise"].get("b_hum_dbfs"), matched["noise"].get("hum_diff_db"), "matched"),
            ("Hum prominence (dB)", matched["noise"].get("a_hum_prominence_db"), matched["noise"].get("b_hum_prominence_db"), matched["noise"].get("hum_prominence_diff_db"), "matched"),
            ("THD (%)", matched["harmonic"].get("a_thd_pct"), matched["harmonic"].get("b_thd_pct"), matched["harmonic"].get("thd_pct_diff"), "matched"),
            ("THD+N (%)", matched["harmonic"].get("a_thd_plus_n_pct"), matched["harmonic"].get("b_thd_plus_n_pct"), matched["harmonic"].get("thd_plus_n_pct_diff"), "matched"),
            ("IMD (%)", matched["harmonic"].get("a_imd_pct"), matched["harmonic"].get("b_imd_pct"), matched["harmonic"].get("imd_pct_diff"), "matched"),
            ("Attack time (ms)", None if matched["envelope"].get("a_attack_time_s") is None else matched["envelope"]["a_attack_time_s"] * 1000,
             None if matched["envelope"].get("b_attack_time_s") is None else matched["envelope"]["b_attack_time_s"] * 1000,
             None if matched["envelope"].get("attack_time_diff_s") is None else matched["envelope"]["attack_time_diff_s"] * 1000, "matched"),
            ("Attack slope (dB/s)", matched["envelope"].get("a_attack_slope_db_s"), matched["envelope"].get("b_attack_slope_db_s"), matched["envelope"].get("attack_slope_diff_db_s"), "matched"),
            ("Decay time (s)", matched["envelope"].get("a_decay_time_s"), matched["envelope"].get("b_decay_time_s"), matched["envelope"].get("decay_time_diff_s"), "matched"),
            ("Sustain level (dBFS)", matched["envelope"].get("a_sustain_level_db"), matched["envelope"].get("b_sustain_level_db"), matched["envelope"].get("sustain_level_diff_db"), "matched"),
            ("Release time (s)", matched["envelope"].get("a_release_time_s"), matched["envelope"].get("b_release_time_s"), matched["envelope"].get("release_time_diff_s"), "matched"),
            ("Stereo layout", "stereo" if fa.get("stereo", {}).get("available") else "mono",
             "stereo" if fb.get("stereo", {}).get("available") else "mono", None, "per recording"),
            ("Stereo balance L-R (dB)", fa.get("stereo", {}).get("channel_balance_db"), fb.get("stereo", {}).get("channel_balance_db"), None, "per recording"),
            ("Stereo width (side/mid)", fa.get("stereo", {}).get("stereo_width"), fb.get("stereo", {}).get("stereo_width"), None, "per recording"),
            ("Waveform corr", "", "", orig["waveform"].get("correlation"), "original"),
            ("Composite distance", "", "", pair.get("composite_distance"), "matched"),
        ]
        self._all_metric_rows = rows
        self._metrics_show_all = False
        self.metrics_toggle_btn.configure(text="Show all")
        self._fill_metrics_tree()
        for item in self.band_tree.get_children():
            self.band_tree.delete(item)
        for band in matched["tone"].get("bands", []) or []:
            self.band_tree.insert("", "end", values=(
                f"{band.get('lo_hz'):g}-{band.get('hi_hz'):g}", self._fmt_cell(band.get("a_power_dbfs"), 2), self._fmt_cell(band.get("a_relative_pct"), 2),
                self._fmt_cell(band.get("b_power_dbfs"), 2), self._fmt_cell(band.get("b_relative_pct"), 2),
                self._fmt_cell(band.get("diff_db"), 2), self._fmt_cell(band.get("diff_relative_pct"), 2),
            ))
        for key in self.chart_canvases:
            self._redraw_chart(key)
        self.view_range = (0.0, 1.0)
        self.selected_region = None
        self._drag_start_px = None
        self._drag_region = None
        if hasattr(self, "region_var"):
            self.region_var.set("Selected time region: none (drag on a time chart to select one).")
        self._update_trim_buttons()
        self._redraw_detail()
        self._update_listening_controls()

    @staticmethod
    def _fmt_cell(value, digits: int = 2) -> str:
        if value is None:
            return "—"
        try:
            v = float(value)
            if not math.isfinite(v):
                return "—"
            return f"{v:.{digits}f}"
        except (TypeError, ValueError):
            return str(value)

    def _canvas_dims(self, canvas: tk.Canvas, default_w: int = 420, default_h: int = 180) -> tuple[int, int]:
        w = canvas.winfo_width()
        h = canvas.winfo_height()
        if w <= 1:
            w = default_w
        if h <= 1:
            h = default_h
        return w, h

    def _draw_chart_axes(self, canvas: tk.Canvas, w: int, h: int, left: int, top: int, right: int, bottom: int) -> None:
        canvas.create_rectangle(left, top, right, bottom, outline=COLORS["border"])
        for frac in (0.25, 0.5, 0.75):
            y = top + frac * (bottom - top)
            canvas.create_line(left, y, right, y, fill=COLORS["border_soft"])

    def _redraw_chart(self, key: str) -> None:
        canvas = self.chart_canvases.get(key)
        if canvas is None:
            return
        canvas.delete("all")
        pair = self._current_pair()
        w, h = self._canvas_dims(canvas)
        if pair is None:
            canvas.create_text(w / 2, h / 2, text="Run analysis and select a pair.", fill=COLORS["muted"])
            return
        a = self.analyses[pair["a_id"]]
        b = self.analyses[pair["b_id"]]
        left, top, right, bottom = 42, 22, w - 12, h - 26
        self._draw_chart_axes(canvas, w, h, left, top, right, bottom)
        color_a, color_b = COLORS["accent"], "#6fb3d9"

        if key == "wave":
            pa, pb = a["prepared"], b["prepared"]
            ma, mb = pa.mono, pb.mono
            peak = max(float(np.max(np.abs(ma))) if len(ma) else 0.0, float(np.max(np.abs(mb))) if len(mb) else 0.0, 1e-6)
            bins = max(40, min(500, right - left))
            for mono, color in ((ma, color_a), (mb, color_b)):
                if len(mono) == 0:
                    continue
                edges = np.linspace(0, len(mono), bins + 1, dtype=int)
                for i in range(bins):
                    seg = mono[edges[i]:max(edges[i] + 1, edges[i + 1])]
                    if len(seg) == 0:
                        continue
                    x = left + (i / max(1, bins - 1)) * (right - left)
                    lo = float(np.min(seg)) / peak
                    hi = float(np.max(seg)) / peak
                    y1 = (top + bottom) / 2 - max(-1.0, min(1.0, hi)) * (bottom - top) / 2
                    y2 = (top + bottom) / 2 - max(-1.0, min(1.0, lo)) * (bottom - top) / 2
                    canvas.create_line(x, y1, x, max(y2, y1 + 0.5), fill=color)
            canvas.create_text(left + 6, top + 4, text="±peak (A/B shared scale)", fill=COLORS["muted"], anchor="nw", font=(theme.FONT, 8))

        elif key == "spec":
            grid = np.geomspace(20.0, 20000.0, 260)
            curves = []
            for feat in (a["features"], b["features"]):
                freqs = np.asarray(feat["arrays"]["freqs_hz"], dtype=np.float64)
                psd_db = np.asarray(feat["arrays"]["psd_db"], dtype=np.float64)
                mask = (freqs > 0) & np.isfinite(psd_db)
                if np.sum(mask) >= 2:
                    curves.append(np.interp(np.log10(grid), np.log10(freqs[mask]), psd_db[mask]))
                else:
                    curves.append(np.full(len(grid), np.nan))
            valid = np.isfinite(curves[0]) & np.isfinite(curves[1])
            if np.any(valid):
                lo = float(np.percentile(np.concatenate([curves[0][valid], curves[1][valid]]), 2)) - 2
                hi = float(np.percentile(np.concatenate([curves[0][valid], curves[1][valid]]), 99)) + 2
                for freq in (50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000):
                    x = left + (math.log10(freq) - math.log10(20)) / (math.log10(20000) - math.log10(20)) * (right - left)
                    canvas.create_line(x, top, x, bottom, fill=COLORS["border_soft"])
                    canvas.create_text(x, bottom + 9, text=f"{freq:g}", fill=COLORS["muted"], font=(theme.FONT, 7))
                for curve, color in ((curves[0], color_a), (curves[1], color_b)):
                    pts = []
                    for freq, val in zip(grid, curve):
                        if not math.isfinite(float(val)):
                            continue
                        x = left + (math.log10(freq) - math.log10(20)) / (math.log10(20000) - math.log10(20)) * (right - left)
                        y = bottom - (float(val) - lo) / max(1e-9, hi - lo) * (bottom - top)
                        pts.extend((x, y))
                    if len(pts) >= 4:
                        canvas.create_line(*pts, fill=color, width=2)
                canvas.create_text(left + 4, top + 4, text=f"PSD dB (power)  {hi:.0f}…{lo:.0f}", fill=COLORS["muted"], anchor="nw", font=(theme.FONT, 8))

        elif key == "bands":
            bands = pair["matched"]["tone"].get("bands", []) or []
            vals = [band.get("diff_db") for band in bands]
            finite = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
            if finite:
                limit = max(2.0, max(abs(v) for v in finite) * 1.15)
                zero_y = (top + bottom) / 2
                slot = (right - left) / max(1, len(vals))
                for i, (band, val) in enumerate(zip(bands, vals)):
                    cx = left + slot * (i + 0.5)
                    label = f"{band.get('lo_hz'):g}-{band.get('hi_hz'):g}"
                    canvas.create_text(cx, bottom + 9, text=label, fill=COLORS["muted"], font=(theme.FONT, 7))
                    if val is None or not math.isfinite(float(val)):
                        continue
                    v = max(-limit, min(limit, float(val)))
                    y = bottom - (v + limit) / (2 * limit) * (bottom - top)
                    bw = min(28, slot * 0.55)
                    if v >= 0:
                        canvas.create_rectangle(cx - bw / 2, y, cx + bw / 2, zero_y, fill=color_a, outline="")
                        canvas.create_text(cx, y - 8, text=f"{v:+.1f}", fill=COLORS["text"], font=(theme.FONT, 7))
                    else:
                        canvas.create_rectangle(cx - bw / 2, zero_y, cx + bw / 2, y, fill=color_b, outline="")
                        canvas.create_text(cx, y + 8, text=f"{v:+.1f}", fill=COLORS["text"], font=(theme.FONT, 7))
                canvas.create_line(left, zero_y, right, zero_y, fill=COLORS["ink"] if "ink" in COLORS else COLORS["text"], width=1)
                canvas.create_text(left + 4, top + 4, text="A − B (dB), loudness matched", fill=COLORS["muted"], anchor="nw", font=(theme.FONT, 8))

        elif key == "env":
            env_a = a["features"]["arrays"]
            env_b = b["features"]["arrays"]
            ta = np.asarray(env_a["env_times_s"], dtype=np.float64)
            ea = np.asarray(env_a["env_db"], dtype=np.float64)
            tb = np.asarray(env_b["env_times_s"], dtype=np.float64)
            eb = np.asarray(env_b["env_db"], dtype=np.float64)
            valid = np.concatenate([ea[np.isfinite(ea)], eb[np.isfinite(eb)]])
            if len(valid):
                lo = float(np.percentile(valid, 2)) - 2
                hi = float(np.percentile(valid, 99)) + 2
                max_t = max(float(ta[-1]) if len(ta) else 0.0, float(tb[-1]) if len(tb) else 0.0, 1e-6)
                for times, env, color in ((ta, ea, color_a), (tb, eb, color_b)):
                    if len(times) < 2:
                        continue
                    idx = np.linspace(0, len(times) - 1, min(len(times), max(2, right - left))).round().astype(int)
                    pts = []
                    for i in idx:
                        x = left + float(times[i]) / max_t * (right - left)
                        y = bottom - (float(env[i]) - lo) / max(1e-9, hi - lo) * (bottom - top)
                        pts.extend((x, y))
                    canvas.create_line(*pts, fill=color, width=2)
                canvas.create_text(left + 4, top + 4, text=f"RMS dBFS  {hi:.0f}…{lo:.0f}", fill=COLORS["muted"], anchor="nw", font=(theme.FONT, 8))
                canvas.create_text(right - 2, bottom + 9, text=f"{max_t:.1f} s", fill=COLORS["muted"], anchor="e", font=(theme.FONT, 7))

        # tiny legend
        canvas.create_line(right - 102, top + 8, right - 82, top + 8, fill=color_a, width=2)
        canvas.create_text(right - 78, top + 8, text="A", fill=COLORS["muted"], anchor="w", font=(theme.FONT, 8))
        canvas.create_line(right - 46, top + 8, right - 26, top + 8, fill=color_b, width=2)
        canvas.create_text(right - 22, top + 8, text="B", fill=COLORS["muted"], anchor="w", font=(theme.FONT, 8))

    # ------------------------------------------ interactive detailed views
    def _detail_key(self) -> str:
        mapping = dict(DETAIL_CHARTS)
        return mapping.get(self.detail_chart_var.get(), "wave")

    def _on_detail_chart_changed(self, _event=None) -> None:
        self.detail_chart_key = self._detail_key()
        self.view_range = (0.0, 1.0)
        self.selected_region = None
        self._drag_start_px = None
        self._drag_region = None
        self.region_var.set("Selected time region: none (drag on waveform, RMS, envelope, centroid or spectrogram).")
        self._update_trim_buttons()
        self._redraw_detail()

    def _update_trim_buttons(self) -> None:
        enabled = bool(self.selected_region and self._current_pair() is not None and self.analyses)
        state = "normal" if enabled else "disabled"
        self.trim_a_btn.configure(state=state)
        self.trim_b_btn.configure(state=state)

    def _reset_detail_view(self) -> None:
        self.view_range = (0.0, 1.0)
        self._redraw_detail()

    def _zoom_detail(self, factor: float) -> None:
        key = self.detail_chart_key
        if key in DETAIL_FIXED:
            return
        a, b = self.view_range
        span = b - a
        center = (a + b) / 2.0
        new_span = max(0.01, min(1.0, span * factor))
        new_a = max(0.0, min(1.0 - new_span, center - new_span / 2.0))
        self.view_range = (new_a, new_a + new_span)
        self._redraw_detail()

    def _pan_detail(self, direction: int) -> None:
        key = self.detail_chart_key
        if key in DETAIL_FIXED:
            return
        a, b = self.view_range
        span = b - a
        new_a = max(0.0, min(1.0 - span, a + direction * span * 0.18))
        self.view_range = (new_a, new_a + span)
        self._redraw_detail()

    def _on_detail_wheel(self, event, direction: int | None = None) -> str:
        key = self.detail_chart_key
        if key in DETAIL_FIXED:
            return "break"
        if direction is None:
            direction = 1 if getattr(event, "delta", 0) > 0 else -1
        factor = 0.8 if direction > 0 else 1.25
        a, b = self.view_range
        span = b - a
        xfrac = 0.5
        if self._detail_plot_box is not None:
            left, _top, right, _bottom = self._detail_plot_box
            if right > left:
                xfrac = max(0.0, min(1.0, (float(event.x) - left) / float(right - left)))
        cursor_pos = a + xfrac * span
        new_span = max(0.01, min(1.0, span * factor))
        new_a = cursor_pos - xfrac * new_span
        new_a = max(0.0, min(1.0 - new_span, new_a))
        self.view_range = (new_a, new_a + new_span)
        self._redraw_detail()
        return "break"

    def _time_from_x(self, x: float) -> float | None:
        axis = self._detail_time_axis
        if axis is None:
            return None
        full_end, a, b, left, right = axis
        if right <= left:
            return None
        frac = max(0.0, min(1.0, (float(x) - left) / float(right - left)))
        return float(full_end * (a + frac * (b - a)))

    def _x_from_time(self, t: float) -> float | None:
        axis = self._detail_time_axis
        if axis is None:
            return None
        full_end, a, b, left, right = axis
        if full_end <= 0:
            return None
        denom = b - a
        if denom <= 0:
            return None
        frac = (t / full_end - a) / denom
        return float(left + frac * (right - left))

    def _on_detail_press(self, event) -> None:
        if self.detail_chart_key not in DETAIL_TIMED or self._current_pair() is None:
            return
        box = self._detail_plot_box
        if box is None or not (box[0] <= event.x <= box[2] and box[1] <= event.y <= box[3]):
            return
        t = self._time_from_x(event.x)
        if t is None:
            return
        self._drag_start_px = float(event.x)
        self._drag_start_time = t
        self._drag_region = (t, t)
        self._redraw_detail()

    def _on_detail_drag(self, event) -> None:
        if self._drag_start_px is None or self.detail_chart_key not in DETAIL_TIMED:
            return
        box = self._detail_plot_box
        if box is None:
            return
        x = max(box[0], min(box[2], float(event.x)))
        t = self._time_from_x(x)
        start = getattr(self, "_drag_start_time", None)
        if t is None or start is None:
            return
        self._drag_region = (min(start, t), max(start, t))
        self._redraw_detail()

    def _on_detail_release(self, event) -> None:
        if self._drag_start_px is None:
            return
        start_px = self._drag_start_px
        region = self._drag_region
        self._drag_start_px = None
        self._drag_region = None
        if self.detail_chart_key in DETAIL_TIMED and region and abs(float(event.x) - start_px) >= 4 and (region[1] - region[0]) > 0.005:
            self.selected_region = region
            self.region_var.set(
                f"Selected time region: {region[0]:.3f} s to {region[1]:.3f} s ({region[1] - region[0]:.3f} s). "
                "Use trim buttons or inspect the zoomed view."
            )
        self._update_trim_buttons()
        self._redraw_detail()

    def _apply_region_trim(self, which: str) -> None:
        pair = self._current_pair()
        if pair is None or self.selected_region is None:
            return
        rid = pair["a_id"] if which == "a" else pair["b_id"]
        analysis = self.analyses.get(rid)
        if analysis is None:
            return
        rec = analysis["meta"]
        start, end = self.selected_region
        dur = rec.duration_s or analysis["prepared"].duration_s
        end = min(float(end), float(dur))
        start = max(0.0, min(float(start), end))
        if end <= start:
            return
        if not messagebox.askyesno(
            "Trim recording",
            f"Set {rec.name} trim to {start:.3f}-{end:.3f} s?\n"
            "The analysis will need to be re-run after changing the trim region.",
        ):
            return
        rec.trim_start_s = start
        rec.trim_end_s = end
        self._invalidate_analysis(f"Trim updated for {rec.name}; run Analyse recordings again.")
        self._refresh_all()
        self._go_step("analyse")
        self._set_status(f"Trim set to {start:.3f}-{end:.3f} s for {rec.name}. Re-run analysis.")

    def _spectrogram_for(self, rid: str, prepared) -> dict:
        key = (rid, 2048, 56)
        cached = self._spectrogram_cache.get(key)
        if cached is not None:
            return cached
        mono = np.asarray(prepared.mono, dtype=np.float64)
        sr = prepared.sample_rate
        n = len(mono)
        n_fft = 2048
        n_bands = 56
        max_frames = 180
        if n == 0:
            result = {"times": np.array([0.0]), "db": np.full((1, n_bands), -120.0), "fmin": 20.0, "fmax": 20000.0}
            return result
        starts = np.linspace(0, max(0, n - n_fft), min(max_frames, max(2, n // max(1, n_fft // 2) + 1))).astype(int)
        if len(starts) == 0:
            starts = np.array([0])
        frames = np.zeros((len(starts), n_fft), dtype=np.float64)
        for i, st in enumerate(starts):
            seg = mono[st:st + n_fft]
            frames[i, :len(seg)] = seg
        win = np.hanning(n_fft + 1)[:-1]
        spec = np.fft.rfft(frames * win[None, :], axis=1)
        power = (spec.real ** 2 + spec.imag ** 2) / max(float(np.sum(win * win)), 1e-12)
        if power.shape[1] > 2:
            power[:, 1:-1] *= 2.0
        freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
        fmax = min(20000.0, sr / 2.0)
        fmin = 20.0
        edges = np.geomspace(fmin, fmax, n_bands + 1)
        matrix = np.full((len(starts), n_bands), -120.0)
        for b in range(n_bands):
            mask = (freqs >= edges[b]) & (freqs < edges[b + 1])
            if np.any(mask):
                p = np.sum(power[:, mask], axis=1)
                matrix[:, b] = 10.0 * np.log10(np.maximum(p, 1e-12))
        result = {
            "times": starts / float(sr),
            "db": matrix,
            "fmin": fmin,
            "fmax": fmax,
            "bands": n_bands,
        }
        self._spectrogram_cache[key] = result
        return result

    @staticmethod
    def _rgb_matrix(values: np.ndarray, lo: float, hi: float) -> np.ndarray:
        norm = np.clip((np.asarray(values, dtype=np.float64) - lo) / max(hi - lo, 1e-9), 0.0, 1.0)
        stops = np.array([0.0, 0.33, 0.66, 1.0])
        colors = np.array([[12, 18, 38], [25, 74, 124], [224, 168, 63], [232, 78, 48]], dtype=np.float64)
        rgb = np.empty(norm.shape + (3,), dtype=np.uint8)
        for ch in range(3):
            rgb[..., ch] = np.interp(norm, stops, colors[:, ch]).astype(np.uint8)
        return rgb

    @staticmethod
    def _photo_from_pil(img: Image.Image):
        buf = BytesIO()
        img.save(buf, format="PNG")
        encoded = base64.b64encode(buf.getvalue()).decode("ascii")
        return tk.PhotoImage(data=encoded, format="png")

    def _draw_selection_overlay(self, canvas: tk.Canvas, plotbox: tuple[int, int, int, int]) -> None:
        if self.detail_chart_key not in DETAIL_TIMED:
            return
        region = self._drag_region or self.selected_region
        if not region or self._detail_time_axis is None:
            return
        x1 = self._x_from_time(region[0])
        x2 = self._x_from_time(region[1])
        if x1 is None or x2 is None:
            return
        left, top, right, bottom = plotbox
        x1 = max(left, min(right, x1))
        x2 = max(left, min(right, x2))
        if abs(x2 - x1) < 1:
            return
        canvas.create_rectangle(min(x1, x2), top, max(x1, x2), bottom, outline=COLORS["accent"], width=2, dash=(4, 2))

    def _on_detail_canvas_resize(self, _event=None) -> None:
        self._redraw_detail()

    def _redraw_detail(self) -> None:
        canvas = getattr(self, "detail_canvas", None)
        if canvas is None:
            return
        canvas.delete("all")
        self._detail_photo = None
        self._detail_plot_box = None
        self._detail_time_axis = None
        try:
            canvas.configure(cursor="crosshair" if self.detail_chart_key in DETAIL_TIMED else "arrow")
        except Exception:
            pass
        pair = self._current_pair()
        w = canvas.winfo_width()
        h = canvas.winfo_height()
        if w <= 1:
            w = 900
        if h <= 1:
            h = 330
        if pair is None or not self.analyses:
            canvas.create_text(w / 2, h / 2, text="Run analysis and select a pair to explore detailed views.", fill=COLORS["muted"], font=(theme.FONT, 10))
            return
        key = self.detail_chart_key
        a = self.analyses.get(pair["a_id"])
        b = self.analyses.get(pair["b_id"])
        if a is None or b is None:
            return
        left, top, right, bottom = 58, 36, w - 18, h - 38
        self._detail_plot_box = (left, top, right, bottom)
        self._detail_photo = [] if key == "spectrogram" else None

        if key == "matrix":
            self._draw_matrix_detail(canvas, w, h, left, top, right, bottom)
            return
        if key == "heatmap":
            self._draw_heatmap_detail(canvas, w, h, left, top, right, bottom)
            return
        if key in ("bands", "harmonics"):
            self._draw_bar_detail(canvas, key, pair, a, b, w, h, left, top, right, bottom)
            return

        self._draw_detail_axes_base(canvas, w, h, left, top, right, bottom, key, pair, a, b)
        self._draw_selection_overlay(canvas, (left, top, right, bottom))

    def _plot_curve(self, canvas, xs, ys, xmap, ymap, color: str, width: int = 2, max_points: int = 1000) -> None:
        xarr = np.asarray(xs, dtype=np.float64)
        yarr = np.asarray(ys, dtype=np.float64)
        if len(xarr) == 0 or len(yarr) != len(xarr):
            return
        finite = np.isfinite(xarr) & np.isfinite(yarr)
        if not np.any(finite):
            return
        xarr = xarr[finite]
        yarr = yarr[finite]
        if len(xarr) > max_points:
            idx = np.linspace(0, len(xarr) - 1, max_points).round().astype(int)
            xarr = xarr[idx]
            yarr = yarr[idx]
        pts: list[float] = []
        for xv, yv in zip(xarr, yarr):
            px = xmap(float(xv))
            if px is None or not math.isfinite(px):
                continue
            if px < self._detail_plot_box[0] - 12 or px > self._detail_plot_box[2] + 12:
                if len(pts) >= 4:
                    canvas.create_line(*pts, fill=color, width=width)
                pts = []
                continue
            py = ymap(float(yv))
            pts.extend((px, py))
        if len(pts) >= 4:
            canvas.create_line(*pts, fill=color, width=width)

    @staticmethod
    def _detail_colors() -> tuple[str, str]:
        return COLORS["accent"], "#6fb3d9"

    def _detail_legend(self, canvas: tk.Canvas, right: int, top: int) -> None:
        ca, cb = self._detail_colors()
        canvas.create_line(right - 112, top + 10, right - 92, top + 10, fill=ca, width=2)
        canvas.create_text(right - 88, top + 10, text="A", fill=COLORS["muted"], anchor="w", font=(theme.FONT, 8))
        canvas.create_line(right - 58, top + 10, right - 38, top + 10, fill=cb, width=2)
        canvas.create_text(right - 34, top + 10, text="B", fill=COLORS["muted"], anchor="w", font=(theme.FONT, 8))

    def _draw_detail_axes_base(self, canvas: tk.Canvas, w: int, h: int, left: int, top: int, right: int, bottom: int, key: str, pair: dict, a: dict, b: dict) -> None:
        ca, cb = self._detail_colors()
        canvas.create_rectangle(left, top, right, bottom, outline=COLORS["border"])
        title_font = (theme.FONT, 10, "bold")
        small_font = (theme.FONT, 8)
        if key == "spectrogram":
            self._draw_spectrogram_detail(canvas, w, h, left, top, right, bottom, pair, a, b)
            return
        if key in DETAIL_TIMED:
            if key == "wave":
                max_t = max(a["prepared"].duration_s, b["prepared"].duration_s, 1e-6)
            elif key == "centroid":
                ta = a["features"]["arrays"].get("selected_frame_times_s", [])
                tb = b["features"]["arrays"].get("selected_frame_times_s", [])
                max_t = max(float(ta[-1]) if len(ta) else 0.0, float(tb[-1]) if len(tb) else 0.0, a["prepared"].duration_s, b["prepared"].duration_s)
            else:
                ta = a["features"]["arrays"].get("env_times_s", [])
                tb = b["features"]["arrays"].get("env_times_s", [])
                max_t = max(float(ta[-1]) if len(ta) else 0.0, float(tb[-1]) if len(tb) else 0.0, 1e-6)
            max_t = float(max_t)
            va, vb = self.view_range
            t0, t1 = max_t * va, max_t * vb
            self._detail_time_axis = (max_t, va, vb, left, right)
            for frac in (0.25, 0.5, 0.75):
                y = top + frac * (bottom - top)
                canvas.create_line(left, y, right, y, fill=COLORS["border_soft"])
            for i in range(6):
                frac = i / 5.0
                x = left + frac * (right - left)
                t = t0 + frac * (t1 - t0)
                canvas.create_line(x, top, x, bottom, fill=COLORS["border_soft"])
                canvas.create_text(x, bottom + 10, text=f"{t:.2f}s" if max_t >= 3 else f"{t:.2f}s", fill=COLORS["muted"], font=small_font)
            if key == "wave":
                canvas.create_text(left, 14, text="Waveform overlay (full files, auto-scaled to shared peak; drag to select time region)", fill=COLORS["text"], anchor="w", font=title_font)
                pa, pb = a["prepared"], b["prepared"]
                peak = max(
                    float(np.max(np.abs(pa.mono))) if len(pa.mono) else 0.0,
                    float(np.max(np.abs(pb.mono))) if len(pb.mono) else 0.0,
                    1e-6,
                )
                canvas.create_text(8, top, text=f"+{peak:.3f}", fill=COLORS["muted"], anchor="w", font=small_font)
                canvas.create_text(8, bottom, text=f"-{peak:.3f}", fill=COLORS["muted"], anchor="w", font=small_font)
                canvas.create_line(left, (top + bottom) / 2, right, (top + bottom) / 2, fill=COLORS["border"])
                for prep, color in ((pa, ca), (pb, cb)):
                    sr = prep.sample_rate
                    mono = prep.mono
                    n = len(mono)
                    if n == 0 or sr <= 0:
                        continue
                    step_px = 2
                    for px in range(int(left) + 1, int(right), step_px):
                        frac0 = (px - left) / max(1.0, right - left)
                        frac1 = (px + step_px - left) / max(1.0, right - left)
                        ta_ = t0 + frac0 * (t1 - t0)
                        tb_ = t0 + frac1 * (t1 - t0)
                        i0 = max(0, min(n, int(ta_ * sr)))
                        i1 = max(i0 + 1, min(n, int(tb_ * sr)))
                        if i0 >= n or i1 <= i0:
                            continue
                        seg = mono[i0:i1]
                        if len(seg) == 0:
                            continue
                        lo = float(np.min(seg)) / peak
                        hi = float(np.max(seg)) / peak
                        yc = (top + bottom) / 2
                        y1 = yc - max(-1.0, min(1.0, hi)) * (bottom - top) / 2 * 0.95
                        y2 = yc - max(-1.0, min(1.0, lo)) * (bottom - top) / 2 * 0.95
                        canvas.create_line(px, y1, px, max(y2, y1 + 0.4), fill=color)
                self._detail_legend(canvas, right, top)
                return

            if key in ("rms", "env", "attackdecay"):
                if key == "rms":
                    title = "RMS over time (original-level analysis copy; drag to select region)"
                elif key == "env":
                    title = "Short-time RMS envelope with active threshold (dBFS; drag to select region)"
                else:
                    title = "Attack / decay note envelope with detected segments (RMS dBFS; drag to select region)"
                canvas.create_text(left, 14, text=title, fill=COLORS["text"], anchor="w", font=title_font)
                series = []
                for feat, color in ((a["features"], ca), (b["features"], cb)):
                    arr = feat["arrays"]
                    t = np.asarray(arr.get("env_times_s", []), dtype=np.float64)
                    e = np.asarray(arr.get("env_db", []), dtype=np.float64)
                    mask = (t >= t0) & (t <= t1) & np.isfinite(e)
                    series.append((t, e, mask, color))
                visible_vals = np.concatenate([e[m] for _, e, m, _ in series if np.any(m)]) if any(np.any(m) for _, _, m, _ in series) else np.array([])
                if len(visible_vals) == 0:
                    canvas.create_text((left + right) / 2, (top + bottom) / 2, text="No envelope data in this range.", fill=COLORS["muted"])
                    return
                lo = float(np.percentile(visible_vals, 2)) - 2.0
                hi = float(np.percentile(visible_vals, 99)) + 2.0

                def xmap(tv: float) -> float:
                    return left + (tv - t0) / max(t1 - t0, 1e-9) * (right - left)

                def ymap(yv: float) -> float:
                    return bottom - (yv - lo) / max(hi - lo, 1e-9) * (bottom - top)

                canvas.create_text(8, top, text=f"{hi:.0f}", fill=COLORS["muted"], anchor="w", font=small_font)
                canvas.create_text(8, bottom, text=f"{lo:.0f}", fill=COLORS["muted"], anchor="w", font=small_font)
                if key == "env":
                    for res, color in ((a["prepared"], ca), (b["prepared"], cb)):
                        th = res.segmentation.get("active_threshold_db")
                        if th is None:
                            continue
                        y = ymap(float(th))
                        if top <= y <= bottom:
                            canvas.create_line(left, y, right, y, fill=color, dash=(3, 3))
                            canvas.create_text(left + 4, y - 8, text=f"active threshold {th:.0f} dBFS", fill=COLORS["muted"], anchor="w", font=small_font)
                for t, e, mask, color in series:
                    self._plot_curve(canvas, t[mask], e[mask], xmap, ymap, color)
                if key == "attackdecay":
                    for offset, (feat, color) in enumerate(((a["features"], ca), (b["features"], cb))):
                        for seg in feat.get("segmentation", {}).get("segments", []) or []:
                            try:
                                s0 = float(seg.get("start_s"))
                                s1 = float(seg.get("end_s"))
                            except (TypeError, ValueError):
                                continue
                            s0 = max(t0, min(t1, s0))
                            s1 = max(t0, min(t1, s1))
                            if s1 <= s0:
                                continue
                            x0 = xmap(s0)
                            x1 = xmap(s1)
                            canvas.create_rectangle(x0, top, x1, bottom, outline=color, dash=(2, 2))
                            canvas.create_text(
                                x0 + 2, top + 16 + offset * 13,
                                text=f"{'A' if offset == 0 else 'B'} {seg.get('label', '')}",
                                fill=color, anchor="nw", font=small_font,
                            )
                self._detail_legend(canvas, right, top)
                return

            if key == "centroid":
                canvas.create_text(left, 14, text="Spectral centroid over time (Hz; drag to select time region)", fill=COLORS["text"], anchor="w", font=title_font)
                series = []
                for feat, color in ((a["features"], ca), (b["features"], cb)):
                    arr = feat["arrays"]
                    t = np.asarray(arr.get("selected_frame_times_s", []), dtype=np.float64)
                    vals = arr.get("centroid_over_time_hz", [])
                    y = np.asarray([np.nan if v is None else float(v) for v in vals], dtype=np.float64)
                    mask = (t >= t0) & (t <= t1) & np.isfinite(y) if len(t) == len(y) else np.zeros(0, dtype=bool)
                    if len(t) == len(y):
                        series.append((t, y, mask, color))
                visible = np.concatenate([y[m] for _, y, m, _ in series if np.any(m)]) if any(np.any(m) for _, _, m, _ in series) else np.array([])
                if len(visible) == 0:
                    canvas.create_text((left + right) / 2, (top + bottom) / 2, text="No centroid-over-time data detected.", fill=COLORS["muted"])
                    return
                lo = float(np.percentile(visible, 2)) * 0.9
                hi = float(np.percentile(visible, 98)) * 1.1
                lo = max(0.0, lo)
                if hi <= lo:
                    hi = lo + 1.0

                def xmap_c(tv: float) -> float:
                    return left + (tv - t0) / max(t1 - t0, 1e-9) * (right - left)

                def ymap_c(yv: float) -> float:
                    return bottom - (yv - lo) / max(hi - lo, 1e-9) * (bottom - top)

                canvas.create_text(8, top, text=f"{hi:.0f}", fill=COLORS["muted"], anchor="w", font=small_font)
                canvas.create_text(8, bottom, text=f"{lo:.0f}", fill=COLORS["muted"], anchor="w", font=small_font)
                for t, y, mask, color in series:
                    self._plot_curve(canvas, t[mask], y[mask], xmap_c, ymap_c, color)
                self._detail_legend(canvas, right, top)
                return

        # Frequency-domain line charts (spectrum/PSD or noise floor).
        nyq = min(20000.0, min(a["prepared"].sample_rate, b["prepared"].sample_rate) / 2.0)
        fmin = 20.0
        lmin, lmax = math.log10(fmin), math.log10(max(nyq, 25.0))
        va, vb = self.view_range
        vlo = lmin + va * (lmax - lmin)
        vhi = lmin + vb * (lmax - lmin)
        self._detail_time_axis = None

        def xmap_f(fv: float) -> float | None:
            if fv <= 0:
                return None
            lv = math.log10(fv)
            if lv < vlo - 0.02 or lv > vhi + 0.02:
                return None
            return left + (lv - vlo) / max(vhi - vlo, 1e-9) * (right - left)

        for frac in (0.25, 0.5, 0.75):
            y = top + frac * (bottom - top)
            canvas.create_line(left, y, right, y, fill=COLORS["border_soft"])
        for freq in (20, 30, 50, 100, 200, 300, 500, 1000, 2000, 3000, 5000, 10000, 20000):
            if freq < fmin or freq > nyq:
                continue
            lv = math.log10(freq)
            if lv < vlo or lv > vhi:
                continue
            x = left + (lv - vlo) / max(vhi - vlo, 1e-9) * (right - left)
            canvas.create_line(x, top, x, bottom, fill=COLORS["border_soft"])
            label = f"{freq / 1000:g}k" if freq >= 1000 else f"{freq:g}"
            canvas.create_text(x, bottom + 10, text=label, fill=COLORS["muted"], font=small_font)

        curves = []
        for feat, color in ((a["features"], ca), (b["features"], cb)):
            arr = feat["arrays"]
            if key == "noise":
                freqs = np.asarray(arr.get("noise_freqs_hz", []), dtype=np.float64)
                vals = np.asarray(arr.get("noise_psd_db", []), dtype=np.float64)
            else:
                freqs = np.asarray(arr.get("freqs_hz", []), dtype=np.float64)
                vals = np.asarray(arr.get("psd_db", []), dtype=np.float64)
                if key == "spectra" and len(freqs) == len(vals) and len(freqs) >= 2:
                    # Overlaid spectra in shape view: relative to each recording's
                    # own 200 Hz-5 kHz mean so overall gain does not dominate the overlay.
                    ref_mask = (freqs >= 200.0) & (freqs <= 5000.0) & np.isfinite(vals)
                    ref = float(np.mean(vals[ref_mask])) if np.any(ref_mask) else float(np.mean(vals))
                    vals = vals - ref
            if len(freqs) != len(vals) or len(freqs) < 2:
                continue
            m = (freqs >= 10.0 ** vlo) & (freqs <= 10.0 ** vhi) & np.isfinite(vals)
            if np.sum(m) >= 2:
                curves.append((freqs[m], vals[m], color))
        if not curves:
            canvas.create_text((left + right) / 2, (top + bottom) / 2, text="No spectral data in this range.", fill=COLORS["muted"])
            return
        all_vals = np.concatenate([vals for _, vals, _ in curves])
        ylo = float(np.percentile(all_vals, 2)) - 2.0
        yhi = float(np.percentile(all_vals, 99)) + 2.0
        if yhi <= ylo:
            yhi = ylo + 1.0

        def ymap_f(yv: float) -> float:
            return bottom - (yv - ylo) / max(yhi - ylo, 1e-9) * (bottom - top)

        for freqs, vals, color in curves:
            logf = np.log10(freqs)
            # The plot box is set before this call; curve clipping uses it.
            self._plot_curve(canvas, logf, vals, lambda lf: left + (lf - vlo) / max(vhi - vlo, 1e-9) * (right - left), ymap_f, color)
        canvas.create_text(8, top, text=f"{yhi:.0f}", fill=COLORS["muted"], anchor="w", font=small_font)
        canvas.create_text(8, bottom, text=f"{ylo:.0f}", fill=COLORS["muted"], anchor="w", font=small_font)
        if key == "noise":
            canvas.create_text(left, 14, text=f"Noise-floor spectrum from quiet frames (dB; mains {self.project.settings.mains_frequency:g} Hz)", fill=COLORS["text"], anchor="w", font=title_font)
            mains = float(self.project.settings.mains_frequency)
            hum_count = max(1, int(getattr(self.project.settings, "hum_harmonics_count", 4)))
            for harmonic in range(1, hum_count + 1):
                f_target = mains * harmonic
                if 10.0 ** vlo <= f_target <= 10.0 ** vhi:
                    x = left + (math.log10(f_target) - vlo) / max(vhi - vlo, 1e-9) * (right - left)
                    canvas.create_line(x, top, x, bottom, fill=COLORS["red"], dash=(3, 3))
                    canvas.create_text(x + 3, top + 4, text=f"{f_target:g} Hz", fill=COLORS["muted"], anchor="nw", font=small_font)
        elif key == "spectra":
            canvas.create_text(left, 14, text="Overlaid spectra (dB relative to each recording's 200 Hz-5 kHz mean; shape comparison)", fill=COLORS["text"], anchor="w", font=title_font)
        else:
            canvas.create_text(left, 14, text="Average PSD (original-level analysis copy, dBFS power; loudest active frames, log frequency)", fill=COLORS["text"], anchor="w", font=title_font)
        self._detail_legend(canvas, right, top)

    def _draw_spectrogram_detail(self, canvas, w, h, left, top, right, bottom, pair, a, b) -> None:
        small_font = (theme.FONT, 8)
        max_t = max(a["prepared"].duration_s, b["prepared"].duration_s, 1e-6)
        va, vb = self.view_range
        t0, t1 = max_t * va, max_t * vb
        self._detail_time_axis = (float(max_t), va, vb, left, right)
        canvas.create_text(left, 14, text="Spectrogram: A (top) and B (bottom) — log frequency 20 Hz-20 kHz, brighter = more energy (drag to select time region)", fill=COLORS["text"], anchor="w", font=(theme.FONT, 10, "bold"))
        gap = 26
        total_h = bottom - top
        strip_h = max(30, int((total_h - gap) / 2))
        specs = []
        for rid, analysis in ((pair["a_id"], a), (pair["b_id"], b)):
            specs.append(self._spectrogram_for(rid, analysis["prepared"]))
        all_db = np.concatenate([s["db"].ravel() for s in specs]) if specs else np.array([-120.0])
        dblo = float(np.percentile(all_db, 5))
        dbhi = float(np.percentile(all_db, 99))
        if dbhi <= dblo:
            dbhi = dblo + 1.0
        plot_w = max(20, right - left)
        times_axis = np.linspace(t0, t1, 6)
        for frac_i, tval in enumerate(times_axis):
            x = left + frac_i / 5.0 * (right - left)
            canvas.create_line(x, top, x, bottom, fill="#333333")
            canvas.create_text(x, bottom + 10, text=f"{tval:.2f}s", fill=COLORS["muted"], font=small_font)
        for idx, (spec, label) in enumerate(zip(specs, ("A", "B"))):
            strip_top = top + idx * (strip_h + gap)
            strip_bottom = strip_top + strip_h
            times = spec["times"]
            db = spec["db"]
            if len(times) == 0:
                continue
            if t1 > t0:
                col_idx = np.clip(np.searchsorted(times, np.linspace(t0, t1, plot_w)), 0, len(times) - 1)
            else:
                col_idx = np.zeros(plot_w, dtype=int)
            crop = db[col_idx, :].T  # frequency rows × plot width
            crop = crop[::-1, :]  # high frequency at top
            rgb = self._rgb_matrix(crop, dblo, dbhi)
            img = Image.fromarray(rgb, mode="RGB").resize((plot_w, strip_h), Image.Resampling.BILINEAR)
            photo = self._photo_from_pil(img)
            self._detail_photo.append(photo)
            canvas.create_image(left, strip_top, anchor="nw", image=photo)
            canvas.create_rectangle(left, strip_top, right, strip_bottom, outline=COLORS["border"])
            canvas.create_text(left + 6, strip_top + 4, text=f"{label}: {pair['a_name'] if label == 'A' else pair['b_name']}", fill="#ffffff", anchor="nw", font=(theme.FONT, 9, "bold"))
            # frequency guide labels (log-spaced rows)
            for freq in (50, 100, 200, 500, 1000, 2000, 5000, 10000):
                if freq >= spec["fmax"] or freq <= spec["fmin"]:
                    continue
                row = math.log(freq / spec["fmin"]) / math.log(spec["fmax"] / spec["fmin"])
                y = strip_bottom - row * strip_h
                canvas.create_text(left - 4, y, text=f"{freq / 1000:g}k" if freq >= 1000 else f"{freq:g}", fill=COLORS["muted"], anchor="e", font=small_font)
        self._detail_time_axis = (float(max_t), va, vb, left, right)
        canvas.create_text(right, top - 12, text=f"color range {dblo:.0f} to {dbhi:.0f} dB (quiet-frame normalised STFT)", fill=COLORS["muted"], anchor="e", font=small_font)

    def _draw_bar_detail(self, canvas, key, pair, a, b, w, h, left, top, right, bottom) -> None:
        ca, cb = self._detail_colors()
        small_font = (theme.FONT, 8)
        canvas.create_rectangle(left, top, right, bottom, outline=COLORS["border"])
        self._detail_plot_box = (left, top, right, bottom)
        self._detail_time_axis = None
        if key == "bands":
            bands = pair["matched"]["tone"].get("bands", []) or []
            labels = [f"{band.get('lo_hz'):g}-{band.get('hi_hz'):g}" for band in bands]
            a_vals = [band.get("a_power_dbfs") for band in bands]
            b_vals = [band.get("b_power_dbfs") for band in bands]
            diffs = [band.get("diff_db") for band in bands]
            title = "Guitar band energy in dBFS power after loudness matching (A vs B; diff labels A − B)"
        else:
            ha = a["features"]["harmonic"].get("harmonic_amplitudes_rel_db") or []
            hb = b["features"]["harmonic"].get("harmonic_amplitudes_rel_db") or []
            n = max(len(ha), len(hb), 10)
            labels = [f"H{i + 1}" for i in range(min(n, 10))]
            a_vals = [ha[i] if i < len(ha) else None for i in range(len(labels))]
            b_vals = [hb[i] if i < len(hb) else None for i in range(len(labels))]
            diffs = [None if a_vals[i] is None or b_vals[i] is None else a_vals[i] - b_vals[i] for i in range(len(labels))]
            title = "Harmonic amplitudes relative to each recording's own fundamental (dB; A vs B)"
        canvas.create_text(left, 14, text=title, fill=COLORS["text"], anchor="w", font=(theme.FONT, 10, "bold"))
        finite = [float(v) for v in (a_vals + b_vals) if v is not None and math.isfinite(float(v))]
        if not finite or not labels:
            canvas.create_text((left + right) / 2, (top + bottom) / 2, text="No data available for this view.", fill=COLORS["muted"])
            return
        lo = min(finite)
        hi = max(finite)
        if key == "bands":
            lo -= 2.0
            hi += 2.0
        else:
            span = max(1.0, hi - lo)
            lo -= 0.1 * span
            hi += 0.1 * span
        if hi <= lo:
            hi = lo + 1.0

        def ymap(yv: float) -> float:
            return bottom - (yv - lo) / max(hi - lo, 1e-9) * (bottom - top)

        for frac in (0.25, 0.5, 0.75):
            y = top + frac * (bottom - top)
            canvas.create_line(left, y, right, y, fill=COLORS["border_soft"])
        canvas.create_text(8, top, text=f"{hi:.1f}", fill=COLORS["muted"], anchor="w", font=small_font)
        canvas.create_text(8, bottom, text=f"{lo:.1f}", fill=COLORS["muted"], anchor="w", font=small_font)
        n = len(labels)
        slot = (right - left) / max(1, n)
        bar_w = min(22.0, slot * 0.3)
        for i, label in enumerate(labels):
            cx = left + slot * (i + 0.5)
            canvas.create_text(cx, bottom + 10, text=label, fill=COLORS["muted"], font=(theme.FONT, 7))
            for val, color, offset in ((a_vals[i], ca, -bar_w * 0.55), (b_vals[i], cb, bar_w * 0.55)):
                if val is None or not math.isfinite(float(val)):
                    continue
                y = ymap(float(val))
                canvas.create_rectangle(cx + offset - bar_w / 2, y, cx + offset + bar_w / 2, bottom - 1, fill=color, outline="")
            if diffs[i] is not None and math.isfinite(float(diffs[i])):
                txt = f"{float(diffs[i]):+.1f}"
                y_top_data = max(v for v in (a_vals[i], b_vals[i]) if v is not None)
                y_text = max(top + 8, ymap(float(y_top_data)) - 8)
                canvas.create_text(cx, y_text, text=txt, fill=COLORS["text"], font=(theme.FONT, 7))
        self._detail_legend(canvas, right, top)

    def _draw_matrix_detail(self, canvas, w, h, left, top, right, bottom) -> None:
        ids = [rec.id for rec in self.project.recordings if rec.id in self.analyses]
        names = {rec.id: rec.name for rec in self.project.recordings}
        n = len(ids)
        canvas.create_text(left, 14, text="Similarity matrix — unitless composite distance after loudness matching (lower = closer; not a similarity %)", fill=COLORS["text"], anchor="w", font=(theme.FONT, 10, "bold"))
        if n < 2:
            canvas.create_text((left + right) / 2, (top + bottom) / 2, text="Need at least two analysed recordings.", fill=COLORS["muted"])
            return
        index = {rid: i for i, rid in enumerate(ids)}
        matrix: list[list[float | None]] = [[0.0 if i == j else None for j in range(n)] for i in range(n)]
        for pair in self.pair_results:
            i, j = index.get(pair["a_id"]), index.get(pair["b_id"])
            val = pair.get("composite_distance")
            if i is not None and j is not None:
                matrix[i][j] = val
                matrix[j][i] = val
        vals = [float(v) for row in matrix for v in row if v is not None]
        max_val = max(vals) if vals else 1.0
        max_val = max(max_val, 1e-6)
        grid_left = left + 132
        avail_w = right - grid_left
        avail_h = bottom - top - 8
        cell = min(avail_w / n, avail_h / n)
        cell = max(18.0, min(70.0, cell))
        grid_w = cell * n
        grid_h = cell * n
        x0 = grid_left + max(0.0, (avail_w - grid_w) / 2.0)
        y0 = top + 8
        for j, rid in enumerate(ids):
            canvas.create_text(x0 + (j + 0.5) * cell, y0 - 4, text=names.get(rid, rid)[:11], fill=COLORS["muted"], anchor="s", font=(theme.FONT, 7))
        for i, rid in enumerate(ids):
            canvas.create_text(x0 - 6, y0 + (i + 0.5) * cell, text=names.get(rid, rid)[:16], fill=COLORS["text"], anchor="e", font=(theme.FONT, 8))
            for j in range(n):
                v = matrix[i][j]
                if v is None:
                    fill = "#c9c0b2"
                else:
                    norm = max(0.0, min(1.0, float(v) / max_val))
                    # cream (close) -> deep blue (far)
                    r = int(245 + (44 - 245) * norm)
                    g = int(238 + (110 - 238) * norm)
                    b = int(225 + (155 - 225) * norm)
                    fill = f"#{r:02x}{g:02x}{b:02x}"
                canvas.create_rectangle(x0 + j * cell, y0 + i * cell, x0 + (j + 1) * cell, y0 + (i + 1) * cell, fill=fill, outline=COLORS["border"])
                txt = "—" if v is None else ("0.00" if i == j else f"{float(v):.2f}")
                text_color = "#ffffff" if (v is not None and float(v) / max_val > 0.55) else COLORS["text"]
                canvas.create_text(x0 + (j + 0.5) * cell, y0 + (i + 0.5) * cell, text=txt, fill=text_color, font=(theme.FONT, 8))
        canvas.create_text(right, bottom + 12, text="Diagonal = 0.00 by definition; colour scales to largest distance in the matrix.", fill=COLORS["muted"], anchor="e", font=(theme.FONT, 8))

    def _draw_heatmap_detail(self, canvas, w, h, left, top, right, bottom) -> None:
        component_labels = ["Shape dB", "Centroid %", "MFCC", "DTW", "Band dB", "Attack ms", "Noise dB", "Hum dB"]
        def components(pair: dict) -> list[float | None]:
            m = pair["matched"]
            tone = m["tone"]
            env = m["envelope"]
            noise = m["noise"]
            band_diffs = [abs(float(b["diff_db"])) for b in tone.get("bands", []) if b.get("diff_db") is not None]
            attack_ms = None if env.get("attack_time_diff_s") is None else abs(float(env["attack_time_diff_s"])) * 1000.0
            vals = [
                None if tone.get("spectral_shape_diff_db") is None else abs(float(tone["spectral_shape_diff_db"])),
                None if tone.get("centroid_diff_pct") is None else abs(float(tone["centroid_diff_pct"])),
                None if m.get("mfcc_distance") is None else abs(float(m["mfcc_distance"])),
                None if m.get("dtw_distance") is None else abs(float(m["dtw_distance"])),
                float(np.mean(band_diffs)) if band_diffs else None,
                attack_ms,
                None if noise.get("noise_floor_diff_db") is None else abs(float(noise["noise_floor_diff_db"])),
                None if noise.get("hum_diff_db") is None else abs(float(noise["hum_diff_db"])),
            ]
            return vals
        pairs = self.pair_results[:12]
        canvas.create_text(left, 14, text="Pairwise metric heatmap — absolute differences after loudness matching (unless noted); darker = larger", fill=COLORS["text"], anchor="w", font=(theme.FONT, 10, "bold"))
        if not pairs:
            canvas.create_text((left + right) / 2, (top + bottom) / 2, text="No pairs to show.", fill=COLORS["muted"])
            return
        rows = [components(pair) for pair in pairs]
        ncols = len(component_labels)
        nrows = len(pairs)
        grid_left = left + 170
        grid_top = top + 24
        cell_w = (right - grid_left) / ncols
        cell_h = (bottom - grid_top) / max(1, nrows)
        max_per_col = []
        for c in range(ncols):
            col_vals = [row[c] for row in rows if row[c] is not None]
            max_per_col.append(max(col_vals) if col_vals else 1.0)
        for c, label in enumerate(component_labels):
            x = grid_left + (c + 0.5) * cell_w
            canvas.create_text(x, grid_top - 12, text=label, fill=COLORS["muted"], font=(theme.FONT, 7))
        for r, (pair, row) in enumerate(zip(pairs, rows)):
            y = grid_top + r * cell_h
            canvas.create_text(grid_left - 6, y + cell_h / 2, text=f"{pair['a_name']} vs {pair['b_name']}"[:30], fill=COLORS["text"], anchor="e", font=(theme.FONT, 7))
            for c, val in enumerate(row):
                x = grid_left + c * cell_w
                if val is None:
                    fill = "#c9c0b2"
                else:
                    norm = max(0.0, min(1.0, float(val) / max(max_per_col[c], 1e-9)))
                    rcol = int(245 + (154 - 245) * norm)
                    gcol = int(238 + (107 - 238) * norm)
                    bcol = int(225 + (32 - 225) * norm)
                    fill = f"#{rcol:02x}{gcol:02x}{bcol:02x}"
                canvas.create_rectangle(x, y, x + cell_w, y + cell_h, fill=fill, outline=COLORS["border"])
                if val is not None:
                    txt = f"{float(val):.1f}" if abs(float(val)) >= 1 else f"{float(val):.2f}"
                    text_color = "#ffffff" if (val is not None and float(val) / max(max_per_col[c], 1e-9) > 0.55) else COLORS["text"]
                    canvas.create_text(x + cell_w / 2, y + cell_h / 2, text=txt, fill=text_color, font=(theme.FONT, 7))
        note = f"Showing {nrows} of {len(self.pair_results)} pair(s). Darker = larger absolute difference; columns scale independently."
        if len(self.pair_results) > 12:
            note += " Full values are in the report tables."
        canvas.create_text(right, bottom + 14, text=note, fill=COLORS["muted"], anchor="e", font=(theme.FONT, 8))

    # ----------------------------------------------------------- listening
    def _selected_listening_pair(self) -> dict | None:
        try:
            idx = self._pair_labels.index(self.listen_pair_var.get())
            if idx < len(self.pair_results):
                return self.pair_results[idx]
        except ValueError:
            pass
        return None

    def _listening_test_type(self) -> str:
        selected = self.listen_type_var.get()
        if selected == "ABX":
            return "ABX"
        if selected.startswith("A/B"):
            return "open"
        return "preference"

    def _listening_matches_selection(self) -> bool:
        if self.active_listening is None:
            return False
        pair = self._selected_listening_pair()
        if pair is None:
            return False
        return (
            self.active_listening.a_id == pair["a_id"]
            and self.active_listening.b_id == pair["b_id"]
            and self.active_listening.mode == self._listening_mode_key()
            and self.active_listening.test_type == self._listening_test_type()
        )

    def _on_listening_config_changed(self, _event=None) -> None:
        if self._listening_trial_active and not self._listening_matches_selection():
            self._listening_trial_active = False
            self.listen_trial_label.configure(text="Pair, playback mode or test changed. Press 'New trial' to start a matching trial.")
        self._update_listening_controls()

    def _update_listening_controls(self) -> None:
        has_pair = self._selected_listening_pair() is not None and bool(self.analyses)
        pending = bool(has_pair and self._listening_trial_active and self._listening_matches_selection())
        mode_matches = pending and self.active_listening is not None
        abx = bool(mode_matches and self.active_listening.test_type == "ABX")
        pref = bool(mode_matches and self.active_listening.test_type == "preference")
        open_ab = bool(mode_matches and self.active_listening.test_type == "open")
        self.listen_new_btn.configure(state="normal" if has_pair else "disabled")
        for btn in (self.play_a_btn, self.play_b_btn):
            btn.configure(state="normal" if (abx or open_ab) else "disabled")
        for btn in (self.play_x_btn, self.answer_a_btn, self.answer_b_btn):
            btn.configure(state="normal" if abx else "disabled")
        for btn in (self.play_first_btn, self.play_second_btn, self.answer_first_btn, self.answer_second_btn):
            btn.configure(state="normal" if pref else "disabled")
        for frame in (self.transport_known, self.transport_x, self.transport_blind):
            frame.pack_forget()
        if abx or open_ab:
            self.transport_known.pack(side="left")
        if abx:
            self.transport_x.pack(side="left")
        if pref:
            self.transport_blind.pack(side="left")
        self.stop_btn.pack_forget()
        self.stop_btn.pack(side="left", padx=(12, 0))
        for frame in (self.answer_ab, self.answer_pref):
            frame.pack_forget()
        if abx:
            self.answer_ab.pack(side="left")
        if pref:
            self.answer_pref.pack(side="left")

    def _listening_mode_key(self) -> str:
        return "matched" if self.listen_mode_var.get().lower().startswith("loudness") else "original"

    def _new_listening_trial(self) -> None:
        pair = self._selected_listening_pair()
        if pair is None:
            messagebox.showinfo("Listening tests", "Run analysis and choose a pair first.")
            return
        mode = self._listening_mode_key()
        test_type = self._listening_test_type()
        unmatched = self.active_listening is None or (
            self.active_listening.a_id != pair["a_id"] or self.active_listening.b_id != pair["b_id"]
            or self.active_listening.mode != mode or self.active_listening.test_type != test_type
        )
        if unmatched:
            # If a previous session has un-submitted trials, keep its saved
            # results; a new config starts a distinct session automatically.
            self.active_listening = ListeningSession(pair["a_id"], pair["b_id"], test_type=test_type, mode=mode)
        trial = self.active_listening.new_trial()
        self._listening_trial_active = True
        if test_type == "ABX":
            self.listen_trial_label.configure(
                text=f"{pair['a_name']} vs {pair['b_name']} · {self.listen_mode_var.get()} · ABX trial {trial['trial_number']}. "
                     "Play A, B and X (X is randomly A or B), then answer whether X equals A or B. "
                     "Playback A/B are the two known recordings; X is the hidden trial item."
            )
        elif test_type == "open":
            self.listen_trial_label.configure(
                text=f"{pair['a_name']} vs {pair['b_name']} · {self.listen_mode_var.get()} · A/B open listening. "
                     "Play A and B as often as you like; this mode is unscored. Switch Test to ABX or Blind A/B preference "
                     "and start a randomized trial to record scored results."
            )
        else:
            self.listen_trial_label.configure(
                text=f"{pair['a_name']} vs {pair['b_name']} · {self.listen_mode_var.get()} · blind A/B trial {trial['trial_number']}. "
                     "The first/second buttons are the randomized blind order; choose which one you prefer. "
                     "The underlying A/B mapping is hidden until you answer."
            )
        self._update_listening_controls()
        self._refresh_listening_result()

    def _listening_samples(self, pair: dict, key: str) -> tuple[np.ndarray, int]:
        rid = pair["a_id"] if key == "A" else pair["b_id"]
        a = self.analyses.get(rid)
        if a is None:
            raise PlaybackError("Recording analysis is not available; run analysis again.")
        prep = a["prepared"]
        mode = self._listening_mode_key()
        if mode == "matched":
            ref = self.project.reference()
            ref_analysis = self.analyses.get(ref.id) if ref else None
            target = float(ref_analysis["features"]["signal"]["lufs"]) if ref_analysis else float(a["features"]["signal"]["lufs"])
            gain = target - float(a["features"]["signal"]["lufs"])
            if not math.isfinite(gain) or target <= -119.0:
                gain = 0.0
            samples = prep.channels * (10.0 ** (gain / 20.0))
        else:
            samples = prep.channels.copy()
        if samples.ndim == 2 and samples.shape[1] == 1:
            samples = samples[:, 0]
        return samples, prep.sample_rate

    def _play_listening(self, which: str) -> None:
        if self.active_listening is None or not self._listening_trial_active:
            messagebox.showinfo("Listening tests", "Start a new trial first.")
            return
        if not self._listening_matches_selection():
            messagebox.showinfo("Listening tests", "The selected pair/mode/test changed. Start a new trial first.")
            return
        pair = self._selected_listening_pair()
        if pair is None:
            return
        try:
            test_type = self.active_listening.test_type
            if test_type == "ABX":
                if which == "X":
                    key = self.active_listening.x_actual_key()
                else:
                    key = which if which in ("A", "B") else "A"
            elif test_type == "open":
                key = which if which in ("A", "B") else "A"
            else:
                order = self.active_listening.preference_order()
                if which == "first":
                    key = order[0]
                elif which == "second":
                    key = order[1]
                else:
                    key = "A"
            samples, sr = self._listening_samples(pair, key)
            self.player.play(samples, sr)
            mode_text = "loudness-matched" if self._listening_mode_key() == "matched" else "original-level"
            if test_type == "ABX":
                shown = "X" if which == "X" else which
                self._set_status(f"Playing {shown} ({mode_text}).")
            elif test_type == "open":
                name = pair["a_name"] if key == "A" else pair["b_name"]
                self._set_status(f"Playing {key} ({mode_text}): {name}.")
            else:
                self._set_status(f"Playing {'first' if which == 'first' else 'second'} ({mode_text}).")
        except PlaybackError as exc:
            messagebox.showerror("Playback", str(exc))

    def _submit_listening(self, answer: str) -> None:
        if self.active_listening is None:
            messagebox.showinfo("Listening tests", "Start a new trial first.")
            return
        if not self._listening_trial_active or not self._listening_matches_selection():
            messagebox.showinfo("Listening tests", "There is no answerable trial for the current selection. Start a new trial first.")
            return
        if self.active_listening.test_type == "open":
            messagebox.showinfo("Listening tests", "Open A/B listening is unscored. Use ABX or Blind A/B preference to record trials.")
            return
        try:
            confidence = int(float(self.confidence_var.get()))
        except ValueError:
            confidence = 3
        try:
            trial = self.active_listening.submit(answer, confidence)
        except Exception as exc:
            messagebox.showerror("Listening test", str(exc))
            return
        self._listening_trial_active = False
        pair = self._selected_listening_pair()
        if pair is not None:
            record = self.active_listening.summary()
            record = {k: v for k, v in record.items() if k not in ("trials", "trial_details", "mean_confidence")}
            record.update({
                "a_name": pair["a_name"], "b_name": pair["b_name"],
                "test_type": self.active_listening.test_type, "mode": self.active_listening.mode,
                "trial_number": trial.trial_number, "answer": trial.answer, "confidence": trial.confidence,
                "correct": trial.correct, "actual": trial.actual, "timestamp": trial.timestamp,
            })
            self.project.listening_results.append(record)
        if self.active_listening.test_type == "ABX":
            self.listen_trial_label.configure(
                text=f"Trial {trial.trial_number}: X was {trial.actual}. Your answer: {trial.answer} — "
                     f"{'CORRECT' if trial.correct else 'incorrect'}. Confidence {trial.confidence}/5. "
                     "Press 'New trial' for another trial."
            )
        else:
            self.listen_trial_label.configure(
                text=f"Trial {trial.trial_number}: you preferred {trial.answer} ({self._record_name(pair, trial.answer)}). "
                     f"Confidence {trial.confidence}/5. Press 'New trial' for another trial."
            )
        # Keep the same session object for accumulated trials; controls disable playback until a new trial.
        self._update_listening_controls()
        self._refresh_listening_result()
        self._refresh_report_preview()
        self._refresh_dashboard()
        self._set_status(f"Listening trial {trial.trial_number} recorded ({self.active_listening.mode}).")

    def _record_name(self, pair: dict, key: str) -> str:
        return pair["a_name"] if key == "A" else pair["b_name"]

    def _refresh_listening_result(self) -> None:
        summaries = summarize_saved_trials(self.project.listening_results)
        lines: list[str] = []
        if not summaries:
            lines.append("No scored listening trials recorded yet.")
            lines.append("ABX: detection % is correct/trials; a p-value is shown when trials are summarised in the report.")
            lines.append("Blind A/B preference: randomised order; preference counts are reported separately from ABX.")
            lines.append("Open A/B listening (original or loudness-matched) is available for unscored comparison and is not counted as a trial.")
        else:
            lines.append("Saved listening-test summary (original-level and loudness-matched kept separate):")
            lines.append("")
            for item in summaries:
                pair = self._pair_by_ids(item["a_id"], item["b_id"])
                names = f"{pair['a_name']} vs {pair['b_name']}" if pair else f"{item['a_id']} vs {item['b_id']}"
                mode = "loudness-matched" if item["mode"] == "matched" else "original-level"
                if item["test_type"] == "ABX":
                    lines.append(
                        f"ABX · {mode} · {names}: {item.get('correct', 0)}/{item.get('trials', 0)} correct "
                        f"({self._fmt_cell(item.get('detection_pct'), 1)}%), p={self._fmt_cell(item.get('p_value_two_sided'), 4)}, "
                        f"mean confidence {self._fmt_cell(item.get('mean_confidence'), 2)}"
                    )
                else:
                    lines.append(
                        f"Blind A/B preference · {mode} · {names}: A {item.get('preferred_a', 0)}, B {item.get('preferred_b', 0)}, "
                        f"p={self._fmt_cell(item.get('p_value_two_sided'), 4)}, mean confidence {self._fmt_cell(item.get('mean_confidence'), 2)}"
                    )
            lines.append("")
            lines.append("Reminder: small trial counts have low statistical power; p-values are shown for context, not proof.")
        self.listen_result.configure(state="normal")
        self.listen_result.delete("1.0", "end")
        self.listen_result.insert("1.0", "\n".join(lines))
        self.listen_result.configure(state="disabled")

    def _pair_by_ids(self, a_id: str, b_id: str) -> dict | None:
        for pair in self.pair_results:
            if pair["a_id"] == a_id and pair["b_id"] == b_id:
                return pair
        return None

    def _clear_listening(self) -> None:
        if not self.project.listening_results:
            return
        if not messagebox.askyesno("Listening tests", "Clear all saved listening trials from this project?"):
            return
        self.project.listening_results = []
        self.active_listening = None
        self._listening_trial_active = False
        self.listen_trial_label.configure(text="No active trial. Choose a pair, playback mode and test, then press 'New trial'.")
        self._update_listening_controls()
        self._refresh_listening_result()
        self._refresh_report_preview()
        self._set_status("Listening trials cleared.")

    # ------------------------------------------------------------- report
    def _refresh_dashboard(self) -> None:
        self._refresh_steps()

    def _refresh_report_preview(self) -> None:
        self.report_preview.configure(state="normal")
        self.report_preview.delete("1.0", "end")
        if not self.analyses:
            text = "No analysis yet. Add recordings, check their details, then run Analyse recordings."
        else:
            lines = [
                f"Ready to export: {len(self.analyses)} recording(s), {len(self.pair_results)} pair comparison(s), "
                f"{len(self.project.listening_results)} listening trial record(s).",
                "",
                "Report sections:",
                "1 Recording metadata · 2 Preprocessing performed · 3 Recording quality warnings · 4 Alignment accuracy",
                "5 Original output-level differences · 6 Loudness-matched tonal comparison · 7 Frequency-band differences",
                "8 Harmonic differences · 9 Attack and decay differences · 10 Noise and hum comparison · 11 Musical feature comparison",
                "12 Similarity measurements · 13 Listening-test results · 14 Plain-English interpretation · 15 Limitations and confidence",
                "",
                "Interpretation summaries:",
            ]
            for i, interp in self.interpretations.items():
                pair = self.pair_results[i] if i < len(self.pair_results) else None
                if pair:
                    lines.append(f"• {pair['a_name']} vs {pair['b_name']}: {interp['summary']}")
            if self.project.listening_results:
                lines.append("")
                lines.append("Listening trials are included separately for original-level and loudness-matched modes.")
            text = "\n".join(lines)
        self.report_preview.insert("1.0", text)
        self.report_preview.configure(state="disabled")

    def _report_base_dir(self) -> Path:
        d = data_directory() / "compare_reports"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _safe_report_name(self) -> str:
        raw = self.project.name.strip() or "audio_comparison"
        return "".join(ch if ch.isalnum() or ch in "-_ " else "_" for ch in raw).strip().replace(" ", "_")[:60] or "audio_comparison"

    def _generate_report(self, kind: str) -> None:
        if not self.analyses or not self.pair_results:
            messagebox.showinfo("Reports", "Run the analysis first so the report has evidence to include.")
            return
        out_dir = self._report_base_dir()
        stem = self._safe_report_name()
        try:
            self.report_status_var.set("Generating report…")
            self.update_idletasks()
            if kind == "html":
                path = out_dir / f"{stem}_audio_comparison.html"
                generate_html(self.project, self.analyses, self.pair_results, self.project.listening_results, str(path))
            else:
                path = out_dir / f"{stem}_audio_comparison.pdf"
                generate_pdf(self.project, self.analyses, self.pair_results, self.project.listening_results, str(path))
            self.report_paths[kind] = str(path)
            self.report_status_var.set(f"{kind.upper()} report generated: {path}")
            self._refresh_steps()
            self._set_status(f"{kind.upper()} report ready.")
        except Exception as exc:
            self.report_status_var.set("Report generation failed.")
            messagebox.showerror("Report generation failed", str(exc))

    def _open_report(self, kind: str) -> None:
        path = self.report_paths.get(kind)
        if not path or not Path(path).exists():
            messagebox.showinfo("Reports", f"Generate the {kind.upper()} report first.")
            return
        try:
            if kind == "html":
                webbrowser.open(Path(path).resolve().as_uri())
            elif os.name == "nt":
                os.startfile(path)  # type: ignore[attr-defined]
            else:
                webbrowser.open(Path(path).resolve().as_uri())
        except Exception as exc:
            messagebox.showerror("Open report", str(exc))

    def _open_reports_folder(self) -> None:
        try:
            folder = self._report_base_dir()
            if os.name == "nt":
                os.startfile(str(folder))  # type: ignore[attr-defined]
            else:
                webbrowser.open(folder.resolve().as_uri())
        except Exception as exc:
            messagebox.showerror("Open folder", str(exc))

    # ------------------------------------------------------------- project
    def _save_project(self) -> None:
        self._on_project_name()
        try:
            path = self.store.save(self.project)
            self._set_status(f"Project saved: {path}")
        except Exception as exc:
            messagebox.showerror("Save project", str(exc))

    def _load_project(self) -> None:
        path = filedialog.askopenfilename(
            title="Load audio comparison project",
            initialdir=str(self.store.directory),
            filetypes=[("GuitarBench audio comparison project", "*.json"), ("All files", "*.*")],
        )
        if not path:
            return
        try:
            state = self.store.load(Path(path))
        except Exception as exc:
            messagebox.showerror("Load project", str(exc))
            return
        self.project = state
        truncated_note = None
        if len(self.project.recordings) > MAX_RECORDINGS:
            skipped = self.project.recordings[MAX_RECORDINGS:]
            self.project.recordings = self.project.recordings[:MAX_RECORDINGS]
            if not any(r.is_reference for r in self.project.recordings):
                self.project.recordings[0].is_reference = True
            truncated_note = (
                f"Project contained {len(self.project.recordings) + len(skipped)} recordings; only the first {MAX_RECORDINGS} were loaded "
                f"because a comparison project supports {MIN_RECORDINGS}-{MAX_RECORDINGS} recordings."
            )
        self.project_name_var.set(self.project.name)
        self._invalidate_analysis("Project loaded — run Analyse recordings to analyse the recordings.")
        self._preview_cache.clear()
        self._refresh_all()
        missing = [r.name for r in self.project.recordings if not Path(r.stored_path or r.source_path).exists()]
        if missing:
            messagebox.showwarning("Missing recordings", "These recordings could not be found at their stored paths:\n" + "\n".join(missing))
        if truncated_note:
            messagebox.showwarning("Recording limit", truncated_note)
        self._set_status(f"Loaded project: {self.project.name}")

    def _refresh_listening_result_placeholder(self) -> None:
        pass
