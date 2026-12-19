"""Small, dependency-free widgets used by GuitarBench views.

The visual language here is deliberately physical: brass rules, lacquered
panels, service-sheet paper and instrument schematics rather than generic
flat dashboard chrome.
"""

from __future__ import annotations

import base64
from io import BytesIO
import math
import tkinter as tk
from tkinter import ttk
from typing import Iterable

from . import theme
from .guitar_art import DUAL_PICKUPS, render_guitar
from .theme import COLORS, status_colors


def _round_rect(canvas: tk.Canvas, x0: float, y0: float, x1: float, y1: float, radius: float, **kwargs):
    """Draw a smooth rounded rectangle and return its canvas item id."""
    radius = max(0.0, min(radius, (x1 - x0) / 2, (y1 - y0) / 2))
    points = [
        x0 + radius, y0, x1 - radius, y0, x1, y0,
        x1, y0 + radius, x1, y1 - radius, x1, y1,
        x1 - radius, y1, x0 + radius, y1, x0, y1,
        x0, y1 - radius, x0, y0 + radius, x0, y0,
    ]
    return canvas.create_polygon(points, smooth=True, splinesteps=12, **kwargs)


# Small drawing primitives live here; the guitar itself is supersampled in
# guitar_art.py so its curved body and hardware remain clean at small sizes.


class PageHeader(ttk.Frame):
    def __init__(self, master, title: str, subtitle: str, kicker: str | None = None, wraplength: int = 820):
        super().__init__(master)
        self.columnconfigure(0, weight=1)
        row = 0
        if kicker:
            ttk.Label(self, text=kicker.upper(), style="Eyebrow.TLabel").grid(
                row=row, column=0, sticky="w", pady=(0, 7)
            )
            row += 1
        ttk.Label(self, text=title, style="Title.TLabel").grid(row=row, column=0, sticky="w")
        row += 1
        tk.Frame(self, bg=COLORS["accent"], height=2, width=46).grid(
            row=row, column=0, sticky="w", pady=(10, 8)
        )
        row += 1
        ttk.Label(self, text=subtitle, style="PageSubtitle.TLabel", wraplength=wraplength).grid(
            row=row, column=0, sticky="w"
        )


class Card(tk.Frame):
    """A bordered lacquered-wood panel."""

    def __init__(self, master, **kwargs):
        kwargs.setdefault("bg", COLORS["panel"])
        kwargs.setdefault("highlightthickness", 1)
        kwargs.setdefault("highlightbackground", COLORS["border"])
        super().__init__(master, padx=18, pady=16, **kwargs)


class WoodFrame(tk.Frame):
    """A mahogany panel with a subtle drawn grain and an inset content frame."""

    def __init__(self, master, height: int = 200, pad: tuple[int, int] = (26, 22), **kwargs):
        kwargs.setdefault("bg", COLORS["wood"])
        kwargs.setdefault("highlightthickness", 1)
        kwargs.setdefault("highlightbackground", COLORS["brass_dim"])
        super().__init__(master, height=height, **kwargs)
        self.pack_propagate(False)
        self.grid_propagate(False)
        self.canvas = tk.Canvas(self, bg=COLORS["wood"], highlightthickness=0, bd=0, height=height)
        self.canvas.place(x=0, y=0, relwidth=1, relheight=1)
        self.body = tk.Frame(self, bg=COLORS["wood"])
        self.body.place(x=pad[0], y=pad[1], relwidth=1, width=-2 * pad[0], relheight=1, height=-2 * pad[1])
        self.canvas.bind("<Configure>", self._redraw)
        self._pad = pad

    def _redraw(self, event=None):
        canvas = self.canvas
        canvas.delete("grain")
        w = max(1, canvas.winfo_width())
        h = max(1, canvas.winfo_height())
        canvas.create_rectangle(0, 0, w, h, fill=COLORS["wood"], outline="", tags="grain")
        # Long, lazy grain lines: deterministic so the panel never flickers.
        shades = (COLORS["wood_dark"], COLORS["wood_mid"], "#3e2818", "#2c1c12")
        step = 9
        for index, y in enumerate(range(4, h, step)):
            amplitude = 2.4 + (index % 3)
            color = shades[index % len(shades)]
            points = []
            for x in range(0, w + 14, 14):
                points.extend((x, y + math.sin((x + index * 37) / 58.0) * amplitude))
            canvas.create_line(*points, fill=color, width=1, smooth=True, tags="grain")
        # A warm sheen across the upper third and a darker foot.
        canvas.create_rectangle(0, 0, w, 2, fill=COLORS["accent"], outline="", tags="grain")
        canvas.create_rectangle(0, h - 2, w, h, fill=COLORS["wood_dark"], outline="", tags="grain")
        canvas.create_line(0, h * 0.62, w, h * 0.62, fill="#4a2f1d", width=1, tags="grain")
        canvas.tag_lower("grain")


class StatusBadge(tk.Label):
    def __init__(self, master, text="NOT TESTED", status="not_tested", **kwargs):
        kwargs.setdefault("highlightthickness", 0)
        super().__init__(master, **kwargs)
        self.configure(font=(theme.FONT, 8, "bold"), padx=9, pady=4)
        self.set(status, text)

    def set(self, status: str, text: str | None = None):
        fg, bg = status_colors(status)
        labels = {
            "not_tested": "NOT TESTED",
            "running": "RUNNING",
            "pass": "PASS",
            "warn": "CHECK",
            "fail": "FAIL",
            "skipped": "SKIPPED",
        }
        self.configure(text=text or labels.get(status, status.upper()), fg=fg, bg=bg)


class ScrollFrame(ttk.Frame):
    """A vertically scrolling frame that behaves well on all desktop platforms."""

    def __init__(self, master, **kwargs):
        super().__init__(master, **kwargs)
        self.canvas = tk.Canvas(self, bg=COLORS["bg"], highlightthickness=0, bd=0)
        self.scrollbar = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.content = ttk.Frame(self.canvas)
        self._window = self.canvas.create_window((0, 0), window=self.content, anchor="nw")
        self.canvas.configure(yscrollcommand=self.scrollbar.set)
        self.canvas.pack(side="left", fill="both", expand=True)
        self.scrollbar.pack(side="right", fill="y")
        self.content.bind("<Configure>", self._content_changed)
        self.canvas.bind("<Configure>", self._canvas_changed)
        self.canvas.bind("<Enter>", self._bind_wheel)
        self.canvas.bind("<Leave>", self._unbind_wheel)
        self.content.bind("<Enter>", self._bind_wheel)
        self.content.bind("<Leave>", self._unbind_wheel)

    def _content_changed(self, _event=None):
        self.canvas.configure(scrollregion=self.canvas.bbox("all"))

    def _canvas_changed(self, event):
        self.canvas.itemconfigure(self._window, width=event.width)

    def _bind_wheel(self, _event=None):
        self.canvas.bind_all("<MouseWheel>", self._wheel)
        self.canvas.bind_all("<Button-4>", self._wheel)
        self.canvas.bind_all("<Button-5>", self._wheel)

    def _unbind_wheel(self, _event=None):
        self.canvas.unbind_all("<MouseWheel>")
        self.canvas.unbind_all("<Button-4>")
        self.canvas.unbind_all("<Button-5>")

    def _wheel(self, event):
        if getattr(event, "num", None) == 4:
            delta = -1
        elif getattr(event, "num", None) == 5:
            delta = 1
        else:
            delta = -1 if event.delta > 0 else 1
        self.canvas.yview_scroll(delta * 2, "units")
        return "break"


class LevelMeter(tk.Canvas):
    """Combined capture progress and input-level display, styled as a VU face."""

    def __init__(self, master, width=560, height=96, **kwargs):
        super().__init__(
            master,
            width=width,
            height=height,
            bg=COLORS["panel"],
            highlightthickness=0,
            bd=0,
            **kwargs,
        )
        self._db = -90.0
        self._progress = 0.0
        self.bind("<Configure>", lambda _e: self.redraw())
        self.redraw()

    def set(self, progress: float | None = None, dbfs: float | None = None):
        if progress is not None:
            self._progress = max(0.0, min(1.0, progress))
        if dbfs is not None:
            self._db = max(-90.0, min(0.0, dbfs))
        self.redraw()

    def reset(self):
        self._db = -90.0
        self._progress = 0.0
        self.redraw()

    def redraw(self):
        self.delete("all")
        w = max(300, self.winfo_width())
        h = max(88, self.winfo_height())
        left, right = 14, w - 14
        face_top = 27
        face_bottom = h - 12
        _round_rect(
            self, left, face_top, right, face_bottom, 7,
            fill=COLORS["panel_alt"], outline=COLORS["border"],
        )
        self.create_text(left + 12, face_top + 10, anchor="nw", text="INPUT LEVEL  /  VU",
                         fill=COLORS["accent"], font=(theme.FONT, 8, "bold"))
        label = "NO SIGNAL" if self._db <= -89 else f"{self._db:.1f} dBFS"
        self.create_text(right - 12, face_top + 10, anchor="ne", text=label,
                         fill=COLORS["text"], font=(theme.MONO, 9))

        bar_left, bar_right = left + 12, right - 12
        bar_top = face_top + 27
        bar_h = 12
        segments = max(24, int((bar_right - bar_left - 14) / 8))
        gap = 2
        seg_w = (bar_right - bar_left - gap * (segments - 1)) / segments
        normalized = max(0.0, min(1.0, (self._db + 60.0) / 60.0))
        lit = int(round(normalized * segments))
        for i in range(segments):
            x0 = bar_left + i * (seg_w + gap)
            ratio = i / max(1, segments - 1)
            if i < lit:
                color = (
                    COLORS["green"] if ratio < 0.62
                    else COLORS["accent"] if ratio < 0.82
                    else COLORS["red"]
                )
            else:
                color = "#30281e"
            self.create_rectangle(x0, bar_top, x0 + seg_w, bar_top + bar_h, fill=color, outline="")

        # Scale ticks and labels below the bargraph.
        tick_y = bar_top + bar_h + 3
        for db in (-60, -40, -20, -10, -6, 0):
            x = bar_left + (db + 60) / 60 * (bar_right - bar_left)
            self.create_line(x, tick_y, x, tick_y + 3, fill=COLORS["faint"])
            anchor = "n" if db not in (-60, 0) else ("nw" if db == -60 else "ne")
            self.create_text(x, tick_y + 5, anchor=anchor, text=str(db),
                             fill=COLORS["faint"], font=(theme.MONO, 7))
        if lit > 0:
            needle_x = bar_left + max(0, lit - 1) * (seg_w + gap) + seg_w
            self.create_line(needle_x, bar_top - 3, needle_x, bar_top + bar_h + 2,
                             fill=COLORS["text"], width=1)

        py = h - 7
        self.create_rectangle(bar_left, py, bar_right, py + 2, fill=COLORS["border_soft"], outline="")
        if self._progress > 0:
            self.create_rectangle(bar_left, py, bar_left + (bar_right - bar_left) * self._progress,
                                  py + 2, fill=COLORS["accent"], outline="")


class SignalScope(tk.Canvas):
    """Draw the most recent capture as a phosphor oscilloscope trace."""

    def __init__(self, master, height=150, **kwargs):
        kwargs.setdefault("bg", COLORS["scope"])
        super().__init__(
            master,
            height=height,
            highlightthickness=1,
            highlightbackground=COLORS["border"],
            bd=0,
            **kwargs,
        )
        self._samples: list[float] = []
        self._message = "Your captured waveform will appear here"
        self._hint = "TRACE"
        self.bind("<Configure>", lambda _e: self.redraw())

    def clear(self, message="Your captured waveform will appear here"):
        self._samples = []
        self._message = message
        self.redraw()

    def set_samples(self, samples: Iterable[float]):
        values = list(samples)
        if not values:
            self.clear("No signal captured")
            return
        # Envelope-style min/max pairs preserve pick attacks without drawing thousands of lines.
        target = 600
        if len(values) > target * 2:
            stride = max(1, len(values) // target)
            reduced = []
            for start in range(0, len(values), stride):
                block = values[start:start + stride]
                if block:
                    reduced.extend((min(block), max(block)))
            values = reduced
        self._samples = values[-target * 2:]
        self._message = ""
        self.redraw()

    def redraw(self):
        self.delete("all")
        w, h = max(200, self.winfo_width()), max(100, self.winfo_height())
        self.create_rectangle(0, 0, w, h, fill=COLORS["scope"], outline="")
        for index in range(1, 10):
            x = w * index / 10
            self.create_line(x, 0, x, h, fill=COLORS["scope_grid"])
        for index in range(1, 5):
            y = h * index / 5
            self.create_line(0, y, w, y, fill=COLORS["scope_grid"])
        mid = h / 2
        self.create_line(0, mid, w, mid, fill="#4a5a3f", dash=(4, 5))
        self.create_text(9, 8, anchor="nw", text=self._hint,
                         fill="#6f7f5d", font=(theme.MONO, 7))
        if not self._samples:
            self.create_text(w / 2, mid, text=self._message, fill="#7d8a6d", font=(theme.FONT, 10))
            return
        peak = max(0.01, max(abs(v) for v in self._samples))
        count = len(self._samples)
        points = []
        for i, value in enumerate(self._samples):
            x = i * w / max(1, count - 1)
            y = mid - (value / peak) * (h * 0.41)
            points.extend((x, y))
        if len(points) >= 4:
            self.create_line(*points, fill=COLORS["scope_glow"], width=4, smooth=False)
            self.create_line(*points, fill=COLORS["scope_line"], width=1.2, smooth=False)


class StatCard(tk.Frame):
    def __init__(self, master, title: str, value="0", note=""):
        super().__init__(
            master,
            bg=COLORS["panel"],
            highlightthickness=1,
            highlightbackground=COLORS["border"],
            padx=15,
            pady=12,
        )
        tk.Frame(self, bg=COLORS["accent"], height=2).pack(fill="x", pady=(0, 9))
        self.value_label = tk.Label(
            self, text=value, bg=COLORS["panel"], fg=COLORS["text"],
            font=(theme.DISPLAY, 26, "bold"), anchor="w",
        )
        self.value_label.pack(anchor="w")
        tk.Label(
            self, text=title.upper(), bg=COLORS["panel"], fg=COLORS["accent"],
            font=(theme.FONT, 8, "bold"), anchor="w",
        ).pack(anchor="w", pady=(2, 4))
        self.note_label = tk.Label(
            self, text=note, bg=COLORS["panel"], fg=COLORS["muted"],
            font=(theme.FONT, 9), anchor="w", justify="left", wraplength=215,
        )
        self.note_label.pack(anchor="w")

    def set(self, value: str, note: str | None = None):
        self.value_label.configure(text=value)
        if note is not None:
            self.note_label.configure(text=note)


class GuitarDiagram(tk.Canvas):
    """Anti-aliased single-cut instrument that follows the pickup layout."""

    DUAL = DUAL_PICKUPS

    def __init__(self, master, height=170, bg: str | None = None, **kwargs):
        self._bg = bg or COLORS["panel"]
        super().__init__(master, height=height, bg=self._bg, highlightthickness=0, bd=0, **kwargs)
        self._kinds: list[str] = []
        self._body_style = "les_paul"
        self._photo = None
        self._pending_redraw: str | None = None
        self.bind("<Configure>", self._schedule_redraw)

    def _schedule_redraw(self, _event=None):
        if self._pending_redraw is not None:
            self.after_cancel(self._pending_redraw)
        self._pending_redraw = self.after(35, self.redraw)

    def set_pickups(self, kinds: list[str], body_style: str = "les_paul"):
        self._kinds = list(kinds)
        self._body_style = body_style
        self.redraw()

    def redraw(self):
        self._pending_redraw = None
        width = max(280, self.winfo_width())
        height = max(140, self.winfo_height())
        image = render_guitar(width, height, self._kinds, self._bg, self._body_style)
        # Tk reads PNG data natively. Avoid Pillow's ImageTk C bridge here:
        # it is not compatible with every supported Linux Tcl/Tk runtime.
        buffer = BytesIO()
        image.save(buffer, format="PNG")
        self._photo = tk.PhotoImage(data=base64.b64encode(buffer.getvalue()))
        self.delete("all")
        self.create_image(0, 0, anchor="nw", image=self._photo)


def format_db(value: float) -> str:
    if not math.isfinite(value):
        return "-"
    return f"{value:.1f} dBFS"
