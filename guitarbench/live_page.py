"""Continuous live signal monitor.

The bench answers pass/fail questions from short, guided captures.  This view is
the "while you play" companion: it streams the input continuously and shows the
measurements that matter when adjusting a control or checking a rewiring -
level, pitch, brightness, resonance, and clipping - without storing audio.

When pickup reference captures already exist from a bench run, the monitor also
reports which learned pickup reference the current signal is closest to.  It is
a descriptive readout, not a replacement for the pass/fail bench.
"""

from __future__ import annotations

from queue import Empty, Full, Queue
import threading
import tkinter as tk
from tkinter import ttk

import numpy as np

from .analysis import SignalMetrics, analyze_samples
from . import readout
from . import theme
from .theme import COLORS
from .widgets import Card, LevelMeter, PageHeader, SignalScope

_EMA_ALPHA = 0.3


class LivePage(ttk.Frame):
    def __init__(self, master, controller):
        super().__init__(master, padding=(28, 24))
        self.controller = controller
        self._thread: threading.Thread | None = None
        self._cancel: threading.Event | None = None
        self._queue: Queue = Queue(maxsize=3)
        self._poll_job = None
        self._running = False
        self._smooth: dict[str, float] = {}
        self._model = None

        header = ttk.Frame(self)
        header.pack(fill="x", pady=(0, 16))
        header.columnconfigure(0, weight=1)
        PageHeader(
            header,
            "Live monitor",
            "Play while this view is open. It streams the input and reports the signal, pitch, and brightness in real time.",
            kicker="Live monitor  /  While you play",
        ).grid(row=0, column=0, sticky="w")
        actions = ttk.Frame(header)
        actions.grid(row=0, column=1, sticky="e")
        self.start_button = ttk.Button(actions, text="Start monitor", style="Accent.TButton", command=self.start)
        self.start_button.pack(side="left")
        self.stop_button = ttk.Button(actions, text="Stop", command=self.stop, state="disabled")
        self.stop_button.pack(side="left", padx=(7, 0))

        body = ttk.Frame(self)
        body.pack(fill="both", expand=True)
        body.columnconfigure(0, weight=0)
        body.columnconfigure(1, weight=1)
        body.rowconfigure(0, weight=1)

        readout = Card(body)
        readout.grid(row=0, column=0, sticky="nsew", padx=(0, 12))
        readout.configure(width=330)
        readout.grid_propagate(False)
        ttk.Label(readout, text="READOUT", style="PanelMuted.TLabel", font=(theme.FONT, 8, "bold")).pack(anchor="w")
        self.state_badge = tk.Label(readout, text="IDLE", bg=COLORS["panel_alt"], fg=COLORS["muted"], font=(theme.MONO, 9, "bold"), padx=10, pady=5)
        self.state_badge.pack(anchor="w", pady=(6, 6))
        self.model_label = tk.Label(
            readout, text="", bg=COLORS["panel"], fg=COLORS["muted"],
            font=(theme.FONT, 8), anchor="w", justify="left", wraplength=290,
        )
        self.model_label.pack(anchor="w", pady=(0, 12))
        self.value_labels: dict[str, tk.Label] = {}
        for key, title in (
            ("pickup", "PICKUP"),
            ("varicoil", "VARICOIL"),
            ("tone", "TONE"),
            ("volume", "VOLUME"),
            ("level", "LEVEL"),
            ("pitch", "PITCH"),
            ("brightness", "BRIGHTNESS"),
            ("high_band", "HIGH-BAND ENERGY"),
            ("resonance", "RESONANCE"),
            ("crest", "PEAK / RMS"),
        ):
            row = ttk.Frame(readout, style="Panel.TFrame")
            row.pack(fill="x", pady=(0, 9))
            ttk.Label(row, text=title, style="PanelMuted.TLabel", font=(theme.FONT, 8, "bold")).pack(anchor="w")
            value = tk.Label(row, text="-", bg=COLORS["panel"], fg=COLORS["text"], font=(theme.MONO, 11, "bold"), anchor="w", justify="left", wraplength=290)
            value.pack(anchor="w")
            self.value_labels[key] = value
        self.readout_notes = tk.Label(
            readout, text="", bg=COLORS["panel"], fg=COLORS["muted"],
            font=(theme.FONT, 8), anchor="w", justify="left", wraplength=290,
        )
        self.readout_notes.pack(anchor="w", pady=(4, 0))

        scope_card = Card(body)
        scope_card.grid(row=0, column=1, sticky="nsew")
        self.meter = LevelMeter(scope_card, height=96)
        self.meter.pack(fill="x", pady=(0, 10))
        self.scope = SignalScope(scope_card, height=260)
        self.scope.pack(fill="both", expand=True)
        self.hint = ttk.Label(
            scope_card,
            text="Start the monitor, then play. The trace is live; nothing is saved unless you export a WAV from the test bench.",
            style="PanelMuted.TLabel",
            wraplength=520,
        )
        self.hint.pack(anchor="w", pady=(10, 0))

    # ---------- lifecycle ----------

    def start(self):
        if self._running:
            return
        if self.controller.session.active:
            self.hint.configure(text="Stop or finish the bench run before opening the live monitor.")
            return
        bench = self.controller.pages.get("bench") if hasattr(self.controller, "pages") else None
        if bench is not None and hasattr(bench, "_worker_active") and bench._worker_active():
            self.hint.configure(text="Wait for the current bench capture to stop before monitoring.")
            return
        device = self.controller.audio.connected_device
        if device is None:
            try:
                self.controller.prepare_for_tests()
                device = self.controller.audio.connected_device
            except Exception as exc:
                self.hint.configure(text=str(exc))
                return
        if device is None:
            self.hint.configure(text="Connect an audio input in the sidebar before monitoring.")
            return
        self._running = True
        self._cancel = threading.Event()
        self._queue = Queue(maxsize=3)
        self._smooth.clear()
        self.reload_model()
        self._set_state("LISTENING", COLORS["green"])
        self.start_button.configure(state="disabled")
        self.stop_button.configure(state="normal")
        self.hint.configure(text="Listening. Play the guitar and watch the readout; use Stop when finished.")
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()
        self._poll()

    def stop(self):
        if not self._running:
            return
        self._running = False
        if self._cancel is not None:
            self._cancel.set()
        thread = self._thread
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=1.5)
        self._thread = None
        if self._poll_job is not None:
            try:
                self.after_cancel(self._poll_job)
            except tk.TclError:
                pass
            self._poll_job = None
        self._set_state("IDLE", COLORS["muted"])
        self.start_button.configure(state="normal")
        self.stop_button.configure(state="disabled")
        self.meter.reset()
        self.scope.clear("Monitor stopped")
        self.hint.configure(text="Start the monitor to stream the input again.")

    def on_hide(self):
        self.stop()

    def _set_state(self, text: str, color: str):
        try:
            self.state_badge.configure(text=text, fg=color)
        except tk.TclError:
            pass

    # ---------- worker and rendering ----------

    def _worker(self):
        cancel = self._cancel
        try:
            def on_block(samples):
                metrics = analyze_samples(samples, self.controller.audio.active_sample_rate)
                message = ("data", samples, metrics)
                try:
                    self._queue.put_nowait(message)
                except Full:
                    try:
                        self._queue.get_nowait()
                    except Empty:
                        pass
                    try:
                        self._queue.put_nowait(message)
                    except Full:
                        pass

            self.controller.audio.monitor(on_block, cancel, block_size=4096)
        except Exception as exc:
            try:
                self._queue.put_nowait(("error", str(exc)))
            except Full:
                pass

    def _poll(self):
        self._poll_job = None
        if not self._running:
            return
        latest = None
        error = None
        while True:
            try:
                message = self._queue.get_nowait()
            except Empty:
                break
            # Messages are tagged with a string kind so we never compare an
            # audio block (a NumPy array) against a string: ("error", text) or
            # ("data", samples, metrics).
            kind = message[0]
            if kind == "error":
                error = message[1]
            elif kind == "data":
                latest = (message[1], message[2])
        if error is not None:
            # Stop first, then show the message so stop() doesn't overwrite it.
            self.stop()
            self.hint.configure(text=f"Monitor stopped: {error}")
            return
        if latest is not None:
            self._render(*latest)
        self._poll_job = self.after(90, self._poll)

    def _smooth_value(self, key: str, value: float) -> float:
        previous = self._smooth.get(key)
        if previous is None:
            self._smooth[key] = value
            return value
        blended = previous + _EMA_ALPHA * (value - previous)
        self._smooth[key] = blended
        return blended

    def _render(self, samples, metrics: SignalMetrics):
        self.scope.set_samples(samples)
        self.meter.set(progress=min(1.0, max(0.0, (metrics.dbfs + 60.0) / 60.0)), dbfs=metrics.dbfs)
        level = self._smooth_value("dbfs", metrics.dbfs)
        centroid = self._smooth_value("centroid", metrics.spectral_centroid_hz)
        high = self._smooth_value("high", metrics.high_band_ratio)
        pitch = self._smooth_value("pitch", metrics.fundamental_hz) if metrics.fundamental_hz > 0 else 0.0
        self.value_labels["level"].configure(
            text=f"{level:.1f} dBFS" + ("   CLIPPING" if metrics.clipped else ""),
            fg=COLORS["red"] if metrics.clipped else COLORS["text"],
        )
        self.value_labels["pitch"].configure(text=f"{pitch:.1f} Hz" if pitch > 0 else "not clear")
        self.value_labels["brightness"].configure(text=f"{centroid:.0f} Hz centroid")
        self.value_labels["high_band"].configure(text=f"{high * 100:.1f} % of energy above 2 kHz")
        resonance = metrics.resonance_hz
        self.value_labels["resonance"].configure(
            text=f"{resonance:.0f} Hz (+{metrics.resonance_gain_db:.1f} dB)" if resonance > 0 else "none prominent"
        )
        crest = (metrics.peak / metrics.rms) if metrics.rms > 0 else 0.0
        self.value_labels["crest"].configure(text=f"{crest:.2f}  (peak {metrics.peak:.3f})")
        self._render_readout(metrics)

    # ---------- calibrated readout ----------

    def reload_model(self):
        """Reload the saved readout model for the active profile."""
        loader = getattr(self.controller, "current_readout_model", None)
        model = None
        if callable(loader):
            try:
                model = loader()
            except Exception:
                model = None
        self._model = model
        if model is None:
            self.model_label.configure(
                text="No readout model. Run the bench, then press Build live readout.",
                fg=COLORS["muted"],
            )
        else:
            self.model_label.configure(
                text=f"Model: {model.profile or 'profile'}  ·  {len(model.pickups)} pickup reference(s)",
                fg=COLORS["muted"],
            )

    def _confidence_color(self, confidence: float, fallback: str) -> str:
        if confidence >= 0.6:
            return COLORS["green"]
        if confidence >= 0.35:
            return COLORS["yellow"]
        return fallback

    def _render_readout(self, metrics: SignalMetrics):
        if self._model is None:
            for key in ("pickup", "varicoil", "tone", "volume"):
                self.value_labels[key].configure(text="-", fg=COLORS["muted"])
            self.readout_notes.configure(text="No model: run the test bench and press Build live readout.")
            return
        estimate = readout.estimate(self._model, metrics)
        reference = self._model.pickups.get(estimate.pickup or "", {})
        pickup_label = reference.get("label") or estimate.pickup or "unknown"
        if estimate.pickup is not None:
            self.value_labels["pickup"].configure(
                text=f"{pickup_label}   {int(round(estimate.pickup_confidence * 100))}%",
                fg=self._confidence_color(estimate.pickup_confidence, COLORS["text"]),
            )
        else:
            self.value_labels["pickup"].configure(text="unclear", fg=COLORS["muted"])
        self._set_position("varicoil", estimate.varicoil, estimate.varicoil_confidence)
        self._set_position("tone", estimate.tone, estimate.tone_confidence)
        self._set_position("volume", estimate.volume, estimate.volume_confidence)
        self.readout_notes.configure(text="\n".join(estimate.notes[:3]))

    def _set_position(self, key: str, value: float | None, confidence: float):
        if value is None:
            self.value_labels[key].configure(text="not in model", fg=COLORS["muted"])
            return
        self.value_labels[key].configure(
            text=f"{value:g} / 10   {int(round(confidence * 100))}%",
            fg=self._confidence_color(confidence, COLORS["text"]),
        )
