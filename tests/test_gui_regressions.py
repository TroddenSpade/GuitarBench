from __future__ import annotations

import os
from pathlib import Path
from queue import Queue
import tempfile
import unittest
from unittest import mock

import numpy as np

from guitarbench.app import GuitarBenchApp
import tkinter as tk

from guitarbench.audio import DemoBackend
from guitarbench.models import GuitarConfig
from guitarbench.storage import AppSettings, ProfileStore, SettingsStore


class GuiRegressionTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.env = mock.patch.dict(os.environ, {"GUITARBENCH_DATA_DIR": self.directory.name})
        self.env.start()
        config = GuitarConfig.default()
        config.name = "Restored Custom Guitar"
        config.body_style = "telecaster"
        config.notes = "This restored profile must be preserved."
        config.pickups[0].kind = "p90"
        config.validate()
        ProfileStore(Path(self.directory.name)).save(config)
        SettingsStore(Path(self.directory.name)).save(AppSettings(last_profile=config.name))
        try:
            self.root = tk.Tk()
        except tk.TclError as exc:
            self.directory.cleanup()
            self.env.stop()
            self.skipTest(f"Tk display unavailable: {exc}")
        self.root.withdraw()
        self.app = GuitarBenchApp(self.root)
        self.app.audio.connect("demo:0")
        self.backend = DemoBackend()
        self.backend.connect(44100)

    def tearDown(self):
        if hasattr(self, "app"):
            self.app.session.stop()
            self.app.pages["bench"].stop_capture(wait=False)
            self.root.destroy()
        self.directory.cleanup()
        self.env.stop()

    def test_restored_profile_is_the_setup_draft(self):
        expected = self.app.current_config.to_dict()
        self.assertEqual(expected["name"], "Restored Custom Guitar")
        self.assertEqual(expected["body_style"], "telecaster")
        self.assertEqual(self.app.pages["setup"].collect_config().to_dict(), expected)
        self.app.prepare_for_tests()
        self.assertEqual(self.app.current_config.to_dict(), expected)

    def test_stale_capture_message_is_discarded(self):
        bench = self.app.pages["bench"]
        bench._begin(["signal_output"])
        bench._capture_generation += 1
        old_generation = bench._capture_generation
        old_capture = self.backend.record(0.1, {"mode": "strum"})

        self.app.session.stop()
        bench._capturing = False
        bench._begin(["noise_floor"])
        bench._capture_generation += 1
        new_generation = bench._capture_generation
        silence = self.backend.record(0.1, {"mode": "silence"})
        bench._capturing = True
        bench._capture_queue.put(("done", old_generation, old_capture))
        bench._capture_queue.put(("done", new_generation, silence))
        bench._poll_captures()

        self.assertNotIn("signal_output", self.app.session.results)
        self.assertIn("noise_floor", self.app.session.results)
        self.assertNotEqual(self.app.session.results["noise_floor"].status, "fail")

    def test_baseline_roundtrip_and_report_comparison(self):
        session = self.app.session
        session.start(["pickup_neck"], clear=False)
        while session.active:
            session.add_capture(self.backend.record(0.1, session.current_step.action))
        record = self.app.save_baseline()
        self.assertEqual(record["profile"], self.app.current_config.name)
        self.assertIsNotNone(self.app.current_baseline())
        reports = self.app.pages["reports"]
        reports.refresh()
        comparison = reports._baseline_lines(session.results["pickup_neck"])
        self.assertIn("BASELINE COMPARISON", comparison)

    def test_capture_worker_averages_takes(self):
        bench = self.app.pages["bench"]
        self.app.settings.capture_takes = 2
        session = self.app.session
        session.start(["signal_output"], clear=False)
        bench._capture_worker(bench._capture_generation, 0.1, session.current_step.action)
        messages = []
        while not bench._capture_queue.empty():
            messages.append(bench._capture_queue.get())
        done = [message for message in messages if message[0] == "done"]
        self.assertEqual(len(done), 1)
        self.assertEqual(done[0][2].metrics.takes, 2)

    def test_build_readout_model_and_live_render(self):
        session = self.app.session
        session.start(["pickup_neck", "pickup_bridge"], clear=False)
        while session.active:
            session.add_capture(self.backend.record(0.1, session.current_step.action))
        model = self.app.build_readout_model()
        self.assertTrue(model.pickups)
        self.assertIsNotNone(self.app.current_readout_model())
        live = self.app.pages["live"]
        live.reload_model()
        self.assertIn("pickup reference", live.model_label.cget("text"))
        capture = self.backend.record(0.1, {"mode": "pickup", "pickup_id": "neck", "pickup_kind": "p90", "pickup_position": "neck"})
        live._render(capture.samples, capture.metrics)
        self.assertNotEqual(live.value_labels["pickup"].cget("text"), "-")

    def test_live_render_updates_readout(self):
        live = self.app.pages["live"]
        capture = self.backend.record(0.1, {"mode": "strum"})
        live._render(capture.samples, capture.metrics)
        self.assertIn("dBFS", live.value_labels["level"].cget("text"))
        self.assertEqual(live.value_labels["pickup"].cget("text"), "-")
        self.assertIn("No model", live.readout_notes.cget("text"))

    def test_live_monitor_start_stop(self):
        live = self.app.pages["live"]
        self.assertFalse(live._running)
        live.start()
        self.assertTrue(live._running)
        live.stop()
        self.assertFalse(live._running)

    def test_live_monitor_poll_renders_audio_block(self):
        # Regression: the poll loop compared an audio block (a NumPy array)
        # against the string "error", raising ValueError and freezing the live
        # monitor. A data block must render without raising.
        live = self.app.pages["live"]
        capture = self.backend.record(0.05, {"mode": "strum"})
        live._running = True
        live._smooth.clear()
        live._queue = Queue(maxsize=3)
        live._queue.put(("data", capture.samples, capture.metrics))
        try:
            live._poll()
        finally:
            live._running = False
            if live._poll_job is not None:
                live.after_cancel(live._poll_job)
                live._poll_job = None
        self.assertIn("dBFS", live.value_labels["level"].cget("text"))

    def test_live_monitor_poll_reports_error(self):
        live = self.app.pages["live"]
        live._running = True
        live._queue = Queue(maxsize=3)
        live._queue.put(("error", "boom"))
        live._poll()
        self.assertFalse(live._running)
        self.assertIn("boom", live.hint.cget("text"))

    def test_bench_poll_renders_live_preview(self):
        # The bench scope should draw the incoming waveform during a capture,
        # not just show "Listening..." until the capture finishes.
        bench = self.app.pages["bench"]
        bench._begin(["signal_output"])
        bench._capturing = True
        bench._queue_drain()
        preview = np.linspace(-0.3, 0.3, 512)
        bench._capture_queue.put(("preview", bench._capture_generation, preview))
        try:
            bench._poll_captures()
        finally:
            bench._capturing = False
            if bench._poll_job is not None:
                bench.after_cancel(bench._poll_job)
                bench._poll_job = None
        self.assertTrue(bench.scope._samples)
        self.assertEqual(len(bench.scope._samples), len(preview))

    def test_continue_button_advances_after_capture_result(self):
        # Regression: refresh_plan() re-selected the completed row and queued a
        # TreeviewSelect event that re-rendered the old preview and disabled the
        # Continue button, so the bench could not move to the next test.
        bench = self.app.pages["bench"]
        bench._begin(["signal_output", "noise_floor"])
        step = self.app.session.current_step
        bench._capture_done(self.backend.record(0.1, step.action))
        self.root.update()
        self.assertTrue(bench._pending_advance)
        self.assertEqual(bench.capture_button.cget("text"), "Continue ->")
        self.assertEqual(str(bench.capture_button.cget("state")), "normal")

        bench.capture_button.invoke()
        self.root.update()
        self.assertFalse(bench._pending_advance)
        self.assertEqual(self.app.session.current_test.id, "noise_floor")
        self.assertEqual(bench.capture_button.cget("text"), "Capture sample")
        self.assertEqual(str(bench.capture_button.cget("state")), "normal")
        self.assertEqual(bench.step_title.cget("text"), self.app.session.current_step.title)

    def test_continue_stays_usable_while_previewing_a_plan_row(self):
        bench = self.app.pages["bench"]
        bench._begin(["signal_output", "noise_floor", "pickup_neck"])
        step = self.app.session.current_step
        bench._capture_done(self.backend.record(0.1, step.action))
        self.root.update()
        self.assertTrue(bench._pending_advance)

        # Previewing another row must not disable the active run's Continue.
        bench.tree.selection_set("pickup_neck")
        self.root.update()
        self.assertTrue(bench._pending_advance)
        self.assertEqual(bench.capture_button.cget("text"), "Continue ->")
        self.assertEqual(str(bench.capture_button.cget("state")), "normal")

        bench.capture_button.invoke()
        self.root.update()
        self.assertFalse(bench._pending_advance)
        self.assertEqual(self.app.session.current_test.id, "noise_floor")

    def test_active_run_does_not_delete_selected_result(self):
        session = self.app.session
        session.start(["pickup_neck"], clear=False)
        while session.active:
            session.add_capture(self.backend.record(0.1, session.current_step.action))
        preserved = session.results["pickup_neck"]
        session.start(["signal_output"], clear=False)
        bench = self.app.pages["bench"]
        bench._selected_test_id = "pickup_neck"
        bench._visible_result = preserved
        with mock.patch("guitarbench.bench_page.messagebox.showinfo"):
            bench.run_selected()
        self.assertIs(session.results["pickup_neck"], preserved)
        self.assertEqual(session.current_test.id, "signal_output")


if __name__ == "__main__":
    unittest.main()
