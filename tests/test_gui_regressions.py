from __future__ import annotations

import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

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
