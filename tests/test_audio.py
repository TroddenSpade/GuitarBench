import threading
import unittest

import numpy as np

from guitarbench.analysis import analyze_samples
from guitarbench.audio import AudioManager, CaptureCancelled, DemoBackend


class AnalysisTests(unittest.TestCase):
    def test_silence_is_finite(self):
        metrics = analyze_samples(np.zeros(8000), 44100)
        self.assertEqual(metrics.dbfs, -120.0)
        self.assertFalse(metrics.clipped)
        self.assertTrue(np.isfinite(metrics.spectral_centroid_hz))

    def test_bright_signal_has_higher_centroid(self):
        rate = 44100
        t = np.arange(rate // 2) / rate
        dark = np.sin(2 * np.pi * 110 * t)
        bright = dark + 0.6 * np.sin(2 * np.pi * 5000 * t)
        dark_metrics = analyze_samples(dark, rate)
        bright_metrics = analyze_samples(bright, rate)
        self.assertGreater(bright_metrics.spectral_centroid_hz, dark_metrics.spectral_centroid_hz)
        self.assertGreater(bright_metrics.high_band_ratio, dark_metrics.high_band_ratio)


class DemoAudioTests(unittest.TestCase):
    def setUp(self):
        self.backend = DemoBackend()
        self.backend.connect(44100)

    def test_demo_modes_produce_finite_audio(self):
        modes = [
            {"mode": "strum"},
            {"mode": "silence"},
            {"mode": "pickup", "pickup_kind": "single_coil"},
            {"mode": "volume", "setting": "max"},
            {"mode": "volume", "setting": "min"},
            {"mode": "tone", "setting": "max"},
            {"mode": "tone", "setting": "min"},
            {"mode": "coil_split", "setting": "full"},
            {"mode": "coil_split", "setting": "split"},
            {"mode": "phase", "setting": "reversed", "active_kinds": ["humbucker", "humbucker"]},
            {"mode": "series_parallel", "setting": "parallel"},
            {"mode": "selector", "active_kinds": ["single_coil", "humbucker"]},
        ]
        for action in modes:
            capture = self.backend.record(0.35, action)
            self.assertEqual(capture.sample_rate, 44100)
            self.assertGreater(capture.samples.size, 0)
            self.assertTrue(np.isfinite(capture.metrics.dbfs))
            self.assertFalse(capture.metrics.clipped, action)

    def test_volume_and_tone_direction(self):
        loud = self.backend.record(0.4, {"mode": "volume", "setting": "max"})
        quiet = self.backend.record(0.4, {"mode": "volume", "setting": "min"})
        self.assertGreater(loud.metrics.dbfs - quiet.metrics.dbfs, 15)
        bright = self.backend.record(0.4, {"mode": "tone", "setting": "max"})
        dark = self.backend.record(0.4, {"mode": "tone", "setting": "min"})
        self.assertGreater(bright.metrics.spectral_centroid_hz, dark.metrics.spectral_centroid_hz)

    def test_manager_demo_connect_and_record(self):
        manager = AudioManager()
        self.assertEqual(manager.list_devices()[0].id, "demo:0")
        manager.connect("demo:0")
        capture = manager.record(0.3, {"mode": "strum"})
        self.assertEqual(capture.sample_rate, 44100)
        self.assertEqual(capture.input_id, "demo:0")
        self.assertIn("Demo Guitar", capture.input_name)
        self.assertTrue(capture.input_is_demo)
        manager.disconnect()

    def test_cancelled_demo_capture_does_not_return_samples(self):
        cancel = threading.Event()
        cancel.set()
        with self.assertRaises(CaptureCancelled):
            self.backend.record(1.0, {"mode": "strum"}, cancel=cancel)


if __name__ == "__main__":
    unittest.main()
