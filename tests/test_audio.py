import threading
import unittest

import numpy as np

from guitarbench.analysis import average_captures, analyze_samples
from guitarbench.audio import AudioManager, CaptureCancelled, DemoBackend, DeviceInfo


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
            {"mode": "varicoil_hum", "end": "split"},
            {"mode": "varicoil_hum", "end": "humbucker"},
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

    def test_average_captures_merges_takes(self):
        first = self.backend.record(0.25, {"mode": "strum"})
        second = self.backend.record(0.25, {"mode": "strum"})
        merged = average_captures([first, second], {"mode": "averaged"})
        self.assertEqual(merged.metrics.takes, 2)
        self.assertGreaterEqual(merged.metrics.dbfs_spread, 0.0)
        self.assertGreaterEqual(merged.metrics.centroid_spread_hz, 0.0)
        self.assertTrue(np.isfinite(merged.metrics.dbfs))
        self.assertEqual(merged.sample_rate, first.sample_rate)
        self.assertEqual(len(merged.samples), len(first.samples) + len(second.samples))
        self.assertEqual(merged.action["mode"], "averaged")
        self.assertEqual(average_captures([first]), first)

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

    def test_device_labels_distinguish_host_apis(self):
        # Windows exposes the same interface once per host API, so the same
        # "Maono MIC In 1/2" shows up several times. The label must lead with
        # the host API so the entries are distinguishable.
        wasapi = DeviceInfo(
            id="audio:34", name="Maono MIC In 1/2", index=34,
            max_input_channels=2, default_sample_rate=48000.0,
            host_api="Windows WASAPI", is_default=True,
        )
        mme = DeviceInfo(
            id="audio:1", name="Maono MIC In 1/2", index=1,
            max_input_channels=2, default_sample_rate=44100.0, host_api="MME",
        )
        self.assertEqual(wasapi.short_host_api, "WASAPI")
        self.assertEqual(mme.short_host_api, "MME")
        self.assertNotEqual(wasapi.display_name, mme.display_name)
        self.assertTrue(wasapi.display_name.startswith("WASAPI:"))
        self.assertTrue(mme.display_name.startswith("MME:"))

    def test_record_emits_preview_chunks(self):
        chunks = []
        self.backend.record(0.2, {"mode": "strum"}, preview=chunks.append)
        self.assertTrue(chunks)
        self.assertTrue(all(np.asarray(chunk).size for chunk in chunks))

    def test_manager_record_forwards_preview(self):
        manager = AudioManager()
        manager.connect("demo:0")
        chunks = []
        manager.record(0.2, {"mode": "strum"}, preview=chunks.append)
        self.assertTrue(chunks)
        manager.disconnect()

    def test_cancelled_demo_capture_does_not_return_samples(self):
        cancel = threading.Event()
        cancel.set()
        with self.assertRaises(CaptureCancelled):
            self.backend.record(1.0, {"mode": "strum"}, cancel=cancel)

    def test_demo_monitor_streams_blocks_and_stops(self):
        cancel = threading.Event()
        delivered = threading.Event()
        blocks = []

        def on_block(samples):
            blocks.append(samples)
            delivered.set()

        thread = threading.Thread(
            target=self.backend.monitor,
            kwargs={"callback": on_block, "block_size": 1024, "cancel": cancel},
            daemon=True,
        )
        thread.start()
        self.assertTrue(delivered.wait(2.0))
        cancel.set()
        thread.join(2.0)
        self.assertFalse(thread.is_alive())
        self.assertEqual(len(blocks[0]), 1024)
        self.assertTrue(np.isfinite(analyze_samples(blocks[0], 44100).dbfs))

    def test_manager_monitor_uses_connected_backend(self):
        manager = AudioManager()
        manager.connect("demo:0")
        cancel = threading.Event()
        delivered = threading.Event()

        def on_block(_samples):
            delivered.set()

        thread = threading.Thread(
            target=manager.monitor,
            args=(on_block, cancel),
            kwargs={"block_size": 512},
            daemon=True,
        )
        thread.start()
        self.assertTrue(delivered.wait(2.0))
        cancel.set()
        thread.join(2.0)
        self.assertFalse(thread.is_alive())
        manager.disconnect()


if __name__ == "__main__":
    unittest.main()
