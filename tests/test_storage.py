import json
from pathlib import Path
import tempfile
import unittest

from guitarbench.models import GuitarConfig
from guitarbench.storage import AppSettings, BaselineStore, ProfileStore, ReadoutModelStore, SettingsStore
from guitarbench.validators import TestResult


class StorageTests(unittest.TestCase):
    def test_profile_roundtrip_and_delete(self):
        with tempfile.TemporaryDirectory() as directory:
            store = ProfileStore(Path(directory))
            config = GuitarConfig.default()
            config.name = "Bench Guitar"
            config.notes = "Test profile"
            store.save(config)
            self.assertEqual(store.names(), ["Bench Guitar"])
            self.assertEqual(store.get("bench guitar").to_dict(), config.to_dict())
            self.assertTrue(store.delete("BENCH GUITAR"))
            self.assertEqual(store.names(), [])

    def test_profile_import_from_report(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "report.json"
            config = GuitarConfig.default()
            path.write_text(json.dumps({"guitar": config.to_dict(), "results": []}), encoding="utf-8")
            imported = ProfileStore.import_file(path)
            self.assertEqual(imported.to_dict(), config.to_dict())

    def test_settings_are_persisted_and_repaired(self):
        with tempfile.TemporaryDirectory() as directory:
            store = SettingsStore(Path(directory))
            store.save(AppSettings(sample_rate=48000, capture_duration=1.8, recent_device="audio:2"))
            loaded = store.load()
            self.assertEqual(loaded.sample_rate, 48000)
            self.assertEqual(loaded.capture_duration, 1.8)
            self.assertEqual(loaded.recent_device, "audio:2")
            store.path.write_text(json.dumps({"sample_rate": 123, "capture_duration": "bad"}), encoding="utf-8")
            repaired = store.load()
            self.assertEqual(repaired.sample_rate, 44100)
            self.assertEqual(repaired.capture_duration, 5.0)
            self.assertEqual(repaired.capture_takes, 1)

    def test_takes_setting_is_clamped(self):
        with tempfile.TemporaryDirectory() as directory:
            store = SettingsStore(Path(directory))
            store.save(AppSettings(capture_takes=4))
            self.assertEqual(store.load().capture_takes, 4)
            store.path.write_text(json.dumps({"capture_takes": "lots"}), encoding="utf-8")
            self.assertEqual(store.load().capture_takes, 1)
            store.path.write_text(json.dumps({"capture_takes": 99}), encoding="utf-8")
            self.assertEqual(store.load().capture_takes, 5)

    def test_baseline_roundtrip_and_delete(self):
        with tempfile.TemporaryDirectory() as directory:
            store = BaselineStore(Path(directory))
            result = TestResult(id="pickup_neck", title="Neck pickup", category="pickups", status="pass", summary="ok")
            record = store.save("Bench Guitar", [result])
            self.assertEqual(record["profile"], "Bench Guitar")
            loaded = store.get("bench guitar")
            self.assertIsNotNone(loaded)
            self.assertEqual(loaded["results"][0]["id"], "pickup_neck")
            self.assertTrue(store.delete("BENCH GUITAR"))
            self.assertIsNone(store.get("Bench Guitar"))

    def test_baseline_requires_a_profile_name(self):
        with tempfile.TemporaryDirectory() as directory:
            store = BaselineStore(Path(directory))
            with self.assertRaises(ValueError):
                store.save("   ", [])

    def test_readout_model_store_roundtrip(self):
        with tempfile.TemporaryDirectory() as directory:
            store = ReadoutModelStore(Path(directory))
            saved = store.save("Bench Guitar", {"profile": "Bench Guitar", "pickups": {"neck": {"shape": [0.0]}}})
            self.assertEqual(saved["profile"], "Bench Guitar")
            loaded = store.get("bench guitar")
            self.assertIsNotNone(loaded)
            self.assertIn("neck", loaded["pickups"])
            self.assertTrue(store.delete("BENCH GUITAR"))
            self.assertIsNone(store.get("Bench Guitar"))

    def test_readout_model_store_requires_a_profile_name(self):
        with tempfile.TemporaryDirectory() as directory:
            store = ReadoutModelStore(Path(directory))
            with self.assertRaises(ValueError):
                store.save("", {"pickups": {}})

    def test_corrupt_profiles_are_not_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            store = ProfileStore(Path(directory))
            damaged = b'{"profiles": ['
            store.path.write_bytes(damaged)
            with self.assertRaises(ValueError):
                store.save(GuitarConfig.default())
            self.assertEqual(store.path.read_bytes(), damaged)


if __name__ == "__main__":
    unittest.main()
