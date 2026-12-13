import json
from pathlib import Path
import tempfile
import unittest

from guitarbench.models import GuitarConfig
from guitarbench.storage import AppSettings, ProfileStore, SettingsStore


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
            self.assertEqual(repaired.capture_duration, 1.4)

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
