from __future__ import annotations

import unittest

from guitarbench import readout
from guitarbench.audio import DemoBackend
from guitarbench.models import GuitarConfig
from guitarbench.session import ValidationSession


class StubMetrics:
    """Minimal stand-in for an analyzed block."""

    def __init__(self, levels, dbfs=-20.0):
        self.band_levels = tuple(float(v) for v in levels)
        self.dbfs = float(dbfs)


NECK = [-2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 2.0, 1.0, 0.0, -1.0]
BRIDGE = [3.0, 2.0, 1.0, 0.0, -1.0, -2.0, -1.0, 0.0, 1.0, 2.0]
DARK = [-4.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
SPLIT = [-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 2.0, 1.0, 0.0]


def synthetic_model() -> readout.ReadoutModel:
    return readout.ReadoutModel(
        profile="Synthetic",
        created_at="2026-01-01T00:00:00+00:00",
        pickups={
            "neck": {"label": "Neck", "shape": NECK, "dbfs": -20.0},
            "bridge": {"label": "Bridge", "shape": BRIDGE, "dbfs": -19.0},
        },
        varicoil={"neck": [
            {"knob": 0.0, "shape": NECK, "dbfs": -20.0},
            {"knob": 10.0, "shape": SPLIT, "dbfs": -25.0},
        ]},
        tone={"neck": [
            {"knob": 10.0, "shape": NECK, "dbfs": -20.0},
            {"knob": 0.0, "shape": DARK, "dbfs": -20.0},
        ]},
        volume={"neck": [
            {"knob": 10.0, "dbfs": -20.0},
            {"knob": 5.0, "dbfs": -30.0},
            {"knob": 0.0, "dbfs": -70.0},
        ]},
    )


class ModelTests(unittest.TestCase):
    def test_estimate_identifies_pickup_and_positions(self):
        model = synthetic_model()
        # A constant level offset must not change the shape-based pickup match.
        self.assertEqual(readout.estimate(model, StubMetrics([v + 6.0 for v in NECK], -14.0)).pickup, "neck")
        self.assertEqual(readout.estimate(model, StubMetrics(BRIDGE, -19.0)).pickup, "bridge")

        varicoil_high = readout.estimate(model, StubMetrics(SPLIT, -25.0))
        self.assertIsNotNone(varicoil_high.varicoil)
        self.assertGreater(varicoil_high.varicoil, 7.0)

        tone_dark = readout.estimate(model, StubMetrics(DARK, -20.0))
        self.assertIsNotNone(tone_dark.tone)
        self.assertLess(tone_dark.tone, 3.0)

        volume_mid = readout.estimate(model, StubMetrics(NECK, -30.0))
        self.assertIsNotNone(volume_mid.volume)
        self.assertAlmostEqual(volume_mid.volume, 5.0, delta=1.0)

    def test_estimate_without_model_is_empty(self):
        estimate = readout.estimate(None, StubMetrics(NECK, -20.0))
        self.assertTrue(estimate.is_empty())
        self.assertTrue(estimate.notes)

    def test_model_roundtrip(self):
        model = synthetic_model()
        restored = readout.ReadoutModel.from_dict(model.to_dict())
        self.assertIsNotNone(restored)
        self.assertEqual(set(restored.pickups), {"neck", "bridge"})
        self.assertIn("neck", restored.volume)
        self.assertEqual(readout.ReadoutModel.from_dict({"profile": "x"}), None)


class BuildModelTests(unittest.TestCase):
    def feature_config(self) -> GuitarConfig:
        config = GuitarConfig.default()
        config.pickups[0].kind = "single_coil"  # bridge humbucker stays splittable
        config.master_tone = True
        config.individual_tones = False
        config.varicoil_knob = True
        config.varicoil_scope = "shared"
        config.coil_split = "none"
        return config.validate()

    def run_bench(self, config):
        backend = DemoBackend()
        backend.connect(44100)
        session = ValidationSession(config)
        session.start()
        guard = 0
        while session.active and guard < 120:
            guard += 1
            session.add_capture(backend.record(0.28, session.current_step.action))
        self.assertFalse(session.active)
        return backend, session

    def test_build_model_from_a_bench_run(self):
        config = self.feature_config()
        backend, session = self.run_bench(config)
        model = readout.build_model(config, session.ordered_results())
        self.assertIsNotNone(model)
        self.assertEqual(set(model.pickups), {"neck", "bridge"})
        self.assertIn("bridge", model.varicoil)
        self.assertIn("neck", model.tone)
        self.assertIn("neck", model.volume)

        estimate = readout.estimate(model, backend.record(0.3, {"mode": "pickup", "pickup_id": "neck", "pickup_kind": "single_coil", "pickup_position": "neck"}).metrics)
        self.assertEqual(estimate.pickup, "neck")

    def test_build_model_without_results_returns_none(self):
        self.assertIsNone(readout.build_model(self.feature_config(), []))


if __name__ == "__main__":
    unittest.main()