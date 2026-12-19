import time
import unittest

import numpy as np

from guitarbench.analysis import AudioCapture, analyze_samples
from guitarbench.audio import DemoBackend
from guitarbench.models import GuitarConfig
from guitarbench.session import ValidationSession
from guitarbench.validators import (
    FAIL,
    PASS,
    WARN,
    TestDefinition,
    TestStep,
    build_test_plan,
    evaluate_test,
)


def make_capture(cutoff: float = 3000.0, level: float = 0.2, action: dict | None = None):
    backend = DemoBackend()
    backend.connect(44100)
    rng = np.random.default_rng(1234)
    samples = backend._chord(44100, 0.45, cutoff, level, rng)
    return AudioCapture(
        samples=samples,
        sample_rate=44100,
        action=dict(action or {}),
        metrics=analyze_samples(samples, 44100),
        timestamp=time.time(),
    )


def make_hum_capture(
    hum: bool = True,
    hum_scale: float = 1.0,
    action: dict | None = None,
    seconds: float = 1.0,
):
    rate = 44100
    rng = np.random.default_rng(4321)
    t = np.arange(int(rate * seconds)) / rate
    samples = rng.normal(0.0, 0.00035, t.size)
    if hum:
        samples += hum_scale * (
            0.00025 * np.sin(2 * np.pi * 50.0 * t)
            + 0.00013 * np.sin(2 * np.pi * 100.0 * t)
        )
    return AudioCapture(
        samples=samples,
        sample_rate=rate,
        action=dict(action or {}),
        metrics=analyze_samples(samples, rate),
        timestamp=time.time(),
    )


def feature_rich_config():
    config = GuitarConfig.default()
    config.name = "Test Guitar"
    config.pickups[0].kind = "single_coil"
    config.pickups[1].kind = "humbucker"
    config.master_volume = True
    config.individual_volumes = True
    config.master_tone = True
    config.individual_tones = True
    config.coil_split = "global"
    config.varicoil_switch = True
    config.varicoil_knob = True
    config.phase_switch = True
    config.series_parallel_switch = True
    return config.validate()


class PlanTests(unittest.TestCase):
    def test_plan_includes_every_configured_feature(self):
        plan = build_test_plan(feature_rich_config())
        ids = {test.id for test in plan}
        for expected in (
            "signal_output",
            "noise_floor",
            "pickup_neck",
            "pickup_bridge",
            "selector_routing",
            "volume_neck",
            "master_volume",
            "tone_neck",
            "master_tone_neck",
            "master_tone_bridge",
            "coil_split_bridge",
            "varicoil_switch",
            "varicoil_knob",
            "varicoil_hum",
            "phase_switch",
            "series_parallel",
        ):
            self.assertIn(expected, ids)
        self.assertNotIn("coil_split_neck", ids)  # A single coil cannot be split.

    def test_minimal_config_has_no_control_tests(self):
        config = GuitarConfig.default()
        config.individual_volumes = False
        config.individual_tones = False
        config.selector_positions = 0
        config.validate()
        ids = {test.id for test in build_test_plan(config)}
        self.assertEqual(ids, {"signal_output", "noise_floor", "pickup_neck", "pickup_bridge"})


class CorrectnessTests(unittest.TestCase):
    def test_bridge_darker_than_neck_fails(self):
        config = GuitarConfig.default()
        config.validate()
        definition = TestDefinition(
            id="pickup_bridge",
            title="Bridge pickup output",
            category="Pickups",
            description="",
            steps=[TestStep("pickup", "Play", "", {"mode": "pickup"})],
            pickup_id="bridge",
        )
        neck_reference = make_capture(cutoff=6500.0, level=0.2)
        bridge_reference = make_capture(cutoff=1800.0, level=0.2)
        result = evaluate_test(definition, [bridge_reference], config, {"neck": neck_reference.metrics})
        self.assertEqual(result.status, FAIL)
        self.assertLess(result.metrics["relationship"]["centroid_gap_hz"], 0)

    def test_split_resistance_near_full_fails(self):
        config = GuitarConfig.default()
        config.pickups[1].dc_resistance = 8.0
        config.pickups[1].dc_resistance_split = 7.6
        config.validate()
        definition = TestDefinition(
            id="pickup_bridge",
            title="Bridge pickup output",
            category="Pickups",
            description="",
            steps=[TestStep("pickup", "Play", "", {"mode": "pickup"})],
            pickup_id="bridge",
        )
        result = evaluate_test(definition, [make_capture()], config, {})
        self.assertEqual(result.status, FAIL)

    def test_varicoil_ladder_detects_a_real_sweep(self):
        config = GuitarConfig.default()
        config.validate()
        definition = TestDefinition(
            id="varicoil_knob",
            title="VariCoil sweep",
            category="VariCoil",
            description="",
            steps=[],
            pickup_id="bridge",
        )
        backend = DemoBackend()
        backend.connect(44100)
        captures = [
            backend.record(0.3, {"mode": "varicoil_ladder", "pickup_id": "bridge", "knob": knob})
            for knob in (0, 2, 4, 6, 8, 10)
        ]
        result = evaluate_test(definition, captures, config)
        self.assertIn(result.status, {PASS, WARN})
        self.assertGreater(result.metrics["pickups"]["bridge"]["span_centroid_hz"], 40)

    def test_varicoil_ladder_with_no_change_fails(self):
        config = GuitarConfig.default()
        config.validate()
        definition = TestDefinition(
            id="varicoil_knob",
            title="VariCoil sweep",
            category="VariCoil",
            description="",
            steps=[],
            pickup_id="bridge",
        )
        captures = [
            make_capture(action={"pickup_id": "bridge", "knob": knob})
            for knob in (0, 2, 4, 6, 8, 10)
        ]
        result = evaluate_test(definition, captures, config)
        self.assertEqual(result.status, FAIL)

    def test_varicoil_hum_reduction_passes(self):
        config = GuitarConfig.default()
        config.validate()
        definition = TestDefinition(
            id="varicoil_hum",
            title="VariCoil hum rejection",
            category="VariCoil",
            description="",
            steps=[],
            pickup_id="bridge",
        )
        split = make_hum_capture(True, 1.0, {"pickup_id": "bridge", "end": "split"})
        humbucker = make_hum_capture(False, 0.0, {"pickup_id": "bridge", "end": "humbucker"})
        result = evaluate_test(definition, [split, humbucker], config)
        self.assertEqual(result.status, PASS)
        self.assertGreater(result.metrics["pickups"]["bridge"]["reduction_db"], 6.0)

    def test_varicoil_hum_no_reduction_fails(self):
        config = GuitarConfig.default()
        config.validate()
        definition = TestDefinition(
            id="varicoil_hum",
            title="VariCoil hum rejection",
            category="VariCoil",
            description="",
            steps=[],
            pickup_id="bridge",
        )
        split = make_hum_capture(True, 1.0, {"pickup_id": "bridge", "end": "split"})
        humbucker = make_hum_capture(True, 1.0, {"pickup_id": "bridge", "end": "humbucker"})
        result = evaluate_test(definition, [split, humbucker], config)
        self.assertEqual(result.status, FAIL)

    def test_varicoil_hum_weak_reduction_warns(self):
        config = GuitarConfig.default()
        config.validate()
        definition = TestDefinition(
            id="varicoil_hum",
            title="VariCoil hum rejection",
            category="VariCoil",
            description="",
            steps=[],
            pickup_id="bridge",
        )
        split = make_hum_capture(True, 1.0, {"pickup_id": "bridge", "end": "split"})
        humbucker = make_hum_capture(True, 0.7, {"pickup_id": "bridge", "end": "humbucker"})
        result = evaluate_test(definition, [split, humbucker], config)
        self.assertEqual(result.status, WARN)
        self.assertGreaterEqual(result.metrics["pickups"]["bridge"]["reduction_db"], 3.0)
        self.assertLess(result.metrics["pickups"]["bridge"]["reduction_db"], 6.0)

    def test_varicoil_hum_reversed_fails(self):
        config = GuitarConfig.default()
        config.validate()
        definition = TestDefinition(
            id="varicoil_hum",
            title="VariCoil hum rejection",
            category="VariCoil",
            description="",
            steps=[],
            pickup_id="bridge",
        )
        split = make_hum_capture(True, 0.3, {"pickup_id": "bridge", "end": "split"})
        humbucker = make_hum_capture(True, 1.0, {"pickup_id": "bridge", "end": "humbucker"})
        result = evaluate_test(definition, [split, humbucker], config)
        self.assertEqual(result.status, FAIL)
        self.assertLess(result.metrics["pickups"]["bridge"]["reduction_db"], 0.0)

    def test_tone_wired_as_volume_fails(self):
        config = GuitarConfig.default()
        config.validate()
        definition = TestDefinition(
            id="master_tone",
            title="Master tone",
            category="Tone",
            description="",
            steps=[],
        )
        bright = make_capture(cutoff=3000.0, level=0.4, action={"knob": 10})
        quiet = make_capture(cutoff=3000.0, level=0.04, action={"knob": 0})
        result = evaluate_test(definition, [bright, quiet], config)
        self.assertEqual(result.status, FAIL)
        self.assertIn("volume", result.summary.lower())

    def test_volume_clipping_is_not_a_silent_pass(self):
        config = GuitarConfig.default()
        config.validate()
        definition = TestDefinition(
            id="master_volume",
            title="Master volume",
            category="Volume",
            description="",
            steps=[],
        )
        full = make_capture(level=0.95, action={"knob": 10})
        # Force a clipped capture; the analyzer marks samples at full scale.
        full.metrics = analyze_samples(np.clip(full.samples * 4.0, -1.0, 1.0), 44100)
        quiet = make_capture(level=0.01, action={"knob": 0})
        result = evaluate_test(definition, [full, quiet], config)
        self.assertEqual(result.status, WARN)
        self.assertTrue(result.metrics["warnings"])

    def test_combined_pickup_cancellation_fails(self):
        config = GuitarConfig.default()
        config.validate()
        definition = TestDefinition(
            id="selector_routing",
            title="Selector",
            category="Selector",
            description="",
            steps=[
                TestStep(
                    "both",
                    "Both",
                    "",
                    {
                        "mode": "selector",
                        "active_pickups": ["neck", "bridge"],
                        "active_kinds": ["humbucker", "humbucker"],
                    },
                )
            ],
        )
        neck = make_capture(cutoff=2500.0, level=0.2)
        bridge = make_capture(cutoff=3200.0, level=0.2)
        cancelled = make_capture(cutoff=2800.0, level=0.02)
        result = evaluate_test(
            definition, [cancelled], config, {"neck": neck.metrics, "bridge": bridge.metrics}
        )
        self.assertEqual(result.status, FAIL)
        self.assertEqual(result.metrics["phase_failures"], 1)


class SessionTests(unittest.TestCase):
    def test_demo_session_runs_to_completion_and_is_mostly_healthy(self):
        config = feature_rich_config()
        session = ValidationSession(config)
        backend = DemoBackend()
        backend.connect(44100)
        session.start()
        guard = 0
        while session.active and guard < 80:
            guard += 1
            test = session.current_test
            step = session.current_step
            self.assertIsNotNone(test)
            self.assertIsNotNone(step)
            sessions_capture = backend.record(0.38, step.action)
            session.add_capture(sessions_capture)
        self.assertFalse(session.active)
        self.assertEqual(len(session.ordered_results()), len(session.plan))
        counts = session.status_counts()
        self.assertEqual(counts["fail"], 0, [result.summary for result in session.ordered_results() if result.status == "fail"])
        self.assertGreater(counts[PASS], len(session.plan) // 2)

    def test_skip_is_never_a_pass(self):
        session = ValidationSession(GuitarConfig.default())
        session.start(["signal_output"])
        result = session.skip_current()
        self.assertIsNotNone(result)
        self.assertEqual(result.status, "skipped")
        self.assertFalse(session.active)

    def test_subset_runs_preserve_results_and_references(self):
        session = ValidationSession(GuitarConfig.default())
        backend = DemoBackend()
        backend.connect(44100)

        def complete(test_id, input_name):
            session.start([test_id], clear=False, input_name=input_name)
            while session.active:
                step = session.current_step
                self.assertIsNotNone(step)
                session.add_capture(backend.record(0.2, step.action))

        complete("pickup_neck", "First input")
        self.assertIn("neck", session.references)
        complete("pickup_bridge", "Second input")
        self.assertEqual(set(session.results), {"pickup_neck", "pickup_bridge"})
        self.assertEqual(set(session.references), {"neck", "bridge"})
        self.assertEqual(session.results["pickup_neck"].input_name, "First input")
        self.assertEqual(session.results["pickup_bridge"].input_name, "Second input")

        complete("selector_routing", "Second input")
        self.assertIn("selector_routing", session.results)
        self.assertEqual(set(session.references), {"neck", "bridge"})


if __name__ == "__main__":
    unittest.main()
