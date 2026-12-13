import unittest

from guitarbench.audio import DemoBackend
from guitarbench.models import GuitarConfig
from guitarbench.session import ValidationSession
from guitarbench.validators import PASS, build_test_plan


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
            "master_tone",
            "coil_split_bridge",
            "varicoil_switch",
            "varicoil_knob",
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
