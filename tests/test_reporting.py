import csv
import json
from pathlib import Path
import tempfile
import unittest

from guitarbench.audio import DemoBackend
from guitarbench.models import GuitarConfig
from guitarbench.reporting import report_document, save_report
from guitarbench.session import ValidationSession


class ReportingTests(unittest.TestCase):
    def completed_session(self):
        config = GuitarConfig.default()
        session = ValidationSession(config)
        session.start(["signal_output", "noise_floor", "pickup_neck"], input_name="Demo Input", input_is_demo=True)
        backend = DemoBackend()
        backend.connect(44100)
        while session.active:
            step = session.current_step
            self.assertIsNotNone(step)
            session.add_capture(backend.record(0.3, step.action))
        return config, session

    def test_all_export_formats(self):
        config, session = self.completed_session()
        with tempfile.TemporaryDirectory() as directory:
            for extension in ("json", "csv", "html"):
                path = save_report(Path(directory) / f"report.{extension}", config, session.ordered_results(), "Demo Input")
                self.assertTrue(path.exists())
                self.assertGreater(path.stat().st_size, 100)
            document = json.loads((Path(directory) / "report.json").read_text())
            self.assertEqual(len(document["results"]), 3)
            self.assertEqual(document["guitar"]["name"], config.name)
            self.assertEqual(document["input"], "Demo Input")
            html = (Path(directory) / "report.html").read_text()
            self.assertIn("Validation report", html)
            self.assertIn("Pickup layout", html)
            self.assertIn("spectral_centroid_hz", html)
            self.assertIn("Demo Input", html)
            self.assertIn(session.ordered_results()[0].timestamp.replace("T", " ")[:19], html)
            with (Path(directory) / "report.csv").open(newline="", encoding="utf-8") as handle:
                rows = list(csv.reader(handle))
            self.assertEqual(rows[0][4:6], ["Details", "Measurements"])
            self.assertEqual(rows[1][4], session.ordered_results()[0].details)
            self.assertIn("capture", rows[1][5])
            self.assertEqual(rows[1][7], "Demo Input")

    def test_summary_counts(self):
        config, session = self.completed_session()
        document = report_document(config, session.ordered_results())
        counts = document["summary"]
        self.assertEqual(sum(counts.values()), 3)
        self.assertEqual(counts["fail"], 0)

    def test_baseline_is_embedded_in_reports(self):
        config, session = self.completed_session()
        results = session.ordered_results()
        baseline = {
            "profile": config.name,
            "created_at": "2026-01-01T00:00:00+00:00",
            "results": [result.to_dict() for result in results],
        }
        document = report_document(config, results, baseline=baseline)
        self.assertEqual(document["baseline"]["profile"], config.name)
        with tempfile.TemporaryDirectory() as directory:
            path = save_report(Path(directory) / "report.html", config, results, baseline=baseline)
            html_text = path.read_text(encoding="utf-8")
            self.assertIn("Saved baseline comparison", html_text)
            self.assertIn("level +0.0 dB", html_text)


if __name__ == "__main__":
    unittest.main()
