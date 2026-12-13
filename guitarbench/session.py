"""State machine for a guided validation run, independent of the GUI."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from .models import GuitarConfig
from .validators import (
    SKIPPED,
    TestDefinition,
    TestResult,
    TestStep,
    build_test_plan,
    evaluate_test,
)


class ValidationSession:
    def __init__(self, config: GuitarConfig):
        self.config = config
        self.plan: list[TestDefinition] = build_test_plan(config)
        self.results: dict[str, TestResult] = {}
        self.references: dict[str, Any] = {}
        self._queue: list[TestDefinition] = []
        self._index = 0
        self._captures: dict[str, list[Any]] = {}
        self.active = False
        self.started_at: str | None = None
        self.finished_at: str | None = None
        self.input_id = ""
        self.input_name = ""
        self.input_is_demo = False

    def rebuild(self) -> None:
        if self.active:
            raise RuntimeError("Stop the current run before changing the guitar configuration")
        self.plan = build_test_plan(self.config)
        available = {test.id for test in self.plan}
        self.results = {key: value for key, value in self.results.items() if key in available}

    @property
    def current_test(self) -> TestDefinition | None:
        if not self.active or not 0 <= self._index < len(self._queue):
            return None
        return self._queue[self._index]

    @property
    def current_step(self) -> TestStep | None:
        test = self.current_test
        if test is None:
            return None
        captures = self._captures.get(test.id, [])
        if len(captures) >= len(test.steps):
            return None
        return test.steps[len(captures)]

    @property
    def current_step_number(self) -> tuple[int, int]:
        test = self.current_test
        if test is None:
            return 0, 0
        return len(self._captures.get(test.id, [])) + 1, len(test.steps)

    @property
    def overall_progress(self) -> tuple[int, int]:
        """Return completed tests and total tests in the active queue."""
        if not self._queue:
            return 0, 0
        return min(self._index, len(self._queue)), len(self._queue)

    @property
    def completed(self) -> bool:
        return bool(self._queue) and not self.active and self._index >= len(self._queue)

    def start(
        self,
        test_ids: list[str] | None = None,
        clear: bool = True,
        input_id: str = "",
        input_name: str = "",
        input_is_demo: bool = False,
    ) -> TestDefinition | None:
        if self.active:
            raise RuntimeError("A validation run is already active")
        definitions = self.plan
        if test_ids is not None:
            wanted = set(test_ids)
            definitions = [test for test in self.plan if test.id in wanted]
        if not definitions:
            return None
        if clear:
            self.results.clear()
            self.references.clear()
        else:
            # A subset run replaces only its selected tests. Unrelated results
            # and pickup references remain available for later selector tests.
            for definition in definitions:
                self.results.pop(definition.id, None)
                if definition.id.startswith("pickup_") and definition.pickup_id:
                    self.references.pop(definition.pickup_id, None)
        self._queue = definitions
        self._index = 0
        self._captures = {}
        self.active = True
        self.started_at = datetime.now(timezone.utc).isoformat()
        self.finished_at = None
        self.input_id = input_id
        self.input_name = input_name
        self.input_is_demo = input_is_demo
        return definitions[0]

    def _finish_current(self, result: TestResult) -> None:
        test = self.current_test
        if test is None:
            return
        self.results[result.id] = result
        if test.id.startswith("pickup_") and test.pickup_id:
            reference = result.metrics.get("reference")
            captures = self._captures.get(test.id, [])
            if captures and reference:
                # Keep the real metrics object for rich spectrum comparisons.
                self.references[test.pickup_id] = captures[0].metrics
        self._captures.pop(test.id, None)
        self._index += 1
        if self._index >= len(self._queue):
            self.active = False
            self.finished_at = datetime.now(timezone.utc).isoformat()

    def add_capture(self, capture: Any) -> TestResult | None:
        test = self.current_test
        step = self.current_step
        if test is None or step is None:
            return None
        self._captures.setdefault(test.id, []).append(capture)
        if len(self._captures[test.id]) < len(test.steps):
            return None
        captures = self._captures[test.id]
        result = evaluate_test(test, captures, self.config, references=self.references)
        source = captures[0]
        result.input_id = getattr(source, "input_id", "") or self.input_id
        result.input_name = getattr(source, "input_name", "") or self.input_name
        result.input_is_demo = bool(getattr(source, "input_is_demo", self.input_is_demo))
        self._finish_current(result)
        return result

    def skip_current(self) -> TestResult | None:
        test = self.current_test
        if test is None:
            return None
        result = TestResult(
            id=test.id,
            title=test.title,
            category=test.category,
            status=SKIPPED,
            summary="Skipped by user; this component was not validated.",
            details="Skipped tests are not passes. Run the test later if this component needs verification.",
            pickup_id=test.pickup_id,
            input_id=self.input_id,
            input_name=self.input_name,
            input_is_demo=self.input_is_demo,
        )
        self._finish_current(result)
        return result

    def stop(self) -> None:
        self.active = False
        self._queue = []
        self._index = 0
        self._captures = {}
        self.finished_at = datetime.now(timezone.utc).isoformat()

    def reset(self) -> None:
        self.stop()
        self.results.clear()
        self.references.clear()
        self.started_at = None
        self.finished_at = None

    def result_for(self, test_id: str) -> TestResult | None:
        return self.results.get(test_id)

    def ordered_results(self) -> list[TestResult]:
        return [self.results[test.id] for test in self.plan if test.id in self.results]

    def status_counts(self) -> dict[str, int]:
        counts = {"pass": 0, "warn": 0, "fail": 0, "skipped": 0, "not_tested": 0}
        for test in self.plan:
            result = self.results.get(test.id)
            counts[result.status if result else "not_tested"] = counts.get(result.status if result else "not_tested", 0) + 1
        return counts
