"""Listening-test logic and audio playback helpers."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import math
import random
from typing import Any

import numpy as np

EPS = 1e-12


class PlaybackError(RuntimeError):
    pass


class PlaybackEngine:
    """Thin wrapper around sounddevice; no file/playback state is persisted."""

    def __init__(self) -> None:
        self.available = True
        try:
            import sounddevice  # noqa: F401
        except Exception:
            self.available = False

    def play(self, samples: np.ndarray, sample_rate: int) -> None:
        if not self.available:
            raise PlaybackError("sounddevice is not available; playback needs an audio output device and sounddevice.")
        try:
            import sounddevice as sd  # type: ignore
        except Exception as exc:  # pragma: no cover
            raise PlaybackError(f"sounddevice could not be imported: {exc}") from exc
        data = np.asarray(samples, dtype=np.float32)
        if data.ndim == 2 and data.shape[1] == 1:
            data = data[:, 0]
        peak = float(np.max(np.abs(data))) if data.size else 0.0
        if peak > 1.5:
            data = data / peak * 1.2
        try:
            sd.stop()
            sd.play(data, int(sample_rate), blocking=False)
        except Exception as exc:
            raise PlaybackError(f"Could not start playback: {exc}") from exc

    def stop(self) -> None:
        if self.available:
            try:
                import sounddevice as sd  # type: ignore

                sd.stop()
            except Exception:
                pass


def binomial_two_sided_p(k: int, n: int, p: float = 0.5) -> float | None:
    if n <= 0:
        return None
    if n > 2000:
        # Normal approximation for absurdly long sessions; keeps UI responsive.
        mean = n * p
        sd = math.sqrt(n * p * (1.0 - p))
        if sd <= 0:
            return None
        z = abs(k - mean) / sd
        return float(math.erfc(z / math.sqrt(2.0)))

    def prob(x: int) -> float:
        return math.comb(n, x) * (p ** x) * ((1.0 - p) ** (n - x))

    observed = prob(k)
    return float(min(1.0, sum(prob(x) for x in range(n + 1) if prob(x) <= observed + 1e-15)))


@dataclass
class Trial:
    trial_number: int
    answer: str
    confidence: int
    correct: bool | None
    actual: str
    x_label: str = ""
    mode: str = "original"
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return {
            "trial_number": self.trial_number,
            "answer": self.answer,
            "confidence": int(self.confidence),
            "correct": self.correct,
            "actual": self.actual,
            "mode": self.mode,
            "timestamp": self.timestamp,
        }


class ListeningSession:
    """ABX, blind A/B preference, or open A/B playback for two recordings.

    ``original`` and ``loudness-matched`` tests are distinct sessions and their
    trials are never pooled by default.  Open A/B listening is deliberately
    unscored: only ABX and blind preference produce saved trial records.
    """

    def __init__(
        self,
        a_id: str,
        b_id: str,
        *,
        test_type: str = "ABX",
        mode: str = "original",
        rng: random.Random | None = None,
    ) -> None:
        self.a_id = a_id
        self.b_id = b_id
        raw_type = str(test_type).strip().lower()
        if raw_type == "abx":
            self.test_type = "ABX"
        elif raw_type in ("open", "ab", "a/b", "a/b (open)", "open_ab"):
            self.test_type = "open"
        else:
            self.test_type = "preference"
        self.mode = "matched" if str(mode).lower().replace("-", "_") == "matched" else "original"
        self.rng = rng or random.Random()
        self.trials: list[Trial] = []
        self._pending_answer: str | None = None
        self._pending_actual: str = ""
        self._pending_x_is_a: bool | None = None
        self._pending_order: tuple[str, str] | None = None

    def new_trial(self) -> dict[str, Any]:
        """Prepare a new randomized trial without revealing X/order to the UI."""
        if self.test_type == "ABX":
            self._pending_x_is_a = self.rng.choice([True, False])
            self._pending_actual = "A" if self._pending_x_is_a else "B"
            self._pending_order = ("A", "B")
            return {"trial_number": len(self.trials) + 1, "test_type": "ABX", "x_is_hidden": True}
        if self.test_type == "open":
            self._pending_order = ("A", "B")
            self._pending_actual = ""
            self._pending_x_is_a = None
            return {"trial_number": len(self.trials) + 1, "test_type": "open"}
        # Blind preference: randomize which recording is presented first/second.
        first = self.rng.choice(["A", "B"])
        second = "B" if first == "A" else "A"
        self._pending_order = (first, second)
        self._pending_actual = ""
        self._pending_x_is_a = None
        return {"trial_number": len(self.trials) + 1, "test_type": "preference", "first_label": first, "second_label": second}

    def x_actual_key(self) -> str:
        """Internal key for playing X (never display to the listener before answering)."""
        if self.test_type != "ABX" or self._pending_x_is_a is None:
            raise RuntimeError("Call new_trial() for an ABX trial first")
        return "A" if self._pending_x_is_a else "B"

    def preference_order(self) -> tuple[str, str]:
        if self.test_type == "preference" and self._pending_order is not None:
            return self._pending_order
        return ("A", "B")

    def submit(self, answer: str, confidence: int = 3) -> Trial:
        confidence = max(1, min(5, int(confidence)))
        if self.test_type == "open":
            raise RuntimeError("Open A/B listening has no scored answer; use ABX or blind A/B preference to record a trial")
        if self.test_type == "ABX":
            if self._pending_x_is_a is None:
                raise RuntimeError("Call new_trial() before submit()")
            ans = answer.upper()
            if ans not in ("A", "B"):
                raise ValueError("ABX answer must be A or B")
            correct = ans == self._pending_actual
            trial = Trial(
                trial_number=len(self.trials) + 1,
                answer=ans,
                confidence=confidence,
                correct=correct,
                actual=self._pending_actual,
                x_label="X",
                mode=self.mode,
            )
            self._pending_x_is_a = None
        else:
            ans = answer.lower()
            if ans not in ("first", "second", "a", "b"):
                raise ValueError("Preference answer must be first/second (or A/B)")
            order = self._pending_order or ("A", "B")
            if ans in ("first", "a"):
                chosen = order[0]
            else:
                chosen = order[1]
            trial = Trial(
                trial_number=len(self.trials) + 1,
                answer=chosen,
                confidence=confidence,
                correct=None,
                actual="preferred:" + chosen,
                x_label="",
                mode=self.mode,
            )
            self._pending_order = None
        self.trials.append(trial)
        return trial

    def summary(self) -> dict[str, Any]:
        n = len(self.trials)
        out: dict[str, Any] = {
            "a_id": self.a_id,
            "b_id": self.b_id,
            "test_type": self.test_type,
            "mode": self.mode,
            "trials": n,
            "mean_confidence": float(np.mean([t.confidence for t in self.trials])) if n else None,
            "trial_details": [t.to_dict() for t in self.trials],
        }
        if self.test_type == "ABX":
            hits = sum(1 for t in self.trials if t.correct)
            out.update({
                "correct": hits,
                "detection_pct": float(100.0 * hits / n) if n else None,
                "p_value_two_sided": binomial_two_sided_p(hits, n),
            })
        elif self.test_type == "open":
            out["unscored"] = True
        else:
            first_hits = sum(1 for t in self.trials if t.answer == "A")
            second_hits = n - first_hits
            out.update({
                "preferred_a": int(first_hits),
                "preferred_b": int(second_hits),
                "preference_pct_a": float(100.0 * first_hits / n) if n else None,
                "preference_pct_b": float(100.0 * second_hits / n) if n else None,
                "p_value_two_sided": binomial_two_sided_p(max(first_hits, second_hits), n),
            })
        return out


def summarize_saved_trials(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Summarise stored trial dictionaries (from ProjectState.listening_results)."""
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for item in results:
        if not isinstance(item, dict):
            continue
        key = (str(item.get("a_id", "")), str(item.get("b_id", "")), str(item.get("mode", "original")))
        grouped.setdefault(key, []).append(item)
    out: list[dict[str, Any]] = []
    for (a_id, b_id, mode), trials in grouped.items():
        test_type = str(trials[0].get("test_type", "ABX"))
        n = len(trials)
        entry: dict[str, Any] = {
            "a_id": a_id, "b_id": b_id, "mode": mode, "test_type": test_type,
            "trials": n,
            "mean_confidence": float(np.mean([t.get("confidence", 3) for t in trials])) if n else None,
        }
        if test_type == "ABX":
            hits = sum(1 for t in trials if t.get("correct"))
            entry.update({
                "correct": hits,
                "detection_pct": float(100.0 * hits / n) if n else None,
                "p_value_two_sided": binomial_two_sided_p(hits, n),
            })
        else:
            pref_a = sum(1 for t in trials if t.get("answer") == "A")
            entry.update({
                "preferred_a": pref_a,
                "preferred_b": n - pref_a,
                "preference_pct_a": float(100.0 * pref_a / n) if n else None,
                "preference_pct_b": float(100.0 * (n - pref_a) / n) if n else None,
                "p_value_two_sided": binomial_two_sided_p(max(pref_a, n - pref_a), n),
            })
        out.append(entry)
    return out
