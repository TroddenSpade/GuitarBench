"""Calibrated live readout of pickup, VariCoil, tone, and volume.

The guided bench is the correctness layer: it decides pass/check/fail from
physical rules and cannot "learn" a fault.  This module is the descriptive
layer used by the Live monitor.  It builds a small per-profile model from the
captures a bench run already takes, then estimates where the controls sit for
whatever is arriving on the input.

It is deliberately approximate.  Tone and VariCoil both reshape the spectrum,
so the estimate is reported with a confidence rather than as a measurement.
The bench verdict and your ears remain authoritative.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import math
from typing import Any

_SHAPE_POOR = 6.0


def _finite(value: Any, default: float = 0.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if math.isfinite(number) else default


def _levels(source: Any) -> list[float]:
    """Read band levels from a SignalMetrics object or a metrics dict."""
    if source is None:
        return []
    if isinstance(source, dict):
        levels = source.get("band_levels") or []
    else:
        levels = getattr(source, "band_levels", ()) or ()
    values: list[float] = []
    for item in levels:
        try:
            number = float(item)
        except (TypeError, ValueError):
            return []
        if math.isfinite(number):
            values.append(number)
    return values


def normalized_shape(source: Any) -> list[float]:
    """Spectral shape: band levels with the overall level removed."""
    levels = _levels(source)
    if not levels:
        return []
    mean = sum(levels) / len(levels)
    return [round(level - mean, 4) for level in levels]


def shape_distance(first: Any, second: Any) -> float:
    a = list(first or [])
    b = list(second or [])
    if not a or len(a) != len(b):
        return 999.0
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)) / len(a))


def _confidence(best: float, runner: float | None = None) -> float:
    if best >= 999.0:
        return 0.0
    score = max(0.0, min(1.0, 1.0 - best / _SHAPE_POOR))
    if runner is not None and runner < 900.0:
        margin = max(0.0, runner - best)
        score *= max(0.2, min(1.0, 0.25 + margin / 2.0))
    return round(score, 2)


def _nearest(shape: list[float], points: list[dict], key: str = "shape") -> tuple[dict | None, float, float | None]:
    scored = []
    for point in points or []:
        candidate = point.get(key)
        if not candidate:
            continue
        scored.append((point, shape_distance(shape, candidate)))
    if not scored:
        return None, 999.0, None
    scored.sort(key=lambda item: item[1])
    best_point, best_distance = scored[0]
    runner = scored[1][1] if len(scored) > 1 else None
    return best_point, best_distance, runner


@dataclass
class ReadoutEstimate:
    pickup: str | None = None
    pickup_confidence: float = 0.0
    varicoil: float | None = None
    varicoil_confidence: float = 0.0
    tone: float | None = None
    tone_confidence: float = 0.0
    volume: float | None = None
    volume_confidence: float = 0.0
    notes: list[str] = field(default_factory=list)

    def is_empty(self) -> bool:
        return self.pickup is None and self.varicoil is None and self.tone is None and self.volume is None


@dataclass
class ReadoutModel:
    profile: str = ""
    created_at: str = ""
    pickups: dict[str, dict] = field(default_factory=dict)
    varicoil: dict[str, list[dict]] = field(default_factory=dict)
    tone: dict[str, list[dict]] = field(default_factory=dict)
    volume: dict[str, list[dict]] = field(default_factory=dict)
    varicoil_zero: str = "humbucker"
    varicoil_steps: int = 6

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": 1,
            "profile": self.profile,
            "created_at": self.created_at,
            "pickups": self.pickups,
            "varicoil": self.varicoil,
            "tone": self.tone,
            "volume": self.volume,
            "varicoil_zero": self.varicoil_zero,
            "varicoil_steps": self.varicoil_steps,
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "ReadoutModel | None":
        if not isinstance(value, dict):
            return None
        pickups = value.get("pickups")
        if not isinstance(pickups, dict) or not pickups:
            return None
        return cls(
            profile=str(value.get("profile", "")),
            created_at=str(value.get("created_at", "")),
            pickups={str(key): item for key, item in pickups.items() if isinstance(item, dict)},
            varicoil={
                str(key): [point for point in curve if isinstance(point, dict)]
                for key, curve in (value.get("varicoil") or {}).items()
                if isinstance(curve, list)
            },
            tone={
                str(key): [point for point in curve if isinstance(point, dict)]
                for key, curve in (value.get("tone") or {}).items()
                if isinstance(curve, list)
            },
            volume={
                str(key): [point for point in curve if isinstance(point, dict)]
                for key, curve in (value.get("volume") or {}).items()
                if isinstance(curve, list)
            },
            varicoil_zero=str(value.get("varicoil_zero", "humbucker")),
            varicoil_steps=int(_finite(value.get("varicoil_steps"), 6)),
        )


def _curve_points(curve: Any) -> list[dict]:
    points = []
    for item in curve or []:
        if not isinstance(item, dict):
            continue
        shape = item.get("shape")
        if not shape:
            continue
        points.append(
            {
                "knob": round(_finite(item.get("knob")), 2),
                "shape": [round(_finite(value), 4) for value in shape],
                "dbfs": round(_finite(item.get("dbfs"), -120.0), 2),
                "centroid_hz": round(_finite(item.get("centroid_hz")), 1),
            }
        )
    return points


def _level_points(curve: Any) -> list[dict]:
    points = []
    for item in curve or []:
        if not isinstance(item, dict):
            continue
        points.append(
            {
                "knob": round(_finite(item.get("knob")), 2),
                "dbfs": round(_finite(item.get("dbfs"), -120.0), 2),
            }
        )
    return points


def _reference_metrics(result: Any) -> dict:
    metrics = getattr(result, "metrics", {}) or {}
    reference = metrics.get("reference")
    if isinstance(reference, dict) and reference.get("band_levels"):
        return reference
    capture = metrics.get("capture")
    if isinstance(capture, dict):
        return capture
    return metrics


def build_model(config: Any, results: list[Any], profile_name: str | None = None) -> ReadoutModel | None:
    """Build a readout model from a completed (or partial) bench run."""
    by_id = {getattr(result, "id", ""): result for result in results}
    pickups: dict[str, dict] = {}
    for pickup in getattr(config, "pickups", []):
        result = by_id.get(f"pickup_{pickup.id}")
        if result is None:
            continue
        reference = _reference_metrics(result)
        shape = normalized_shape(reference)
        if not shape:
            continue
        pickups[pickup.id] = {
            "label": pickup.label,
            "shape": shape,
            "dbfs": round(_finite(reference.get("dbfs"), -120.0), 2),
            "centroid_hz": round(_finite(reference.get("spectral_centroid_hz")), 1),
        }
    if not pickups:
        return None

    varicoil: dict[str, list[dict]] = {}
    for result in results:
        if getattr(result, "id", "") not in {"varicoil_knob", "varicoil_switch"}:
            continue
        groups = (getattr(result, "metrics", {}) or {}).get("pickups") or {}
        for pickup_id, info in groups.items():
            if not isinstance(info, dict):
                continue
            points = _curve_points(info.get("curve"))
            if points:
                varicoil[str(pickup_id)] = points

    tone: dict[str, list[dict]] = {}
    for result in results:
        result_id = getattr(result, "id", "")
        if result_id.startswith("tone_"):
            pickup_id = result_id[len("tone_"):]
            points = _curve_points((getattr(result, "metrics", {}) or {}).get("curve"))
            if points:
                tone[pickup_id] = points
    # A master tone is the shared control; prefer it when both were captured.
    for result in results:
        result_id = getattr(result, "id", "")
        if result_id == "master_tone" or result_id.startswith("master_tone_"):
            pickup_id = getattr(result, "pickup_id", "") or (
                result_id[len("master_tone_"):] if result_id.startswith("master_tone_") else ""
            )
            points = _curve_points((getattr(result, "metrics", {}) or {}).get("curve"))
            if points:
                tone[pickup_id] = points
    if not tone:
        # Keep a "no pickup" tone curve usable for any pickup.
        for result in results:
            result_id = getattr(result, "id", "")
            if result_id == "master_tone":
                points = _curve_points((getattr(result, "metrics", {}) or {}).get("curve"))
                if points:
                    tone[""] = points

    volume: dict[str, list[dict]] = {}
    for pickup in getattr(config, "pickups", []):
        for result_id in (f"volume_{pickup.id}", "master_volume"):
            result = by_id.get(result_id)
            if result is None:
                continue
            points = _level_points((getattr(result, "metrics", {}) or {}).get("curve"))
            if points:
                volume[pickup.id] = points
                break

    return ReadoutModel(
        profile=profile_name or getattr(config, "name", ""),
        created_at=datetime.now(timezone.utc).isoformat(),
        pickups=pickups,
        varicoil=varicoil,
        tone=tone,
        volume=volume,
        varicoil_zero=str(getattr(config, "varicoil_zero", "humbucker")),
        varicoil_steps=int(getattr(config, "varicoil_steps", 6)),
    )


def _interpolate(points: list[tuple[float, float]], target: float) -> tuple[float, float]:
    """Linear interpolation over (x, y) pairs; returns (y, residual)."""
    ordered = sorted(points, key=lambda pair: pair[0])
    if not ordered:
        return 0.0, 999.0
    if len(ordered) == 1:
        return ordered[0][1], abs(target - ordered[0][0])
    if target <= ordered[0][0]:
        return ordered[0][1], ordered[0][0] - target
    if target >= ordered[-1][0]:
        return ordered[-1][1], target - ordered[-1][0]
    for index in range(len(ordered) - 1):
        x0, y0 = ordered[index]
        x1, y1 = ordered[index + 1]
        if x0 <= target <= x1:
            if abs(x1 - x0) < 1e-9:
                return (y0 + y1) / 2.0, 0.0
            fraction = (target - x0) / (x1 - x0)
            return y0 + fraction * (y1 - y0), 0.0
    return ordered[-1][1], 999.0


def _estimate_volume(curve: list[dict], live_dbfs: float) -> tuple[float | None, float, list[str]]:
    notes: list[str] = []
    points = [
        (point["knob"], point["dbfs"])
        for point in curve or []
        if isinstance(point, dict) and "knob" in point and "dbfs" in point
    ]
    if len(points) < 2:
        return None, 0.0, notes
    full_knob, full_dbfs = max(points, key=lambda pair: pair[0])
    attenuation = [(full_dbfs - dbfs, knob) for knob, dbfs in points]
    span = max(value for value, _knob in attenuation) - min(value for value, _knob in attenuation)
    target = full_dbfs - live_dbfs
    knob, residual = _interpolate(attenuation, target)
    if target < -6.0:
        notes.append("Input is louder than the calibrated full-volume reference; retake with the same attack.")
    if target > span + 6.0:
        notes.append("Input is quieter than the calibrated range; the volume estimate is clamped.")
    knob = max(0.0, min(10.0, knob))
    confidence = max(0.0, min(1.0, span / 18.0)) * max(0.0, min(1.0, 1.0 - residual / 8.0))
    if span < 8.0:
        confidence *= 0.5
        notes.append("The volume sweep had a small range; the position is rough.")
    return round(knob, 1), round(confidence, 2), notes


def estimate(model: ReadoutModel | None, metrics: Any) -> ReadoutEstimate:
    """Estimate the live control positions from one analyzed block."""
    if model is None:
        return ReadoutEstimate(notes=["Run the bench, then build the readout model."])
    shape = normalized_shape(metrics)
    if not shape:
        return ReadoutEstimate(notes=["No usable spectrum in this block."])
    live_dbfs = _finite(getattr(metrics, "dbfs", -120.0), -120.0)

    ranked = sorted(
        ((pickup_id, shape_distance(shape, info.get("shape"))) for pickup_id, info in model.pickups.items()),
        key=lambda item: item[1],
    )
    pickup = ranked[0][0] if ranked else None
    pickup_runner = ranked[1][1] if len(ranked) > 1 else None
    result = ReadoutEstimate(
        pickup=pickup,
        pickup_confidence=_confidence(ranked[0][1], pickup_runner) if ranked else 0.0,
    )
    if len(ranked) > 1 and ranked[1][1] - ranked[0][1] < 0.8:
        result.notes.append("The two pickups are spectrally close; the pickup estimate is weak.")

    varicoil_curve = model.varicoil.get(pickup or "", [])
    if not varicoil_curve:
        for curve in model.varicoil.values():
            varicoil_curve = curve
            break
    point, distance, runner = _nearest(shape, varicoil_curve)
    if point is not None:
        result.varicoil = round(_finite(point.get("knob")), 1)
        result.varicoil_confidence = _confidence(distance, runner)

    tone_curve = model.tone.get(pickup or "") or next(iter(model.tone.values()), [])
    point, distance, runner = _nearest(shape, tone_curve)
    if point is not None:
        result.tone = round(_finite(point.get("knob")), 1)
        result.tone_confidence = _confidence(distance, runner)

    volume_curve = model.volume.get(pickup or "") or next(iter(model.volume.values()), [])
    if volume_curve and pickup is not None:
        knob, confidence, notes = _estimate_volume(volume_curve, live_dbfs)
        result.volume = knob
        result.volume_confidence = confidence
        result.notes.extend(notes)

    if result.tone is not None and result.varicoil is not None:
        if result.tone_confidence < 0.35 and result.varicoil_confidence < 0.35:
            result.notes.append("Tone and VariCoil overlap in the spectrum; treat both positions as approximate.")
    if not model.varicoil:
        result.notes.append("No VariCoil sweep in the model.")
    if not model.tone:
        result.notes.append("No tone sweep in the model.")
    if not model.volume:
        result.notes.append("No volume sweep in the model.")
    return result


__all__ = [
    "ReadoutEstimate",
    "ReadoutModel",
    "build_model",
    "estimate",
    "normalized_shape",
    "shape_distance",
]