"""Guided test-plan generation and acoustic validation rules."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import math
from typing import Any, Iterable, Protocol

from . import catalog
from .models import GuitarConfig


PASS = "pass"
WARN = "warn"
FAIL = "fail"
SKIPPED = "skipped"
NOT_TESTED = "not_tested"

STATUS_LABELS = {
    PASS: "Pass",
    WARN: "Check",
    FAIL: "Fail",
    SKIPPED: "Skipped",
    NOT_TESTED: "Not tested",
}


class CaptureLike(Protocol):
    metrics: Any
    action: dict[str, Any]


@dataclass(frozen=True)
class TestStep:
    key: str
    title: str
    instruction: str
    action: dict[str, Any] = field(default_factory=dict)


@dataclass
class TestDefinition:
    id: str
    title: str
    category: str
    description: str
    steps: list[TestStep]
    pickup_id: str | None = None


@dataclass
class TestResult:
    id: str
    title: str
    category: str
    status: str
    summary: str
    details: str = ""
    metrics: dict[str, Any] = field(default_factory=dict)
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    pickup_id: str | None = None
    input_id: str = ""
    input_name: str = ""
    input_is_demo: bool = False

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["metrics"] = _json_safe(self.metrics)
        value["status_label"] = STATUS_LABELS.get(self.status, self.status.title())
        return value


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (str, int, bool)) or value is None:
        return value
    if isinstance(value, float):
        return round(value, 6) if math.isfinite(value) else None
    try:
        return _json_safe(asdict(value))
    except (TypeError, ValueError):
        return str(value)


def _metrics_dict(metrics: Any) -> dict[str, Any]:
    try:
        return _json_safe(asdict(metrics))
    except (TypeError, ValueError):
        return {}


def _metric(metrics: Any, name: str, default: float = -120.0) -> float:
    value = getattr(metrics, name, default)
    try:
        value = float(value)
    except (TypeError, ValueError):
        return default
    return value if math.isfinite(value) else default


def _action(pickup: Any = None, **values: Any) -> dict[str, Any]:
    value = dict(values)
    if pickup is not None:
        value.setdefault("pickup_id", pickup.id)
        value.setdefault("pickup_kind", pickup.kind)
    return value


def _selected_pickup_instruction(config: GuitarConfig, pickup: Any) -> str:
    if config.selector_positions:
        relevant = [
            (index + 1, item)
            for index, item in enumerate(config.selector_map)
            if item.active_pickups == [pickup.id]
        ]
        if relevant:
            numbers = ", ".join(str(index) for index, _item in relevant)
            return f"Select the {pickup.label} pickup (position {numbers})."
    return f"Select the {pickup.label} pickup alone."


def build_test_plan(config: GuitarConfig) -> list[TestDefinition]:
    """Create the complete ordered suite for a configured instrument."""
    config.validate()
    tests: list[TestDefinition] = []
    active_tip = "Set the selector to an active pickup position and turn all volume and tone controls up."

    tests.append(
        TestDefinition(
            id="signal_output",
            title="Output & signal path",
            category="Signal path",
            description="Confirms that the guitar, cable, and selected audio input deliver a clean, audible signal.",
            steps=[
                TestStep(
                    "signal",
                    "Play an open chord",
                    f"{active_tip} Play one firm, evenly strummed open chord after pressing Capture sample.",
                    _action(mode="strum"),
                )
            ],
        )
    )
    tests.append(
        TestDefinition(
            id="noise_floor",
            title="Noise floor & hum",
            category="Signal path",
            description="Measures background noise and mains hum while the strings are silent.",
            steps=[
                TestStep(
                    "silence",
                    "Stop all sound",
                    "Keep the cable connected and both hands lightly touching the strings to mute them. Do not play. Capture the silent room/input noise.",
                    _action(mode="silence"),
                )
            ],
        )
    )

    for pickup in config.pickups:
        qualifier = ""
        props = catalog.pickup_properties(pickup.kind)
        if props.get("requires_power"):
            qualifier = " Confirm the active pickup's battery is installed and healthy. "
        tests.append(
            TestDefinition(
                id=f"pickup_{pickup.id}",
                title=f"{pickup.label} pickup output",
                category="Pickups",
                description=(
                    f"Checks whether the {pickup.kind_label.lower()} produces a usable signal and stores a "
                    f"tonal reference for selector-routing checks.{qualifier}"
                ),
                pickup_id=pickup.id,
                steps=[
                    TestStep(
                        "pickup",
                        f"Play the {pickup.label.lower()} pickup",
                        f"{_selected_pickup_instruction(config, pickup)} Turn its volume and tone to 10. "
                        "Play a firm, evenly strummed open chord.",
                        _action(pickup, mode="pickup"),
                    )
                ],
            )
        )

    if config.selector_positions >= 2:
        selector_steps = []
        for index, position in enumerate(config.selector_map, start=1):
            labels = [
                config.pickup(pickup_id).label
                for pickup_id in position.active_pickups
                if config.pickup(pickup_id)
            ]
            expected = " + ".join(labels) if labels else "no active pickup (silent/off)"
            kinds = [
                config.pickup(pickup_id).kind
                for pickup_id in position.active_pickups
                if config.pickup(pickup_id)
            ]
            selector_steps.append(
                TestStep(
                    f"position_{index}",
                    f"Selector position {index}: {position.label}",
                    f"Move the selector to position {index} ({position.label}). Expected: {expected}. "
                    "Keep volume and tone at 10, then play the same open chord.",
                    _action(
                        mode="selector",
                        setting="position",
                        selector_index=index,
                        selector_label=position.label,
                        active_pickups=list(position.active_pickups),
                        active_kinds=kinds,
                    ),
                )
            )
        tests.append(
            TestDefinition(
                id="selector_routing",
                title=f"{config.selector_positions}-way selector routing",
                category="Selector",
                description="Checks every selector position against its configured pickup map and compares its response to the pickup references.",
                steps=selector_steps,
            )
        )

    if config.individual_volumes:
        for pickup in config.pickups:
            tests.append(
                TestDefinition(
                    id=f"volume_{pickup.id}",
                    title=f"{pickup.label} volume",
                    category="Volume",
                    description="Compares full output with attenuation at the minimum setting.",
                    pickup_id=pickup.id,
                    steps=[
                        TestStep(
                            "full",
                            "Volume at 10",
                            f"{_selected_pickup_instruction(config, pickup)} Turn this pickup's volume to 10 and its tone to 10. Play one open chord.",
                            _action(pickup, mode="volume", setting="max"),
                        ),
                        TestStep(
                            "minimum",
                            "Volume at 0",
                            f"Keep the same pickup selected and set only its volume to 0. Play with the same attack.",
                            _action(pickup, mode="volume", setting="min"),
                        ),
                    ],
                )
            )
    if config.master_volume:
        tests.append(
            TestDefinition(
                id="master_volume",
                title="Master volume",
                category="Volume",
                description="Verifies that the master volume reaches full output and can mute the instrument.",
                steps=[
                    TestStep(
                        "full",
                        "Master at 10",
                        "Select any working pickup, turn all individual volumes and tones up, and set the master volume to 10. Play one open chord.",
                        _action(mode="volume", setting="max"),
                    ),
                    TestStep(
                        "minimum",
                        "Master at 0",
                        "Change only the master volume to 0. Play with the same attack.",
                        _action(mode="volume", setting="min"),
                    ),
                ],
            )
        )

    if config.individual_tones:
        for pickup in config.pickups:
            tests.append(
                TestDefinition(
                    id=f"tone_{pickup.id}",
                    title=f"{pickup.label} tone",
                    category="Tone",
                    description="Verifies that this tone control changes high-frequency content rather than acting as a second volume.",
                    pickup_id=pickup.id,
                    steps=[
                        TestStep(
                            "full",
                            "Tone at 10",
                            f"{_selected_pickup_instruction(config, pickup)} Turn this pickup's volume and tone to 10. Play one open chord.",
                            _action(pickup, mode="tone", setting="max"),
                        ),
                        TestStep(
                            "minimum",
                            "Tone at 0",
                            "Change only this pickup's tone control to 0. Play with the same pick attack and position.",
                            _action(pickup, mode="tone", setting="min"),
                        ),
                    ],
                )
            )
    if config.master_tone:
        tests.append(
            TestDefinition(
                id="master_tone",
                title="Master tone",
                category="Tone",
                description="Verifies that the master tone control darkens the signal and does not cut it out.",
                steps=[
                    TestStep(
                        "full",
                        "Master tone at 10",
                        "Select a working pickup and turn all volumes and the master tone to 10. Play one open chord.",
                        _action(mode="tone", setting="max"),
                    ),
                    TestStep(
                        "minimum",
                        "Master tone at 0",
                        "Change only the master tone to 0. Play with the same pick attack.",
                        _action(mode="tone", setting="min"),
                    ),
                ],
            )
        )

    if config.coil_split != "none":
        split_targets = config.splittable_pickups()
        for pickup in split_targets:
            tests.append(
                TestDefinition(
                    id=f"coil_split_{pickup.id}",
                    title=f"{pickup.label} coil split",
                    category="Coil split",
                    description="Checks that switching from full dual-coil operation to a split/tapped mode produces a clear tonal or level change.",
                    pickup_id=pickup.id,
                    steps=[
                        TestStep(
                            "full",
                            "Full humbucker",
                            f"{_selected_pickup_instruction(config, pickup)} Set this pickup's coil control to full humbucker and its volume/tone to 10. Play one open chord.",
                            _action(pickup, mode="coil_split", setting="full"),
                        ),
                        TestStep(
                            "split",
                            "Split / tapped",
                            "Change only the coil-split control to split or tapped mode. Play with the same attack.",
                            _action(pickup, mode="coil_split", setting="split"),
                        ),
                    ],
                )
            )

    if config.varicoil_switch:
        pickup = config.splittable_pickups()[0] if config.splittable_pickups() else config.pickups[0]
        tests.append(
            TestDefinition(
                id="varicoil_switch",
                title="VariCoil switch",
                category="VariCoil",
                description="Checks that engaging the VariCoil switch changes the pickup's voice or output.",
                pickup_id=pickup.id,
                steps=[
                    TestStep(
                        "off",
                        "VariCoil off",
                        f"{_selected_pickup_instruction(config, pickup)} Turn volume and tone to 10 and set the VariCoil switch to off/bypass. Play one open chord.",
                        _action(pickup, mode="varicoil_switch", setting="off"),
                    ),
                    TestStep(
                        "on",
                        "VariCoil on",
                        "Engage only the VariCoil switch. Play with the same attack.",
                        _action(pickup, mode="varicoil_switch", setting="on"),
                    ),
                ],
            )
        )
    if config.varicoil_knob:
        pickup = config.splittable_pickups()[0] if config.splittable_pickups() else config.pickups[0]
        tests.append(
            TestDefinition(
                id="varicoil_knob",
                title="VariCoil knob sweep",
                category="VariCoil",
                description="Compares the two ends of the VariCoil knob's range for a progressive tonal or level change.",
                pickup_id=pickup.id,
                steps=[
                    TestStep(
                        "maximum",
                        "VariCoil at maximum",
                        f"{_selected_pickup_instruction(config, pickup)} Set volume, tone, and the VariCoil knob to their maximum. Play one open chord.",
                        _action(pickup, mode="varicoil_knob", setting="max"),
                    ),
                    TestStep(
                        "minimum",
                        "VariCoil at minimum",
                        "Change only the VariCoil knob to its minimum. Play with the same attack.",
                        _action(pickup, mode="varicoil_knob", setting="min"),
                    ),
                ],
            )
        )

    if config.phase_switch and len(config.pickups) >= 2:
        first, second = config.pickups[0], config.pickups[1]
        both = f"Select both the {first.label} and {second.label} pickups together."
        tests.append(
            TestDefinition(
                id="phase_switch",
                title="Phase switch",
                category="Phase",
                description="Checks for the cancellation and level change expected when two pickups are mixed out of phase.",
                steps=[
                    TestStep(
                        "normal",
                        "Phase: normal",
                        f"{both} Turn volumes and tones to 10 and set phase to normal/in-phase. Play one open chord.",
                        _action(first, mode="phase", setting="normal", active_pickups=[first.id, second.id], active_kinds=[first.kind, second.kind]),
                    ),
                    TestStep(
                        "reversed",
                        "Phase: reversed",
                        "Change only the phase switch to reversed/out-of-phase. Play with the same attack.",
                        _action(first, mode="phase", setting="reversed", active_pickups=[first.id, second.id], active_kinds=[first.kind, second.kind]),
                    ),
                ],
            )
        )
    if config.series_parallel_switch and len(config.pickups) >= 2:
        first, second = config.pickups[0], config.pickups[1]
        both = f"Select both the {first.label} and {second.label} pickups together."
        tests.append(
            TestDefinition(
                id="series_parallel",
                title="Series / parallel switch",
                category="Series / parallel",
                description="Verifies that series and parallel modes produce distinctly different output levels or voicing.",
                steps=[
                    TestStep(
                        "series",
                        "Series mode",
                        f"{both} Turn volumes and tones to 10 and set the switch to series. Play one open chord.",
                        _action(first, mode="series_parallel", setting="series", active_pickups=[first.id, second.id], active_kinds=[first.kind, second.kind]),
                    ),
                    TestStep(
                        "parallel",
                        "Parallel mode",
                        "Change only the switch to parallel. Play with the same attack.",
                        _action(first, mode="series_parallel", setting="parallel", active_pickups=[first.id, second.id], active_kinds=[first.kind, second.kind]),
                    ),
                ],
            )
        )

    return tests


def _audibility(metrics: Any, threshold: float = -56.0) -> tuple[str, str]:
    if metrics is None:
        return FAIL, "No capture was available."
    db = _metric(metrics, "dbfs")
    peak = _metric(metrics, "peak", 0.0)
    if db <= -90 or peak <= 0.001:
        return FAIL, "No usable signal was detected."
    if db < threshold:
        return FAIL, f"The signal was too quiet to assess ({db:.1f} dBFS RMS). Check volume settings and input gain."
    if bool(getattr(metrics, "clipped", False)):
        return WARN, "The input reached digital full scale and may be clipping. Lower the interface gain and repeat."
    # Frame-percentile SNR is unreliable for a sustained chord with no silent
    # gap. Dedicated noise-floor testing catches excessive noise; do not turn
    # a healthy sustained note into a warning based on that estimate alone.
    return PASS, "Signal present."


def _worst(statuses: Iterable[str]) -> str:
    order = {FAIL: 3, WARN: 2, SKIPPED: 1, PASS: 0, NOT_TESTED: 0}
    return max(statuses, key=lambda status: order.get(status, 0), default=FAIL)


def _shape_distance(first: Any, second: Any) -> float:
    a = getattr(first, "band_levels", ()) or ()
    b = getattr(second, "band_levels", ()) or ()
    if len(a) != len(b) or not a:
        return 0.0
    a_mean = sum(a) / len(a)
    b_mean = sum(b) / len(b)
    return math.sqrt(sum(((x - a_mean) - (y - b_mean)) ** 2 for x, y in zip(a, b)) / len(a))


def _combine_reference_bands(references: Iterable[Any]) -> tuple[float, ...] | None:
    refs = list(references)
    if not refs:
        return None
    length = len(getattr(refs[0], "band_levels", ()) or ())
    if not length or any(len(getattr(ref, "band_levels", ()) or ()) != length for ref in refs):
        return None
    values = []
    for index in range(length):
        power = sum(10 ** (float(ref.band_levels[index]) / 10.0) for ref in refs)
        values.append(10 * math.log10(max(1e-15, power)))
    return tuple(values)


def _shape_from_levels(levels: tuple[float, ...]) -> tuple[float, ...]:
    if not levels:
        return ()
    mean = sum(levels) / len(levels)
    return tuple(level - mean for level in levels)


def _shape_tuple_distance(first: tuple[float, ...], second: tuple[float, ...]) -> float:
    if not first or not second or len(first) != len(second):
        return 999.0
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(first, second)) / len(first))


def _result(
    definition: TestDefinition,
    status: str,
    summary: str,
    details: str,
    metrics: dict[str, Any] | None = None,
) -> TestResult:
    return TestResult(
        id=definition.id,
        title=definition.title,
        category=definition.category,
        status=status,
        summary=summary,
        details=details.strip(),
        metrics=metrics or {},
        pickup_id=definition.pickup_id,
    )


def _evaluate_signal(definition: TestDefinition, capture: Any) -> TestResult:
    metrics = capture.metrics
    status, message = _audibility(metrics, -54.0)
    db = _metric(metrics, "dbfs")
    snr = _metric(metrics, "snr_db")
    details = (
        f"Measured level: {db:.1f} dBFS RMS\n"
        f"Peak: {_metric(metrics, 'peak', 0):.3f}\n"
        f"Estimated SNR: {snr:.1f} dB\n"
        f"Fundamental estimate: {_metric(metrics, 'fundamental_hz', 0):.0f} Hz\n"
        f"Spectral centroid: {_metric(metrics, 'spectral_centroid_hz', 0):.0f} Hz"
    )
    if status == PASS:
        clipped = bool(getattr(metrics, "clipped", False))
        if clipped:
            status = WARN
            message = "Signal is present but the input is clipping. Lower interface gain and repeat."
        elif db > -7:
            status = WARN
            message = "Signal is healthy but very hot; lower the interface gain for more headroom."
        else:
            message = "The output, cable, and input path delivered a clean, usable signal."
    return _result(definition, status, message, details, {"capture": _metrics_dict(metrics)})


def _evaluate_noise(definition: TestDefinition, capture: Any) -> TestResult:
    metrics = capture.metrics
    noise = _metric(metrics, "noise_floor_dbfs", -120.0)
    hum = _metric(metrics, "hum_dbfs", -120.0)
    status = PASS
    if noise > -32:
        status = FAIL
        summary = f"Excessive input noise ({noise:.1f} dBFS). Check cable, gain, and grounding."
    elif noise > -45:
        status = WARN
        summary = f"Elevated noise floor ({noise:.1f} dBFS). Compare with a different cable or input."
    elif hum > -42:
        status = WARN
        summary = f"Noticeable 50/60 Hz hum energy ({hum:.1f} dBFS). Check grounding and nearby power sources."
    else:
        summary = "The input is quiet enough for controlled listening and measurement."
    details = (
        f"Noise floor: {noise:.1f} dBFS\n"
        f"Mains-hum band energy: {hum:.1f} dBFS\n"
        f"Capture RMS: {_metric(metrics, 'dbfs'):.1f} dBFS\n\n"
        "Noise varies with interface gain, cable shielding, computer grounding, and nearby displays or power supplies."
    )
    return _result(definition, status, summary, details, {"capture": _metrics_dict(metrics)})


def _evaluate_pickup(definition: TestDefinition, capture: Any, config: GuitarConfig) -> TestResult:
    metrics = capture.metrics
    status, summary = _audibility(metrics)
    pickup = config.pickup(definition.pickup_id or "")
    properties = catalog.pickup_properties(pickup.kind if pickup else "other")
    if status == PASS:
        summary = f"{pickup.label if pickup else 'Pickup'} produced a healthy signal."
        if properties.get("requires_power"):
            summary += " Active electronics responded; confirm the battery under load separately."
    expected = properties.get("typical_dc_resistance_kohm")
    resistance_text = (
        f"Typical family DC resistance (reference only): {expected[0]:.1f}-{expected[1]:.1f} k ohms"
        if isinstance(expected, tuple)
        else "DC resistance is not a useful reference for this pickup family."
    )
    details = (
        f"Level: {_metric(metrics, 'dbfs'):.1f} dBFS RMS\n"
        f"Peak: {_metric(metrics, 'peak'):.3f}\n"
        f"SNR estimate: {_metric(metrics, 'snr_db'):.1f} dB\n"
        f"Spectral centroid: {_metric(metrics, 'spectral_centroid_hz'):.0f} Hz\n"
        f"{resistance_text}\n\n"
        "This is an acoustic response test, not a measurement of pickup identity or DC resistance."
    )
    return _result(
        definition,
        status,
        summary,
        details,
        {"capture": _metrics_dict(metrics), "reference": _metrics_dict(metrics)},
    )


def _evaluate_volume(definition: TestDefinition, captures: list[Any]) -> TestResult:
    full, minimum = captures[0], captures[1]
    full_status, full_message = _audibility(full.metrics)
    attenuation = _metric(minimum.metrics, "dbfs") - _metric(full.metrics, "dbfs")
    # Positive attenuation means the minimum setting was quieter.
    reduction = -attenuation if attenuation < 0 else 0.0
    if full_status == FAIL:
        status, summary = FAIL, f"No usable full-volume signal: {full_message}"
    elif reduction >= 15.0:
        status = PASS
        summary = f"Volume control attenuated the signal by {reduction:.1f} dB at its minimum."
    elif reduction >= 8.0:
        status = WARN
        summary = f"Partial attenuation detected ({reduction:.1f} dB). Confirm the knob reaches a true zero."
    else:
        status = FAIL
        summary = f"The volume control barely changed output ({reduction:.1f} dB). Check its wiring."
    details = (
        f"Full setting: {_metric(full.metrics, 'dbfs'):.1f} dBFS RMS\n"
        f"Minimum setting: {_metric(minimum.metrics, 'dbfs'):.1f} dBFS RMS\n"
        f"Measured attenuation: {reduction:.1f} dB\n\n"
        "Volume pots have audio or linear tapers, so intermediate positions are not expected to be linear. "
        "A minimum that is slightly audible can be normal on some wiring schemes."
    )
    metrics = {"full": _metrics_dict(full.metrics), "minimum": _metrics_dict(minimum.metrics), "attenuation_db": reduction}
    return _result(definition, status, summary, details, metrics)


def _evaluate_tone(definition: TestDefinition, captures: list[Any]) -> TestResult:
    bright, dark = captures[0], captures[1]
    bright_status, bright_message = _audibility(bright.metrics)
    dark_status, dark_message = _audibility(dark.metrics, -80.0)
    centroid_drop = _metric(bright.metrics, "spectral_centroid_hz") - _metric(dark.metrics, "spectral_centroid_hz")
    centroid_ratio = centroid_drop / max(1.0, _metric(bright.metrics, "spectral_centroid_hz"))
    high_bright = max(1e-9, _metric(bright.metrics, "high_band_ratio", 0.0))
    high_dark = max(0.0, _metric(dark.metrics, "high_band_ratio", 0.0))
    high_drop = max(0.0, (high_bright - high_dark) / high_bright)
    level_delta = abs(_metric(bright.metrics, "dbfs") - _metric(dark.metrics, "dbfs"))
    if bright_status == FAIL:
        status, summary = FAIL, f"No usable reference signal: {bright_message}"
    elif dark_status == FAIL and _metric(dark.metrics, "dbfs") <= -70:
        status = FAIL
        summary = "The tone control cut nearly all signal rather than only high frequencies. Inspect its wiring."
    elif centroid_ratio >= 0.10 or high_drop >= 0.25:
        status = PASS
        summary = (
            f"Tone control reduced high-frequency content "
            f"({centroid_ratio * 100:.0f}% centroid shift, {high_drop * 100:.0f}% high-band reduction)."
        )
    elif centroid_ratio >= 0.04 or high_drop >= 0.10 or level_delta >= 1.0:
        status = WARN
        summary = "A tonal or level change was detected, but it was smaller than expected. Repeat with a consistent attack."
    else:
        status = FAIL
        summary = "No meaningful treble change was detected across the tone control's range."
    details = (
        f"Tone at 10 - centroid: {_metric(bright.metrics, 'spectral_centroid_hz'):.0f} Hz, "
        f"high-band ratio: {_metric(bright.metrics, 'high_band_ratio'):.3f}, level: {_metric(bright.metrics, 'dbfs'):.1f} dBFS\n"
        f"Tone at 0 - centroid: {_metric(dark.metrics, 'spectral_centroid_hz'):.0f} Hz, "
        f"high-band ratio: {_metric(dark.metrics, 'high_band_ratio'):.3f}, level: {_metric(dark.metrics, 'dbfs'):.1f} dBFS\n"
        f"Centroid shift: {centroid_ratio * 100:.1f}% - high-band reduction: {high_drop * 100:.1f}%\n\n"
        "The tone control only proves that the capacitor/resistor network alters the spectrum; it does not identify the capacitor value."
    )
    metrics = {
        "bright": _metrics_dict(bright.metrics),
        "dark": _metrics_dict(dark.metrics),
        "centroid_shift_ratio": centroid_ratio,
        "high_band_reduction": high_drop,
    }
    return _result(definition, status, summary, details, metrics)


def _paired_change(definition: TestDefinition, captures: list[Any], label_a: str, label_b: str) -> tuple[str, str, str, dict[str, Any]]:
    first, second = captures[0], captures[1]
    first_status, first_message = _audibility(first.metrics)
    second_status, second_message = _audibility(second.metrics, -70.0)
    level_change = abs(_metric(first.metrics, "dbfs") - _metric(second.metrics, "dbfs"))
    centroid_a = _metric(first.metrics, "spectral_centroid_hz")
    centroid_b = _metric(second.metrics, "spectral_centroid_hz")
    centroid_shift = abs(centroid_a - centroid_b) / max(1.0, centroid_a)
    shape_change = _shape_distance(first.metrics, second.metrics)
    meaningful = level_change >= 1.0 or centroid_shift >= 0.08 or shape_change >= 1.8
    strong = level_change >= 2.0 or centroid_shift >= 0.14 or shape_change >= 3.0
    if first_status == FAIL:
        status, summary = FAIL, f"No usable '{label_a}' response: {first_message}"
    elif second_status == FAIL:
        status, summary = FAIL, f"No usable '{label_b}' response: {second_message}"
    elif strong:
        status = PASS
        summary = f"{label_a} and {label_b} produced clearly different responses."
    elif meaningful:
        status = WARN
        summary = f"A measurable but modest difference was found between {label_a} and {label_b}."
    else:
        status = FAIL
        summary = f"No meaningful response change was detected between {label_a} and {label_b}."
    details = (
        f"{label_a}: {_metric(first.metrics, 'dbfs'):.1f} dBFS RMS, "
        f"centroid {centroid_a:.0f} Hz\n"
        f"{label_b}: {_metric(second.metrics, 'dbfs'):.1f} dBFS RMS, "
        f"centroid {centroid_b:.0f} Hz\n"
        f"Level difference: {level_change:.1f} dB - centroid shift: {centroid_shift * 100:.1f}% - "
        f"spectral-shape difference: {shape_change:.1f} dB\n\n"
        "Some circuits are designed for subtle changes. Repeat before investigating wiring if the result is borderline."
    )
    metrics = {
        "first": _metrics_dict(first.metrics),
        "second": _metrics_dict(second.metrics),
        "level_change_db": level_change,
        "centroid_shift_ratio": centroid_shift,
        "shape_change_db": shape_change,
    }
    return status, summary, details, metrics


def _evaluate_selector(
    definition: TestDefinition,
    captures: list[Any],
    config: GuitarConfig,
    references: dict[str, Any] | None,
) -> TestResult:
    references = references or {}
    statuses: list[str] = []
    lines: list[str] = []
    routing_confirmed = 0
    routing_attempted = 0
    audible_positions = 0
    fingerprints: list[tuple[int, Any, list[str]]] = []

    for index, (step, capture) in enumerate(zip(definition.steps, captures), start=1):
        active_ids = list(step.action.get("active_pickups") or [])
        expected_refs = [references[pickup_id] for pickup_id in active_ids if pickup_id in references]
        metrics = capture.metrics
        db = _metric(metrics, "dbfs")
        expected_description = " + ".join(
            config.pickup(pickup_id).label for pickup_id in active_ids if config.pickup(pickup_id)
        ) or "Off / silent"

        if not active_ids:
            if db < -52:
                status = PASS
                lines.append(f"Position {index} ({expected_description}): correctly silent at {db:.1f} dBFS.")
            else:
                status = FAIL
                lines.append(f"Position {index} should be silent but produced {db:.1f} dBFS.")
            statuses.append(status)
            continue

        audible_status, audible_message = _audibility(metrics, -58.0)
        if audible_status == FAIL:
            status = FAIL
            lines.append(f"Position {index} ({expected_description}): {audible_message}")
            statuses.append(status)
            continue
        audible_positions += 1
        fingerprints.append((index, metrics, active_ids))

        if len(expected_refs) != len(active_ids):
            status = WARN
            lines.append(
                f"Position {index} ({expected_description}): audible, but routing was not compared because "
                "one or more pickup reference tests are missing or skipped."
            )
            statuses.append(status)
            continue

        routing_attempted += 1
        expected_bands = _combine_reference_bands(expected_refs)
        expected_rms_power = sum(10 ** (_metric(ref, "dbfs") / 10.0) for ref in expected_refs)
        expected_level = 10 * math.log10(max(1e-15, expected_rms_power))
        observed_shape = _shape_from_levels(tuple(getattr(metrics, "band_levels", ()) or ()))
        expected_shape = _shape_from_levels(expected_bands or ())
        shape_distance = _shape_tuple_distance(observed_shape, expected_shape)
        level_distance = abs(db - expected_level)
        if shape_distance <= 5.2 and level_distance <= 10.0:
            status = PASS
            routing_confirmed += 1
            lines.append(
                f"Position {index} ({expected_description}): routing consistent with pickup references "
                f"(shape delta  {shape_distance:.1f} dB, level delta  {level_distance:.1f} dB)."
            )
        elif shape_distance <= 8.5 and level_distance <= 14.0:
            status = WARN
            lines.append(
                f"Position {index} ({expected_description}): audible and broadly consistent, but the response "
                f"differs from the expected blend (shape delta  {shape_distance:.1f} dB, level delta  {level_distance:.1f} dB)."
            )
        else:
            status = WARN
            lines.append(
                f"Position {index} ({expected_description}): audible, but its response does not closely match "
                f"the learned pickup blend (shape delta  {shape_distance:.1f} dB, level delta  {level_distance:.1f} dB). "
                "Check the selector map and wiring; an acoustic blend can also differ from a simple sum."
            )
        if audible_status == WARN:
            status = _worst([status, WARN])
        statuses.append(status)

    # Detect selectors whose throws are wired identically. This is only reported
    # when two positions expect different pickups yet offer almost the same capture.
    duplicate_pairs: list[str] = []
    for first_index in range(len(fingerprints)):
        for second_index in range(first_index + 1, len(fingerprints)):
            i, a, active_a = fingerprints[first_index]
            j, b, active_b = fingerprints[second_index]
            if set(active_a) == set(active_b):
                continue
            level_delta = abs(_metric(a, "dbfs") - _metric(b, "dbfs"))
            shape_delta = _shape_distance(a, b)
            if level_delta < 0.7 and shape_delta < 1.0:
                duplicate_pairs.append(f"{i}/{j}")
    if duplicate_pairs:
        statuses.append(WARN)
        lines.append(
            "Positions " + ", ".join(duplicate_pairs) + " produced nearly identical responses despite "
            "different expected pickup sets. Recheck those throws and the selector map."
        )

    if not statuses:
        status = FAIL
        summary = "No selector steps were available."
    else:
        status = _worst(statuses)
        if routing_attempted and routing_confirmed == routing_attempted and not duplicate_pairs:
            summary = f"All {routing_attempted} routed positions matched their pickup references."
        elif routing_attempted:
            summary = f"{routing_confirmed} of {routing_attempted} compared positions closely matched their configured routing."
        else:
            summary = f"{audible_positions} audible position(s) verified; run pickup tests to confirm exact routing."
            if status == PASS:
                status = WARN
        if status == FAIL:
            summary = "At least one selector position failed the response check. Review the details below."
        elif status == WARN and duplicate_pairs:
            summary = "Selector is audible, but one or more positions may share the same routing."

    details = "\n".join(lines)
    details += (
        "\n\nAcoustic selector validation compares spectral shape and level with individually tested pickups. "
        "It cannot prove the switch's internal contact arrangement; a multimeter is required for continuity testing."
    )
    metrics = {
        "routing_confirmed": routing_confirmed,
        "routing_attempted": routing_attempted,
        "audible_positions": audible_positions,
        "duplicate_pairs": duplicate_pairs,
    }
    return _result(definition, status, summary, details, metrics)


def evaluate_test(
    definition: TestDefinition,
    captures: list[Any],
    config: GuitarConfig,
    references: dict[str, Any] | None = None,
) -> TestResult:
    """Evaluate one completed test. All inputs came from the analyzer, not the demo path."""
    if not captures:
        return _result(definition, FAIL, "No capture was recorded.", "Run this test again with a connected input.")
    if definition.id == "signal_output":
        return _evaluate_signal(definition, captures[0])
    if definition.id == "noise_floor":
        return _evaluate_noise(definition, captures[0])
    if definition.id.startswith("pickup_"):
        return _evaluate_pickup(definition, captures[0], config)
    if definition.id == "selector_routing":
        return _evaluate_selector(definition, captures, config, references)
    if definition.id.startswith("volume_") or definition.id == "master_volume":
        return _evaluate_volume(definition, captures)
    if definition.id.startswith("tone_") or definition.id == "master_tone":
        return _evaluate_tone(definition, captures)
    if definition.id.startswith("coil_split_"):
        status, summary, details, metrics = _paired_change(definition, captures, "full humbucker", "split mode")
        return _result(definition, status, summary, details, metrics)
    if definition.id == "varicoil_switch":
        status, summary, details, metrics = _paired_change(definition, captures, "VariCoil off", "VariCoil on")
        return _result(definition, status, summary, details, metrics)
    if definition.id == "varicoil_knob":
        status, summary, details, metrics = _paired_change(definition, captures, "VariCoil maximum", "VariCoil minimum")
        return _result(definition, status, summary, details, metrics)
    if definition.id == "phase_switch":
        status, summary, details, metrics = _paired_change(definition, captures, "normal phase", "reversed phase")
        return _result(definition, status, summary, details, metrics)
    if definition.id == "series_parallel":
        status, summary, details, metrics = _paired_change(definition, captures, "series", "parallel")
        return _result(definition, status, summary, details, metrics)
    return _result(definition, FAIL, "No validator is registered for this test.", "This is an application error.")


__all__ = [
    "CaptureLike",
    "FAIL",
    "NOT_TESTED",
    "PASS",
    "SKIPPED",
    "STATUS_LABELS",
    "TestDefinition",
    "TestResult",
    "TestStep",
    "WARN",
    "build_test_plan",
    "evaluate_test",
]
