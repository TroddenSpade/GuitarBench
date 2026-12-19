"""Guided test-plan generation and acoustic validation rules."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import math
from typing import Any, Iterable, Protocol

from . import catalog, criteria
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
        value.setdefault("pickup_position", pickup.position)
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


def _ladder_values(count: int, top: float = 10.0, bottom: float = 0.0) -> list[float]:
    """Evenly spaced control positions, rounded to one decimal place."""
    count = max(2, int(count))
    values = [top - (top - bottom) * index / (count - 1) for index in range(count)]
    return [round(value, 1) for value in values]


def _position_word(value: float, top: float = 10.0) -> str:
    if value >= top - 0.05:
        return "max"
    if value <= 0.05:
        return "min"
    return "mid"


def _master_pickup(config: GuitarConfig):
    """Pick a consistent pickup for a master control sweep."""
    if config.pickups:
        return config.pickups[-1]
    return None


def _varicoil_targets(config: GuitarConfig):
    """Every pickup a VariCoil control can affect, honouring explicit targets."""
    splittable = config.splittable_pickups()
    if not splittable:
        return list(config.pickups[:1])
    if config.varicoil_targets:
        selected = [config.pickup(pickup_id) for pickup_id in config.varicoil_targets]
        selected = [pickup for pickup in selected if pickup is not None and pickup.splittable]
        if selected:
            return selected
    return splittable


def _varicoil_control_text(config: GuitarConfig, pickup: Any) -> str:
    if config.varicoil_scope == "shared":
        return "Use the shared VariCoil knob (it affects this pickup and any other targeted pickup)."
    return f"Use the {pickup.label} VariCoil knob."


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
            positions = [
                config.pickup(pickup_id).position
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
                        active_positions=positions,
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

    volume_points = _ladder_values(5)
    if config.individual_volumes:
        for pickup in config.pickups:
            steps = []
            for value in volume_points:
                steps.append(
                    TestStep(
                        f"knob_{value:g}",
                        f"Volume at {value:g}",
                        f"{_selected_pickup_instruction(config, pickup)} "
                        f"Turn this pickup's volume to {value:g} and its tone to 10. "
                        + (
                            "Play one open chord."
                            if value < 10
                            else "Play a firm, evenly strummed open chord."
                        ),
                        _action(pickup, mode="volume", knob=value, setting=_position_word(value)),
                    )
                )
            tests.append(
                TestDefinition(
                    id=f"volume_{pickup.id}",
                    title=f"{pickup.label} volume sweep",
                    category="Volume",
                    description=(
                        "Sweeps the volume from 10 to 0 and checks total attenuation, smoothness, "
                        "and dead spots."
                    ),
                    pickup_id=pickup.id,
                    steps=steps,
                )
            )
    if config.master_volume:
        pickup = _master_pickup(config)
        instruction = (
            f"{_selected_pickup_instruction(config, pickup)} Leave the selector on that pickup for the whole sweep. "
            if pickup is not None
            else "Select one working pickup and leave the selector there for the whole sweep. "
        )
        steps = []
        for value in volume_points:
            steps.append(
                TestStep(
                    f"knob_{value:g}",
                    f"Master volume at {value:g}",
                    instruction
                    + f"Turn all individual volumes and tones up and set the master volume to {value:g}. "
                    + ("Play one open chord." if value < 10 else "Play a firm, evenly strummed open chord."),
                    _action(
                        pickup,
                        mode="volume",
                        knob=value,
                        setting=_position_word(value),
                        master=True,
                    ),
                )
            )
        tests.append(
            TestDefinition(
                id="master_volume",
                title="Master volume sweep",
                category="Volume",
                description=(
                    "Sweeps the master volume from 10 to 0 while the selector stays fixed, then checks "
                    "attenuation, taper smoothness, and dead spots."
                ),
                pickup_id=pickup.id if pickup else None,
                steps=steps,
            )
        )

    tone_points = _ladder_values(4)
    if config.individual_tones:
        for pickup in config.pickups:
            steps = []
            for value in tone_points:
                steps.append(
                    TestStep(
                        f"knob_{value:g}",
                        f"Tone at {value:g}",
                        f"{_selected_pickup_instruction(config, pickup)} "
                        f"Turn this pickup's volume to 10 and its tone to {value:g}. "
                        + ("Play one open chord." if value < 10 else "Play a firm, evenly strummed open chord."),
                        _action(pickup, mode="tone", knob=value, setting=_position_word(value)),
                    )
                )
            tests.append(
                TestDefinition(
                    id=f"tone_{pickup.id}",
                    title=f"{pickup.label} tone sweep",
                    category="Tone",
                    description=(
                        "Sweeps the tone control from 10 to 0 and checks that the treble falls "
                        "progressively instead of the whole signal dropping like a volume control."
                    ),
                    pickup_id=pickup.id,
                    steps=steps,
                )
            )
    if config.master_tone:
        # A master tone is shared by every pickup, so it must be proven on each
        # one.  A fault that leaves only the neck side of the pot connected would
        # otherwise pass a bridge-only sweep.
        targets = config.pickups or [None]
        for pickup in targets:
            instruction = (
                f"{_selected_pickup_instruction(config, pickup)} Leave the selector on that pickup for the whole sweep. "
                if pickup is not None
                else "Select one working pickup and leave the selector there for the whole sweep. "
            )
            steps = []
            for value in tone_points:
                steps.append(
                    TestStep(
                        f"knob_{value:g}",
                        f"Master tone at {value:g}",
                        instruction
                        + f"Turn all volumes up and set the master tone to {value:g}. "
                        + ("Play one open chord." if value < 10 else "Play a firm, evenly strummed open chord."),
                        _action(
                            pickup,
                            mode="tone",
                            knob=value,
                            setting=_position_word(value),
                            master=True,
                        ),
                    )
                )
            per_pickup = len(config.pickups) > 1 and pickup is not None
            tests.append(
                TestDefinition(
                    id=f"master_tone_{pickup.id}" if per_pickup else "master_tone",
                    title=f"Master tone sweep ({pickup.label})" if per_pickup else "Master tone sweep",
                    category="Tone",
                    description=(
                        "Sweeps the master tone from 10 to 0 while the selector stays fixed and checks "
                        "treble attenuation, direction, and smoothness. Run on every pickup because the "
                        "tone network is shared."
                    ),
                    pickup_id=pickup.id if pickup else None,
                    steps=steps,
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

    varicoil_targets = _varicoil_targets(config)
    if config.varicoil_switch and varicoil_targets:
        steps = []
        for pickup in varicoil_targets:
            control = _varicoil_control_text(config, pickup)
            steps.append(
                TestStep(
                    f"off_{pickup.id}",
                    f"{pickup.label}: VariCoil off",
                    f"{_selected_pickup_instruction(config, pickup)} Turn volume and tone to 10. "
                    f"{control} Set it to off/bypass. Play one open chord.",
                    _action(pickup, mode="varicoil_switch", setting="off"),
                )
            )
            steps.append(
                TestStep(
                    f"on_{pickup.id}",
                    f"{pickup.label}: VariCoil on",
                    "Engage only the VariCoil switch. Play with the same attack and pickup position.",
                    _action(pickup, mode="varicoil_switch", setting="on"),
                )
            )
        tests.append(
            TestDefinition(
                id="varicoil_switch",
                title="VariCoil switch",
                category="VariCoil",
                description=(
                    "Checks that engaging the VariCoil switch changes every targeted pickup's voice or output."
                ),
                pickup_id=varicoil_targets[0].id,
                steps=steps,
            )
        )
    if config.varicoil_knob and varicoil_targets:
        knob_values = _ladder_values(config.varicoil_steps, top=10.0, bottom=0.0)
        steps = []
        for pickup in varicoil_targets:
            control = _varicoil_control_text(config, pickup)
            for value in knob_values:
                if config.varicoil_zero == "humbucker":
                    character = "full humbucker" if value <= 0.05 else (
                        "single-like" if value >= 9.95 else "blended"
                    )
                else:
                    character = "split/single-like" if value <= 0.05 else (
                        "full humbucker" if value >= 9.95 else "blended"
                    )
                steps.append(
                    TestStep(
                        f"knob_{pickup.id}_{value:g}",
                        f"{pickup.label}: VariCoil at {value:g}",
                        f"{_selected_pickup_instruction(config, pickup)} Turn volume and tone to 10. "
                        f"{control} Set it to {value:g}/10 ({character}). "
                        + ("Play one open chord." if value < 10 else "Play a firm, evenly strummed open chord."),
                        _action(
                            pickup,
                            mode="varicoil_ladder",
                            knob=value,
                            setting="ladder",
                            varicoil_zero=config.varicoil_zero,
                            varicoil_scope=config.varicoil_scope,
                        ),
                    )
                )
        tests.append(
            TestDefinition(
                id="varicoil_knob",
                title="VariCoil knob sweep",
                category="VariCoil",
                description=(
                    "Sweeps the Varicoil knob across its range for every targeted pickup and checks "
                    "span, direction, monotonicity, and dead spots."
                ),
                pickup_id=varicoil_targets[0].id,
                steps=steps,
            )
        )

    if config.varicoil_knob and varicoil_targets:
        # The most direct evidence for a stacked humbucker is mains-hum
        # rejection: with the strings muted, the full humbucker must cancel
        # hum that the split mode picks up.  The plan asks for one muted take
        # at each end of the knob for every targeted pickup.
        split_knob = 0.0 if config.varicoil_zero == "split" else 10.0
        humbucker_knob = 10.0 if config.varicoil_zero == "split" else 0.0
        hum_steps = []
        for pickup in varicoil_targets:
            control = _varicoil_control_text(config, pickup)
            for end, knob, character in (
                ("split", split_knob, "split/single-like"),
                ("humbucker", humbucker_knob, "full humbucker"),
            ):
                hum_steps.append(
                    TestStep(
                        f"{end}_{pickup.id}",
                        f"{pickup.label}: hum at {character}",
                        f"{_selected_pickup_instruction(config, pickup)} Turn volume and tone to 10. "
                        f"{control} Set it to {knob:g}/10 ({character}). "
                        "Mute the strings with both hands lightly touching them so no note sounds. "
                        "Do not play; capture the silent hum with the same input gain.",
                        _action(
                            pickup,
                            mode="varicoil_hum",
                            knob=knob,
                            end=end,
                            varicoil_zero=config.varicoil_zero,
                            varicoil_scope=config.varicoil_scope,
                        ),
                    )
                )
        tests.append(
            TestDefinition(
                id="varicoil_hum",
                title="VariCoil hum rejection",
                category="VariCoil",
                description=(
                    "Compares mains hum with the strings muted at the split and humbucker ends of the "
                    "VariCoil knob. A working humbucker cancels most of the mains hum; no reduction "
                    "means the second coil is not engaging."
                ),
                pickup_id=varicoil_targets[0].id,
                steps=hum_steps,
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


def _audibility(metrics: Any, threshold: float = criteria.AUDIBILITY_DEFAULT_DBFS) -> tuple[str, str]:
    if metrics is None:
        return FAIL, "No capture was available."
    db = _metric(metrics, "dbfs")
    peak = _metric(metrics, "peak", 0.0)
    if db <= criteria.SILENCE_DBFS or peak <= criteria.MIN_USABLE_PEAK:
        return FAIL, "No usable signal was detected."
    if db < threshold:
        return FAIL, f"The signal was too quiet to assess ({db:.1f} dBFS RMS). Check volume settings and input gain."
    if bool(getattr(metrics, "clipped", False)):
        return WARN, "The input reached digital full scale and may be clipping. Lower the interface gain and repeat."
    spread = _metric(metrics, "dbfs_spread", 0.0)
    if spread > criteria.TAKE_SPREAD_WARN_DB:
        return WARN, (
            f"The takes for this step varied by {spread:.1f} dB. Use a steadier attack, "
            "or raise the takes per step before trusting the measurement."
        )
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


def _capture_shape(metrics: Any) -> list[float]:
    """Level-normalized band levels, stored so a readout model can be rebuilt."""
    return [round(value, 4) for value in _shape_from_levels(tuple(getattr(metrics, "band_levels", ()) or ()))]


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
    status, message = _audibility(metrics, criteria.AUDIBILITY_SIGNAL_OUTPUT_DBFS)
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
        elif db > criteria.SIGNAL_HOT_WARN_DBFS:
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
    if noise > criteria.NOISE_FLOOR_FAIL_DBFS:
        status = FAIL
        summary = f"Excessive input noise ({noise:.1f} dBFS). Check cable, gain, and grounding."
    elif noise > criteria.NOISE_FLOOR_WARN_DBFS:
        status = WARN
        summary = f"Elevated noise floor ({noise:.1f} dBFS). Compare with a different cable or input."
    elif hum > criteria.HUM_WARN_DBFS:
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


def _counterpart_pickup(config: GuitarConfig, pickup: Any):
    """Return the neck/bridge counterpart used for the swap-sanity check."""
    target = {"neck": "bridge", "bridge": "neck"}.get(pickup.position)
    if target is None:
        return None
    return next(
        (
            candidate
            for candidate in config.pickups
            if candidate.id != pickup.id and candidate.position == target
        ),
        None,
    )


def _evaluate_pickup(
    definition: TestDefinition,
    capture: Any,
    config: GuitarConfig,
    references: dict[str, Any] | None = None,
) -> TestResult:
    references = references or {}
    metrics = capture.metrics
    status, summary = _audibility(metrics)
    pickup = config.pickup(definition.pickup_id or "")
    properties = catalog.pickup_properties(pickup.kind if pickup else "other")
    notes: list[str] = []
    relationship: dict[str, Any] = {}
    relationship_status = PASS

    if status == PASS:
        summary = f"{pickup.label if pickup else 'Pickup'} produced a healthy signal."
        if properties.get("requires_power"):
            summary += " Active electronics responded; confirm the battery under load separately."

    # Compare the entered DC resistance with the catalog and with the other
    # pickup.  This is the only place where a static electrical fault (partial
    # short, open coil, swapped pickup) can be caught before playing.
    expected_dcr = properties.get("typical_dc_resistance_kohm")
    if pickup is not None and pickup.dc_resistance is not None:
        dcr = pickup.dc_resistance
        if isinstance(expected_dcr, tuple):
            low, high = expected_dcr
            if not low <= dcr <= high:
                relationship_status = _worst([relationship_status, WARN])
                notes.append(
                    f"Entered DC resistance {dcr:.1f} k ohms is outside the typical "
                    f"{low:.1f}-{high:.1f} k ohms range for this pickup family. "
                    "Confirm the meter reading and the pickup type."
                )
            else:
                notes.append(
                    f"Entered DC resistance {dcr:.1f} k ohms is within the typical "
                    f"{low:.1f}-{high:.1f} k ohms range."
                )
        counterpart = _counterpart_pickup(config, pickup)
        if counterpart is not None and counterpart.dc_resistance is not None:
            other_dcr = counterpart.dc_resistance
            ratio = dcr / max(0.1, other_dcr)
            if ratio < criteria.NECK_BRIDGE_RATIO_MIN or ratio > criteria.NECK_BRIDGE_RATIO_MAX:
                relationship_status = _worst([relationship_status, WARN])
                notes.append(
                    f"DC resistance differs strongly from the {counterpart.label} pickup "
                    f"({dcr:.1f} vs {other_dcr:.1f} k ohms). This can be normal for a "
                    "deliberately mismatched set, but confirm the pickups are in their "
                    "labelled positions."
                )
        if pickup.splittable and pickup.dc_resistance_split is not None:
            split_dcr = pickup.dc_resistance_split
            split_ratio = split_dcr / max(0.1, dcr)
            if split_ratio >= criteria.SPLIT_RATIO_FAIL:
                relationship_status = _worst([relationship_status, FAIL])
                notes.append(
                    f"Split DC resistance ({split_dcr:.1f} k ohms) is essentially the full "
                    f"resistance ({dcr:.1f} k ohms): one coil is probably still connected. "
                    "Inspect the split/varicoil wiring."
                )
            elif criteria.SPLIT_RATIO_PASS_LOW <= split_ratio <= criteria.SPLIT_RATIO_PASS_HIGH:
                notes.append(
                    f"Split DC resistance is {split_ratio * 100:.0f}% of the full value, "
                    "consistent with one coil being disconnected."
                )
            else:
                relationship_status = _worst([relationship_status, WARN])
                notes.append(
                    f"Split DC resistance is {split_ratio * 100:.0f}% of the full value. "
                    "A partial split/tap can do this, but verify the expected wiring."
                )

    # Neck vs bridge sanity: a correctly placed bridge pickup is brighter than
    # the neck pickup on the same instrument.  This is the check that catches a
    # neck/bridge swap or a selector wired to the wrong pickup.
    counterpart = _counterpart_pickup(config, pickup) if pickup is not None else None
    reference = references.get(counterpart.id) if counterpart is not None else None
    if pickup is not None and counterpart is not None and reference is not None and status != FAIL:
        db = _metric(metrics, "dbfs")
        ref_db = _metric(reference, "dbfs")
        centroid = _metric(metrics, "spectral_centroid_hz")
        ref_centroid = _metric(reference, "spectral_centroid_hz")
        level_gap = db - ref_db
        centroid_gap = centroid - ref_centroid
        same_family = pickup.kind == counterpart.kind
        relationship = {
            "other_pickup": counterpart.id,
            "level_gap_db": level_gap,
            "centroid_gap_hz": centroid_gap,
            "same_family": same_family,
            "other_reference": _metrics_dict(reference),
        }
        if abs(level_gap) > criteria.PICKUP_LEVEL_GAP_WARN_DB:
            relationship_status = _worst([relationship_status, WARN])
            notes.append(
                f"Level differs from the {counterpart.label} pickup by {abs(level_gap):.1f} dB. "
                "Check pickup height and the selector/wiring if this is unexpected."
            )
        if not same_family:
            notes.append(
                "Centroid direction was not compared because the neck and bridge use different "
                "pickup families; swap detection relies on level and DC resistance here."
            )
        elif pickup.position == "bridge":
            if centroid_gap <= criteria.CENTROID_SWAP_FAIL_HZ:
                relationship_status = FAIL
                notes.append(
                    f"The bridge pickup is not brighter than the neck pickup "
                    f"(centroid gap {centroid_gap:+.0f} Hz). The pickups may be swapped, "
                    "or the selector may connect the wrong pickup."
                )
            elif centroid_gap < criteria.CENTROID_SWAP_WARN_HZ:
                relationship_status = _worst([relationship_status, WARN])
                notes.append(
                    f"The bridge is only slightly brighter than the neck "
                    f"(centroid gap {centroid_gap:+.0f} Hz). Confirm pickup positions "
                    "and heights before accepting the wiring."
                )
            else:
                notes.append(
                    f"Bridge is brighter than the neck by {centroid_gap:.0f} Hz, as expected."
                )
        elif pickup.position == "neck":
            if centroid_gap >= -criteria.CENTROID_SWAP_FAIL_HZ:
                relationship_status = FAIL
                notes.append(
                    f"The neck pickup is not darker than the bridge pickup "
                    f"(centroid gap {centroid_gap:+.0f} Hz). The pickups may be swapped, "
                    "or the selector may connect the wrong pickup."
                )
            elif centroid_gap > -criteria.CENTROID_SWAP_WARN_HZ:
                relationship_status = _worst([relationship_status, WARN])
                notes.append(
                    f"The neck is only slightly darker than the bridge "
                    f"(centroid gap {centroid_gap:+.0f} Hz). Confirm pickup positions "
                    "and heights before accepting the wiring."
                )
            else:
                notes.append(
                    f"Neck is darker than the bridge by {abs(centroid_gap):.0f} Hz, as expected."
                )

    if status == PASS and relationship_status != PASS:
        status = _worst([status, relationship_status])
        if status == FAIL:
            summary = "Signal is present, but the neck/bridge relationship or split resistance indicates a wiring fault."
        elif status == WARN:
            summary = "Signal is present; one or more static checks need confirmation."

    resistance_text = (
        f"Typical family DC resistance (reference only): {expected_dcr[0]:.1f}-{expected_dcr[1]:.1f} k ohms"
        if isinstance(expected_dcr, tuple)
        else "DC resistance is not a useful reference for this pickup family."
    )
    details = (
        f"Level: {_metric(metrics, 'dbfs'):.1f} dBFS RMS\n"
        f"Peak: {_metric(metrics, 'peak'):.3f}\n"
        f"SNR estimate: {_metric(metrics, 'snr_db'):.1f} dB\n"
        f"Spectral centroid: {_metric(metrics, 'spectral_centroid_hz'):.0f} Hz\n"
        f"Fundamental estimate: {_metric(metrics, 'fundamental_hz'):.0f} Hz\n"
        f"{resistance_text}\n"
    )
    if pickup is not None and pickup.dc_resistance is not None:
        details += f"Entered DC resistance: {pickup.dc_resistance:.2f} k ohms\n"
    if pickup is not None and pickup.dc_resistance_split is not None:
        details += f"Entered split DC resistance: {pickup.dc_resistance_split:.2f} k ohms\n"
    if notes:
        details += "\n" + "\n".join(notes) + "\n"
    details += (
        "\nThis is an acoustic response test plus entered static values; it does not identify "
        "a pickup model or replace a multimeter continuity check."
    )
    metrics_out = {
        "capture": _metrics_dict(metrics),
        "reference": _metrics_dict(metrics),
        "dc_resistance": pickup.dc_resistance if pickup is not None else None,
        "dc_resistance_split": pickup.dc_resistance_split if pickup is not None else None,
        "relationship": relationship,
        "relationship_status": relationship_status,
    }
    return _result(definition, status, summary, details, metrics_out)


def _capture_knob(capture: Any, default: float = 0.0) -> float:
    action = getattr(capture, "action", {}) or {}
    for key in ("knob", "position", "value"):
        if key in action:
            try:
                return float(action[key])
            except (TypeError, ValueError):
                pass
    setting = str(action.get("setting", ""))
    if setting in {"max", "full"}:
        return 10.0
    if setting in {"min", "minimum"}:
        return 0.0
    return default


def _sorted_by_knob(captures: list[Any], descending: bool = True) -> list[Any]:
    return sorted(captures, key=lambda capture: _capture_knob(capture), reverse=descending)


def _evaluate_volume(definition: TestDefinition, captures: list[Any]) -> TestResult:
    ordered = _sorted_by_knob(captures, descending=True)
    full = ordered[0]
    minimum = ordered[-1]
    full_status, full_message = _audibility(full.metrics)
    reduction = _metric(full.metrics, "dbfs") - _metric(minimum.metrics, "dbfs")
    reduction = max(0.0, reduction)
    status = PASS
    summary = ""
    warnings: list[str] = []
    if full_status == FAIL:
        status, summary = FAIL, f"No usable full-volume signal: {full_message}"
    elif reduction >= criteria.VOLUME_RANGE_PASS_DB:
        status = PASS
        summary = f"Volume control attenuated the signal by {reduction:.1f} dB across its range."
    elif reduction >= criteria.VOLUME_RANGE_WARN_DB:
        status = WARN
        summary = f"Partial attenuation detected ({reduction:.1f} dB). Confirm the knob reaches a true zero."
    else:
        status = FAIL
        summary = f"The volume control barely changed output ({reduction:.1f} dB). Check its wiring."

    if full_status == WARN:
        status = _worst([status, WARN])
        warnings.append(full_message)
    if _metric(minimum.metrics, "clipped", 0.0):
        status = _worst([status, WARN])
        warnings.append("The minimum-setting capture clipped; repeat at lower input gain.")

    # A true 0 should be close to the noise floor.  Some circuits bleed a little;
    # only call that a failure when it is still clearly audible.
    minimum_db = _metric(minimum.metrics, "dbfs")
    zero_knob = _capture_knob(minimum) <= 0.05
    if zero_knob:
        if minimum_db > criteria.VOLUME_ZERO_FAIL_DBFS:
            status = _worst([status, FAIL])
            warnings.append(
                f"The control still produced {minimum_db:.1f} dBFS at 0; the pot may not be "
                "grounding the signal."
            )
        elif minimum_db > criteria.VOLUME_ZERO_WARN_DBFS:
            status = _worst([status, WARN])
            warnings.append(
                f"The control still produced {minimum_db:.1f} dBFS at 0. Small bleed can be "
                "normal, but verify the ground connection."
            )

    # Smoothness: check consecutive steps.  Increasing level as the knob is
    # turned down is a wiring/taper fault; a flat step while the rest moves is a
    # likely dead spot.
    curve = []
    for capture in ordered:
        curve.append(
            {
                "knob": _capture_knob(capture),
                "dbfs": _metric(capture.metrics, "dbfs"),
                "shape": _capture_shape(capture.metrics),
                "clipped": bool(getattr(capture.metrics, "clipped", False)),
            }
        )
    for index in range(len(curve) - 1):
        upper, lower = curve[index], curve[index + 1]
        step = upper["dbfs"] - lower["dbfs"]
        if step < criteria.VOLUME_NON_MONOTONIC_STEP_DB:
            status = _worst([status, WARN])
            warnings.append(
                f"Level rose by {abs(step):.1f} dB between {upper['knob']:g} and "
                f"{lower['knob']:g}. The taper is non-monotonic; check the pot and ground."
            )
        elif reduction >= criteria.VOLUME_DEADSPOT_MIN_RANGE_DB and 0.0 <= step < criteria.VOLUME_DEADSPOT_STEP_DB and lower["knob"] > 0.05:
            status = _worst([status, WARN])
            warnings.append(
                f"Little level change between {upper['knob']:g} and {lower['knob']:g} "
                f"({step:.1f} dB) while the full range moved {reduction:.1f} dB. Possible dead spot."
            )

    details_lines = [
        f"Knob {point['knob']:g}: {point['dbfs']:.1f} dBFS RMS"
        + (" (clipped)" if point["clipped"] else "")
        for point in curve
    ]
    details = (
        "\n".join(details_lines)
        + f"\n\nFull-to-minimum attenuation: {reduction:.1f} dB\n"
        "Volume pots have audio or linear tapers, so intermediate positions are not expected "
        "to be linear. The sweep checks the overall range and looks for dead spots."
    )
    if warnings:
        details += "\n\n" + "\n".join(warnings)
    metrics = {
        "curve": curve,
        "full": _metrics_dict(full.metrics),
        "minimum": _metrics_dict(minimum.metrics),
        "attenuation_db": reduction,
        "warnings": warnings,
    }
    return _result(definition, status, summary, details, metrics)


def _evaluate_tone(definition: TestDefinition, captures: list[Any]) -> TestResult:
    ordered = _sorted_by_knob(captures, descending=True)
    bright = ordered[0]
    dark = ordered[-1]
    bright_status, bright_message = _audibility(bright.metrics)
    dark_status, dark_message = _audibility(dark.metrics, criteria.AUDIBILITY_TONE_DARK_DBFS)
    bright_centroid = _metric(bright.metrics, "spectral_centroid_hz")
    dark_centroid = _metric(dark.metrics, "spectral_centroid_hz")
    centroid_drop = bright_centroid - dark_centroid
    centroid_ratio = centroid_drop / max(1.0, bright_centroid)
    high_bright = max(1e-9, _metric(bright.metrics, "high_band_ratio", 0.0))
    high_dark = max(0.0, _metric(dark.metrics, "high_band_ratio", 0.0))
    high_drop = max(0.0, (high_bright - high_dark) / high_bright)
    level_delta = _metric(bright.metrics, "dbfs") - _metric(dark.metrics, "dbfs")
    status = PASS
    warnings: list[str] = []
    if bright_status == FAIL:
        status, summary = FAIL, f"No usable reference signal: {bright_message}"
    elif dark_status == FAIL and _metric(dark.metrics, "dbfs") <= criteria.TONE_DARK_FLOOR_DBFS:
        status = FAIL
        summary = "The tone control cut nearly all signal rather than only high frequencies. Inspect its wiring."
    elif centroid_drop < criteria.TONE_BACKWARDS_CENTROID_HZ or high_drop < criteria.TONE_BACKWARDS_HIGH_DROP:
        status = FAIL
        summary = "Turning the tone down made the signal brighter. The control is wired backwards."
    elif level_delta >= criteria.TONE_VOLUME_LEVEL_DB and centroid_drop < criteria.TONE_VOLUME_CENTROID_HZ and high_drop < criteria.TONE_VOLUME_HIGH_DROP:
        status = FAIL
        summary = (
            "The control mainly reduced level instead of treble; it may be wired as a volume "
            "control or the capacitor may be shorted."
        )
    elif centroid_drop >= criteria.TONE_PASS_CENTROID_HZ or high_drop >= criteria.TONE_PASS_HIGH_DROP:
        status = PASS
        summary = (
            f"Tone control reduced high-frequency content "
            f"({centroid_drop:.0f} Hz centroid drop, {high_drop * 100:.0f}% high-band reduction)."
        )
    elif centroid_drop >= criteria.TONE_WARN_CENTROID_HZ or high_drop >= criteria.TONE_WARN_HIGH_DROP or abs(level_delta) >= criteria.TONE_WARN_LEVEL_DB:
        status = WARN
        summary = "A tonal or level change was detected, but it was smaller than expected. Repeat with a consistent attack."
    else:
        status = FAIL
        summary = "No meaningful treble change was detected across the tone control's range."
    if bright_status == WARN:
        status = _worst([status, WARN])
        warnings.append(bright_message)
    if dark_status == WARN:
        status = _worst([status, WARN])
        warnings.append(dark_message)

    curve = []
    for capture in ordered:
        curve.append(
            {
                "knob": _capture_knob(capture),
                "dbfs": _metric(capture.metrics, "dbfs"),
                "centroid_hz": _metric(capture.metrics, "spectral_centroid_hz"),
                "high_band_ratio": _metric(capture.metrics, "high_band_ratio", 0.0),
                "shape": _capture_shape(capture.metrics),
                "clipped": bool(getattr(capture.metrics, "clipped", False)),
            }
        )
    for index in range(len(curve) - 1):
        upper, lower = curve[index], curve[index + 1]
        if lower["centroid_hz"] - upper["centroid_hz"] > criteria.TONE_RISE_CENTROID_HZ:
            status = _worst([status, WARN])
            warnings.append(
                f"Centroid rose between {upper['knob']:g} and {lower['knob']:g}; "
                "the tone sweep is not monotonic."
            )
        if lower["high_band_ratio"] - upper["high_band_ratio"] > criteria.TONE_RISE_HIGH_RATIO:
            status = _worst([status, WARN])
            warnings.append(
                f"High-band energy rose between {upper['knob']:g} and {lower['knob']:g}."
            )

    details = (
        "\n".join(
            f"Knob {point['knob']:g}: centroid {point['centroid_hz']:.0f} Hz, "
            f"high-band ratio {point['high_band_ratio']:.3f}, level {point['dbfs']:.1f} dBFS"
            + (" (clipped)" if point["clipped"] else "")
            for point in curve
        )
        + f"\n\nCentroid drop: {centroid_drop:.0f} Hz ({centroid_ratio * 100:.1f}%) - "
        f"high-band reduction: {high_drop * 100:.1f}% - level change: {level_delta:+.1f} dB\n"
        "The tone control only proves that the capacitor/resistor network alters the spectrum; "
        "it does not identify the capacitor value."
    )
    if warnings:
        details += "\n\n" + "\n".join(warnings)
    metrics = {
        "curve": curve,
        "bright": _metrics_dict(bright.metrics),
        "dark": _metrics_dict(dark.metrics),
        "centroid_shift_ratio": centroid_ratio,
        "centroid_drop_hz": centroid_drop,
        "high_band_reduction": high_drop,
        "level_change_db": level_delta,
        "warnings": warnings,
    }
    return _result(definition, status, summary, details, metrics)


def _paired_change(definition: TestDefinition, captures: list[Any], label_a: str, label_b: str) -> tuple[str, str, str, dict[str, Any]]:
    first, second = captures[0], captures[1]
    first_status, first_message = _audibility(first.metrics)
    second_status, second_message = _audibility(second.metrics, criteria.AUDIBILITY_PAIRED_SECOND_DBFS)
    level_change = abs(_metric(first.metrics, "dbfs") - _metric(second.metrics, "dbfs"))
    centroid_a = _metric(first.metrics, "spectral_centroid_hz")
    centroid_b = _metric(second.metrics, "spectral_centroid_hz")
    centroid_shift = abs(centroid_a - centroid_b) / max(1.0, centroid_a)
    shape_change = _shape_distance(first.metrics, second.metrics)
    meaningful = (level_change >= criteria.PAIRED_MEANINGFUL_LEVEL_DB or centroid_shift >= criteria.PAIRED_MEANINGFUL_CENTROID_RATIO or shape_change >= criteria.PAIRED_MEANINGFUL_SHAPE_DB)
    strong = (level_change >= criteria.PAIRED_STRONG_LEVEL_DB or centroid_shift >= criteria.PAIRED_STRONG_CENTROID_RATIO or shape_change >= criteria.PAIRED_STRONG_SHAPE_DB)
    warnings: list[str] = []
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
    if first_status == WARN:
        status = _worst([status, WARN])
        warnings.append(first_message)
    if second_status == WARN:
        status = _worst([status, WARN])
        warnings.append(second_message)
    fund_a = _metric(first.metrics, "fundamental_hz", 0.0)
    fund_b = _metric(second.metrics, "fundamental_hz", 0.0)
    if fund_a > 0.0 and fund_b > 0.0:
        relative = abs(fund_a - fund_b) / max(1.0, min(fund_a, fund_b))
        if relative > criteria.PAIRED_FUNDAMENTAL_REL_TOLERANCE:
            status = _worst([status, WARN])
            warnings.append(
                f"Different notes detected ({fund_a:.0f} Hz vs {fund_b:.0f} Hz). "
                "Play the same chord for a fair comparison."
            )
    details = (
        f"{label_a}: {_metric(first.metrics, 'dbfs'):.1f} dBFS RMS, "
        f"centroid {centroid_a:.0f} Hz\n"
        f"{label_b}: {_metric(second.metrics, 'dbfs'):.1f} dBFS RMS, "
        f"centroid {centroid_b:.0f} Hz\n"
        f"Level difference: {level_change:.1f} dB - centroid shift: {centroid_shift * 100:.1f}% - "
        f"spectral-shape difference: {shape_change:.1f} dB\n\n"
        "Some circuits are designed for subtle changes. Repeat before investigating wiring if the result is borderline."
    )
    if warnings:
        details += "\n\n" + "\n".join(warnings)
    metrics = {
        "first": _metrics_dict(first.metrics),
        "second": _metrics_dict(second.metrics),
        "level_change_db": level_change,
        "centroid_shift_ratio": centroid_shift,
        "shape_change_db": shape_change,
        "warnings": warnings,
    }
    return status, summary, details, metrics


def _group_by_pickup(captures: list[Any]) -> dict[str, list[Any]]:
    groups: dict[str, list[Any]] = {}
    for capture in captures:
        action = getattr(capture, "action", {}) or {}
        pickup_id = str(action.get("pickup_id") or "pickup")
        groups.setdefault(pickup_id, []).append(capture)
    return groups


def _evaluate_varicoil_switch(definition: TestDefinition, captures: list[Any]) -> TestResult:
    groups = _group_by_pickup(captures)
    statuses: list[str] = []
    lines: list[str] = []
    per_pickup: dict[str, Any] = {}
    for pickup_id, group in groups.items():
        off = next(
            (capture for capture in group if str((capture.action or {}).get("setting")) == "off"),
            group[0],
        )
        on = next(
            (capture for capture in group if str((capture.action or {}).get("setting")) == "on"),
            group[-1],
        )
        if len(group) < 2:
            statuses.append(WARN)
            lines.append(f"{pickup_id}: incomplete off/on pair; repeat both captures.")
            continue
        status, summary, details, metrics = _paired_change(
            definition, [off, on], "VariCoil off", "VariCoil on"
        )
        statuses.append(status)
        lines.append(f"{pickup_id}: {summary}")
        if details:
            lines.append(details)
        per_pickup[pickup_id] = {"status": status, "summary": summary, "metrics": metrics}
    status = _worst(statuses) if statuses else FAIL
    if status == FAIL:
        summary = "The VariCoil switch changed at least one pickup into an unusable state, or it produced no measurable change."
    elif status == WARN:
        summary = "The VariCoil switch changed the response, but at least one pickup needs a repeat or a closer look."
    else:
        summary = "Every targeted pickup produced a clear change when the VariCoil switch was engaged."
    details = "\n".join(lines) + (
        "\n\nA coil split can be subtle on a high-gain input. Use a clean input and a consistent attack."
    )
    return _result(definition, status, summary, details, {"pickups": per_pickup})


def _evaluate_varicoil_ladder(
    definition: TestDefinition, captures: list[Any], config: GuitarConfig
) -> TestResult:
    groups = _group_by_pickup(captures)
    statuses: list[str] = []
    lines: list[str] = []
    per_pickup: dict[str, Any] = {}
    for pickup_id, group in groups.items():
        pickup = config.pickup(pickup_id)
        label = pickup.label if pickup else pickup_id
        ordered = sorted(group, key=lambda capture: _capture_knob(capture))
        if len(ordered) < 3:
            statuses.append(WARN)
            lines.append(f"{label}: only {len(ordered)} point(s) captured; a sweep needs at least 3.")
            continue
        curve = []
        for capture in ordered:
            curve.append(
                {
                    "knob": _capture_knob(capture),
                    "dbfs": _metric(capture.metrics, "dbfs"),
                    "centroid_hz": _metric(capture.metrics, "spectral_centroid_hz"),
                    "high_band_ratio": _metric(capture.metrics, "high_band_ratio", 0.0),
                    "resonance_hz": _metric(capture.metrics, "resonance_hz", 0.0),
                    "shape": _capture_shape(capture.metrics),
                    "clipped": bool(getattr(capture.metrics, "clipped", False)),
                }
            )
        centroids = [point["centroid_hz"] for point in curve]
        highs = [point["high_band_ratio"] for point in curve]
        levels = [point["dbfs"] for point in curve]
        span_centroid = max(centroids) - min(centroids)
        span_high = max(highs) - min(highs)
        span_level = max(levels) - min(levels)
        zero_end = str(
            (ordered[0].action or {}).get("varicoil_zero", config.varicoil_zero)
        )
        if span_centroid >= criteria.VARICOIL_PASS_CENTROID_HZ or span_high >= criteria.VARICOIL_PASS_HIGH_RATIO or span_level >= criteria.VARICOIL_PASS_LEVEL_DB:
            status = PASS
        elif span_centroid >= criteria.VARICOIL_WARN_CENTROID_HZ or span_high >= criteria.VARICOIL_WARN_HIGH_RATIO or span_level >= criteria.VARICOIL_WARN_LEVEL_DB:
            status = WARN
        else:
            status = FAIL
        max_spread = max((_metric(capture.metrics, "dbfs_spread", 0.0) for capture in ordered), default=0.0)
        if max_spread > criteria.TAKE_SPREAD_WARN_DB:
            status = _worst([status, WARN])
            lines.append(
                f"{label}: takes vary by up to {max_spread:.1f} dB across the sweep; use a steadier attack."
            )

        # Direction: the declared 0 end is the full humbucker (or the split end).
        if zero_end == "humbucker":
            level_ok = levels[0] >= levels[-1] - criteria.VARICOIL_DIRECTION_LEVEL_TOLERANCE_DB
            bright_ok = centroids[-1] >= centroids[0] - criteria.VARICOIL_DIRECTION_CENTROID_TOLERANCE_HZ
            direction_text = "0 = humbucker (louder/darker), 10 = split (quieter/brighter)"
        else:
            level_ok = levels[-1] >= levels[0] - criteria.VARICOIL_DIRECTION_LEVEL_TOLERANCE_DB
            bright_ok = centroids[0] >= centroids[-1] - criteria.VARICOIL_DIRECTION_CENTROID_TOLERANCE_HZ
            direction_text = "0 = split (quieter/brighter), 10 = humbucker (louder/darker)"
        if not (level_ok and bright_ok):
            status = _worst([status, WARN])
            lines.append(
                f"{label}: the sweep runs opposite to the declared direction ({direction_text}). "
                "Confirm which end of the knob is the full humbucker."
            )

        # Dead spots: a flat adjacent pair while the total sweep is large.
        if span_centroid >= criteria.VARICOIL_PASS_CENTROID_HZ or span_high >= criteria.VARICOIL_PASS_HIGH_RATIO or span_level >= criteria.VARICOIL_PASS_LEVEL_DB:
            for index in range(len(curve) - 1):
                upper, lower = curve[index], curve[index + 1]
                delta_centroid = abs(lower["centroid_hz"] - upper["centroid_hz"])
                delta_high = abs(lower["high_band_ratio"] - upper["high_band_ratio"])
                delta_level = abs(lower["dbfs"] - upper["dbfs"])
                if delta_centroid < criteria.VARICOIL_DEADSPOT_CENTROID_HZ and delta_high < criteria.VARICOIL_DEADSPOT_HIGH_RATIO and delta_level < criteria.VARICOIL_DEADSPOT_LEVEL_DB:
                    status = _worst([status, WARN])
                    lines.append(
                        f"{label}: almost no change between {upper['knob']:g} and "
                        f"{lower['knob']:g}. Possible dead spot or a shorted section."
                    )

        # A blend can legitimately wiggle, but a large reversal in the middle is
        # worth flagging because it can indicate a damaged track or a miswire.
        deltas = [centroids[index + 1] - centroids[index] for index in range(len(centroids) - 1)]
        trend = 1 if centroids[-1] >= centroids[0] else -1
        reversals = [delta for delta in deltas if trend * delta < criteria.VARICOIL_REVERSAL_CENTROID_HZ]
        if reversals:
            status = _worst([status, WARN])
            lines.append(
                f"{label}: the sweep reverses direction in the middle. Repeat, then inspect the "
                "pot track and wiring if it persists."
            )

        statuses.append(status)
        lines.append(
            f"{label}: span {span_centroid:.0f} Hz centroid, {span_high * 100:.1f} points "
            f"high-band, {span_level:.1f} dB level ({direction_text})."
        )
        per_pickup[pickup_id] = {
            "status": status,
            "curve": curve,
            "span_centroid_hz": span_centroid,
            "span_high_band_ratio": span_high,
            "span_level_db": span_level,
            "direction": direction_text,
        }

    status = _worst(statuses) if statuses else FAIL
    if status == PASS:
        summary = "Every targeted pickup produced a progressive, usable VariCoil sweep."
    elif status == WARN:
        summary = "The VariCoil sweep works, but at least one pickup is weak, reversed, or needs a repeat."
    else:
        summary = "At least one VariCoil sweep produced no meaningful change. Check the control and its wiring."
    details = "\n".join(lines) + (
        "\n\nA VariCoil/coil blend is not required to be perfectly monotonic. The endpoint span, "
        "direction, and the absence of dead spots matter more than a smooth line."
    )
    return _result(definition, status, summary, details, {"pickups": per_pickup})


def _evaluate_varicoil_hum(
    definition: TestDefinition, captures: list[Any], config: GuitarConfig
) -> TestResult:
    """Compare mains hum at the split and humbucker ends with strings muted."""
    groups = _group_by_pickup(captures)
    statuses: list[str] = []
    lines: list[str] = []
    per_pickup: dict[str, Any] = {}
    zero_end = config.varicoil_zero
    for pickup_id, group in groups.items():
        pickup = config.pickup(pickup_id)
        label = pickup.label if pickup else pickup_id
        split = next(
            (capture for capture in group if str((capture.action or {}).get("end")) == "split"),
            None,
        )
        humbucker = next(
            (capture for capture in group if str((capture.action or {}).get("end")) == "humbucker"),
            None,
        )
        if split is None or humbucker is None:
            statuses.append(WARN)
            lines.append(f"{label}: incomplete split/humbucker hum pair; repeat both captures.")
            continue

        hum_split = _metric(split.metrics, "hum_dbfs")
        hum_humbucker = _metric(humbucker.metrics, "hum_dbfs")
        reduction = hum_split - hum_humbucker
        split_dbfs = _metric(split.metrics, "dbfs")
        humbucker_dbfs = _metric(humbucker.metrics, "dbfs")

        if reduction >= criteria.HUM_REJECTION_PASS_DB:
            status = PASS
            lines.append(
                f"{label}: hum dropped {reduction:.1f} dB in humbucker mode "
                f"({hum_split:.1f} -> {hum_humbucker:.1f} dBFS)."
            )
        elif reduction >= criteria.HUM_REJECTION_WARN_DB:
            status = WARN
            lines.append(
                f"{label}: hum dropped only {reduction:.1f} dB in humbucker mode "
                f"({hum_split:.1f} -> {hum_humbucker:.1f} dBFS). Repeat and check grounding/wiring."
            )
        else:
            status = FAIL
            if reduction < 0.0:
                reason = (
                    "hum increased in humbucker mode; confirm which knob end is the humbucker"
                )
            else:
                reason = (
                    "no meaningful hum reduction in humbucker mode; the second coil may not be engaging"
                )
            lines.append(
                f"{label}: {reason} (split {hum_split:.1f} dBFS, humbucker "
                f"{hum_humbucker:.1f} dBFS, change {reduction:+.1f} dB)."
            )

        if max(split_dbfs, humbucker_dbfs) > criteria.HUM_CAPTURE_MAX_SILENT_DBFS:
            status = _worst([status, WARN])
            lines.append(
                f"{label}: the muted capture reached {max(split_dbfs, humbucker_dbfs):.1f} dBFS RMS; "
                "mute the strings more firmly (or lower input gain) so played notes do not "
                "contaminate the hum reading."
            )

        statuses.append(status)
        per_pickup[pickup_id] = {
            "status": status,
            "hum_split_dbfs": hum_split,
            "hum_humbucker_dbfs": hum_humbucker,
            "reduction_db": reduction,
            "split_dbfs": split_dbfs,
            "humbucker_dbfs": humbucker_dbfs,
            "varicoil_zero": zero_end,
        }

    if not statuses:
        status = FAIL
        summary = "No hum-rejection captures were available."
    else:
        status = _worst(statuses)
        if status == PASS:
            summary = "Every targeted pickup reduced mains hum clearly in humbucker mode."
        elif status == WARN:
            summary = "At least one pickup reduced hum only weakly or needs a cleaner muted capture."
        else:
            summary = (
                "At least one pickup did not reduce mains hum in humbucker mode. "
                "Check which end is the humbucker and verify the coil wiring."
            )
    details = "\n".join(lines) + (
        "\n\nThis test compares mains-hum energy (50/60 Hz band) with the strings muted at the "
        "split and humbucker ends, using the same input gain. It does not identify the pickup model."
    )
    metrics = {"pickups": per_pickup, "varicoil_zero": zero_end}
    return _result(definition, status, summary, details, metrics)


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
    phase_checked = 0
    phase_failures = 0
    phase_warnings = 0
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
            if db < criteria.SELECTOR_SILENT_POSITION_DBFS:
                status = PASS
                lines.append(f"Position {index} ({expected_description}): correctly silent at {db:.1f} dBFS.")
            else:
                status = FAIL
                lines.append(f"Position {index} should be silent but produced {db:.1f} dBFS.")
            statuses.append(status)
            continue

        audible_status, audible_message = _audibility(metrics, criteria.AUDIBILITY_SELECTOR_POSITION_DBFS)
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
        if shape_distance <= criteria.SELECTOR_PASS_SHAPE_DB and level_distance <= criteria.SELECTOR_PASS_LEVEL_DB:
            status = PASS
            routing_confirmed += 1
            lines.append(
                f"Position {index} ({expected_description}): routing consistent with pickup references "
                f"(shape delta  {shape_distance:.1f} dB, level delta  {level_distance:.1f} dB)."
            )
        elif shape_distance <= criteria.SELECTOR_WARN_SHAPE_DB and level_distance <= criteria.SELECTOR_WARN_LEVEL_DB:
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
        if len(active_ids) >= 2 and len(expected_refs) == len(active_ids):
            phase_checked += 1
            reference_level = max(_metric(ref, "dbfs") for ref in expected_refs)
            level_gap = db - reference_level
            observed_low = _metric(metrics, "low_high_db", 0.0)
            expected_low = sum(_metric(ref, "low_high_db", 0.0) for ref in expected_refs) / len(expected_refs)
            low_gap = observed_low - expected_low
            if level_gap < criteria.SELECTOR_PHASE_FAIL_LEVEL_DB or (level_gap < criteria.SELECTOR_PHASE_WARN_LEVEL_DB and low_gap < criteria.SELECTOR_PHASE_LOW_GAP_DB):
                status = FAIL
                phase_failures += 1
                lines.append(
                    f"Position {index} ({expected_description}): the combined pickups are "
                    f"{abs(level_gap):.1f} dB quieter than the louder pickup alone "
                    f"(low-end gap {low_gap:+.1f} dB). This is the cancellation signature "
                    "of out-of-phase wiring; check the phase switch or one pickup's hot/ground wires."
                )
            elif level_gap < criteria.SELECTOR_PHASE_WARN_LEVEL_DB or low_gap < criteria.SELECTOR_PHASE_LOW_GAP_DB:
                status = _worst([status, WARN])
                phase_warnings += 1
                lines.append(
                    f"Position {index} ({expected_description}): the blend is {abs(level_gap):.1f} dB "
                    f"below the louder pickup (low-end gap {low_gap:+.1f} dB). Confirm both pickups "
                    "are in phase and that the selector really engages both."
                )
            else:
                lines.append(
                    f"Position {index} ({expected_description}): combined level is "
                    f"{level_gap:+.1f} dB relative to the louder pickup; no cancellation signature."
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
            if level_delta < criteria.SELECTOR_DUPLICATE_LEVEL_DB and shape_delta < criteria.SELECTOR_DUPLICATE_SHAPE_DB:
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
            if phase_failures:
                summary = (
                    "At least one combined-pickup position shows out-of-phase cancellation "
                    f"({phase_failures} position(s)). Review the details below."
                )
            else:
                summary = "At least one selector position failed the response check. Review the details below."
        elif status == WARN and duplicate_pairs:
            summary = "Selector is audible, but one or more positions may share the same routing."
        elif status == WARN and phase_warnings:
            summary = "Selector is audible, but at least one combined position should be rechecked for phase."

    details = "\n".join(lines)
    details += (
        "\n\nAcoustic selector validation compares spectral shape and level with individually tested pickups. "
        "It cannot prove the switch's internal contact arrangement; a multimeter is required for continuity testing. "
        "The phase check is a cancellation screen, not a polarity measurement."
    )
    metrics = {
        "routing_confirmed": routing_confirmed,
        "routing_attempted": routing_attempted,
        "audible_positions": audible_positions,
        "duplicate_pairs": duplicate_pairs,
        "phase_checked": phase_checked,
        "phase_failures": phase_failures,
        "phase_warnings": phase_warnings,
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
        return _evaluate_pickup(definition, captures[0], config, references)
    if definition.id == "selector_routing":
        return _evaluate_selector(definition, captures, config, references)
    if definition.id.startswith("volume_") or definition.id == "master_volume":
        return _evaluate_volume(definition, captures)
    if definition.id.startswith("tone_") or definition.id == "master_tone" or definition.id.startswith("master_tone_"):
        return _evaluate_tone(definition, captures)
    if definition.id.startswith("coil_split_"):
        status, summary, details, metrics = _paired_change(definition, captures, "full humbucker", "split mode")
        return _result(definition, status, summary, details, metrics)
    if definition.id == "varicoil_switch":
        return _evaluate_varicoil_switch(definition, captures)
    if definition.id == "varicoil_knob":
        return _evaluate_varicoil_ladder(definition, captures, config)
    if definition.id == "varicoil_hum":
        return _evaluate_varicoil_hum(definition, captures, config)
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
