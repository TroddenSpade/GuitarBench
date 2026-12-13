"""Pickup and selector catalog used by GuitarBench.

The electrical values in this module are deliberately broad.  They describe
common pickup families, not a promise about any particular manufacturer's
model, and are suitable for UI hints rather than precision measurement.
"""

from __future__ import annotations

from itertools import combinations
from typing import TYPE_CHECKING, Any, Sequence

if TYPE_CHECKING:  # Avoid a runtime import cycle with models.py.
    from .models import SelectorPosition


BODY_STYLES: dict[str, str] = {
    "les_paul": "Les Paul",
    "telecaster": "Telecaster",
    "sg": "SG",
    "jazzmaster": "Jazzmaster",
    "stratocaster": "Stratocaster",
}


def body_style_label(body_style: str) -> str:
    return BODY_STYLES.get(body_style, BODY_STYLES["les_paul"])


PICKUP_CATALOG: dict[str, dict[str, Any]] = {
    "single_coil": {
        "label": "Single Coil",
        "description": "Traditional bright, articulate passive single-coil pickup.",
        "coils": 1,
        "coil_splittable": False,
        "typical_dc_resistance_kohm": (5.0, 8.5),
        "typical_inductance_h": (1.5, 3.5),
        "relative_output": "low to medium",
        "tone": "bright, open, and articulate",
        "usual_magnets": ("Alnico II", "Alnico III", "Alnico V", "ceramic"),
    },
    "humbucker": {
        "label": "Humbucker",
        "description": "Passive dual-coil pickup with hum cancellation in normal use.",
        "coils": 2,
        "coil_splittable": True,
        "typical_dc_resistance_kohm": (6.5, 16.5),
        "typical_inductance_h": (3.0, 9.0),
        "relative_output": "medium to high",
        "tone": "full, warm, and smooth with a stronger midrange",
        "usual_magnets": ("Alnico II", "Alnico IV", "Alnico V", "Alnico VIII", "ceramic"),
    },
    "p90": {
        "label": "P90",
        "description": "Wide passive single-coil pickup; a P90 is not a splittable dual coil.",
        "coils": 1,
        "coil_splittable": False,
        "typical_dc_resistance_kohm": (7.0, 10.5),
        "typical_inductance_h": (3.0, 6.5),
        "relative_output": "medium",
        "tone": "gritty, broad, and mid-forward",
        "usual_magnets": ("Alnico II", "Alnico III", "Alnico V", "ceramic"),
    },
    "mini_humbucker": {
        "label": "Mini Humbucker",
        "description": "Narrow-aperture passive dual-coil pickup with hum cancellation.",
        "coils": 2,
        "coil_splittable": True,
        "typical_dc_resistance_kohm": (5.5, 10.0),
        "typical_inductance_h": (2.0, 5.5),
        "relative_output": "medium",
        "tone": "clear and focused with a tighter low end",
        "usual_magnets": ("Alnico II", "Alnico V", "ceramic"),
    },
    "filtertron": {
        "label": "Filter'Tron",
        "description": "Dual-coil pickup family with a typically clear, twangy response.",
        "coils": 2,
        "coil_splittable": True,
        "typical_dc_resistance_kohm": (3.5, 8.0),
        "typical_inductance_h": (1.2, 4.0),
        "relative_output": "low to medium",
        "tone": "clear, twangy, and dynamically open",
        "usual_magnets": ("Alnico IV", "Alnico V", "ceramic"),
    },
    "wide_range": {
        "label": "Wide Range Humbucker",
        "description": "Large-format dual-coil pickup, commonly using threaded pole pieces.",
        "coils": 2,
        "coil_splittable": True,
        "typical_dc_resistance_kohm": (8.0, 12.0),
        "typical_inductance_h": (3.0, 7.0),
        "relative_output": "medium to high",
        "tone": "bold and full with extended treble clarity",
        "usual_magnets": ("CuNiFe", "Alnico V", "ceramic"),
    },
    "jazzmaster": {
        "label": "Jazzmaster Single Coil",
        "description": "Wide, flat passive single-coil pickup with a broad sensing aperture.",
        "coils": 1,
        "coil_splittable": False,
        "typical_dc_resistance_kohm": (6.0, 9.0),
        "typical_inductance_h": (2.5, 5.0),
        "relative_output": "medium",
        "tone": "full, clear, and slightly compressed sounding",
        "usual_magnets": ("Alnico II", "Alnico V", "ceramic"),
    },
    "lipstick": {
        "label": "Lipstick Single Coil",
        "description": "Tube-covered passive single-coil pickup with a characteristically open tone.",
        "coils": 1,
        "coil_splittable": False,
        "typical_dc_resistance_kohm": (3.0, 6.5),
        "typical_inductance_h": (1.0, 3.5),
        "relative_output": "low to medium",
        "tone": "jangly, airy, and direct",
        "usual_magnets": ("Alnico V", "Alnico VI", "ceramic"),
    },
    "gold_foil": {
        "label": "Gold Foil",
        "description": "Foil-covered pickup; this catalog entry assumes the common single-coil form.",
        "coils": 1,
        "coil_splittable": False,
        "typical_dc_resistance_kohm": (4.0, 10.0),
        "typical_inductance_h": (1.5, 5.5),
        "relative_output": "low to medium",
        "tone": "lo-fi, clear, and touch-sensitive",
        "usual_magnets": ("Alnico III", "Alnico V", "ceramic", "rubberized ferrite"),
    },
    "active_humbucker": {
        "label": "Active Humbucker",
        "description": "Dual-coil pickup with an integral powered preamplifier.",
        "coils": 2,
        "coil_splittable": True,
        "typical_dc_resistance_kohm": None,
        "typical_inductance_h": None,
        "relative_output": "high",
        "tone": "high-output, controlled, and consistent across cable loads",
        "usual_magnets": ("Alnico V", "ceramic"),
        "requires_power": True,
    },
    "active_single": {
        "label": "Active Single Coil",
        "description": "Single-pickup form factor with an integral powered preamplifier.",
        "coils": 1,
        "coil_splittable": False,
        "typical_dc_resistance_kohm": None,
        "typical_inductance_h": None,
        "relative_output": "medium to high",
        "tone": "clear, quiet, and consistent across cable loads",
        "usual_magnets": ("Alnico II", "Alnico V", "ceramic"),
        "requires_power": True,
    },
    "piezo": {
        "label": "Piezo",
        "description": "Piezoelectric transducer; DC resistance of the element is not a useful pickup test.",
        "coils": 0,
        "coil_splittable": False,
        "typical_dc_resistance_kohm": None,
        "typical_inductance_h": None,
        "relative_output": "preamp dependent",
        "tone": "immediate, bright, and acoustic-like",
        "usual_magnets": (),
        "requires_power": False,
    },
    "other": {
        "label": "Other / Custom",
        "description": "Unspecified or custom pickup; verify its wiring and topology independently.",
        "coils": None,
        "coil_splittable": False,
        "typical_dc_resistance_kohm": None,
        "typical_inductance_h": None,
        "relative_output": "unknown",
        "tone": "unknown",
        "usual_magnets": (),
    },
}

PICKUP_POSITION_LABELS: dict[str, str] = {
    "bridge": "Bridge",
    "middle_bridge": "Middle / Bridge",
    "middle": "Middle",
    "middle_neck": "Middle / Neck",
    "neck": "Neck",
    "only": "Pickup",
}

_POSITION_IDS: dict[int, tuple[str, ...]] = {
    1: ("bridge",),
    2: ("neck", "bridge"),
    3: ("neck", "middle", "bridge"),
    4: ("neck", "middle_neck", "middle_bridge", "bridge"),
}


def pickup_kinds() -> tuple[str, ...]:
    """Return all stable pickup-family keys in display order."""

    return tuple(PICKUP_CATALOG)


def pickup_display_label(kind: str) -> str:
    """Return a human-readable label, falling back to a cleaned-up key."""

    entry = PICKUP_CATALOG.get(kind)
    if entry is None:
        return str(kind).replace("_", " ").strip().title() or "Unknown"
    return str(entry["label"])


# A short alias is convenient for views and keeps the public API discoverable.
display_label = pickup_display_label


def pickup_properties(kind: str) -> dict[str, Any]:
    """Return a copy of a catalog entry so callers cannot mutate the catalog."""

    source = PICKUP_CATALOG.get(kind, PICKUP_CATALOG["other"])
    return dict(source)


def is_coil_splittable(kind: str) -> bool:
    """Whether this family has two coils that can conventionally be split.

    Housing shape alone is not enough: P90, Jazzmaster, lipstick, gold-foil,
    and active single pickups are therefore not marked as coil-splittable.
    Actual splitting still requires the appropriate coil wires and controls.
    """

    return bool(PICKUP_CATALOG.get(kind, PICKUP_CATALOG["other"])["coil_splittable"])


def coil_splittable_kinds() -> tuple[str, ...]:
    return tuple(kind for kind in PICKUP_CATALOG if is_coil_splittable(kind))


def pickup_positions(count: int) -> tuple[str, ...]:
    """Return position identifiers ordered from neck to bridge for 1-4 pickups."""

    try:
        return _POSITION_IDS[count]
    except (KeyError, TypeError) as exc:
        raise ValueError("GuitarBench supports between 1 and 4 pickups") from exc


positions_for = pickup_positions


def position_display_label(position: str) -> str:
    return PICKUP_POSITION_LABELS.get(
        position, str(position).replace("_", " ").strip().title() or "Pickup"
    )


def _candidate_indices(count: int, positions: int) -> list[tuple[int, ...]]:
    """Build a useful sequence of unique pickup combinations.

    The common two- and three-pickup selector maps are explicit.  Other maps
    favor individual pickups and adjacent combinations before less common
    combinations.  If more positions than unique combinations are requested,
    the caller repeats this sequence because no unique map is mathematically
    possible.
    """

    if positions == 1:
        return [(count - 1,)]
    if positions == count:
        return [(index,) for index in range(count)]
    if positions < count:
        # Evenly space single pickups across the available selector throws.
        return [
            (round(index * (count - 1) / (positions - 1)),)
            for index in range(positions)
        ]

    common: dict[tuple[int, int], list[tuple[int, ...]]] = {
        (2, 3): [(0,), (0, 1), (1,)],
        (3, 4): [(0,), (0, 1), (1, 2), (2,)],
        (3, 5): [(0,), (0, 1), (1,), (1, 2), (2,)],
    }
    if (count, positions) in common:
        return list(common[(count, positions)])

    preferred: dict[int, list[tuple[int, ...]]] = {
        1: [(0,)],
        2: [(0,), (0, 1), (1,)],
        3: [(0,), (0, 1), (1,), (1, 2), (2,), (0, 2), (0, 1, 2)],
        4: [
            (0,), (0, 1), (1,), (1, 2), (2,), (2, 3), (3,),
            (0, 2), (1, 3), (0, 3), (0, 1, 2), (1, 2, 3),
            (0, 1, 3), (0, 2, 3), (0, 1, 2, 3),
        ],
    }
    ordered = list(preferred[count])
    present = set(ordered)
    for size in range(1, count + 1):
        for candidate in combinations(range(count), size):
            if candidate not in present:
                ordered.append(candidate)
                present.add(candidate)
    return ordered


def selector_combinations(
    pickup_ids: Sequence[str], position_count: int
) -> list[tuple[str, ...]]:
    """Generate active pickup IDs for each of zero to six selector positions.

    Combinations are nonempty and unique whenever enough distinct combinations
    exist.  Beyond that limit the useful combinations repeat in a stable order.
    Pickup order is the configured neck-to-bridge order.
    """

    if not isinstance(position_count, int) or isinstance(position_count, bool):
        raise ValueError("Selector position count must be an integer from 0 to 6")
    if not 0 <= position_count <= 6:
        raise ValueError("Selector position count must be from 0 to 6")
    ids = [str(pickup_id) for pickup_id in pickup_ids]
    if len(ids) > 4:
        raise ValueError("GuitarBench supports at most 4 pickups")
    if not ids or position_count == 0:
        return []

    candidates = _candidate_indices(len(ids), position_count)
    return [
        tuple(ids[index] for index in candidates[index % len(candidates)])
        for index in range(position_count)
    ]


def selector_label(
    active_pickups: Sequence[str], pickups: Sequence[Any] | None = None
) -> str:
    """Create a selector label from pickup positions or readable pickup IDs."""

    labels_by_id: dict[str, str] = {}
    if pickups is not None:
        for pickup in pickups:
            pickup_id = str(getattr(pickup, "id", pickup))
            position = getattr(pickup, "position", None)
            labels_by_id[pickup_id] = (
                position_display_label(str(position))
                if position is not None
                else position_display_label(pickup_id)
            )
    labels = [
        labels_by_id.get(pickup_id, position_display_label(pickup_id))
        for pickup_id in active_pickups
    ]
    return " + ".join(labels) if labels else "Off"


def generate_selector_map(
    pickups: Sequence[Any], position_count: int
) -> list["SelectorPosition"]:
    """Generate :class:`SelectorPosition` objects for the supplied pickups.

    Items may be pickup objects (using their ``id`` and ``position`` fields) or
    plain pickup-ID strings.  The local import keeps the catalog independently
    importable while returning the application's normal configuration type.
    """

    from .models import SelectorPosition

    ids = [str(getattr(pickup, "id", pickup)) for pickup in pickups]
    return [
        SelectorPosition(
            label=selector_label(active, pickups),
            active_pickups=list(active),
        )
        for active in selector_combinations(ids, position_count)
    ]


def generate_selector_dicts(
    pickups: Sequence[Any], position_count: int
) -> list[dict[str, Any]]:
    """JSON-ready counterpart to :func:`generate_selector_map`."""

    return [position.to_dict() for position in generate_selector_map(pickups, position_count)]


__all__ = [
    "BODY_STYLES",
    "PICKUP_CATALOG",
    "PICKUP_POSITION_LABELS",
    "body_style_label",
    "coil_splittable_kinds",
    "display_label",
    "generate_selector_dicts",
    "generate_selector_map",
    "is_coil_splittable",
    "pickup_display_label",
    "pickup_kinds",
    "pickup_positions",
    "pickup_properties",
    "position_display_label",
    "positions_for",
    "selector_combinations",
    "selector_label",
]
