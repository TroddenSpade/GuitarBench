"""Serializable guitar configuration model."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from . import catalog


COIL_SPLIT_MODES = ("none", "global", "individual")
VARICOIL_SCOPES = ("shared", "per_pickup")
VARICOIL_ZERO_ENDS = ("humbucker", "split")


@dataclass
class PickupConfig:
    id: str
    position: str
    kind: str = "humbucker"
    dc_resistance: float | None = None
    # DC resistance measured with the coil split / varicoil in its split
    # position.  Optional; used to prove that one coil is really disconnected.
    dc_resistance_split: float | None = None

    @property
    def label(self) -> str:
        return catalog.position_display_label(self.position)

    @property
    def kind_label(self) -> str:
        return catalog.pickup_display_label(self.kind)

    @property
    def splittable(self) -> bool:
        return catalog.is_coil_splittable(self.kind)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "position": self.position,
            "kind": self.kind,
            "dc_resistance": self.dc_resistance,
            "dc_resistance_split": self.dc_resistance_split,
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "PickupConfig":
        if not isinstance(value, dict):
            raise ValueError("A pickup entry must be an object")

        def _resistance(raw: Any) -> float | None:
            try:
                return float(raw) if raw not in (None, "") else None
            except (TypeError, ValueError):
                return None

        return cls(
            id=str(value.get("id") or value.get("position") or "pickup"),
            position=str(value.get("position") or value.get("id") or "bridge"),
            kind=str(value.get("kind") or "humbucker"),
            dc_resistance=_resistance(value.get("dc_resistance")),
            dc_resistance_split=_resistance(value.get("dc_resistance_split")),
        )


@dataclass
class SelectorPosition:
    label: str
    active_pickups: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {"label": self.label, "active_pickups": list(self.active_pickups)}

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "SelectorPosition":
        if not isinstance(value, dict):
            raise ValueError("A selector position must be an object")
        active = value.get("active_pickups", [])
        if isinstance(active, str):
            active = [active]
        if not isinstance(active, list):
            active = []
        return cls(
            label=str(value.get("label") or "Position"),
            active_pickups=[str(item) for item in active],
        )


@dataclass
class GuitarConfig:
    name: str = "My Guitar"
    pickups: list[PickupConfig] = field(default_factory=list)
    selector_positions: int = 3
    selector_map: list[SelectorPosition] = field(default_factory=list)
    master_volume: bool = False
    individual_volumes: bool = True
    master_tone: bool = False
    individual_tones: bool = True
    coil_split: str = "none"
    varicoil_switch: bool = False
    varicoil_knob: bool = False
    phase_switch: bool = False
    series_parallel_switch: bool = False
    notes: str = ""
    version: int = 1
    # Appended after all original fields so legacy positional constructors
    # keep the same meaning. Prefer keywords in application code.
    body_style: str = "les_paul"
    # How the varicoil is wired: one shared knob for every splittable pickup,
    # or one knob per pickup.  ``varicoil_targets`` limits a shared control to
    # specific pickup IDs; an empty list means "all splittable pickups".
    varicoil_scope: str = "shared"
    varicoil_targets: list[str] = field(default_factory=list)
    # Which physical end of the varicoil is the full humbucker.  The opposite
    # end is the split/single-like end.  Used for direction-aware reporting.
    varicoil_zero: str = "humbucker"
    varicoil_steps: int = 6

    def pickup(self, pickup_id: str) -> PickupConfig | None:
        for pickup in self.pickups:
            if pickup.id == pickup_id:
                return pickup
        return None

    def splittable_pickups(self) -> list[PickupConfig]:
        return [pickup for pickup in self.pickups if pickup.splittable]

    def enabled_features(self) -> list[str]:
        features: list[str] = []
        if self.master_volume:
            features.append("Master volume")
        if self.individual_volumes:
            features.append("Pickup volumes")
        if self.master_tone:
            features.append("Master tone")
        if self.individual_tones:
            features.append("Pickup tones")
        if self.coil_split != "none":
            features.append("Coil split")
        if self.varicoil_switch:
            features.append("VariCoil switch")
        if self.varicoil_knob:
            scope = "shared" if self.varicoil_scope == "shared" else "per pickup"
            features.append(f"VariCoil knob ({scope})")
        if self.phase_switch:
            features.append("Phase switch")
        if self.series_parallel_switch:
            features.append("Series / parallel")
        return features

    def validate(self) -> "GuitarConfig":
        """Repair recoverable inconsistencies and return this instance.

        This intentionally makes imported files usable even after small manual
        edits, while ensuring every downstream component receives valid pickup
        IDs and a selector map of the configured length.
        """
        self.name = str(self.name or "").strip() or "Untitled Guitar"
        if self.body_style not in catalog.BODY_STYLES:
            self.body_style = "les_paul"
        count = max(1, min(4, len(self.pickups) or 2))
        positions = catalog.pickup_positions(count)
        while len(self.pickups) < count:
            used = {pickup.position for pickup in self.pickups}
            position = next((item for item in positions if item not in used), positions[len(self.pickups)])
            self.pickups.append(PickupConfig(id=position, position=position))
        self.pickups = self.pickups[:count]

        used_ids: set[str] = set()
        for index, pickup in enumerate(self.pickups):
            pickup.position = positions[index]
            pickup.id = str(pickup.id or pickup.position).strip() or pickup.position
            if pickup.id in used_ids:
                pickup.id = pickup.position
            suffix = 2
            while pickup.id in used_ids:
                pickup.id = f"{pickup.position}_{suffix}"
                suffix += 1
            used_ids.add(pickup.id)
            if pickup.kind not in catalog.PICKUP_CATALOG:
                pickup.kind = "humbucker"
            if pickup.dc_resistance is not None:
                try:
                    pickup.dc_resistance = round(float(pickup.dc_resistance), 2)
                except (TypeError, ValueError):
                    pickup.dc_resistance = None
                if pickup.dc_resistance is not None and not 0.1 <= pickup.dc_resistance <= 100:
                    pickup.dc_resistance = None
            if pickup.dc_resistance_split is not None:
                try:
                    pickup.dc_resistance_split = round(float(pickup.dc_resistance_split), 2)
                except (TypeError, ValueError):
                    pickup.dc_resistance_split = None
                if pickup.dc_resistance_split is not None and not 0.1 <= pickup.dc_resistance_split <= 100:
                    pickup.dc_resistance_split = None

        try:
            self.selector_positions = int(self.selector_positions)
        except (TypeError, ValueError):
            self.selector_positions = 0
        self.selector_positions = max(0, min(6, self.selector_positions))
        if self.coil_split not in COIL_SPLIT_MODES:
            self.coil_split = "none"
        self.master_volume = bool(self.master_volume)
        self.individual_volumes = bool(self.individual_volumes)
        self.master_tone = bool(self.master_tone)
        self.individual_tones = bool(self.individual_tones)
        self.varicoil_switch = bool(self.varicoil_switch)
        self.varicoil_knob = bool(self.varicoil_knob)
        self.phase_switch = bool(self.phase_switch)
        self.series_parallel_switch = bool(self.series_parallel_switch)
        if self.varicoil_scope not in VARICOIL_SCOPES:
            self.varicoil_scope = "shared"
        if self.varicoil_zero not in VARICOIL_ZERO_ENDS:
            self.varicoil_zero = "humbucker"
        try:
            steps = int(self.varicoil_steps)
        except (TypeError, ValueError):
            steps = 6
        self.varicoil_steps = max(3, min(11, steps))
        if not isinstance(self.varicoil_targets, list):
            self.varicoil_targets = []
        valid_ids = {pickup.id for pickup in self.pickups}
        targets: list[str] = []
        for pickup_id in self.varicoil_targets:
            pickup_id = str(pickup_id)
            if pickup_id in valid_ids and pickup_id not in targets:
                targets.append(pickup_id)
        self.varicoil_targets = targets
        self.version = 1

        if not isinstance(self.selector_map, list):
            self.selector_map = []
        if not self.selector_positions:
            self.selector_map = []
        elif len(self.selector_map) != self.selector_positions:
            self.selector_map = catalog.generate_selector_map(self.pickups, self.selector_positions)
        else:
            valid_ids = {pickup.id for pickup in self.pickups}
            repaired: list[SelectorPosition] = []
            for index, item in enumerate(self.selector_map):
                if not isinstance(item, SelectorPosition):
                    try:
                        item = SelectorPosition.from_dict(item)  # type: ignore[arg-type]
                    except (ValueError, TypeError):
                        item = SelectorPosition(f"Position {index + 1}", [])
                active = []
                for pickup_id in item.active_pickups:
                    if pickup_id in valid_ids and pickup_id not in active:
                        active.append(pickup_id)
                item.active_pickups = active
                item.label = str(item.label or f"Position {index + 1}").strip() or f"Position {index + 1}"
                repaired.append(item)
            self.selector_map = repaired
        return self

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            "version": 1,
            "name": self.name,
            "body_style": self.body_style,
            "pickups": [pickup.to_dict() for pickup in self.pickups],
            "selector_positions": self.selector_positions,
            "selector_map": [position.to_dict() for position in self.selector_map],
            "master_volume": self.master_volume,
            "individual_volumes": self.individual_volumes,
            "master_tone": self.master_tone,
            "individual_tones": self.individual_tones,
            "coil_split": self.coil_split,
            "varicoil_switch": self.varicoil_switch,
            "varicoil_knob": self.varicoil_knob,
            "varicoil_scope": self.varicoil_scope,
            "varicoil_targets": list(self.varicoil_targets),
            "varicoil_zero": self.varicoil_zero,
            "varicoil_steps": self.varicoil_steps,
            "phase_switch": self.phase_switch,
            "series_parallel_switch": self.series_parallel_switch,
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "GuitarConfig":
        if not isinstance(value, dict):
            raise ValueError("A guitar profile must be a JSON object")
        pickups_value = value.get("pickups", [])
        if not isinstance(pickups_value, list):
            raise ValueError("pickups must be a list")
        selector_value = value.get("selector_map", value.get("positions", []))
        if not isinstance(selector_value, list):
            selector_value = []
        config = cls(
            name=str(value.get("name") or "Imported Guitar"),
            body_style=str(value.get("body_style", "les_paul")),
            pickups=[PickupConfig.from_dict(item) for item in pickups_value if isinstance(item, dict)],
            selector_positions=value.get("selector_positions", value.get("selector", 0)),
            selector_map=[SelectorPosition.from_dict(item) for item in selector_value if isinstance(item, dict)],
            master_volume=bool(value.get("master_volume", False)),
            individual_volumes=bool(value.get("individual_volumes", False)),
            master_tone=bool(value.get("master_tone", False)),
            individual_tones=bool(value.get("individual_tones", False)),
            coil_split=str(value.get("coil_split", "none")),
            varicoil_switch=bool(value.get("varicoil_switch", False)),
            varicoil_knob=bool(value.get("varicoil_knob", False)),
            varicoil_scope=str(value.get("varicoil_scope", "shared")),
            varicoil_targets=value.get("varicoil_targets", []),
            varicoil_zero=str(value.get("varicoil_zero", "humbucker")),
            varicoil_steps=value.get("varicoil_steps", 6),
            phase_switch=bool(value.get("phase_switch", False)),
            series_parallel_switch=bool(value.get("series_parallel_switch", False)),
            notes=str(value.get("notes", "")),
        )
        return config.validate()

    def replace_pickup_count(self, count: int) -> "GuitarConfig":
        """Resize the pickup list while retaining existing position assignments."""
        count = max(1, min(4, int(count)))
        positions = catalog.pickup_positions(count)
        existing = {pickup.position: pickup for pickup in self.pickups}
        new_pickups: list[PickupConfig] = []
        for position in positions:
            item = existing.get(position)
            if item is None:
                item = PickupConfig(id=position, position=position, kind="humbucker")
            new_pickups.append(item)
        self.pickups = new_pickups
        self.selector_map = catalog.generate_selector_map(self.pickups, self.selector_positions)
        return self.validate()

    @classmethod
    def default(cls) -> "GuitarConfig":
        pickups = [
            PickupConfig(id="neck", position="neck", kind="humbucker"),
            PickupConfig(id="bridge", position="bridge", kind="humbucker"),
        ]
        config = cls(
            name="My Guitar",
            pickups=pickups,
            selector_positions=3,
            selector_map=catalog.generate_selector_map(pickups, 3),
            master_volume=False,
            individual_volumes=True,
            master_tone=False,
            individual_tones=True,
            coil_split="none",
        )
        return config.validate()


def default_config() -> GuitarConfig:
    return GuitarConfig.default()
