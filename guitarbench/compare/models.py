"""Data models and configurable analysis parameters."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import platform
import sys
from typing import Any

ANALYSIS_VERSION = "1.0.0"
MIN_RECORDINGS = 2
MAX_RECORDINGS = 10

DEFAULT_BANDS = (
    (20.0, 60.0),
    (60.0, 150.0),
    (150.0, 400.0),
    (400.0, 1000.0),
    (1000.0, 3000.0),
    (3000.0, 6000.0),
    (6000.0, 12000.0),
    (12000.0, 20000.0),
)


@dataclass
class PreprocessSettings:
    """All parameters that can affect the analysis result.

    They are recorded verbatim in reports so a result can be reproduced.
    """

    target_sample_rate: int = 48000
    mains_frequency: float = 50.0
    active_threshold_db: float = -55.0
    silence_floor_db: float = -70.0
    trim_start_s: float = 0.0
    trim_end_s: float | None = None
    fft_size: int = 4096
    frame_ms: float = 20.0
    hop_ms: float = 10.0
    max_analysis_frames: int = 240
    onset_rise_db: float = 6.0
    onset_min_gap_s: float = 0.08
    f0_min_hz: float = 60.0
    f0_max_hz: float = 1200.0
    harmonic_count: int = 10
    hum_harmonics_count: int = 4
    alignment_max_seconds: float = 30.0
    alignment_min_correlation: float = 0.20
    dtw_max_frames: int = 120
    band_edges_hz: list[float] = field(default_factory=lambda: [20, 60, 150, 400, 1000, 3000, 6000, 12000, 20000])
    highpass_hz: float = 0.0
    lowpass_hz: float = 0.0

    def bands(self) -> list[tuple[float, float]]:
        edges = sorted(float(v) for v in self.band_edges_hz if float(v) > 0)
        return [(edges[i], edges[i + 1]) for i in range(len(edges) - 1)]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict[str, Any] | None) -> "PreprocessSettings":
        obj = cls()
        if not isinstance(value, dict):
            return obj
        for name in (
            "target_sample_rate", "mains_frequency", "active_threshold_db", "silence_floor_db",
            "frame_ms", "hop_ms", "onset_rise_db", "onset_min_gap_s", "f0_min_hz", "f0_max_hz",
            "alignment_max_seconds", "alignment_min_correlation", "highpass_hz", "lowpass_hz",
        ):
            if name in value:
                try:
                    setattr(obj, name, float(value[name]) if name in {
                        "mains_frequency", "active_threshold_db", "silence_floor_db",
                        "frame_ms", "hop_ms", "onset_rise_db", "onset_min_gap_s", "f0_min_hz", "f0_max_hz",
                        "alignment_max_seconds", "alignment_min_correlation", "highpass_hz", "lowpass_hz",
                    } else int(value[name]))
                except (TypeError, ValueError):
                    pass
        if "target_sample_rate" in value:
            try:
                obj.target_sample_rate = int(value["target_sample_rate"])
            except (TypeError, ValueError):
                pass
        if "fft_size" in value:
            try:
                obj.fft_size = int(value["fft_size"])
            except (TypeError, ValueError):
                pass
        if "max_analysis_frames" in value:
            try:
                obj.max_analysis_frames = int(value["max_analysis_frames"])
            except (TypeError, ValueError):
                pass
        for name in ("harmonic_count", "hum_harmonics_count", "dtw_max_frames"):
            if name in value:
                try:
                    setattr(obj, name, int(value[name]))
                except (TypeError, ValueError):
                    pass
        if "trim_start_s" in value:
            try:
                obj.trim_start_s = float(value["trim_start_s"])
            except (TypeError, ValueError):
                pass
        if value.get("trim_end_s") is not None:
            try:
                obj.trim_end_s = float(value["trim_end_s"])
            except (TypeError, ValueError):
                obj.trim_end_s = None
        if isinstance(value.get("band_edges_hz"), (list, tuple)):
            edges = []
            for item in value["band_edges_hz"]:
                try:
                    edges.append(float(item))
                except (TypeError, ValueError):
                    pass
            if len(edges) >= 2:
                obj.band_edges_hz = edges
        obj.target_sample_rate = max(8000, min(192000, int(obj.target_sample_rate)))
        obj.fft_size = max(512, min(32768, int(obj.fft_size)))
        obj.max_analysis_frames = max(16, min(2000, int(obj.max_analysis_frames)))
        obj.onset_rise_db = max(0.5, min(60.0, float(obj.onset_rise_db)))
        obj.onset_min_gap_s = max(0.0, min(2.0, float(obj.onset_min_gap_s)))
        obj.f0_min_hz = max(20.0, float(obj.f0_min_hz))
        obj.f0_max_hz = max(obj.f0_min_hz + 10.0, float(obj.f0_max_hz))
        obj.harmonic_count = max(2, min(32, int(obj.harmonic_count)))
        obj.hum_harmonics_count = max(1, min(16, int(obj.hum_harmonics_count)))
        obj.dtw_max_frames = max(16, min(600, int(obj.dtw_max_frames)))
        if obj.mains_frequency not in (50.0, 60.0):
            obj.mains_frequency = 50.0 if obj.mains_frequency < 55.0 else 60.0
        return obj


@dataclass
class RecordingMeta:
    id: str
    name: str
    source_path: str
    stored_path: str = ""
    description: str = ""
    conditions: str = ""
    original_format: str = ""
    sample_rate: int = 0
    channels: int = 0
    frames: int = 0
    duration_s: float = 0.0
    subtype: str = ""
    file_size: int = 0
    sha256: str = ""
    trim_start_s: float = 0.0
    trim_end_s: float | None = None
    is_reference: bool = False
    color: str = "#d9a64d"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "RecordingMeta":
        data = {name: value.get(name, getattr(cls, name, "")) for name in cls.__dataclass_fields__}
        data["id"] = str(data.get("id") or "")
        data["name"] = str(data.get("name") or "Untitled")
        data["source_path"] = str(data.get("source_path") or "")
        data["stored_path"] = str(data.get("stored_path") or "")
        data["description"] = str(data.get("description") or "")
        data["conditions"] = str(data.get("conditions") or "")
        data["original_format"] = str(data.get("original_format") or "")
        data["subtype"] = str(data.get("subtype") or "")
        data["sha256"] = str(data.get("sha256") or "")
        for name in ("sample_rate", "channels", "frames", "file_size"):
            try:
                data[name] = int(value.get(name, 0) or 0)
            except (TypeError, ValueError):
                data[name] = 0
        for name in ("duration_s", "trim_start_s"):
            try:
                data[name] = float(value.get(name, 0.0) or 0.0)
            except (TypeError, ValueError):
                data[name] = 0.0
        data["trim_end_s"] = None
        if value.get("trim_end_s") is not None:
            try:
                data["trim_end_s"] = float(value["trim_end_s"])
            except (TypeError, ValueError):
                data["trim_end_s"] = None
        data["is_reference"] = bool(value.get("is_reference", False))
        obj = cls(**data)
        obj.color = str(value.get("color") or "#d9a64d")
        return obj


@dataclass
class ProjectState:
    """Serializable project description (recordings, settings, listening results)."""

    name: str = "Untitled audio comparison"
    recordings: list[RecordingMeta] = field(default_factory=list)
    settings: PreprocessSettings = field(default_factory=PreprocessSettings)
    listening_results: list[dict[str, Any]] = field(default_factory=list)
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "analysis_version": ANALYSIS_VERSION,
            "name": self.name,
            "recordings": [r.to_dict() for r in self.recordings],
            "settings": self.settings.to_dict(),
            "listening_results": self.listening_results,
            "notes": self.notes,
            "python": sys.version.split()[0],
            "platform": platform.platform(),
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "ProjectState":
        obj = cls()
        if not isinstance(value, dict):
            return obj
        obj.name = str(value.get("name") or obj.name)
        obj.notes = str(value.get("notes") or "")
        obj.settings = PreprocessSettings.from_dict(value.get("settings"))
        records = value.get("recordings") or []
        if isinstance(records, list):
            for record in records:
                if isinstance(record, dict):
                    obj.recordings.append(RecordingMeta.from_dict(record))
        results = value.get("listening_results") or []
        if isinstance(results, list):
            obj.listening_results = [r for r in results if isinstance(r, dict)]
        return obj

    def reference(self) -> RecordingMeta | None:
        for record in self.recordings:
            if record.is_reference:
                return record
        return self.recordings[0] if self.recordings else None

    def set_reference(self, recording_id: str) -> None:
        found = False
        for record in self.recordings:
            record.is_reference = record.id == recording_id
            found = found or record.is_reference
        if not found and self.recordings:
            self.recordings[0].is_reference = True


class ProjectStore:
    """Save/load a comparison project next to other GuitarBench data."""

    def __init__(self, directory: Path | None = None):
        if directory is None:
            from ..storage import data_directory

            directory = data_directory() / "compare_projects"
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)

    def path(self, name: str) -> Path:
        safe = "".join(ch if ch.isalnum() or ch in "-_ ." else "_" for ch in name).strip() or "project"
        return self.directory / f"{safe}.json"

    def save(self, state: ProjectState) -> Path:
        path = self.path(state.name)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(state.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        tmp.replace(path)
        return path

    def load(self, path: Path) -> ProjectState:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
        state = ProjectState.from_dict(value)
        # Keep stored paths usable if the project was moved; resolve relative
        # to the project file when necessary.
        base = Path(path).resolve().parent
        for record in state.recordings:
            for attr in ("stored_path", "source_path"):
                candidate = Path(getattr(record, attr)) if getattr(record, attr) else None
                if candidate and not candidate.exists():
                    alt = base / candidate.name
                    if alt.exists():
                        setattr(record, attr, str(alt))
        return state

    def list_projects(self) -> list[Path]:
        return sorted(self.directory.glob("*.json"))
