"""Persistent application settings and guitar profiles.

Only configuration and reports are stored. Audio captures never leave the computer
unless the user explicitly includes them in a future export format.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import tempfile
from typing import Any


APP_DIR_NAME = "GuitarBench"


def data_directory() -> Path:
    override = os.environ.get("GUITARBENCH_DATA_DIR")
    if override:
        return Path(override).expanduser()
    if os.name == "nt":
        base = Path(os.environ.get("APPDATA", Path.home() / "AppData" / "Roaming"))
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support"
    else:
        base = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config"))
    return base / APP_DIR_NAME


def _atomic_json_write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=path.name, suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(value, handle, indent=2, ensure_ascii=False)
            handle.write("\n")
        os.replace(temporary, path)
    except Exception:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise


def _read_json(path: Path, default: Any, *, repair: bool = False) -> Any:
    try:
        with path.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    except FileNotFoundError:
        return default
    except (OSError, ValueError, TypeError) as exc:
        if repair:
            return default
        raise ValueError(
            f"Could not read {path}. The file is damaged or inaccessible; "
            "restore or move it before saving so existing data is not overwritten."
        ) from exc


@dataclass
class AppSettings:
    sample_rate: int = 44100
    capture_duration: float = 5.0
    recent_device: str = "demo:0"
    last_profile: str = ""
    show_capture_hint: bool = True
    capture_takes: int = 1

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "AppSettings":
        settings = cls()
        if not isinstance(value, dict):
            return settings
        rate = value.get("sample_rate", settings.sample_rate)
        if rate in {22050, 44100, 48000, 96000}:
            settings.sample_rate = int(rate)
        try:
            settings.capture_duration = min(10.0, max(0.6, float(value.get("capture_duration", settings.capture_duration))))
        except (TypeError, ValueError):
            pass
        settings.recent_device = str(value.get("recent_device", settings.recent_device))
        settings.last_profile = str(value.get("last_profile", settings.last_profile))
        settings.show_capture_hint = bool(value.get("show_capture_hint", settings.show_capture_hint))
        try:
            settings.capture_takes = max(1, min(5, int(value.get("capture_takes", settings.capture_takes))))
        except (TypeError, ValueError):
            settings.capture_takes = 1
        return settings


class SettingsStore:
    def __init__(self, directory: Path | None = None):
        self.directory = directory or data_directory()
        self.path = self.directory / "settings.json"

    def load(self) -> AppSettings:
        return AppSettings.from_dict(_read_json(self.path, {}, repair=True))

    def save(self, settings: AppSettings) -> None:
        _atomic_json_write(self.path, asdict(settings))


class ProfileStore:
    def __init__(self, directory: Path | None = None):
        self.directory = directory or data_directory()
        self.path = self.directory / "profiles.json"

    def _records(self) -> list[dict[str, Any]]:
        value = _read_json(self.path, {"profiles": []})
        records = value.get("profiles", []) if isinstance(value, dict) else []
        return [record for record in records if isinstance(record, dict)]

    def list_profiles(self):
        from .models import GuitarConfig

        profiles = []
        for record in self._records():
            try:
                profiles.append(GuitarConfig.from_dict(record))
            except (TypeError, ValueError, KeyError):
                # One damaged record should not make the other profiles unavailable.
                continue
        return sorted(profiles, key=lambda profile: profile.name.casefold())

    def names(self) -> list[str]:
        return [profile.name for profile in self.list_profiles()]

    def get(self, name: str) :
        from .models import GuitarConfig

        for record in self._records():
            if str(record.get("name", "")).casefold() == name.casefold():
                return GuitarConfig.from_dict(record)
        raise KeyError(name)

    def save(self, config) -> None:
        config.validate()
        records = self._records()
        record = config.to_dict()
        for index, existing in enumerate(records):
            if str(existing.get("name", "")).casefold() == config.name.casefold():
                records[index] = record
                break
        else:
            records.append(record)
        _atomic_json_write(self.path, {"version": 1, "profiles": records})

    def delete(self, name: str) -> bool:
        records = self._records()
        kept = [record for record in records if str(record.get("name", "")).casefold() != name.casefold()]
        if len(kept) == len(records):
            return False
        _atomic_json_write(self.path, {"version": 1, "profiles": kept})
        return True

    @staticmethod
    def import_file(path: str | os.PathLike[str]):
        from .models import GuitarConfig

        value = _read_json(Path(path), None)
        if not isinstance(value, dict):
            raise ValueError("This file does not contain a GuitarBench profile.")
        # Accept both a direct profile and a report containing its source profile.
        value = value.get("guitar", value.get("profile", value))
        return GuitarConfig.from_dict(value)

    @staticmethod
    def export_file(path: str | os.PathLike[str], config) -> None:
        config.validate()
        _atomic_json_write(Path(path), config.to_dict())


class BaselineStore:
    """One saved measurement set per guitar profile.

    A baseline is a static "known good" snapshot: after a successful bench run
    the user can store it, then compare a later run against it to see whether a
    repair or rewiring changed the instrument.  Audio samples are not stored;
    only the already-derived metrics in each result.
    """

    def __init__(self, directory: Path | None = None):
        self.directory = directory or data_directory()
        self.path = self.directory / "baselines.json"

    def _records(self) -> dict[str, dict[str, Any]]:
        value = _read_json(self.path, {"version": 1, "baselines": {}}, repair=True)
        records = value.get("baselines", {}) if isinstance(value, dict) else {}
        return records if isinstance(records, dict) else {}

    def get(self, profile_name: str) -> dict[str, Any] | None:
        for name, record in self._records().items():
            if str(name).casefold() == profile_name.casefold() and isinstance(record, dict):
                return record
        return None

    def save(self, profile_name: str, results) -> dict[str, Any]:
        profile_name = str(profile_name or "").strip()
        if not profile_name:
            raise ValueError("Save the guitar profile before storing a baseline.")
        record = {
            "profile": profile_name,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "results": [result.to_dict() for result in results],
        }
        records = self._records()
        records[profile_name] = record
        _atomic_json_write(self.path, {"version": 1, "baselines": records})
        return record

    def delete(self, profile_name: str) -> bool:
        records = self._records()
        kept = {
            name: record
            for name, record in records.items()
            if str(name).casefold() != profile_name.casefold()
        }
        if len(kept) == len(records):
            return False
        _atomic_json_write(self.path, {"version": 1, "baselines": kept})
        return True


class ReadoutModelStore:
    """One calibrated live-readout model per guitar profile.

    The model is built from a bench run and is a descriptive aid for the Live
    monitor.  It never changes a pass/fail verdict.
    """

    def __init__(self, directory: Path | None = None):
        self.directory = directory or data_directory()
        self.path = self.directory / "readout.json"

    def _records(self) -> dict[str, dict[str, Any]]:
        value = _read_json(self.path, {"version": 1, "models": {}}, repair=True)
        records = value.get("models", {}) if isinstance(value, dict) else {}
        return records if isinstance(records, dict) else {}

    def get(self, profile_name: str) -> dict[str, Any] | None:
        for name, record in self._records().items():
            if str(name).casefold() == profile_name.casefold() and isinstance(record, dict):
                return record
        return None

    def save(self, profile_name: str, model: Any) -> dict[str, Any]:
        profile_name = str(profile_name or "").strip()
        if not profile_name:
            raise ValueError("Save the guitar profile before storing a readout model.")
        record = model.to_dict() if hasattr(model, "to_dict") else dict(model)
        records = self._records()
        records[profile_name] = record
        _atomic_json_write(self.path, {"version": 1, "models": records})
        return record

    def delete(self, profile_name: str) -> bool:
        records = self._records()
        kept = {
            name: record
            for name, record in records.items()
            if str(name).casefold() != profile_name.casefold()
        }
        if len(kept) == len(records):
            return False
        _atomic_json_write(self.path, {"version": 1, "models": kept})
        return True
