"""Persistent application settings and guitar profiles.

Only configuration and reports are stored. Audio captures never leave the computer
unless the user explicitly includes them in a future export format.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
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
    capture_duration: float = 1.4
    recent_device: str = "demo:0"
    last_profile: str = ""
    show_capture_hint: bool = True

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "AppSettings":
        settings = cls()
        if not isinstance(value, dict):
            return settings
        rate = value.get("sample_rate", settings.sample_rate)
        if rate in {22050, 44100, 48000, 96000}:
            settings.sample_rate = int(rate)
        try:
            settings.capture_duration = min(4.0, max(0.6, float(value.get("capture_duration", settings.capture_duration))))
        except (TypeError, ValueError):
            pass
        settings.recent_device = str(value.get("recent_device", settings.recent_device))
        settings.last_profile = str(value.get("last_profile", settings.last_profile))
        settings.show_capture_hint = bool(value.get("show_capture_hint", settings.show_capture_hint))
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
