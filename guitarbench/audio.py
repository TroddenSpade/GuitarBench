"""Hardware and demo audio backends.

``sounddevice`` is imported lazily so GuitarBench remains runnable in Demo mode
when PortAudio or the Python package is not installed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import math
import threading
import time
from typing import Callable

import numpy as np

from .analysis import AudioCapture, SignalMetrics, analyze_samples


Progress = Callable[[float, float], None]


class CaptureCancelled(RuntimeError):
    """Raised when a user stops or invalidates an in-flight capture."""


@dataclass(frozen=True)
class DeviceInfo:
    id: str
    name: str
    index: int | None
    max_input_channels: int
    default_sample_rate: float
    host_api: str
    is_default: bool = False
    is_demo: bool = False
    details: str = ""

    @property
    def display_name(self) -> str:
        suffix = " - default" if self.is_default and not self.is_demo else ""
        return f"{self.name} - {self.host_api}{suffix}"


class DemoBackend:
    """Deterministic virtual guitar used to exercise the entire validation flow."""

    def __init__(self):
        self.sample_rate = 44100
        self.device = DeviceInfo(
            id="demo:0",
            name="Demo Guitar - Virtual Input",
            index=None,
            max_input_channels=1,
            default_sample_rate=44100,
            host_api="Demo",
            is_demo=True,
            details="Synthetic audio; no hardware access.",
        )

    def connect(self, sample_rate: int = 44100) -> None:
        self.sample_rate = int(sample_rate)

    def disconnect(self) -> None:
        pass

    def _action_seed(self, action: dict) -> int:
        raw = json.dumps(action, sort_keys=True, default=str).encode("utf-8")
        return int.from_bytes(hashlib.sha256(raw).digest()[:4], "big")

    @staticmethod
    def _kind_profile(kind: str) -> tuple[float, float]:
        """Return (relative amplitude, spectral cutoff in Hz)."""
        return {
            "single_coil": (0.16, 6400.0),
            "humbucker": (0.21, 3000.0),
            "p90": (0.19, 3900.0),
            "mini_humbucker": (0.18, 4100.0),
            "filtertron": (0.16, 5200.0),
            "wide_range": (0.21, 3600.0),
            "jazzmaster": (0.18, 4700.0),
            "lipstick": (0.14, 6700.0),
            "gold_foil": (0.16, 5600.0),
            "active_humbucker": (0.27, 3400.0),
            "active_single": (0.23, 5800.0),
            "piezo": (0.24, 9000.0),
        }.get(kind, (0.18, 4000.0))

    def _synth_note(
        self,
        frequency: float,
        seconds: int,
        rate: int,
        cutoff: float,
        amplitude: float,
        rng: np.random.Generator,
    ) -> np.ndarray:
        t = np.arange(seconds, dtype=np.float64) / rate
        result = np.zeros(seconds, dtype=np.float64)
        # A finite harmonic series with a soft roll-off gives the analyzer a
        # stable, guitar-like spectral shape without synthesized clipping.
        for harmonic in range(1, 24):
            freq = frequency * harmonic
            if freq >= rate * 0.44:
                break
            rolloff = math.exp(-freq / max(800.0, cutoff)) / (harmonic ** 0.72)
            if harmonic > 1:
                rolloff *= 0.72
            result += amplitude * rolloff * np.sin(2 * math.pi * freq * t + rng.uniform(0, 2 * math.pi))
        return result

    def _chord(self, rate: int, duration: float, cutoff: float, level: float, rng: np.random.Generator) -> np.ndarray:
        frames = max(1, int(rate * duration))
        result = np.zeros(frames, dtype=np.float64)
        # E2-ish open chord built from transposed notes keeps synthesis compact.
        for ratio in (1.0, 4 / 3, 3 / 2, 2.0, 3.0):
            note = self._synth_note(82.41 * ratio, frames, rate, cutoff, 1.0, rng)
            result += note / (ratio ** 0.28)
        result = result / max(1e-9, np.max(np.abs(result)))

        t = np.arange(frames, dtype=np.float64) / rate
        attack = np.clip(t / 0.012, 0.0, 1.0)
        decay = np.exp(-t * 1.1)
        body = attack * decay
        # Very short pick transient for a realistic attack peak.
        click = np.exp(-t * 130.0) * rng.normal(0.0, 1.0, frames)
        result = result * body + click * 0.025
        rms = float(np.sqrt(np.mean(result * result))) or 1.0
        result *= level / rms
        return np.clip(result, -0.95, 0.95)

    def _active_signal(self, active_kinds: list[str], rate: int, duration: float, rng: np.random.Generator) -> np.ndarray:
        if not active_kinds:
            return self._silence(rate, duration, rng, hum=False)
        signals = []
        for kind in active_kinds:
            amplitude, cutoff = self._kind_profile(kind)
            signals.append(self._chord(rate, duration, cutoff, amplitude, rng))
        if len(signals) == 1:
            return signals[0]
        mixed = np.mean(signals, axis=0)
        peak = float(np.max(np.abs(mixed)))
        if peak > 0.90:
            mixed *= 0.90 / peak
        return mixed

    def _silence(self, rate: int, duration: float, rng: np.random.Generator, hum: bool = True) -> np.ndarray:
        frames = max(1, int(rate * duration))
        t = np.arange(frames) / rate
        signal = rng.normal(0.0, 0.00035, frames)
        if hum:
            signal += 0.00025 * np.sin(2 * math.pi * 50.0 * t)
            signal += 0.00013 * np.sin(2 * math.pi * 100.0 * t)
        return signal

    def synthesize(self, action: dict | None, duration: float) -> np.ndarray:
        action = action or {}
        rate = self.sample_rate
        duration = max(0.2, float(duration))
        rng = np.random.default_rng(self._action_seed(action))
        mode = str(action.get("mode", "strum"))
        setting = str(action.get("setting", "max"))
        kind = str(action.get("pickup_kind") or "humbucker")
        amplitude, cutoff = self._kind_profile(kind)

        if mode == "silence":
            return self._silence(rate, duration, rng)
        if mode == "pickup":
            return self._chord(rate, duration, cutoff, amplitude, rng)
        if mode == "selector":
            kinds = action.get("active_kinds") or [kind]
            if not isinstance(kinds, list):
                kinds = [str(kinds)]
            return self._active_signal(kinds, rate, duration, rng)
        if mode == "volume":
            level = 0.018 if setting == "min" else amplitude
            return self._chord(rate, duration, cutoff, level, rng)
        if mode == "tone":
            tone_cutoff = 830.0 if setting == "min" else max(cutoff, 7000.0)
            return self._chord(rate, duration, tone_cutoff, amplitude * 0.92, rng)
        if mode == "coil_split":
            if setting == "split":
                return self._chord(rate, duration, 6200.0, amplitude * 0.58, rng)
            return self._chord(rate, duration, cutoff * 0.78, amplitude, rng)
        if mode == "varicoil_switch":
            level = amplitude * (0.62 if setting == "on" else 1.0)
            shape = cutoff * (2.5 if setting == "on" else 1.0)
            return self._chord(rate, duration, shape, level, rng)
        if mode == "varicoil_knob":
            level = amplitude * (0.58 if setting == "min" else 1.0)
            shape = cutoff * (2.9 if setting == "min" else 1.0)
            return self._chord(rate, duration, shape, level, rng)
        if mode == "phase":
            signal = self._chord(rate, duration, cutoff, amplitude, rng)
            if setting == "reversed":
                t = np.arange(signal.size) / rate
                signal = signal * (0.45 + 0.55 * np.clip(t / max(0.1, duration), 0, 1))
                signal -= 0.56 * self._chord(rate, duration, cutoff, amplitude, rng)
                peak = float(np.max(np.abs(signal))) or 1.0
                signal *= min(0.82, amplitude) / max(peak, 1e-9)
            return signal
        if mode == "series_parallel":
            if setting == "parallel":
                return self._chord(rate, duration, cutoff * 1.55, amplitude * 0.55, rng)
            return self._chord(rate, duration, cutoff * 0.82, amplitude, rng)
        return self._chord(rate, duration, cutoff, amplitude, rng)

    def record(
        self,
        duration: float,
        action: dict | None = None,
        progress: Progress | None = None,
        cancel: threading.Event | None = None,
    ) -> AudioCapture:
        rate = self.sample_rate
        samples = self.synthesize(action, duration)
        started = time.time()
        # Send a few progress updates so the UI feels consistent with hardware.
        for index in range(1, 8):
            if cancel is not None and cancel.is_set():
                raise CaptureCancelled("Capture cancelled")
            if progress:
                chunk = samples[: max(1, int(samples.size * index / 8))]
                dbfs = 20 * math.log10(max(1e-9, float(np.sqrt(np.mean(chunk * chunk)))))
                progress(index / 8, dbfs)
            time.sleep(min(0.025, duration / 20))
        metrics = analyze_samples(samples, rate)
        return AudioCapture(samples=samples, sample_rate=rate, action=dict(action or {}), metrics=metrics, timestamp=started)


class SoundDeviceBackend:
    """Mono capture through an audio interface using ``sounddevice``."""

    def __init__(self):
        self.device: DeviceInfo | None = None
        self._rate = 44100
        self._lock = threading.Lock()

    @staticmethod
    def _import():
        try:
            import sounddevice as sd
        except Exception as exc:
            raise RuntimeError(
                "Hardware audio is unavailable. Install the 'sounddevice' Python package "
                "and the operating system's PortAudio library, then restart GuitarBench."
            ) from exc
        return sd

    def list_devices(self) -> list[DeviceInfo]:
        sd = self._import()
        raw_devices = sd.query_devices()
        try:
            host_apis = sd.query_hostapis()
        except Exception:
            host_apis = []
        try:
            default_input = sd.default.device[0]
        except (TypeError, IndexError, AttributeError):
            default_input = -1
        devices: list[DeviceInfo] = []
        for index, item in enumerate(raw_devices):
            try:
                channels = int(item["max_input_channels"])
            except (KeyError, TypeError, ValueError):
                continue
            if channels < 1:
                continue
            api_index = int(item.get("hostapi", -1))
            api_name = "Audio"
            if 0 <= api_index < len(host_apis):
                api_name = str(host_apis[api_index].get("name", api_name))
            default_rate = float(item.get("default_samplerate", 44100) or 44100)
            devices.append(
                DeviceInfo(
                    id=f"audio:{index}",
                    name=str(item.get("name", f"Input {index}")).strip(),
                    index=index,
                    max_input_channels=channels,
                    default_sample_rate=default_rate,
                    host_api=api_name,
                    is_default=index == default_input,
                    details=f"{channels} input channel{'s' if channels != 1 else ''} - {default_rate:.0f} Hz",
                )
            )
        return devices

    def connect(self, device: DeviceInfo, requested_rate: int = 44100) -> None:
        sd = self._import()
        if device.index is None:
            raise RuntimeError("The selected audio device has no hardware index")
        candidates = [int(requested_rate), int(round(device.default_sample_rate)), 48000, 44100]
        chosen = None
        for rate in dict.fromkeys(candidates):
            if rate <= 0:
                continue
            try:
                sd.check_input_settings(device=device.index, channels=1, dtype="float32", samplerate=rate)
                chosen = rate
                break
            except Exception:
                continue
        if chosen is None:
            raise RuntimeError(
                f"Could not open '{device.name}' as a mono float32 input. "
                "Choose a different input, check the OS audio permissions, and close exclusive-mode apps."
            )
        self.device = device
        self._rate = chosen

    def disconnect(self) -> None:
        self.device = None

    def record(
        self,
        duration: float,
        action: dict | None = None,
        progress: Progress | None = None,
        cancel: threading.Event | None = None,
    ) -> AudioCapture:
        sd = self._import()
        if self.device is None or self.device.index is None:
            raise RuntimeError("No audio input device is connected")
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("An audio capture is already in progress")
        started = time.time()
        try:
            total = max(1, int(self._rate * max(0.2, float(duration))))
            block = 1024
            chunks: list[np.ndarray] = []
            captured = 0
            with sd.InputStream(
                device=self.device.index,
                channels=1,
                samplerate=self._rate,
                dtype="float32",
                blocksize=block,
                latency="low",
            ) as stream:
                while captured < total:
                    if cancel is not None and cancel.is_set():
                        raise CaptureCancelled("Capture cancelled")
                    frames = min(block, total - captured)
                    data, overflowed = stream.read(frames)
                    if len(data):
                        chunk = np.asarray(data[:, 0], dtype=np.float64)
                        chunks.append(chunk)
                        captured += len(chunk)
                        if progress:
                            rms = float(np.sqrt(np.mean(chunk * chunk))) if chunk.size else 0.0
                            dbfs = 20 * math.log10(max(1e-9, rms))
                            progress(min(1.0, captured / total), dbfs)
                    if overflowed:
                        # Keep the most recent samples; overflow usually means the
                        # UI thread or graphics driver stalled briefly.
                        time.sleep(0.001)
            samples = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float64)
        except CaptureCancelled:
            raise
        except Exception as exc:
            raise RuntimeError(f"Audio capture failed: {exc}") from exc
        finally:
            self._lock.release()
        metrics = analyze_samples(samples, self._rate)
        return AudioCapture(samples=samples, sample_rate=self._rate, action=dict(action or {}), metrics=metrics, timestamp=started)


class AudioManager:
    """Device discovery and a single active recording backend."""

    def __init__(self):
        self.demo = DemoBackend()
        self.hardware = SoundDeviceBackend()
        self.backend: DemoBackend | SoundDeviceBackend = self.demo
        self.connected_device: DeviceInfo | None = None
        self.last_errors: list[str] = []
        self._lock = threading.RLock()
        self._cancel_event = threading.Event()

    def list_devices(self) -> list[DeviceInfo]:
        devices = [self.demo.device]
        errors: list[str] = []
        try:
            devices.extend(self.hardware.list_devices())
        except Exception as exc:
            errors.append(str(exc))
        self.last_errors = errors
        return devices

    def connect(self, device_id: str, sample_rate: int = 44100) -> DeviceInfo:
        with self._lock:
            self.disconnect()
            if device_id == "demo:0":
                self.demo.connect(sample_rate)
                self.backend = self.demo
                self.connected_device = self.demo.device
                return self.demo.device
            device = next((item for item in self.hardware.list_devices() if item.id == device_id), None)
            if device is None:
                raise RuntimeError("That audio input is no longer available. Rescan devices and choose again.")
            self.hardware.connect(device, sample_rate)
            self.backend = self.hardware
            self.connected_device = DeviceInfo(
                id=device.id,
                name=device.name,
                index=device.index,
                max_input_channels=device.max_input_channels,
                default_sample_rate=device.default_sample_rate,
                host_api=device.host_api,
                is_default=device.is_default,
                details=device.details,
            )
            return self.connected_device

    @property
    def active_sample_rate(self) -> int:
        if isinstance(self.backend, SoundDeviceBackend):
            return self.backend._rate
        return self.demo.sample_rate

    def cancel_capture(self) -> None:
        """Request the active backend stream to stop at its next block boundary."""
        self._cancel_event.set()

    def disconnect(self) -> None:
        self.cancel_capture()
        with self._lock:
            if self.backend is self.hardware:
                self.hardware.disconnect()
            self.backend = self.demo
            self.connected_device = None

    def record(self, duration: float, action: dict | None = None, progress: Progress | None = None) -> AudioCapture:
        with self._lock:
            if self.connected_device is None:
                raise RuntimeError("Connect an input device before capturing audio")
            backend = self.backend
            device = self.connected_device
            self._cancel_event.clear()
        capture = backend.record(duration, action, progress, self._cancel_event)
        capture.input_id = device.id
        capture.input_name = device.display_name
        capture.input_is_demo = device.is_demo
        return capture


__all__ = ["AudioCapture", "AudioManager", "CaptureCancelled", "DemoBackend", "DeviceInfo", "SoundDeviceBackend", "SignalMetrics"]
