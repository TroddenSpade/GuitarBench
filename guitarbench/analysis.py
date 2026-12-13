"""Signal analysis primitives shared by real and simulated audio inputs.

The functions in this module deliberately depend only on NumPy so that the demo
backend and the hardware backend produce comparable measurements.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np


DBFS_FLOOR = -120.0
_BAND_EDGES_HZ = np.geomspace(60.0, 12_000.0, 11)


@dataclass(frozen=True, slots=True)
class SignalMetrics:
    """Summary measurements for one capture.

    Levels are relative to full scale (1.0), ratios are in the range 0..1,
    and ``band_levels`` contains ten low-to-high logarithmically spaced bands.
    """

    duration: float
    sample_rate: int
    rms: float
    peak: float
    dbfs: float
    noise_floor_dbfs: float
    snr_db: float
    spectral_centroid_hz: float
    high_band_ratio: float
    low_band_ratio: float
    hum_dbfs: float
    fundamental_hz: float
    clipped: bool
    band_levels: tuple[float, ...]


@dataclass(slots=True)
class AudioCapture:
    """An analyzed mono recording and the action which requested it."""

    samples: np.ndarray
    sample_rate: int
    action: dict[str, Any]
    metrics: SignalMetrics
    timestamp: float
    input_id: str = ""
    input_name: str = ""
    input_is_demo: bool = False


def _floor_dbfs(amplitude: float) -> float:
    if not math.isfinite(amplitude) or amplitude <= 0.0:
        return DBFS_FLOOR
    return max(DBFS_FLOOR, 20.0 * math.log10(amplitude))


def _power_dbfs(power: float) -> float:
    if not math.isfinite(power) or power <= 0.0:
        return DBFS_FLOOR
    return max(DBFS_FLOOR, 10.0 * math.log10(power))


def _validated_sample_rate(sample_rate: float | int) -> int:
    try:
        value = float(sample_rate)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("sample_rate must be a positive finite number") from exc
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError("sample_rate must be a positive finite number")
    rounded = int(round(value))
    if abs(value - rounded) > 1e-6:
        raise ValueError("sample_rate must resolve to an integer number of hertz")
    return rounded


def _silent_metrics(sample_rate: int, duration: float = 0.0) -> SignalMetrics:
    return SignalMetrics(
        duration=float(duration),
        sample_rate=sample_rate,
        rms=0.0,
        peak=0.0,
        dbfs=DBFS_FLOOR,
        noise_floor_dbfs=DBFS_FLOOR,
        snr_db=0.0,
        spectral_centroid_hz=0.0,
        high_band_ratio=0.0,
        low_band_ratio=0.0,
        hum_dbfs=DBFS_FLOOR,
        fundamental_hz=0.0,
        clipped=False,
        band_levels=(DBFS_FLOOR,) * (len(_BAND_EDGES_HZ) - 1),
    )


def _prepare_samples(samples: np.ndarray | Any) -> tuple[np.ndarray, np.ndarray, int]:
    """Return mono samples, sanitized original samples, and the frame count."""

    try:
        data = np.asarray(samples, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("samples must be a numeric NumPy-compatible array") from exc

    if data.ndim == 0:
        data = data.reshape(1)
    if data.ndim > 2:
        raise ValueError("samples must be a mono or two-dimensional multichannel array")
    if data.size == 0:
        return np.empty(0, dtype=np.float64), data, 0

    data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)
    if data.ndim == 1:
        return data, data, int(data.shape[0])

    # Audio libraries normally use (frames, channels). Also accept the common
    # channels-first representation when its intent is unambiguous.
    if data.shape[0] <= 8 and data.shape[1] > 8 * max(1, data.shape[0]):
        data = data.T
    if data.shape[1] == 0:
        return np.empty(0, dtype=np.float64), data, 0

    mono = np.mean(data, axis=1, dtype=np.float64)
    mono = np.nan_to_num(mono, nan=0.0, posinf=0.0, neginf=0.0)
    return mono, data, int(data.shape[0])


def _frame_starts(frame_count: int, frame_length: int, hop: int) -> list[int]:
    if frame_count <= frame_length:
        return [0]
    starts = list(range(0, frame_count - frame_length + 1, hop))
    final_start = frame_count - frame_length
    if starts[-1] != final_start:
        starts.append(final_start)
    return starts


def _average_power_spectrum(
    mono: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Compute an averaged, window-corrected one-sided power spectrum."""

    frame_count = int(mono.size)
    frame_length = min(4096, frame_count)
    hop = max(1, frame_length // 2)
    starts = _frame_starts(frame_count, frame_length, hop)

    window = np.hanning(frame_length)
    if not np.any(window > 0.0):
        window = np.ones(frame_length, dtype=np.float64)
    normalization = float(frame_length * np.sum(window * window))
    bin_count = frame_length // 2 + 1
    average_power = np.zeros(bin_count, dtype=np.float64)
    frame_levels = np.empty(len(starts), dtype=np.float64)

    for index, start in enumerate(starts):
        frame = mono[start : start + frame_length]
        frame_levels[index] = float(np.sqrt(np.mean(frame * frame)))
        transformed = np.fft.rfft(frame * window)
        power = (transformed.real * transformed.real + transformed.imag * transformed.imag)
        power /= normalization
        if power.size > 2:
            power[1:-1] *= 2.0
        elif power.size == 2:
            power[1] *= 2.0
        average_power += power

    average_power /= len(starts)
    return average_power, window, frame_levels, frame_length


def _estimate_fundamental(
    frequencies: np.ndarray,
    power: np.ndarray,
    sample_rate: int,
) -> float:
    del sample_rate  # Frequencies already carry the sample-rate calibration.
    candidates = np.flatnonzero((frequencies >= 70.0) & (frequencies <= 1400.0))
    if candidates.size == 0:
        return 0.0

    candidate_power = power[candidates]
    peak_index = int(candidates[int(np.argmax(candidate_power))])
    peak_power = float(power[peak_index])
    if peak_power <= 0.0:
        return 0.0

    # A flat/noisy spectrum has no meaningful pitch. This avoids reporting a
    # random frequency for silence or broadband noise while retaining chords.
    if peak_power < 2.0 * float(np.mean(candidate_power)):
        return 0.0

    resolution = float(frequencies[1] - frequencies[0]) if frequencies.size > 1 else 0.0
    if peak_index <= 0 or peak_index >= power.size - 1 or resolution <= 0.0:
        return float(frequencies[peak_index])

    # Parabolic interpolation of log power reduces FFT bin quantization without
    # requiring SciPy or a much larger transform.
    left, center, right = (
        math.log(max(float(power[peak_index + offset]), np.finfo(float).tiny))
        for offset in (-1, 0, 1)
    )
    denominator = left - 2.0 * center + right
    if abs(denominator) <= np.finfo(float).eps:
        return float(frequencies[peak_index])
    offset = 0.5 * (left - right) / denominator
    offset = float(np.clip(offset, -0.5, 0.5))
    estimate = float(frequencies[peak_index]) + offset * resolution
    return estimate if 70.0 <= estimate <= 1400.0 else float(frequencies[peak_index])


def _band_levels(frequencies: np.ndarray, power: np.ndarray) -> tuple[float, ...]:
    levels = np.zeros(len(_BAND_EDGES_HZ) - 1, dtype=np.float64)
    for index, (lower, upper) in enumerate(zip(_BAND_EDGES_HZ[:-1], _BAND_EDGES_HZ[1:])):
        # Include the upper edge in the final band only.
        in_band = (frequencies >= lower) & (
            (frequencies <= upper) if index == levels.size - 1 else (frequencies < upper)
        )
        levels[index] = float(np.sum(power[in_band]))

    # Gentle adjacent-band smoothing reduces sensitivity to FFT bin spacing.
    smoothed = levels.copy()
    if levels.size > 1:
        smoothed[0] = 0.75 * levels[0] + 0.25 * levels[1]
        smoothed[-1] = 0.75 * levels[-1] + 0.25 * levels[-2]
    if levels.size > 2:
        smoothed[1:-1] = 0.25 * levels[:-2] + 0.5 * levels[1:-1] + 0.25 * levels[2:]
    return tuple(_power_dbfs(float(value)) for value in smoothed)


def analyze_samples(samples: np.ndarray | Any, sample_rate: float | int) -> SignalMetrics:
    """Analyze a mono or multichannel recording using NumPy only.

    Non-finite input values are treated as digital silence. Two-dimensional
    arrays normally have shape ``(frames, channels)`` and are downmixed by
    averaging channels; obvious ``(channels, frames)`` arrays are also accepted.
    All returned metrics are finite for empty and silent inputs.
    """

    rate = _validated_sample_rate(sample_rate)
    mono, original, frame_count = _prepare_samples(samples)
    duration = frame_count / rate
    if frame_count == 0 or mono.size == 0:
        return _silent_metrics(rate, duration)

    peak = float(np.max(np.abs(original))) if original.size else 0.0
    if not math.isfinite(peak):
        peak = 0.0
    clipped = bool(np.any(np.abs(original) >= 0.999)) if original.size else False
    rms = float(np.sqrt(np.mean(mono * mono)))
    if not math.isfinite(rms):
        rms = 0.0
    dbfs = _floor_dbfs(rms)

    if not np.any(mono):
        silent = _silent_metrics(rate, duration)
        return SignalMetrics(
            duration=silent.duration,
            sample_rate=rate,
            rms=0.0,
            peak=peak,
            dbfs=DBFS_FLOOR,
            noise_floor_dbfs=DBFS_FLOOR,
            snr_db=0.0,
            spectral_centroid_hz=0.0,
            high_band_ratio=0.0,
            low_band_ratio=0.0,
            hum_dbfs=DBFS_FLOOR,
            fundamental_hz=0.0,
            clipped=clipped,
            band_levels=silent.band_levels,
        )

    power, _window, frame_levels, frame_length = _average_power_spectrum(mono)
    frequencies = np.fft.rfftfreq(frame_length, d=1.0 / rate)
    total_power = float(np.sum(power))

    quiet_rms = float(np.percentile(frame_levels, 20.0))
    active_rms = float(np.percentile(frame_levels, 90.0))
    noise_floor_dbfs = _floor_dbfs(quiet_rms)
    active_dbfs = _floor_dbfs(active_rms)
    snr_db = min(120.0, max(0.0, active_dbfs - noise_floor_dbfs))

    if total_power > 0.0 and math.isfinite(total_power):
        centroid = float(np.sum(frequencies * power) / total_power)
        high_band_ratio = float(np.sum(power[frequencies > 2000.0]) / total_power)
        low_band_ratio = float(np.sum(power[frequencies < 250.0]) / total_power)
    else:
        centroid = 0.0
        high_band_ratio = 0.0
        low_band_ratio = 0.0

    resolution = rate / frame_length
    hum_width = max(2.5, 0.75 * resolution)
    hum_mask = (np.abs(frequencies - 50.0) <= hum_width) | (
        np.abs(frequencies - 60.0) <= hum_width
    )
    hum_dbfs = _power_dbfs(float(np.sum(power[hum_mask])))
    fundamental = _estimate_fundamental(frequencies, power, rate)
    band_levels = _band_levels(frequencies, power)

    # Guard the public contract against pathological numeric inputs. Normal
    # audio never takes these branches, but metrics should remain serializable.
    centroid = centroid if math.isfinite(centroid) else 0.0
    high_band_ratio = float(np.clip(high_band_ratio, 0.0, 1.0))
    low_band_ratio = float(np.clip(low_band_ratio, 0.0, 1.0))
    fundamental = fundamental if math.isfinite(fundamental) else 0.0

    return SignalMetrics(
        duration=float(duration),
        sample_rate=rate,
        rms=rms,
        peak=peak,
        dbfs=dbfs,
        noise_floor_dbfs=noise_floor_dbfs,
        snr_db=snr_db,
        spectral_centroid_hz=centroid,
        high_band_ratio=high_band_ratio,
        low_band_ratio=low_band_ratio,
        hum_dbfs=hum_dbfs,
        fundamental_hz=fundamental,
        clipped=clipped,
        band_levels=band_levels,
    )


__all__ = ["AudioCapture", "SignalMetrics", "analyze_samples"]
