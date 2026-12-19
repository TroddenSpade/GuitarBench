"""Analysis-copy preprocessing pipeline.

The source file and its managed byte-for-byte copy are never modified.  Every
transform here creates a new in-memory array and records what was done.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any

import numpy as np

from .models import PreprocessSettings, RecordingMeta
from .segmentation import segment_recording

EPS = 1e-12

# ITU-R BS.1770-4 K-weighting biquad coefficients at 48 kHz.
_K_SHELF_B = (1.53512485958697, -2.69169618940638, 1.19839281085285)
_K_SHELF_A = (1.0, -1.69065929318241, 0.73248077421585)
_K_HP_B = (1.0, -2.0, 1.0)
_K_HP_A = (1.0, -1.99004745483398, 0.99007225036621)


@dataclass
class PreparedAudio:
    meta: RecordingMeta
    sample_rate: int
    mono: np.ndarray
    channels: np.ndarray  # (frames, channels) at target sample rate, DC-corrected, original level
    stereo: np.ndarray | None  # (frames, 2) or None for a mono source
    lufs: float
    rms_dbfs: float
    peak_dbfs: float
    segmentation: dict[str, Any]
    info: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    filtered: np.ndarray | None = None

    @property
    def duration_s(self) -> float:
        return len(self.mono) / self.sample_rate if self.sample_rate else 0.0

    def gain_to_lufs(self, target_lufs: float) -> float:
        if not math.isfinite(self.lufs) or self.lufs <= -119.0:
            return 0.0
        return float(target_lufs - self.lufs)

    def level_copy(self, gain_db: float = 0.0) -> np.ndarray:
        if abs(gain_db) < 1e-9:
            return self.channels.copy()
        return self.channels * (10.0 ** (gain_db / 20.0))


def to_2d(samples: np.ndarray) -> np.ndarray:
    arr = np.asarray(samples, dtype=np.float64)
    if arr.ndim == 1:
        return arr[:, None]
    if arr.ndim != 2:
        raise ValueError("Audio samples must be one- or two-dimensional")
    return arr


def resample_audio(samples: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Linear-interpolation resampler for analysis copies.

    This is deterministic, dependency-free and adequate for the comparison
    features.  The original sample rate is retained in metadata and the
    resampling method is disclosed in reports.
    """
    if orig_sr <= 0 or target_sr <= 0:
        raise ValueError("Sample rates must be positive")
    if orig_sr == target_sr:
        return np.asarray(samples, dtype=np.float64).copy()
    arr = to_2d(samples)
    n_in = arr.shape[0]
    if n_in == 0:
        return arr.copy()
    n_out = max(1, int(round(n_in * target_sr / orig_sr)))
    old_pos = np.arange(n_in, dtype=np.float64)
    new_pos = np.linspace(0.0, n_in - 1, n_out, dtype=np.float64)
    out = np.empty((n_out, arr.shape[1]), dtype=np.float64)
    for ch in range(arr.shape[1]):
        out[:, ch] = np.interp(new_pos, old_pos, arr[:, ch])
    return out


def _filter_fft(x: np.ndarray, sr: int, highpass_hz: float, lowpass_hz: float) -> np.ndarray:
    """Zero-phase optional band-limiting used only for the filtered copy."""
    if highpass_hz <= 0 and (lowpass_hz <= 0 or lowpass_hz >= sr / 2):
        return x.copy()
    n = len(x)
    freqs = np.fft.rfftfreq(n, 1.0 / sr)
    response = np.ones_like(freqs)
    transition = 0.15  # octaves
    if highpass_hz > 0:
        lo = highpass_hz * (2.0 ** (-transition / 2.0))
        hi = highpass_hz * (2.0 ** (transition / 2.0))
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.log2(np.maximum(freqs, 1e-9) / max(lo, 1e-9)) / max(math.log2(hi / max(lo, 1e-9)), 1e-9)
        response *= np.clip(ratio, 0.0, 1.0)
        response = np.where(freqs >= hi, 1.0, response)
    if lowpass_hz > 0:
        lo = lowpass_hz * (2.0 ** (-transition / 2.0))
        hi = lowpass_hz * (2.0 ** (transition / 2.0))
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.log2(np.maximum(freqs, 1e-9) / max(lo, 1e-9)) / max(math.log2(hi / max(lo, 1e-9)), 1e-9)
        mask = 1.0 - np.clip(ratio, 0.0, 1.0)
        response *= np.where(freqs <= lo, 1.0, mask)
    return np.fft.irfft(np.fft.rfft(x) * response, n)


def apply_optional_filters(samples: np.ndarray, sr: int, highpass_hz: float, lowpass_hz: float) -> np.ndarray | None:
    if highpass_hz <= 0 and (lowpass_hz <= 0 or lowpass_hz >= sr / 2):
        return None
    arr = to_2d(samples)
    out = np.empty_like(arr)
    for ch in range(arr.shape[1]):
        out[:, ch] = _filter_fft(arr[:, ch], sr, highpass_hz, lowpass_hz)
    return out


def _biquad_response(freqs: np.ndarray, sr: int, b: tuple[float, float, float], a: tuple[float, float, float]) -> np.ndarray:
    z1 = np.exp(-1j * 2.0 * np.pi * freqs / sr)
    z2 = z1 * z1
    return (b[0] + b[1] * z1 + b[2] * z2) / (a[0] + a[1] * z1 + a[2] * z2)


def _k_weight_audio(channels: np.ndarray, sr: int) -> np.ndarray:
    """Apply BS.1770 K-weighting to a (frames, channels) array."""
    arr = to_2d(channels)
    n = arr.shape[0]
    out = np.empty_like(arr)
    pad = int(sr * 0.2)
    n_fft = 1 << int(math.ceil(math.log2(max(2, n + pad))))
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    response = _biquad_response(freqs, sr, _K_SHELF_B, _K_SHELF_A) * _biquad_response(freqs, sr, _K_HP_B, _K_HP_A)
    for ch in range(arr.shape[1]):
        padded = np.zeros(n_fft, dtype=np.float64)
        padded[:n] = arr[:, ch]
        y = np.fft.irfft(np.fft.rfft(padded)[: len(freqs)] * response, n_fft)
        out[:, ch] = y[:n]
    return out


def loudness_lufs(samples: np.ndarray, sample_rate: int) -> float:
    """Integrated loudness (LUFS) with K-weighting and BS.1770 gating.

    The K-weighting coefficients are defined for 48 kHz; other rates are
    temporarily linear-resampled to 48 kHz for this measurement only.
    """
    arr = to_2d(samples)
    if arr.size == 0:
        return -120.0
    if sample_rate != 48000:
        arr = resample_audio(arr, sample_rate, 48000)
        sample_rate = 48000
    weighted = _k_weight_audio(arr, sample_rate)
    power_per_channel = np.mean(weighted * weighted, axis=0)
    total_power = float(np.sum(power_per_channel))
    if total_power <= 1e-15:
        return -120.0

    block = int(0.4 * sample_rate)
    hop = int(0.1 * sample_rate)
    n = len(weighted)
    if n < block:
        integrated = -0.691 + 10.0 * math.log10(max(total_power, EPS))
        return float(integrated)
    starts = np.arange(0, n - block + 1, hop, dtype=np.int64)
    # Prefix sums per channel for block mean squares.
    cs = np.concatenate((np.zeros((1, weighted.shape[1])), np.cumsum(weighted * weighted, axis=0)), axis=0)
    block_power = np.sum((cs[starts + block] - cs[starts]) / float(block), axis=1)
    block_power = np.maximum(block_power, 0.0)
    abs_gate = -70.0
    with np.errstate(divide="ignore"):
        block_loudness = -0.691 + 10.0 * np.log10(block_power + EPS)
    keep = block_loudness > abs_gate
    if not np.any(keep):
        return float(-0.691 + 10.0 * math.log10(max(total_power, EPS)))
    mean_keep = float(np.mean(block_power[keep]))
    relative_gate = -0.691 + 10.0 * math.log10(max(mean_keep, EPS)) - 10.0
    keep2 = keep & (block_loudness > relative_gate)
    if np.any(keep2):
        mean_kept = float(np.mean(block_power[keep2]))
    else:
        mean_kept = mean_keep
    return float(-0.691 + 10.0 * math.log10(max(mean_kept, EPS)))


def _db_from_amplitude(value: float) -> float:
    return 20.0 * math.log10(max(float(value), EPS))


def prepare_audio(
    samples: np.ndarray,
    sample_rate: int,
    meta: RecordingMeta,
    settings: PreprocessSettings,
) -> PreparedAudio:
    """Create original-level and metadata copies, then segment the envelope.

    ``samples`` is the decoded, unmodified float audio.  The returned arrays are
    the analysis copies after trim, DC removal and common-rate resampling.  No
    denoising, EQ, compression, noise gate or AGC is applied to the primary
    analysis copy.
    """
    arr = to_2d(samples)
    orig_frames, orig_channels = arr.shape
    orig_duration = orig_frames / float(sample_rate) if sample_rate else 0.0

    start = meta.trim_start_s if meta.trim_start_s else settings.trim_start_s
    end = meta.trim_end_s if meta.trim_end_s is not None else settings.trim_end_s
    start = max(0.0, min(float(start), orig_duration))
    if end is None:
        end = orig_duration
    end = max(start, min(float(end), orig_duration))
    i0 = int(round(start * sample_rate))
    i1 = int(round(end * sample_rate))
    if i1 <= i0:
        i0 = 0
        i1 = orig_frames
    trimmed = arr[i0:i1, :]
    if len(trimmed) == 0:
        raise ValueError("Trim region is empty")

    # Record clipping on the original-level trimmed data before DC correction.
    clipped_pct = float(100.0 * np.mean(np.abs(trimmed) >= 0.999))

    # Measure DC offset, then remove it only in the analysis copy.
    dc_offset_per_channel = np.mean(trimmed, axis=0)
    analysis = trimmed - dc_offset_per_channel
    resampled = resample_audio(analysis, sample_rate, settings.target_sample_rate)
    sr = int(settings.target_sample_rate)
    peak_abs = float(np.max(np.abs(resampled))) if resampled.size else 0.0
    rms = float(np.sqrt(np.mean(resampled * resampled))) if resampled.size else 0.0
    peak_dbfs = _db_from_amplitude(peak_abs)
    rms_dbfs = _db_from_amplitude(rms)

    channels = resampled
    if channels.shape[1] >= 2:
        stereo = channels[:, :2].copy()
        mono = np.mean(stereo, axis=1)
        mono_note = "stereo average (L+R)/2 for mono-compatible features"
    else:
        stereo = None
        mono = channels[:, 0].copy()
        mono_note = "mono"

    # Integrated loudness uses the original channel layout when stereo.
    lufs_input = stereo if stereo is not None else mono
    lufs = loudness_lufs(lufs_input, sr)

    seg = segment_recording(mono, sr, settings)
    filtered = apply_optional_filters(channels, sr, settings.highpass_hz, settings.lowpass_hz)

    warnings: list[str] = []
    if clipped_pct > 0.001:
        warnings.append(f"Clipping detected in {clipped_pct:.4f}% of samples; distortion features may be affected.")
    if float(np.max(np.abs(dc_offset_per_channel))) > 0.002:
        warnings.append(f"Notable DC offset ({float(np.max(np.abs(dc_offset_per_channel))):.5f} FS) was measured and removed in the analysis copy.")
    if seg.get("almost_silent"):
        warnings.append("No active audio was detected with the current threshold; check level or trim.")
    elif seg.get("silence_pct", 0.0) > 95.0:
        warnings.append(f"Most of the trimmed recording is silent ({seg.get('silence_pct', 0.0):.1f}%).")
    if orig_duration < 0.5:
        warnings.append("Recording is shorter than 0.5 s; loudness and low-frequency metrics have high uncertainty.")
    if sample_rate != settings.target_sample_rate:
        warnings.append(f"Resampled from {sample_rate} Hz to {settings.target_sample_rate} Hz for comparison.")
    if settings.highpass_hz > 0 or (settings.lowpass_hz > 0 and settings.lowpass_hz < sr / 2):
        warnings.append("Optional filtered analysis copy was created; primary metrics use the unfiltered primary copy.")

    info = {
        "source_path": meta.source_path,
        "stored_path": meta.stored_path,
        "original_sample_rate": int(sample_rate),
        "original_channels": int(orig_channels),
        "original_frames": int(orig_frames),
        "original_duration_s": float(orig_duration),
        "trim_start_s": float(start),
        "trim_end_s": float(end),
        "target_sample_rate": int(sr),
        "resampler": "linear interpolation",
        "dc_offset_per_channel": [float(v) for v in dc_offset_per_channel],
        "dc_offset_max": float(np.max(np.abs(dc_offset_per_channel))),
        "clipping_pct": clipped_pct,
        "peak_dbfs": peak_dbfs,
        "rms_dbfs": rms_dbfs,
        "lufs": lufs,
        "mono_method": mono_note,
        "optional_filter": {
            "highpass_hz": float(settings.highpass_hz),
            "lowpass_hz": float(settings.lowpass_hz),
            "created": filtered is not None,
            "used_for_primary_metrics": False,
        },
    }
    return PreparedAudio(
        meta=meta,
        sample_rate=sr,
        mono=mono,
        channels=channels,
        stereo=stereo,
        lufs=lufs,
        rms_dbfs=rms_dbfs,
        peak_dbfs=peak_dbfs,
        segmentation=seg,
        info=info,
        warnings=warnings,
        filtered=filtered,
    )
