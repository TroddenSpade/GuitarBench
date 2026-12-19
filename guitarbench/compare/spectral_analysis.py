"""Spectrum, PSD, band-energy, MFCC, chroma and spectral-feature extraction."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

EPS = 1e-12


def _db_power(value: float) -> float:
    return 10.0 * math.log10(max(float(value), EPS))


def _frame_db(mono: np.ndarray, n_fft: int, hop: int) -> np.ndarray:
    """RMS dBFS at the start index of every STFT frame (prefix-sum fast)."""
    x = np.asarray(mono, dtype=np.float64)
    n = len(x)
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    cs = np.concatenate(([0.0], np.cumsum(x * x)))
    starts = np.arange(0, max(1, n - n_fft + 1), hop, dtype=np.int64)
    ends = np.minimum(starts + n_fft, n)
    lengths = np.maximum(1, ends - starts)
    power = (cs[ends] - cs[starts]) / lengths
    return 10.0 * np.log10(power + EPS)


def _window(n_fft: int) -> np.ndarray:
    return np.hanning(n_fft + 1)[:-1].astype(np.float64)


def _windowed_power(mono: np.ndarray, n_fft: int, starts: np.ndarray, win: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (freqs, one-sided power frames) for the supplied frame starts."""
    x = np.asarray(mono, dtype=np.float64)
    n = len(x)
    if len(starts) == 0:
        freqs = np.fft.rfftfreq(n_fft, d=1.0)
        return freqs, np.zeros((0, len(freqs)), dtype=np.float64)
    frames = np.zeros((len(starts), n_fft), dtype=np.float64)
    for row, start in enumerate(starts):
        start = int(start)
        if start < 0:
            start = 0
        end = min(n, start + n_fft)
        if end > start:
            frames[row, : end - start] = x[start:end]
    win_energy = float(np.sum(win * win))
    spec = np.fft.rfft(frames * win[None, :], axis=1)
    power = (spec.real * spec.real + spec.imag * spec.imag) / max(win_energy, EPS)
    if power.shape[1] > 2:
        power[:, 1:-1] *= 2.0
    # Normalise each frame so summing power over bins equals that frame's mean
    # square.  This makes band powers directly comparable with dBFS.
    exact_ms = np.mean(frames * frames, axis=1)
    raw_sum = np.sum(power, axis=1)
    scale = np.ones_like(raw_sum)
    good = raw_sum > EPS
    scale[good] = exact_ms[good] / raw_sum[good]
    power *= scale[:, None]
    return np.fft.rfftfreq(n_fft, d=1.0), power


def frame_starts_for_analysis(
    mono: np.ndarray,
    sr: int,
    n_fft: int,
    hop: int,
    threshold_db: float,
    max_frames: int,
    mode: str = "active",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Select frame starts plus their levels.

    Returns ``(all_starts, frame_db, selected_starts)``.  Active frames are
    evenly subsampled to at most ``max_frames``.  If no frame is active, the
    loudest frames are used so the analysis still returns something useful and
    the caller can warn.
    """
    x = np.asarray(mono, dtype=np.float64)
    n = len(x)
    if n == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0), np.zeros(0, dtype=np.int64)
    # Pad the signal by n_fft so frames starting near the end are valid.
    padded = np.concatenate((x, np.zeros(n_fft, dtype=np.float64)))
    starts = np.arange(0, n, hop, dtype=np.int64)
    # Level at each frame start using the original prefix method.
    cs = np.concatenate(([0.0], np.cumsum(padded * padded)))
    ends = starts + n_fft
    power = (cs[ends] - cs[starts]) / max(1, n_fft)
    frame_db = 10.0 * np.log10(power + EPS)
    if mode == "quiet":
        quiet = np.where(frame_db < threshold_db)[0]
        if len(quiet) == 0:
            # Fall back to the quietest decile.
            order = np.argsort(frame_db)
            quiet = np.sort(order[: max(1, len(order) // 10)])
        indices = quiet
    else:
        active = np.where(frame_db > threshold_db)[0]
        if len(active) == 0:
            order = np.argsort(frame_db)[::-1]
            active = np.sort(order[: max(1, min(len(order), 12))])
        indices = active
    if len(indices) > max_frames:
        pick = np.linspace(0, len(indices) - 1, max_frames).round().astype(int)
        indices = indices[np.unique(pick)]
    return starts, frame_db, starts[indices]


def mel_filterbank(sr: int, n_fft: int, n_mels: int = 26, f_min: float = 20.0, f_max: float | None = None) -> np.ndarray:
    f_max = f_max if f_max is not None else sr / 2.0
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)

    def hz_to_mel(hz: float) -> float:
        return 2595.0 * math.log10(1.0 + hz / 700.0)

    def mel_to_hz(mel: float) -> float:
        return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)

    mels = np.linspace(hz_to_mel(f_min), hz_to_mel(f_max), n_mels + 2)
    hz_points = np.array([mel_to_hz(m) for m in mels])
    fb = np.zeros((n_mels, len(freqs)), dtype=np.float64)
    for i in range(n_mels):
        left, center, right = hz_points[i], hz_points[i + 1], hz_points[i + 2]
        if right <= left:
            continue
        rising = (freqs - left) / max(center - left, EPS)
        falling = (right - freqs) / max(right - center, EPS)
        fb[i] = np.maximum(0.0, np.minimum(rising, falling))
    return fb


def dct_matrix(n_in: int, n_out: int) -> np.ndarray:
    k = np.arange(n_out)[:, None]
    n = np.arange(n_in)[None, :]
    mat = np.cos(np.pi * k * (2 * n + 1) / (2.0 * n_in)) * math.sqrt(2.0 / n_in)
    mat[0, :] = mat[0, :] / math.sqrt(2.0)
    return mat


def noise_floor_spectrum(
    mono: np.ndarray,
    sr: int,
    settings: Any,
    threshold_db: float,
) -> dict[str, Any]:
    """Average PSD of quiet frames, calibrated in dBFS power.

    A dedicated longer quiet-frame window (~0.5 s, capped at 65536 samples) is
    used so 50/60 Hz hum and its low harmonics are resolved.  The configured
    FFT size remains the setting for the musical spectral features.
    """
    n_fft = int(settings.fft_size)
    wanted = 1 << int(math.ceil(math.log2(max(2, int(sr * 0.5)))))
    n_fft = max(n_fft, min(65536, wanted))
    hop = max(1, n_fft // 2)
    win = _window(n_fft)
    max_frames = max(4, min(60, int(settings.max_analysis_frames)))
    starts, frame_db, selected = frame_starts_for_analysis(
        mono, sr, n_fft, hop, threshold_db, max_frames, mode="quiet"
    )
    freqs, power = _windowed_power(mono, n_fft, selected, win)
    if power.shape[0] == 0:
        psd = np.zeros_like(freqs)
    else:
        psd = np.mean(power, axis=0)
    # The raw power array has frequencies in cycles/sample; convert to Hz.
    freqs_hz = freqs * sr
    psd_db = 10.0 * np.log10(psd + EPS)
    return {
        "freqs": freqs_hz,
        "psd": psd,
        "psd_db": psd_db,
        "frame_count": int(power.shape[0]),
        "frame_levels_db": frame_db,
        "selected_levels_db": frame_db[selected // hop] if len(selected) and len(frame_db) else np.zeros(0),
    }


def compute_spectral_features(mono: np.ndarray, sr: int, settings: Any, seg: dict[str, Any]) -> dict[str, Any]:
    n_fft = int(settings.fft_size)
    # Keep FFT size practical for short recordings; zero-padding is fine.
    hop = max(1, n_fft // 4)
    win = _window(n_fft)
    threshold = float(seg.get("active_threshold_db", settings.active_threshold_db))
    all_starts, all_frame_db, selected_starts = frame_starts_for_analysis(
        mono, sr, n_fft, hop, threshold, settings.max_analysis_frames, mode="active"
    )
    freq_bins, power = _windowed_power(mono, n_fft, selected_starts, win)
    freqs = freq_bins * sr
    nyq = sr / 2.0
    if power.shape[0] == 0:
        psd = np.zeros_like(freqs)
    else:
        psd = np.mean(power, axis=0)
        # Ensure the average spectrum's integral equals the active-frame mean square.
        total = float(np.sum(psd))
        target_ms = float(np.mean(np.mean(power, axis=1)))
        if total > EPS and target_ms > EPS:
            psd *= target_ms / total
    psd_db = 10.0 * np.log10(psd + EPS)
    band_mask = (freqs >= 20.0) & (freqs <= min(20000.0, nyq))
    total_power = float(np.sum(psd[band_mask])) if np.any(band_mask) else float(np.sum(psd))
    if total_power <= EPS:
        total_power = EPS
    f = freqs[band_mask]
    p = psd[band_mask]
    p_sum = float(np.sum(p))
    centroid = float(np.sum(f * p) / p_sum) if p_sum > EPS and len(f) else None
    bandwidth = float(np.sqrt(np.sum(((f - centroid) ** 2) * p) / p_sum)) if centroid is not None and p_sum > EPS else None

    def rolloff(fraction: float) -> float | None:
        if p_sum <= EPS or len(f) == 0:
            return None
        cum = np.cumsum(p)
        idx = int(np.searchsorted(cum, fraction * cum[-1]))
        idx = min(idx, len(f) - 1)
        return float(f[idx])

    # Flatness over the audible analysis band (geometric / arithmetic mean).
    if len(p) and p_sum > EPS:
        flat_ratio = float(np.exp(np.mean(np.log(p + EPS))) / (np.mean(p) + EPS))
    else:
        flat_ratio = None

    # Spectral contrast: peak minus valley (dB) in octave bands.
    contrast_values: list[float] = []
    for lo, hi in ((100, 200), (200, 400), (400, 800), (800, 1600), (1600, 3200), (3200, 6400), (6400, 12800)):
        if hi > nyq:
            continue
        mask = (freqs >= lo) & (freqs < hi)
        vals = psd[mask]
        if len(vals) < 2 or np.max(vals) <= EPS:
            continue
        peak = float(np.max(vals))
        valley = float(np.percentile(vals, 10))
        contrast_values.append(10.0 * math.log10((peak + EPS) / (valley + EPS)))
    contrast = float(np.mean(contrast_values)) if contrast_values else None

    # Flux from the selected power frames (normalised magnitudes).
    flux = None
    if power.shape[0] >= 2:
        mag = np.sqrt(np.maximum(power, 0.0))
        mag_sum = np.sum(mag, axis=1, keepdims=True) + EPS
        norm_mag = mag / mag_sum
        diff = np.diff(norm_mag, axis=0)
        flux = float(np.mean(np.sum(np.maximum(diff, 0.0), axis=1)))

    # Spectral slope (dB/octave) via linear regression on log-frequency.
    slope = None
    fit_mask = (freqs >= 100.0) & (freqs <= min(8000.0, nyq)) & (psd > 0)
    if np.sum(fit_mask) >= 8:
        x = np.log2(freqs[fit_mask])
        y = psd_db[fit_mask]
        slope_db_per_octave = float(np.polyfit(x, y, 1)[0])
        slope = slope_db_per_octave

    # Guitar-specific configurable bands.
    bands: list[dict[str, Any]] = []
    for lo, hi in settings.bands():
        if lo >= nyq:
            bands.append({"lo_hz": float(lo), "hi_hz": float(hi), "power_dbfs": None, "relative_pct": None})
            continue
        hi_eff = min(hi, nyq)
        mask = (freqs >= lo) & (freqs < hi_eff)
        power_band = float(np.sum(psd[mask])) if np.any(mask) else 0.0
        bands.append({
            "lo_hz": float(lo),
            "hi_hz": float(hi),
            "power_dbfs": float(10.0 * math.log10(power_band + EPS)),
            "relative_pct": float(100.0 * power_band / total_power),
        })

    # MFCC and chroma.
    fb = mel_filterbank(sr, n_fft, n_mels=26, f_min=20.0, f_max=min(8000.0, nyq))
    dct = dct_matrix(26, 13)
    mfcc_mean = np.zeros(13, dtype=np.float64)
    mfcc_std = np.zeros(13, dtype=np.float64)
    mfcc_frames = np.zeros((0, 13), dtype=np.float64)
    if power.shape[0] > 0:
        mel_energy = power @ fb.T
        log_mel = np.log(np.maximum(mel_energy, EPS))
        mfcc_frames = log_mel @ dct.T
        mfcc_mean = np.mean(mfcc_frames, axis=0)
        mfcc_std = np.std(mfcc_frames, axis=0)

    chroma = np.zeros(12, dtype=np.float64)
    chroma_mask = (freqs >= 80.0) & (freqs <= min(5000.0, nyq)) & (psd > 0)
    if np.any(chroma_mask):
        cf = freqs[chroma_mask]
        cp = psd[chroma_mask]
        midi = 69.0 + 12.0 * np.log2(cf / 440.0)
        pc = np.mod(np.round(midi).astype(int), 12)
        for k in range(12):
            chroma[k] = float(np.sum(cp[pc == k]))
        csum = float(np.sum(chroma))
        if csum > EPS:
            chroma /= csum

    # Per-frame band energies (shape features for DTW): subtract row mean to
    # reduce sensitivity to overall level.
    frame_band_db = np.zeros((0, len(bands)), dtype=np.float64)
    if power.shape[0] > 0:
        fb_rows = []
        for band in bands:
            lo, hi = band["lo_hz"], band["hi_hz"]
            if lo >= nyq:
                fb_rows.append(np.zeros(power.shape[0]))
                continue
            mask = (freqs >= lo) & (freqs < min(hi, nyq))
            fb_rows.append(np.sum(power[:, mask], axis=1) if np.any(mask) else np.zeros(power.shape[0]))
        fb_arr = np.vstack(fb_rows).T
        frame_band_db = 10.0 * np.log10(fb_arr + EPS)
        frame_band_db -= np.mean(frame_band_db, axis=1, keepdims=True)

    # Coarse centroid over time (using selected frames; sorted by time).
    selected_times = selected_starts / float(sr)
    centroid_over_time: list[float] = []
    if power.shape[0]:
        for row in power:
            row_m = float(np.sum(row[band_mask]))
            if row_m > EPS and np.any(band_mask):
                centroid_over_time.append(float(np.sum(freqs[band_mask] * row[band_mask]) / row_m))
            else:
                centroid_over_time.append(None)

    return {
        "freqs_hz": freqs,
        "psd": psd,
        "psd_db": psd_db,
        "centroid_hz": centroid,
        "bandwidth_hz": bandwidth,
        "rolloff85_hz": rolloff(0.85),
        "rolloff95_hz": rolloff(0.95),
        "flatness": flat_ratio,
        "contrast_db": contrast,
        "flux": flux,
        "slope_db_per_octave": slope,
        "bands": bands,
        "mfcc_mean": mfcc_mean,
        "mfcc_std": mfcc_std,
        "chroma": chroma,
        "frame_band_db": frame_band_db,
        "selected_frame_times_s": selected_times,
        "selected_frame_levels_db": all_frame_db[selected_starts // hop] if len(selected_starts) else np.zeros(0),
        "frame_selection": {
            "all_frames": int(len(all_starts)),
            "selected_frames": int(len(selected_starts)),
            "n_fft": int(n_fft),
            "hop": int(hop),
            "window": "Hann",
        },
        "centroid_over_time_hz": centroid_over_time,
    }
