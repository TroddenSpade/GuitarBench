"""Noise-floor, SNR and configurable mains-hum analysis."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from .spectral_analysis import noise_floor_spectrum

EPS = 1e-12


def _sum_band(freqs: np.ndarray, psd: np.ndarray, lo: float, hi: float) -> tuple[float, int]:
    mask = (freqs >= lo) & (freqs <= hi)
    if not np.any(mask):
        return 0.0, 0
    return float(np.sum(psd[mask])), int(np.sum(mask))


def compute_noise_features(
    mono: np.ndarray,
    sr: int,
    settings: Any,
    seg: dict[str, Any],
) -> dict[str, Any]:
    threshold = float(seg.get("active_threshold_db", settings.active_threshold_db))
    spectrum = noise_floor_spectrum(mono, sr, settings, threshold)
    freqs = np.asarray(spectrum["freqs"], dtype=np.float64)
    psd = np.asarray(spectrum["psd"], dtype=np.float64)
    psd_db = np.asarray(spectrum["psd_db"], dtype=np.float64)
    noise_floor_dbfs = float(10.0 * math.log10(float(np.sum(psd)) + EPS))

    # Active RMS from the frame envelope (avoids counting silent regions).
    env_db = np.asarray(seg.get("env_db", []), dtype=np.float64)
    active = np.asarray(seg.get("active", []), dtype=bool)
    if len(env_db) and np.any(active):
        active_power = float(np.mean(10.0 ** (env_db[active] / 10.0)))
        active_rms_dbfs = 10.0 * math.log10(active_power + EPS)
    else:
        active_rms_dbfs = None
    snr_db = None if active_rms_dbfs is None else float(active_rms_dbfs - noise_floor_dbfs)

    mains = float(settings.mains_frequency)
    hum_count = max(1, min(16, int(getattr(settings, "hum_harmonics_count", 4))))
    hum_dbfs: float | None = None
    hum_harmonics: list[float | None] = []
    hum_prominence: float | None = None
    excluded_hum_bands: list[tuple[float, float]] = []
    if len(freqs) > 4:
        df = float(freqs[1] - freqs[0]) if len(freqs) > 1 else 1.0
        for harmonic in range(1, hum_count + 1):
            target = mains * harmonic
            if target >= sr / 2.0:
                hum_harmonics.append(None)
                continue
            width = max(2.0 if harmonic == 1 else 3.0, 1.5 * df)
            band_power, n_bins = _sum_band(freqs, psd, target - width, target + width)
            excluded_hum_bands.append((target - max(5.0, width), target + max(5.0, width)))
            if n_bins == 0:
                hum_harmonics.append(None)
                continue
            level = float(10.0 * math.log10(band_power + EPS))
            hum_harmonics.append(level)
            if harmonic == 1:
                hum_dbfs = level
                # Local reference: adjacent sidebands, excluding the hum band.
                side_lo_power, side_lo_n = _sum_band(freqs, psd, max(0.0, target - 25.0), max(0.0, target - 5.0))
                side_hi_power, side_hi_n = _sum_band(freqs, psd, target + 5.0, target + 25.0)
                side_power = side_lo_power + side_hi_power
                side_n = side_lo_n + side_hi_n
                if side_n > 0:
                    hum_density = band_power / max(1, n_bins)
                    side_density = side_power / max(1, side_n)
                    hum_prominence = float(10.0 * math.log10((hum_density + EPS) / (side_density + EPS)))

    # Broadband noise: quiet-frame spectrum with narrow mains-hum bands removed
    # so a pure hum component is not counted as broadband noise.
    broadband_power = 0.0
    if len(freqs):
        broadband_mask = np.ones(len(freqs), dtype=bool)
        for lo, hi in excluded_hum_bands:
            broadband_mask &= ~((freqs >= lo) & (freqs <= hi))
        broadband_power = float(np.sum(psd[broadband_mask])) if np.any(broadband_mask) else 0.0
    broadband_noise_dbfs = float(10.0 * math.log10(broadband_power + EPS))
    return {
        "noise_floor_dbfs": noise_floor_dbfs,
        "broadband_noise_dbfs": broadband_noise_dbfs,
        "broadband_noise_note": "Quiet-frame spectrum with narrow bands around configured mains harmonics excluded (5 Hz or wider).",
        "active_rms_dbfs": active_rms_dbfs,
        "snr_db": snr_db,
        "mains_frequency_hz": mains,
        "hum_harmonics_count": hum_count,
        "hum_dbfs": hum_dbfs,
        "hum_harmonics_dbfs": hum_harmonics,
        "hum_prominence_db": hum_prominence,
        "noise_freqs_hz": freqs,
        "noise_psd": psd,
        "noise_psd_db": psd_db,
        "quiet_frame_count": int(spectrum.get("frame_count", 0)),
    }
