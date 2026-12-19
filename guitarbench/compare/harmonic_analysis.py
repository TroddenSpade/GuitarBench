"""Pitch, harmonic-structure and note analysis."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from .spectral_analysis import frame_starts_for_analysis

EPS = 1e-12
_NOTE_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")


def _db(value: float) -> float:
    return 10.0 * math.log10(max(float(value), EPS))


def _autocorr_f0(frame: np.ndarray, sr: int, f_min: float = 60.0, f_max: float = 1200.0) -> tuple[float | None, float | None]:
    x = np.asarray(frame, dtype=np.float64)
    x = x - float(np.mean(x))
    energy = float(np.dot(x, x))
    if energy < 1e-10 or len(x) < 32:
        return None, None
    f_min = float(f_min)
    f_max = max(f_min + 10.0, float(f_max))
    f_max = min(f_max, max(f_min + 10.0, sr * 0.45))
    n = len(x)
    nfft = 1 << int(math.ceil(math.log2(max(2, 2 * n))))
    spec = np.fft.rfft(x, nfft)
    ac = np.fft.irfft(spec * np.conj(spec), nfft)[:n]
    ac0 = float(ac[0])
    if ac0 <= EPS:
        return None, None
    ac = ac / ac0
    lag_min = max(1, int(math.floor(sr / f_max)))
    lag_max = min(n - 2, int(math.ceil(sr / f_min)))
    if lag_max <= lag_min + 1:
        return None, None
    search = ac[lag_min : lag_max + 1]
    rel = int(np.argmax(search))
    lag = lag_min + rel
    peak = float(ac[lag])
    # Parabolic interpolation for sub-sample lag precision.
    if 1 <= lag < n - 1:
        y0, y1, y2 = float(ac[lag - 1]), float(ac[lag]), float(ac[lag + 1])
        denom = y0 - 2.0 * y1 + y2
        if abs(denom) > 1e-12:
            lag = lag + 0.5 * (y0 - y2) / denom
    if peak <= 0.20 or lag <= 0:
        return None, None
    f0 = float(sr / lag)
    if not (f_min <= f0 <= f_max):
        return None, None
    clipped = min(0.999, max(peak, 0.001))
    hnr_db = 10.0 * math.log10(clipped / (1.0 - clipped))
    return f0, float(hnr_db)


def midi_to_note(midi: float) -> str:
    rounded = int(round(midi))
    octave = rounded // 12 - 1
    return f"{_NOTE_NAMES[rounded % 12]}{octave}"


def _estimate_imd(freqs: np.ndarray, psd: np.ndarray, nyquist: float) -> dict[str, Any]:
    """Exploratory two-tone intermodulation estimate from the average spectrum.

    Only meaningful for a steady two-tone test.  For ordinary single notes or
    chords the function reports ``imd_measurable = False`` or labels the value
    exploratory; it never assumes that two spectral peaks are a valid IMD test.
    """
    out: dict[str, Any] = {
        "imd_measurable": False,
        "imd_pct": None,
        "imd_db": None,
        "imd_tones_hz": None,
        "imd_note": "Not measurable: no clear pair of prominent non-harmonic tones.",
    }
    if len(freqs) < 8 or len(psd) != len(freqs):
        out["imd_note"] = "Not measurable: spectrum unavailable."
        return out
    upper = min(6000.0, float(nyquist) * 0.95)
    band = (freqs >= 50.0) & (freqs <= upper) & (psd > 0)
    if int(np.sum(band)) < 5:
        out["imd_note"] = "Not measurable: insufficient spectrum bins in the 50 Hz-6 kHz range."
        return out
    # Local spectral maxima (peak bin larger than both neighbours).
    local = np.zeros(len(psd), dtype=bool)
    local[1:-1] = (psd[1:-1] > psd[:-2]) & (psd[1:-1] >= psd[2:])
    local &= band
    peak_indices = np.where(local)[0]
    if len(peak_indices) < 2:
        out["imd_note"] = "Not measurable: fewer than two distinct spectral peaks."
        return out
    ranked = sorted(peak_indices.tolist(), key=lambda i: float(psd[i]), reverse=True)[:24]
    f1, p1 = float(freqs[ranked[0]]), float(psd[ranked[0]])
    f2 = p2 = None
    for idx in ranked[1:]:
        cand_f, cand_p = float(freqs[idx]), float(psd[idx])
        if abs(cand_f - f1) < 40.0:
            continue
        ratio = max(cand_f, f1) / max(min(cand_f, f1), EPS)
        nearest = round(ratio)
        if nearest >= 2 and abs(ratio - nearest) <= 0.06:
            continue  # harmonic of the other tone, not a valid second tone
        if cand_p < p1 * (10.0 ** (-30.0 / 10.0)):
            continue
        f2, p2 = cand_f, cand_p
        break
    if f2 is None or p2 is None:
        out["imd_note"] = "Not measurable: no two prominent non-harmonic tones within 30 dB of each other."
        return out
    primary_power = p1 + p2
    if primary_power <= EPS:
        return out
    lo_tone, hi_tone = sorted((f1, f2))
    product_targets = [hi_tone - lo_tone, 2.0 * lo_tone - hi_tone, 2.0 * hi_tone - lo_tone, lo_tone + hi_tone]
    seen: list[float] = []
    product_power = 0.0
    measured_products: list[float] = []
    for target in product_targets:
        if target <= 20.0 or target >= nyquist * 0.98:
            continue
        if abs(target - f1) <= max(8.0, 0.01 * target) or abs(target - f2) <= max(8.0, 0.01 * target):
            continue
        if any(abs(target - prev) <= max(8.0, 0.01 * target) for prev in seen):
            continue
        seen.append(target)
        tol = max(8.0, 0.012 * target)
        mask = (freqs >= target - tol) & (freqs <= target + tol)
        if np.any(mask):
            product_power += float(np.sum(psd[mask]))
            measured_products.append(float(target))
    if not measured_products:
        out["imd_note"] = "Not measurable: expected intermodulation products fall outside the measured spectrum."
        return out
    ratio_amp = math.sqrt(product_power / primary_power)
    out.update({
        "imd_measurable": True,
        "imd_pct": float(100.0 * ratio_amp),
        "imd_db": float(20.0 * math.log10(max(ratio_amp, EPS))),
        "imd_tones_hz": [lo_tone, hi_tone],
        "imd_products_hz": measured_products,
        "imd_note": "Exploratory two-tone estimate: sum of 2nd/3rd-order product bins relative to the two primary tones. Only valid for a steady two-tone test, not a chord or single note.",
    })
    return out


def compute_harmonic_features(
    mono: np.ndarray,
    sr: int,
    settings: Any,
    seg: dict[str, Any],
    spectral: dict[str, Any],
) -> dict[str, Any]:
    n_fft = int(settings.fft_size)
    hop = max(1, n_fft // 2)
    threshold = float(seg.get("active_threshold_db", settings.active_threshold_db))
    _, _, starts = frame_starts_for_analysis(
        mono, sr, n_fft, hop, threshold, min(120, int(settings.max_analysis_frames)), mode="active"
    )
    x = np.asarray(mono, dtype=np.float64)
    n = len(x)
    f_min_hz = float(getattr(settings, "f0_min_hz", 60.0))
    f_max_hz = float(getattr(settings, "f0_max_hz", 1200.0))
    f0_values: list[float] = []
    hnr_values: list[float] = []
    f0_times: list[float] = []
    f0_track: list[float | None] = []
    for start in starts:
        start = int(start)
        frame = x[start : start + n_fft]
        if len(frame) < n_fft:
            frame = np.pad(frame, (0, n_fft - len(frame)))
        f0, hnr = _autocorr_f0(frame, sr, f_min_hz, f_max_hz)
        f0_times.append(start / float(sr))
        f0_track.append(f0)
        if f0 is not None:
            f0_values.append(f0)
            hnr_values.append(hnr if hnr is not None else 0.0)
    f0_hz = float(np.median(f0_values)) if f0_values else None
    pitch_stability = None
    vibrato_rate = None
    vibrato_depth = None
    if len(f0_values) >= 2:
        cents = 1200.0 * np.log2(np.asarray(f0_values) / f0_hz)
        pitch_stability = float(np.std(cents))
    if len(f0_values) >= 8:
        # Use all frame times including unvoiced gaps for a uniform rate axis;
        # interpolate missing frames from neighbours if needed.
        times = np.asarray(f0_times)
        track = np.asarray([v if v is not None else np.nan for v in f0_track], dtype=np.float64)
        if np.sum(np.isfinite(track)) >= 8:
            finite = np.isfinite(track)
            interp = np.interp(times, times[finite], track[finite])
            cents_contour = 1200.0 * np.log2(interp / float(np.median(interp)))
            # Remove linear drift before looking for cyclic vibrato.
            coeffs = np.polyfit(times - times[0], cents_contour, 1)
            detrended = cents_contour - np.polyval(coeffs, times - times[0])
            detrended = detrended - float(np.mean(detrended))
            dt = float(np.median(np.diff(times))) if len(times) > 1 else 0.0
            if dt > 0 and len(detrended) >= 8:
                nfft = 1 << int(math.ceil(math.log2(max(16, len(detrended) * 4))))
                spec = np.abs(np.fft.rfft(detrended, nfft))
                freqs = np.fft.rfftfreq(nfft, dt)
                mask = (freqs >= 3.0) & (freqs <= 9.0)
                if np.any(mask):
                    idx = int(np.argmax(spec[mask]))
                    peak_freq = float(freqs[mask][idx])
                    if spec[mask][idx] > 0:
                        vibrato_rate = peak_freq
                        vibrato_depth = float(np.std(detrended))

    harmonics_dbfs: list[float | None] = []
    harmonics_rel_db: list[float | None] = []
    odd_even = None
    inharmonicity = None
    harmonic_count = max(2, int(getattr(settings, "harmonic_count", 10)))
    thd_pct = thd_db = thd_plus_n_pct = thd_plus_n_db = None
    imd = _estimate_imd(
        np.asarray(spectral["freqs_hz"], dtype=np.float64),
        np.asarray(spectral["psd"], dtype=np.float64),
        sr / 2.0,
    )
    if f0_hz is not None:
        freqs = np.asarray(spectral["freqs_hz"], dtype=np.float64)
        psd = np.asarray(spectral["psd"], dtype=np.float64)
        powers: list[float] = []
        for k in range(1, harmonic_count + 1):
            target = k * f0_hz
            if target >= sr / 2.0:
                powers.append(0.0)
                continue
            tol = max(4.0, 0.025 * target)
            mask = (freqs >= target - tol) & (freqs <= target + tol)
            powers.append(float(np.sum(psd[mask])) if np.any(mask) else 0.0)
        fundamental_power = powers[0] if powers else 0.0
        for power in powers:
            harmonics_dbfs.append(float(_db(power)) if power > EPS else None)
            if power > EPS and fundamental_power > EPS:
                harmonics_rel_db.append(float(10.0 * math.log10(power / fundamental_power)))
            else:
                harmonics_rel_db.append(None)
        odd_power = sum(powers[0::2])  # 1st, 3rd, 5th...
        even_power = sum(powers[1::2])
        if odd_power > EPS and even_power > EPS:
            odd_even = float(10.0 * math.log10(odd_power / even_power))
        if fundamental_power > EPS:
            # THD: harmonics 2..harmonic_count relative to the fundamental.
            harmonic_power = float(sum(powers[1:]))
            thd_ratio = math.sqrt(max(harmonic_power, 0.0) / fundamental_power)
            thd_pct = float(100.0 * thd_ratio)
            thd_db = float(20.0 * math.log10(max(thd_ratio, EPS)))
            # THD+N: all non-fundamental energy in the analysis band (20 Hz-20 kHz)
            # relative to the fundamental, including noise and inharmonic partials.
            band_mask = (freqs >= 20.0) & (freqs <= min(20000.0, sr / 2.0))
            total_power = float(np.sum(psd[band_mask])) if np.any(band_mask) else 0.0
            residual_power = max(total_power - fundamental_power, 0.0)
            thdn_ratio = math.sqrt(residual_power / fundamental_power)
            thd_plus_n_pct = float(100.0 * thdn_ratio)
            thd_plus_n_db = float(20.0 * math.log10(max(thdn_ratio, EPS)))
        # Inharmonicity: deviation of measured partial peaks from k*f0 (cents).
        deviations: list[float] = []
        for k in range(2, 7):
            target = k * f0_hz
            if target >= sr / 2.0:
                continue
            tol = max(6.0, 0.04 * target)
            mask = (freqs >= target - tol) & (freqs <= target + tol)
            if not np.any(mask):
                continue
            indices = np.where(mask)[0]
            best = indices[int(np.argmax(psd[indices]))]
            measured = float(freqs[best])
            if measured > 0:
                deviations.append(1200.0 * math.log2(measured / target))
        if deviations:
            inharmonicity = float(np.mean(np.abs(deviations)))

    notes: list[dict[str, Any]] = []
    if f0_hz is not None:
        for event in seg.get("events", []):
            onset = float(event.get("onset_s", 0.0))
            # Pick the voiced f0 closest to the onset (or first after it).
            candidates = [(abs(t - onset), t, f0) for t, f0 in zip(f0_times, f0_track) if f0 is not None]
            if candidates:
                candidates.sort(key=lambda item: item[0])
                _, t, f0 = candidates[0]
                midi = 69.0 + 12.0 * math.log2(f0 / 440.0)
                notes.append({
                    "onset_s": onset,
                    "estimated_f0_hz": float(f0),
                    "midi": float(midi),
                    "note": midi_to_note(midi),
                    "matched_frame_s": float(t),
                })

    return {
        "f0_hz": f0_hz,
        "f0_median_hz": f0_hz,
        "pitch_stability_cents": pitch_stability,
        "hnr_db": float(np.median(hnr_values)) if hnr_values else None,
        "odd_even_db": odd_even,
        "inharmonicity_cents": inharmonicity,
        "harmonics_dbfs": harmonics_dbfs,
        "harmonic_amplitudes_rel_db": harmonics_rel_db,
        "thd_pct": thd_pct,
        "thd_db": thd_db,
        "thd_plus_n_pct": thd_plus_n_pct,
        "thd_plus_n_db": thd_plus_n_db,
        "harmonic_distortion_pct": thd_pct,
        "harmonic_distortion_db": thd_db,
        "distortion_definition": "THD = harmonics 2..N relative to fundamental; THD+N = all non-fundamental 20 Hz-20 kHz energy (including noise/inharmonic partials) relative to fundamental; both from the average PSD and invariant to linear gain matching.",
        **imd,
        "vibrato_rate_hz": vibrato_rate,
        "vibrato_depth_cents": vibrato_depth,
        "notes": notes,
        "f0_times_s": f0_times,
        "f0_track_hz": f0_track,
        "frame_count": int(len(f0_times)),
        "voiced_frames": int(len(f0_values)),
    }
