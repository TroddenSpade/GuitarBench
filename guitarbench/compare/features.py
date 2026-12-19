"""Feature extraction orchestrator for one prepared recording."""

from __future__ import annotations

import copy
import math
from typing import Any

import numpy as np

from .harmonic_analysis import compute_harmonic_features
from .noise_analysis import compute_noise_features
from .preprocessing import PreparedAudio
from .spectral_analysis import compute_spectral_features

EPS = 1e-12


def _db(value: float) -> float:
    return 20.0 * math.log10(max(float(value), EPS))


def _compute_zcr(mono: np.ndarray) -> float:
    if len(mono) < 2:
        return 0.0
    return float(np.mean((mono[:-1] * mono[1:]) < 0.0))


def _amplitude_modulation(seg: dict[str, Any]) -> tuple[float | None, float | None]:
    env_db = np.asarray(seg.get("env_db", []), dtype=np.float64)
    times = np.asarray(seg.get("times", []), dtype=np.float64)
    active = np.asarray(seg.get("active", []), dtype=bool)
    if len(env_db) < 16:
        return None, None
    values = env_db[active] if np.any(active) else env_db
    lin = 10.0 ** (values / 20.0)
    if len(lin) < 16 or float(np.mean(lin)) <= EPS:
        return None, None
    depth = float(np.std(lin) / (np.mean(lin) + EPS))
    # Use the full envelope on a uniform time axis for modulation rate.
    env_lin = 10.0 ** (env_db / 20.0)
    dt = float(np.median(np.diff(times))) if len(times) > 1 else 0.0
    if dt <= 0:
        return depth, None
    centered = env_lin - float(np.mean(env_lin))
    nfft = 1 << int(math.ceil(math.log2(max(32, len(centered) * 2))))
    spec = np.abs(np.fft.rfft(centered, nfft))
    freqs = np.fft.rfftfreq(nfft, dt)
    mask = (freqs >= 0.5) & (freqs <= 20.0)
    if not np.any(mask):
        return depth, None
    idx = int(np.argmax(spec[mask]))
    return depth, float(freqs[mask][idx])


def _stereo_features(stereo: np.ndarray) -> dict[str, Any]:
    left = stereo[:, 0]
    right = stereo[:, 1]
    rms_l = float(np.sqrt(np.mean(left * left)))
    rms_r = float(np.sqrt(np.mean(right * right)))
    balance = float(20.0 * math.log10((rms_l + EPS) / (rms_r + EPS)))
    if float(np.std(left)) < 1e-12 or float(np.std(right)) < 1e-12:
        corr = 1.0
    else:
        corr = float(np.corrcoef(left, right)[0, 1])
    n = len(left)
    lf = np.fft.rfft(left)
    rf = np.fft.rfft(right)
    cross = np.sum(lf * np.conj(rf))
    phase_deg = float(np.degrees(np.angle(cross)))
    mid = 0.5 * (left + right)
    side = 0.5 * (left - right)
    mid_ms = float(np.mean(mid * mid))
    side_ms = float(np.mean(side * side))
    mid_energy_linear = float(mid_ms)
    side_energy_linear = float(side_ms)
    mid_side_db = float(10.0 * math.log10((mid_ms + EPS) / (side_ms + EPS)))
    mid_energy_dbfs = float(10.0 * math.log10(mid_ms + EPS))
    side_energy_dbfs = float(10.0 * math.log10(side_ms + EPS))
    width = float(np.sqrt(side_ms) / (np.sqrt(mid_ms) + EPS))
    total_ms = mid_ms + side_ms
    side_pct = float(100.0 * side_ms / (total_ms + EPS)) if total_ms > EPS else 0.0
    avg_channel_ms = 0.5 * (float(np.mean(left * left)) + float(np.mean(right * right)))
    mono_sum_ms = float(np.mean((left + right) * (left + right)))
    mono_compat_db = float(10.0 * math.log10((mono_sum_ms + EPS) / (4.0 * avg_channel_ms + EPS))) if avg_channel_ms > EPS else 0.0
    return {
        "available": True,
        "channel_balance_db": balance,
        "correlation": corr,
        "phase_difference_deg": phase_deg,
        "mid_side_ratio_db": mid_side_db,
        "mid_energy_linear": mid_energy_linear,
        "side_energy_linear": side_energy_linear,
        "mid_energy_dbfs": mid_energy_dbfs,
        "side_energy_dbfs": side_energy_dbfs,
        "side_energy_pct": side_pct,
        "stereo_width": width,
        "mono_compatibility": corr,
        "mono_sum_loss_db": mono_compat_db,
    }


def extract_features(prepared: PreparedAudio, settings: Any) -> dict[str, Any]:
    """Extract all feature categories from the prepared original-level copy."""
    mono = prepared.mono
    sr = prepared.sample_rate
    seg = prepared.segmentation
    info = prepared.info

    spectral = compute_spectral_features(mono, sr, settings, seg)
    harmonics = compute_harmonic_features(mono, sr, settings, seg, spectral)
    noise = compute_noise_features(mono, sr, settings, seg)
    env_metrics = dict(seg.get("metrics", {}))
    am_depth, am_rate = _amplitude_modulation(seg)
    env_db = np.asarray(seg.get("env_db", []), dtype=np.float64)
    env_times = np.asarray(seg.get("times", []), dtype=np.float64)
    events = seg.get("events", []) or []
    decay_curve_times = np.array([], dtype=np.float64)
    decay_curve_rel_db = np.array([], dtype=np.float64)
    decay_curve_peak_s = None
    if events and len(env_db) and len(env_times) == len(env_db):
        try:
            biggest = max(events, key=lambda e: float(e.get("peak_dbfs", -999.0)))
            peak_s = float(biggest.get("peak_s", env_times[int(np.argmax(env_db))]))
            peak_db = float(biggest.get("peak_dbfs", float(np.max(env_db))))
            decay_span = biggest.get("decay_time_s")
            span = max(0.25, float(decay_span) if decay_span is not None else 0.75)
            end_s = min(float(env_times[-1]), peak_s + span + 0.10)
            mask = (env_times >= peak_s) & (env_times <= end_s)
            if int(np.sum(mask)) < 2:
                mask = env_times >= peak_s
            decay_curve_times = env_times[mask] - peak_s
            decay_curve_rel_db = env_db[mask] - peak_db
            decay_curve_peak_s = peak_s
        except Exception:
            decay_curve_times = np.array([], dtype=np.float64)
            decay_curve_rel_db = np.array([], dtype=np.float64)
    dynamic_range = None
    if len(env_db):
        dynamic_range = float(np.percentile(env_db, 95) - np.percentile(env_db, 10))

    peak_abs = float(np.max(np.abs(prepared.channels))) if prepared.channels.size else 0.0
    rms = float(np.sqrt(np.mean(prepared.channels * prepared.channels))) if prepared.channels.size else 0.0
    crest_factor = float(peak_abs / rms) if rms > EPS else None
    crest_db = float(20.0 * math.log10(crest_factor)) if crest_factor else None
    dc_max = float(info.get("dc_offset_max", 0.0))

    signal = {
        "duration_s": prepared.duration_s,
        "sample_rate": int(sr),
        "channels": int(info.get("original_channels", 1)),
        "peak_linear": peak_abs,
        "peak_dbfs": _db(peak_abs),
        "rms_dbfs": _db(rms),
        "crest_factor": crest_factor,
        "crest_db": crest_db,
        "lufs": float(prepared.lufs),
        "dynamic_range_db": dynamic_range,
        "clipping_pct": float(info.get("clipping_pct", 0.0)),
        "dc_offset": dc_max,
        "dc_offset_db": _db(dc_max),
        "silence_pct": float(seg.get("silence_pct", 0.0)),
        "snr_db": noise.get("snr_db"),
        "active_rms_dbfs": noise.get("active_rms_dbfs"),
        "noise_floor_dbfs": noise.get("noise_floor_dbfs"),
        "active_threshold_db": seg.get("active_threshold_db"),
        "tape_saturation_or_clipping": bool(info.get("clipping_pct", 0.0) > 0.001),
    }

    envelope = {
        **env_metrics,
        "transient_strength_db": env_metrics.get("transient_db"),
        "zcr": _compute_zcr(mono),
        "amplitude_modulation_index": am_depth,
        "amplitude_modulation_rate_hz": am_rate,
        "short_time_rms_frame_ms": float(settings.frame_ms),
        "short_time_rms_hop_ms": float(settings.hop_ms),
        "note_decay_curve_available": bool(len(decay_curve_times) >= 2),
        "note_decay_curve_points": int(len(decay_curve_times)),
        "note_decay_curve_peak_s": decay_curve_peak_s,
        "note_decay_curve_definition": "Relative RMS envelope of the largest detected note from its peak through its decay region; arrays stored as note_decay_curve_times_s (relative to peak) and note_decay_curve_rel_db (dB relative to peak).",
    }

    stereo_features = _stereo_features(prepared.stereo) if prepared.stereo is not None else {
        "available": False,
        "reason": "Mono recording; stereo-only features are unavailable.",
    }

    musical = {
        "pitch_hz": harmonics.get("f0_hz"),
        "pitch_stability_cents": harmonics.get("pitch_stability_cents"),
        "vibrato_rate_hz": harmonics.get("vibrato_rate_hz"),
        "vibrato_depth_cents": harmonics.get("vibrato_depth_cents"),
        "harmonic_structure_rel_db": harmonics.get("harmonic_amplitudes_rel_db"),
        "notes_detected": harmonics.get("notes", []),
        "note_attack_consistency_db": env_metrics.get("note_attack_consistency_db"),
        "sustain_duration_s": env_metrics.get("sustain_duration_s"),
        "decay_rate_db_s": env_metrics.get("decay_rate_db_s"),
        "string_to_string_consistency": None,
        "string_consistency_note": "Requires isolated-string recordings; not estimated from a mixed performance.",
    }

    warnings = list(prepared.warnings)
    if seg.get("almost_silent"):
        warnings.append("Feature confidence is low because no active audio was detected.")
    if harmonics.get("f0_hz") is None:
        warnings.append("No stable pitch was detected; harmonic, note and vibrato features are unavailable.")
    if settings.mains_frequency not in (50.0, 60.0):
        warnings.append("Mains frequency is not 50 or 60 Hz; hum interpretation may be invalid.")

    arrays = {
        "freqs_hz": spectral["freqs_hz"],
        "psd": spectral["psd"],
        "psd_db": spectral["psd_db"],
        "env_times_s": np.asarray(seg.get("times", []), dtype=np.float64),
        "env_db": env_db,
        "active": np.asarray(seg.get("active", []), dtype=bool),
        "noise_freqs_hz": noise["noise_freqs_hz"],
        "noise_psd": noise["noise_psd"],
        "noise_psd_db": noise["noise_psd_db"],
        "f0_times_s": np.asarray(harmonics.get("f0_times_s", []), dtype=np.float64),
        "f0_track_hz": np.asarray([v if v is not None else np.nan for v in harmonics.get("f0_track_hz", [])], dtype=np.float64),
        "frame_band_db": spectral["frame_band_db"],
        "mfcc_mean": spectral["mfcc_mean"],
        "mfcc_std": spectral["mfcc_std"],
        "chroma": spectral["chroma"],
        "selected_frame_times_s": spectral["selected_frame_times_s"],
        "centroid_over_time_hz": spectral["centroid_over_time_hz"],
        "note_decay_curve_times_s": decay_curve_times,
        "note_decay_curve_rel_db": decay_curve_rel_db,
    }

    distortion = {
        "thd_pct": harmonics.get("thd_pct"),
        "thd_db": harmonics.get("thd_db"),
        "thd_plus_n_pct": harmonics.get("thd_plus_n_pct"),
        "thd_plus_n_db": harmonics.get("thd_plus_n_db"),
        "harmonic_distortion_pct": harmonics.get("harmonic_distortion_pct"),
        "harmonic_distortion_db": harmonics.get("harmonic_distortion_db"),
        "imd_measurable": harmonics.get("imd_measurable"),
        "imd_pct": harmonics.get("imd_pct"),
        "imd_db": harmonics.get("imd_db"),
        "imd_tones_hz": harmonics.get("imd_tones_hz"),
        "definition": harmonics.get("distortion_definition"),
        "imd_note": harmonics.get("imd_note"),
    }

    return {
        "signal": signal,
        "spectral": {
            "centroid_hz": spectral["centroid_hz"],
            "bandwidth_hz": spectral["bandwidth_hz"],
            "rolloff85_hz": spectral["rolloff85_hz"],
            "rolloff95_hz": spectral["rolloff95_hz"],
            "flatness": spectral["flatness"],
            "contrast_db": spectral["contrast_db"],
            "flux": spectral["flux"],
            "slope_db_per_octave": spectral["slope_db_per_octave"],
            "bands": spectral["bands"],
            "band_edges_hz": list(settings.band_edges_hz),
            "frame_selection": spectral["frame_selection"],
        },
        "harmonic": {
            key: value for key, value in harmonics.items()
            if key not in {"f0_times_s", "f0_track_hz"}
        },
        "distortion": distortion,
        "noise": {
            key: value for key, value in noise.items()
            if key not in {"noise_freqs_hz", "noise_psd", "noise_psd_db"}
        },
        "envelope": envelope,
        "stereo": stereo_features,
        "musical": musical,
        "segmentation": {
            "onsets_s": seg.get("onsets_s", []),
            "events": seg.get("events", []),
            "segments": seg.get("segments", []),
            "active_threshold_db": seg.get("active_threshold_db"),
        },
        "arrays": arrays,
        "warnings": warnings,
    }


def scaled_features(features: dict[str, Any], gain_db: float) -> dict[str, Any]:
    """Return a deep copy with level-dependent fields shifted by ``gain_db``.

    Loudness matching is a pure gain change, so tonal/noise *shape* features
    remain identical while absolute levels, spectral density, hum and noise
    floor shift by the same gain.  This avoids re-extracting identical shape
    features for the matched copy.
    """
    out = copy.deepcopy(features)
    if abs(gain_db) < 1e-9:
        return out
    g = 10.0 ** (gain_db / 20.0)
    sig = out.get("signal", {})
    for key in ("peak_dbfs", "rms_dbfs", "lufs", "active_rms_dbfs", "noise_floor_dbfs", "dc_offset_db"):
        if sig.get(key) is not None:
            sig[key] = float(sig[key]) + gain_db
    if sig.get("peak_linear") is not None:
        sig["peak_linear"] = float(sig["peak_linear"]) * g
    if sig.get("dc_offset") is not None:
        sig["dc_offset"] = float(sig["dc_offset"]) * g

    spec = out.get("spectral", {})
    for band in spec.get("bands", []) or []:
        if band.get("power_dbfs") is not None:
            band["power_dbfs"] = float(band["power_dbfs"]) + gain_db

    harm = out.get("harmonic", {})
    if harm.get("harmonics_dbfs"):
        harm["harmonics_dbfs"] = [v + gain_db if v is not None else None for v in harm["harmonics_dbfs"]]

    noise = out.get("noise", {})
    for key in ("noise_floor_dbfs", "broadband_noise_dbfs", "active_rms_dbfs", "hum_dbfs"):
        if noise.get(key) is not None:
            noise[key] = float(noise[key]) + gain_db
    if noise.get("hum_harmonics_dbfs"):
        noise["hum_harmonics_dbfs"] = [v + gain_db if v is not None else None for v in noise["hum_harmonics_dbfs"]]

    env = out.get("envelope", {})
    if env.get("sustain_level_db") is not None:
        env["sustain_level_db"] = float(env["sustain_level_db"]) + gain_db
    seg = out.get("segmentation", {})
    for event in seg.get("events", []) or []:
        if event.get("peak_dbfs") is not None:
            event["peak_dbfs"] = float(event["peak_dbfs"]) + gain_db
        if event.get("sustain_level_db") is not None:
            event["sustain_level_db"] = float(event["sustain_level_db"]) + gain_db

    arrays = out.get("arrays", {})
    gain_power = 10.0 ** (gain_db / 10.0)
    for key in ("psd", "noise_psd"):
        if arrays.get(key) is not None:
            arrays[key] = np.asarray(arrays[key], dtype=np.float64) * gain_power
    for key in ("psd_db", "noise_psd_db", "env_db"):
        if arrays.get(key) is not None:
            arrays[key] = np.asarray(arrays[key], dtype=np.float64) + gain_db
    return out
