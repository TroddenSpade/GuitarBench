"""Pairwise comparison engine.

Every result is labelled as either original-level (as-recorded gain) or
loudness-matched (gain adjusted to the selected reference's integrated LUFS).
Tonal shape comparisons are made on the loudness-matched copies so that a
volume difference is not mistaken for a tonal difference.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from .alignment import align_pair, aligned_overlap
from .features import scaled_features

EPS = 1e-12


def _db_amp(value: float) -> float:
    return 20.0 * math.log10(max(float(value), EPS))


def _db_pow(value: float) -> float:
    return 10.0 * math.log10(max(float(value), EPS))


def _interp_psd(features: dict[str, Any], f_lo: float = 20.0, f_hi: float = 20000.0, n: int = 240) -> tuple[np.ndarray, np.ndarray]:
    arrays = features.get("arrays", {})
    freqs = np.asarray(arrays.get("freqs_hz", []), dtype=np.float64)
    psd_db = np.asarray(arrays.get("psd_db", []), dtype=np.float64)
    grid = np.geomspace(f_lo, f_hi, n)
    if len(freqs) < 2 or len(psd_db) != len(freqs):
        return grid, np.full(n, np.nan)
    mask = (freqs > 0) & np.isfinite(psd_db)
    if np.sum(mask) < 2:
        return grid, np.full(n, np.nan)
    out = np.interp(np.log10(grid), np.log10(freqs[mask]), psd_db[mask])
    return grid, out


def spectral_metrics(fa: dict[str, Any], fb: dict[str, Any]) -> dict[str, Any]:
    grid, a = _interp_psd(fa)
    _, b = _interp_psd(fb)
    valid = np.isfinite(a) & np.isfinite(b)
    band_mask = valid & (grid >= 60.0) & (grid <= 12000.0)
    shape_diff = None
    lsd = None
    raw_diff = None
    if np.sum(band_mask) >= 4:
        aa = a[band_mask]
        bb = b[band_mask]
        raw_diff = float(np.mean(np.abs(aa - bb)))
        lsd = float(np.sqrt(np.mean((aa - bb) ** 2)))
        ref_mask = band_mask & (grid >= 200.0) & (grid <= 5000.0)
        if np.sum(ref_mask) >= 2:
            aa_n = aa - float(np.mean(a[ref_mask]))
            bb_n = bb - float(np.mean(b[ref_mask]))
        else:
            aa_n = aa - float(np.mean(aa))
            bb_n = bb - float(np.mean(bb))
        shape_diff = float(np.mean(np.abs(aa_n - bb_n)))

    sa = fa.get("spectral", {})
    sb = fb.get("spectral", {})
    ca = sa.get("centroid_hz")
    cb = sb.get("centroid_hz")
    centroid_diff = None
    centroid_pct = None
    if ca is not None and cb is not None:
        centroid_diff = float(ca - cb)
        centroid_pct = float(100.0 * (float(ca) - float(cb)) / max(abs(float(cb)), EPS))
    wa = sa.get("bandwidth_hz")
    wb = sb.get("bandwidth_hz")
    bandwidth_diff = None if wa is None or wb is None else float(float(wa) - float(wb))

    bands: list[dict[str, Any]] = []
    ba = sa.get("bands", []) or []
    bb = sb.get("bands", []) or []
    for i in range(max(len(ba), len(bb))):
        item_a = ba[i] if i < len(ba) else {}
        item_b = bb[i] if i < len(bb) else {}
        pa = item_a.get("power_dbfs")
        pb = item_b.get("power_dbfs")
        ra = item_a.get("relative_pct")
        rb = item_b.get("relative_pct")
        bands.append({
            "lo_hz": item_a.get("lo_hz", item_b.get("lo_hz")),
            "hi_hz": item_a.get("hi_hz", item_b.get("hi_hz")),
            "a_power_dbfs": pa,
            "b_power_dbfs": pb,
            "diff_db": None if pa is None or pb is None else float(pa - pb),
            "a_relative_pct": ra,
            "b_relative_pct": rb,
            "diff_relative_pct": None if ra is None or rb is None else float(ra - rb),
        })

    return {
        "spectral_shape_diff_db": shape_diff,
        "log_spectral_distance_db": lsd,
        "raw_spectral_diff_db": raw_diff,
        "centroid_diff_hz": centroid_diff,
        "centroid_diff_pct": centroid_pct,
        "bandwidth_diff_hz": bandwidth_diff,
        "rolloff85_diff_hz": None if sa.get("rolloff85_hz") is None or sb.get("rolloff85_hz") is None else float(sa["rolloff85_hz"] - sb["rolloff85_hz"]),
        "rolloff95_diff_hz": None if sa.get("rolloff95_hz") is None or sb.get("rolloff95_hz") is None else float(sa["rolloff95_hz"] - sb["rolloff95_hz"]),
        "flatness_diff": None if sa.get("flatness") is None or sb.get("flatness") is None else float(sa["flatness"] - sb["flatness"]),
        "contrast_diff_db": None if sa.get("contrast_db") is None or sb.get("contrast_db") is None else float(sa["contrast_db"] - sb["contrast_db"]),
        "slope_diff_db_per_octave": None if sa.get("slope_db_per_octave") is None or sb.get("slope_db_per_octave") is None else float(sa["slope_db_per_octave"] - sb["slope_db_per_octave"]),
        "bands": bands,
    }


def _mfcc_distance(fa: dict[str, Any], fb: dict[str, Any]) -> float | None:
    a = np.asarray(fa.get("arrays", {}).get("mfcc_mean", []), dtype=np.float64)
    b = np.asarray(fb.get("arrays", {}).get("mfcc_mean", []), dtype=np.float64)
    if len(a) < 2 or len(b) < 2:
        return None
    n = min(len(a), len(b))
    # Exclude c0, which is mainly overall log-energy.
    diff = a[1:n] - b[1:n]
    return float(np.sqrt(np.mean(diff * diff)))


def _chroma_similarity(fa: dict[str, Any], fb: dict[str, Any]) -> float | None:
    a = np.asarray(fa.get("arrays", {}).get("chroma", []), dtype=np.float64)
    b = np.asarray(fb.get("arrays", {}).get("chroma", []), dtype=np.float64)
    if len(a) != 12 or len(b) != 12:
        return None
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= EPS or nb <= EPS:
        return None
    return float(np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0))


def _dtw_distance(fa: dict[str, Any], fb: dict[str, Any], max_frames: int = 120) -> float | None:
    a = np.asarray(fa.get("arrays", {}).get("frame_band_db", []), dtype=np.float64)
    b = np.asarray(fb.get("arrays", {}).get("frame_band_db", []), dtype=np.float64)
    if a.ndim != 2 or b.ndim != 2 or len(a) < 2 or len(b) < 2:
        return None
    cols = min(a.shape[1], b.shape[1])
    if cols == 0:
        return None
    a = a[:, :cols]
    b = b[:, :cols]
    if len(a) > max_frames:
        idx = np.linspace(0, len(a) - 1, max_frames).round().astype(int)
        a = a[np.unique(idx)]
    if len(b) > max_frames:
        idx = np.linspace(0, len(b) - 1, max_frames).round().astype(int)
        b = b[np.unique(idx)]
    n, m = len(a), len(b)
    cost = np.empty((n + 1, m + 1), dtype=np.float64)
    cost[0, :] = np.inf
    cost[:, 0] = np.inf
    cost[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d = float(np.sqrt(np.mean((a[i - 1] - b[j - 1]) ** 2)))
            cost[i, j] = d + min(cost[i - 1, j], cost[i, j - 1], cost[i - 1, j - 1])
    # Normalise by path length (backtrack count is cheap and small).
    i, j = n, m
    steps = 0
    while i > 0 or j > 0:
        if i == 0:
            j -= 1
        elif j == 0:
            i -= 1
        else:
            choices = (cost[i - 1, j - 1], cost[i - 1, j], cost[i, j - 1])
            step = int(np.argmin(choices))
            if step == 0:
                i -= 1
                j -= 1
            elif step == 1:
                i -= 1
            else:
                j -= 1
        steps += 1
    return float(cost[n, m] / max(1, steps))


def _harmonic_metrics(fa: dict[str, Any], fb: dict[str, Any]) -> dict[str, Any]:
    ha = fa.get("harmonic", {})
    hb = fb.get("harmonic", {})
    fa0, fb0 = ha.get("f0_hz"), hb.get("f0_hz")
    f0_diff_cents = None
    if fa0 is not None and fb0 is not None and float(fa0) > 0 and float(fb0) > 0:
        f0_diff_cents = float(1200.0 * math.log2(float(fa0) / float(fb0)))
    amps_a = ha.get("harmonic_amplitudes_rel_db") or []
    amps_b = hb.get("harmonic_amplitudes_rel_db") or []
    harmonic_diffs: list[float | None] = []
    for i in range(max(len(amps_a), len(amps_b))):
        va = amps_a[i] if i < len(amps_a) else None
        vb = amps_b[i] if i < len(amps_b) else None
        harmonic_diffs.append(None if va is None or vb is None else float(va - vb))
    valid_diffs = [abs(v) for v in harmonic_diffs if v is not None]

    def hdiff(key: str) -> float | None:
        va, vb = ha.get(key), hb.get(key)
        return None if va is None or vb is None else float(va - vb)

    return {
        "f0_diff_cents": f0_diff_cents,
        "f0_a_hz": fa0,
        "f0_b_hz": fb0,
        "harmonic_rel_diff_db": harmonic_diffs,
        "harmonic_rel_mean_abs_diff_db": float(np.mean(valid_diffs)) if valid_diffs else None,
        "hnr_diff_db": hdiff("hnr_db"),
        "odd_even_diff_db": hdiff("odd_even_db"),
        "inharmonicity_diff_cents": hdiff("inharmonicity_cents"),
        "a_thd_pct": ha.get("thd_pct"),
        "b_thd_pct": hb.get("thd_pct"),
        "thd_pct_diff": hdiff("thd_pct"),
        "a_thd_db": ha.get("thd_db"),
        "b_thd_db": hb.get("thd_db"),
        "a_thd_plus_n_pct": ha.get("thd_plus_n_pct"),
        "b_thd_plus_n_pct": hb.get("thd_plus_n_pct"),
        "thd_plus_n_pct_diff": hdiff("thd_plus_n_pct"),
        "a_imd_measurable": ha.get("imd_measurable"),
        "b_imd_measurable": hb.get("imd_measurable"),
        "a_imd_pct": ha.get("imd_pct"),
        "b_imd_pct": hb.get("imd_pct"),
        "imd_pct_diff": hdiff("imd_pct"),
        "a_imd_tones_hz": ha.get("imd_tones_hz"),
        "b_imd_tones_hz": hb.get("imd_tones_hz"),
        "distortion_definition": ha.get("distortion_definition") or hb.get("distortion_definition"),
    }


def _noise_metrics(fa: dict[str, Any], fb: dict[str, Any]) -> dict[str, Any]:
    na = fa.get("noise", {})
    nb = fb.get("noise", {})
    def diff(key: str) -> float | None:
        va, vb = na.get(key), nb.get(key)
        return None if va is None or vb is None else float(va - vb)
    return {
        "noise_floor_diff_db": diff("noise_floor_dbfs"),
        "broadband_noise_diff_db": diff("broadband_noise_dbfs"),
        "hum_diff_db": diff("hum_dbfs"),
        "hum_prominence_diff_db": diff("hum_prominence_db"),
        "snr_diff_db": diff("snr_db"),
        "mains_frequency_hz": na.get("mains_frequency_hz", nb.get("mains_frequency_hz")),
        "a_hum_dbfs": na.get("hum_dbfs"),
        "b_hum_dbfs": nb.get("hum_dbfs"),
        "a_hum_prominence_db": na.get("hum_prominence_db"),
        "b_hum_prominence_db": nb.get("hum_prominence_db"),
        "a_noise_floor_dbfs": na.get("noise_floor_dbfs"),
        "b_noise_floor_dbfs": nb.get("noise_floor_dbfs"),
        "a_broadband_noise_dbfs": na.get("broadband_noise_dbfs"),
        "b_broadband_noise_dbfs": nb.get("broadband_noise_dbfs"),
        "a_snr_db": na.get("snr_db"),
        "b_snr_db": nb.get("snr_db"),
    }


def _envelope_metrics(fa: dict[str, Any], fb: dict[str, Any]) -> dict[str, Any]:
    ea = fa.get("envelope", {})
    eb = fb.get("envelope", {})
    def diff(key: str) -> float | None:
        va, vb = ea.get(key), eb.get(key)
        return None if va is None or vb is None else float(va - vb)
    return {
        "attack_time_diff_s": diff("attack_time_s"),
        "attack_slope_diff_db_s": diff("attack_slope_db_s"),
        "decay_time_diff_s": diff("decay_time_s"),
        "decay_rate_diff_db_s": diff("decay_rate_db_s"),
        "sustain_duration_diff_s": diff("sustain_duration_s"),
        "sustain_level_diff_db": diff("sustain_level_db"),
        "release_time_diff_s": diff("release_time_s"),
        "transient_diff_db": diff("transient_db"),
        "zcr_diff": diff("zcr"),
        "amplitude_modulation_index_diff": diff("amplitude_modulation_index"),
        "a_attack_time_s": ea.get("attack_time_s"),
        "b_attack_time_s": eb.get("attack_time_s"),
        "a_attack_slope_db_s": ea.get("attack_slope_db_s"),
        "b_attack_slope_db_s": eb.get("attack_slope_db_s"),
        "a_decay_time_s": ea.get("decay_time_s"),
        "b_decay_time_s": eb.get("decay_time_s"),
        "a_decay_rate_db_s": ea.get("decay_rate_db_s"),
        "b_decay_rate_db_s": eb.get("decay_rate_db_s"),
        "a_sustain_duration_s": ea.get("sustain_duration_s"),
        "b_sustain_duration_s": eb.get("sustain_duration_s"),
        "a_sustain_level_db": ea.get("sustain_level_db"),
        "b_sustain_level_db": eb.get("sustain_level_db"),
        "a_release_time_s": ea.get("release_time_s"),
        "b_release_time_s": eb.get("release_time_s"),
        "a_transient_db": ea.get("transient_db"),
        "b_transient_db": eb.get("transient_db"),
    }


def _level_metrics(fa: dict[str, Any], fb: dict[str, Any]) -> dict[str, Any]:
    sa = fa.get("signal", {})
    sb = fb.get("signal", {})
    def diff(key: str) -> float | None:
        va, vb = sa.get(key), sb.get(key)
        return None if va is None or vb is None else float(va - vb)
    return {
        "rms_diff_db": diff("rms_dbfs"),
        "peak_diff_db": diff("peak_dbfs"),
        "lufs_diff_db": diff("lufs"),
        "crest_diff_db": diff("crest_db"),
        "dynamic_range_diff_db": diff("dynamic_range_db"),
        "a_rms_dbfs": sa.get("rms_dbfs"),
        "b_rms_dbfs": sb.get("rms_dbfs"),
        "a_peak_dbfs": sa.get("peak_dbfs"),
        "b_peak_dbfs": sb.get("peak_dbfs"),
        "a_lufs": sa.get("lufs"),
        "b_lufs": sb.get("lufs"),
        "a_crest_db": sa.get("crest_db"),
        "b_crest_db": sb.get("crest_db"),
        "a_dynamic_range_db": sa.get("dynamic_range_db"),
        "b_dynamic_range_db": sb.get("dynamic_range_db"),
    }


def _waveform_metrics(
    mono_a: np.ndarray,
    mono_b: np.ndarray,
    gain_a_db: float,
    gain_b_db: float,
    sr: int,
    lag_s: float,
    comparable: bool,
) -> dict[str, Any]:
    a = np.asarray(mono_a, dtype=np.float64) * (10.0 ** (gain_a_db / 20.0))
    b = np.asarray(mono_b, dtype=np.float64) * (10.0 ** (gain_b_db / 20.0))
    aa, bb = aligned_overlap(a, b, lag_s, sr)
    if len(aa) < 16:
        return {
            "correlation": None, "mae_dbfs": None, "rmse_dbfs": None,
            "mae_linear": None, "rmse_linear": None, "overlap_samples": int(len(aa)),
            "meaningful_for_similarity": False,
            "note": "No meaningful overlap after alignment.",
        }
    # Use at most 30 s of overlap for error metrics (enough and fast).
    limit = min(len(aa), int(sr * 30.0))
    aa = aa[:limit]
    bb = bb[:limit]
    na = float(np.sqrt(np.dot(aa, aa)))
    nb = float(np.sqrt(np.dot(bb, bb)))
    corr = float(np.dot(aa, bb) / (na * nb)) if na > EPS and nb > EPS else 0.0
    diff = aa - bb
    mae = float(np.mean(np.abs(diff)))
    rmse = float(np.sqrt(np.mean(diff * diff)))
    return {
        "correlation": corr,
        "mae_linear": mae,
        "rmse_linear": rmse,
        "mae_dbfs": _db_amp(mae) if mae > 0 else None,
        "rmse_dbfs": _db_amp(rmse) if rmse > 0 else None,
        "overlap_samples": int(len(aa)),
        "meaningful_for_similarity": bool(comparable and corr >= 0.2),
        "note": (
            "Waveform error is informative only when both recordings contain the same performance and align well."
            if comparable else
            "Different performance/duration suspected: waveform error is descriptive only and is not used as a tonal-similarity judgment."
        ),
    }


def _mode_metrics(
    fa: dict[str, Any],
    fb: dict[str, Any],
    pa: Any,
    pb: Any,
    gain_a: float,
    gain_b: float,
    alignment: Any,
    settings: Any,
) -> dict[str, Any]:
    return {
        "levels": _level_metrics(fa, fb),
        "waveform": _waveform_metrics(
            pa.mono, pb.mono, gain_a, gain_b, pa.sample_rate, alignment.lag_s, alignment.comparable_performance
        ),
        "tone": spectral_metrics(fa, fb),
        "harmonic": _harmonic_metrics(fa, fb),
        "noise": _noise_metrics(fa, fb),
        "envelope": _envelope_metrics(fa, fb),
        "chroma_similarity": _chroma_similarity(fa, fb),
        "mfcc_distance": _mfcc_distance(fa, fb),
        "dtw_distance": _dtw_distance(fa, fb, max_frames=int(getattr(settings, "dtw_max_frames", 120))),
        "gain_a_db": float(gain_a),
        "gain_b_db": float(gain_b),
    }


def _composite_distance(mode: dict[str, Any]) -> float | None:
    """Unitless descriptive distance (lower = closer); not a similarity %.

    It combines independently reported tonal/dynamic components after loudness
    matching.  The raw components are always shown alongside it in the report.
    """
    tone = mode.get("tone", {})
    env = mode.get("envelope", {})
    parts: list[float] = []
    if tone.get("spectral_shape_diff_db") is not None:
        parts.append(abs(float(tone["spectral_shape_diff_db"])) / 6.0)
    if tone.get("centroid_diff_pct") is not None:
        parts.append(abs(float(tone["centroid_diff_pct"])) / 30.0)
    if mode.get("mfcc_distance") is not None:
        parts.append(abs(float(mode["mfcc_distance"])) / 10.0)
    if mode.get("chroma_similarity") is not None:
        parts.append(max(0.0, 1.0 - float(mode["chroma_similarity"])))
    band_diffs = [abs(float(b["diff_db"])) for b in tone.get("bands", []) if b.get("diff_db") is not None]
    if band_diffs:
        parts.append(float(np.mean(band_diffs)) / 6.0)
    if env.get("attack_time_diff_s") is not None and env.get("a_attack_time_s") and env.get("b_attack_time_s"):
        denom = max(float(env["a_attack_time_s"]), float(env["b_attack_time_s"]), 0.01)
        parts.append(abs(float(env["attack_time_diff_s"])) / denom / 2.0)
    if not parts:
        return None
    return float(np.mean(parts))


def compare_recordings(
    meta_a: Any,
    meta_b: Any,
    prepared_a: Any,
    prepared_b: Any,
    features_a: dict[str, Any],
    features_b: dict[str, Any],
    *,
    reference_lufs: float | None = None,
    settings: Any,
    alignment: Any | None = None,
) -> dict[str, Any]:
    if prepared_a.sample_rate != prepared_b.sample_rate:
        raise ValueError("Both recordings must be prepared at the same common sample rate")
    if alignment is None:
        alignment = align_pair(
            prepared_a.mono,
            prepared_b.mono,
            prepared_a.sample_rate,
            max_seconds=float(settings.alignment_max_seconds),
            min_correlation=float(settings.alignment_min_correlation),
        )
    target_lufs = float(reference_lufs) if reference_lufs is not None else float(features_a.get("signal", {}).get("lufs", -23.0))
    # Matched gains use valid LUFS; if a recording is silent/too short, fall
    # back to RMS-based gain (documented in the result).
    def gain_to_target(prep: Any, feat: dict[str, Any]) -> float:
        lufs = float(feat.get("signal", {}).get("lufs", -120.0))
        if math.isfinite(lufs) and lufs > -119.0:
            return float(target_lufs - lufs)
        rms = feat.get("signal", {}).get("rms_dbfs")
        target_rms = features_a.get("signal", {}).get("rms_dbfs") if reference_lufs is None else None
        if rms is not None and target_rms is not None and float(rms) > -119.0:
            return float(target_rms - rms)
        return 0.0

    gain_a = gain_to_target(prepared_a, features_a)
    gain_b = gain_to_target(prepared_b, features_b)
    matched_a = scaled_features(features_a, gain_a)
    matched_b = scaled_features(features_b, gain_b)
    original = _mode_metrics(features_a, features_b, prepared_a, prepared_b, 0.0, 0.0, alignment, settings)
    matched = _mode_metrics(matched_a, matched_b, prepared_a, prepared_b, gain_a, gain_b, alignment, settings)
    matched["target_lufs"] = target_lufs
    matched["matching_method"] = "K-weighted integrated LUFS (BS.1770) gain match to reference; original copy untouched"
    # Composite and shape distances use the loudness-matched result.
    result = {
        "a_id": meta_a.id,
        "b_id": meta_b.id,
        "a_name": meta_a.name,
        "b_name": meta_b.name,
        "alignment": alignment.to_dict(),
        "original": original,
        "matched": matched,
        "composite_distance": _composite_distance(matched),
        "warnings": [w for w in (alignment.warning,) if w],
        "same_sample_rate": int(prepared_a.sample_rate) == int(prepared_b.sample_rate),
    }
    return result


def compare_all_pairs(
    analyses: dict[str, dict[str, Any]],
    settings: Any,
    reference_id: str | None = None,
) -> list[dict[str, Any]]:
    ids = list(analyses.keys())
    if len(ids) < 2:
        return []
    if reference_id is None or reference_id not in analyses:
        reference_id = ids[0]
    reference_lufs = analyses[reference_id]["features"].get("signal", {}).get("lufs")
    results: list[dict[str, Any]] = []
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            a = analyses[ids[i]]
            b = analyses[ids[j]]
            results.append(
                compare_recordings(
                    a["meta"], b["meta"], a["prepared"], b["prepared"], a["features"], b["features"],
                    reference_lufs=reference_lufs, settings=settings,
                )
            )
    return results


def distance_matrix(pair_results: list[dict[str, Any]], ids: list[str]) -> list[list[float | None]]:
    """Symmetric matrix of the unitless composite distance (lower = closer)."""
    n = len(ids)
    index = {rid: i for i, rid in enumerate(ids)}
    matrix: list[list[float | None]] = [[0.0 if i == j else None for j in range(n)] for i in range(n)]
    for pair in pair_results:
        i = index.get(pair["a_id"])
        j = index.get(pair["b_id"])
        value = pair.get("composite_distance")
        if i is not None and j is not None:
            matrix[i][j] = value
            matrix[j][i] = value
    return matrix
