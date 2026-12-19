"""Plain-English interpretation with explicit uncertainty and limitations.

These heuristics highlight what is measurable and likely to be worth a
listening test.  They are not a substitute for a controlled listening test and
never claim that a measurable difference is necessarily audible.
"""

from __future__ import annotations

from typing import Any


def _fmt(value: float | None, digits: int = 1, unit: str = "") -> str:
    if value is None or value != value:
        return "unavailable"
    return f"{float(value):+.{digits}f}{unit}"


def _abs_fmt(value: float | None, digits: int = 1, unit: str = "") -> str:
    if value is None or value != value:
        return "unavailable"
    return f"{abs(float(value)):.{digits}f}{unit}"


def _num(value: float | None, digits: int = 2, unit: str = "") -> str:
    if value is None or value != value:
        return "unavailable"
    return f"{float(value):.{digits}f}{unit}"


def _dir(value: float, name_a: str, name_b: str) -> str:
    return f"{name_a} is higher than {name_b}" if value > 0 else f"{name_b} is higher than {name_a}"


def _band_name(band: dict[str, Any]) -> str:
    lo = band.get("lo_hz")
    hi = band.get("hi_hz")
    if lo is None or hi is None:
        return "band"
    if hi >= 1000:
        return f"{lo / 1000:.0f}-{hi / 1000:.0f} kHz" if lo >= 1000 else f"{lo:.0f} Hz-{hi / 1000:.0f} kHz"
    return f"{lo:.0f}-{hi:.0f} Hz"


def attach_pair_context(pair: dict[str, Any], analyses: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Attach per-recording warnings/context used by interpretation and reports."""
    out = dict(pair)
    a = analyses.get(pair.get("a_id", ""))
    b = analyses.get(pair.get("b_id", ""))
    if a and b:
        fa = a.get("features", {})
        fb = b.get("features", {})
        out["recording_warnings"] = {
            pair["a_name"]: list(fa.get("warnings", [])),
            pair["b_name"]: list(fb.get("warnings", [])),
        }
        out["stereo_mismatch"] = bool(fa.get("stereo", {}).get("available")) != bool(fb.get("stereo", {}).get("available"))
        sa = fa.get("signal", {})
        sb = fb.get("signal", {})
        out["sample_rate_mismatch"] = int(sa.get("sample_rate", 0)) != int(sb.get("sample_rate", 0)) or (
            int(a.get("prepared").info.get("original_sample_rate", 0)) != int(b.get("prepared").info.get("original_sample_rate", 0))
        )
        out["same_performance"] = bool(pair.get("alignment", {}).get("comparable_performance", False))
    return out


def interpret_pair(pair: dict[str, Any]) -> dict[str, Any]:
    a = pair["a_name"]
    b = pair["b_name"]
    findings: list[dict[str, Any]] = []
    warnings: list[str] = []
    alignment = pair.get("alignment", {})
    warnings.extend(pair.get("warnings", []))

    orig = pair["original"]
    matched = pair["matched"]

    # ---- output-level differences (original level) ----
    levels = orig["levels"]
    rms_diff = levels.get("rms_diff_db")
    if rms_diff is not None:
        likely = "Clear in a direct A/B; this is a level difference, not a tonal difference." if abs(rms_diff) >= 3.0 else (
            "Likely audible in a direct A/B as a small level difference; it is not itself a tonal difference." if abs(rms_diff) >= 1.0 else
            "Below about 1 dB; usually subtle in casual listening and unlikely to be a reliable level difference without level matching."
        )
        findings.append({
            "category": "Output level (original gain)",
            "what": "Overall RMS level changed",
            "amount": f"{_dir(rms_diff, a, b)} by {abs(rms_diff):.2f} dB (RMS); LUFS difference {_fmt(levels.get('lufs_diff_db'), 2, ' LU')}.",
            "which": a if rms_diff > 0 else b,
            "likely_audible": likely,
            "evidence": f"Original-level RMS: {a} {_num(levels.get('a_rms_dbfs'), 2, ' dBFS')}, {b} {_num(levels.get('b_rms_dbfs'), 2, ' dBFS')}; integrated LUFS {_num(levels.get('a_lufs'), 2)} vs {_num(levels.get('b_lufs'), 2)}.",
        })
    peak_diff = levels.get("peak_diff_db")
    if peak_diff is not None and abs(peak_diff) >= 1.0:
        findings.append({
            "category": "Peak level (original gain)",
            "what": "Peak level changed",
            "amount": f"{_dir(peak_diff, a, b)} by {abs(peak_diff):.2f} dBFS.",
            "which": a if peak_diff > 0 else b,
            "likely_audible": "Peak level affects headroom/clipping risk more than steady loudness; direct audibility depends on the performance and playback level.",
            "evidence": f"Peaks: {a} {_num(levels.get('a_peak_dbfs'), 2, ' dBFS')}, {b} {_num(levels.get('b_peak_dbfs'), 2, ' dBFS')}.",
        })

    # ---- loudness-matched tonal comparison ----
    tone = matched["tone"]
    shape = tone.get("spectral_shape_diff_db")
    if shape is not None:
        likely = (
            "Likely audible as a broad tonal/timbre difference in a direct A/B (heuristic; verify with a blind test)." if shape >= 3.0 else
            "May be audible as a modest timbre difference in a focused A/B; not guaranteed." if shape >= 1.5 else
            "Small on average; unlikely to be reliably audible by itself without focused A/B listening."
        )
        findings.append({
            "category": "Loudness-matched tonal balance",
            "what": "Spectral shape differs after loudness matching",
            "amount": f"Mean absolute spectral-shape difference {abs(shape):.2f} dB (60 Hz-12 kHz, level offset removed); log-spectral distance {_abs_fmt(tone.get('log_spectral_distance_db'), 2, ' dB')}.",
            "which": "Both recordings" if shape > 0 else "Neither (identical)",
            "likely_audible": likely,
            "evidence": f"Average spectra of the loudness-matched analysis copies, 60 Hz-12 kHz; shape difference removes the overall level offset so volume is not counted as tone.",
        })
    centroid_pct = tone.get("centroid_diff_pct")
    centroid_hz = tone.get("centroid_diff_hz")
    if centroid_pct is not None and abs(centroid_pct) >= 5.0:
        likely = (
            "Likely audible as brighter/darker timbre in direct A/B when the shift is this large, but brightness also depends on harmonic content and playing." if abs(centroid_pct) >= 15.0 else
            "Possibly audible as a subtle brightness difference; confirm by listening without knowing which is which."
        )
        findings.append({
            "category": "Tonal balance",
            "what": "Spectral centroid shifted",
            "amount": f"{_dir(centroid_hz or 0.0, a, b)} by {_abs_fmt(centroid_hz, 0, ' Hz')} ({_abs_fmt(centroid_pct, 1, '%')}); {'brighter' if centroid_pct > 0 else 'darker'} centroid in {a if centroid_pct > 0 else b}.",
            "which": a if centroid_pct > 0 else b,
            "likely_audible": likely,
            "evidence": "Spectral centroid is the power-weighted mean frequency of the average spectrum. It is a single-number descriptor, not a complete tone judgment.",
        })

    bands = tone.get("bands", []) or []
    notable_bands = [band for band in bands if band.get("diff_db") is not None and abs(float(band["diff_db"])) >= 1.5]
    notable_bands.sort(key=lambda band: abs(float(band["diff_db"])), reverse=True)
    for band in notable_bands[:3]:
        diff_db = float(band["diff_db"])
        rel_diff = band.get("diff_relative_pct")
        likely = (
            "Likely audible in this band during direct A/B, especially with sustained notes or noise-like content." if abs(diff_db) >= 3.0 else
            "Possibly audible in direct A/B within this band; band energy is only a cue, not proof."
        )
        findings.append({
            "category": "Frequency-band energy (loudness matched)",
            "what": f"Energy in {_band_name(band)} differs",
            "amount": f"{_dir(diff_db, a, b)} by {abs(diff_db):.2f} dB; relative-energy share difference {_fmt(rel_diff, 1, ' percentage points')}.",
            "which": a if diff_db > 0 else b,
            "likely_audible": likely,
            "evidence": f"Band power (loudness-matched): {a} {_num(band.get('a_power_dbfs'), 2, ' dBFS')} ({_num(band.get('a_relative_pct'), 1, '%')} of total) vs {b} {_num(band.get('b_power_dbfs'), 2, ' dBFS')} ({_num(band.get('b_relative_pct'), 1, '%')}).",
        })
    if not notable_bands and shape is not None:
        findings.append({
            "category": "Frequency-band energy (loudness matched)",
            "what": "No single guitar band differs by 1.5 dB or more",
            "amount": "All configured band differences are smaller than 1.5 dB.",
            "which": "Neither recording stands out in a single band",
            "likely_audible": "Small band differences are usually subtle; rely on a controlled A/B or ABX test before calling them audible.",
            "evidence": "Configured bands: " + ", ".join(_band_name(b) for b in bands) + ".",
        })

    # ---- distortion / noise / hum ----
    noise = matched["noise"]
    if noise.get("a_hum_prominence_db") is not None or noise.get("b_hum_prominence_db") is not None:
        pa = noise.get("a_hum_prominence_db")
        pb = noise.get("b_hum_prominence_db")
        mains = noise.get("mains_frequency_hz", 50.0)
        detected = [name for name, val in ((a, pa), (b, pb)) if val is not None and float(val) >= 6.0]
        if detected:
            findings.append({
                "category": "Noise and mains hum",
                "what": f"Mains-related peak near {mains:.0f} Hz",
                "amount": f"Hum prominence above adjacent sidebands: {a} {_fmt(pa, 1, ' dB')}, {b} {_fmt(pb, 1, ' dB')}; matched hum-band level difference {_fmt(noise.get('hum_diff_db'), 1, ' dB')}.",
                "which": ", ".join(detected),
                "likely_audible": "Hum can be audible in quiet passages or with gain; prominence ≥ 6 dB above local sidebands suggests a real tonal noise component, but audibility depends on playback gain and environment noise.",
                "evidence": f"Quiet-frame spectrum near {mains:.0f} Hz and harmonics, corrected for local sideband density; hum levels {a} {_fmt(noise.get('a_hum_dbfs'), 1, ' dBFS')}, {b} {_fmt(noise.get('b_hum_dbfs'), 1, ' dBFS')}.",
            })
    if noise.get("noise_floor_diff_db") is not None and abs(float(noise["noise_floor_diff_db"])) >= 2.0:
        findings.append({
            "category": "Noise floor / SNR",
            "what": "Noise floor differs after loudness matching",
            "amount": f"{_dir(float(noise['noise_floor_diff_db']), a, b)} by {abs(float(noise['noise_floor_diff_db'])):.2f} dB; SNR {a} {_fmt(noise.get('a_snr_db'), 1, ' dB')}, {b} {_fmt(noise.get('b_snr_db'), 1, ' dB')}.",
            "which": a if float(noise["noise_floor_diff_db"]) > 0 else b,
            "likely_audible": "Audibility depends strongly on listening gain and background noise; a higher noise floor can be apparent in quiet passages or under high gain.",
            "evidence": "Quiet-frame spectrum RMS calibrated in dBFS; SNR is active-frame RMS minus noise floor.",
        })

    # ---- attack / decay / dynamics ----
    env = matched["envelope"]
    if env.get("attack_time_diff_s") is not None and env.get("a_attack_time_s") and env.get("b_attack_time_s"):
        aa = float(env["a_attack_time_s"])
        bb = float(env["b_attack_time_s"])
        rel = abs(float(env["attack_time_diff_s"])) / max(aa, bb, 0.001) * 100.0
        if rel >= 25.0:
            findings.append({
                "category": "Attack / transient",
                "what": "Attack time differs",
                "amount": f"{a} {aa * 1000:.1f} ms vs {b} {bb * 1000:.1f} ms ({rel:.0f}% difference).",
                "which": a if float(env["attack_time_diff_s"]) < 0 else b,
                "likely_audible": "A 25%+ attack-time difference may change perceived pick attack on fast passages; this is a heuristic and depends on playing and gain.",
                "evidence": "Median 10%-90% amplitude rise of detected note events on the 10 ms frame envelope.",
            })
    if env.get("decay_time_diff_s") is not None and env.get("a_decay_time_s") and env.get("b_decay_time_s"):
        da = float(env["a_decay_time_s"])
        db = float(env["b_decay_time_s"])
        rel = abs(float(env["decay_time_diff_s"])) / max(da, db, 0.001) * 100.0
        if rel >= 25.0:
            findings.append({
                "category": "Decay / sustain",
                "what": "Decay time differs",
                "amount": f"{a} {da:.2f} s vs {b} {db:.2f} s (peak to -20 dB, {rel:.0f}% difference).",
                "which": a if float(env["decay_time_diff_s"]) > 0 else b,
                "likely_audible": "A 25%+ decay difference may be audible as a shorter/longer ringing note, especially on sustained plucks; player damping and string choice can dominate.",
                "evidence": "Median peak-to-(-20 dB) decay time of detected note events.",
            })

    # ---- harmonic / musical ----
    harmonic = matched["harmonic"]
    thd_diff = harmonic.get("thd_pct_diff")
    if thd_diff is not None and (abs(float(thd_diff)) >= 1.0):
        findings.append({
            "category": "Harmonic distortion (THD)",
            "what": "Estimated harmonic distortion differs",
            "amount": f"THD {a} {_fmt(harmonic.get('a_thd_pct'), 2, '%')} vs {b} {_fmt(harmonic.get('b_thd_pct'), 2, '%')} "
                      f"({_fmt(thd_diff, 2, ' percentage points')} A minus B); THD+N {a} {_fmt(harmonic.get('a_thd_plus_n_pct'), 1, '%')} "
                      f"vs {b} {_fmt(harmonic.get('b_thd_plus_n_pct'), 1, '%')}.",
            "which": a if float(thd_diff) > 0 else b,
            "likely_audible": "THD can influence perceived grit or cleanliness when it is clearly above the noise floor, but these average-PSD estimates include playing/spectral variation and are not proof of audible distortion. Confirm with a controlled listening test.",
            "evidence": "Average-PSD harmonic powers 2..N relative to the fundamental (THD), and all non-fundamental 20 Hz-20 kHz energy relative to the fundamental (THD+N); both are gain-match invariant.",
        })
    if harmonic.get("a_imd_measurable") or harmonic.get("b_imd_measurable"):
        findings.append({
            "category": "Intermodulation distortion (IMD, exploratory)",
            "what": "Two non-harmonic spectral peaks allowed an exploratory IMD estimate",
            "amount": f"IMD {a} {_fmt(harmonic.get('a_imd_pct'), 2, '%')} (tones {harmonic.get('a_imd_tones_hz')}) vs {b} "
                      f"{_fmt(harmonic.get('b_imd_pct'), 2, '%')} (tones {harmonic.get('b_imd_tones_hz')}); difference "
                      f"{_fmt(harmonic.get('imd_pct_diff'), 2, ' percentage points')}.",
            "which": ", ".join(name for name, ok in ((a, harmonic.get("a_imd_measurable")), (b, harmonic.get("b_imd_measurable"))) if ok),
            "likely_audible": "Only meaningful if both recordings contain a steady two-tone test. For chords or ordinary playing this is exploratory and does not establish IMD audibility.",
            "evidence": "Average-PSD power at 2f1-f2, 2f2-f1, f2-f1 and f1+f2 relative to the two strongest non-harmonic peaks; see the report's distortion table for definitions.",
        })
    if harmonic.get("f0_diff_cents") is not None and abs(float(harmonic["f0_diff_cents"])) >= 15.0:
        findings.append({
            "category": "Harmonic / pitch",
            "what": "Detected median pitch differs",
            "amount": f"{_abs_fmt(harmonic.get('f0_diff_cents'), 0, ' cents')} ({_fmt(harmonic.get('f0_a_hz'), 1, ' Hz')} vs {_fmt(harmonic.get('f0_b_hz'), 1, ' Hz')}).",
            "which": a if float(harmonic["f0_diff_cents"]) > 0 else b,
            "likely_audible": "A pitch difference above ~15 cents is usually audible as out-of-tune if both notes are heard together; if recordings are different performances, this may simply be a different note or tuning.",
            "evidence": "Median autocorrelation pitch over active frames; compare with the note list and recorded conditions.",
        })
    if harmonic.get("odd_even_diff_db") is not None and abs(float(harmonic["odd_even_diff_db"])) >= 1.5:
        findings.append({
            "category": "Harmonic structure",
            "what": "Odd/even harmonic balance differs",
            "amount": f"{_dir(float(harmonic['odd_even_diff_db']), a, b)} by {abs(float(harmonic['odd_even_diff_db'])):.2f} dB.",
            "which": a if float(harmonic["odd_even_diff_db"]) > 0 else b,
            "likely_audible": "Odd/even harmonic balance can influence perceived warmth/hollowness, but this summary does not establish audibility.",
            "evidence": "Power at harmonics 1,3,5,7,9 vs 2,4,6,8,10 relative to the detected f0; harmonic amplitudes are listed in the report.",
        })

    # ---- waveform alignment / performance note ----
    wave = orig["waveform"]
    corr = alignment.get("correlation")
    if alignment.get("comparable_performance"):
        findings.append({
            "category": "Performance alignment",
            "what": "Waveform cross-correlation found a comparable performance",
            "amount": f"Lag {_fmt(alignment.get('lag_s') * 1000.0 if alignment.get('lag_s') is not None else None, 1, ' ms')}; normalised waveform correlation {corr:.2f}." if corr is not None else "Comparable duration/performance.",
            "which": "Both recordings",
            "likely_audible": "Same-performance alignment lets waveform error be reported descriptively, but waveform error is still not a perceptual similarity score.",
            "evidence": f"Cross-correlation of the first {alignment.get('overlap_s', 0.0):.1f} s overlap at 8 kHz; duration ratio {alignment.get('duration_ratio', 0.0):.2f}.",
        })
    else:
        warnings.append(
            "Waveform alignment/performance check: " + (alignment.get("warning") or "recordings may be different performances; waveform error is descriptive only.")
        )

    # ---- confidence ----
    low_reasons: list[str] = []
    for label, rec_warnings in pair.get("recording_warnings", {}).items():
        for w in rec_warnings:
            if "No active audio" in w or "Clipping" in w or "No stable pitch" in w:
                low_reasons.append(f"{label}: {w}")
    if not alignment.get("comparable_performance"):
        low_reasons.append("waveform/performance comparability is low (tonal features are still reported, waveform error is not a similarity judgment)")
    if pair.get("stereo_mismatch"):
        warnings.append("One recording is stereo and the other is mono; stereo-only features are unavailable for the mono recording and mono/stereo summing can change the measured tone.")
    if pair.get("sample_rate_mismatch"):
        warnings.append("Source sample rates differ; both were resampled to the common analysis rate. This is disclosed and deterministic but may add small resampling differences.")
    confidence = "High" if not low_reasons else ("Medium" if len(low_reasons) <= 2 else "Low")
    if low_reasons:
        confidence_reason = "; ".join(low_reasons[:4])
    else:
        confidence_reason = "Both recordings had active audio, no clipping warning, stable measurement coverage, and comparable duration/performance for waveform checks."
    if not any(f["category"] == "Performance alignment" for f in findings):
        confidence = "Medium" if confidence == "High" else confidence

    top = findings[:4]
    summary = (
        f"{a} vs {b}: after loudness matching, spectral-shape difference is "
        f"{_abs_fmt(shape, 2, ' dB')} and centroid shift is {_abs_fmt(centroid_pct, 1, '%')}; "
        f"original RMS difference is {_fmt(rms_diff, 2, ' dB')}. "
        + ("Key cues: " + "; ".join(f["what"].lower() for f in top) + ". " if top else "")
        + f"Confidence: {confidence}. Measurements guide listening; they do not prove audibility."
    )
    return {
        "findings": findings,
        "warnings": warnings,
        "confidence": confidence,
        "confidence_reason": confidence_reason,
        "summary": summary,
        "limitations": [
            "Feature heuristics are descriptive; only a controlled blind/ABX listening test can establish audibility for a listener.",
            "Integrated loudness approximates BS.1770 gating with K-weighting; short (<0.5 s) or highly dynamic clips have higher uncertainty.",
            "Pitch, harmonic and note detection rely on autocorrelation/spectral peaks and can be confused by chords, distortion, fret noise or background noise.",
            "Loudness matching by a single gain preserves the recording's own spectral balance; it does not remove noise, hum or clipping.",
            "Stereo-only features require stereo files; mono files are labelled unavailable rather than guessed.",
            "DTW and composite distance are unitless descriptive distances, not percentages of audible similarity.",
            "The primary analysis copy has no denoise/EQ/compression/gate/AGC; optional filtered copies are never used for primary metrics.",
        ],
    }
