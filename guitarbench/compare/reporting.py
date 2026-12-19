"""HTML and PDF report generation for audio comparison projects."""

from __future__ import annotations

from base64 import b64encode
from datetime import datetime, timezone
from io import BytesIO
import html as html_lib
import math
import platform
import sys
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .comparison import distance_matrix
from .listening_tests import summarize_saved_trials
from .models import ANALYSIS_VERSION, ProjectState
from .perceptual_analysis import attach_pair_context, interpret_pair

PAPER_BG = "#fbf7ef"
INK = "#2d271f"
MUTED = "#6d6252"
GRID = "#ddd2bf"
COLOR_A = "#9a6b1f"
COLOR_B = "#2c6e9b"
COLOR_C = "#a04a3a"


def _esc(value: Any, digits: int = 2, unit: str = "") -> str:
    if value is None:
        return "unavailable"
    if isinstance(value, float):
        if not math.isfinite(value):
            return "unavailable"
        return html_lib.escape(f"{value:.{digits}f}{unit}")
    return html_lib.escape(str(value))


def _fmt(value: Any, digits: int = 2, unit: str = "") -> str:
    if value is None:
        return "unavailable"
    if isinstance(value, (int, float)):
        if not math.isfinite(float(value)):
            return "unavailable"
        return f"{float(value):.{digits}f}{unit}"
    return str(value)


def _signed(value: Any, digits: int = 2, unit: str = "") -> str:
    if value is None:
        return "unavailable"
    if isinstance(value, (int, float)) and math.isfinite(float(value)):
        return f"{float(value):+.{digits}f}{unit}"
    return str(value)


def _versions() -> dict[str, str]:
    versions = {
        "analysis_version": ANALYSIS_VERSION,
        "python": sys.version.split()[0],
        "numpy": getattr(np, "__version__", "unknown"),
        "platform": platform.platform(),
    }
    for name in ("soundfile", "reportlab", "PIL"):
        try:
            module = __import__(name)
            versions[name] = str(getattr(module, "__version__", "installed"))
        except Exception:
            versions[name] = "not installed"
    return versions


# ---------------------------------------------------------------------------
# Lightweight Pillow charts (work in both HTML and PDF)
# ---------------------------------------------------------------------------

def _font(size: int = 14) -> ImageFont.ImageFont:
    for candidate in ("C:/Windows/Fonts/arial.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(candidate, size)
        except Exception:
            pass
    return ImageFont.load_default()


def _new_chart(title: str, width: int = 940, height: int = 270) -> tuple[Image.Image, ImageDraw.ImageDraw, tuple[int, int, int, int]]:
    img = Image.new("RGB", (width, height), PAPER_BG)
    draw = ImageDraw.Draw(img)
    draw.rectangle((0, 0, width - 1, height - 1), outline=GRID)
    draw.text((14, 8), title, fill=INK, font=_font(17))
    box = (58, 42, width - 18, height - 34)
    draw.rectangle(box, outline=GRID)
    return img, draw, box


def _y_map(value: float, lo: float, hi: float, top: int, bottom: int) -> float:
    if hi <= lo:
        return (top + bottom) / 2.0
    return bottom - (value - lo) / (hi - lo) * (bottom - top)


def _legend(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int], names: tuple[str, str], colors: tuple[str, str]) -> None:
    x = box[2] - 230
    y = 14
    for name, color in zip(names, colors):
        draw.line((x, y + 9, x + 24, y + 9), fill=color, width=3)
        draw.text((x + 30, y), str(name)[:26], fill=INK, font=_font(12))
        x += 115
        y = 14 if x < box[2] - 160 else 30


def _waveform_png(pa: Any, pb: Any, names: tuple[str, str]) -> bytes:
    img, draw, box = _new_chart(f"Waveform overlay (original level): {names[0]} vs {names[1]}")
    left, top, right, bottom = box
    width = right - left
    for idx, (prep, color) in enumerate(((pa, COLOR_A), (pb, COLOR_B))):
        mono = np.asarray(prep.mono, dtype=np.float64)
        if len(mono) == 0:
            continue
        bins = max(1, int(width / 2))
        edges = np.linspace(0, len(mono), bins + 1, dtype=int)
        for i in range(bins):
            seg = mono[edges[i]:max(edges[i] + 1, edges[i + 1])]
            if len(seg) == 0:
                continue
            lo = float(np.min(seg))
            hi = float(np.max(seg))
            x = left + (i / max(1, bins - 1)) * width
            y_lo = _y_map(max(-1.0, min(1.0, lo)), -1.0, 1.0, top, bottom)
            y_hi = _y_map(max(-1.0, min(1.0, hi)), -1.0, 1.0, top, bottom)
            draw.line((x, y_hi, x, max(y_lo, y_hi + 0.5)), fill=color, width=1)
        dur = prep.duration_s
        draw.text((left, bottom + 6), "0 s", fill=MUTED, font=_font(11))
        draw.text((right - 58, bottom + 6), f"{dur:.1f} s", fill=MUTED, font=_font(11))
    draw.text((8, top + 10), "+1", fill=MUTED, font=_font(11))
    draw.text((8, bottom - 10), "-1", fill=MUTED, font=_font(11))
    _legend(draw, box, names, (COLOR_A, COLOR_B))
    buf = BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def _psd_on_log_grid(features: dict[str, Any], n: int = 320) -> tuple[np.ndarray, np.ndarray]:
    arrays = features.get("arrays", {})
    freqs = np.asarray(arrays.get("freqs_hz", []), dtype=np.float64)
    psd_db = np.asarray(arrays.get("psd_db", []), dtype=np.float64)
    grid = np.geomspace(20.0, 20000.0, n)
    if len(freqs) < 2 or len(psd_db) != len(freqs):
        return grid, np.full(n, np.nan)
    mask = (freqs > 0) & np.isfinite(psd_db)
    if np.sum(mask) < 2:
        return grid, np.full(n, np.nan)
    return grid, np.interp(np.log10(grid), np.log10(freqs[mask]), psd_db[mask])


def _spectrum_png(fa: dict[str, Any], fb: dict[str, Any], names: tuple[str, str]) -> bytes:
    img, draw, box = _new_chart(f"Average spectrum (original-level analysis copy): {names[0]} vs {names[1]}")
    left, top, right, bottom = box
    grid, a = _psd_on_log_grid(fa)
    _, b = _psd_on_log_grid(fb)
    valid = np.isfinite(a) & np.isfinite(b) & (grid >= 20.0) & (grid <= 20000.0)
    if np.any(valid):
        lo = float(np.percentile(np.concatenate([a[valid], b[valid]]), 2)) - 3.0
        hi = float(np.percentile(np.concatenate([a[valid], b[valid]]), 99)) + 3.0
        for freq in (50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000):
            x = left + (math.log10(freq) - math.log10(20.0)) / (math.log10(20000.0) - math.log10(20.0)) * (right - left)
            draw.line((x, top, x, bottom), fill="#eee5d5")
            draw.text((x - 14, bottom + 5), f"{freq:g}", fill=MUTED, font=_font(10))
        for curve, color in ((a, COLOR_A), (b, COLOR_B)):
            pts = []
            for x_freq, y_db in zip(grid, curve):
                if not math.isfinite(float(y_db)):
                    continue
                x = left + (math.log10(x_freq) - math.log10(20.0)) / (math.log10(20000.0) - math.log10(20.0)) * (right - left)
                y = _y_map(float(y_db), lo, hi, top, bottom)
                pts.append((x, y))
            if len(pts) > 1:
                draw.line(pts, fill=color, width=2)
        draw.text((8, top), f"{hi:.0f}", fill=MUTED, font=_font(11))
        draw.text((8, bottom - 10), f"{lo:.0f}", fill=MUTED, font=_font(11))
    draw.text((right - 150, bottom + 18), "frequency (Hz, log)", fill=MUTED, font=_font(11))
    _legend(draw, box, names, (COLOR_A, COLOR_B))
    buf = BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def _bands_png(pair: dict[str, Any]) -> bytes:
    names = (pair["a_name"], pair["b_name"])
    img, draw, box = _new_chart(f"Band energy difference after loudness matching ({names[0]} - {names[1]})")
    left, top, right, bottom = box
    bands = pair.get("matched", {}).get("tone", {}).get("bands", []) or []
    values = [band.get("diff_db") for band in bands]
    finite = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if not finite:
        draw.text((left + 20, top + 30), "Band differences unavailable.", fill=MUTED, font=_font(15))
    else:
        limit = max(3.0, max(abs(v) for v in finite) * 1.15)
        zero_y = _y_map(0.0, -limit, limit, top, bottom)
        draw.line((left, zero_y, right, zero_y), fill=INK, width=1)
        draw.text((8, _y_map(limit, -limit, limit, top, bottom)), f"+{limit:.1f}", fill=MUTED, font=_font(11))
        draw.text((8, _y_map(-limit, -limit, limit, top, bottom) - 12), f"-{limit:.1f}", fill=MUTED, font=_font(11))
        n = max(1, len(values))
        slot = (right - left) / n
        for i, (band, value) in enumerate(zip(bands, values)):
            cx = left + slot * (i + 0.5)
            label = f"{band.get('lo_hz', 0):.0f}-{band.get('hi_hz', 0):.0f}"
            draw.text((cx - 30, bottom + 5), label, fill=MUTED, font=_font(10))
            if value is None or not math.isfinite(float(value)):
                continue
            v = float(value)
            y = _y_map(v, -limit, limit, top, bottom)
            bar_w = min(34.0, slot * 0.5)
            color = COLOR_A if v >= 0 else COLOR_B
            draw.rectangle((cx - bar_w / 2, min(y, zero_y), cx + bar_w / 2, max(y, zero_y)), fill=color)
            draw.text((cx - 14, (y - 14) if v >= 0 else (y + 2)), f"{v:+.1f}", fill=INK, font=_font(11))
        draw.text((right - 150, 18), "dB difference", fill=MUTED, font=_font(11))
    buf = BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def _envelope_png(fa: dict[str, Any], fb: dict[str, Any], names: tuple[str, str]) -> bytes:
    img, draw, box = _new_chart(f"Short-time RMS envelope: {names[0]} vs {names[1]}")
    left, top, right, bottom = box
    curves = []
    for feat in (fa, fb):
        arrays = feat.get("arrays", {})
        t = np.asarray(arrays.get("env_times_s", []), dtype=np.float64)
        env = np.asarray(arrays.get("env_db", []), dtype=np.float64)
        curves.append((t, env))
    valid = [env[np.isfinite(env)] for _, env in curves if len(env)]
    if valid:
        allv = np.concatenate(valid)
        lo = float(np.percentile(allv, 2)) - 2.0
        hi = float(np.percentile(allv, 99)) + 2.0
        max_t = max((float(t[-1]) if len(t) else 0.0) for t, _ in curves) or 1.0
        for t, env in curves:
            if len(t) < 2:
                continue
            idx = np.linspace(0, len(t) - 1, min(len(t), 900)).round().astype(int)
            pts = []
            for i in idx:
                x = left + (float(t[i]) / max_t) * (right - left)
                y = _y_map(float(env[i]), lo, hi, top, bottom)
                pts.append((x, y))
            draw.line(pts, fill=COLOR_A if t is curves[0][0] else COLOR_B, width=2)
        draw.text((8, top), f"{hi:.0f}", fill=MUTED, font=_font(11))
        draw.text((8, bottom - 10), f"{lo:.0f}", fill=MUTED, font=_font(11))
        draw.text((left, bottom + 6), "0 s", fill=MUTED, font=_font(11))
        draw.text((right - 60, bottom + 6), f"{max_t:.1f} s", fill=MUTED, font=_font(11))
        draw.text((right - 150, bottom + 18), "time (s)", fill=MUTED, font=_font(11))
    _legend(draw, box, names, (COLOR_A, COLOR_B))
    buf = BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Structured report content
# ---------------------------------------------------------------------------

def _prepare(project: ProjectState, analyses: dict[str, dict[str, Any]], pair_results: list[dict[str, Any]]):
    pairs = [attach_pair_context(pair, analyses) for pair in pair_results]
    interpretations = []
    for pair in pairs:
        interp = interpret_pair(pair)
        interpretations.append({"pair": pair, "interpretation": interp})
    return pairs, interpretations


def _build_sections(
    project: ProjectState,
    analyses: dict[str, dict[str, Any]],
    pair_results: list[dict[str, Any]],
    listening_results: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    pairs, interpretations = _prepare(project, analyses, pair_results)
    ids = [r.id for r in project.recordings if r.id in analyses]
    name_by_id = {r.id: r.name for r in project.recordings}
    ref = project.reference()
    ref_name = ref.name if ref else "none"
    sections: list[dict[str, Any]] = []

    # 1. Recording metadata
    meta_rows = []
    meta_paras = []
    for rec in project.recordings:
        a = analyses.get(rec.id)
        meta_rows.append([
            rec.name,
            "yes" if rec.is_reference else "",
            rec.original_format or (a["prepared"].info.get("source_path", "").rsplit(".", 1)[-1].upper() if a else ""),
            str(rec.sample_rate),
            str(rec.channels),
            _fmt(rec.duration_s, 2),
            f"{rec.trim_start_s:.2f}-{_fmt(rec.trim_end_s, 2)}" if rec.trim_end_s is not None else f"{rec.trim_start_s:.2f}-end",
            f"{(rec.sha256 or '')[:16]}{'…' if len(rec.sha256 or '') > 16 else ''}",
        ])
        meta_paras.append(
            f"{rec.name}: {rec.description or 'no description provided'} | conditions: {rec.conditions or 'not specified'} | "
            f"source: {rec.source_path} | managed copy: {rec.stored_path or 'not copied'} | size: {rec.file_size} bytes."
        )
    sections.append({
        "title": "1. Recording metadata",
        "paragraphs": [
            f"Project: {project.name}. Reference recording: {ref_name}. {len(project.recordings)} recording(s) loaded. "
            "Original files are stored byte-for-byte in GuitarBench's managed originals folder and are never modified.",
            *meta_paras,
        ],
        "tables": [{
            "caption": "Loaded recordings",
            "headers": ["Recording", "Reference", "Format", "Original SR", "Ch", "Duration (s)", "Trim (s)", "SHA-256 prefix"],
            "rows": meta_rows,
        }],
    })

    # 2. Preprocessing
    settings = project.settings
    pre_rows = []
    for rec in project.recordings:
        a = analyses.get(rec.id)
        if not a:
            continue
        prep = a["prepared"]
        info = prep.info
        pre_rows.append([
            rec.name,
            f"{info.get('original_sample_rate')} -> {info.get('target_sample_rate')}",
            f"{info.get('trim_start_s', 0):.2f}-{info.get('trim_end_s', 0):.2f}",
            _fmt(info.get("dc_offset_max"), 5),
            _fmt(info.get("clipping_pct"), 4),
            _fmt(info.get("peak_dbfs"), 2),
            _fmt(info.get("rms_dbfs"), 2),
            _fmt(info.get("lufs"), 2),
            _fmt(prep.segmentation.get("silence_pct"), 1),
        ])
    sections.append({
        "title": "2. Preprocessing performed",
        "paragraphs": [
            "Pipeline: decode -> float64 -> record metadata -> measure DC offset -> remove DC in a separate analysis copy -> "
            "downmix to mono for mono-compatible features while keeping stereo for stereo-only features -> resample to common "
            f"{settings.target_sample_rate} Hz -> detect silence/active audio -> detect clipping -> detect onsets -> cross-correlate/align "
            "-> segment envelope -> create original-level analysis copy -> create loudness-matched analysis copy (gain to reference LUFS) -> "
            "optional filtered analysis copy only if requested.",
            "Primary analysis is never denoised, EQ'd, compressed, gated or AGC'd. Loudness matching is a single gain change to the "
            "reference's integrated LUFS and is reported separately from original-level results.",
            f"Settings: target sample rate {settings.target_sample_rate} Hz; mains {settings.mains_frequency:g} Hz; active threshold "
            f"{settings.active_threshold_db:g} dBFS; silence floor {settings.silence_floor_db:g} dBFS; frame {settings.frame_ms:g} ms, "
            f"hop {settings.hop_ms:g} ms; FFT {settings.fft_size}; max analysis frames {settings.max_analysis_frames}; "
            f"onset rise {settings.onset_rise_db:g} dB / min gap {settings.onset_min_gap_s:g} s; F0 search {settings.f0_min_hz:g}-"
            f"{settings.f0_max_hz:g} Hz; harmonics {settings.harmonic_count}; hum harmonics {settings.hum_harmonics_count}; "
            f"alignment min correlation {settings.alignment_min_correlation:.2f}; DTW max frames {settings.dtw_max_frames}; "
            f"optional high-pass {settings.highpass_hz:g} Hz, low-pass {settings.lowpass_hz:g} Hz; "
            f"guitar bands {', '.join(f'{b[0]:g}-{b[1]:g}' for b in settings.bands())} Hz.",
            "Resampler: linear interpolation. Loudness: K-weighted integrated LUFS with BS.1770-style gating (48 kHz coefficients, "
            "0.4 s blocks / 0.1 s hop).",
        ],
        "tables": [{
            "caption": "Per-recording analysis copies",
            "headers": ["Recording", "SR orig -> common", "Trim (s)", "DC max (FS)", "Clip %", "Peak dBFS", "RMS dBFS", "LUFS", "Silence %"],
            "rows": pre_rows,
        }],
    })

    # 3. Quality warnings
    warn_paras = []
    any_warn = False
    for rec in project.recordings:
        a = analyses.get(rec.id)
        if not a:
            continue
        for warning in a["prepared"].warnings:
            warn_paras.append(f"{rec.name}: {warning}")
            any_warn = True
    if not any_warn:
        warn_paras.append("No recording-quality warnings were raised by preprocessing for the analysed recordings.")
    sections.append({
        "title": "3. Recording quality warnings",
        "paragraphs": warn_paras,
        "tables": [],
    })

    # 4. Alignment
    align_rows = []
    for pair in pairs:
        al = pair.get("alignment", {})
        align_rows.append([
            f"{pair['a_name']} vs {pair['b_name']}",
            _signed((al.get("lag_s") or 0.0) * 1000.0, 1),
            _fmt(al.get("correlation"), 3),
            _fmt(al.get("overlap_s"), 2),
            _fmt(al.get("duration_ratio"), 2),
            "yes" if al.get("comparable_performance") else "no",
        ])
    sections.append({
        "title": "4. Alignment accuracy",
        "paragraphs": [
            "Cross-correlation is computed on up to the first 30 s of both mono signals at 8 kHz. Positive lag means recording B is "
            "delayed relative to A. 'Comparable' requires normalised correlation >= the configured minimum and duration ratio >= 0.75. "
            "If comparable is 'no', waveform error is descriptive only and is not used as a tonal similarity score.",
            *[p for p in [pair.get("alignment", {}).get("warning", "") for pair in pairs] if p],
        ],
        "tables": [{
            "caption": "Pairwise alignment",
            "headers": ["Pair", "Lag (ms)", "Correlation", "Overlap (s)", "Duration ratio", "Comparable?"],
            "rows": align_rows,
        }],
    })

    # 5. Original output-level differences
    level_rows = []
    for pair in pairs:
        lv = pair["original"]["levels"]
        level_rows.append([
            f"{pair['a_name']} vs {pair['b_name']}",
            f"{_fmt(lv.get('a_rms_dbfs'), 2)} / {_fmt(lv.get('b_rms_dbfs'), 2)}",
            _signed(lv.get("rms_diff_db"), 2),
            _signed(lv.get("peak_diff_db"), 2),
            f"{_fmt(lv.get('a_lufs'), 2)} / {_fmt(lv.get('b_lufs'), 2)}",
            _signed(lv.get("lufs_diff_db"), 2),
            _signed(lv.get("crest_diff_db"), 2),
            _signed(lv.get("dynamic_range_diff_db"), 2),
        ])
    sections.append({
        "title": "5. Original output-level differences (as recorded)",
        "paragraphs": [
            "These comparisons use the original-level analysis copies (trim/DC/resample only, no loudness matching). "
            "A volume difference is not a tonal difference.",
        ],
        "tables": [{
            "caption": "Original-level differences (A minus B)",
            "headers": ["Pair", "RMS A/B (dBFS)", "RMS diff (dB)", "Peak diff (dB)", "LUFS A/B", "LUFS diff", "Crest diff (dB)", "Dyn range diff (dB)"],
            "rows": level_rows,
        }],
    })

    # 6. Loudness-matched tonal comparison + charts
    tone_rows = []
    charts: list[dict[str, Any]] = []
    chart_pair_ids: set[tuple[str, str]] = set()
    ref_id = ref.id if ref else (ids[0] if ids else None)
    chart_pairs = [p for p in pairs if ref_id in (p["a_id"], p["b_id"])][:6]
    if not chart_pairs:
        chart_pairs = pairs[:3]
    for pair in chart_pairs:
        chart_pair_ids.add((pair["a_id"], pair["b_id"]))
        a = analyses[pair["a_id"]]
        b = analyses[pair["b_id"]]
        pair_names = (pair["a_name"], pair["b_name"])
        charts.extend([
            {"title": f"Waveform: {pair_names[0]} vs {pair_names[1]}", "png": _waveform_png(a["prepared"], b["prepared"], pair_names)},
            {"title": f"Spectrum: {pair_names[0]} vs {pair_names[1]}", "png": _spectrum_png(a["features"], b["features"], pair_names)},
            {"title": f"Loudness-matched band differences: {pair_names[0]} vs {pair_names[1]}", "png": _bands_png(pair)},
            {"title": f"RMS envelope: {pair_names[0]} vs {pair_names[1]}", "png": _envelope_png(a["features"], b["features"], pair_names)},
        ])
    for pair in pairs:
        tone = pair["matched"]["tone"]
        tone_rows.append([
            f"{pair['a_name']} vs {pair['b_name']}",
            _fmt(pair["matched"].get("target_lufs"), 2),
            f"{_signed(pair['matched'].get('gain_a_db'), 2)} / {_signed(pair['matched'].get('gain_b_db'), 2)}",
            _fmt(abs(tone.get("spectral_shape_diff_db")) if tone.get("spectral_shape_diff_db") is not None else None, 2),
            _signed(tone.get("log_spectral_distance_db"), 2),
            f"{_fmt(analyses[pair['a_id']]['features']['spectral'].get('centroid_hz'), 0)} / {_fmt(analyses[pair['b_id']]['features']['spectral'].get('centroid_hz'), 0)}",
            _signed(tone.get("centroid_diff_pct"), 1, "%"),
            _signed(tone.get("bandwidth_diff_hz"), 0),
        ])
    sections.append({
        "title": "6. Loudness-matched tonal comparison",
        "paragraphs": [
            "Each analysis copy is gain-matched to the reference recording's integrated LUFS before tonal comparison. "
            "The spectral-shape difference removes the remaining average level offset, so a recording is not called brighter/darker "
            "merely because it is louder. The raw log-spectral distance is also shown because it retains absolute level differences.",
            "Charts below use the original-level copies for waveform/spectrum/envelope shape; the band chart uses loudness-matched values.",
        ],
        "tables": [{
            "caption": "Loudness-matched tonal metrics",
            "headers": ["Pair", "Target LUFS", "Gain A/B (dB)", "Shape diff (dB)", "LSD (dB)", "Centroid A/B (Hz)", "Centroid diff %", "Bandwidth diff (Hz)"],
            "rows": tone_rows,
        }],
        "images": charts,
    })

    # 7. Frequency-band differences
    band_tables = []
    for pair in pairs:
        rows = []
        for band in pair["matched"]["tone"].get("bands", []) or []:
            rows.append([
                f"{band.get('lo_hz'):g}-{band.get('hi_hz'):g}",
                _fmt(band.get("a_power_dbfs"), 2),
                _fmt(band.get("a_relative_pct"), 2),
                _fmt(band.get("b_power_dbfs"), 2),
                _fmt(band.get("b_relative_pct"), 2),
                _signed(band.get("diff_db"), 2),
                _signed(band.get("diff_relative_pct"), 2),
            ])
        band_tables.append({
            "caption": f"{pair['a_name']} vs {pair['b_name']} (A minus B, loudness matched)",
            "headers": ["Band (Hz)", "A dBFS", "A rel %", "B dBFS", "B rel %", "Diff dB", "Diff rel % pts"],
            "rows": rows,
        })
    sections.append({
        "title": "7. Frequency-band differences (guitar bands)",
        "paragraphs": [
            "Absolute band power is calibrated in dBFS power for the loudness-matched copies. Relative energy is the percentage of "
            "total power in the configured 20 Hz-20 kHz band range. 'Diff rel % pts' is A relative percentage minus B relative percentage.",
        ],
        "tables": band_tables,
    })

    # 8. Harmonic differences
    harm_rows = []
    distortion_rows = []
    harm_amp_pairs: list[tuple[str, list[float | None]]] = []
    max_harm = 0
    for pair in pairs:
        h = pair["matched"]["harmonic"]
        harm_rows.append([
            f"{pair['a_name']} vs {pair['b_name']}",
            f"{_fmt(h.get('f0_a_hz'), 1)} / {_fmt(h.get('f0_b_hz'), 1)}",
            _signed(h.get("f0_diff_cents"), 0),
            _signed(h.get("hnr_diff_db"), 2),
            _signed(h.get("odd_even_diff_db"), 2),
            _signed(h.get("inharmonicity_diff_cents"), 1),
            _fmt(h.get("harmonic_rel_mean_abs_diff_db"), 2),
        ])
        distortion_rows.append([
            f"{pair['a_name']} vs {pair['b_name']}",
            f"{_fmt(h.get('a_thd_pct'), 2)} / {_fmt(h.get('b_thd_pct'), 2)}",
            _signed(h.get("thd_pct_diff"), 2),
            f"{_fmt(h.get('a_thd_plus_n_pct'), 2)} / {_fmt(h.get('b_thd_plus_n_pct'), 2)}",
            _signed(h.get("thd_plus_n_pct_diff"), 2),
            f"{_fmt(h.get('a_imd_pct'), 2)} / {_fmt(h.get('b_imd_pct'), 2)}" if (h.get("a_imd_measurable") or h.get("b_imd_measurable")) else "not measurable",
            f"{'yes' if h.get('a_imd_measurable') else 'no'} / {'yes' if h.get('b_imd_measurable') else 'no'}",
        ])
        d_harm = pair["matched"]["harmonic"].get("harmonic_rel_diff_db") or []
        if any(v is not None for v in d_harm):
            max_harm = max(max_harm, len(d_harm))
            harm_amp_pairs.append((f"{pair['a_name']} vs {pair['b_name']}", list(d_harm)))
    harm_amp_rows = []
    if max_harm > 1:
        for pair_label, diffs in harm_amp_pairs:
            row = [pair_label]
            for idx in range(1, max_harm):
                value = diffs[idx] if idx < len(diffs) else None
                row.append(_signed(value, 2))
            harm_amp_rows.append(row)
    sections.append({
        "title": "8. Harmonic differences",
        "paragraphs": [
            "F0 is the median autocorrelation pitch over active frames; HNR is harmonic-to-noise ratio from the same autocorrelation peak. "
            "Odd/even compares alternating harmonic powers up to the configured harmonic count. Inharmonicity is the mean absolute deviation "
            "of partial peaks 2-6 from exact integer multiples of F0. Harmonic amplitude differences compare harmonic levels relative to each "
            "recording's own fundamental. These estimates are unreliable for chords, heavy distortion or noisy clips.",
            "THD is the RMS sum of harmonics 2..N relative to the fundamental; THD+N is all non-fundamental energy in the 20 Hz-20 kHz band "
            "(including noise and inharmonic partials) relative to the fundamental. Both are derived from the average PSD and are invariant "
            "to a linear gain match. IMD is estimated only when two prominent non-harmonic peaks are present; it is an exploratory two-tone "
            "check (products 2f1-f2, 2f2-f1, f2-f1, f1+f2 relative to the two tones) and is not a valid distortion claim for chords or "
            "single-note playing. Values differ in percentage points (pp) where noted.",
        ],
        "tables": [
            {
                "caption": "Harmonic metrics (A minus B)",
                "headers": ["Pair", "F0 A/B (Hz)", "F0 diff (cents)", "HNR diff (dB)", "Odd/even diff (dB)", "Inharm. diff (cents)", "Mean |harm rel diff| (dB)"],
                "rows": harm_rows,
            },
            {
                "caption": "Distortion estimates (loudness-matched ratios, exploratory)",
                "headers": ["Pair", "THD A/B (%)", "THD diff (pp)", "THD+N A/B (%)", "THD+N diff (pp)", "IMD A/B (%)", "IMD measurable A/B"],
                "rows": distortion_rows,
            },
            *([{
                "caption": "Harmonic relative-amplitude differences (A minus B, dB relative to each recording's fundamental)",
                "headers": ["Pair", *[f"H{k} diff (dB)" for k in range(2, max_harm + 1)]],
                "rows": harm_amp_rows,
            }] if harm_amp_rows else []),
        ],
    })

    # 9. Attack / decay
    env_rows = []
    env_extra_rows = []
    for pair in pairs:
        e = pair["matched"]["envelope"]
        env_rows.append([
            f"{pair['a_name']} vs {pair['b_name']}",
            f"{_fmt(None if e.get('a_attack_time_s') is None else float(e['a_attack_time_s']) * 1000.0, 1)} / {_fmt(None if e.get('b_attack_time_s') is None else float(e['b_attack_time_s']) * 1000.0, 1)}",
            _signed(None if e.get("attack_time_diff_s") is None else float(e["attack_time_diff_s"]) * 1000.0, 1),
            f"{_fmt(e.get('a_decay_time_s'), 2)} / {_fmt(e.get('b_decay_time_s'), 2)}",
            f"{_fmt(e.get('a_sustain_duration_s'), 2)} / {_fmt(e.get('b_sustain_duration_s'), 2)}",
            _signed(e.get("transient_diff_db"), 2),
        ])
        env_extra_rows.append([
            f"{pair['a_name']} vs {pair['b_name']}",
            f"{_fmt(e.get('a_attack_slope_db_s'), 1)} / {_fmt(e.get('b_attack_slope_db_s'), 1)}",
            f"{_fmt(e.get('a_decay_rate_db_s'), 1)} / {_fmt(e.get('b_decay_rate_db_s'), 1)}",
            f"{_fmt(e.get('a_sustain_level_db'), 2)} / {_fmt(e.get('b_sustain_level_db'), 2)}",
            f"{_fmt(e.get('a_release_time_s'), 2)} / {_fmt(e.get('b_release_time_s'), 2)}",
            _signed(e.get("sustain_level_diff_db"), 2),
            _signed(e.get("sustain_duration_diff_s"), 2),
        ])
    sections.append({
        "title": "9. Attack and decay differences",
        "paragraphs": [
            "Envelope metrics are medians across detected note events on the 20 ms frame RMS envelope (10 ms hop). "
            "Attack is the 10%-90% amplitude rise; decay is peak to -20 dB; sustain is the time above peak-12 dB; release runs "
            "from the -20 dB point to the event end (bounded by the next onset or a quiet gap). The largest detected note's relative "
            "decay curve is stored in the feature data for per-note inspection. Missing values mean the event shape was not measurable "
            "on that recording.",
            "Sustain level is an absolute dBFS level and therefore shifts with gain matching; attack/decay/release times and slopes "
            "are gain-invariant descriptors. Differences do not by themselves prove audible attack or decay differences.",
        ],
        "tables": [
            {
                "caption": "Envelope metrics (A / B and A minus B)",
                "headers": ["Pair", "Attack A/B (ms)", "Attack diff (ms)", "Decay A/B (s)", "Sustain A/B (s)", "Transient diff (dB)"],
                "rows": env_rows,
            },
            {
                "caption": "Additional envelope metrics (A / B, loudness matched)",
                "headers": ["Pair", "Attack slope A/B (dB/s)", "Decay rate A/B (dB/s)", "Sustain level A/B (dBFS)", "Release A/B (s)", "Sustain level diff (dB)", "Sustain dur. diff (s)"],
                "rows": env_extra_rows,
            },
        ],
    })

    # 10. Noise and hum
    noise_rows = []
    broadband_rows = []
    for pair in pairs:
        n = pair["matched"]["noise"]
        noise_rows.append([
            f"{pair['a_name']} vs {pair['b_name']}",
            f"{_fmt(n.get('a_noise_floor_dbfs'), 2)} / {_fmt(n.get('b_noise_floor_dbfs'), 2)}",
            _signed(n.get("noise_floor_diff_db"), 2),
            f"{_fmt(n.get('a_snr_db'), 2)} / {_fmt(n.get('b_snr_db'), 2)}",
            f"{_fmt(n.get('a_hum_dbfs'), 2)} / {_fmt(n.get('b_hum_dbfs'), 2)}",
            f"{_fmt(n.get('a_hum_prominence_db'), 2)} / {_fmt(n.get('b_hum_prominence_db'), 2)}",
            _signed(n.get("hum_diff_db"), 2),
        ])
        broadband_rows.append([
            f"{pair['a_name']} vs {pair['b_name']}",
            f"{_fmt(n.get('a_broadband_noise_dbfs'), 2)} / {_fmt(n.get('b_broadband_noise_dbfs'), 2)}",
            _signed(n.get("broadband_noise_diff_db"), 2),
            _signed(n.get("snr_diff_db"), 2),
        ])
    sections.append({
        "title": "10. Noise and hum comparison",
        "paragraphs": [
            f"Mains hum is evaluated at the configured {settings.mains_frequency:g} Hz fundamental and harmonics 2-{settings.hum_harmonics_count} "
            "on quiet frames. Hum prominence is the hum-band mean power density minus the density in adjacent 5-25 Hz sidebands, so a "
            "broadband noise floor alone does not masquerade as a hum peak. Noise/hum values are loudness-matched absolute dBFS; SNR is "
            "unchanged by a linear gain match.",
            "Broadband noise is the quiet-frame spectrum with narrow bands (5 Hz or wider) around the configured mains harmonics removed, "
            "so tonal mains hum is not counted as broadband noise. The noise-floor column above includes those hum bands.",
        ],
        "tables": [
            {
                "caption": "Noise and hum (loudness matched, A / B)",
                "headers": ["Pair", "Noise floor A/B (dBFS)", "Noise diff (dB)", "SNR A/B (dB)", "Hum A/B (dBFS)", "Hum prom. A/B (dB)", "Hum diff (dB)"],
                "rows": noise_rows,
            },
            {
                "caption": "Broadband noise (quiet-frame spectrum excluding narrow mains bands)",
                "headers": ["Pair", "Broadband A/B (dBFS)", "Broadband diff (dB)", "SNR diff (dB)"],
                "rows": broadband_rows,
            },
        ],
    })

    # 11. Musical features
    mus_rows = []
    stereo_rows = []
    for rec in project.recordings:
        a = analyses.get(rec.id)
        if not a:
            continue
        feats = a["features"]
        mu = feats["musical"]
        harm = feats["harmonic"]
        env = feats["envelope"]
        st = feats.get("stereo", {})
        if st.get("available"):
            stereo_rows.append([
                rec.name, "stereo",
                _signed(st.get("channel_balance_db"), 2),
                _fmt(st.get("correlation"), 3),
                _fmt(st.get("phase_difference_deg"), 1),
                f"{_fmt(st.get('mid_energy_dbfs'), 1)} / {_fmt(st.get('side_energy_dbfs'), 1)}",
                _fmt(st.get("side_energy_pct"), 2),
                _fmt(st.get("stereo_width"), 3),
                _fmt(st.get("mono_sum_loss_db"), 2),
            ])
        else:
            stereo_rows.append([rec.name, "mono / unavailable", "—", "—", "—", "—", "—", "—", "—", st.get("reason") or "stereo-only features unavailable"])
        vib = "unavailable"
        if mu.get("vibrato_rate_hz") is not None and mu.get("vibrato_depth_cents") is not None:
            vib = f"{mu['vibrato_rate_hz']:.2f} Hz / {mu['vibrato_depth_cents']:.1f} cents"
        notes = mu.get("notes_detected") or []
        note_text = ", ".join(f"{n.get('note')} @ {n.get('onset_s'):.2f}s" for n in notes[:6])
        if len(notes) > 6:
            note_text += f", +{len(notes) - 6} more"
        mus_rows.append([
            rec.name,
            _fmt(harm.get("f0_hz"), 2),
            _fmt(mu.get("pitch_stability_cents"), 1),
            vib,
            f"{len(notes)}: {note_text}" if notes else "none detected",
            _fmt(mu.get("note_attack_consistency_db"), 2),
            _fmt(mu.get("sustain_duration_s"), 2),
            _fmt(mu.get("decay_rate_db_s"), 1),
        ])
    sections.append({
        "title": "11. Musical feature comparison",
        "paragraphs": [
            "Pitch is the median autocorrelation F0; pitch stability is the standard deviation in cents of voiced frames. "
            "Vibrato is an exploratory estimate from the detrended F0 contour in the 3-9 Hz band; treat it as uncertain on short or "
            "noisy clips. String-to-string consistency requires isolated-string recordings and is not guessed here.",
            "Stereo-only descriptors are measured on stereo files and reported per recording only; mono files are marked unavailable. "
            "Pairwise tonal comparisons use the mono-compatible analysis path so mono and stereo files can still be compared, but "
            "that does not preserve channel balance or width as a pairwise claim.",
        ],
        "tables": [
            {
                "caption": "Musical features per recording",
                "headers": ["Recording", "Pitch (Hz)", "Pitch stab. (cents)", "Vibrato rate / depth", "Notes", "Attack consistency (dB)", "Sustain (s)", "Decay rate (dB/s)"],
                "rows": mus_rows,
            },
            {
                "caption": "Stereo features per recording (descriptive; mono files marked unavailable)",
                "headers": ["Recording", "Layout", "Balance L-R (dB, + = left louder)", "L/R corr", "Phase diff (deg)", "M/S energy (dBFS)", "Side energy %", "Width (side/mid)", "Mono-sum factor (dB)"],
                "rows": stereo_rows,
            },
        ],
    })

    # 12. Similarity measurements
    sim_rows = []
    wave_error_rows = []
    for pair in pairs:
        m = pair["matched"]
        sim_rows.append([
            f"{pair['a_name']} vs {pair['b_name']}",
            _fmt(pair.get("composite_distance"), 3),
            _fmt(m.get("chroma_similarity"), 3),
            _fmt(m.get("mfcc_distance"), 3),
            _fmt(m.get("dtw_distance"), 3),
            _fmt(pair["original"]["waveform"].get("correlation"), 3),
            "yes" if pair["original"]["waveform"].get("meaningful_for_similarity") else "no (descriptive only)",
        ])
        wo = pair["original"]["waveform"]
        wm = m["waveform"]
        wave_error_rows.append([
            f"{pair['a_name']} vs {pair['b_name']}",
            _fmt(wo.get("mae_dbfs"), 2),
            _fmt(wo.get("rmse_dbfs"), 2),
            _fmt(wm.get("mae_dbfs"), 2),
            _fmt(wm.get("rmse_dbfs"), 2),
            "yes" if wo.get("meaningful_for_similarity") else "no (descriptive only)",
            _fmt((pair.get("alignment", {}).get("lag_s") or 0.0) * 1000.0, 1),
            _fmt(pair.get("alignment", {}).get("correlation"), 3),
        ])
    matrix = distance_matrix(pairs, ids)
    heat_rows = []
    for i, rid in enumerate(ids):
        row = [name_by_id.get(rid, rid)]
        for j, _ in enumerate(ids):
            row.append("—" if matrix[i][j] is None else f"{matrix[i][j]:.3f}")
        heat_rows.append(row)
    sections.append({
        "title": "12. Similarity measurements",
        "paragraphs": [
            "The composite distance, MFCC distance and DTW distance are unitless descriptive distances (lower = closer), NOT similarity "
            "percentages. The composite distance combines spectral-shape difference, centroid shift, MFCC distance, chroma cosine distance, "
            "mean band difference and attack-time difference after loudness matching; individual components are reported above so the "
            "score is not a black box. Chroma similarity is a cosine similarity between 12-bin pitch-class energy profiles (1 = identical "
            "distribution, 0 = unrelated), not a probability of audible similarity. Waveform correlation is only meaningful when the "
            "alignment check says the recordings contain a comparable performance.",
            f"DTW distance compares per-frame relative band-energy trajectories (row-mean removed, up to {settings.dtw_max_frames} active frames), so it focuses "
            "on spectral shape over time rather than loudness.",
        ],
        "tables": [
            {
                "caption": "Similarity descriptors (loudness-matched unless noted)",
                "headers": ["Pair", "Composite distance", "Chroma cosine", "MFCC distance", "DTW distance", "Waveform corr (orig)", "Waveform error meaningful?"],
                "rows": sim_rows,
            },
            {
                "caption": "Waveform error metrics on aligned overlap (descriptive only unless comparability says yes)",
                "headers": ["Pair", "Orig. MAE (dBFS amplitude)", "Orig. RMSE (dBFS amplitude)", "Matched MAE (dBFS amplitude)", "Matched RMSE (dBFS amplitude)", "Meaningful?", "Lag (ms)", "Alignment corr"],
                "rows": wave_error_rows,
            },
            {
                "caption": "Pairwise composite-distance matrix (unitless; lower = closer)",
                "headers": ["Recording", *[name_by_id.get(rid, rid) for rid in ids]],
                "rows": heat_rows,
                "heatmap": True,
            },
        ],
    })

    # 13. Listening tests
    summaries = summarize_saved_trials(listening_results)
    listen_rows = []
    for item in summaries:
        if item["test_type"] == "ABX":
            outcome = f"{item.get('correct', 0)} / {item.get('trials', 0)} correct"
            pct = _fmt(item.get("detection_pct"), 1, "%")
        else:
            outcome = f"pref A {item.get('preferred_a', 0)} / B {item.get('preferred_b', 0)}"
            pct = f"A {_fmt(item.get('preference_pct_a'), 1, '%')} / B {_fmt(item.get('preference_pct_b'), 1, '%')}"
        listen_rows.append([
            f"{name_by_id.get(item.get('a_id'), item.get('a_id'))} vs {name_by_id.get(item.get('b_id'), item.get('b_id'))}",
            "loudness-matched" if item.get("mode") == "matched" else "original-level",
            "ABX" if item.get("test_type") == "ABX" else "blind A/B preference",
            str(item.get("trials", 0)),
            outcome,
            pct,
            _fmt(item.get("mean_confidence"), 2),
            _fmt(item.get("p_value_two_sided"), 4),
        ])
    listen_paras = []
    if not listen_rows:
        listen_paras.append("No listening tests were performed for this project. The report therefore makes no listening-based claims.")
    else:
        listen_paras.append("Original-level and loudness-matched listening tests are kept separate and are never pooled. "
                            "ABX detection percentage is correct answers / trials; the two-sided p-value is an exact binomial test "
                            "against chance (0.5) for ABX or a two-sided preference split for blind A/B. Small trial counts have low power.")
        for item in summaries:
            if item["test_type"] == "ABX":
                listen_paras.append(
                    f"ABX ({'loudness-matched' if item['mode'] == 'matched' else 'original-level'}) "
                    f"{name_by_id.get(item['a_id'], item['a_id'])} vs {name_by_id.get(item['b_id'], item['b_id'])}: "
                    f"{item.get('correct', 0)}/{item.get('trials', 0)} correct ({_fmt(item.get('detection_pct'), 1, '%')}), "
                    f"p = {_fmt(item.get('p_value_two_sided'), 4)}, mean confidence {_fmt(item.get('mean_confidence'), 2)}."
                )
            else:
                listen_paras.append(
                    f"Blind A/B preference ({'loudness-matched' if item['mode'] == 'matched' else 'original-level'}) "
                    f"{name_by_id.get(item['a_id'], item['a_id'])} vs {name_by_id.get(item['b_id'], item['b_id'])}: "
                    f"A {item.get('preferred_a', 0)}, B {item.get('preferred_b', 0)}, p = {_fmt(item.get('p_value_two_sided'), 4)}."
                )
    sections.append({
        "title": "13. Listening-test results",
        "paragraphs": listen_paras,
        "tables": [{
            "caption": "Listening-test summary",
            "headers": ["Pair", "Playback mode", "Test", "Trials", "Outcome", "Detection / preference", "Mean confidence", "p (two-sided)"],
            "rows": listen_rows,
        }] if listen_rows else [],
    })

    # 14. Plain-English interpretation
    interp_paras = []
    finding_blocks = []
    conf_rows = []
    for item in interpretations:
        pair = item["pair"]
        interp = item["interpretation"]
        interp_paras.append(f"{pair['a_name']} vs {pair['b_name']}: {interp['summary']}")
        finding_blocks.append({
            "pair": f"{pair['a_name']} vs {pair['b_name']}",
            "findings": interp["findings"],
            "warnings": interp["warnings"],
        })
        conf_rows.append([
            f"{pair['a_name']} vs {pair['b_name']}",
            interp["confidence"],
            interp["confidence_reason"],
        ])
    sections.append({
        "title": "14. Plain-English interpretation",
        "paragraphs": [
            "Each finding states what changed, by how much, in which recording, whether it is likely to be audible (a heuristic, not a "
            "proof), and the evidence supporting that statement. Always confirm audible differences with the listening tests.",
            *interp_paras,
        ],
        "findings": finding_blocks,
        "tables": [{
            "caption": "Confidence by pair",
            "headers": ["Pair", "Confidence", "Reason"],
            "rows": conf_rows,
        }],
    })

    # 15. Limitations and confidence
    limitations: list[str] = []
    for item in interpretations:
        limitations.extend(item["interpretation"]["limitations"])
        break
    if not limitations:
        limitations = [
            "No pairwise interpretation was generated; load at least two recordings and run comparison.",
        ]
    sections.append({
        "title": "15. Limitations and confidence level",
        "paragraphs": [
            "Confidence is not a probability that a difference is audible. It reflects recording quality, alignment/performance "
            "comparability and measurement coverage. Interpret the measurements together with the listening-test results.",
            *["• " + lim for lim in limitations],
        ],
        "tables": [{
            "caption": "Pairwise confidence",
            "headers": ["Pair", "Confidence", "Reason"],
            "rows": conf_rows,
        }],
    })
    return sections


# ---------------------------------------------------------------------------
# HTML rendering
# ---------------------------------------------------------------------------

def generate_html(
    project: ProjectState,
    analyses: dict[str, dict[str, Any]],
    pair_results: list[dict[str, Any]],
    listening_results: list[dict[str, Any]] | None = None,
    output_path: str | None = None,
) -> str:
    sections = _build_sections(project, analyses, pair_results, list(listening_results or []))
    versions = _versions()
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    css = """
    body { font-family: Segoe UI, Arial, sans-serif; color: #2d271f; background: #f3ede1; margin: 0; line-height: 1.45; }
    main { max-width: 1180px; margin: 24px auto; background: #fbf7ef; padding: 30px 36px; border: 1px solid #ddd2bf; }
    h1 { margin: 0 0 4px; font-size: 28px; } h2 { margin-top: 30px; font-size: 21px; border-bottom: 2px solid #d9a64d; padding-bottom: 4px; }
    h3 { margin: 22px 0 6px; font-size: 16px; } p { margin: 7px 0; } .meta { color: #6d6252; font-size: 13px; }
    table { border-collapse: collapse; width: 100%; margin: 10px 0 18px; font-size: 12.5px; }
    th { background: #2d271f; color: #fbf7ef; text-align: left; padding: 7px 8px; font-weight: 600; }
    td { border: 1px solid #ddd2bf; padding: 6px 8px; vertical-align: top; } tr:nth-child(even) td { background: #f5eee1; }
    caption { text-align: left; font-weight: 600; margin: 10px 0 4px; }
    .finding { border-left: 4px solid #d9a64d; background: #f5eee1; padding: 10px 14px; margin: 9px 0; }
    .finding h4 { margin: 0 0 4px; font-size: 14px; } .finding p { margin: 3px 0; font-size: 13px; }
    .warn { color: #8a3f2f; } .chart { margin: 12px 0; } .chart img { max-width: 100%; border: 1px solid #ddd2bf; }
    .heat td { text-align: center; } .heat td:first-child { text-align: left; }
    code { background: #f0e8d8; padding: 1px 4px; }
    @media print { main { margin: 0; border: none; max-width: none; } body { background: white; } }
    """
    parts: list[str] = [
        "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>",
        f"<title>{html_lib.escape(project.name)} — GuitarBench audio comparison</title>",
        f"<style>{css}</style></head><body><main>",
        f"<h1>Audio comparison report</h1>",
        f"<p class='meta'><strong>{html_lib.escape(project.name)}</strong> · generated {now} · GuitarBench analysis v{ANALYSIS_VERSION}</p>",
        "<p class='meta'>Software: " + html_lib.escape(", ".join(f"{k}={v}" for k, v in versions.items())) + "</p>",
    ]
    heat_pairs = None
    for section in sections:
        parts.append(f"<h2>{html_lib.escape(section['title'])}</h2>")
        for para in section.get("paragraphs", []):
            cls = "warn" if ("warn" in para.lower() or "clipping" in para.lower()) else ""
            parts.append(f"<p class='{cls}'>{html_lib.escape(str(para))}</p>")
        for table in section.get("tables", []) or []:
            parts.append(f"<table><caption>{html_lib.escape(table.get('caption', ''))}</caption><thead><tr>")
            parts.extend(f"<th>{html_lib.escape(str(h))}</th>" for h in table["headers"])
            parts.append("</tr></thead><tbody>")
            is_heat = bool(table.get("heatmap"))
            rows = table["rows"]
            if is_heat and rows:
                # rows[0][0] is a label; find numeric max for shading.
                nums = []
                for row in rows:
                    for cell in row[1:]:
                        try:
                            nums.append(float(cell))
                        except (TypeError, ValueError):
                            pass
                max_num = max(nums) if nums else 1.0
                for row in rows:
                    parts.append("<tr>")
                    parts.append(f"<td>{html_lib.escape(str(row[0]))}</td>")
                    for cell in row[1:]:
                        try:
                            v = float(cell)
                            intensity = min(0.75, 0.10 + 0.65 * (v / max(max_num, 1e-9)))
                            bg = f"rgba(44,110,155,{intensity:.2f})"
                            parts.append(f"<td style='background:{bg}'>{html_lib.escape(str(cell))}</td>")
                        except (TypeError, ValueError):
                            parts.append(f"<td>{html_lib.escape(str(cell))}</td>")
                    parts.append("</tr>")
            else:
                for row in rows:
                    parts.append("<tr>" + "".join(f"<td>{html_lib.escape(str(cell))}</td>" for cell in row) + "</tr>")
            parts.append("</tbody></table>")
        for block in section.get("findings", []) or []:
            parts.append(f"<h3>{html_lib.escape(block['pair'])}</h3>")
            for warning in block.get("warnings", []):
                parts.append(f"<p class='warn'>Warning: {html_lib.escape(str(warning))}</p>")
            for finding in block.get("findings", []):
                parts.append("<div class='finding'>")
                parts.append(f"<h4>{html_lib.escape(finding['category'])} — {html_lib.escape(finding['what'])}</h4>")
                parts.append(f"<p><strong>By how much:</strong> {html_lib.escape(finding['amount'])}</p>")
                parts.append(f"<p><strong>In which recording:</strong> {html_lib.escape(finding['which'])}</p>")
                parts.append(f"<p><strong>Likely audible?</strong> {html_lib.escape(finding['likely_audible'])}</p>")
                parts.append(f"<p><strong>Evidence:</strong> {html_lib.escape(finding['evidence'])}</p></div>")
        for image in section.get("images", []) or []:
            b64 = b64encode(image["png"]).decode("ascii")
            parts.append(f"<div class='chart'><img alt='{html_lib.escape(image['title'])}' src='data:image/png;base64,{b64}'></div>")
    parts.append("</main></body></html>")
    document = "\n".join(parts)
    if output_path:
        from pathlib import Path
        Path(output_path).write_text(document, encoding="utf-8")
    return document


# ---------------------------------------------------------------------------
# PDF rendering
# ---------------------------------------------------------------------------

def _pdf_paragraph(text: str, style: Any) -> Any:
    from reportlab.platypus import Paragraph
    safe = "<br/>".join(html_lib.escape(line) for line in str(text).splitlines())
    return Paragraph(safe, style)


def generate_pdf(
    project: ProjectState,
    analyses: dict[str, dict[str, Any]],
    pair_results: list[dict[str, Any]],
    listening_results: list[dict[str, Any]] | None = None,
    output_path: str = "audio_comparison_report.pdf",
) -> str:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4, landscape
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.platypus import Image as RLImage, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    base_font = "Helvetica"
    for candidate in ("C:/Windows/Fonts/arial.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        try:
            if __import__("os").path.exists(candidate):
                pdfmetrics.registerFont(TTFont("GBSans", candidate))
                base_font = "GBSans"
                break
        except Exception:
            pass

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle("GBTitle", parent=styles["Title"], fontName=base_font, fontSize=20, leading=24, textColor=colors.HexColor(INK), spaceAfter=4)
    meta_style = ParagraphStyle("GBMeta", parent=styles["Normal"], fontName=base_font, fontSize=8, leading=11, textColor=colors.HexColor(MUTED))
    h2_style = ParagraphStyle("GBH2", parent=styles["Heading2"], fontName=base_font, fontSize=13, leading=16, textColor=colors.HexColor(INK), spaceBefore=10, spaceAfter=5)
    h3_style = ParagraphStyle("GBH3", parent=styles["Heading3"], fontName=base_font, fontSize=10.5, leading=13, textColor=colors.HexColor(INK), spaceBefore=8, spaceAfter=3)
    body_style = ParagraphStyle("GBBody", parent=styles["Normal"], fontName=base_font, fontSize=8.5, leading=11.5, textColor=colors.HexColor(INK), spaceAfter=4)
    cell_style = ParagraphStyle("GBCell", parent=styles["Normal"], fontName=base_font, fontSize=6.8, leading=8.4, textColor=colors.HexColor(INK))
    head_style = ParagraphStyle("GBHead", parent=styles["Normal"], fontName=base_font, fontSize=7.0, leading=8.6, textColor=colors.white)
    caption_style = ParagraphStyle("GBCaption", parent=styles["Normal"], fontName=base_font, fontSize=8.5, leading=11, textColor=colors.HexColor(MUTED), spaceBefore=4, spaceAfter=2)

    sections = _build_sections(project, analyses, pair_results, list(listening_results or []))
    versions = _versions()
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    doc = SimpleDocTemplate(
        str(output_path), pagesize=landscape(A4),
        leftMargin=12 * mm, rightMargin=12 * mm, topMargin=12 * mm, bottomMargin=12 * mm,
        title=f"{project.name} — GuitarBench audio comparison",
    )
    usable_width = doc.width
    story: list[Any] = [
        _pdf_paragraph("Audio comparison report", title_style),
        _pdf_paragraph(f"{project.name} — generated {now} — GuitarBench analysis v{ANALYSIS_VERSION}", meta_style),
        _pdf_paragraph("Software: " + ", ".join(f"{k}={v}" for k, v in versions.items()), meta_style),
        Spacer(1, 6),
    ]

    for section in sections:
        story.append(_pdf_paragraph(section["title"], h2_style))
        for para in section.get("paragraphs", []):
            story.append(_pdf_paragraph(str(para), body_style))
        for table in section.get("tables", []) or []:
            story.append(_pdf_paragraph(table.get("caption", ""), caption_style))
            headers = [str(h) for h in table["headers"]]
            rows = [list(map(str, row)) for row in table["rows"]]
            ncols = len(headers)
            if ncols == 0:
                continue
            # Weighted widths: short columns get less, long text columns more.
            weights = []
            for c in range(ncols):
                lens = [len(headers[c])] + [len(row[c]) for row in rows[:20]]
                weights.append(max(8.0, min(32.0, sum(lens) / max(1, len(lens)))))
            total_w = sum(weights)
            col_widths = [usable_width * w / total_w for w in weights]
            pdf_rows = [[Paragraph(html_lib.escape(h), head_style) for h in headers]]
            for row in rows:
                pdf_rows.append([Paragraph(html_lib.escape(cell), cell_style) for cell in row])
            tbl = Table(pdf_rows, colWidths=col_widths, repeatRows=1)
            tbl.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(INK)),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor(GRID)),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.HexColor(PAPER_BG), colors.HexColor("#f3ebdd")]),
                ("LEFTPADDING", (0, 0), (-1, -1), 3),
                ("RIGHTPADDING", (0, 0), (-1, -1), 3),
                ("TOPPADDING", (0, 0), (-1, -1), 2.5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
            ]))
            if table.get("heatmap") and len(rows) > 1:
                nums = []
                for row in table["rows"]:
                    for cell in row[1:]:
                        try:
                            nums.append(float(cell))
                        except (TypeError, ValueError):
                            pass
                max_num = max(nums) if nums else 1.0
                for r_idx, row in enumerate(table["rows"], start=1):
                    for c_idx, cell in enumerate(row[1:], start=1):
                        try:
                            v = float(cell)
                            intensity = min(0.75, 0.10 + 0.65 * (v / max(max_num, 1e-9)))
                            tbl.setStyle(TableStyle([("BACKGROUND", (c_idx, r_idx), (c_idx, r_idx), colors.Color(0.17, 0.43, 0.61, alpha=intensity))]))
                        except (TypeError, ValueError):
                            pass
            story.append(tbl)
            story.append(Spacer(1, 5))
        for block in section.get("findings", []) or []:
            story.append(_pdf_paragraph(block["pair"], h3_style))
            for warning in block.get("warnings", []):
                story.append(_pdf_paragraph("Warning: " + str(warning), body_style))
            for finding in block.get("findings", []):
                story.append(_pdf_paragraph(f"{finding['category']} — {finding['what']}", h3_style))
                story.append(_pdf_paragraph(
                    f"By how much: {finding['amount']}\n"
                    f"In which recording: {finding['which']}\n"
                    f"Likely audible? {finding['likely_audible']}\n"
                    f"Evidence: {finding['evidence']}",
                    body_style,
                ))
        for image in section.get("images", []) or []:
            try:
                img = RLImage(BytesIO(image["png"]), width=usable_width * 0.86, height=usable_width * 0.86 * (270.0 / 940.0))
                story.append(img)
                story.append(Spacer(1, 4))
            except Exception:
                pass
        story.append(PageBreak())
    doc.build(story)
    return str(output_path)
