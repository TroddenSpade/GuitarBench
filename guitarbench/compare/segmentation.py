"""Envelope, silence, onset and note-segment analysis."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

EPS = 1e-12


def _db_power(power: float) -> float:
    return 10.0 * math.log10(max(float(power), EPS))


def frame_rms_db(
    mono: np.ndarray,
    sr: int,
    frame_ms: float = 20.0,
    hop_ms: float = 10.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (times, RMS envelope in dBFS) using prefix sums (fast for long files)."""
    x = np.asarray(mono, dtype=np.float64)
    n = len(x)
    frame = max(1, int(round(sr * frame_ms / 1000.0)))
    hop = max(1, int(round(sr * hop_ms / 1000.0)))
    if n == 0:
        return np.array([], dtype=np.float64), np.array([], dtype=np.float64)
    if n < frame:
        x = np.pad(x, (0, frame - n))
        n = len(x)
    cs = np.concatenate(([0.0], np.cumsum(x * x)))
    starts = np.arange(0, n - frame + 1, hop, dtype=np.int64)
    power = (cs[starts + frame] - cs[starts]) / float(frame)
    power = np.maximum(power, 0.0)
    times = (starts + frame / 2.0) / float(sr)
    return times, 10.0 * np.log10(power + EPS)


def active_threshold(env_db: np.ndarray, settings: Any) -> float:
    if len(env_db) == 0:
        return float(settings.active_threshold_db)
    peak = float(np.max(env_db))
    noise = float(np.percentile(env_db, 10))
    # Absolute floor prevents treating digital silence/noise as active, while
    # the relative terms adapt to quiet guitar captures.  Cap the adaptive term
    # below the peak so a continuous tone with no silent gap is still active.
    adaptive = min(noise + 6.0, peak - 10.0)
    return float(max(settings.active_threshold_db, peak - 45.0, adaptive))


def detect_onsets(
    env_db: np.ndarray,
    times: np.ndarray,
    rise_db: float = 6.0,
    min_gap_s: float = 0.08,
    threshold_db: float = -70.0,
) -> list[float]:
    """Simple energy-rise onset detector on the frame RMS envelope."""
    if len(env_db) < 4:
        return []
    # Compare against an envelope ~40 ms earlier to suppress slow swells.
    step = max(1, int(round(0.04 / max(1e-6, (times[1] - times[0]))))) if len(times) > 1 else 1
    rises = np.zeros_like(env_db)
    rises[step:] = env_db[step:] - env_db[:-step]
    candidates: list[tuple[float, float]] = []
    n = len(env_db)
    for i in range(1, n - 1):
        if env_db[i] <= threshold_db:
            continue
        if rises[i] < rise_db:
            continue
        # Local maximum of the rise over a +/- 2 frame neighbourhood.
        lo = max(0, i - 2)
        hi = min(n, i + 3)
        if rises[i] < float(np.max(rises[lo:hi])) - 1e-9:
            continue
        if rises[i] >= 0.0 and rises[i] >= rises[i - 1] if i > 0 else True:
            candidates.append((float(times[i]), float(env_db[i])))
    # Merge candidates that are too close, keeping the stronger rise.
    merged: list[tuple[float, float]] = []
    for t, level in candidates:
        if merged and t - merged[-1][0] < min_gap_s:
            if level > merged[-1][1]:
                merged[-1] = (t, level)
        else:
            merged.append((t, level))
    return [t for t, _ in merged]


def _lin_from_db(db: float) -> float:
    return 10.0 ** (db / 20.0)


def _analyse_event(
    env_db: np.ndarray,
    times: np.ndarray,
    active: np.ndarray,
    start_idx: int,
    end_idx: int,
    peak_db_global: float,
) -> dict[str, Any] | None:
    seg = env_db[start_idx:end_idx]
    if len(seg) < 3:
        return None
    local_peak_rel = int(np.argmax(seg))
    peak_idx = start_idx + local_peak_rel
    peak_db = float(env_db[peak_idx])
    if peak_db < max(-70.0, peak_db_global - 35.0):
        return None
    peak_lin = _lin_from_db(peak_db)

    # Attack: 10% -> 90% of the local peak amplitude, searching backward from peak.
    t10 = t90 = None
    for j in range(peak_idx, start_idx - 1, -1):
        value = env_db[j]
        if t90 is None and value <= peak_db - 0.915:
            t90 = float(times[j])
        if value <= peak_db - 20.0:
            t10 = float(times[j])
            break
    attack_time = None
    attack_slope = None
    if t10 is not None and t90 is not None and t90 >= t10:
        dt = t90 - t10
        attack_time = max(dt, 0.001)
        attack_slope = 19.084 / attack_time  # 20*log10(0.9/0.1) / dt

    # Decay: peak down to 20 dB below the peak, within the event or next 2 s.
    max_after = min(end_idx, peak_idx + int(round(2.0 / max(1e-6, times[1] - times[0]))) if len(times) > 1 else end_idx)
    decay_cross = None
    for j in range(peak_idx + 1, max_after):
        if env_db[j] <= peak_db - 20.0:
            decay_cross = j
            break
    decay_time = None
    decay_rate = None
    if decay_cross is not None:
        decay_time = max(float(times[decay_cross] - times[peak_idx]), 0.001)
        decay_rate = 20.0 / decay_time

    # Sustain: stay above peak - 12 dB after the attack.
    sustain_end_idx = peak_idx
    for j in range(peak_idx, max_after):
        if env_db[j] < peak_db - 12.0:
            break
        sustain_end_idx = j
    sustain_duration = max(0.0, float(times[sustain_end_idx] - times[peak_idx])) if len(times) else 0.0
    sustain_lo = min(end_idx, peak_idx + max(1, int(round(0.05 / max(1e-6, times[1] - times[0])))) if len(times) > 1 else end_idx)
    sustain_hi = max(sustain_lo, sustain_end_idx + 1)
    sustain_level_db = float(np.median(env_db[sustain_lo:sustain_hi])) if sustain_hi > sustain_lo else peak_db

    # Release: from -20 dB below peak to the event's end (or noise floor).
    release_time = None
    if decay_cross is not None:
        release_time = max(0.0, float(times[min(end_idx - 1, len(times) - 1)] - times[decay_cross]))

    return {
        "onset_s": float(times[start_idx]),
        "peak_s": float(times[peak_idx]),
        "peak_dbfs": peak_db,
        "attack_time_s": attack_time,
        "attack_slope_db_s": attack_slope,
        "decay_time_s": decay_time,
        "decay_rate_db_s": decay_rate,
        "sustain_level_db": sustain_level_db,
        "sustain_drop_db": float(peak_db - sustain_level_db),
        "sustain_duration_s": sustain_duration,
        "release_time_s": release_time,
    }


def segment_recording(mono: np.ndarray, sr: int, settings: Any) -> dict[str, Any]:
    """Compute the envelope, active/silent regions, onsets and note segments."""
    times, env_db = frame_rms_db(mono, sr, settings.frame_ms, settings.hop_ms)
    if len(env_db) == 0:
        return {
            "times": times,
            "env_db": env_db,
            "active": np.zeros(0, dtype=bool),
            "active_threshold_db": float(settings.active_threshold_db),
            "silence_pct": 100.0,
            "onsets_s": [],
            "events": [],
            "segments": [],
            "metrics": {
                "attack_time_s": None,
                "attack_slope_db_s": None,
                "decay_time_s": None,
                "decay_rate_db_s": None,
                "sustain_level_db": None,
                "sustain_drop_db": None,
                "sustain_duration_s": None,
                "release_time_s": None,
                "transient_db": None,
                "notes_detected": 0,
                "note_attack_consistency_db": None,
                "envelope_autocorr_lag_s": None,
                "envelope_autocorr_value": None,
            },
        }
    threshold = active_threshold(env_db, settings)
    active = env_db > threshold
    peak_db = float(np.max(env_db))
    noise_db = float(np.percentile(env_db, 10))
    silence_pct = float(100.0 * np.mean(~active))
    onsets = detect_onsets(
        env_db,
        times,
        rise_db=float(getattr(settings, "onset_rise_db", 6.0)),
        min_gap_s=float(getattr(settings, "onset_min_gap_s", 0.08)),
        threshold_db=threshold,
    )
    if not active.any():
        onsets = []

    # Build event boundaries starting at each onset; if no onsets, use the whole
    # active run with its most prominent peak.
    if onsets:
        onset_indices = [int(np.searchsorted(times, t)) for t in onsets]
    else:
        first = int(np.argmax(active)) if active.any() else 0
        onset_indices = [first] if active.any() else []

    # The rise detector reports where the attack is already underway; walk back
    # to the local envelope minimum so the 10%-90% attack is inside the event.
    if onset_indices and len(times) > 1:
        hop_s = float(times[1] - times[0])
        back = max(1, int(round(0.08 / max(hop_s, 1e-6))))
        adjusted: list[int] = []
        prev = -1
        for start_idx in onset_indices:
            start_idx = max(0, min(len(env_db) - 1, start_idx))
            lo = max(prev + 1, start_idx - back)
            if start_idx > lo:
                local = lo + int(np.argmin(env_db[lo:start_idx + 1]))
                if env_db[local] < env_db[start_idx] - 2.0:
                    start_idx = local
            start_idx = max(start_idx, prev + 1)
            adjusted.append(start_idx)
            prev = start_idx
        onset_indices = adjusted

    events: list[dict[str, Any]] = []
    for idx, start_idx in enumerate(onset_indices):
        # Event ends at the next onset, or the end of the recording; a quiet gap
        # longer than 150 ms is trimmed from the event to avoid attributing the
        # next silence to its release.
        next_idx = onset_indices[idx + 1] if idx + 1 < len(onset_indices) else len(env_db)
        end_idx = next_idx
        quiet_run = 0
        quiet_needed = max(1, int(round(0.15 / max(1e-6, (times[1] - times[0]))))) if len(times) > 1 else 1
        for j in range(start_idx, next_idx):
            if not active[j]:
                quiet_run += 1
                if quiet_run >= quiet_needed:
                    end_idx = max(start_idx + 1, j - quiet_run + 1)
                    break
            else:
                quiet_run = 0
        if end_idx <= start_idx:
            end_idx = min(len(env_db), start_idx + 1)
        event = _analyse_event(env_db, times, active, start_idx, end_idx, peak_db)
        if event is not None:
            events.append(event)

    def _median(key: str) -> float | None:
        values = [float(e[key]) for e in events if e.get(key) is not None]
        if not values:
            return None
        return float(np.median(values))

    attack_values = [float(e["attack_slope_db_s"]) for e in events if e.get("attack_slope_db_s") is not None]
    # Consistency as spread (dB) of attack slopes across detected notes.
    attack_consistency = float(np.std(attack_values)) if len(attack_values) >= 2 else None

    # Envelope autocorrelation (100 ms .. 2 s) on the linear active envelope.
    env_lin = 10.0 ** (env_db / 20.0)
    env_lin = env_lin - float(np.mean(env_lin))
    ac_lag_s = None
    ac_val = None
    if len(env_lin) > 20 and float(np.std(env_lin)) > 1e-9:
        denom = float(np.dot(env_lin, env_lin))
        hop_s = float(times[1] - times[0]) if len(times) > 1 else 0.01
        lo = max(1, int(round(0.10 / hop_s)))
        hi = min(len(env_lin) // 2, int(round(2.0 / hop_s)))
        if hi > lo:
            best_val = -1.0
            best_lag = None
            for lag in range(lo, hi + 1):
                val = float(np.dot(env_lin[:-lag], env_lin[lag:])) / denom
                if val > best_val:
                    best_val = val
                    best_lag = lag
            ac_lag_s = float(best_lag * hop_s) if best_lag else None
            ac_val = float(best_val) if best_lag else None

    # Coarse segmentation labels for the largest event (used in the report / plot).
    segments: list[dict[str, Any]] = []
    if events:
        biggest = max(events, key=lambda e: e["peak_dbfs"])
        onset = biggest["onset_s"]
        peak = biggest["peak_s"]
        decay_t = biggest.get("decay_time_s") or 0.0
        sustain_end = peak + (biggest.get("sustain_duration_s") or 0.0)
        decay_end = peak + decay_t
        end = float(times[-1])
        if onset > 0:
            segments.append({"start_s": 0.0, "end_s": onset, "label": "silence"})
        segments.append({"start_s": onset, "end_s": peak, "label": "attack"})
        if peak < sustain_end:
            segments.append({"start_s": peak, "end_s": sustain_end, "label": "body/sustain"})
        if max(sustain_end, peak) < decay_end:
            segments.append({"start_s": max(sustain_end, peak), "end_s": decay_end, "label": "decay"})
        tail_start = max(decay_end, sustain_end, peak)
        if tail_start < end:
            segments.append({"start_s": tail_start, "end_s": end, "label": "release/silence"})

    return {
        "times": times,
        "env_db": env_db,
        "active": active,
        "active_threshold_db": float(threshold),
        "almost_silent": bool(not active.any()),
        "silence_pct": silence_pct,
        "peak_env_db": peak_db,
        "noise_env_db": noise_db,
        "onsets_s": onsets,
        "events": events,
        "segments": segments,
        "metrics": {
            "attack_time_s": _median("attack_time_s"),
            "attack_slope_db_s": _median("attack_slope_db_s"),
            "decay_time_s": _median("decay_time_s"),
            "decay_rate_db_s": _median("decay_rate_db_s"),
            "sustain_level_db": _median("sustain_level_db"),
            "sustain_drop_db": _median("sustain_drop_db"),
            "sustain_duration_s": _median("sustain_duration_s"),
            "release_time_s": _median("release_time_s"),
            "transient_db": float(np.percentile(env_db, 99) - np.percentile(env_db, 50)),
            "notes_detected": len(events),
            "note_attack_consistency_db": attack_consistency,
            "envelope_autocorr_lag_s": ac_lag_s,
            "envelope_autocorr_value": ac_val,
        },
    }
