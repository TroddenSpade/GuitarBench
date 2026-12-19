"""Cross-correlation alignment and performance-comparability checks."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np


@dataclass
class AlignmentResult:
    lag_s: float
    correlation: float
    overlap_s: float
    duration_a_s: float
    duration_b_s: float
    duration_ratio: float
    comparable_performance: bool
    warning: str = ""

    def to_dict(self) -> dict:
        return {
            "lag_s": self.lag_s,
            "correlation": self.correlation,
            "overlap_s": self.overlap_s,
            "duration_a_s": self.duration_a_s,
            "duration_b_s": self.duration_b_s,
            "duration_ratio": self.duration_ratio,
            "comparable_performance": self.comparable_performance,
            "warning": self.warning,
        }


def _resample_linear(x: np.ndarray, sr: int, target: int) -> np.ndarray:
    if sr == target or len(x) < 2:
        return np.asarray(x, dtype=np.float64)
    n_out = max(1, int(round(len(x) * target / sr)))
    old = np.arange(len(x), dtype=np.float64)
    new = np.linspace(0.0, len(x) - 1, n_out, dtype=np.float64)
    return np.interp(new, old, x)


def _next_pow2(n: int) -> int:
    return 1 << max(1, int(math.ceil(math.log2(max(2, n)))))


def _xcorr_peak(a: np.ndarray, b: np.ndarray) -> tuple[int, float]:
    """Return (lag_samples, normalised correlation).

    Positive lag means ``b`` is delayed relative to ``a`` by that many samples
    (b[t] roughly equals a[t - lag]).  The signals are zero-meaned and
    normalised before the FFT correlation.
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    a = a - a.mean()
    b = b - b.mean()
    na = float(np.sqrt(np.sum(a * a)))
    nb = float(np.sqrt(np.sum(b * b)))
    if na < 1e-12 or nb < 1e-12:
        return 0, 0.0
    a = a / na
    b = b / nb
    n = len(a) + len(b) - 1
    nfft = _next_pow2(n)
    # cc[k] = sum_n a[n + k] * b[n]
    cc = np.fft.irfft(np.fft.rfft(a, nfft) * np.conj(np.fft.rfft(b, nfft)), nfft)
    # Valid linear-correlation lags are -(len(b)-1) .. (len(a)-1).
    # Index k in cc corresponds to lag = k if k <= nfft/2 else k - nfft.
    # Find the best valid k.
    min_k = -(len(b) - 1)
    max_k = len(a) - 1
    ks = np.arange(min_k, max_k + 1)
    vals = cc[ks % nfft]
    # cc[k] = sum a[n+k] b[n]. If b[n] = a[n-d], then a[n+k] ~ b[n+k+d];
    # peak occurs at k = -d. So d = -k.
    best_idx = int(np.argmax(vals))
    best_k = int(ks[best_idx])
    lag = -best_k
    return lag, float(vals[best_idx])


def resample_for_alignment(x: np.ndarray, sr: int, target_sr: int = 8000, max_seconds: float = 30.0) -> np.ndarray:
    y = _resample_linear(x, sr, target_sr)
    limit = max(1, int(target_sr * max_seconds))
    return y[:limit]


def align_pair(
    a: np.ndarray,
    b: np.ndarray,
    sr: int,
    *,
    max_seconds: float = 30.0,
    min_correlation: float = 0.20,
) -> AlignmentResult:
    """Cross-correlate two mono signals and report whether they are comparable.

    For differing performances the peak correlation is low; callers must not use
    waveform error as a tonal/perceptual metric in that case.
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    dur_a = len(a) / sr if sr else 0.0
    dur_b = len(b) / sr if sr else 0.0
    ratio = min(dur_a, dur_b) / max(dur_a, dur_b) if max(dur_a, dur_b) > 0 else 0.0
    if len(a) < 16 or len(b) < 16:
        return AlignmentResult(0.0, 0.0, min(dur_a, dur_b), dur_a, dur_b, ratio, False, "Recording is too short to align.")
    target = 8000
    aa = resample_for_alignment(a, sr, target, max_seconds)
    bb = resample_for_alignment(b, sr, target, max_seconds)
    lag_samples, corr = _xcorr_peak(aa, bb)
    lag_s = lag_samples / target
    overlap = min(len(aa), len(bb)) - abs(lag_samples)
    overlap_s = max(0.0, overlap / target)
    comparable = corr >= min_correlation and ratio >= 0.75
    warnings = []
    if corr < min_correlation:
        warnings.append(
            f"Waveform cross-correlation is low ({corr:.2f}); these are probably different performances or playing, "
            "so sample-by-sample waveform error is not a meaningful similarity score."
        )
    if ratio < 0.75:
        warnings.append(
            f"Recording durations differ substantially ({dur_a:.2f}s vs {dur_b:.2f}s, ratio {ratio:.2f}); "
            "trim both to the same performance before relying on waveform comparison."
        )
    return AlignmentResult(
        lag_s=float(lag_s),
        correlation=float(corr),
        overlap_s=float(overlap_s),
        duration_a_s=float(dur_a),
        duration_b_s=float(dur_b),
        duration_ratio=float(ratio),
        comparable_performance=bool(comparable),
        warning=" ".join(warnings),
    )


def aligned_overlap(a: np.ndarray, b: np.ndarray, lag_s: float, sr: int) -> tuple[np.ndarray, np.ndarray]:
    """Return the overlapping portions of a and b after applying ``lag_s``.

    Positive lag means b is delayed relative to a.  The returned arrays have
    equal length and are aligned sample-for-sample.
    """
    lag = int(round(lag_s * sr))
    if lag >= 0:
        b_aligned = b[lag:]
        a_aligned = a[: len(b_aligned)]
        n = min(len(a_aligned), len(b_aligned))
        return a_aligned[:n], b_aligned[:n]
    else:
        k = -lag
        a_aligned = a[k:]
        b_aligned = b[: len(a_aligned)]
        n = min(len(a_aligned), len(b_aligned))
        return a_aligned[:n], b_aligned[:n]
