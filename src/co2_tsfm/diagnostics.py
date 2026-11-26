"""History-only structural descriptors and harmonic cycle diagnostics."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def harmonic_fit(values: Sequence[float], period: float = 365.2425) -> dict[str, float]:
    """Fit intercept, linear trend, and annual fundamental to a complete history."""
    y = np.asarray(values, dtype=float)
    if y.ndim != 1 or len(y) < 4 or not np.isfinite(y).all():
        raise ValueError("harmonic fit requires at least four finite one-dimensional values")
    t = np.arange(len(y), dtype=float)
    phase = 2 * np.pi * t / period
    design = np.column_stack([np.ones(len(y)), t, np.cos(phase), np.sin(phase)])
    beta, *_ = np.linalg.lstsq(design, y, rcond=None)
    amplitude = float(np.hypot(beta[2], beta[3]))
    peak_phase = float(np.arctan2(beta[3], beta[2]) % (2 * np.pi))
    peak_day = float(peak_phase * period / (2 * np.pi))
    return {"intercept": float(beta[0]), "trend_per_day": float(beta[1]),
            "annual_amplitude": amplitude, "annual_phase_peak_day": peak_day}


def circular_phase_difference_days(first_day: float, second_day: float, period: float = 365.2425) -> float:
    """Signed shortest first-minus-second phase difference in days."""
    delta = (first_day - second_day + period / 2) % period - period / 2
    return float(delta)


def spectral_entropy(values: Sequence[float]) -> float:
    """Normalized Shannon entropy of positive-frequency periodogram power."""
    x = np.asarray(values, dtype=float)
    if x.ndim != 1 or len(x) < 4 or not np.isfinite(x).all():
        raise ValueError("spectral entropy requires at least four finite values")
    power = np.abs(np.fft.rfft(x - x.mean())) ** 2
    power = power[1:]
    total = power.sum()
    if total <= 0:
        return 0.0
    probabilities = power / total
    positive = probabilities[probabilities > 0]
    return float(-(positive * np.log(positive)).sum() / np.log(len(probabilities)))


def lag_autocorrelation(values: Sequence[float], lag: int) -> float:
    """Pearson autocorrelation at the requested positive lag."""
    x = np.asarray(values, dtype=float)
    if lag <= 0 or lag >= len(x) or not np.isfinite(x).all():
        raise ValueError("lag must be positive, shorter than the series, and values finite")
    left, right = x[:-lag], x[lag:]
    if np.std(left) == 0 or np.std(right) == 0:
        return float("nan")
    return float(np.corrcoef(left, right)[0, 1])
