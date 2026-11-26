"""Small causal utilities with no dependency on model-specific libraries."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import isfinite

Value = float | None


@dataclass(frozen=True)
class ContextAudit:
    values: tuple[float | None, ...]
    missing_fraction_before: float
    imputed_count: int
    imputed_fraction: float
    longest_gap: int
    outlier_bounds: tuple[float, float] | None


def _quantile(sorted_values: Sequence[float], probability: float) -> float:
    if not sorted_values:
        raise ValueError("quantile requires at least one value")
    index = (len(sorted_values) - 1) * probability
    low = int(index)
    high = min(low + 1, len(sorted_values) - 1)
    fraction = index - low
    return sorted_values[low] * (1 - fraction) + sorted_values[high] * fraction


def prepare_context(
    history: Sequence[Value], *, max_gap: int = 7, filter_iqr_outliers: bool = True
) -> ContextAudit:
    """Clean a context using that context alone; never extrapolate or fill edge gaps.

    Internal missing runs of at most ``max_gap`` days are linearly interpolated using
    observed endpoints that are both inside this supplied history. Longer and edge
    gaps stay missing for eligibility checks. IQR bounds are fitted to nonmissing
    history, then outliers are marked missing before the same bounded interpolation.
    """
    if max_gap < 0:
        raise ValueError("max_gap must be nonnegative")
    values: list[float | None] = []
    for value in history:
        if value is None:
            values.append(None)
        else:
            number = float(value)
            values.append(number if isfinite(number) else None)
    if not values:
        return ContextAudit((), 0.0, 0, 0.0, 0, None)

    missing_fraction = sum(value is None for value in values) / len(values)
    observed = sorted(value for value in values if value is not None)
    bounds = None
    if filter_iqr_outliers and len(observed) >= 4:
        q1, q3 = _quantile(observed, 0.25), _quantile(observed, 0.75)
        spread = q3 - q1
        bounds = (q1 - 1.5 * spread, q3 + 1.5 * spread)
        values = [
            None if value is not None and not bounds[0] <= value <= bounds[1] else value
            for value in values
        ]

    imputed = 0
    longest_gap = 0
    index = 0
    while index < len(values):
        if values[index] is not None:
            index += 1
            continue
        end = index
        while end < len(values) and values[end] is None:
            end += 1
        gap_length = end - index
        longest_gap = max(longest_gap, gap_length)
        if index > 0 and end < len(values) and gap_length <= max_gap:
            left = values[index - 1]
            right = values[end]
            assert left is not None and right is not None
            for offset in range(1, gap_length + 1):
                values[index + offset - 1] = left + (right - left) * offset / (gap_length + 1)
                imputed += 1
        index = end
    return ContextAudit(
        tuple(values), missing_fraction, imputed, imputed / len(values), longest_gap, bounds
    )


def seasonal_naive_drift(history: Sequence[float], horizon: int, period: int = 365) -> list[float]:
    """Seasonal-naive forecast plus drift between the latest and prior annual value."""
    if horizon < 1 or period < 1:
        raise ValueError("horizon and period must be positive")
    clean = [float(value) for value in history]
    if len(clean) < period + 1:
        raise ValueError(f"at least {period + 1} observed values are required")
    drift = (clean[-1] - clean[-1 - period]) / period
    return [clean[-period + ((step - 1) % period)] + drift * step for step in range(1, horizon + 1)]


def point_metrics(target: Sequence[Value], prediction: Sequence[float]) -> dict[str, float | int]:
    """Calculate errors on observed targets only and report target coverage."""
    if len(target) != len(prediction):
        raise ValueError("target and prediction lengths differ")
    pairs = [
        (float(actual), float(estimate))
        for actual, estimate in zip(target, prediction)
        if actual is not None and isfinite(float(actual))
    ]
    count = len(pairs)
    if not count:
        return {"n_valid": 0, "target_coverage_fraction": 0.0, "mae": float("nan"), "smape": float("nan")}
    errors = [abs(actual - estimate) for actual, estimate in pairs]
    smape_terms = [
        2 * abs(actual - estimate) / (abs(actual) + abs(estimate))
        if abs(actual) + abs(estimate) > 0
        else 0.0
        for actual, estimate in pairs
    ]
    return {
        "n_valid": count,
        "target_coverage_fraction": count / len(target),
        "mae": sum(errors) / count,
        "smape": sum(smape_terms) / count,
    }
