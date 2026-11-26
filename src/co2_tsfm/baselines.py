"""Causal deterministic baselines and standardized point metrics."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

YEAR_DAYS = 365.2425


def previous_year_reference_date(target_date: pd.Timestamp) -> pd.Timestamp | tuple[pd.Timestamp, pd.Timestamp]:
    """Map a forecast date to its previous-calendar-year seasonal reference.

    A Feb 29 value is the midpoint of the previous year's Feb 28 and Mar 1 values.
    """
    date = pd.Timestamp(target_date)
    try:
        return date.replace(year=date.year - 1)
    except ValueError:
        if date.month == 2 and date.day == 29:
            return (date.replace(year=date.year - 1, day=28), date.replace(year=date.year - 1, month=3, day=1))
        raise


def seasonal_naive(history: pd.Series, target_dates: Sequence[pd.Timestamp]) -> np.ndarray:
    """Forecast each day from the same month/day in the prior year."""
    history = history.sort_index()
    estimates = []
    for target in target_dates:
        reference = previous_year_reference_date(pd.Timestamp(target))
        if isinstance(reference, tuple):
            estimates.append((float(history.loc[reference[0]]) + float(history.loc[reference[1]])) / 2)
        else:
            estimates.append(float(history.loc[reference]))
    return np.asarray(estimates, dtype=float)


def seasonal_naive_drift(history: pd.Series, target_dates: Sequence[pd.Timestamp]) -> np.ndarray:
    """Calendar-seasonal naive with a linear annual drift estimated at the cutoff."""
    history = history.sort_index()
    cutoff = pd.Timestamp(history.index[-1])
    seasonal = seasonal_naive(history, target_dates)
    anchor = previous_year_reference_date(cutoff)
    if isinstance(anchor, tuple):
        prior = (float(history.loc[anchor[0]]) + float(history.loc[anchor[1]])) / 2
    else:
        prior = float(history.loc[anchor])
    annual_drift = float(history.iloc[-1]) - prior
    lead = np.asarray([(pd.Timestamp(target) - cutoff).days / YEAR_DAYS for target in target_dates])
    return seasonal + annual_drift * lead


@dataclass(frozen=True)
class ForecastMetrics:
    mae: float
    rmse: float
    mase: float
    smape: float
    target_coverage_fraction: float
    target_missing_count: int
    n_valid: int


def forecast_metrics(
    targets: Sequence[float | None], predictions: Sequence[float], history: Sequence[float]
) -> ForecastMetrics:
    """Score observed targets only. MASE denominator is mean |first difference| in history."""
    if len(targets) != len(predictions):
        raise ValueError("targets and predictions must have equal lengths")
    target_array = np.asarray([np.nan if x is None else float(x) for x in targets], dtype=float)
    prediction_array = np.asarray(predictions, dtype=float)
    valid = np.isfinite(target_array) & np.isfinite(prediction_array)
    n_valid = int(valid.sum())
    if n_valid == 0:
        raise ValueError("no finite targets available for scoring")
    errors = prediction_array[valid] - target_array[valid]
    mae = float(np.mean(np.abs(errors)))
    denom = float(np.mean(np.abs(np.diff(np.asarray(history, dtype=float)))))
    mase = mae / denom if denom > 0 else float("nan")
    scale = np.abs(target_array[valid]) + np.abs(prediction_array[valid])
    smape = float(np.mean(np.divide(2 * np.abs(errors), scale, out=np.zeros_like(scale), where=scale > 0)))
    return ForecastMetrics(
        mae=mae, rmse=float(np.sqrt(np.mean(errors**2))), mase=mase, smape=smape,
        target_coverage_fraction=n_valid / len(targets), target_missing_count=len(targets) - n_valid,
        n_valid=n_valid,
    )


def skill_score(model_mae: float, comparator_mae: float) -> float:
    """Positive skill means lower model MAE: 1 - model/comparator."""
    if comparator_mae <= 0:
        return float("nan")
    return 1.0 - model_mae / comparator_mae


def resolve_duplicate_precedence(frame: pd.DataFrame) -> pd.DataFrame:
    """Keep L2 over NRT for equal timestamps; for same product keep last source row."""
    required = {"timestamp", "product", "source_order"}
    if not required.issubset(frame.columns):
        raise ValueError(f"required columns: {sorted(required)}")
    ranked = frame.copy()
    ranked["product_rank"] = ranked["product"].map({"NRT": 0, "L2": 1})
    if ranked["product_rank"].isna().any():
        raise ValueError("product must be NRT or L2")
    return (
        ranked.sort_values(["timestamp", "product_rank", "source_order"], kind="stable")
        .drop_duplicates("timestamp", keep="last")
        .drop(columns="product_rank")
        .sort_values("timestamp", kind="stable")
        .reset_index(drop=True)
    )
