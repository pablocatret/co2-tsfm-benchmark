"""Reconstruct the pinned train.py daily preprocessing and leakage-sensitive split."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator

ROOT = Path(__file__).resolve().parents[1]
DAILY = ROOT / "data/derived/daily_series.parquet"
AUDIT = ROOT / "data/derived/dataset_audit.parquet"
SUMMARY = ROOT / "data/reference_catret_ruber/snapshot/data/resumen_estaciones.csv"
OUT = ROOT / "data/derived/legacy_reconstruction.parquet"
PRED = ROOT / "results/predictions/legacy_seasonal_naive.parquet"


def last_long_gap_end(missing: np.ndarray, threshold: int) -> int:
    """Faithful translation of train.py's scan: last gap strictly greater than threshold."""
    run = last_end = 0
    last_end = -1
    for i, is_missing in enumerate(missing):
        if is_missing:
            run += 1
        else:
            if run > threshold:
                last_end = i - 1
            run = 0
    if run > threshold:
        last_end = len(missing) - 1
    return last_end


def legacy_clean(raw: pd.Series, threshold: int, *, drop_missing_before_pchip: bool = False) -> tuple[pd.Series, dict]:
    values = raw.astype(float).copy()
    cut = last_long_gap_end(values.isna().to_numpy(), threshold)
    if cut >= 0:
        values = values.iloc[cut + 1 :]
    observed = values.dropna()
    if observed.empty:
        return values.dropna(), {"trim_index": cut, "outliers": 0, "before_interpolation": 0}
    q1, q3 = observed.quantile([0.25, 0.75])
    spread = q3 - q1
    bounds = (q1 - 1.5 * spread, q3 + 1.5 * spread)
    outliers = values.notna() & ~values.between(*bounds)
    if drop_missing_before_pchip:
        # representatives_selection.py filters rows with a boolean mask, dropping
        # both missing days and outliers before its PCHIP call.
        values = values.loc[values.between(*bounds)]
    else:
        values.loc[outliers] = np.nan
    before_interpolation = int(values.isna().sum())
    valid_idx = np.flatnonzero(values.notna().to_numpy())
    if len(valid_idx) >= 2:
        interpolator = PchipInterpolator(valid_idx, values.iloc[valid_idx].to_numpy(), extrapolate=False)
        interpolated = interpolator(np.arange(len(values)))
        values = pd.Series(interpolated, index=values.index, name=raw.name)
    values = values.dropna()
    return values, {
        "trim_index": cut, "iqr_lower": float(bounds[0]), "iqr_upper": float(bounds[1]),
        "outliers": int(outliers.sum()), "before_interpolation": before_interpolation,
    }


def main() -> None:
    daily = pd.read_parquet(DAILY)
    daily["date"] = pd.to_datetime(daily["date"])
    series_map = {name: frame.set_index("date")["co2_umol_mol"].sort_index()
                  for name, frame in daily.groupby("series_id", sort=True)}
    audit = pd.read_parquet(AUDIT).set_index("station_height_label")
    summary = pd.read_csv(SUMMARY)
    summary = summary.dropna(subset=["NombreCompleto"]).set_index("NombreCompleto")
    rows, predictions = [], []
    for label, raw in series_map.items():
        series_stats = audit.loc[label]
        for threshold, phase in [(30, "representative_selection"), (60, "train")]:
            clean, diagnostics = legacy_clean(raw, threshold, drop_missing_before_pchip=(threshold == 30))
            raw_in_clean_span = raw.reindex(clean.index)
            retained_original_observations = int(raw_in_clean_span.notna().sum())
            row = {
                "series_id": label, "station_id": series_stats["station_id"], "gap_threshold_days": threshold,
                "source_phase": phase, "raw_daily_calendar_days": len(raw), "raw_observed_days": int(raw.notna().sum()),
                "trimmed_calendar_days": len(raw) - diagnostics["trim_index"] - 1 if diagnostics["trim_index"] >= 0 else len(raw),
                "trim_index": diagnostics["trim_index"], "legacy_valid_days": len(clean),
                "legacy_first_date": clean.index.min().date().isoformat() if len(clean) else None,
                "legacy_last_date": clean.index.max().date().isoformat() if len(clean) else None,
                "iqr_lower": diagnostics.get("iqr_lower"), "iqr_upper": diagnostics.get("iqr_upper"),
                "outliers_removed": diagnostics["outliers"],
                "pchip_filled_nans_and_outliers": max(0, len(clean) - retained_original_observations),
            }
            if label in summary.index:
                row["summary_days_valid"] = int(summary.loc[label, "DiasValidos"])
                row["summary_count_difference"] = row["legacy_valid_days"] - row["summary_days_valid"]
                row["summary_cluster"] = int(summary.loc[label, "Cluster"])
            else:
                row["summary_days_valid"] = None
                row["summary_count_difference"] = None
                row["summary_cluster"] = None

            if threshold == 60 and len(clean) > 365:
                values = clean.to_numpy(dtype=float)
                train, test = values[:-365], values[-365:]
                train_dates, test_dates = clean.index[:-365], clean.index[-365:]
                train_max = float(np.max(train))
                full_max = float(np.max(values))
                train_min = float(np.min(train))
                full_min = float(np.min(values))
                raw_train = raw.reindex(train_dates).dropna()
                train_q1, train_q3 = raw_train.quantile([0.25, 0.75])
                train_iqr = train_q3 - train_q1
                train_bounds = (float(train_q1 - 1.5 * train_iqr), float(train_q3 + 1.5 * train_iqr))
                raw_train_all = raw.reindex(train_dates)
                global_outlier_train = raw_train_all.notna() & ~raw_train_all.between(diagnostics["iqr_lower"], diagnostics["iqr_upper"])
                train_only_outlier_train = raw_train_all.notna() & ~raw_train_all.between(*train_bounds)
                raw_test = raw.reindex(test_dates)
                test_outlier = raw_test.notna() & ~raw_test.between(diagnostics["iqr_lower"], diagnostics["iqr_upper"])
                test_was_interpolated = raw_test.isna() | test_outlier
                full_range = full_max - full_min
                if full_range == 0:
                    scaled_train = np.zeros_like(train)
                    scaled_test = np.zeros_like(test)
                else:
                    scaled_train = (train - full_min) / full_range
                    scaled_test = (test - full_min) / full_range
                legacy_prediction = np.resize(train[-365:], 365)
                for i, (target_date, actual, forecast) in enumerate(zip(clean.index[-365:], test, legacy_prediction, strict=True), start=1):
                    predictions.append({"series_id": label, "target_date": target_date, "lead_day": i,
                                        "actual": actual, "seasonal_naive_prediction": forecast})
                errors = np.abs(test - legacy_prediction)
                denominator = float(np.mean(np.abs(np.diff(train)))) if len(train) > 1 else np.nan
                row.update({
                    "legacy_global_scaler_fit_includes_test": True,
                    "test_min_contributed_to_scaler": bool(full_min < train_min),
                    "test_max_contributed_to_scaler": bool(full_max > train_max),
                    "train_scaled_min_with_global_scaler": float(scaled_train.min()),
                    "train_scaled_max_with_global_scaler": float(scaled_train.max()),
                    "test_scaled_min_with_global_scaler": float(scaled_test.min()),
                    "test_scaled_max_with_global_scaler": float(scaled_test.max()),
                    "global_iqr_lower_minus_train_only": float(diagnostics["iqr_lower"] - train_bounds[0]),
                    "global_iqr_upper_minus_train_only": float(diagnostics["iqr_upper"] - train_bounds[1]),
                    "training_values_classified_differently_by_global_iqr": int((global_outlier_train != train_only_outlier_train).sum()),
                    "test_raw_outliers_removed_by_full_series_iqr": int(test_outlier.sum()),
                    "test_days_interpolated_by_full_series_pchip": int(test_was_interpolated.sum()),
                    "legacy_last365_naive_mae": float(errors.mean()),
                    "legacy_last365_naive_rmse": float(np.sqrt(np.mean((test - legacy_prediction) ** 2))),
                    "legacy_last365_naive_mase": float(errors.mean() / denominator) if denominator > 0 else None,
                })
            rows.append(row)
    result = pd.DataFrame(rows)
    result.to_parquet(OUT, index=False)
    result.to_csv(OUT.with_suffix(".csv"), index=False)
    pd.DataFrame(predictions).to_parquet(PRED, index=False)
    pd.DataFrame(predictions).to_csv(PRED.with_suffix(".csv"), index=False)
    train_stats = result[result.gap_threshold_days.eq(60)]
    summary_stats = result[result.gap_threshold_days.eq(30)]
    stats = {
        "series": len(series_map), "threshold_60_nonempty": int(train_stats.legacy_valid_days.gt(0).sum()),
        "threshold_60_median_valid_days": float(train_stats.legacy_valid_days.median()),
        "threshold_60_valid_days_min_max": [int(train_stats.legacy_valid_days.min()), int(train_stats.legacy_valid_days.max())],
        "summary_phase_rows_compared": int(summary_stats.summary_days_valid.notna().sum()),
        "threshold_30_exact_summary_matches": int(summary_stats.summary_count_difference.eq(0).sum()),
        "threshold_30_median_abs_summary_difference": float(summary_stats.summary_count_difference.abs().median()),
        "global_scaler_test_min_affected_series": int(train_stats.test_min_contributed_to_scaler.fillna(False).sum()),
        "global_scaler_test_max_affected_series": int(train_stats.test_max_contributed_to_scaler.fillna(False).sum()),
        "train_threshold_series_trimmed_by_full_series_gap_scan": int(train_stats.trim_index.ge(0).sum()),
        "train_threshold_test_days_pchip_imputed_median": float(train_stats.test_days_interpolated_by_full_series_pchip.median()),
        "train_threshold_test_days_pchip_imputed_min_max": [int(train_stats.test_days_interpolated_by_full_series_pchip.min()), int(train_stats.test_days_interpolated_by_full_series_pchip.max())],
        "global_iqr_bounds_differ_from_train_only_for_series": int((train_stats.global_iqr_lower_minus_train_only.abs().gt(1e-12) | train_stats.global_iqr_upper_minus_train_only.abs().gt(1e-12)).sum()),
        "training_rows_classified_differently_by_global_iqr_total": int(train_stats.training_values_classified_differently_by_global_iqr.sum()),
        "test_outlier_days_removed_by_full_series_iqr_total": int(train_stats.test_raw_outliers_removed_by_full_series_iqr.sum()),
        "no_bias_direction_asserted": True,
    }
    (ROOT / "data/derived/legacy_reconstruction_summary.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    report = [
        "# Legacy reconstruction audit", "",
        "This reconstructs the pinned `train.py::preprocess` path for each of the 70 primary series. Daily means use the already hash-verified old+new source rows; the audit found no cross-product or within-product duplicate timestamps. The source explicitly replaces -999.99/-9.99, resamples daily, trims through the last missing run longer than 60 days, fits IQR bounds over the retained full series, applies PCHIP over the full retained period, drops remaining edge NaNs, then fits a min-max scaler before splitting off the last 365 days.", "",
        f"- Series reconstructed at train threshold 60: {stats['series']}.",
        f"- Median valid days: {stats['threshold_60_median_valid_days']:.0f}; range {stats['threshold_60_valid_days_min_max'][0]}–{stats['threshold_60_valid_days_min_max'][1]}.",
        f"- Summary reconstruction uses threshold 30: {stats['threshold_30_exact_summary_matches']}/{stats['summary_phase_rows_compared']} exact `DiasValidos` matches; median absolute count difference {stats['threshold_30_median_abs_summary_difference']:.0f} days.",
        f"- Full-series scaler extrema were influenced by test-period extrema for {stats['global_scaler_test_min_affected_series']} minima and {stats['global_scaler_test_max_affected_series']} maxima; this documents fit scope without asserting a performance-bias direction.",
        f"- The full-series >60-day gap scan trimmed the beginning of {stats['train_threshold_series_trimmed_by_full_series_gap_scan']} series. Full-series IQR bounds differed from bounds fit only on pre-test observations in {stats['global_iqr_bounds_differ_from_train_only_for_series']} series, changing {stats['training_rows_classified_differently_by_global_iqr_total']} training-row classifications; {stats['test_outlier_days_removed_by_full_series_iqr_total']} raw test days were flagged by the full-series IQR filter.",
        f"- Full-series PCHIP filled a median {stats['train_threshold_test_days_pchip_imputed_median']:.0f} days in the final 365-day period (range {stats['train_threshold_test_days_pchip_imputed_min_max'][0]}–{stats['train_threshold_test_days_pchip_imputed_min_max'][1]} across series). These are measured operations; no direction of metric bias is asserted.",
        f"- Legacy last-365 seasonal-naive forecasts and errors are stored in `{PRED.relative_to(ROOT).as_posix()}`.",
        "- Per-series / per-threshold results: `data/derived/legacy_reconstruction.csv` and Parquet.",
    ]
    (ROOT / "reports/legacy_reconstruction.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
