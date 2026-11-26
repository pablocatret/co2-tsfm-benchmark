"""Run the preregistered classical baselines on frozen, causal eligible windows."""

from __future__ import annotations

import hashlib
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from prophet import Prophet
from statsmodels.tsa.holtwinters import ExponentialSmoothing

from co2_tsfm.baselines import forecast_metrics, seasonal_naive, seasonal_naive_drift, skill_score
from co2_tsfm.causal import prepare_context

ROOT = Path(__file__).resolve().parents[1]
DAILY = ROOT / "data/derived/daily_series.parquet"
ELIGIBILITY = ROOT / "results/manifests/eligibility_manifest.parquet"
PROTOCOL_HASH = ROOT / "configs/protocol_v1.1.sha256"
OUT_PRED = ROOT / "results/predictions/causal_baselines.parquet"
OUT_METRICS = ROOT / "results/metrics/causal_baseline_metrics.parquet"
OUT_STATUS = ROOT / "data/derived/baseline_run_status.json"
HORIZONS = (7, 30, 90, 365)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fit_ets(history: pd.Series, horizon: int) -> tuple[np.ndarray, dict]:
    model = ExponentialSmoothing(
        history.to_numpy(dtype=float), trend="add", seasonal="add", seasonal_periods=365,
        initialization_method="estimated", use_boxcox=False,
    )
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        fitted = model.fit(optimized=True, remove_bias=False)
    return np.asarray(fitted.forecast(horizon), dtype=float), {
        "converged": bool(getattr(fitted, "mle_retvals", {}).get("success", True)),
        "warnings": [str(item.message) for item in captured],
    }


def fit_prophet(history: pd.Series, dates: pd.DatetimeIndex) -> np.ndarray:
    frame = pd.DataFrame({"ds": history.index, "y": history.to_numpy(dtype=float)})
    model = Prophet(yearly_seasonality=True, weekly_seasonality=False,
                    daily_seasonality=False, uncertainty_samples=0)
    model.fit(frame)
    return model.predict(pd.DataFrame({"ds": dates}))["yhat"].to_numpy(dtype=float)


def evaluate(target: np.ndarray, prediction: np.ndarray, history: np.ndarray, horizon: int) -> dict:
    scored = forecast_metrics(target[:horizon].tolist(), prediction[:horizon], history)
    return {
        "horizon_days": horizon, "mae": scored.mae, "rmse": scored.rmse, "mase": scored.mase,
        "smape": scored.smape, "target_coverage_fraction": scored.target_coverage_fraction,
        "target_missing_count": scored.target_missing_count, "n_valid": scored.n_valid,
    }


def main() -> None:
    expected_hash = PROTOCOL_HASH.read_text(encoding="utf-8").split()[0]
    if sha256(ROOT / "configs/protocol_v1.1.yaml") != expected_hash:
        raise RuntimeError("frozen protocol v1.1 hash mismatch")
    daily = pd.read_parquet(DAILY)
    daily["date"] = pd.to_datetime(daily["date"])
    series_map = {name: frame.set_index("date")["co2_umol_mol"].sort_index()
                  for name, frame in daily.groupby("series_id", sort=True)}
    windows = pd.read_parquet(ELIGIBILITY)
    terminal = windows.loc[windows.experiment.eq("terminal_year") & windows.eligible].copy()
    rolling = windows.loc[windows.experiment.eq("seasonal_rolling")].copy()
    all_four = rolling.groupby("series_id").eligible.all()
    common_ids = set(all_four.index[all_four])
    rolling = rolling.loc[rolling.series_id.isin(common_ids) & rolling.eligible]
    selected = pd.concat([terminal, rolling], ignore_index=True)
    predictions, metrics, failures, fit_diagnostics = [], [], [], []
    completed_windows = 0

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for row in selected.itertuples(index=False):
            label = row.series_id
            cutoff = pd.Timestamp(row.cutoff_date)
            target_dates = pd.date_range(pd.Timestamp(row.target_start), periods=365, freq="D")
            context_dates = pd.date_range(cutoff - pd.Timedelta(days=729), cutoff, freq="D")
            raw_context = series_map[label].reindex(context_dates)
            audit = prepare_context(raw_context.tolist(), max_gap=7, filter_iqr_outliers=True)
            context = pd.Series(np.asarray(audit.values, dtype=float), index=context_dates, name="co2")
            if not np.isfinite(context.to_numpy()).all():
                raise RuntimeError(f"eligible context retained missing values: {label} at {cutoff.date()}")
            if abs(audit.imputed_fraction - float(row.context_imputed_fraction)) > 1 / 730 + 1e-9:
                raise RuntimeError(f"causal cleaning does not reproduce eligibility diagnostics: {label} at {cutoff.date()}")
            target = series_map[label].reindex(target_dates).to_numpy(dtype=float)
            forecasts: dict[str, np.ndarray] = {
                "Naive": np.full(365, float(context.iloc[-1])),
                "Seasonal Naive": seasonal_naive(context, target_dates),
                "Seasonal + Drift": seasonal_naive_drift(context, target_dates),
            }
            try:
                forecasts["ETS"], ets_diagnostic = fit_ets(context, 365)
                if ets_diagnostic["warnings"] or not ets_diagnostic["converged"]:
                    fit_diagnostics.append({"series_id": label, "experiment": row.experiment,
                                            "cutoff_date": cutoff.date().isoformat(), "model": "ETS",
                                            "converged": ets_diagnostic["converged"],
                                            "warnings": "; ".join(ets_diagnostic["warnings"])})
            except Exception as exc:
                failures.append({"series_id": label, "experiment": row.experiment,
                                 "cutoff_date": cutoff.date().isoformat(), "model": "ETS",
                                 "error": f"{type(exc).__name__}: {exc}"})
            try:
                forecasts["Prophet"] = fit_prophet(context, target_dates)
            except Exception as exc:
                failures.append({"series_id": label, "experiment": row.experiment,
                                 "cutoff_date": cutoff.date().isoformat(), "model": "Prophet",
                                 "error": f"{type(exc).__name__}: {exc}"})

            series_metrics = {}
            for model, forecast in forecasts.items():
                if len(forecast) != 365 or not np.isfinite(forecast).all():
                    failures.append({"series_id": label, "experiment": row.experiment,
                                     "cutoff_date": cutoff.date().isoformat(), "model": model,
                                     "error": "forecast had unexpected length or non-finite values"})
                    continue
                series_metrics[model] = {}
                for lead, date, actual, estimate in zip(range(1, 366), target_dates, target, forecast, strict=True):
                    predictions.append({"series_id": label, "station_id": row.station_id,
                                        "experiment": row.experiment, "cutoff_date": cutoff.date(),
                                        "target_date": date, "lead_day": lead, "model": model,
                                        "actual": actual if np.isfinite(actual) else None,
                                        "prediction": float(estimate),
                                        "target_observed": bool(np.isfinite(actual)),
                                        "protocol_sha256": expected_hash})
                for horizon in HORIZONS:
                    result = evaluate(target, forecast, context.to_numpy(), horizon)
                    result.update({"series_id": label, "station_id": row.station_id,
                                   "experiment": row.experiment, "cutoff_date": cutoff.date().isoformat(),
                                   "model": model, "context_raw_missing_fraction": row.context_missing_fraction,
                                   "context_imputed_fraction": audit.imputed_fraction,
                                   "context_longest_gap": audit.longest_gap,
                                   "target_observed_fraction_365": float(np.isfinite(target).mean()),
                                   "protocol_sha256": expected_hash})
                    metrics.append(result)
                    series_metrics[model][horizon] = result
            for horizon in HORIZONS:
                comparator = {model: val for model, by_horizon in series_metrics.items()
                              if (val := by_horizon.get(horizon)) is not None}
                seasonal_mae = comparator.get("Seasonal Naive", {}).get("mae")
                drift_mae = comparator.get("Seasonal + Drift", {}).get("mae")
                for model, by_horizon in series_metrics.items():
                    if horizon in by_horizon:
                        by_horizon[horizon]["skill_vs_seasonal_naive"] = skill_score(by_horizon[horizon]["mae"], seasonal_mae)
                        by_horizon[horizon]["skill_vs_seasonal_drift"] = skill_score(by_horizon[horizon]["mae"], drift_mae)
            completed_windows += 1
            if completed_windows % 10 == 0:
                print(f"completed {completed_windows}/{len(selected)} windows", flush=True)

    pred_frame = pd.DataFrame(predictions)
    metric_frame = pd.DataFrame(metrics)
    pred_frame.to_parquet(OUT_PRED, index=False)
    pred_frame.to_csv(OUT_PRED.with_suffix(".csv"), index=False)
    metric_frame.to_parquet(OUT_METRICS, index=False)
    metric_frame.to_csv(OUT_METRICS.with_suffix(".csv"), index=False)
    pd.DataFrame(failures).to_csv(ROOT / "results/metrics/classical_baseline_failures.csv", index=False)
    pd.DataFrame(fit_diagnostics).to_csv(ROOT / "results/metrics/classical_baseline_diagnostics.csv", index=False)
    grouped = metric_frame.groupby(["experiment", "model", "horizon_days"], as_index=False).agg(
        windows=("mae", "size"), mean_mae=("mae", "mean"), median_mae=("mae", "median"),
        mean_rmse=("rmse", "mean"), median_rmse=("rmse", "median"),
        mean_mase=("mase", "mean"), median_mase=("mase", "median"),
        mean_smape=("smape", "mean"), median_smape=("smape", "median"),
        mean_skill_vs_seasonal_naive=("skill_vs_seasonal_naive", "mean"),
        mean_skill_vs_seasonal_drift=("skill_vs_seasonal_drift", "mean"),
    )
    grouped.to_csv(ROOT / "results/metrics/causal_baseline_summary.csv", index=False)
    grouped.to_parquet(ROOT / "results/metrics/causal_baseline_summary.parquet", index=False)
    summary = {
        "protocol_sha256": expected_hash,
        "terminal_eligible_windows": int(len(terminal)),
        "rolling_common_series": int(len(common_ids)),
        "rolling_common_windows": int(len(rolling)),
        "unique_series_experiment_cutoffs": int(len(selected)),
        "models_completed": sorted(pred_frame.model.unique().tolist()),
        "forecast_rows": int(len(pred_frame)), "metric_rows": int(len(metric_frame)),
        "fit_failures": len(failures), "ets_fit_diagnostic_events": len(fit_diagnostics),
        "ets_nonconverged_fits": int(sum(not item["converged"] for item in fit_diagnostics)),
        "full_tsfm_results_viewed": False,
    }
    OUT_STATUS.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    report = [
        "# Causal baseline benchmark", "",
        f"Protocol SHA-256: `{expected_hash}`. Forecasts were generated from the 730-day causal context after context-only IQR filtering and bounded (<=7-day internal) linear interpolation. The target was never imputed; metrics score observed target days only. Rolling results use the 36-series intersection eligible at all four frozen origins; terminal results use all eligible terminal series.", "",
        f"- Terminal windows: {len(terminal)}; rolling common series: {len(common_ids)} across {len(rolling)} windows.",
        f"- Model fits completed: {', '.join(summary['models_completed'])}.",
        f"- Fit failures: {len(failures)}; ETS convergence/warning events: {len(fit_diagnostics)}. See `results/metrics/classical_baseline_failures.csv` and `results/metrics/classical_baseline_diagnostics.csv`.",
        "- Per-window MAE/RMSE/MASE/sMAPE and skill scores: `results/metrics/causal_baseline_metrics.csv` and `.parquet`.",
        "- Horizon-level mean and median results: `results/metrics/causal_baseline_summary.csv` and `.parquet`.",
        "- Daily predictions and observed-target flags: `results/predictions/causal_baselines.csv` and `.parquet`.",
    ]
    (ROOT / "reports/classical_baselines.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
