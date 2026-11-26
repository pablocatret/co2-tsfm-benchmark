"""Score predictive intervals and forecast structure from frozen TSFM outputs."""

from __future__ import annotations

import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from co2_tsfm.diagnostics import circular_phase_difference_days, harmonic_fit, lag_autocorrelation, spectral_entropy  # noqa: E402

PREDICTIONS = ROOT / "results/predictions/tsfm_ai_benchmark.parquet"
OUT = ROOT / "results/statistics"
REPORT = ROOT / "reports/forecast_calibration_and_structure.md"
KEYS = ["experiment", "series_id", "station_id", "cutoff_date", "model_key"]
QUANTILES = [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95]


def interval_score(y: np.ndarray, lo: np.ndarray, hi: np.ndarray, alpha: float) -> float:
    width = hi - lo
    return float(np.mean(width + (2 / alpha) * np.maximum(lo - y, 0) + (2 / alpha) * np.maximum(y - hi, 0)))


def harmonic_at_indices(y: np.ndarray, indices: np.ndarray, period: float = 365.2425) -> dict[str, float]:
    t = indices.astype(float)
    phase = 2 * np.pi * t / period
    design = np.column_stack([np.ones(len(y)), t, np.cos(phase), np.sin(phase)])
    beta, *_ = np.linalg.lstsq(design, y, rcond=None)
    peak = float(np.arctan2(beta[3], beta[2]) % (2 * np.pi) * period / (2 * np.pi))
    return {"amplitude": float(np.hypot(beta[2], beta[3])), "phase_peak_day": peak}


def main() -> None:
    df = pd.read_parquet(PREDICTIONS)
    rows = []
    for key, group in df.groupby(KEYS, sort=True):
        g = group.sort_values("lead")
        y = g.target.to_numpy(float)
        valid = np.isfinite(y)
        q = {level: g[f"q{level:g}"].to_numpy(float) for level in QUANTILES}
        record = dict(zip(KEYS, key))
        for horizon in [7, 30, 90, 365]:
            mask = valid[:horizon]
            actual = y[:horizon][mask]
            n = len(actual)
            rec = {**record, "horizon_days": horizon, "n_observed": n,
                   "target_coverage": n / horizon if horizon else np.nan}
            if n:
                for level in QUANTILES:
                    estimate = q[level][:horizon][mask]
                    err = actual - estimate
                    rec[f"pinball_q{level:g}"] = float(np.mean(np.maximum(level * err, (level - 1) * err)))
                pairs = [(0.05, 0.95, 0.10), (0.1, 0.9, 0.20), (0.25, 0.75, 0.50)]
                for low, high, alpha in pairs:
                    lo, hi = q[low][:horizon][mask], q[high][:horizon][mask]
                    rec[f"coverage_{int((1-alpha)*100)}"] = float(np.mean((actual >= lo) & (actual <= hi)))
                    rec[f"mean_width_{int((1-alpha)*100)}"] = float(np.mean(hi - lo))
                    rec[f"interval_score_{int((1-alpha)*100)}"] = interval_score(actual, lo, hi, alpha)
                # Equal-weight interval score over 50/80/90% central intervals and median absolute error.
                wis_terms = [0.5 * np.abs(actual - q[0.5][:horizon][mask])]
                for low, high, alpha in pairs:
                    wis_terms.append(alpha / 2 * (
                        q[high][:horizon][mask] - q[low][:horizon][mask]
                        + 2 / alpha * np.maximum(q[low][:horizon][mask] - actual, 0)
                        + 2 / alpha * np.maximum(actual - q[high][:horizon][mask], 0)))
                rec["wis"] = float(np.mean(np.sum(wis_terms, axis=0) / 3.5))
            rows.append(rec)

        pred = g.prediction_mean.to_numpy(float)
        # Structural scores over the full year are only paired to target for complete target windows.
        actual_full = y
        complete = bool(np.isfinite(actual_full).all())
        pfit = harmonic_fit(pred)
        struct = {**record, "prediction_annual_amplitude": pfit["annual_amplitude"],
                  "prediction_phase_peak_day": pfit["annual_phase_peak_day"],
                  "prediction_spectral_entropy": spectral_entropy(pred),
                  "prediction_lag365_autocorrelation": np.nan,
                  "target_window_complete": complete}
        # A 365-point vector has no within-series pairs at lag 365; report NA by design.
        if complete:
            yfit = harmonic_fit(actual_full)
            struct.update({"target_annual_amplitude": yfit["annual_amplitude"],
                           "target_phase_peak_day": yfit["annual_phase_peak_day"],
                           "amplitude_abs_error": abs(pfit["annual_amplitude"] - yfit["annual_amplitude"]),
                           "phase_abs_error_days": abs(circular_phase_difference_days(
                               pfit["annual_phase_peak_day"], yfit["annual_phase_peak_day"])),
                           "target_spectral_entropy": spectral_entropy(actual_full),
                           "spectral_entropy_abs_error": abs(spectral_entropy(pred) - spectral_entropy(actual_full))})
        else:
            struct.update({"target_annual_amplitude": np.nan, "target_phase_peak_day": np.nan,
                           "amplitude_abs_error": np.nan, "phase_abs_error_days": np.nan,
                           "target_spectral_entropy": np.nan, "spectral_entropy_abs_error": np.nan})
        # Retain observed-time locations for the harmonic fit as a diagnostic, without target imputation.
        if valid.sum() >= 4:
            yvalidfit = harmonic_at_indices(y[valid], np.flatnonzero(valid))
            struct["target_observed_only_annual_amplitude"] = yvalidfit["amplitude"]
            struct["target_observed_only_phase_peak_day"] = yvalidfit["phase_peak_day"]
            struct["observed_only_amplitude_abs_error"] = abs(pfit["annual_amplitude"] - yvalidfit["amplitude"])
            struct["observed_only_phase_abs_error_days"] = abs(circular_phase_difference_days(
                pfit["annual_phase_peak_day"], yvalidfit["phase_peak_day"]))
        else:
            for col in ["target_observed_only_annual_amplitude", "target_observed_only_phase_peak_day",
                        "observed_only_amplitude_abs_error", "observed_only_phase_abs_error_days"]:
                struct[col] = np.nan
        # Store structural record separately below.
        structural.append(struct)

    prob = pd.DataFrame(rows)
    structural_df = pd.DataFrame(structural)
    integrity_rows = []
    all_prediction = pd.read_parquet(PREDICTIONS)
    for model, group in all_prediction.groupby("model_key"):
        for low, high in zip(QUANTILES, QUANTILES[1:]):
            lo = group[f"q{low:g}"].to_numpy(float)
            hi = group[f"q{high:g}"].to_numpy(float)
            integrity_rows.append({"model_key": model, "lower_level": low, "upper_level": high,
                                   "rows": len(group), "crossing_rows": int(np.sum(lo > hi)),
                                   "crossing_fraction": float(np.mean(lo > hi)),
                                   "equal_rows": int(np.sum(np.isclose(lo, hi))),
                                   "equal_fraction": float(np.mean(np.isclose(lo, hi))),
                                   "median_gap": float(np.median(hi - lo)),
                                   "minimum_gap": float(np.min(hi - lo))})
    integrity = pd.DataFrame(integrity_rows)
    OUT.mkdir(parents=True, exist_ok=True)
    prob.to_parquet(OUT / "probabilistic_calibration.parquet", index=False)
    prob.to_csv(OUT / "probabilistic_calibration.csv", index=False)
    structural_df.to_parquet(OUT / "forecast_structure.parquet", index=False)
    structural_df.to_csv(OUT / "forecast_structure.csv", index=False)
    integrity.to_parquet(OUT / "quantile_integrity.parquet", index=False)
    integrity.to_csv(OUT / "quantile_integrity.csv", index=False)
    groups = prob.groupby(["experiment", "model_key", "horizon_days"], dropna=False)
    lines = ["# Probabilistic calibration and forecast structure", "",
             f"Computed from stored TSFM.ai outputs on {datetime.now(UTC).date().isoformat()}. These are descriptive secondary metrics; they were not additional preregistered primary endpoints.", "",
             "## Probabilistic forecast metrics", "",
             "Coverage, interval width, interval score, quantile pinball loss, and weighted interval score (WIS) are computed over observed targets only; targets are never filled. WIS uses the median and central 50%, 80%, and 90% intervals, with the standard denominator K + 0.5 for K=3 intervals.", "",
             "| Experiment | Model | Horizon | Cases | Mean WIS | 50% coverage | 80% coverage | 90% coverage |", "|---|---|---:|---:|---:|---:|---:|---:|"]
    for (exp, model, horizon), g in groups:
        lines.append(f"| {exp} | {model} | {horizon} | {len(g)} | {g.wis.mean():.4f} | {g.coverage_50.mean():.3f} | {g.coverage_80.mean():.3f} | {g.coverage_90.mean():.3f} |")
    lines += ["", "Coverage and WIS use the provider-returned quantiles as labelled; no rearrangement or calibration was applied. Quantile crossing/equality was audited because it affects interpretation:", "",
              "| Model | Adjacent levels | Crossing rows | Equal rows | Median upper-minus-lower |", "|---|---|---:|---:|---:|"]
    for r in integrity.itertuples(index=False):
        lines.append(f"| {r.model_key} | {r.lower_level:g}–{r.upper_level:g} | {r.crossing_rows}/{r.rows} ({r.crossing_fraction:.3%}) | {r.equal_rows}/{r.rows} ({r.equal_fraction:.3%}) | {r.median_gap:.3f} |")
    lines += ["", "Interpretation note: TimesFM 2.5 returns identical q0.05/q0.1 and q0.9/q0.95 values throughout, and q0.1 exceeds q0.25 throughout. Its nominal 80% and 90% coverage therefore coincide, and the full quantile set is nonmonotone. Its interval scores are retained as returned-output diagnostics, but its nominal calibration metrics should be treated as invalid until the provider's quantile mapping is clarified. No repair was applied.", ""]
    complete_n = int(structural_df.target_window_complete.sum())
    lines += ["", "## Annual-cycle and spectral fidelity", "",
              f"The paired full-window structural comparison has {complete_n}/{len(structural_df)} complete target years. Incomplete target years are not interpolated; observed-only harmonic diagnostics are also saved separately. Annual amplitude and phase use an intercept, linear trend, and annual harmonic. Spectral entropy is normalized periodogram entropy.", "",
              "A lag-365 autocorrelation is undefined for a 365-point forecast because there are no pairs separated by 365 days; it is intentionally recorded as missing rather than estimated from an artificial extension. Per-case values are in `results/statistics/forecast_structure.csv`.", "",
              "| Experiment | Model | Complete target cases | Mean amplitude error | Mean circular phase error (days) | Mean entropy error |", "|---|---|---:|---:|---:|---:|"]
    for (exp, model), g in structural_df.groupby(["experiment", "model_key"]):
        lines.append(f"| {exp} | {model} | {int(g.target_window_complete.sum())}/{len(g)} | {g.amplitude_abs_error.mean():.4f} | {g.phase_abs_error_days.mean():.2f} | {g.spectral_entropy_abs_error.mean():.4f} |")
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    (OUT / "forecast_diagnostics_metadata.json").write_text(json.dumps({
        "computed_utc": datetime.now(UTC).isoformat(), "prediction_source": str(PREDICTIONS.relative_to(ROOT)),
        "probabilistic_rows": len(prob), "structural_rows": len(structural_df),
        "quantile_integrity_rows": len(integrity),
        "complete_target_years": complete_n, "target_imputation": False,
        "lag365_on_365_point_forecast": "undefined; recorded as missing",
        "metrics_are_supplemental_descriptive_not_preregistered_primary_endpoints": True,
    }, indent=2), encoding="utf-8")
    print(json.dumps({"probabilistic_rows": len(prob), "structural_rows": len(structural_df),
                      "complete_target_years": complete_n, "report": str(REPORT)}, indent=2))


if __name__ == "__main__":
    structural: list[dict] = []
    main()
