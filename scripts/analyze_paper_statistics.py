"""Station-level, paired statistical analysis for the paper tables.

This is an explicitly supplemental analysis: protocol v1.1 specified physical
station inference, station-cluster bootstrap CIs, paired station/origin contrasts,
and Holm correction, but did not enumerate the exact contrasts or paired test.
"""

from __future__ import annotations

import itertools
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TSFM_PATH = ROOT / "results/metrics/tsfm_ai_benchmark.parquet"
BASELINE_PATH = ROOT / "results/metrics/causal_baseline_metrics.parquet"
OUT = ROOT / "results/statistics"
REPORT = ROOT / "reports/paper_statistical_analysis.md"
SEED = 20261001
BOOTSTRAPS = 10_000
HORIZONS = [7, 30, 90, 365]
TSFM_NAMES = ["chronos_2", "timesfm_2_5", "sundial"]
BASELINE_NAMES = ["Naive", "Seasonal Naive", "Seasonal + Drift", "ETS", "Prophet"]
LABELS = {
    "chronos_2": "Chronos-2",
    "timesfm_2_5": "TimesFM 2.5",
    "sundial": "Sundial Base 128M",
    "Naive": "Naive",
    "Seasonal Naive": "Seasonal Naive",
    "Seasonal + Drift": "Seasonal + Drift",
    "ETS": "ETS",
    "Prophet": "Prophet",
}
JOIN = ["experiment", "series_id", "station_id", "cutoff_date", "horizon_days"]
SCORES = ["mae", "rmse", "mase", "smape"]


def bootstrap_ci(values: np.ndarray, rng: np.random.Generator) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    draws = rng.integers(0, len(values), size=(BOOTSTRAPS, len(values)))
    means = values[draws].mean(axis=1)
    low, high = np.quantile(means, [0.025, 0.975])
    return float(low), float(high)


def exact_sign_flip_p(values: np.ndarray) -> float:
    """Two-sided exact station sign-flip test of a zero mean paired difference."""
    values = np.asarray(values, dtype=float)
    values = values[np.abs(values) > 1e-12]
    n = len(values)
    if n == 0:
        return 1.0
    if n > 22:
        raise ValueError(f"Exact sign-flip test expects <=22 stations, received {n}.")
    observed = abs(float(values.mean()))
    codes = np.arange(1 << n, dtype=np.uint32)[:, None]
    bits = np.arange(n, dtype=np.uint32)[None, :]
    signs = (((codes >> bits) & 1).astype(np.int8) * 2) - 1
    permuted_means = (signs @ values) / n
    return float(np.count_nonzero(np.abs(permuted_means) >= observed - 1e-12) / len(permuted_means))


def holm_adjust(p_values: list[float]) -> np.ndarray:
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    adjusted_sorted = np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order])
    adjusted = np.empty_like(adjusted_sorted)
    adjusted[order] = np.minimum(adjusted_sorted, 1.0)
    if np.any(adjusted + 1e-14 < p) or np.any(np.diff(adjusted[order]) < -1e-14):
        raise RuntimeError("Holm adjustment failed monotonicity or p-value lower-bound checks.")
    return adjusted


def main() -> None:
    tsfm = pd.read_parquet(TSFM_PATH)
    baseline = pd.read_parquet(BASELINE_PATH)
    tsfm = tsfm.loc[tsfm.model_key.isin(TSFM_NAMES), JOIN + SCORES + ["model_key"]].rename(
        columns={"model_key": "method"}
    )
    baseline = baseline.loc[baseline.model.isin(BASELINE_NAMES), JOIN + SCORES + ["model"]].rename(
        columns={"model": "method"}
    )
    predictions = pd.concat([tsfm, baseline], ignore_index=True)

    # Retain only the exact paired window set with complete TSFM coverage.
    paired_windows = tsfm[JOIN].drop_duplicates()
    predictions = predictions.merge(paired_windows, on=JOIN, how="inner", validate="many_to_one")
    if predictions.duplicated(JOIN + ["method"]).any():
        raise RuntimeError("Duplicate method/window metric rows found; paired analysis aborted.")
    method_counts = predictions.groupby(["experiment", "method", "horizon_days"]).size()
    expected_by_experiment = {"terminal_year": 45, "seasonal_rolling": 144}
    for experiment, expected in expected_by_experiment.items():
        exp = predictions.loc[predictions.experiment == experiment]
        n_methods = exp.method.nunique()
        counts = exp.groupby(["method", "horizon_days"]).size()
        if n_methods != 8 or not (counts == expected).all():
            raise RuntimeError(f"Incomplete paired cells for {experiment}: methods={n_methods}; counts={counts.to_dict()}")

    station = (predictions.groupby(["experiment", "horizon_days", "station_id", "method"], as_index=False)
               .agg(**{score: (score, "mean") for score in SCORES},
                    n_series_windows=("series_id", "size"),
                    n_height_series=("series_id", "nunique")))
    station["method_label"] = station.method.map(LABELS)
    OUT.mkdir(parents=True, exist_ok=True)
    station.to_csv(OUT / "paper_station_level_scores.csv", index=False)
    station.to_parquet(OUT / "paper_station_level_scores.parquet", index=False)

    rng = np.random.default_rng(SEED)
    summaries = []
    for (experiment, horizon, method), group in station.groupby(["experiment", "horizon_days", "method"]):
        row = {
            "experiment": experiment, "horizon_days": int(horizon), "method": method,
            "method_label": LABELS[method], "n_stations": int(group.station_id.nunique()),
            "mean_station_mae": float(group.mae.mean()),
            "mean_station_rmse": float(group.rmse.mean()),
            "mean_station_mase": float(group.mase.mean()),
            "mean_station_smape": float(group.smape.mean()),
        }
        lo, hi = bootstrap_ci(group.mae.to_numpy(), rng)
        row["mae_ci95_lower"] = lo
        row["mae_ci95_upper"] = hi
        summaries.append(row)
    summary = pd.DataFrame(summaries)
    summary.to_csv(OUT / "paper_station_level_summary.csv", index=False)
    summary.to_parquet(OUT / "paper_station_level_summary.parquet", index=False)

    # Registered TSFM-vs-baseline and TSFM-vs-TSFM comparisons, each matched by
    # station after averaging all matched heights/origins inside that station.
    model_pairs = [(m, b) for m in TSFM_NAMES for b in BASELINE_NAMES]
    model_pairs += list(itertools.combinations(TSFM_NAMES, 2))
    contrasts = []
    for experiment in ["terminal_year", "seasonal_rolling"]:
        for horizon in HORIZONS:
            cell = station.loc[(station.experiment == experiment) & (station.horizon_days == horizon)]
            wide = cell.pivot(index="station_id", columns="method", values="mae")
            for candidate, comparator in model_pairs:
                pair = wide[[candidate, comparator]].dropna()
                delta = pair[candidate].to_numpy() - pair[comparator].to_numpy()
                lo, hi = bootstrap_ci(delta, rng)
                p_value = exact_sign_flip_p(delta)
                contrasts.append({
                    "experiment": experiment, "horizon_days": horizon,
                    "candidate": candidate, "candidate_label": LABELS[candidate],
                    "comparator": comparator, "comparator_label": LABELS[comparator],
                    "n_physical_stations": len(pair),
                    "n_nonzero_station_differences": int(np.count_nonzero(np.abs(delta) > 1e-12)),
                    "mean_station_mae_candidate": float(pair[candidate].mean()),
                    "mean_station_mae_comparator": float(pair[comparator].mean()),
                    "mean_paired_delta_mae": float(delta.mean()),
                    "median_paired_delta_mae": float(np.median(delta)),
                    "delta_ci95_lower": lo, "delta_ci95_upper": hi,
                    "candidate_better_station_fraction": float(np.mean(delta < 0)),
                    "paired_sign_flip_p_two_sided": p_value,
                })
    contrast_frame = pd.DataFrame(contrasts)
    contrast_frame["p_holm_global"] = holm_adjust(contrast_frame.paired_sign_flip_p_two_sided.tolist())
    contrast_frame["holm_significant_0_05"] = contrast_frame.p_holm_global < 0.05
    contrast_frame.to_csv(OUT / "paper_paired_contrasts.csv", index=False)
    contrast_frame.to_parquet(OUT / "paper_paired_contrasts.parquet", index=False)

    # Full paper-ready mean table across all registered horizons, equally weighted
    # over physical stations; CIs resample station IDs, not height series/origins.
    perf_lines = ["| Experiment | Horizon | Method | Stations | MAE (95% CI) | RMSE | MASE | sMAPE |",
                  "|---|---:|---|---:|---:|---:|---:|---:|"]
    order = {name: i for i, name in enumerate([*TSFM_NAMES, *BASELINE_NAMES])}
    summary = summary.assign(_order=summary.method.map(order)).sort_values(
        ["experiment", "horizon_days", "_order"]
    )
    for row in summary.itertuples(index=False):
        perf_lines.append(
            f"| {row.experiment} | {row.horizon_days} | {row.method_label} | {row.n_stations} | "
            f"{row.mean_station_mae:.3f} ({row.mae_ci95_lower:.3f}, {row.mae_ci95_upper:.3f}) | "
            f"{row.mean_station_rmse:.3f} | {row.mean_station_mase:.3f} | {row.mean_station_smape:.5f} |"
        )

    sig = contrast_frame.loc[contrast_frame.holm_significant_0_05].sort_values("p_holm_global")
    if len(sig):
        sig_lines = ["| Experiment | Horizon | Contrast (Δ MAE) | Mean Δ (95% CI) | Exact p | Global Holm p |",
                     "|---|---:|---|---:|---:|---:|"]
        for row in sig.itertuples(index=False):
            sig_lines.append(
                f"| {row.experiment} | {row.horizon_days} | {row.candidate_label} − {row.comparator_label} | "
                f"{row.mean_paired_delta_mae:.3f} ({row.delta_ci95_lower:.3f}, {row.delta_ci95_upper:.3f}) | "
                f"{row.paired_sign_flip_p_two_sided:.5g} | {row.p_holm_global:.5g} |"
            )
        sig_table = "\n".join(sig_lines)
    else:
        sig_table = "No contrast survived global Holm correction at alpha=0.05."

    methods = (
        "## Statistical methods\n\n"
        "The inferential unit is the physical station. For each station, method, experiment, and horizon, "
        "per-height-series/per-origin MAE values were averaged first; stations then receive equal weight. "
        "Rolling-origin scores average the four matched cutoffs and all eligible height series within a station. "
        "Terminal-year and rolling-origin experiments are analyzed separately. All comparisons use the exact "
        "matched windows shared by the three complete hosted models and five classical baselines.\n\n"
        "The effect is candidate MAE minus comparator MAE, in micromoles per mole; negative values favor the candidate. "
        f"95% percentile confidence intervals use {BOOTSTRAPS:,} paired physical-station bootstrap resamples, "
        f"seed {SEED}. Two-sided exact station-level sign-flip tests assess a zero mean paired MAE difference; "
        "Holm adjustment is applied globally across all 144 contrasts defined in this analysis (3 hosted-vs-5 baseline "
        "comparisons plus 3 hosted-model pairwise comparisons × 2 experiments × 4 horizons). Alpha is 0.05.\n\n"
        "Protocol v1.1 specified station-cluster bootstrap intervals, matched station/origin comparisons, and Holm "
        "correction, but did not freeze the exact test statistic or contrast family. This report therefore records "
        "those operational choices as a transparent supplemental analysis, not as a protocol amendment. The exact "
        "test and global 144-contrast family were chosen after hosted model outputs had been inspected; p-values are "
        "therefore exploratory/post hoc and should be labelled as such. Because "
        "only three hosted models returned complete outputs, no five-model TSFM ranking or conclusion is made.\n"
    )
    report_text = (
        "# Statistical analysis for the paper\n\n"
        "Analysis is limited to complete TSFM.ai forecasts from Chronos-2, TimesFM 2.5, and Sundial and the five "
        "causal baselines. TiRex-2 and Timer-S1 remain provider failures and are reported separately in the inference "
        "reliability report; they are not assigned forecast scores. Primary outcome is MAE; RMSE, MASE, and sMAPE "
        "are descriptive secondary outcomes. Units are µmol mol⁻¹.\n\n"
        + methods + "\n## Station-weighted performance\n\n"
        + "Means and intervals are equal-weight averages over physical stations. Complete cell-level tables and station "
        "summaries are available in `results/statistics/paper_station_level_summary.csv`; the paired contrast family "
        "is in `results/statistics/paper_paired_contrasts.csv`.\n\n"
        + "\n".join(perf_lines)
        + "\n\n## Contrasts surviving multiplicity correction\n\n"
        + sig_table
        + "\n\nAll 144 contrasts, unadjusted exact p-values, globally Holm-adjusted p-values, paired station deltas, "
        "bootstrap intervals, and the fraction of stations favoring each candidate are retained in the paired-contrast CSV/Parquet.\n"
    )
    REPORT.write_text(report_text, encoding="utf-8")

    metadata = {
        "generated_utc": datetime.now(UTC).isoformat(),
        "seed": SEED, "bootstrap_replicates": BOOTSTRAPS,
        "physical_station_inferential_unit": True,
        "station_counts": station.groupby("experiment").station_id.nunique().to_dict(),
        "contrasts": len(contrast_frame),
        "holm_family_size": len(contrast_frame),
        "holm_significant_contrasts": int(contrast_frame.holm_significant_0_05.sum()),
        "complete_hosted_models": TSFM_NAMES,
        "model_failures_excluded_from_scores": ["tirex_2", "timer_s1"],
        "outputs": [
            "results/statistics/paper_station_level_scores.csv",
            "results/statistics/paper_station_level_summary.csv",
            "results/statistics/paper_paired_contrasts.csv",
            "reports/paper_statistical_analysis.md",
        ],
    }
    (OUT / "paper_analysis_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
