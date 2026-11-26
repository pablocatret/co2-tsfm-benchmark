"""Post-hoc environmental skill analysis from frozen CO2 benchmark outputs.

No forecasting or inference is performed. All historical signal descriptors are
calculated from observed daily values within the 730-day pre-cutoff context.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/metrics/environmental_skill"
FIGDATA = ROOT / "results/figure_data"
FIGURES = ROOT / "results/figures"
N_BOOT = 5000
SEED = 20261001
PERIOD = 365.2425


def write_pair(df: pd.DataFrame, stem: Path) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(stem.with_suffix(".csv"), index=False)
    df.to_parquet(stem.with_suffix(".parquet"), index=False)


def describe_context(values: pd.Series, dates: pd.Series) -> dict[str, float]:
    """Fit a linear trend plus annual harmonic to observed context days only."""
    valid = values.notna().to_numpy()
    y = values.to_numpy(dtype=float)[valid]
    t = (dates.to_numpy(dtype="datetime64[D]")[valid] - dates.min().to_datetime64().astype("datetime64[D]")).astype(float)
    n_calendar = len(values)
    if len(y) < 100:
        return {"context_observed_days": len(y), "context_missing_fraction": 1-len(y)/n_calendar,
                "context_annual_amplitude": np.nan, "context_harmonic_r2": np.nan,
                "context_residual_sd": np.nan, "context_observed_sd": float(np.std(y, ddof=1)) if len(y)>1 else np.nan}
    angle = 2 * np.pi * t / PERIOD
    design = np.column_stack([np.ones(len(t)), t, np.cos(angle), np.sin(angle)])
    beta, *_ = np.linalg.lstsq(design, y, rcond=None)
    fitted = design @ beta
    residual = y - fitted
    amplitude = float(np.hypot(beta[2], beta[3]))
    total_var = float(np.var(y, ddof=1))
    strength = float(1 - np.var(residual, ddof=1) / total_var) if total_var > 0 else np.nan
    return {
        "context_observed_days": int(len(y)),
        "context_missing_fraction": float(1 - len(y) / n_calendar),
        "context_annual_amplitude": amplitude,
        "context_harmonic_r2": strength,
        "context_residual_sd": float(np.std(residual, ddof=1)),
        "context_observed_sd": float(np.std(y, ddof=1)),
    }


def bootstrap_rho(x: np.ndarray, y: np.ndarray, rng: np.random.Generator) -> tuple[float, float, float]:
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 4 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return np.nan, np.nan, np.nan
    rho = float(spearmanr(x, y).statistic)
    idx = rng.integers(0, len(x), size=(N_BOOT, len(x)))
    vals = np.array([spearmanr(x[row], y[row]).statistic for row in idx])
    vals = vals[np.isfinite(vals)]
    lo, hi = np.quantile(vals, [0.025, 0.975]) if len(vals) else (np.nan, np.nan)
    return rho, float(lo), float(hi)


def main() -> None:
    daily = pd.read_parquet(ROOT / "data/derived/daily_series.parquet")
    meta = pd.read_parquet(ROOT / "data/derived/dataset_audit.parquet")
    meta = meta.drop_duplicates("station_id")[
        ["station_id", "station_name", "latitude", "elevation_m", "esa_land_cover", "koppen_class"]
    ]
    scores = pd.read_parquet(ROOT / "results/statistics/paper_station_level_scores.parquet")
    primary = scores[(scores.horizon_days == 365) & scores.method.isin(
        ["chronos_2", "Prophet", "Seasonal Naive", "sundial", "timesfm_2_5"]
    )].copy()
    primary["method"] = primary.method.replace({"chronos_2": "Chronos-2", "sundial": "Sundial", "timesfm_2_5": "TimesFM 2.5"})

    # Exact 365-day forecast windows/origins, restricted to the common scored set.
    preds = pd.read_parquet(ROOT / "results/metrics/tsfm_ai_benchmark.parquet")
    windows = preds[(preds.horizon_days == 365) & (preds.model_key == "chronos_2")][
        ["experiment", "series_id", "station_id", "cutoff_date"]
    ].drop_duplicates()
    daily["date"] = pd.to_datetime(daily.date)
    rows: list[dict] = []
    for w in windows.itertuples(index=False):
        cutoff = pd.Timestamp(w.cutoff_date)
        start = cutoff - pd.Timedelta(days=729)
        series = daily[(daily.series_id == w.series_id) & (daily.date.between(start, cutoff))].copy()
        calendar = pd.date_range(start, cutoff, freq="D")
        values = series.set_index("date").co2_umol_mol.reindex(calendar)
        desc = describe_context(values.reset_index(drop=True), pd.Series(calendar))
        rows.append({"experiment": w.experiment, "series_id": w.series_id, "station_id": w.station_id,
                     "cutoff_date": str(cutoff.date()), "context_days": 730, **desc})
    context_series = pd.DataFrame(rows)
    context_station = (context_series.groupby(["experiment", "station_id"], as_index=False)
                       .agg(**{c: (c, "mean") for c in ["context_observed_days", "context_missing_fraction",
                             "context_annual_amplitude", "context_harmonic_r2",
                             "context_residual_sd", "context_observed_sd"]},
                            n_context_windows=("series_id", "size"),
                            n_context_series=("series_id", "nunique")))

    wide = primary.pivot(index=["experiment", "station_id"], columns="method", values="mae").reset_index()
    for expected in ["Chronos-2", "Prophet", "Seasonal Naive", "Sundial", "TimesFM 2.5"]:
        if expected not in wide.columns:
            wide[expected] = np.nan
    wide["delta_chronos_prophet"] = wide["Prophet"] - wide["Chronos-2"]
    wide["delta_chronos_seasonal_naive"] = wide["Seasonal Naive"] - wide["Chronos-2"]
    station = (wide.merge(context_station, on=["experiment", "station_id"], how="left", validate="one_to_one")
               .merge(meta, on="station_id", how="left", validate="many_to_one"))

    # Context-length benefit, paired within station-height-origin case.
    ab = pd.read_parquet(ROOT / "results/context_ablation/context_ablation_metrics.parquet")
    ab = ab[(ab.model_key == "chronos_2") & (ab.horizon_days == 365) & ab.context_days.isin([365, 1024])]
    ab = ab.pivot(index=["experiment", "series_id", "station_id", "cutoff_date"],
                  columns="context_days", values="mae").reset_index()
    ab = ab.dropna(subset=[365, 1024])
    ab["benefit_365_to_1024"] = ab[365] - ab[1024]
    station_benefit = (ab.groupby(["experiment", "station_id"], as_index=False)
                       .agg(context_benefit_365_to_1024=("benefit_365_to_1024", "mean"),
                            n_paired_context_cases=("series_id", "size")))
    station = station.merge(station_benefit, on=["experiment", "station_id"], how="left", validate="one_to_one")
    station["relative_chronos_advantage_vs_prophet_pct"] = 100 * station.delta_chronos_prophet / station.Prophet

    rng = np.random.default_rng(SEED)
    metrics = ["Chronos-2", "delta_chronos_prophet", "delta_chronos_seasonal_naive"]
    descriptors = ["latitude", "elevation_m", "context_annual_amplitude", "context_harmonic_r2",
                   "context_residual_sd", "context_missing_fraction"]
    assoc = []
    for exp, cell in station.groupby("experiment"):
        for outcome in metrics:
            for descriptor in descriptors:
                rho, lo, hi = bootstrap_rho(cell[descriptor].to_numpy(float), cell[outcome].to_numpy(float), rng)
                assoc.append({"experiment": exp, "outcome": outcome, "descriptor": descriptor,
                              "n_stations": int((cell[descriptor].notna() & cell[outcome].notna()).sum()),
                              "spearman_rho": rho, "bootstrap_ci95_lower": lo,
                              "bootstrap_ci95_upper": hi, "p_value": np.nan,
                              "interpretation": "exploratory; station bootstrap; no multiplicity testing"})
        # The pre-specified context-benefit question is assessed against amplitude and harmonic strength only.
        for descriptor in ["context_annual_amplitude", "context_harmonic_r2"]:
            rho, lo, hi = bootstrap_rho(cell[descriptor].to_numpy(float), cell.context_benefit_365_to_1024.to_numpy(float), rng)
            assoc.append({"experiment": exp, "outcome": "context_benefit_365_to_1024", "descriptor": descriptor,
                          "n_stations": int((cell[descriptor].notna() & cell.context_benefit_365_to_1024.notna()).sum()),
                          "spearman_rho": rho, "bootstrap_ci95_lower": lo,
                          "bootstrap_ci95_upper": hi, "p_value": np.nan,
                          "interpretation": "exploratory; station bootstrap; no multiplicity testing"})
    associations = pd.DataFrame(assoc)

    categories = []
    for exp, cell in station.groupby("experiment"):
        for field in ["esa_land_cover", "koppen_class"]:
            for category, group in cell.groupby(field, dropna=False):
                for outcome in ["Chronos-2", "delta_chronos_prophet"]:
                    categories.append({"experiment": exp, "classification": field, "category": category,
                                       "outcome": outcome, "n_stations": int(group.station_id.nunique()),
                                       "median": float(group[outcome].median()),
                                       "q1": float(group[outcome].quantile(.25)),
                                       "q3": float(group[outcome].quantile(.75)),
                                       "summary_status": "descriptive" if group.station_id.nunique() >= 3 else "n<3; no category summary interpretation"})
    category_summary = pd.DataFrame(categories)

    OUT.mkdir(parents=True, exist_ok=True)
    write_pair(context_series, OUT / "context_descriptors_by_window")
    write_pair(station, OUT / "station_environmental_skill")
    write_pair(associations, OUT / "exploratory_spearman_associations")
    write_pair(category_summary, OUT / "classification_descriptive_summary")
    FIGDATA.mkdir(parents=True, exist_ok=True)
    station.to_parquet(FIGDATA / "environmental_skill.parquet", index=False)
    station.to_csv(FIGDATA / "environmental_skill.csv", index=False)
    make_figure(station)


def make_figure(station: pd.DataFrame) -> None:
    """Supplementary diagnostic plots; no gradient is asserted from them."""
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(10.3, 7.4), constrained_layout=True)
    colors = {"terminal_year": "#175CD3", "seasonal_rolling": "#039855"}
    for exp, d in station.groupby("experiment"):
        label = "Terminal" if exp == "terminal_year" else "Rolling-origin"
        axes[0, 0].scatter(d.latitude, d["Chronos-2"], s=38, alpha=.82, color=colors[exp], label=label,
                           edgecolor="white", linewidth=.4)
        axes[0, 1].scatter(d.latitude, d.delta_chronos_prophet, s=38, alpha=.82, color=colors[exp], label=label,
                           edgecolor="white", linewidth=.4)
        axes[1, 0].scatter(d.context_harmonic_r2, d["Chronos-2"], s=38, alpha=.82, color=colors[exp],
                           edgecolor="white", linewidth=.4)
        axes[1, 1].scatter(d.context_harmonic_r2, d.context_benefit_365_to_1024, s=38, alpha=.82,
                           color=colors[exp], label=label, edgecolor="white", linewidth=.4)
    axes[0, 0].set(xlabel="Latitude (°N)", ylabel="Chronos-2 station mean MAE (µmol mol⁻¹)")
    axes[0, 1].axhline(0, color="#667085", lw=.8, ls="--")
    axes[0, 1].set(xlabel="Latitude (°N)", ylabel="MAE advantage: Prophet − Chronos-2 (µmol mol⁻¹)")
    axes[1, 0].set(xlabel="730-day context trend + annual harmonic $R^2$", ylabel="Chronos-2 station mean MAE (µmol mol⁻¹)")
    axes[1, 1].axhline(0, color="#667085", lw=.8, ls="--")
    axes[1, 1].set(xlabel="730-day context trend + annual harmonic $R^2$",
                    ylabel=r"MAE$_{365}$ − MAE$_{1024}$ (µmol mol$^{-1}$)")
    # Keep absolute MAE axes anchored at zero. Signed contrasts retain zero
    # as their center and use symmetric limits so every station is visible.
    for ax in (axes[0, 0], axes[1, 0]):
        values = [np.asarray(coll.get_offsets())[:, 1] for coll in ax.collections if len(coll.get_offsets())]
        ymax = max((float(np.nanmax(v)) for v in values), default=0.0)
        ax.set_ylim(0, ymax * 1.06 if ymax > 0 else 1.0)
    for ax in (axes[0, 1], axes[1, 1]):
        values = [np.asarray(coll.get_offsets())[:, 1] for coll in ax.collections if len(coll.get_offsets())]
        max_abs = max((float(np.nanmax(np.abs(v))) for v in values), default=0.0)
        bound = max_abs * 1.06 if max_abs > 0 else 1.0
        ax.set_ylim(-bound, bound)
    for ax, letter in zip(axes.flat, "abcd"):
        ax.text(0.0, 1.025, f"{letter})", transform=ax.transAxes, ha="left", va="bottom",
                fontsize=10, fontweight="bold", color="#101828", clip_on=False)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#EAECF0", lw=.7)
    axes[0, 0].legend(frameon=False, loc="best")
    fig.savefig(FIGURES / "environmental_skill_supplementary.png", dpi=240, bbox_inches="tight")
    fig.savefig(FIGURES / "environmental_skill_supplementary.pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
