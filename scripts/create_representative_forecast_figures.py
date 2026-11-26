"""Render representative terminal-year forecasts from frozen predictions.

The examples are chosen by a deterministic climate-stratified rule, without
using forecast errors or model rankings. No inference is performed here.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
COHORT = ROOT / "data/derived/primary_cohort.parquet"
DAILY = ROOT / "data/derived/daily_series.parquet"
ELIGIBILITY = ROOT / "results/manifests/eligibility_manifest.parquet"
TSFM = ROOT / "results/predictions/tsfm_ai_benchmark.parquet"
BASELINES = ROOT / "results/predictions/causal_baselines.parquet"
OUT = ROOT / "results/figures"
OUT.mkdir(parents=True, exist_ok=True)

# Select four broad, populated climate strata before examining predictions.
CLIMATE_STRATA = ["Cfa", "Cfb", "Dfb", "ET"]
COLORS = {
    "Chronos-2": "#175CD3",
    "Prophet": "#C4320A",
}
LINE_STYLES = {
    "Chronos-2": "-",
    "Prophet": (0, (7, 2)),
}
MARKERS = {
    "Chronos-2": "o",
    "Prophet": "D",
}
TSFM_LABELS = {
    "chronos_2": "Chronos-2",
}
BASELINE_MODELS = ["Prophet"]


def choose_examples(cohort: pd.DataFrame, eligibility: pd.DataFrame) -> pd.DataFrame:
    eligible = eligibility.loc[
        eligibility.experiment.eq("terminal_year") & eligibility.eligible,
        ["series_id", "station_id", "cutoff_date", "target_coverage_fraction"],
    ]
    candidates = cohort.merge(eligible, left_on="station_height_label", right_on="series_id")
    candidates = candidates.sort_values(["station_id_x", "sampling_height", "series_id"])
    selected = []
    for climate in CLIMATE_STRATA:
        matches = candidates.loc[candidates.koppen_class.eq(climate)]
        if matches.empty:
            raise RuntimeError(f"No terminal-eligible series for climate stratum {climate}")
        # Lexicographically first eligible station, then lowest eligible height.
        selected.append(matches.iloc[0])
    result = pd.DataFrame(selected).rename(columns={"station_id_x": "station_code"})
    result["selection_rule"] = (
        "first terminal-eligible station-height by station code and ascending height "
        "within a Köppen stratum fixed in the plotting code before inspecting forecasts; no forecast metric used"
    )
    result["climate_stratum"] = CLIMATE_STRATA
    return result[
        ["station_code", "station_height_label", "sampling_height", "koppen_class",
         "esa_land_cover", "cutoff_date", "target_coverage_fraction", "cluster",
         "selection_rule", "climate_stratum"]
    ]


def plot_examples() -> dict[str, object]:
    cohort = pd.read_parquet(COHORT)
    eligibility = pd.read_parquet(ELIGIBILITY)
    daily = pd.read_parquet(DAILY)
    tsfm = pd.read_parquet(TSFM)
    baselines = pd.read_parquet(BASELINES)
    selected = choose_examples(cohort, eligibility)
    selected.to_csv(OUT / "representative_forecast_cases.csv", index=False)
    selected.to_parquet(OUT / "representative_forecast_cases.parquet", index=False)

    fig, axes = plt.subplots(2, 2, figsize=(10.8, 7.2))
    for ax, case in zip(axes.flat, selected.itertuples(index=False)):
        series_id = case.station_height_label
        cutoff = pd.Timestamp(case.cutoff_date)
        context_start = cutoff - pd.Timedelta(days=729)
        target_end = cutoff + pd.Timedelta(days=365)
        history = daily.loc[
            daily.series_id.eq(series_id)
            & daily.date.between(context_start, cutoff)
        ].sort_values("date")
        obs_target = daily.loc[
            daily.series_id.eq(series_id)
            & daily.date.gt(cutoff)
            & daily.date.le(target_end)
        ].sort_values("date")

        ax.plot(history.date, history.co2_umol_mol, color="#98A2B3", lw=0.9,
                label="Observed context (730 days)", zorder=2)
        ax.scatter(obs_target.date, obs_target.co2_umol_mol, color="#475467", s=5,
                   marker=".", alpha=0.42, label="Observed target", zorder=2.5)

        rows = tsfm.loc[
            tsfm.experiment.eq("terminal_year")
            & tsfm.series_id.eq(series_id)
        ].sort_values("target_date")
        for key, label in TSFM_LABELS.items():
            pred = rows.loc[rows.model_key.eq(key)]
            if pred.empty:
                raise RuntimeError(f"Missing saved {key} predictions for {series_id}")
            ax.plot(
                pred.target_date, pred.prediction_mean, color=COLORS[label], lw=1.5,
                ls=LINE_STYLES[label], marker=MARKERS[label], markevery=60,
                markersize=3.8, markerfacecolor="white", markeredgewidth=0.9,
                label=label, alpha=0.99, zorder=4,
            )
            if key == "chronos_2" and pred[["q0.05", "q0.95"]].notna().all().all():
                ax.fill_between(pred.target_date, pred["q0.05"], pred["q0.95"],
                                color=COLORS[label], alpha=0.10, linewidth=0,
                                label="Chronos-2 90% interval")

        base = baselines.loc[
            baselines.experiment.eq("terminal_year")
            & baselines.series_id.eq(series_id)
            & baselines.model.isin(BASELINE_MODELS)
        ]
        for model in BASELINE_MODELS:
            pred = base.loc[base.model.eq(model)].sort_values("target_date")
            if pred.empty:
                raise RuntimeError(f"Missing saved {model} predictions for {series_id}")
            ax.plot(
                pred.target_date, pred.prediction, color=COLORS[model], lw=1.5,
                ls=LINE_STYLES[model], marker=MARKERS[model], markevery=60,
                markersize=3.8, markerfacecolor="white", markeredgewidth=0.9,
                alpha=0.99, label=model, zorder=4,
            )

        ax.axvline(cutoff, color="#344054", lw=1, ls=":")
        ax.set_ylabel("CO₂ (µmol mol⁻¹)", fontsize=13)
        import matplotlib.dates as mdates
        ax.xaxis.set_major_locator(mdates.YearLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax.set_xlim(context_start, target_end)
        ax.grid(axis="y", color="#EAECF0", lw=0.7)
        ax.spines[["top", "right"]].set_visible(False)

    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(.5, .015),
               ncol=3, frameon=False, fontsize=9)
    fig.tight_layout(rect=(.01, .12, .99, .94))
    fig.subplots_adjust(hspace=.33)
    for ax, letter in zip(axes.flat, "abcd"):
        pos = ax.get_position()
        fig.text(pos.x0, pos.y1 + .006, f"{letter})", ha="left", va="bottom",
                 fontsize=11, fontweight="bold", color="#101828")
    path = OUT / "figure_07_representative_forecasts.png"
    fig.savefig(path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return {
        "figure": str(path.relative_to(ROOT)),
        "selection_rule": selected.selection_rule.iloc[0],
        "climate_strata": CLIMATE_STRATA,
        "cases": selected[["station_code", "station_height_label", "koppen_class",
                            "cutoff_date", "target_coverage_fraction"]].to_dict("records"),
        "forecast_source": "frozen terminal_year predictions; no new inference",
        "compared_methods": ["Chronos-2", "Prophet"],
        "context_display_days": 730,
        "target_days": 365,
        "observed_target_is_not_imputed": True,
    }


if __name__ == "__main__":
    result = plot_examples()
    (OUT / "representative_forecast_figure_metadata.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
