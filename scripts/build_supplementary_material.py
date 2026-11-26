from __future__ import annotations

import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "results/figures"
OUT = ROOT / "manuscript/supplementary_ems.tex"
COLORS = {"chronos_2": "#2878B5", "timesfm_2_5": "#E07A27", "sundial": "#2B8A66"}
LABELS = {"chronos_2": "Chronos-2", "timesfm_2_5": "TimesFM 2.5", "sundial": "Sundial"}


def esc(value: object) -> str:
    s = str(value)
    for char, replacement in [("&", r"\&"), ("%", r"\%"), ("_", r"\_"), ("#", r"\#")]:
        s = s.replace(char, replacement)
    return s


def build_s4() -> None:
    df = pd.read_csv(ROOT / "results/metrics/annual_cycle_sensitivity/annual_cycle_sensitivity_summary.csv")
    df = df[df["threshold"].isin(["coverage_90_plus_temporal", "coverage_95_plus_temporal"])].copy()
    df["design"] = df["experiment"].map({"terminal_year": "Terminal", "seasonal_rolling": "Rolling-origin"})
    df["threshold_label"] = df["threshold"].map({"coverage_90_plus_temporal": "90% coverage", "coverage_95_plus_temporal": "95% coverage"})
    models = ["chronos_2", "timesfm_2_5", "sundial"]
    experiments = [("terminal_year", "Terminal"), ("seasonal_rolling", "Rolling-origin")]
    fig, axes = plt.subplots(2, 2, figsize=(10.4, 7.0), sharex=True)
    panels = [
        ("mean_amplitude_abs_error_observed_only", "Annual-amplitude error\n(µmol mol⁻¹)"),
        ("mean_phase_abs_error_observed_only_days", "Circular annual-phase error\n(days)"),
    ]
    offsets = {"90% coverage": -0.11, "95% coverage": 0.11}
    markers = {"90% coverage": "o", "95% coverage": "s"}
    panel_specs = [
        (axes[0, 0], "terminal_year", panels[0], "a)"),
        (axes[0, 1], "seasonal_rolling", panels[0], "b)"),
        (axes[1, 0], "terminal_year", panels[1], "c)"),
        (axes[1, 1], "seasonal_rolling", panels[1], "d)"),
    ]
    from matplotlib.lines import Line2D

    for ax, experiment, (metric, ylabel), panel in panel_specs:
        subset = df[df["experiment"] == experiment]
        for i, model in enumerate(models):
            for threshold in offsets:
                row = subset[(subset["model_key"] == model) & (subset["threshold_label"] == threshold)]
                if row.empty:
                    continue
                ax.scatter(
                    i + offsets[threshold], row.iloc[0][metric], s=64,
                    marker=markers[threshold], color=COLORS[model],
                    edgecolor="white", linewidth=0.6, zorder=3,
                )
        ax.set_ylabel(ylabel, fontsize=11)
        max_value = float(pd.to_numeric(subset[metric], errors="coerce").max())
        ax.set_ylim(0, max_value * 1.06 if max_value > 0 else 1.0)
        ax.set_xticks(np.arange(len(models)), [LABELS[model] for model in models], fontsize=9)
        ax.text(0.0, 1.035, f"{panel} {experiments[0 if experiment == 'terminal_year' else 1][1]}",
                transform=ax.transAxes, ha="left", va="bottom", fontsize=10, fontweight="bold",
                clip_on=False)
        ax.grid(axis="y", color="#D9E0E7", linewidth=0.7)
        ax.spines[["top", "right"]].set_visible(False)
    threshold_handles = [Line2D([0], [0], marker=markers[t], linestyle="none", color="#536273", label=t, markersize=7) for t in offsets]
    fig.subplots_adjust(left=.105, right=.985, bottom=.17, top=.92, hspace=.34, wspace=.32)
    fig.legend(handles=threshold_handles, loc="lower center", ncol=2, frameon=False,
               bbox_to_anchor=(0.5, .025))
    fig.savefig(FIG / "supp_figure_S4_annual_cycle_sensitivity.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG / "supp_figure_S4_annual_cycle_sensitivity.pdf", bbox_inches="tight")
    plt.close(fig)


def build_s5() -> None:
    df = pd.read_csv(ROOT / "results/statistics/forecast_structure.csv")
    df = df[df["target_window_complete"] == True].copy()
    df = df[df["spectral_entropy_abs_error"].notna()]
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.2), constrained_layout=True)
    for ax, experiment, design in zip(axes, ["terminal_year", "seasonal_rolling"], ["Terminal", "Rolling-origin"]):
        subset = df[df["experiment"] == experiment]
        series = [subset.loc[subset.model_key == model, "spectral_entropy_abs_error"].to_numpy() for model in COLORS]
        bp = ax.boxplot(series, patch_artist=True, widths=0.58, showfliers=True, medianprops={"color": "#202B38", "linewidth": 1.4})
        for box, model in zip(bp["boxes"], COLORS):
            box.set_facecolor(COLORS[model]); box.set_alpha(0.55); box.set_edgecolor(COLORS[model])
        for whisker in bp["whiskers"]:
            whisker.set_color("#697586")
        for cap in bp["caps"]:
            cap.set_color("#697586")
        ax.set_xticks([1, 2, 3], [LABELS[m] for m in COLORS])
        ax.set_ylabel("Absolute normalized periodogram-entropy difference", fontsize=11)
        max_value = float(np.nanmax(subset["spectral_entropy_abs_error"].to_numpy(float)))
        ax.set_ylim(0, max_value * 1.06 if max_value > 0 else 1.0)
        ax.grid(axis="y", color="#D9E0E7", linewidth=0.7)
        ax.spines[["top", "right"]].set_visible(False)
    fig.text(0.012, 1.025, "a)", fontsize=12, fontweight="bold")
    fig.text(0.512, 1.025, "b)", fontsize=12, fontweight="bold")
    fig.savefig(FIG / "supp_figure_S5_spectral_entropy.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG / "supp_figure_S5_spectral_entropy.pdf", bbox_inches="tight")
    plt.close(fig)


def build_s2_figure() -> None:
    df = pd.read_csv(ROOT / "results/metrics/annual_cycle_sensitivity/annual_cycle_sensitivity_cases.csv")
    df = df[df["eligible_coverage_90_temporal"] == True].copy()
    df["phase_error_signed"] = (
        (df["prediction_phase_matched_days"] - df["target_phase_observed_only"] + 182.62125)
        % 365.2425
    ) - 182.62125
    exp_markers = {"terminal_year": "o", "seasonal_rolling": "^"}
    exp_names = {"terminal_year": "Terminal", "seasonal_rolling": "Rolling-origin"}
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.2), constrained_layout=True)
    ax = axes[0]
    max_amp = max(df["target_amplitude_observed_only"].max(), df["prediction_amplitude_matched_days"].max())
    ax.plot([0, max_amp], [0, max_amp], ls="--", color="#8995A3", lw=1)
    for model, color in COLORS.items():
        for exp, marker in exp_markers.items():
            d = df[(df["model_key"] == model) & (df["experiment"] == exp)]
            ax.scatter(d["target_amplitude_observed_only"], d["prediction_amplitude_matched_days"],
                       s=23, alpha=0.62, color=color, marker=marker, linewidths=0)
    ax.set_xlabel("Observed annual-harmonic amplitude (µmol mol⁻¹)", fontsize=10)
    ax.set_ylabel("Forecast annual-harmonic amplitude (µmol mol⁻¹)", fontsize=10)
    ax.grid(color="#E0E5EA", linewidth=0.65)
    ax.spines[["top", "right"]].set_visible(False)
    ax = axes[1]
    for model, color in COLORS.items():
        for exp, marker in exp_markers.items():
            d = df[(df["model_key"] == model) & (df["experiment"] == exp)]
            ax.scatter(d["target_phase_observed_only"], d["phase_error_signed"],
                       s=23, alpha=0.62, color=color, marker=marker, linewidths=0)
    ax.axhline(0, ls="--", color="#8995A3", lw=1)
    ax.set_xlim(0, 365.2425)
    ax.set_xlabel("Target annual-harmonic phase (day of year)", fontsize=10)
    ax.set_ylabel("Signed circular annual-harmonic phase difference (days)", fontsize=10)
    ax.grid(color="#E0E5EA", linewidth=0.65)
    ax.spines[["top", "right"]].set_visible(False)
    from matplotlib.lines import Line2D

    model_handles = [Line2D([0], [0], marker="o", color="none", markerfacecolor=COLORS[m], label=LABELS[m], markersize=7) for m in COLORS]
    experiment_handles = [Line2D([0], [0], marker=marker, color="#536273", markerfacecolor="#536273", label=exp_names[e], linestyle="none", markersize=6) for e, marker in exp_markers.items()]
    fig.legend(handles=model_handles + experiment_handles, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.13))
    fig.text(0.012, 1.025, "a)", fontsize=12, fontweight="bold")
    fig.text(0.512, 1.025, "b)", fontsize=12, fontweight="bold")
    fig.savefig(FIG / "figure_S2_annual_cycle_scatter.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG / "figure_S2_annual_cycle_scatter.pdf", bbox_inches="tight")
    plt.close(fig)


def build_s2_table() -> str:
    df = pd.read_csv(ROOT / "data/derived/dataset_audit.csv")
    rows = []
    for station_id, g in df.groupby("station_id", sort=True):
        first = pd.to_datetime(g["start_date"]).min().strftime("%Y-%m-%d")
        last = pd.to_datetime(g["end_date"]).max().strftime("%Y-%m-%d")
        heights = ", ".join(f"{v:g}" for v in sorted(g["height_m"].unique()))
        station = esc(g["station_name"].iloc[0]) + f" ({station_id})"
        cover = esc(g["esa_land_cover"].iloc[0])
        koppen = esc(g["koppen_class"].iloc[0])
        elev = f"{g['elevation_m'].iloc[0]:.0f}"
        latlon = f"{g['latitude'].iloc[0]:.2f}, {g['longitude'].iloc[0]}"
        rows.append(f"{station} & {heights} & {first}--{last} & {cover} & {koppen} & {elev} & {esc(latlon)} \\\\")
    return "\n".join(rows)


def build_environmental_tables() -> tuple[str, str]:
    assoc = pd.read_csv(ROOT / "results/metrics/environmental_skill/exploratory_spearman_associations.csv")
    experiments = {"terminal_year": "Terminal", "seasonal_rolling": "Rolling"}
    outcomes = {
        "delta_chronos_prophet": "Chronos-2 MAE advantage over Prophet",
        "delta_chronos_seasonal_naive": "Chronos-2 MAE advantage over seasonal naive",
        "context_benefit_365_to_1024": "MAE benefit, 365 to 1,024-day context",
    }
    descriptors = {
        "elevation_m": "Elevation (m)",
        "context_annual_amplitude": "Context annual-harmonic amplitude",
        "context_harmonic_r2": "Context trend-harmonic $R^2$",
        "context_residual_sd": "Context residual SD",
        "context_missing_fraction": "Context missing fraction",
    }
    rows10 = []
    for _, row in assoc.iterrows():
        lo, hi = row["bootstrap_ci95_lower"], row["bootstrap_ci95_upper"]
        interval = f"[{lo:.2f}, {hi:.2f}]" if pd.notna(lo) and pd.notna(hi) else "--"
        outcome = outcomes.get(row["outcome"], row["outcome"])
        descriptor = descriptors.get(row["descriptor"], row["descriptor"].replace("_", " ").capitalize())
        rows10.append(
            f"{experiments[row['experiment']]} & {outcome} & {descriptor} & "
            f"{int(row['n_stations'])} & {row['spearman_rho']:.2f} & {interval} " + r"\\"
        )
    cats = pd.read_csv(ROOT / "results/metrics/environmental_skill/classification_descriptive_summary.csv")
    rows11 = []
    for _, row in cats.iterrows():
        if row["summary_status"].startswith("n<3"):
            vals = ("--", "--", "--")
        else:
            vals = tuple(f"{row[c]:.2f}" for c in ["median", "q1", "q3"])
        outcome = outcomes.get(row["outcome"], row["outcome"])
        classification = {"esa_land_cover": "ESA land cover", "koppen_class": "Köppen class"}[row["classification"]]
        rows11.append(
            f"{experiments[row['experiment']]} & {classification} & {esc(row['category'])} & "
            f"{int(row['n_stations'])} & {outcome} & {vals[0]} & {vals[1]} & {vals[2]} " + r"\\"
        )
    return "\n".join(rows10), "\n".join(rows11)


def build_supplement_tex() -> None:
    s2 = build_s2_table()
    s10, s11 = build_environmental_tables()
    source = r"""\documentclass[12pt]{article}
\usepackage[utf8]{inputenc}
\usepackage[T1]{fontenc}
\usepackage{lmodern}
\usepackage{geometry}
\geometry{margin=0.75in}
\usepackage{graphicx,booktabs,longtable,pdflscape,hyperref,array}
\usepackage{caption}
\renewcommand{\figurename}{Supplementary Figure}
\renewcommand{\tablename}{Supplementary Table}
\renewcommand{\thefigure}{S\arabic{figure}}
\renewcommand{\thetable}{S\arabic{table}}
\newcolumntype{P}[1]{>{\raggedright\arraybackslash}p{#1}}
\author{Pablo Catret-Ruber et al.}
\title{Supplementary Material\\[0.4em]\large Zero-shot time-series foundation models for long-horizon atmospheric CO$_2$ forecasting}
\date{}
\begin{document}
\maketitle
\section*{Supplementary data tables}
Supplementary Table S1 gives the cohort reconciliation; Tables S3--S9 provide eligibility, all-horizon scores, model reliability and quantile checks, annual-cycle sensitivity, paired contrasts, context ablation and legacy reconstruction, respectively. These tables are supplied as machine-readable supplementary data. Table S2 gives the full station profile, while Tables S10--S11 are reproduced below.
\begin{landscape}
\small
\setcounter{table}{1}
\begin{longtable}{P{4.0cm}P{2.2cm}P{3.0cm}P{3.0cm}P{1.5cm}P{2.0cm}P{3.0cm}}
\caption{Environmental and sampling profile of the 28 ICOS stations. Inlet heights are those represented in the 70-series primary cohort. Latitude and environmental classes are station metadata; longitude is taken from source-product headers where present. Land cover does not identify the atmospheric source footprint. The source observation period spans the earliest to latest daily dates among each station's included series.}\label{tab:s2}\\
\toprule
Station & Heights (m) & Source dates & ESA land-cover class & Köppen & Elevation (m) & Lat., longitude \\
\midrule
\endfirsthead
\caption[]{Environmental and sampling profile of the 28 ICOS stations (continued).}\\
\toprule
Station & Heights (m) & Source dates & ESA land-cover class & Köppen & Elevation (m) & Lat., longitude \\
\midrule
\endhead
\bottomrule
\endfoot
@@S2@@
\end{longtable}
\end{landscape}
\begin{landscape}
\footnotesize
\setcounter{table}{9}
\begin{longtable}{P{2.3cm}P{2.1cm}P{4.6cm}r r P{2.5cm}}
\caption{Station-level Spearman associations between forecast performance and station/context descriptors. Intervals are descriptive 95\% bootstrap intervals resampled by physical station; no p-values or multiplicity testing were used.}\label{tab:s10}\\
\toprule Experiment & Outcome & Descriptor & $n$ & $\rho$ & 95\% interval \\
\midrule\endfirsthead
\caption[]{Station-level Spearman associations (continued).}\\\toprule Experiment & Outcome & Descriptor & $n$ & $\rho$ & 95\% interval \\\midrule\endhead
\bottomrule\endfoot
@@S10@@
\end{longtable}
\end{landscape}
\begin{landscape}
\footnotesize
\setcounter{table}{10}
\begin{longtable}{P{2.3cm}P{2.3cm}P{3.2cm}r P{4.0cm}r r r}
\caption{Descriptive forecast errors by ESA land-cover and Köppen station classifications. Entries are station-level medians and quartiles. Categories with fewer than three stations are shown as counts only and are not interpreted as group summaries.}\label{tab:s11}\\
\toprule Experiment & Classification & Category & $n$ & Outcome & Median & Q1 & Q3 \\
\midrule\endfirsthead
\caption[]{Descriptive station-classification summaries (continued).}\\\toprule Experiment & Classification & Category & $n$ & Outcome & Median & Q1 & Q3 \\\midrule\endhead
\bottomrule\endfoot
@@S11@@
\end{longtable}
\end{landscape}
\section*{Supplementary figures}
\setcounter{figure}{0}
\begin{figure}[p]\centering\includegraphics[width=0.96\textwidth,height=0.78\textheight,keepaspectratio]{../results/figures/figure_S1_lead_time_all_baselines.png}\caption{Station-weighted daily MAE for all baselines and complete TSFMs. Panel (a) shows terminal-year origins and panel (b) seasonal rolling origins. The station is the aggregation unit; daily leads are descriptive, not independent replicates.}\end{figure}
\begin{figure}[p]\centering\includegraphics[width=0.96\textwidth,height=0.78\textheight,keepaspectratio]{../results/figures/figure_S2_annual_cycle_scatter.png}\caption{Annual-cycle diagnostics on target-observed dates. Panel (a) compares forecast and target annual-harmonic amplitude; panel (b) shows circular annual-harmonic phase error against the target annual-harmonic phase. Target values are not interpolated.}\end{figure}
\begin{figure}[p]\centering\includegraphics[width=0.96\textwidth,height=0.78\textheight,keepaspectratio]{../results/figures/figure_07_representative_forecasts.png}\caption{Representative terminal-year atmospheric CO$_2$ forecasts selected by the prespecified climate-stratified rule. Panels (a)--(d) show Cfa, Cfb, Dfb and ET station cases, respectively.}\end{figure}
\begin{figure}[p]\centering\includegraphics[width=0.96\textwidth,height=0.78\textheight,keepaspectratio]{../results/figures/supp_figure_S4_annual_cycle_sensitivity.png}\caption{Annual-cycle error summaries under observed-target coverage sensitivity thresholds. Panel (a) shows absolute annual-amplitude error and panel (b) circular annual-harmonic phase error; marker shape distinguishes 90\% and 95\% criteria and colour distinguishes model. Counts and full estimates are reported in Supplementary Table S6.}\end{figure}
\begin{figure}[p]\centering\includegraphics[width=0.96\textwidth,height=0.78\textheight,keepaspectratio]{../results/figures/supp_figure_S5_spectral_entropy.png}\caption{Absolute spectral-entropy error for complete target years. Panel (a) shows terminal-year origins and panel (b) seasonal rolling origins. Boxplots summarize station-window diagnostics.}\end{figure}
\begin{figure}[p]\centering\includegraphics[width=0.96\textwidth,height=0.78\textheight,keepaspectratio]{../results/figures/figure_07_station_winners.png}\caption{Station-level method with the lowest 365-day MAE at each eligible physical station. Panel (a) shows the terminal experiment and panel (b) seasonal rolling origins. The number of mapped stations reflects eligibility in each design. Map background: Natural Earth 1:110m Admin-0 Countries, version 5.1.1; Made with Natural Earth. Free vector and raster map data @ naturalearthdata.com.}\end{figure}
\begin{figure}[p]\centering\includegraphics[width=0.96\textwidth,height=0.78\textheight,keepaspectratio]{../results/figures/environmental_skill_supplementary.png}\caption{Exploratory station-level environmental and signal-structure associations. Panels (a)--(d) show Chronos-2 MAE by latitude, Chronos-2 advantage over Prophet by latitude, Chronos-2 MAE by context trend-plus-annual-harmonic $R^2$, and longer-context paired MAE benefit by the same descriptor. Each point is a physical station. Positive paired advantage favours Chronos-2; positive context benefit favours the longer context.}\end{figure}
\end{document}
"""
    source = source.replace("@@S2@@", s2).replace("@@S10@@", s10).replace("@@S11@@", s11)
    OUT.write_text(source, encoding="utf-8", newline="\n")


def main() -> None:
    build_s2_figure()
    build_s4()
    build_s5()
    from finalize_supplementary import main as finalize_supplement

    finalize_supplement()
    print("Built supplementary figures S2, S4-S5 and finalized supplementary_ems.tex from frozen tables/metadata.")


if __name__ == "__main__":
    main()
