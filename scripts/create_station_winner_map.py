"""Create a descriptive station map from the frozen station-level MAE table.

No inference or model fitting is performed. A station's winner is the method
with its lowest saved 365-day station-level MAE; ties are resolved by the
alphabetically first method label.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "data/derived/dataset_audit.csv"
SCORES = ROOT / "results/statistics/paper_station_level_scores.parquet"
BASEMAP = ROOT / "data/reference_cartography/ne_110m_admin_0_countries.geojson"
OUT = ROOT / "results/figures/figure_07_station_winners.png"

METHOD_COLORS = {
    "Chronos-2": "#175CD3",
    "TimesFM 2.5": "#7F56D9",
    "Sundial": "#039855",
    "Prophet": "#DC6803",
    "Seasonal Naive": "#667085",
    "Seasonal + Drift": "#D92D20",
    "ETS": "#B54708",
    "Naive": "#344054",
}
EXPERIMENTS = [("terminal_year", "Terminal"), ("seasonal_rolling", "Rolling-origin")]


def draw_geographic_background(ax, features: list[dict[str, object]]) -> None:
    """Draw Natural Earth country outlines and coastlines within the map extent."""
    for feature in features:
        bounds = feature.get("bbox")
        if bounds and (bounds[2] < -22 or bounds[0] > 32 or bounds[3] < 32 or bounds[1] > 85):
            continue
        geometry = feature.get("geometry") or {}
        kind, coordinates = geometry.get("type"), geometry.get("coordinates", [])
        polygons = [coordinates] if kind == "Polygon" else coordinates if kind == "MultiPolygon" else []
        for polygon in polygons:
            if not polygon:
                continue
            # The first ring is the country exterior; internal holes are omitted at 1:110m scale.
            ax.add_patch(Polygon(
                polygon[0], closed=True, facecolor="#F4F1E8", edgecolor="#9BA8B2",
                linewidth=.48, zorder=0, clip_on=True,
            ))


def signed_longitude(value: object) -> float:
    """Read the signed decimal coordinate from the archived station header."""
    match = re.search(r"[-+]?\d+(?:\.\d+)?", str(value))
    if not match:
        raise ValueError(f"Cannot parse longitude from {value!r}")
    return float(match.group())


def make_map() -> dict[str, int]:
    audit = pd.read_csv(AUDIT)
    stations = audit.drop_duplicates("station_id").copy()
    stations["longitude_signed"] = stations.longitude.map(signed_longitude)
    if stations.station_id.nunique() != 28 or stations.latitude.isna().any():
        raise ValueError("Expected complete coordinates for the 28 primary stations")

    score = pd.read_parquet(SCORES)
    score = score.loc[score.horizon_days.eq(365)].copy()
    score["method_label"] = score["method_label"].replace({"Sundial Base 128M": "Sundial"})
    score = score.sort_values(["experiment", "station_id", "mae", "method_label"])
    winners = score.drop_duplicates(["experiment", "station_id"], keep="first")
    with BASEMAP.open(encoding="utf-8") as source:
        basemap = json.load(source)["features"]
    winner_counts: dict[str, int] = {}

    plt.rcParams.update({"font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False, "savefig.dpi": 320})
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 6.4), sharex=True, sharey=True)
    fig.patch.set_facecolor("white")
    # Small deliberate label offsets keep the dense central-European network legible.
    offsets = {
        "BIR": (8, 5), "GAT": (9, -11), "HPB": (-29, -12), "HTM": (9, 7),
        "IPR": (13, -18), "JFJ": (-33, 14), "JUE": (-23, 14), "KIT": (-25, 10),
        "KRE": (9, -10), "LMP": (8, -4), "LUT": (-22, 12), "NOR": (9, 7),
        "OPE": (-27, 14), "OXK": (9, 8), "PAL": (8, 8), "PUI": (10, -12),
        "PUY": (-35, -4), "RGL": (-28, -11), "SAC": (-35, -18), "SMR": (8, 7),
        "SNO": (8, -9), "SSL": (7, 25), "STE": (11, 8), "TOH": (10, -15),
        "TRN": (-30, 13), "UTO": (10, -9), "WES": (8, 7), "ZSF": (10, 11),
    }
    for ax, (experiment, label) in zip(axes, EXPERIMENTS):
        eligible = winners.loc[winners.experiment.eq(experiment)].copy()
        winner_counts[experiment] = len(eligible)
        ax.set_facecolor("#DCEAF1")
        draw_geographic_background(ax, basemap)
        ax.set_xlim(-21, 31)
        ax.set_ylim(33, 84)
        ax.set_xticks(np.arange(-20, 31, 10))
        ax.set_yticks(np.arange(35, 86, 10))
        ax.grid(color="#C9D5E3", linewidth=.65, alpha=.72, zorder=0)
        ax.scatter(stations.longitude_signed, stations.latitude, s=42,
                   facecolor="white", edgecolor="#98A2B3", linewidth=1.1,
                   zorder=2, label="Primary station not eligible")
        joined = eligible.merge(stations[["station_id", "longitude_signed", "latitude"]],
                                on="station_id", validate="one_to_one")
        for method, group in joined.groupby("method_label", sort=True):
            ax.scatter(group.longitude_signed, group.latitude, s=58,
                       color=METHOD_COLORS[method], edgecolor="white", linewidth=1.0,
                       zorder=3, label=method)
        for row in joined.itertuples(index=False):
            ax.annotate(row.station_id, (row.longitude_signed, row.latitude),
                        xytext=offsets[row.station_id], textcoords="offset points",
                        fontsize=7.2, fontweight="semibold", color="#344054",
                        arrowprops={"arrowstyle": "-", "color": "#98A2B3",
                                    "lw": .45, "shrinkA": 1, "shrinkB": 3},
                        zorder=4)
        ax.set_xlabel("Longitude (°)", fontsize=11)
    axes[0].set_ylabel("Latitude (°)", fontsize=11)
    method_order = list(METHOD_COLORS)
    present = [m for m in method_order if m in set(winners.method_label)]
    legend_items = [Line2D([0], [0], marker="o", linestyle="none", markersize=7,
                           markerfacecolor=METHOD_COLORS[m], markeredgecolor="white",
                           label=f"{m} ({int((winners.loc[winners.experiment.eq('terminal_year'), 'method_label'].eq(m)).sum())}/"
                                 f"{int((winners.loc[winners.experiment.eq('seasonal_rolling'), 'method_label'].eq(m)).sum())})")
                    for m in present]
    legend_items.append(Line2D([0], [0], marker="o", linestyle="none", markersize=7,
                               markerfacecolor="white", markeredgecolor="#98A2B3",
                               label="Not eligible in that experiment"))
    fig.legend(handles=legend_items, loc="lower center", ncol=4, frameon=False,
               bbox_to_anchor=(.5, .015), fontsize=8.5,
               title="Lowest-MAE stations (Terminal / Rolling-origin)", title_fontsize=9)
    fig.subplots_adjust(left=.07, right=.99, top=.94, bottom=.19, wspace=.08)
    for ax, letter in zip(axes, "ab"):
        pos = ax.get_position()
        fig.text(pos.x0, pos.y1 + .008, f"{letter})", ha="left", va="bottom",
                 fontsize=11, fontweight="bold", color="#101828")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return winner_counts


if __name__ == "__main__":
    print(make_map())
