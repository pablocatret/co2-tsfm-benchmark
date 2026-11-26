"""Render all eight primary methods from the frozen station-weighted summary."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ORDER = ["Chronos-2", "TimesFM 2.5", "Sundial", "Prophet", "Seasonal Naive",
         "Seasonal + Drift", "ETS", "Naive"]

def render_annual_mae(summary: pd.DataFrame) -> None:
    primary = summary[summary.horizon_days.eq(365)].copy()
    primary["method_label"] = primary.method_label.replace({"Sundial Base 128M": "Sundial"})
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8), sharex=True)
    upper = float(primary.mae_ci95_upper.max()) * 1.06
    for ax, experiment in zip(axes, ["terminal_year", "seasonal_rolling"]):
        rows = primary[primary.experiment.eq(experiment)]
        assert len(rows) == 8 and set(rows.method_label) == set(ORDER), experiment
        assert not rows.method_label.duplicated().any(), experiment
        rows = rows.set_index("method_label").loc[ORDER]
        assert np.isfinite(rows[["mean_station_mae", "mae_ci95_lower", "mae_ci95_upper"]]).all().all()
        x = rows.mean_station_mae.to_numpy()
        lo = x - rows.mae_ci95_lower.to_numpy()
        hi = rows.mae_ci95_upper.to_numpy() - x
        assert (lo >= 0).all() and (hi >= 0).all()
        ax.errorbar(x, np.arange(8), xerr=np.vstack([lo, hi]), fmt="o", capsize=2,
                    color="#155EEF", ecolor="#98A2B3")
        ax.set_xlim(0, upper)
        ax.set_yticks(np.arange(8), ORDER)
        ax.invert_yaxis()
        ax.grid(axis="x", alpha=.2)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xlabel("Station-weighted MAE (µmol mol⁻¹)")
    fig.tight_layout(rect=(.01,.02,.99,.94))
    for ax, label in zip(axes, "ab"):
        pos = ax.get_position()
        fig.text(pos.x0, pos.y1 + .025, label + ")", fontsize=12, fontweight="bold")
    for ext in ["png", "pdf"]:
        fig.savefig(ROOT / f"results/figures/figure_02_annual_mae.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)

if __name__ == "__main__":
    render_annual_mae(pd.read_csv(ROOT / "results/revision_20261016/corrected_primary_summary.csv"))
