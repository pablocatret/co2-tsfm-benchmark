"""Regenerate manuscript figures from the frozen, already-derived tables.

This renderer does not run inference or rewrite scientific metrics. The optional
context-summary persistence in the plotter is disabled for this figure-only run.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from analyze_final_paper_material import make_figures
from analyze_environmental_skill import make_figure as make_environmental_figure


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    revision = ROOT / "results/revision_20261016"
    make_figures(
        lead=pd.read_csv(revision / "corrected_lead_time_mae.csv"),
        calibration=pd.read_csv(ROOT / "results/statistics/chronos_station_calibration.csv"),
        annual=pd.read_csv(ROOT / "results/metrics/annual_cycle_sensitivity/annual_cycle_sensitivity_cases.csv"),
        station_summary=pd.read_csv(revision / "corrected_primary_summary.csv"),
        context=pd.read_csv(ROOT / "results/context_ablation/context_ablation_metrics.csv"),
        persist_context_summary=False,
    )
    make_environmental_figure(pd.read_csv(ROOT / "results/figure_data/environmental_skill.csv"))
    import shutil
    shutil.copy2(ROOT / "results/figures/figure_04_interval_calibration.png",
                 ROOT / "results/figures/supp_figure_S8_nominal_calibration.png")
    from render_review_figures import study_diagram, interval_profiles, contexts, normalized_associations
    study_diagram()
    interval_profiles()
    contexts()
    normalized_associations()
    print("Rendered the corrected primary figures and added lead-resolved and normalized-skill diagnostics.")


if __name__ == "__main__":
    main()
