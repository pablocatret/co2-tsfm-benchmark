"""Dependency-light integrity tests for frozen paper values and outputs."""
from __future__ import annotations

import hashlib
import re
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


class PaperArtifactRegistryTests(unittest.TestCase):
    def test_value_registry_resolves_to_source_tables(self) -> None:
        registry = pd.read_csv(ROOT / "results/manuscript_value_registry.csv")
        self.assertGreaterEqual(len(registry), 25)
        for row in registry.itertuples(index=False):
            source = ROOT / row.source_file
            frame = pd.read_parquet(source) if source.suffix == ".parquet" else pd.read_csv(source)
            clauses = [part.strip() for part in row.source_filter.split(";")]
            for clause in clauses:
                key, value = clause.split("=", 1)
                if key == "horizon_days":
                    frame = frame[frame[key].astype(int).eq(int(value))]
                elif key == "nominal_coverage":
                    frame = frame[frame[key].astype(float).eq(float(value))]
                else:
                    frame = frame[frame[key].astype(str).eq(value)]
            self.assertEqual(len(frame), 1, row.claim_id)
            observed = float(frame.iloc[0][row.source_column])
            self.assertAlmostEqual(observed, float(row.value), places=9, msg=row.claim_id)

    def test_published_table_1_values_match_canonical_source(self) -> None:
        source = pd.read_csv(ROOT / "results/tables/annual_accuracy.csv")
        manuscript = (ROOT / "manuscript/manuscript.md").read_text(encoding="utf-8-sig")
        section = manuscript.split("**Table 1.", 1)[1].split("**Table 2.", 1)[0]
        lines = [line for line in section.splitlines() if line.startswith("|")]
        rows = [line for line in lines if re.match(r"\| (Terminal|Rolling) \|", line)]
        method_map = {"Chronos-2": "Chronos-2", "TimesFM 2.5": "TimesFM 2.5",
                      "Sundial": "Sundial Base 128M", "Prophet": "Prophet",
                      "Seasonal Naive": "Seasonal Naive", "Seasonal + Drift": "Seasonal + Drift",
                      "ETS": "ETS", "Naive": "Naive"}
        self.assertEqual(len(rows), 16)
        for line in rows:
            cells = [cell.strip() for cell in line.strip("|").split("|")]
            exp = "terminal_year" if cells[0] == "Terminal" else "seasonal_rolling"
            method = method_map[cells[1]]
            expected = source[(source.experiment == exp) & (source.method_label == method)].iloc[0]
            self.assertEqual(int(cells[2]), int(expected.n_stations))
            match = re.fullmatch(r"([0-9.]+) \(([0-9.]+)–([0-9.]+)\)", cells[3])
            self.assertIsNotNone(match, line)
            values = [float(x) for x in match.groups()]
            canonical = [expected.mean_station_mae, expected.mae_ci95_lower, expected.mae_ci95_upper]
            for actual, reference in zip(values, canonical):
                self.assertAlmostEqual(actual, float(reference), places=3, msg=line)
            for cell_ix, col in [(4, "mean_station_rmse"), (5, "mean_station_mase"),
                                 (6, "skill_vs_seasonal_naive"), (7, "skill_vs_seasonal_drift"),
                                 (8, "mean_station_smape")]:
                self.assertAlmostEqual(float(cells[cell_ix].replace("−", "-")), float(expected[col]), places=3 if cell_ix != 8 else 5, msg=line)

    def test_published_table_2_horizon_mae_matches_canonical_source(self) -> None:
        source = pd.read_csv(ROOT / "results/statistics/paper_station_level_summary.csv")
        manuscript = (ROOT / "manuscript/manuscript.md").read_text(encoding="utf-8-sig")
        section = manuscript.split("**Table 2.", 1)[1].split("Relative to the comparator", 1)[0]
        rows = [line for line in section.splitlines() if re.match(r"\| (Chronos-2|TimesFM 2.5|Sundial|Prophet|Seasonal Naive|Seasonal \+ Drift|ETS|Naive) \|", line)]
        self.assertEqual(len(rows), 8)
        methods = {"Chronos-2": "Chronos-2", "TimesFM 2.5": "TimesFM 2.5", "Sundial": "Sundial Base 128M",
                   "Prophet": "Prophet", "Seasonal Naive": "Seasonal Naive", "Seasonal + Drift": "Seasonal + Drift",
                   "ETS": "ETS", "Naive": "Naive"}
        for line in rows:
            cells = [cell.strip() for cell in line.strip("|").split("|")]
            for exp, offset in [("terminal_year", 1), ("seasonal_rolling", 5)]:
                for j, horizon in enumerate([7, 30, 90, 365]):
                    expected = source[(source.experiment == exp) & (source.method_label == methods[cells[0]]) & source.horizon_days.eq(horizon)].iloc[0]
                    self.assertAlmostEqual(float(cells[offset+j]), float(expected.mean_station_mae), places=3, msg=line)

    def test_protocol_v11_hash_is_unchanged(self) -> None:
        protocol = ROOT / "configs/protocol_v1.1.yaml"
        expected = (ROOT / "configs/protocol_v1.1.sha256").read_text().split()[0]
        observed = hashlib.sha256(protocol.read_bytes()).hexdigest()
        self.assertEqual(observed, expected)
        self.assertEqual(expected, "4e5fab9c6f60d03b586a0a4a626c40684eded7a11f1e7ca6792775299801cf32")

    def test_saved_forecast_population_and_quantile_qc(self) -> None:
        pred = pd.read_parquet(ROOT / "results/predictions/tsfm_ai_benchmark.parquet")
        self.assertEqual(pred.groupby(["experiment", "series_id", "cutoff_date", "model_key"]).size().eq(365).sum(), 567)
        self.assertEqual(pred.model_key.nunique(), 3)
        self.assertEqual(len(pred), 206955)
        times = pred[pred.model_key.eq("timesfm_2_5")]
        self.assertTrue((times["q0.05"] == times["q0.1"]).all())
        self.assertTrue((times["q0.1"] > times["q0.25"]).all())
        chronos = pred[pred.model_key.eq("chronos_2")]
        self.assertEqual(int((chronos["q0.9"] > chronos["q0.95"]).sum()), 1)

    def test_derived_sensitivity_and_lead_tables_have_expected_units_and_scope(self) -> None:
        annual = pd.read_parquet(ROOT / "results/metrics/annual_cycle_sensitivity/annual_cycle_sensitivity_cases.parquet")
        self.assertEqual(len(annual), 567)
        self.assertFalse(annual[["target_amplitude_observed_only", "target_phase_observed_only"]].isna().any().any())
        lead = pd.read_parquet(ROOT / "results/figure_data/lead_time_mae.parquet")
        self.assertEqual(set(lead.lead_day.unique()), set(range(1, 366)))
        self.assertEqual(set(lead.experiment.unique()), {"terminal_year", "seasonal_rolling"})


if __name__ == "__main__":
    unittest.main(verbosity=2)
