"""One-call check for the TimesFM 2.5 hosted quantile response mapping."""

from __future__ import annotations

import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from co2_tsfm.causal import prepare_context  # noqa: E402
from run_tsfm_ai_benchmark import DAILY_PATH, request_json, request_payload  # noqa: E402
from tsfm_api_auth import get_tsfm_api_key  # noqa: E402

OUT = ROOT / "results/raw_api/last_chance_diagnostics/timesfm_native_quantiles_20261001.json"
PREDICTIONS = ROOT / "results/predictions/tsfm_ai_benchmark.parquet"
LEVELS = [0.1, 0.5, 0.9]


def main():
    if not get_tsfm_api_key():
        raise RuntimeError("TSFM.ai credential is unavailable; no request sent.")
    series = (pd.read_parquet(DAILY_PATH).query("series_id == 'BIR 10.0'")
              .set_index("date").co2_umol_mol.sort_index())
    cutoff = pd.Timestamp("2023-09-25")
    dates = pd.date_range(cutoff - pd.Timedelta(days=729), cutoff, freq="D")
    context = prepare_context(series.reindex(dates).tolist(), max_gap=7, filter_iqr_outliers=True)
    if len(context.values) != 730 or any(v is None for v in context.values):
        raise RuntimeError("Stored smoke case no longer has its frozen valid context.")
    row = type("Row", (), {"series_id": "BIR 10.0", "experiment": "terminal_year",
                            "cutoff_date": cutoff})()
    payload = request_payload("google/timesfm-2.5-200m-pytorch", row,
                              tuple(float(v) for v in context.values), dates)
    payload["parameters"]["quantile_levels"] = LEVELS
    payload["metadata"] = {"surface": "quantile_mapping_diagnostic", "protocol": "1.1",
                           "case": "BIR 10.0 terminal 2023-09-25"}
    response = request_json("/v1/forecast", method="POST", body=payload)
    output = response.get("outputs", [{}])[0]
    qs = {float(q["level"]): np.asarray(q["values"], dtype=float).reshape(-1)
          for q in output.get("quantile_predictions", [])}
    if set(qs) != set(LEVELS) or any(len(v) != 365 for v in qs.values()):
        raise RuntimeError("Diagnostic response did not return the requested complete native-quantile vectors.")
    adjacent = {f"{a:g}__{b:g}": {"crossing_fraction": float(np.mean(qs[a] > qs[b])),
                                    "equal_fraction": float(np.mean(np.isclose(qs[a], qs[b]))),
                                    "median_gap": float(np.median(qs[b] - qs[a]))}
                for a, b in zip(LEVELS, LEVELS[1:])}
    old = (pd.read_parquet(PREDICTIONS)
           .query("experiment == 'terminal_year' and series_id == 'BIR 10.0' and model_key == 'timesfm_2_5'")
           .sort_values("lead"))
    comparison = {f"q{level:g}": {"native_equals_registered_all_points": bool(np.allclose(
        qs[level], old[f"q{level:g}"].to_numpy(float), equal_nan=False)),
        "median_abs_difference_from_registered": float(np.median(np.abs(
            qs[level] - old[f"q{level:g}"].to_numpy(float))))} for level in LEVELS}
    record = {"provider": "tsfm.ai", "captured_utc": datetime.now(UTC).isoformat(),
              "requested_model_id": "google/timesfm-2.5-200m-pytorch", "response": response,
              "requested_quantiles": LEVELS, "adjacent_integrity": adjacent,
              "compared_to_saved_seven_quantile_primary_response": comparison,
              "note": "One diagnostic request only; excluded from performance scores.",
              "credential_saved": False}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(record, separators=(",", ":")), encoding="utf-8")
    print(json.dumps({"response_id": response.get("id"), "response_levels": response.get("quantile_levels"),
                      "adjacent_integrity": adjacent, "comparison": comparison,
                      "saved": str(OUT.relative_to(ROOT))}, indent=2))


if __name__ == "__main__":
    main()
