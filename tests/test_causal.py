import hashlib
import sys
from pathlib import Path

import pytest

import numpy as np
import pandas as pd

from co2_tsfm.baselines import (
    forecast_metrics,
    previous_year_reference_date,
    resolve_duplicate_precedence,
    seasonal_naive,
    skill_score,
)
from co2_tsfm.causal import point_metrics, prepare_context, seasonal_naive_drift
from co2_tsfm.cli import audit
from co2_tsfm.diagnostics import (
    circular_phase_difference_days,
    harmonic_fit,
    lag_autocorrelation,
    spectral_entropy,
)
from co2_tsfm.ledger import RunLedger

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from select_origins import evaluate_window  # noqa: E402


def test_future_extremes_cannot_change_context_cleaning():
    history = [400.0, 401.0, None, 403.0, 402.0, 404.0, 405.0]
    full = history + [410.0, 415.0]
    altered_full = history + [1e12, -1e12]
    cutoff = len(history)
    reference = prepare_context(full[:cutoff], filter_iqr_outliers=False)
    altered = prepare_context(altered_full[:cutoff], filter_iqr_outliers=False)
    assert altered == reference


def test_internal_interpolation_uses_only_history_endpoints():
    result = prepare_context([1.0, None, 3.0, None], max_gap=1, filter_iqr_outliers=False)
    assert result.values == (1.0, 2.0, 3.0, None)
    assert result.imputed_count == 1
    assert result.imputed_fraction == 0.25


def test_iqr_bounds_are_fit_only_to_supplied_history():
    history = [10.0, 10.1, 10.2, 10.3, 1000.0]
    result = prepare_context(history)
    assert result.values[-1] is None or result.values[-1] < 100.0
    assert result.outlier_bounds is not None


def test_target_missing_values_are_excluded_not_imputed():
    metrics = point_metrics([1.0, None, 3.0], [1.5, 999.0, 2.0])
    assert metrics["n_valid"] == 2
    assert metrics["target_coverage_fraction"] == 2 / 3
    assert metrics["mae"] == 0.75


def test_seasonal_naive_drift_returns_requested_single_trajectory():
    history = [float(day % 365) + day * 0.01 for day in range(730)]
    forecast = seasonal_naive_drift(history, 365)
    assert len(forecast) == 365
    assert forecast[0] == history[-365] + (history[-1] - history[-366]) / 365


def test_audit_blocks_empty_source_manifest_and_data(tmp_path, capsys):
    raw = tmp_path / "data" / "raw"
    raw.mkdir(parents=True)
    (raw / ".gitkeep").touch()
    derived = tmp_path / "data" / "derived"
    derived.mkdir()
    (derived / "source_manifest.csv").write_text("source_id,source_uri\n", encoding="utf-8")
    assert audit(tmp_path) == 2
    assert "no mapped source records" in capsys.readouterr().out


def test_leap_day_seasonal_mapping_interpolates_adjacent_calendar_days():
    dates = pd.date_range("2023-02-28", "2024-02-28", freq="D")
    history = pd.Series(np.arange(len(dates), dtype=float), index=dates)
    reference = previous_year_reference_date(pd.Timestamp("2024-02-29"))
    assert reference == (pd.Timestamp("2023-02-28"), pd.Timestamp("2023-03-01"))
    prediction = seasonal_naive(history, [pd.Timestamp("2024-02-29")])
    assert prediction[0] == (history.loc["2023-02-28"] + history.loc["2023-03-01"]) / 2


def test_duplicate_precedence_prefers_l2_then_last_same_product_row():
    rows = pd.DataFrame([
        {"timestamp": "2024-01-01", "product": "NRT", "source_order": 0, "co2": 400.0},
        {"timestamp": "2024-01-01", "product": "NRT", "source_order": 1, "co2": 401.0},
        {"timestamp": "2024-01-01", "product": "L2", "source_order": 0, "co2": 402.0},
        {"timestamp": "2024-01-01", "product": "L2", "source_order": 1, "co2": 403.0},
    ])
    rows["timestamp"] = pd.to_datetime(rows["timestamp"])
    resolved = resolve_duplicate_precedence(rows)
    assert len(resolved) == 1
    assert resolved.iloc[0].co2 == 403.0


def test_mase_uses_mean_absolute_first_difference():
    scores = forecast_metrics([2.0, 4.0], [1.0, 6.0], [0.0, 1.0, 3.0])
    assert scores.mae == 1.5
    assert scores.mase == 1.0


def test_skill_score_positive_is_better_and_negative_is_worse():
    assert skill_score(1.0, 2.0) == 0.5
    assert skill_score(3.0, 2.0) == -0.5


def test_harmonic_fit_recovers_annual_amplitude_and_peak_phase():
    period = 365.2425
    t = np.arange(4 * 365)
    values = 500 + 0.01 * t + 4 * np.cos(2 * np.pi * (t - 73) / period)
    fit = harmonic_fit(values, period=period)
    assert abs(fit["annual_amplitude"] - 4) < 1e-8
    assert abs(fit["annual_phase_peak_day"] - 73) < 1e-6


def test_circular_phase_difference_wraps_at_year_boundary():
    assert circular_phase_difference_days(2, 365.2425 - 3) == 5


def test_spectral_entropy_and_lag_365_autocorrelation_on_annual_signal():
    t = np.arange(3 * 365)
    values = np.sin(2 * np.pi * t / 365)
    assert spectral_entropy(values) < 0.2
    assert lag_autocorrelation(values, 365) > 0.99


def test_primary_manifest_has_unique_upstream_paths():
    manifest_path = ROOT / "data/derived/source_manifest.csv"
    if not manifest_path.exists():
        pytest.skip("acquire or extract derived manifests before testing source_manifest.csv")
    manifest = pd.read_csv(manifest_path)
    assert manifest.source_path.is_unique
    assert len(manifest) == 147


def test_protocol_v10_hash_is_preserved():
    config = (ROOT / "configs/protocol_v1.0.yaml").read_bytes()
    expected = (ROOT / "configs/protocol_v1.0.sha256").read_text(encoding="utf-8").split()[0]
    assert hashlib.sha256(config).hexdigest() == expected


def test_ledger_reuses_successful_response_without_second_claim(tmp_path):
    ledger = RunLedger(tmp_path / "ledger.sqlite")
    payload = {"model": "fixture", "history": [1, 2, 3], "horizon": 7}
    first = ledger.claim(payload, estimated_cost_usd=0.5, max_cost_usd=1.0)
    assert first.should_call and first.status == "pending"
    ledger.mark_success(first.request_id, {"forecast": [4, 5]}, cost_usd=0.4)
    second = ledger.claim(payload, estimated_cost_usd=0.5, max_cost_usd=1.0)
    assert not second.should_call
    assert second.cached_response == {"forecast": [4, 5]}
    assert ledger.spent_usd() == 0.4


def test_target_coverage_threshold_is_applied_without_target_imputation():
    cutoff = pd.Timestamp("2022-12-31")
    dates = pd.date_range(cutoff - pd.Timedelta(days=729), cutoff + pd.Timedelta(days=365), freq="D")
    series = pd.Series(420.0, index=dates)
    target_dates = pd.date_range(cutoff + pd.Timedelta(days=1), periods=365, freq="D")
    series.loc[target_dates[:37]] = np.nan
    below = evaluate_window(series, cutoff)
    assert below["target_missing_count"] == 37
    assert below["target_coverage_fraction"] == pytest.approx(328 / 365)
    assert not below["eligible"]
    series.loc[target_dates[36]] = 420.0
    at_threshold = evaluate_window(series, cutoff)
    assert at_threshold["target_missing_count"] == 36
    assert at_threshold["target_coverage_fraction"] >= 0.90
    assert at_threshold["eligible"]


def test_real_pinned_snapshot_manifest_cohort_schema_and_audit_integrity():
    manifest_path = ROOT / "data/derived/source_manifest.csv"
    if not manifest_path.exists():
        pytest.skip("acquire the pinned reference snapshot before running real-data integration tests")
    manifest = pd.read_csv(manifest_path)
    if not all((ROOT / entry.local_path).is_file() for entry in manifest.itertuples(index=False)):
        pytest.skip("raw snapshot not bundled; run scripts/acquire_reference.py for source-file integration")
    for entry in manifest.itertuples(index=False):
        local = ROOT / entry.local_path
        digest = hashlib.sha256()
        with local.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        assert digest.hexdigest() == entry.local_sha256
    cohort = pd.read_parquet(ROOT / "data/derived/primary_cohort.parquet")
    schema = pd.read_parquet(ROOT / "data/derived/raw_file_schema_audit.parquet")
    audit = pd.read_parquet(ROOT / "data/derived/dataset_audit.parquet")
    assert manifest.source_path.is_unique and len(manifest) == 147
    raw = manifest[manifest.source_path.str.lower().str.endswith(".co2")]
    assert len(raw) == 140 and raw.local_path.map(lambda path: (ROOT / path).is_file()).all()
    assert len(cohort) == 70 and cohort.station_id.nunique() == 28
    assert set(cohort.source) == {"train.py::allowed_names"}
    assert len(schema) == 140 and schema.product_type.value_counts().to_dict() == {"NRT": 70, "L2": 70}
    assert schema.measurement_unit.nunique() == 1 and schema.measurement_unit.iloc[0] == "umol.mol-¹"
    assert schema.duplicate_timestamps_within_file.sum() == 0
    assert len(audit) == 70 and audit.old_new_overlapping_timestamps.sum() == 0
    assert audit[["esa_land_cover", "koppen_class", "elevation_m", "latitude"]].notna().all().all()


def test_frozen_eligibility_manifest_and_protocol_v11_hash():
    path = ROOT / "results/manifests/eligibility_manifest.parquet"
    if not path.exists():
        pytest.skip("generate eligibility manifests after acquiring the pinned data")
    manifest = pd.read_parquet(path)
    rolling = manifest.loc[manifest.experiment.eq("seasonal_rolling")]
    selected_dates = sorted(rolling.cutoff_date.unique())
    assert selected_dates == ["2022-11-15", "2023-02-13", "2023-05-14", "2023-08-12"]
    assert rolling.groupby("series_id").eligible.all().sum() == 36
    assert manifest.loc[manifest.eligible, "available_context_days"].eq(730).all()
    assert manifest.loc[manifest.eligible, "target_coverage_fraction"].ge(0.90).all()
    config = (ROOT / "configs/protocol_v1.1.yaml").read_bytes()
    expected = (ROOT / "configs/protocol_v1.1.sha256").read_text(encoding="utf-8").split()[0]
    assert hashlib.sha256(config).hexdigest() == expected


def test_baseline_prediction_output_preserves_missing_targets():
    path = ROOT / "results/predictions/causal_baselines.parquet"
    if not path.exists():
        pytest.skip("run the frozen causal baselines before testing prediction integration")
    predictions = pd.read_parquet(path)
    missing_rows = predictions.loc[~predictions.target_observed]
    assert len(predictions) > 0
    assert missing_rows.actual.isna().all()
    assert len(missing_rows) > 0
    assert predictions.protocol_sha256.nunique() == 1
    assert predictions.groupby(["series_id", "experiment", "cutoff_date", "model"]).lead_day.nunique().eq(365).all()
