"""Build causal eligibility manifests and choose rolling origins without model results."""

from __future__ import annotations

import hashlib
import argparse
import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from co2_tsfm.causal import prepare_context

ROOT = Path(__file__).resolve().parents[1]
DAILY_PATH = ROOT / "data/derived/daily_series.parquet"
AUDIT_PATH = ROOT / "data/derived/dataset_audit.parquet"
PROTOCOL_V10 = ROOT / "configs/protocol_v1.0.yaml"
HASH_V10 = ROOT / "configs/protocol_v1.0.sha256"
PROTOCOL_V11 = ROOT / "configs/protocol_v1.1.yaml"
ORIGIN_SPACING_DAYS = 90
HORIZON = 365
CONTEXT = 730
MIN_TARGET_COVERAGE = 0.90
MIN_CONTEXT_VALUES = 730
MAX_CONTEXT_GAP = 7


def hash_bytes(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def context_quality(raw: np.ndarray) -> tuple[bool, dict]:
    """Vectorized equivalent of the context-only IQR and bounded-gap policy."""
    finite = np.isfinite(raw)
    if len(raw) != CONTEXT or finite.sum() < 4:
        return False, {"context_missing_fraction": 1 - finite.mean() if len(raw) else 1.0,
                       "context_imputed_fraction": 0.0, "context_longest_gap": len(raw),
                       "outlier_bounds": None}
    observed = raw[finite]
    q1, q3 = np.quantile(observed, [0.25, 0.75])
    spread = q3 - q1
    bounds = (float(q1 - 1.5 * spread), float(q3 + 1.5 * spread))
    outlier = finite & ((raw < bounds[0]) | (raw > bounds[1]))
    bad = (~finite) | outlier
    if bad.any():
        edges = np.diff(np.r_[False, bad, False].astype(np.int8))
        starts = np.flatnonzero(edges == 1)
        ends = np.flatnonzero(edges == -1)
        lengths = ends - starts
        longest = int(lengths.max())
        fillable = starts[0] > 0 and ends[-1] < len(raw) and bool(np.all(lengths <= MAX_CONTEXT_GAP))
    else:
        longest = 0
        fillable = True
    diagnostics = {
        "context_missing_fraction": float((~finite).mean()),
        "context_imputed_fraction": float(bad.sum() / len(raw)) if fillable else 0.0,
        "context_longest_gap": longest,
        "outlier_bounds": bounds,
    }
    return bool(fillable), diagnostics


def evaluate_window(series: pd.Series, cutoff: pd.Timestamp) -> dict:
    cutoff = pd.Timestamp(cutoff)
    context_start = cutoff - pd.Timedelta(days=CONTEXT - 1)
    target_start = cutoff + pd.Timedelta(days=1)
    target_end = cutoff + pd.Timedelta(days=HORIZON)
    target_dates = pd.date_range(target_start, target_end, freq="D")
    context = series.loc[context_start:cutoff]
    target = series.reindex(target_dates)
    target_valid = int(target.notna().sum())
    coverage = target_valid / HORIZON
    cleanable, diagnostics = context_quality(context.to_numpy(dtype=float))
    reason = ""
    if len(context) != CONTEXT:
        reason = "less_than_730_calendar_context_days"
    elif not cleanable:
        reason = "context_has_unfillable_edge_or_gt7_day_gap_after_context_only_iqr"
    elif coverage < MIN_TARGET_COVERAGE:
        reason = "target_coverage_below_0.90"
    return {
        "cutoff_date": cutoff.date().isoformat(), "target_start": target_start.date().isoformat(),
        "target_end": target_end.date().isoformat(), "requested_context_days": CONTEXT,
        "available_context_days": len(context), "actual_context_days_supplied": CONTEXT if cleanable else 0,
        **diagnostics, "target_coverage_fraction": coverage,
        "target_missing_count": HORIZON - target_valid,
        "eligible": not reason, "exclusion_reason": reason,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--freeze-existing", action="store_true", help="write v1.1 from the completed audited manifests")
    args = parser.parse_args()
    before_hash = hash_bytes(PROTOCOL_V10)
    expected_hash = HASH_V10.read_text(encoding="utf-8").split()[0]
    if before_hash != expected_hash:
        raise RuntimeError("protocol v1.0 hash has changed; refusing to continue")
    if args.freeze_existing:
        summary = json.loads((ROOT / "data/derived/eligibility_summary.json").read_text(encoding="utf-8"))
        eligibility = pd.read_parquet(ROOT / "results/manifests/eligibility_manifest.parquet")
        terminal = eligibility.loc[eligibility.experiment.eq("terminal_year")]
        rolling = pd.read_csv(ROOT / "results/manifests/rolling_origin_coverage.csv")
        candidates = pd.read_csv(ROOT / "results/manifests/rolling_candidate_cutoffs.csv")
        best = candidates.iloc[0]
        if best.eligible_physical_stations_all_four != summary["rolling_eligible_stations_all_four"] or best.eligible_series_all_four != summary["rolling_eligible_series_all_four"]:
            raise RuntimeError("saved selected origins do not match candidate ranking")
        if summary["protocol_v10_hash_before_selection"] != before_hash:
            raise RuntimeError("saved eligibility manifest came from another v1.0 hash")
        write_protocol(summary, terminal, rolling)
        print(f"Frozen protocol v1.1 from audited manifests; SHA-256 {hash_bytes(PROTOCOL_V11)}")
        return
    daily = pd.read_parquet(DAILY_PATH)
    daily["date"] = pd.to_datetime(daily["date"])
    by_series = {
        label: frame.set_index("date")["co2_umol_mol"].sort_index()
        for label, frame in daily.groupby("series_id", sort=True)
    }
    audit = pd.read_parquet(AUDIT_PATH).set_index("station_height_label")
    if len(by_series) != 70:
        raise RuntimeError(f"expected 70 daily series, found {len(by_series)}")

    terminal_rows = []
    for label, series in by_series.items():
        cutoff = pd.Timestamp(series.index[-1]) - pd.Timedelta(days=HORIZON)
        result = evaluate_window(series, cutoff)
        terminal_rows.append({"series_id": label, "station_id": audit.loc[label, "station_id"],
                              "experiment": "terminal_year", **result})
    terminal = pd.DataFrame(terminal_rows)

    earliest_series_start = max(series.index.min() for series in by_series.values())
    latest_series_end = min(series.index.max() for series in by_series.values())
    earliest_final = earliest_series_start + pd.Timedelta(days=CONTEXT - 1 + 3 * ORIGIN_SPACING_DAYS)
    latest_final = latest_series_end - pd.Timedelta(days=HORIZON)
    if earliest_final > latest_final:
        # Still evaluate the wider date range; the intersection is empty only for all-series
        # coverage. This permits the registered station-first maximum shared cohort search.
        earliest_final = min(s.index.min() for s in by_series.values()) + pd.Timedelta(days=CONTEXT - 1 + 3 * ORIGIN_SPACING_DAYS)
    candidate_finals = pd.date_range(earliest_final, latest_final, freq="D")
    window_cache: dict[tuple[str, str], dict] = {}

    def result_for(label: str, cutoff: pd.Timestamp) -> dict:
        key = (label, cutoff.date().isoformat())
        if key not in window_cache:
            window_cache[key] = evaluate_window(by_series[label], cutoff)
        return window_cache[key]

    candidate_rows = []
    for final in candidate_finals:
        origins = [final - pd.Timedelta(days=3 * ORIGIN_SPACING_DAYS),
                   final - pd.Timedelta(days=2 * ORIGIN_SPACING_DAYS),
                   final - pd.Timedelta(days=ORIGIN_SPACING_DAYS), final]
        all_four_series = []
        per_origin_series = []
        for origin in origins:
            per_origin_series.append([
                label for label in by_series if result_for(label, origin)["eligible"]
            ])
        common_series = set(per_origin_series[0]).intersection(*(set(s) for s in per_origin_series[1:]))
        station_codes = {audit.loc[label, "station_id"] for label in common_series}
        candidate_rows.append({
            "origin_dates": json.dumps([d.date().isoformat() for d in origins]),
            "final_origin": final.date().isoformat(),
            "eligible_physical_stations_all_four": len(station_codes),
            "eligible_series_all_four": len(common_series),
            "eligible_series_by_origin": json.dumps([len(s) for s in per_origin_series]),
            "eligible_physical_stations_by_origin": json.dumps([
                len({audit.loc[label, "station_id"] for label in s}) for s in per_origin_series
            ]),
        })
    candidates = pd.DataFrame(candidate_rows)
    if candidates.empty:
        raise RuntimeError("no 4-origin candidate sets could be formed")
    candidates = candidates.sort_values(
        ["eligible_physical_stations_all_four", "eligible_series_all_four", "final_origin"],
        ascending=[False, False, False], kind="stable",
    ).reset_index(drop=True)
    candidates.to_csv(ROOT / "results/manifests/rolling_candidate_cutoffs.csv", index=False)
    candidates.to_parquet(ROOT / "results/manifests/rolling_candidate_cutoffs.parquet", index=False)
    selected_origins = json.loads(candidates.iloc[0]["origin_dates"])
    selected_rows = []
    for date in selected_origins:
        cutoff = pd.Timestamp(date)
        for label, series in by_series.items():
            selected_rows.append({"series_id": label, "station_id": audit.loc[label, "station_id"],
                                  "experiment": "seasonal_rolling", **result_for(label, cutoff)})
    rolling = pd.DataFrame(selected_rows)
    eligibility = pd.concat([terminal, rolling], ignore_index=True)
    eligibility.to_csv(ROOT / "results/manifests/eligibility_manifest.csv", index=False)
    eligibility.to_parquet(ROOT / "results/manifests/eligibility_manifest.parquet", index=False)
    origin_coverage = rolling.groupby("cutoff_date").agg(
        eligible_series=("eligible", "sum"),
        eligible_stations=("station_id", lambda x: x[rolling.loc[x.index, "eligible"]].nunique()),
        mean_target_coverage=("target_coverage_fraction", "mean"),
        minimum_target_coverage=("target_coverage_fraction", "min"),
    ).reset_index()
    origin_coverage.to_csv(ROOT / "results/manifests/rolling_origin_coverage.csv", index=False)

    eligible_terminal = terminal.loc[terminal.eligible]
    eligible_rolling_ids = set(rolling.loc[rolling.eligible, "series_id"])
    rolling_all_four = rolling.groupby("series_id")["eligible"].all()
    rolling_series = int(rolling_all_four.sum())
    all_four_ids = set(rolling_all_four.index[rolling_all_four])
    rolling_stations = rolling.loc[rolling.series_id.isin(all_four_ids), "station_id"].nunique()
    summary = {
        "terminal_eligible_series": int(terminal.eligible.sum()),
        "terminal_eligible_stations": int(terminal.loc[terminal.eligible, "station_id"].nunique()),
        "terminal_ineligible_reasons": terminal.loc[~terminal.eligible, "exclusion_reason"].value_counts().to_dict(),
        "rolling_origins": selected_origins,
        "rolling_eligible_series_all_four": rolling_series,
        "rolling_eligible_stations_all_four": int(rolling_stations),
        "rolling_ineligible_series_by_origin": {
            date: int((~group.eligible).sum()) for date, group in rolling.groupby("cutoff_date")
        },
        "rolling_candidate_count": len(candidates),
        "cutoff_rule": "maximize station count across all four; then series count; then latest final origin",
        "spacing_days": ORIGIN_SPACING_DAYS,
        "protocol_v10_hash_before_selection": before_hash,
        "tsfm_results_viewed": False,
    }
    (ROOT / "data/derived/eligibility_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    write_protocol(summary, terminal, origin_coverage)
    print(json.dumps(summary, indent=2))


def write_protocol(summary: dict, terminal: pd.DataFrame, coverage: pd.DataFrame) -> None:
    v10_text = PROTOCOL_V10.read_text(encoding="utf-8")
    # v1.0 has a pre-existing indentation error: `tuning` is a sibling key to
    # a YAML sequence. Repair the in-memory representation only; never rewrite v1.0.
    malformed = "baselines:\n  - persistence\n  - seasonal_naive_365\n  - seasonal_naive_365_plus_drift\n  - ets\n  - prophet\n  tuning: none_on_test_or_target_window"
    repaired = "baselines:\n  methods:\n    - persistence\n    - seasonal_naive_365\n    - seasonal_naive_365_plus_drift\n    - ets\n    - prophet\n  tuning: none_on_test_or_target_window"
    if malformed not in v10_text:
        raise RuntimeError("expected v1.0 baseline YAML structure was not found")
    source = yaml.safe_load(v10_text.replace(malformed, repaired, 1))
    protocol = copy.deepcopy(source)
    protocol["protocol"]["version"] = "1.1.0"
    protocol["protocol"]["status"] = "frozen_before_tsfm_results"
    protocol["protocol"]["protocol_hash_file"] = "configs/protocol_v1.1.sha256"
    protocol["protocol"]["freeze_note"] = (
        "Data-dependent cohort, eligibility, and rolling dates were populated from the pinned "
        "source audit before any TSFM scientific results were viewed. No model outputs were inspected."
    )
    protocol["data"]["source"] = {
        "repository": "pacaru2/co2_icos_paper", "commit_sha": "e3b97bbbc5f64ae30b2a4766e9916ccf4867a609",
        "primary_series": 70, "physical_stations": 28,
        "source_files": 140, "units_from_headers": ["umol.mol-¹"],
        "duplicate_timestamp_precedence": "L2 over NRT; no duplicate timestamps observed",
    }
    protocol["data"]["target_units"] = "micromoles per mole (umol.mol-¹; ICOS header unit)"
    protocol["data"]["eligibility"] = {
        "minimum_target_coverage_fraction": MIN_TARGET_COVERAGE,
        "terminal_eligible_series": summary["terminal_eligible_series"],
        "terminal_eligible_stations": summary["terminal_eligible_stations"],
        "rolling_eligible_series_all_origins": summary["rolling_eligible_series_all_four"],
        "rolling_eligible_stations_all_origins": summary["rolling_eligible_stations_all_four"],
    }
    protocol["forecasting"]["experiments"]["terminal_year"]["per_series_cutoff_dates"] = {
        row.series_id: row.cutoff_date for row in terminal.itertuples()
    }
    protocol["forecasting"]["experiments"]["terminal_year"]["eligibility_manifest"] = "results/manifests/eligibility_manifest.parquet"
    protocol["forecasting"]["experiments"]["seasonal_rolling"]["origin_dates"] = summary["rolling_origins"]
    protocol["forecasting"]["experiments"]["seasonal_rolling"]["origin_coverage"] = coverage.to_dict("records")
    protocol["forecasting"]["experiments"]["seasonal_rolling"]["selection_rule"] = summary["cutoff_rule"]
    protocol["changes"] = {
        "from_version": "1.0.0", "reason": "resolve previously blocked data-dependent fields from the pinned source audit",
        "performed_before_viewing_tsfm_results": True,
        "scientific_questions_models_context_horizons_metric_inferential_unit_ablation_changed": False,
        "v1_0_yaml_syntax_repaired_in_v1_1": "baseline list is nested under baselines.methods so the existing tuning key is valid YAML; v1.0 remains byte-for-byte unchanged",
    }
    PROTOCOL_V11.write_text(yaml.safe_dump(protocol, sort_keys=False, allow_unicode=True), encoding="utf-8")
    digest = hash_bytes(PROTOCOL_V11)
    (ROOT / "configs/protocol_v1.1.sha256").write_text(f"{digest}  configs/protocol_v1.1.yaml\n", encoding="utf-8")
    (ROOT / "reports/protocol_change_v1.0_to_v1.1.md").write_text(
        "# Protocol update v1.0 → v1.1\n\n"
        "Protocol v1.0 is preserved unchanged. Version 1.1 fills fields deliberately left unresolved in v1.0: "
        "pinned source identity and 70/28 cohort, actual Experiment A eligibility and per-series cutoffs, "
        "four rolling-origin dates and their observed coverage, and the selected common-window counts. "
        "No scientific question, candidate model family, 730-day primary context, horizon, primary MAE, "
        "station-level inferential unit, or context ablation changed. A pre-existing YAML indentation error in v1.0's baseline section was repaired in v1.1 only by nesting the existing methods under `baselines.methods`; this does not alter the methods or tuning rule. The update was created before viewing "
        "any TSFM scientific results; none have been run.\n\n"
        f"- v1.0 SHA-256: `{hash_bytes(PROTOCOL_V10)}`\n"
        f"- v1.1 SHA-256: `{digest}`\n"
        f"- Selected rolling origins: {', '.join(summary['rolling_origins'])}\n"
        f"- Selection rule: {summary['cutoff_rule']}\n"
        "- Input evidence: pinned source audit and target coverage only; no model output.\n",
        encoding="utf-8",
    )
    if hash_bytes(PROTOCOL_V10) != HASH_V10.read_text(encoding="utf-8").split()[0]:
        raise RuntimeError("protocol v1.0 was modified during v1.1 generation")
    candidates = pd.read_csv(ROOT / "results/manifests/rolling_candidate_cutoffs.csv").head(10)
    selected = json.loads(candidates.iloc[0].origin_dates)
    coverage_by_date = coverage.set_index("cutoff_date")
    lines = [
        "# Rolling-origin selection", "",
        f"The program evaluated {summary['rolling_candidate_count']:,} consecutive-day candidate final dates with exactly 90 days between the four cutoffs. Each candidate was scored from dataset eligibility alone, without model outputs. Ranking: maximize physical stations eligible at all four cutoffs, then eligible series, then choose the latest final cutoff.", "",
        "## Selected origins", "",
        "| Cutoff | Series eligible at this cutoff | Stations eligible at this cutoff | Mean target coverage across 70 | Minimum target coverage across 70 |",
        "|---|---:|---:|---:|---:|",
    ]
    for date in selected:
        row = coverage_by_date.loc[date]
        lines.append(f"| {date} | {int(row.eligible_series)} | {int(row.eligible_stations)} | {row.mean_target_coverage:.4f} | {row.minimum_target_coverage:.4f} |")
    lines.extend([
        "", f"The selected common intersection contains {summary['rolling_eligible_series_all_four']} series across {summary['rolling_eligible_stations_all_four']} physical stations at every origin. Per-origin individual eligibility counts above are larger and are not added to the common rolling cohort.",
        "", "## Top-ranked candidate sets", "",
        "Full coverage statistics and all candidate sets are in `results/manifests/rolling_candidate_cutoffs.csv` / `.parquet`.", "",
        "| Rank | Origin dates | Eligible stations at all four | Eligible series at all four | Series eligible by origin |",
        "|---:|---|---:|---:|---|",
    ])
    for rank, row in enumerate(candidates.itertuples(index=False), start=1):
        dates = ", ".join(json.loads(row.origin_dates))
        by_origin = ", ".join(str(v) for v in json.loads(row.eligible_series_by_origin))
        lines.append(f"| {rank} | {dates} | {row.eligible_physical_stations_all_four} | {row.eligible_series_all_four} | {by_origin} |")
    (ROOT / "reports/rolling_origin_selection.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
