"""Run the registered 365/730/1024 context ablation on common eligible cases."""

from __future__ import annotations

import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from co2_tsfm.causal import prepare_context  # noqa: E402
from co2_tsfm.baselines import forecast_metrics  # noqa: E402
from run_tsfm_ai_benchmark import (  # noqa: E402
    CONFIG, PREDICTION_PATH, digest, load_preflight, request_json, request_payload,
)
from tsfm_api_auth import get_tsfm_api_key  # noqa: E402

ELIGIBILITY = ROOT / "results/manifests/eligibility_manifest.parquet"
DAILY = ROOT / "data/derived/daily_series.parquet"
MAIN_CACHE = ROOT / CONFIG["benchmark"]["successful_response_cache"]
CACHE = ROOT / "results/raw_api/context_ablation_cache"
OUT = ROOT / "results/context_ablation"
REPORT = ROOT / "reports/context_ablation.md"
MODELS = ["chronos_2", "timesfm_2_5", "sundial"]
CONTEXTS = [365, 730, 1024]


def cases_and_contexts():
    elig = pd.read_parquet(ELIGIBILITY)
    terminal = elig[(elig.experiment == "terminal_year") & elig.eligible.astype(bool)]
    rolling_all = elig[(elig.experiment == "seasonal_rolling") & elig.eligible.astype(bool)]
    shared = rolling_all.groupby("series_id").cutoff_date.nunique()
    shared_ids = set(shared[shared == 4].index)
    rolling = rolling_all[rolling_all.series_id.isin(shared_ids)]
    cases = pd.concat([terminal, rolling], ignore_index=True).drop_duplicates(
        ["experiment", "series_id", "cutoff_date"])
    daily = pd.read_parquet(DAILY)
    series = {key: g.set_index("date").co2_umol_mol.sort_index() for key, g in daily.groupby("series_id")}
    records = []
    for row in cases.itertuples(index=False):
        cutoff = pd.Timestamp(row.cutoff_date)
        item = {"experiment": row.experiment, "series_id": row.series_id,
                "station_id": row.station_id, "cutoff_date": cutoff}
        valid = True
        for n in CONTEXTS:
            dates = pd.date_range(cutoff - pd.Timedelta(days=n - 1), cutoff, freq="D")
            audit = prepare_context(series[row.series_id].reindex(dates).tolist(), max_gap=7, filter_iqr_outliers=True)
            ok = len(audit.values) == n and all(v is not None for v in audit.values)
            item[f"context_{n}_eligible"] = ok
            item[f"context_{n}_missing_fraction"] = audit.missing_fraction_before
            item[f"context_{n}_imputed_fraction"] = audit.imputed_fraction
            item[f"context_{n}_longest_gap"] = audit.longest_gap
            item[f"_dates_{n}"] = dates
            item[f"_history_{n}"] = tuple(float(v) for v in audit.values) if ok else None
            valid &= ok
        item["common_context_eligible"] = valid
        records.append(item)
    frame = pd.DataFrame(records)
    return frame, series


def main():
    if not get_tsfm_api_key():
        raise RuntimeError("TSFM.ai API key missing; no calls sent.")
    models, smoke, credit_state = load_preflight("loaded-in-memory")
    models = {key: models[key] for key in MODELS if key in models}
    if set(models) != set(MODELS):
        raise RuntimeError(f"Ablation requires all three complete-output models; available: {sorted(models)}")
    frame, series = cases_and_contexts()
    OUT.mkdir(parents=True, exist_ok=True)
    frame.drop(columns=[c for c in frame.columns if c.startswith("_")]).to_csv(OUT / "context_eligibility.csv", index=False)
    common = frame[frame.common_context_eligible].copy()
    manifest = common.drop(columns=[c for c in common.columns if c.startswith("_")])
    manifest.to_parquet(OUT / "paired_case_manifest.parquet", index=False)
    manifest.to_csv(OUT / "paired_case_manifest.csv", index=False)
    if len(frame) != 189:
        raise RuntimeError(f"Expected 189 original benchmark cases, observed {len(frame)}")
    if len(common) == 0:
        raise RuntimeError("No cases support all registered contexts; no inference sent.")
    # Keep existing primary 730-day responses; only request missing 365/1024 forecasts.
    requests = []
    for item in common.to_dict("records"):
        row = type("Row", (), {"series_id": item["series_id"], "experiment": item["experiment"],
                                "cutoff_date": pd.Timestamp(item["cutoff_date"])})()
        for ctx in (365, 1024):
            dates = item[f"_dates_{ctx}"]
            history = item[f"_history_{ctx}"]
            for model_key, model in models.items():
                payload = request_payload(model["api_id"], row, history, dates)
                payload["metadata"] = {"surface": "co2_tsfm_context_ablation", "protocol": "1.1",
                                       "context_days": ctx}
                cache_key = digest(payload)
                requests.append((item, ctx, model_key, model, payload, cache_key))
    CACHE.mkdir(parents=True, exist_ok=True)
    missing = [r for r in requests if not (CACHE / f"{r[-1]}.json").exists()]
    price = sum(r[3]["price"] for r in missing)
    per_call = int(smoke.get("smoke_credit_delta", 0))
    projected = credit_state["task_usage"] + len(missing) * per_call
    limit = min(credit_state["credit_cap"], credit_state["credits_remaining"] + credit_state["task_usage"])
    if projected > limit:
        raise RuntimeError(f"Projected task credits {projected} exceed cap/account bound {limit}; no forecasts sent.")
    if price > float(CONFIG["benchmark"]["cost_cap_usd"]):
        raise RuntimeError(f"Projected ${price:.4f} exceeds cost cap; no forecasts sent.")
    print(json.dumps({"paired_cases": len(common), "eligible_input_cases": len(frame),
                      "counts_by_experiment": common.groupby("experiment").size().to_dict(),
                      "contexts": CONTEXTS, "models": MODELS,
                      "new_requests": len(missing), "cost_estimate_usd": price,
                      "projected_task_credits": projected, "credit_cap": limit}, indent=2))

    for i, (item, ctx, model_key, model, payload, cache_key) in enumerate(missing, 1):
        try:
            response = request_json("/v1/forecast", method="POST", body=payload)
        except Exception as exc:
            record = {"provider": "tsfm.ai", "context_days": ctx, "series_id": item["series_id"],
                      "experiment": item["experiment"], "cutoff_date": str(item["cutoff_date"]),
                      "model_key": model_key, "payload_sha256": cache_key, "error": str(exc),
                      "captured_utc": datetime.now(UTC).isoformat(),
                      "billing_completion_unknown": True}
            (OUT / f"failed_{cache_key}.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
            raise RuntimeError(f"Ablation call failed for {model_key}/{ctx}/{item['series_id']}; stopped immediately.") from exc
        output = response.get("outputs", [{}])[0]
        mean = output.get("mean", [])
        if response.get("model") != model["api_id"] or int(response.get("prediction_length", -1)) != 365 or len(mean) != 365:
            (OUT / f"malformed_{cache_key}.json").write_text(json.dumps(response, indent=2), encoding="utf-8")
            raise RuntimeError(f"Malformed response for {model_key}/{ctx}; stopped without padding.")
        record = {"provider": "tsfm.ai", "context_days": ctx, "series_id": item["series_id"],
                  "experiment": item["experiment"], "cutoff_date": str(item["cutoff_date"]),
                  "model_key": model_key, "model_id": model["api_id"], "payload_sha256": cache_key,
                  "captured_utc": datetime.now(UTC).isoformat(), "response": response}
        (CACHE / f"{cache_key}.json").write_text(json.dumps(record, separators=(",", ":")), encoding="utf-8")
        if i % 25 == 0 or i == len(missing):
            billing = request_json("/api/account/billing")
            used = int(billing.get("credits_used", 0)); balance = int(billing.get("credits_remaining", -1))
            task_used = max(0, used - credit_state["credits_at_task_start"],
                            credit_state["balance_at_task_start"] - balance)
            if task_used >= credit_state["credit_cap"] or balance < 1:
                raise RuntimeError("Credit cap/account balance reached; stopped before next forecast.")
            print(f"Completed {i}/{len(missing)} uncached context forecasts; task credits {task_used}/{credit_state['credit_cap']}.", flush=True)

    # Score common windows/horizons. For context 730 use the original saved forecast exactly.
    primary = pd.read_parquet(PREDICTION_PATH)
    rows = []
    prediction_rows = []
    for item in common.to_dict("records"):
        cutoff = pd.Timestamp(item["cutoff_date"])
        target_dates = pd.date_range(cutoff + pd.Timedelta(days=1), periods=365, freq="D")
        actual = series[item["series_id"]].reindex(target_dates).to_numpy(float)
        for ctx in CONTEXTS:
            history = item[f"_history_{ctx}"]
            for model_key in MODELS:
                if ctx == 730:
                    g = primary[(primary.experiment == item["experiment"]) & (primary.series_id == item["series_id"]) &
                                (primary.cutoff_date.astype(str) == cutoff.date().isoformat()) &
                                (primary.model_key == model_key)].sort_values("lead")
                    prediction = g.prediction_mean.to_numpy(float).reshape(-1)
                    response_id = g.response_id.iloc[0]
                    quantiles = {col: g[col].to_numpy(float).reshape(-1) for col in g.columns if col.startswith("q0.")}
                else:
                    row = type("Row", (), {"series_id": item["series_id"], "experiment": item["experiment"], "cutoff_date": cutoff})()
                    dates = item[f"_dates_{ctx}"]
                    payload = request_payload(models[model_key]["api_id"], row, history, dates)
                    payload["metadata"] = {"surface": "co2_tsfm_context_ablation", "protocol": "1.1", "context_days": ctx}
                    cache_key = digest(payload)
                    response = json.loads((CACHE / f"{cache_key}.json").read_text(encoding="utf-8"))["response"]
                    prediction = np.asarray(response["outputs"][0]["mean"], dtype=float).reshape(-1)
                    response_id = response.get("id")
                    quantiles = {f"q{float(q['level']):g}": np.asarray(q["values"], dtype=float).reshape(-1)
                                 for q in response["outputs"][0].get("quantile_predictions", [])}
                for lead in range(365):
                    qvalues = {name: float(vals[lead]) for name, vals in quantiles.items()}
                    prediction_rows.append({"experiment": item["experiment"], "series_id": item["series_id"],
                                            "station_id": item["station_id"], "cutoff_date": cutoff,
                                            "model_key": model_key, "context_days": ctx, "lead": lead + 1,
                                            "target_date": target_dates[lead],
                                            "prediction_mean": float(prediction[lead]),
                                            "target": actual[lead] if np.isfinite(actual[lead]) else np.nan,
                                            "target_observed": bool(np.isfinite(actual[lead])),
                                            "context_missing_fraction": item[f"context_{ctx}_missing_fraction"],
                                            "context_imputed_fraction": item[f"context_{ctx}_imputed_fraction"],
                                            "context_longest_gap": item[f"context_{ctx}_longest_gap"],
                                            "response_id": response_id, **qvalues})
                for horizon in (7, 30, 90, 365):
                    score = forecast_metrics(actual[:horizon].tolist(), prediction[:horizon], history)
                    rows.append({"experiment": item["experiment"], "series_id": item["series_id"],
                                 "station_id": item["station_id"], "cutoff_date": cutoff,
                                 "model_key": model_key, "context_days": ctx, "horizon_days": horizon,
                                 "mae": score.mae, "rmse": score.rmse, "mase": score.mase,
                                 "smape": score.smape, "target_coverage_fraction": score.target_coverage_fraction,
                                 "target_missing_count": score.target_missing_count, "response_id": response_id})
    scores = pd.DataFrame(rows)
    predictions = pd.DataFrame(prediction_rows)
    scores.to_parquet(OUT / "context_ablation_metrics.parquet", index=False)
    scores.to_csv(OUT / "context_ablation_metrics.csv", index=False)
    predictions.to_parquet(OUT / "context_ablation_predictions.parquet", index=False)
    predictions.to_csv(OUT / "context_ablation_predictions.csv", index=False)
    summary = scores.groupby(["experiment", "model_key", "context_days", "horizon_days"]).agg(
        cases=("cutoff_date", "size"), unique_series=("series_id", "nunique"), mae=("mae", "mean"), rmse=("rmse", "mean"),
        mase=("mase", "mean"), smape=("smape", "mean")).reset_index()
    summary.to_parquet(OUT / "context_ablation_summary.parquet", index=False)
    summary.to_csv(OUT / "context_ablation_summary.csv", index=False)
    paired = scores[scores.horizon_days.eq(365)].pivot(
        index=["experiment", "series_id", "station_id", "cutoff_date", "model_key"],
        columns="context_days", values="mae").reset_index()
    paired["mae_delta_365_vs_730"] = paired[365] - paired[730]
    paired["mae_delta_1024_vs_730"] = paired[1024] - paired[730]
    paired.to_parquet(OUT / "paired_365d_mae_differences.parquet", index=False)
    paired.to_csv(OUT / "paired_365d_mae_differences.csv", index=False)
    delta = paired.groupby(["experiment", "model_key"])[["mae_delta_365_vs_730", "mae_delta_1024_vs_730"]].mean()
    lines = ["# Context-length ablation", "",
             f"Executed with TSFM.ai on {datetime.now(UTC).date().isoformat()} after the primary 730-day forecasts were complete. This is a paired complete-context subset; all models and context lengths share the same cases. Cases lacking a complete causal context at any requested length are omitted from every ablation arm.", "",
             f"Eligible primary windows: {len(frame)}. Common 365/730/1024-day context windows: {len(common)} ({int(common.experiment.eq('terminal_year').sum())} terminal; {int(common.experiment.eq('seasonal_rolling').sum())} rolling). 730-day predictions reuse the original primary response; new requests were made only for 365 and 1024 days.", "",
             "Context availability exclusions arise from history length or edge/long internal gaps that remain after causal IQR filtering and <=7-day internal interpolation. No target value is used to build a context.", "",
             "| Experiment | Model | Context | Horizon | Windows | Series | MAE | RMSE | MASE | sMAPE |", "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in summary.itertuples(index=False):
        lines.append(f"| {r.experiment} | {r.model_key} | {r.context_days} | {r.horizon_days} | {r.cases} | {r.unique_series} | {r.mae:.4f} | {r.rmse:.4f} | {r.mase:.4f} | {r.smape:.4f} |")
    lines += ["", "## Paired 365-day MAE differences", "",
              "Differences below are simple means over the same forecast windows (negative favors the shorter/longer context relative to 730 days). They are descriptive and not station-weighted inferential estimates.", "",
              "| Experiment | Model | 365 minus 730 | 1024 minus 730 |", "|---|---|---:|---:|"]
    for (exp, model), r in delta.iterrows():
        lines.append(f"| {exp} | {model} | {r.mae_delta_365_vs_730:+.4f} | {r.mae_delta_1024_vs_730:+.4f} |")
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    billing = request_json("/api/account/billing")
    status = {"provider": "tsfm.ai", "completed_utc": datetime.now(UTC).isoformat(),
              "primary_cases_assessed": len(frame), "paired_common_cases": len(common),
              "paired_common_by_experiment": common.groupby("experiment").size().to_dict(),
              "new_forecast_requests": len(missing), "cached_requests_reused": len(requests)-len(missing),
              "cost_estimate_usd": price, "task_credit_cap": credit_state["credit_cap"],
              "credits_remaining_after": int(billing.get("credits_remaining", -1)),
              "models": MODELS, "contexts": CONTEXTS,
              "score_path": str((OUT / "context_ablation_metrics.parquet").relative_to(ROOT)),
              "prediction_rows": len(predictions),
              "prediction_path": str((OUT / "context_ablation_predictions.parquet").relative_to(ROOT))}
    (OUT / "context_ablation_status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
    print(json.dumps(status, indent=2))


if __name__ == "__main__":
    main()
