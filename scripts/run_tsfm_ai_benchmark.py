"""Run the frozen zero-shot benchmark through TSFM.ai after all preflight gates pass.

This script has no local-model fallback. It reuses successful per-request API
responses from an on-disk cache and estimates the outstanding request cost
before making any forecast calls.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from co2_tsfm.baselines import forecast_metrics
from co2_tsfm.causal import prepare_context
from tsfm_api_auth import get_tsfm_api_key

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs/tsfm_ai_execution.yaml"
CONFIG = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
API = CONFIG["api_origin"].rstrip("/")
REGISTRY_PATH = ROOT / CONFIG["model_registry"]
CATALOG_PATH = ROOT / CONFIG["catalog_snapshot"]
SMOKE_PATH = ROOT / CONFIG["smoke_test"]["save_raw_response_to"]
ELIGIBILITY_PATH = ROOT / "results/manifests/eligibility_manifest.parquet"
DAILY_PATH = ROOT / "data/derived/daily_series.parquet"
CACHE = ROOT / CONFIG["benchmark"]["successful_response_cache"]
ERRORS = ROOT / "results/raw_api/errors"
PREDICTION_PATH = ROOT / "results/predictions/tsfm_ai_benchmark.parquet"
METRICS_PATH = ROOT / "results/metrics/tsfm_ai_benchmark.parquet"
STATUS_PATH = ROOT / "data/derived/tsfm_ai_benchmark_status.json"
COMPATIBILITY_PATH = ROOT / "results/manifests/tsfm_ai_model_compatibility.json"
HORIZONS = (7, 30, 90, 365)


def request_json(path: str, *, method="GET", body=None):
    if method == "POST" and body is None:
        body = {}
    command = ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(ROOT / "scripts/tsfm_ai_http.ps1"),
               "-Path", path, "-Method", method]
    last_error = None
    for attempt in range(2):
        result = subprocess.run(command, input=json.dumps(body) if body is not None else "",
                                capture_output=True, text=True, timeout=180, check=False)
        if not result.returncode:
            return json.loads(result.stdout)
        last_error = result.stderr.strip()[:1000]
        # Gateway failures are occasionally transient. A bounded single retry is
        # permitted by the user's explicit credit cap; every call remains budgeted.
        if attempt == 0 and any(code in last_error for code in ("(502)", "(503)", "(504)")):
            time.sleep(3)
            continue
        break
    raise RuntimeError(f"TSFM.ai {method} {path} failed after bounded retry: {last_error}")


def digest(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def load_preflight(key: str):
    if not CONFIG["benchmark"].get("full_run_enabled", False):
        raise RuntimeError("full_run_enabled is false; pass smoke and explicitly unlock the benchmark first.")
    if not SMOKE_PATH.exists():
        raise RuntimeError("The real-data TSFM.ai smoke result is missing.")
    smoke = json.loads(SMOKE_PATH.read_text(encoding="utf-8"))
    if smoke.get("provider") != "tsfm.ai" or smoke.get("status") == "FAIL":
        raise RuntimeError("The smoke artifact does not document a TSFM.ai pass.")
    validation = request_json("/v1/validate", method="POST", body={})
    if validation.get("valid") is not True:
        raise RuntimeError("TSFM.ai credential validation did not return valid=true.")
    billing = request_json("/api/account/billing")
    credits_remaining = int(billing.get("credits_remaining", -1))
    credits_used = int(billing.get("credits_used", 0))
    if credits_remaining < 1:
        raise RuntimeError("TSFM.ai reports no remaining API credits; benchmark was not sent.")
    credit_cap = int(CONFIG["benchmark"]["credit_cap"])
    credits_at_task_start = int(smoke.get("credits_used_before", 0))
    balance_at_task_start = int(smoke.get("credit_balance_before", 0))
    task_credit_usage = max(
        0,
        credits_used - credits_at_task_start,
        balance_at_task_start - credits_remaining,
    )
    if task_credit_usage >= credit_cap:
        raise RuntimeError(f"Task credit cap {credit_cap} already reached; no forecast sent.")
    catalog = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
    captured = datetime.fromisoformat(catalog["captured_utc"].replace("Z", "+00:00"))
    age_hours = (datetime.now(UTC) - captured).total_seconds() / 3600
    if age_hours > 24 or age_hours < -1:
        raise RuntimeError(f"Catalog snapshot is {age_hours:.1f} hours old; refresh within 24 hours of execution.")
    details = catalog.get("registered_api_model_details", {})
    registry = yaml.safe_load(REGISTRY_PATH.read_text(encoding="utf-8"))
    model_configs = registry["models"]
    model_records = {}
    for key_name in CONFIG["benchmark"]["primary_candidates"]:
        entry = model_configs[key_name]
        api_id = entry.get("api_model_id")
        detail_entry = details.get(api_id, details.get(key_name, {}))
        detail = detail_entry.get("model", detail_entry)
        if not api_id or detail.get("id") != api_id:
            raise RuntimeError(f"Live TSFM.ai catalog lacks exact registered ID for {key_name}.")
        active_status = detail.get("status") in {"online", "available"}
        forecast_supported = (
            bool({"forecast", "forecasting"} & set(detail.get("supported_tasks", [])))
            or "forecast" in detail.get("capabilities", [])
        )
        if not active_status or not forecast_supported:
            raise RuntimeError(f"Model {api_id} is not online and forecast-capable.")
        context = detail.get("max_context_length") or detail.get("context_length")
        output = detail.get("max_output_tokens") or detail.get("max_prediction_length")
        if context is None or int(context) < 730:
            raise RuntimeError(f"{api_id} does not document >=730 context points.")
        if output is None or int(output) < 365:
            raise RuntimeError(f"{api_id} does not document >=365 forecast points.")
        price = detail.get("cost_per_request_usd")
        if price is None or float(price) <= 0:
            raise RuntimeError(f"{api_id} does not publish a positive request price.")
        model_records[key_name] = {"api_id": api_id, "price": float(price), "catalog": detail}
    credit_state = {
        "task_usage": task_credit_usage,
        "credits_remaining": credits_remaining,
        "credits_at_task_start": credits_at_task_start,
        "balance_at_task_start": balance_at_task_start,
        "credit_cap": credit_cap,
    }
    return model_records, smoke, credit_state


def request_payload(model_id: str, row, history: tuple[float, ...], origin: pd.DatetimeIndex):
    return {
        "model": model_id,
        "inputs": [{
            "start": origin[0].strftime("%Y-%m-%dT00:00:00Z"),
            "target": [[float(value)] for value in history],
            "metadata": {"item_id": f"{row.series_id}|{row.experiment}|{row.cutoff_date}"},
        }],
        "parameters": {
            "prediction_length": 365,
            "frequency": "D",
            "quantile_levels": [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95],
        },
        "metadata": {"surface": "co2_tsfm_benchmark", "protocol": "1.1"},
    }


def recorded_model_exclusions():
    """Quarantine models with recorded unusable outputs or repeated transport failures.

    We never pad or extrapolate provider outputs to satisfy the registered horizon.
    A model is excluded from subsequent requests only after a raw response documents
    the requested 365-point horizon but returns fewer numeric forecast rows.
    """
    excluded = {}
    if not ERRORS.exists():
        return excluded
    for path in sorted([*ERRORS.glob("*.json"), *ERRORS.glob("*.transport.json")]):
        try:
            diagnostic = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        response = diagnostic.get("response", {})
        model_key = diagnostic.get("model_key")
        if path.name.endswith(".transport.json"):
            if model_key:
                excluded[model_key] = {
                    "api_id": diagnostic.get("requested_model_id"),
                    "reason": "provider_returned_repeated_502_after_bounded_retry; completion_and_billing_unknown",
                    "payload_sha256": diagnostic.get("payload_sha256"),
                    "diagnostic_path": str(path.relative_to(ROOT)),
                }
            continue
        outputs = response.get("outputs", [])
        mean = outputs[0].get("mean", []) if outputs else []
        expected = int(diagnostic.get("expected_prediction_length", -1))
        actual = len(mean)
        if (model_key and expected == 365 and actual != expected
                and response.get("model") == diagnostic.get("requested_model_id")
                and int(response.get("prediction_length", -1)) == expected):
            excluded[model_key] = {
                "api_id": diagnostic.get("requested_model_id"),
                "reason": "provider_echoed_365_day_horizon_but_returned_incomplete_numeric_forecast",
                "expected_points": expected,
                "returned_mean_points": actual,
                "diagnostic_path": str(path.relative_to(ROOT)),
                "response_id": response.get("id"),
            }
    return excluded


def main() -> None:
    key = get_tsfm_api_key()
    if not key:
        raise RuntimeError("TSFM_API_KEY is not set; no request was sent.")
    models, smoke, credit_state = load_preflight(key)
    unavailable_models = recorded_model_exclusions()
    for model_key in unavailable_models:
        models.pop(model_key, None)
    if not models:
        raise RuntimeError("No registered model returned a complete 365-point forecast; no requests sent.")
    credit_cap = credit_state["credit_cap"]
    eligibility = pd.read_parquet(ELIGIBILITY_PATH)
    terminal = eligibility.loc[(eligibility.experiment == "terminal_year") & eligibility.eligible.astype(bool)]
    rolling = eligibility.loc[eligibility.experiment == "seasonal_rolling"]
    rolling_eligible = rolling.loc[rolling.eligible.astype(bool)]
    common = rolling_eligible.groupby("series_id").cutoff_date.nunique()
    common_ids = set(common.loc[common == 4].index)
    rolling = rolling.loc[rolling.series_id.isin(common_ids) & rolling.eligible.astype(bool)]
    cases = pd.concat([terminal, rolling], ignore_index=True).sort_values(["experiment", "cutoff_date", "series_id"])
    if len(terminal) != 45 or len(rolling) != 144:
        raise RuntimeError(f"Frozen evaluation windows differ from protocol: terminal={len(terminal)}, rolling={len(rolling)}")
    daily = pd.read_parquet(DAILY_PATH)
    series_map = {key: group.set_index("date").co2_umol_mol.sort_index()
                  for key, group in daily.groupby("series_id", sort=False)}
    CACHE.mkdir(parents=True, exist_ok=True)

    requests = []
    case_context = {}
    for row in cases.itertuples(index=False):
        cutoff = pd.Timestamp(row.cutoff_date)
        dates = pd.date_range(cutoff - pd.Timedelta(days=729), cutoff, freq="D")
        raw = series_map[row.series_id].reindex(dates)
        cleaned = prepare_context(raw.tolist(), max_gap=7, filter_iqr_outliers=True)
        if len(cleaned.values) != 730 or any(value is None for value in cleaned.values):
            raise RuntimeError(f"Ineligible causal context at execution: {row.series_id}/{cutoff.date()}")
        history = tuple(float(value) for value in cleaned.values)
        target_dates = pd.date_range(cutoff + pd.Timedelta(days=1), periods=365, freq="D")
        target = series_map[row.series_id].reindex(target_dates).to_numpy(dtype=float)
        case_key = f"{row.experiment}|{row.series_id}|{cutoff.date()}"
        case_context[case_key] = (row, dates, history, target, cleaned)
        for model_key, model in models.items():
            payload = request_payload(model["api_id"], row, history, dates)
            cache_key = digest(payload)
            requests.append((case_key, model_key, model, payload, cache_key))

    missing = [(case, model_key, model, payload, cache_key)
               for case, model_key, model, payload, cache_key in requests
               if not (CACHE / f"{cache_key}.json").exists()]
    estimated = sum(model["price"] for _, _, model, _, _ in missing)
    smoke_credit_delta = int(smoke.get("smoke_credit_delta", 0))
    projected_credits = credit_state["task_usage"] + smoke_credit_delta * len(missing)
    task_and_balance_limit = min(
        credit_cap, credit_state["credits_remaining"] + credit_state["task_usage"]
    )
    if smoke_credit_delta > 0 and projected_credits > task_and_balance_limit:
        raise RuntimeError(
            f"Projected credit use {projected_credits} exceeds task/account credit limit; no forecast sent."
        )
    cap = float(CONFIG["benchmark"]["cost_cap_usd"])
    if estimated > cap:
        raise RuntimeError(f"Outstanding estimate ${estimated:.5f} exceeds hard cap ${cap:.2f}; no forecast sent.")
    print(json.dumps({"provider": "tsfm.ai", "cases": len(cases), "models": len(models),
                      "unavailable_models": unavailable_models,
                      "total_forecasts": len(requests), "cached_forecasts": len(requests) - len(missing),
                      "outstanding_estimate_usd": round(estimated, 8), "cost_cap_usd": cap,
                      "credits_remaining_before_run": credit_state["credits_remaining"],
                      "task_credit_usage_before_run": credit_state["task_usage"],
                      "projected_task_credits": projected_credits,
                      "credit_cap": credit_cap}, indent=2))

    for index, (case_key, model_key, model, payload, cache_key) in enumerate(missing, start=1):
        try:
            response = request_json("/v1/forecast", method="POST", body=payload)
        except Exception as error:
            ERRORS.mkdir(parents=True, exist_ok=True)
            failure_path = ERRORS / f"{cache_key}.transport.json"
            failure_path.write_text(json.dumps({
                "provider": "tsfm.ai", "case_key": case_key, "model_key": model_key,
                "requested_model_id": model["api_id"], "payload_sha256": cache_key,
                "failed_attempt_count": 2 if "after bounded retry" in str(error) else 1,
                "error": str(error), "captured_utc": datetime.now(UTC).isoformat(),
                "note": "Transport failure; provider completion/billing may be unknown. No response body or credential is stored.",
            }, indent=2), encoding="utf-8")
            raise
        outputs = response.get("outputs", [])
        mean = outputs[0].get("mean", []) if outputs else []
        if response.get("model") != model["api_id"] or int(response.get("prediction_length", -1)) != 365 or len(mean) != 365:
            error_path = ROOT / "results/raw_api/errors" / f"{cache_key}.json"
            error_path.parent.mkdir(parents=True, exist_ok=True)
            error_record = {
                "provider": "tsfm.ai", "case_key": case_key, "model_key": model_key,
                "requested_model_id": model["api_id"], "expected_prediction_length": 365,
                "response_model": response.get("model"),
                "response_prediction_length": response.get("prediction_length"),
                "response_mean_length": len(mean), "response": response,
            }
            error_path.write_text(json.dumps(error_record, separators=(",", ":")), encoding="utf-8")
            raise RuntimeError(
                f"Malformed forecast response for {case_key}/{model_key}; diagnostic saved to "
                f"{error_path.relative_to(ROOT)}. No further forecast requests were sent."
            )
        record = {"provider": "tsfm.ai", "model_key": model_key, "case_key": case_key,
                  "model_id": model["api_id"], "payload_sha256": cache_key,
                  "captured_utc": datetime.now(UTC).isoformat(), "catalog_model": model["catalog"],
                  "response": response}
        (CACHE / f"{cache_key}.json").write_text(json.dumps(record, separators=(",", ":")), encoding="utf-8")
        if index % 25 == 0 or index == len(missing):
            account_now = request_json("/api/account/billing")
            used_now = int(account_now.get("credits_used", 0))
            task_used_now = max(
                0,
                used_now - credit_state["credits_at_task_start"],
                credit_state["balance_at_task_start"] - int(account_now.get("credits_remaining", -1)),
            )
            if task_used_now >= credit_cap or int(account_now.get("credits_remaining", -1)) < 1:
                raise RuntimeError("Credit cap/balance exhausted; stopped before sending further forecasts.")
        if index % 25 == 0 or index == len(missing):
            print(f"completed {index}/{len(missing)} uncached forecasts")

    prediction_rows, metric_rows = [], []
    for case_key, model_key, model, payload, cache_key in requests:
        cached = json.loads((CACHE / f"{cache_key}.json").read_text(encoding="utf-8"))
        row, dates, history, target, context_audit = case_context[case_key]
        response = cached["response"]
        output = response["outputs"][0]
        mean = np.asarray(output["mean"], dtype=float).reshape(365)
        quantiles = {float(item["level"]): np.asarray(item["values"], dtype=float).reshape(365)
                     for item in output.get("quantile_predictions", [])}
        quantile_levels = sorted(quantiles)
        target_start = pd.Timestamp(row.cutoff_date) + pd.Timedelta(days=1)
        target_dates = pd.date_range(target_start, periods=365, freq="D")
        for lead in range(365):
            values = {f"q{level:g}": float(series[lead]) for level, series in quantiles.items()}
            prediction_rows.append({
                "experiment": row.experiment, "series_id": row.series_id, "station_id": row.station_id,
                "cutoff_date": str(row.cutoff_date), "model_key": model_key,
                "model_id": model["api_id"], "lead": lead + 1,
                "target_date": target_dates[lead], "prediction_mean": mean[lead],
                "target": target[lead] if np.isfinite(target[lead]) else np.nan,
                "target_observed": bool(np.isfinite(target[lead])),
                "context_missing_fraction": context_audit.missing_fraction_before,
                "context_imputed_fraction": context_audit.imputed_fraction,
                "context_longest_gap": context_audit.longest_gap,
                "response_id": response.get("id"), **values,
            })
        for horizon in HORIZONS:
            score = forecast_metrics(target[:horizon].tolist(), mean[:horizon], history)
            metric_rows.append({
                "experiment": row.experiment, "series_id": row.series_id, "station_id": row.station_id,
                "cutoff_date": str(row.cutoff_date), "model_key": model_key,
                "model_id": model["api_id"], "horizon_days": horizon,
                "mae": score.mae, "rmse": score.rmse, "mase": score.mase,
                "smape": score.smape, "target_coverage_fraction": score.target_coverage_fraction,
                "target_missing_count": score.target_missing_count, "n_valid": score.n_valid,
                "response_id": response.get("id"), "quantile_levels_returned": ";".join(map(str, quantile_levels)),
            })

    predictions = pd.DataFrame(prediction_rows)
    metrics = pd.DataFrame(metric_rows)
    baseline_path = ROOT / "results/metrics/causal_baseline_metrics.parquet"
    baseline = pd.read_parquet(baseline_path)
    join = ["experiment", "series_id", "cutoff_date", "horizon_days"]
    baseline_models = baseline.loc[baseline.model.isin(["Seasonal Naive", "Seasonal + Drift"])]
    comparators = baseline_models.pivot(index=join, columns="model", values="mae").reset_index()
    comparators = comparators.rename(columns={
        "Seasonal Naive": "seasonal_naive_mae", "Seasonal + Drift": "seasonal_drift_mae",
    })
    # Preserve exact paired window/horizon alignment with the already-frozen baselines.
    metrics = metrics.merge(comparators, on=join, how="left", validate="many_to_one")
    metrics["skill_vs_seasonal_naive"] = 1 - metrics.mae / metrics.seasonal_naive_mae
    metrics["skill_vs_seasonal_drift"] = 1 - metrics.mae / metrics.seasonal_drift_mae
    PREDICTION_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_parquet(PREDICTION_PATH, index=False)
    predictions.to_csv(PREDICTION_PATH.with_suffix(".csv"), index=False)
    metrics.to_parquet(METRICS_PATH, index=False)
    metrics.to_csv(METRICS_PATH.with_suffix(".csv"), index=False)
    status = {
        "provider": "tsfm.ai", "started_or_completed_utc": datetime.now(UTC).isoformat(),
        "models": {key: {"api_id": item["api_id"], "price_per_call_usd": item["price"]}
                   for key, item in models.items()},
        "unavailable_models": unavailable_models,
        "cases": len(cases), "forecast_calls": len(requests), "uncached_forecast_calls": len(missing),
        "prediction_rows": len(predictions), "metric_rows": len(metrics),
        "estimated_uncached_cost_usd": estimated, "fit_failures": 0,
        "predictions": str(PREDICTION_PATH.relative_to(ROOT)),
        "metrics": str(METRICS_PATH.relative_to(ROOT)),
    }
    STATUS_PATH.write_text(json.dumps(status, indent=2), encoding="utf-8")
    COMPATIBILITY_PATH.parent.mkdir(parents=True, exist_ok=True)
    COMPATIBILITY_PATH.write_text(json.dumps({
        "provider": "tsfm.ai", "registered_horizon_days": 365,
        "evaluated_utc": datetime.now(UTC).isoformat(),
        "unavailable_models": unavailable_models,
        "policy": "Do not pad or extrapolate incomplete provider responses; keep the frozen protocol unchanged and report model-specific incompatibility.",
    }, indent=2), encoding="utf-8")
    print(json.dumps(status, indent=2))


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"TSFM.ai benchmark blocked/failed: {error}", file=sys.stderr)
        sys.exit(2)
