"""Validate the TSFM.ai credential and make one real-data, 365-day smoke forecast.

The script never reads a key from a file or prints it. Before it sends the
billable request, it validates the credential and checks live model metadata,
context capacity, and request cost against the configured cap.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import urllib.parse
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import yaml

from co2_tsfm.causal import prepare_context
from tsfm_api_auth import get_tsfm_api_key

ROOT = Path(__file__).resolve().parents[1]
CONFIG = yaml.safe_load((ROOT / "configs/tsfm_ai_execution.yaml").read_text(encoding="utf-8"))
BASE = CONFIG["api_origin"].rstrip("/")


def request_json(path: str, *, method: str = "GET", body=None):
    if method == "POST" and body is None:
        body = {}
    command = ["powershell.exe", "-NoProfile", "-File", str(ROOT / "scripts/tsfm_ai_http.ps1"),
               "-Path", path, "-Method", method]
    result = subprocess.run(command, input=json.dumps(body) if body is not None else "",
                            capture_output=True, text=True, timeout=180, check=False)
    if result.returncode:
        raise RuntimeError(f"TSFM.ai {method} {path} failed: {result.stderr.strip()[:1000]}")
    return json.loads(result.stdout)


def locate_model(model_id: str) -> dict:
    encoded = urllib.parse.quote(model_id, safe="")
    detail = request_json(f"/api/models/{encoded}")
    model = detail.get("model", detail)
    if model.get("id") != model_id:
        raise RuntimeError(f"Catalog did not return the requested exact model ID: {model_id}")
    return model


def main() -> int:
    key = get_tsfm_api_key()
    if not key:
        raise RuntimeError("TSFM_API_KEY is not set in this environment; no request was sent.")
    registry = yaml.safe_load((ROOT / CONFIG["model_registry"]).read_text(encoding="utf-8"))
    checkpoint = registry["models"]["chronos_2"]["checkpoint_id"]
    model_id = registry["models"]["chronos_2"].get("api_model_id")
    if not model_id or model_id == "pending_live_catalog_verification":
        raise RuntimeError(
            f"Set chronos_2.api_model_id to an exact TSFM.ai catalog ID after review; "
            f"the checkpoint name {checkpoint!r} is not assumed to be an API ID."
        )

    validation = request_json("/v1/validate", method="POST", body={})
    if validation.get("valid") is not True:
        raise RuntimeError("TSFM.ai credential validation did not return valid=true.")
    billing_before = request_json("/api/account/billing")
    credits_before = int(billing_before.get("credits_remaining", -1))
    if credits_before < 0:
        raise RuntimeError("TSFM.ai account billing response omitted the credit balance.")
    if credits_before < 1:
        raise RuntimeError("TSFM.ai reports no remaining API credits; smoke forecast was not sent.")

    model = locate_model(model_id)
    if not ({"forecast", "forecasting"} & set(model.get("supported_tasks", []))) and "forecast" not in model.get("capabilities", []):
        raise RuntimeError(f"Model {model_id} does not advertise forecast task support.")
    context_days = int(CONFIG["smoke_test"]["context_days"])
    horizon = int(CONFIG["smoke_test"]["horizon_days"])
    capacity = model.get("max_context_length") or model.get("context_length")
    if capacity is not None and int(capacity) < context_days:
        raise RuntimeError(f"Model context capacity {capacity} is below {context_days} days.")
    output_capacity = (model.get("max_output_tokens") or model.get("max_output_length")
                       or model.get("max_prediction_length"))
    if output_capacity is not None and int(output_capacity) < horizon:
        raise RuntimeError(f"Model output capacity {output_capacity} is below {horizon} days.")
    price = model.get("cost_per_request_usd")
    cap = float(CONFIG["smoke_test"]["maximum_estimated_cost_usd"])
    if price is None or float(price) > cap:
        raise RuntimeError(f"Model cost metadata {price!r} is missing or exceeds cap ${cap:.2f}.")

    eligible = pd.read_parquet(ROOT / "results/manifests/eligibility_manifest.parquet")
    selected = eligible.loc[
        (eligible["series_id"] == CONFIG["smoke_test"]["series_id"])
        & (eligible["experiment"] == CONFIG["smoke_test"]["experiment"])
        & eligible["eligible"].astype(bool)
    ]
    if len(selected) != 1:
        raise RuntimeError("Configured real-data smoke window is absent or not uniquely eligible.")
    row = selected.iloc[0]
    daily = pd.read_parquet(ROOT / "data/derived/daily_series.parquet")
    series = daily.loc[daily.series_id == row.series_id].set_index("date")["co2_umol_mol"]
    cutoff = pd.Timestamp(row.cutoff_date)
    dates = pd.date_range(cutoff - pd.Timedelta(days=context_days - 1), cutoff, freq="D")
    context_raw = series.reindex(dates)
    context = prepare_context(context_raw.tolist(), max_gap=7, filter_iqr_outliers=True)
    if len(context.values) != context_days or any(value is None for value in context.values):
        raise RuntimeError("Causal smoke context contains unresolved missing values.")
    start = dates[0].strftime("%Y-%m-%dT00:00:00Z")
    payload = {
        "model": model_id,
        "inputs": [{
            "start": start,
            "target": [[float(value)] for value in context.values],
            "metadata": {"item_id": f"{row.series_id}|{row.cutoff_date}|smoke"},
        }],
        "parameters": {"prediction_length": horizon, "frequency": "D"},
        "metadata": {"surface": "co2_tsfm_benchmark.smoke", "protocol": "1.1"},
    }
    response = request_json("/v1/forecast", method="POST", body=payload)
    outputs = response.get("outputs", [])
    mean = outputs[0].get("mean", []) if outputs else []
    if response.get("model") != model_id or int(response.get("prediction_length", -1)) != horizon:
        raise RuntimeError("Forecast response model ID or horizon does not match the request.")
    if len(mean) != horizon:
        raise RuntimeError(f"Forecast response returned {len(mean)} values; expected {horizon}.")
    billing_after = request_json("/api/account/billing")
    credits_after = int(billing_after.get("credits_remaining", -1))
    credits_used_before = int(billing_before.get("credits_used", 0))
    credits_used_after = int(billing_after.get("credits_used", credits_used_before))
    credit_delta = max(credits_used_after - credits_used_before, credits_before - credits_after)
    if credits_after < 0 or credits_used_after - credits_used_before > int(CONFIG["smoke_test"]["maximum_credits"]):
        raise RuntimeError("TSFM.ai credit status is unavailable or exceeded the configured task cap.")

    output_path = ROOT / CONFIG["smoke_test"]["save_raw_response_to"]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "status": "PASS",
        "captured_utc": datetime.now(UTC).isoformat(),
        "provider": "tsfm.ai",
        "model_id": model_id,
        "catalog_model": model,
        "series_id": row.series_id,
        "cutoff_date": str(row.cutoff_date),
        "context_days": context_days,
        "horizon_days": horizon,
        "context_missing_fraction_before_causal_cleaning": context.missing_fraction_before,
        "context_imputed_fraction": context.imputed_fraction,
        "credit_balance_before": credits_before,
        "credit_balance_after": credits_after,
        "credits_used_before": credits_used_before,
        "credits_used_after": credits_used_after,
        "smoke_credit_delta": credit_delta,
        "task_credit_cap": int(CONFIG["smoke_test"]["maximum_credits"]),
        "api_response": response,
        "credential_validation": {k: v for k, v in validation.items() if k != "api_key"},
    }
    output_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(json.dumps({
        "status": "PASS",
        "provider": "tsfm.ai",
        "model_id": model_id,
        "prediction_length": len(mean),
        "estimated_cost_usd": price,
        "response_id": response.get("id"),
        "raw_output": str(output_path.relative_to(ROOT)),
    }, indent=2))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as error:
        print(f"TSFM.ai smoke blocked/failed: {error}", file=sys.stderr)
        sys.exit(2)
