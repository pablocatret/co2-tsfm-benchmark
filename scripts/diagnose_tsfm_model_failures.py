"""One-shot, non-retrying diagnostics for TiRex-2 and Timer-S1 provider failures."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from tsfm_api_auth import get_tsfm_api_key  # noqa: E402
from run_tsfm_ai_benchmark import API, request_payload  # noqa: E402
from co2_tsfm.causal import prepare_context  # noqa: E402

DAILY_PATH = ROOT / "data/derived/daily_series.parquet"
ELIGIBILITY_PATH = ROOT / "results/manifests/eligibility_manifest.parquet"
OUTPUT_DIR = ROOT / "results/raw_api/last_chance_diagnostics"
LEVELS_NATIVE = [0.1, 0.5, 0.9]


def http_once(path: str, body: dict) -> dict:
    """Send exactly one request; never retry a billable forecast automatically."""
    command = ["powershell.exe", "-NoProfile", "-File", str(ROOT / "scripts/tsfm_ai_http.ps1"),
               "-Path", path, "-Method", "POST"]
    result = subprocess.run(command, input=json.dumps(body), capture_output=True,
                            text=True, timeout=180, check=False)
    if result.returncode:
        raise RuntimeError(result.stderr.strip()[:1000] or "Unknown HTTP client error")
    return json.loads(result.stdout)


def digest(payload: dict) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def main() -> None:
    if not get_tsfm_api_key():
        raise RuntimeError("TSFM_PROVIDER_API_KEY/TSFM_API_KEY missing; no diagnostic request sent.")
    import run_tsfm_ai_benchmark as benchmark

    models, _, credit_state = benchmark.load_preflight("loaded-in-process")
    if "tirex_2" not in models or "timer_s1" not in models:
        raise RuntimeError("Current live catalog preflight does not list both diagnostic models.")
    eligibility = pd.read_parquet(ELIGIBILITY_PATH)
    row = eligibility.loc[
        (eligibility.experiment == "seasonal_rolling")
        & (eligibility.series_id == "BIR 10.0")
        & (eligibility.cutoff_date.astype(str) == "2022-11-15")
        & eligibility.eligible.astype(bool)
    ].iloc[0]
    cutoff = pd.Timestamp(row.cutoff_date)
    context_dates = pd.date_range(cutoff - pd.Timedelta(days=729), cutoff, freq="D")
    daily = pd.read_parquet(DAILY_PATH)
    raw = (daily.loc[daily.series_id == row.series_id]
           .set_index("date").co2_umol_mol.sort_index().reindex(context_dates))
    cleaned = prepare_context(raw.tolist(), max_gap=7, filter_iqr_outliers=True)
    if len(cleaned.values) != 730 or any(v is None for v in cleaned.values):
        raise RuntimeError("Diagnostic case no longer has a fully causal 730-day context.")
    history = tuple(float(v) for v in cleaned.values)

    cases = [
        ("tirex_native_quantiles_h365", "tirex_2", 365),
        ("timer_native_quantiles_h90", "timer_s1", 90),
    ]
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    results = []
    for diagnostic_name, model_key, horizon in cases:
        payload = request_payload(models[model_key]["api_id"], row, history, context_dates)
        payload["parameters"]["prediction_length"] = horizon
        payload["parameters"]["quantile_levels"] = LEVELS_NATIVE
        payload["metadata"] = {"surface": "co2_tsfm_last_chance_diagnostic", "protocol": "1.1",
                                "diagnostic": diagnostic_name}
        key = digest(payload)
        record = {
            "provider": "tsfm.ai", "diagnostic": diagnostic_name, "model_key": model_key,
            "model_id": models[model_key]["api_id"], "series_id": row.series_id,
            "cutoff_date": str(row.cutoff_date), "context_days": 730,
            "requested_horizon": horizon, "requested_quantile_levels": LEVELS_NATIVE,
            "payload_sha256": key, "captured_utc": datetime.now(UTC).isoformat(),
        }
        try:
            response = http_once("/v1/forecast", payload)
            outputs = response.get("outputs", [])
            output = outputs[0] if outputs else {}
            record.update({
                "status": "response_received", "response_id": response.get("id"),
                "response_model": response.get("model"),
                "response_horizon": response.get("prediction_length"),
                "mean_rows": len(output.get("mean", [])),
                "timestamp_rows": len(output.get("timestamps", [])),
                "quantile_rows": {str(q.get("level")): len(q.get("values", []))
                                  for q in output.get("quantile_predictions", [])},
                "usage": response.get("usage"), "latency_ms": response.get("latency_ms"),
                "response": response,
            })
        except Exception as error:
            record.update({"status": "transport_or_api_error", "error": str(error),
                           "note": "Exactly one request was sent; no automatic retry."})
        path = OUTPUT_DIR / f"{diagnostic_name}_{key}.json"
        path.write_text(json.dumps(record, separators=(",", ":")), encoding="utf-8")
        results.append({k: record.get(k) for k in [
            "diagnostic", "status", "model_id", "requested_horizon", "response_horizon",
            "mean_rows", "timestamp_rows", "response_id", "error", "payload_sha256",
        ]})

    billing_after = benchmark.request_json("/api/account/billing")
    print(json.dumps({
        "credit_balance_before": credit_state["credits_remaining"],
        "credit_balance_after": billing_after.get("credits_remaining"),
        "diagnostics": results,
        "artifacts": str(OUTPUT_DIR.relative_to(ROOT)),
    }, indent=2))


if __name__ == "__main__":
    main()
