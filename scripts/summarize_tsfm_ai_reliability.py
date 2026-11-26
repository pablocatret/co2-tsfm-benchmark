"""Build paper-ready model inference reliability rates from raw run artifacts."""

from __future__ import annotations

import json
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "results/raw_api/cache"
ERRORS = ROOT / "results/raw_api/errors"
STATUS = ROOT / "data/derived/tsfm_ai_benchmark_status.json"
CSV = ROOT / "results/manifests/tsfm_ai_inference_reliability.csv"
JSON = ROOT / "results/manifests/tsfm_ai_inference_reliability.json"
REPORT = ROOT / "reports/tsfm_ai_inference_reliability.md"


def main() -> None:
    status = json.loads(STATUS.read_text(encoding="utf-8"))
    models = status.get("models", {})
    unavailable = status.get("unavailable_models", {})
    expected_windows = int(status.get("cases", 0))

    completed_cases: dict[str, set[str]] = defaultdict(set)
    for path in CACHE.glob("*.json"):
        record = json.loads(path.read_text(encoding="utf-8"))
        key = record.get("model_key")
        if key:
            completed_cases[key].add(record.get("case_key", path.stem))

    failed_attempts: dict[str, int] = defaultdict(int)
    failed_cases: dict[str, set[str]] = defaultdict(set)
    failure_types: dict[str, set[str]] = defaultdict(set)
    for path in ERRORS.glob("*.json"):
        diagnostic = json.loads(path.read_text(encoding="utf-8"))
        key = diagnostic.get("model_key")
        if not key:
            continue
        if path.name.endswith(".transport.json"):
            kind = "transport_502"
        else:
            kind = "response_contract"
        failed_attempts[key] += int(diagnostic.get("failed_attempt_count", 1))
        failed_cases[key].add(diagnostic.get("case_key", path.stem))
        failure_types[key].add(kind)

    all_keys = sorted(set(models) | set(unavailable) | set(completed_cases) | set(failed_attempts))
    rows = []
    for key in all_keys:
        successes = len(completed_cases[key])
        failures = failed_attempts[key]
        attempts = successes + failures
        attempted_windows = len(completed_cases[key] | failed_cases[key])
        rows.append({
            "model_key": key,
            "model_id": models.get(key, {}).get("api_id") or unavailable.get(key, {}).get("api_id"),
            "requested_windows": expected_windows,
            "windows_with_usable_forecast": successes,
            "windows_attempted": attempted_windows,
            "provider_calls_attempted": attempts,
            "usable_provider_calls": successes,
            "failed_provider_calls": failures,
            "inference_failure_rate": failures / attempts if attempts else None,
            "inference_failure_rate_percent": 100 * failures / attempts if attempts else None,
            "window_coverage_rate": successes / expected_windows if expected_windows else None,
            "window_coverage_rate_percent": 100 * successes / expected_windows if expected_windows else None,
            "failure_types": ";".join(sorted(failure_types[key])),
            "execution_status": "complete" if successes == expected_windows and failures == 0 else "partial_or_unavailable",
            "note": unavailable.get(key, {}).get("reason", ""),
        })

    frame = pd.DataFrame(rows)
    CSV.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(CSV, index=False)
    payload = {
        "provider": "tsfm.ai",
        "generated_utc": datetime.now(UTC).isoformat(),
        "definition": "Inference failure rate = failed provider forecast attempts / all provider forecast attempts, including failed transport and incomplete response-contract outputs. Retries count as separate attempts.",
        "window_coverage_definition": "Windows with usable 365-point forecast / registered windows for that model.",
        "expected_windows_per_model": expected_windows,
        "models": rows,
    }
    JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    table_rows = [
        "| Modelo | Llamadas intentadas | Fallidas | Tasa de fallo | Ventanas con salida útil / solicitadas | Cobertura | Estado |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        rate = "NA" if row["inference_failure_rate_percent"] is None else f"{row['inference_failure_rate_percent']:.1f}%"
        coverage = f"{row['windows_with_usable_forecast']}/{row['requested_windows']} ({row['window_coverage_rate_percent']:.1f}%)"
        table_rows.append(
            f"| `{row['model_id']}` | {row['provider_calls_attempted']} | {row['failed_provider_calls']} | {rate} | {coverage} | {row['window_coverage_rate_percent']:.1f}% | {row['execution_status']} |"
        )
    REPORT.write_text(
        "# TSFM.ai inference reliability\n\n"
        "Paper-ready operational reliability summary for the frozen 365-day task. "
        "Failure rate uses provider forecast attempts as denominator; each retry is a separate attempt. "
        "A transport failure is counted as a failed inference delivery even when provider-side completion or billing is unknown. "
        "Window coverage is reported separately so early model quarantine is not mistaken for a full benchmark failure rate.\n\n"
        + "\n".join(table_rows)
        + "\n\nThe registered model set and protocol are unchanged. Models with early failures were quarantined after their diagnostic window; their rates describe observed attempts, not all 189 requested windows. See the machine-readable CSV/JSON for failure types and exact denominators.\n",
        encoding="utf-8",
    )
    print(json.dumps({"rows": len(rows), "csv": str(CSV.relative_to(ROOT)),
                      "json": str(JSON.relative_to(ROOT)), "report": str(REPORT.relative_to(ROOT))}))


if __name__ == "__main__":
    main()
