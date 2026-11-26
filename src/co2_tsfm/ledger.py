"""SQLite request ledger with deterministic IDs and successful-response reuse."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path


def request_id(payload: dict) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Claim:
    request_id: str
    should_call: bool
    cached_response: dict | None
    status: str


class RunLedger:
    def __init__(self, path: Path | str):
        self.path = str(path)
        with self._connect() as connection:
            connection.execute("""CREATE TABLE IF NOT EXISTS forecast_requests (
                request_id TEXT PRIMARY KEY,
                payload_json TEXT NOT NULL,
                status TEXT NOT NULL CHECK(status IN ('pending','succeeded','failed')),
                response_json TEXT,
                cost_usd REAL NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )""")

    def _connect(self):
        connection = sqlite3.connect(self.path, timeout=30, isolation_level="IMMEDIATE")
        connection.row_factory = sqlite3.Row
        return connection

    def spent_usd(self) -> float:
        with self._connect() as connection:
            return float(connection.execute(
                "SELECT COALESCE(SUM(cost_usd),0) FROM forecast_requests WHERE status='succeeded'"
            ).fetchone()[0])

    def claim(self, payload: dict, *, estimated_cost_usd: float = 0.0, max_cost_usd: float = 2.0) -> Claim:
        if estimated_cost_usd < 0 or max_cost_usd < 0:
            raise ValueError("costs must be nonnegative")
        key = request_id(payload)
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as connection:
            existing = connection.execute(
                "SELECT status,response_json FROM forecast_requests WHERE request_id=?", (key,)
            ).fetchone()
            if existing is not None:
                response = json.loads(existing["response_json"]) if existing["response_json"] else None
                return Claim(key, False, response, existing["status"])
            spent = float(connection.execute(
                "SELECT COALESCE(SUM(cost_usd),0) FROM forecast_requests WHERE status='succeeded'"
            ).fetchone()[0])
            if spent + estimated_cost_usd > max_cost_usd:
                raise RuntimeError("cost cap would be exceeded")
            connection.execute(
                "INSERT INTO forecast_requests VALUES(?,?,?,?,?,?,?)",
                (key, json.dumps(payload, sort_keys=True, separators=(",", ":")), "pending", None,
                 0.0, now, now),
            )
        return Claim(key, True, None, "pending")

    def mark_success(self, key: str, response: dict, cost_usd: float = 0.0) -> None:
        if cost_usd < 0:
            raise ValueError("cost must be nonnegative")
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as connection:
            cursor = connection.execute(
                "UPDATE forecast_requests SET status='succeeded',response_json=?,cost_usd=?,updated_at=? "
                "WHERE request_id=? AND status='pending'",
                (json.dumps(response, sort_keys=True, separators=(",", ":"), allow_nan=False), cost_usd, now, key),
            )
            if cursor.rowcount != 1:
                raise KeyError(f"no pending request found for {key}")

    def mark_failed(self, key: str) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as connection:
            cursor = connection.execute(
                "UPDATE forecast_requests SET status='failed',updated_at=? WHERE request_id=? AND status='pending'",
                (now, key),
            )
            if cursor.rowcount != 1:
                raise KeyError(f"no pending request found for {key}")
