"""Load the TSFM.ai key from the process environment or the ignored project .env."""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KEY_NAMES = ("TSFM_API_KEY", "TSFM_PROVIDER_API_KEY")


def get_tsfm_api_key() -> str | None:
    """Return the key without logging it and export it under the API's expected name."""
    for name in KEY_NAMES:
        value = os.environ.get(name)
        if value and value.strip():
            key = value.strip().strip('"').strip("'")
            os.environ["TSFM_API_KEY"] = key
            return key

    env_file = ROOT / ".env"
    if not env_file.is_file():
        return None
    for line in env_file.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        name, value = stripped.split("=", 1)
        if name.strip() not in KEY_NAMES:
            continue
        key = value.strip().strip('"').strip("'")
        if key:
            os.environ["TSFM_API_KEY"] = key
            return key
    return None
