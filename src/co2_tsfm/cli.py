"""Minimal command-line audit entry point."""

from __future__ import annotations

import argparse
import csv
import hashlib
from pathlib import Path


def _verify_manifest(root: Path, manifest_path: Path, path_column: str, issues: list[str]) -> None:
    with manifest_path.open(encoding="utf-8", newline="") as stream:
        records = list(csv.DictReader(stream))
    if not records:
        issues.append(f"{manifest_path.relative_to(root).as_posix()} has a header but no mapped source records")
    for row in records:
        relative = row.get(path_column, "")
        expected = row.get("local_sha256", "")
        path = (root / relative).resolve()
        if not relative or not expected or not path.is_relative_to(root.resolve()):
            issues.append("manifest has an invalid path or missing checksum")
        elif not path.is_file():
            issues.append(f"source file is absent: {relative}")
        elif hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            issues.append(f"source checksum mismatch: {relative}")


def audit(root: Path) -> int:
    manifest_path = root / "data" / "derived" / "source_manifest.csv"
    icos_manifest = root / "data" / "icos_original" / "MANIFEST.csv"
    snapshot_dir = root / "data" / "reference_catret_ruber" / "snapshot"
    issues: list[str] = []
    if icos_manifest.is_file() and not snapshot_dir.is_dir():
        _verify_manifest(root, icos_manifest, "archive_path", issues)
    elif not manifest_path.is_file():
        issues.append("data/derived/source_manifest.csv is absent")
    else:
        _verify_manifest(root, manifest_path, "local_path", issues)
    if issues:
        print("BLOCKER: atmospheric CO2 source data are not mapped:")
        for issue in issues:
            print(f"  - {issue}")
        print("No dataset eligibility or benchmark execution was attempted.")
        return 2
    print("PASS: all source-manifest paths and SHA-256 checksums verified.")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(prog="co2-tsfm")
    parser.add_argument("command", choices=["audit"])
    parser.parse_args()
    raise SystemExit(audit(Path.cwd()))


if __name__ == "__main__":
    main()
