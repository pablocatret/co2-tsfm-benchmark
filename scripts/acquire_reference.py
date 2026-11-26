"""Fetch only the primary cohort's files from the pinned reference commit."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

REPOSITORY = "pacaru2/co2_icos_paper"
COMMIT = "e3b97bbbc5f64ae30b2a4766e9916ccf4867a609"
URL = f"https://github.com/{REPOSITORY}.git"
METADATA_PATHS = (
    "README.md",
    "train.py",
    "data/estaciones_alturas.txt",
    "data/paths_datos_antiguos_2024.txt",
    "data/paths_datos_nuevos_2024.txt",
    "data/ClasificacionesEstacion.csv",
    "data/resumen_estaciones.csv",
)


def git(repo: Path, *args: str, check: bool = True) -> bytes:
    completed = subprocess.run(
        ["git", "-C", str(repo), *args],
        check=check,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    return completed.stdout


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def parse_allowed_names(source: str) -> list[str]:
    tree = ast.parse(source)
    for node in tree.body:
        targets = (
            node.targets if isinstance(node, ast.Assign)
            else [node.target] if isinstance(node, ast.AnnAssign)
            else []
        )
        if targets and any(
            isinstance(target, ast.Name) and target.id == "allowed_names"
            for target in targets
        ):
            value = node.value
            if value is None:
                raise ValueError("train.py::allowed_names has no literal value")
            names = ast.literal_eval(value)
            if not isinstance(names, list) or not all(isinstance(name, str) for name in names):
                raise ValueError("train.py::allowed_names must be a literal list of strings")
            return names
    raise ValueError("train.py does not define a top-level allowed_names list")


def tree_blobs(repo: Path) -> dict[str, str]:
    raw = git(repo, "ls-tree", "-r", "-z", COMMIT)
    result: dict[str, str] = {}
    for record in raw.split(b"\0"):
        if not record:
            continue
        metadata, raw_path = record.split(b"\t", 1)
        mode, kind, object_id = metadata.decode("ascii").split()
        if kind == "blob":
            result[raw_path.decode("utf-8")] = object_id
    return result


def read_pinned(repo: Path, path: str) -> bytes:
    return git(repo, "show", f"{COMMIT}:{path}")


def acquire(repo: Path, destination: Path) -> dict:
    repo.mkdir(parents=True, exist_ok=True)
    if not (repo / ".git").exists():
        git(repo, "init")
        git(repo, "remote", "add", "origin", URL)
    try:
        resolved = git(repo, "rev-parse", f"{COMMIT}^{{commit}}").decode().strip()
    except subprocess.CalledProcessError:
        resolved = ""
    if resolved != COMMIT:
        git(repo, "fetch", "--depth=1", "--filter=blob:none", "origin", COMMIT)
        resolved = git(repo, "rev-parse", f"{COMMIT}^{{commit}}").decode().strip()
    if resolved != COMMIT:
        raise RuntimeError(f"resolved upstream commit {resolved!r}, expected {COMMIT}")

    source = read_pinned(repo, "train.py").decode("utf-8-sig")
    allowed = parse_allowed_names(source)
    codes = {name.split()[0] for name in allowed}
    if len(allowed) != 70 or len(codes) != 28:
        raise RuntimeError(f"unexpected primary cohort counts: {len(allowed)} labels / {len(codes)} codes")

    station_labels = read_pinned(repo, "data/estaciones_alturas.txt").decode("utf-8-sig").splitlines()
    old_files = read_pinned(repo, "data/paths_datos_antiguos_2024.txt").decode("utf-8-sig").splitlines()
    new_files = read_pinned(repo, "data/paths_datos_nuevos_2024.txt").decode("utf-8-sig").splitlines()
    if not (len(station_labels) == len(old_files) == len(new_files)):
        raise RuntimeError("station labels and old/new source path lists have different lengths")
    mapping = dict(zip(station_labels, zip(old_files, new_files), strict=True))
    absent_labels = [name for name in allowed if name not in mapping]
    if absent_labels:
        raise RuntimeError(f"allowed_names missing from path lists: {absent_labels}")

    cohort_files = [
        f"data/{filename}"
        for name in allowed
        for filename in mapping[name]
    ]
    if len(cohort_files) != 140 or len(set(cohort_files)) != 140:
        raise RuntimeError("primary cohort must map to exactly 140 distinct source files")
    required_paths = list(dict.fromkeys([*METADATA_PATHS, *cohort_files]))
    tree = tree_blobs(repo)
    missing = [path for path in required_paths if path not in tree]
    if missing:
        raise FileNotFoundError(f"pinned snapshot is missing required files: {missing}")

    file_records = []
    for path in required_paths:
        content = read_pinned(repo, path)
        relative = PurePosixPath(path)
        local_path = destination.joinpath(*relative.parts)
        local_path.parent.mkdir(parents=True, exist_ok=True)
        local_path.write_bytes(content)
        file_records.append({
            "path": path,
            "upstream_url": f"https://github.com/{REPOSITORY}/blob/{COMMIT}/{path}",
            "upstream_blob_sha": tree[path],
            "local_path": local_path.relative_to(Path(__file__).resolve().parents[1]).as_posix(),
            "local_sha256": sha256(content),
            "size_bytes": len(content),
            "provenance": "Retrieved from the pinned public reference repository commit.",
        })

    result = {
        "repository": REPOSITORY,
        "commit_sha": COMMIT,
        "acquired_at_utc": datetime.now(timezone.utc).isoformat(),
        "primary_cohort": {"series": len(allowed), "station_codes": len(codes), "source": "train.py::allowed_names"},
        "requested_data_files": len(cohort_files),
        "retrieved_paths": file_records,
    }
    manifest_path = destination.parent / "UPSTREAM_SOURCE.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-cache", type=Path, default=Path("data/reference_catret_ruber/_work"))
    parser.add_argument("--destination", type=Path, default=Path("data/reference_catret_ruber/snapshot"))
    args = parser.parse_args()
    result = acquire(args.repo_cache.resolve(), args.destination.resolve())
    print(json.dumps({
        "commit": result["commit_sha"],
        "primary_series": result["primary_cohort"]["series"],
        "station_codes": result["primary_cohort"]["station_codes"],
        "co2_files": result["requested_data_files"],
        "retrieved_paths": len(result["retrieved_paths"]),
        "total_bytes": sum(item["size_bytes"] for item in result["retrieved_paths"]),
    }, indent=2))


if __name__ == "__main__":
    main()
