"""Audit the pinned Catret-Ruber cohort, source schemas, metadata, and daily coverage."""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = ROOT / "data/reference_catret_ruber/snapshot"
UPSTREAM = ROOT / "data/reference_catret_ruber/UPSTREAM_SOURCE.json"
DERIVED = ROOT / "data/derived"
COMMIT = "e3b97bbbc5f64ae30b2a4766e9916ccf4867a609"
EXPECTED_COLUMNS = [
    "Site", "SamplingHeight", "Year", "Month", "Day", "Hour", "Minute",
    "DecimalDate", "co2", "Stdev", "NbPoints", "Flag", "InstrumentId", "QualityId",
    "LTR", "CMR", "STTB", "QcBias", "QcBiasUncertainty", "co2-WithoutSpikes",
    "Stdev-WithoutSpikes", "NbPoints-WithoutSpikes",
]
EXPECTED_NRT_COLUMNS = EXPECTED_COLUMNS[:14] + [
    "InternalFlag", "AutoDescriptiveFlag", "ManualDescriptiveFlag",
]
READ_COLUMNS = EXPECTED_COLUMNS[:12]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def literal_assignment(source: str, name: str):
    module = ast.parse(source)
    for node in module.body:
        targets = node.targets if isinstance(node, ast.Assign) else [node.target] if isinstance(node, ast.AnnAssign) else []
        if any(isinstance(target, ast.Name) and target.id == name for target in targets):
            return ast.literal_eval(node.value)
    raise ValueError(f"missing literal top-level assignment: {name}")


def parse_header(path: Path) -> tuple[dict[str, str], list[str]]:
    metadata: dict[str, str] = {}
    columns: list[str] = []
    with path.open(encoding="utf-8", errors="replace") as stream:
        for line in stream:
            if not line.startswith("#"):
                break
            content = line[1:].strip()
            if content.startswith("Site;"):
                columns = content.split(";")
            elif ":" in content:
                key, value = content.split(":", 1)
                metadata[key.strip().upper()] = value.strip()
    return metadata, columns


def read_data_file(path: Path) -> tuple[pd.DataFrame, dict, list[str], dict]:
    metadata, columns = parse_header(path)
    product = "NRT" if "_NRT_" in path.name else "L2"
    expected = EXPECTED_NRT_COLUMNS if product == "NRT" else EXPECTED_COLUMNS
    if columns != expected:
        raise ValueError(f"unexpected full {product} schema in {path.name}: {columns}")
    frame = pd.read_csv(
        path, sep=";", comment="#", header=None, usecols=list(range(12)),
        names=READ_COLUMNS, dtype={"Site": "string", "Flag": "string"},
        na_filter=False, engine="c",
    )
    raw_count = len(frame)
    sentinel = frame["co2"].astype("string").str.strip().isin(
        ["-999.99", "-999.990", "-9.99", "-9.990"]
    )
    co2 = pd.to_numeric(frame["co2"], errors="coerce")
    timestamp = pd.to_datetime(
        {
            "year": pd.to_numeric(frame["Year"], errors="coerce"),
            "month": pd.to_numeric(frame["Month"], errors="coerce"),
            "day": pd.to_numeric(frame["Day"], errors="coerce"),
            "hour": pd.to_numeric(frame["Hour"], errors="coerce"),
            "minute": pd.to_numeric(frame["Minute"], errors="coerce"),
        },
        errors="coerce",
    )
    frame["timestamp"] = timestamp
    frame["co2_value"] = co2.mask(sentinel)
    frame["sentinel_missing"] = sentinel
    frame["product"] = "NRT" if "_NRT_" in path.name else "L2"
    summary = {
        "row_count": raw_count,
        "sentinel_count": int(sentinel.sum()),
        "invalid_timestamp_count": int(timestamp.isna().sum()),
        "duplicate_timestamps_within_file": int(timestamp.dropna().duplicated().sum()),
        "flag_counts": {str(k): int(v) for k, v in frame["Flag"].value_counts(dropna=False).items()},
        "first_timestamp": timestamp.min(),
        "last_timestamp": timestamp.max(),
        "raw_interval_mode_minutes": int(timestamp.sort_values().diff().dropna().dt.total_seconds().div(60).mode().iloc[0])
        if timestamp.dropna().nunique() > 1 else None,
        "value_iqr": float(co2.dropna().quantile(0.75) - co2.dropna().quantile(0.25))
        if co2.notna().any() else np.nan,
    }
    return frame, metadata, columns, summary


def longest_true_run(mask: np.ndarray) -> int:
    best = current = 0
    for value in mask:
        current = current + 1 if value else 0
        best = max(best, current)
    return best


def main() -> None:
    upstream = json.loads(UPSTREAM.read_text(encoding="utf-8"))
    if upstream["commit_sha"] != COMMIT or upstream["repository"] != "pacaru2/co2_icos_paper":
        raise RuntimeError("upstream manifest does not match the required pinned source")
    upstream_by_path = {item["path"]: item for item in upstream["retrieved_paths"]}
    integrity_errors = []
    for item in upstream["retrieved_paths"]:
        local = ROOT / item["local_path"]
        if not local.is_file() or local.stat().st_size != item["size_bytes"] or sha256_file(local) != item["local_sha256"]:
            integrity_errors.append(item["path"])
    if integrity_errors:
        raise RuntimeError(f"source manifest integrity failures: {integrity_errors}")

    train_path = SNAPSHOT / "train.py"
    allowed = literal_assignment(train_path.read_text(encoding="utf-8-sig"), "allowed_names")
    if len(allowed) != 70 or len({label.split()[0] for label in allowed}) != 28:
        raise RuntimeError("pinned train.py::allowed_names failed the 70/28 cohort assertion")
    labels = (SNAPSHOT / "data/estaciones_alturas.txt").read_text(encoding="utf-8-sig").splitlines()
    old_paths = (SNAPSHOT / "data/paths_datos_antiguos_2024.txt").read_text(encoding="utf-8-sig").splitlines()
    new_paths = (SNAPSHOT / "data/paths_datos_nuevos_2024.txt").read_text(encoding="utf-8-sig").splitlines()
    if not (len(labels) == len(old_paths) == len(new_paths)):
        raise RuntimeError("station list and source path files do not align")
    mapping = dict(zip(labels, zip(old_paths, new_paths, strict=True), strict=True))
    if any(label not in mapping for label in allowed):
        raise RuntimeError("one or more allowed_names are missing from source lists")
    paths = [f"data/{p}" for label in allowed for p in mapping[label]]
    if len(paths) != 140 or len(set(paths)) != 140:
        raise RuntimeError("cohort does not resolve to 140 unique raw files")
    if sum(p.suffix.upper() == ".CO2" for p in (SNAPSHOT / "data").glob("*.CO2")) != 140:
        raise RuntimeError("snapshot data directory does not contain exactly the 140 primary CO2 files")

    # Export full upstream source provenance as machine-readable tables.
    manifest_rows = []
    for item in upstream["retrieved_paths"]:
        local = ROOT / item["local_path"]
        manifest_rows.append({
            "source_path": item["path"], "upstream_url": item["upstream_url"],
            "upstream_commit": COMMIT, "upstream_blob_sha": item["upstream_blob_sha"],
            "local_path": item["local_path"], "local_sha256": item["local_sha256"],
            "size_bytes": item["size_bytes"], "provenance": item["provenance"],
        })
    source_manifest = pd.DataFrame(manifest_rows)
    source_manifest.to_csv(DERIVED / "source_manifest.csv", index=False)
    source_manifest.to_parquet(DERIVED / "source_manifest.parquet", index=False)

    summary = pd.read_csv(SNAPSHOT / "data/resumen_estaciones.csv")
    summary_by_label = summary.set_index("NombreCompleto").to_dict("index")
    classified = pd.read_csv(SNAPSHOT / "data/ClasificacionesEstacion.csv", sep=";", decimal=",")
    classified = classified.dropna(subset=["Abbreviation"]).copy()
    classified["Abbreviation"] = classified["Abbreviation"].astype(str).str.strip()
    classified["Level"] = pd.to_numeric(classified["Level"], errors="coerce")
    classified["Latitud"] = pd.to_numeric(classified["Latitud"], errors="coerce")
    classified_by_code = classified.set_index("Abbreviation").to_dict("index")
    names_set, summary_set, allowed_set = set(labels), set(summary["NombreCompleto"]), set(allowed)

    cohort_rows = []
    reconciliation_rows = []
    for label in allowed:
        station, height_text = label.split(maxsplit=1)
        old_file, new_file = mapping[label]
        station_meta = classified_by_code.get(station)
        if station_meta is None:
            raise RuntimeError(f"primary station {station} has no ClasificacionesEstacion row")
        summary_row = summary_by_label.get(label, {})
        cohort_rows.append({
            "station_id": station, "sampling_height": float(height_text),
            "station_height_label": label, "old_file": old_file, "new_file": new_file,
            "physical_station": station, "included_primary": True,
            "source": "train.py::allowed_names", "upstream_commit": COMMIT,
            "days_valid_from_summary": summary_row.get("DiasValidos"),
            "cluster": summary_row.get("Cluster"),
            "esa_land_cover": station_meta["ESA"], "koppen_class": station_meta["Koppen"],
            "elevation_level_m": station_meta["Level"], "latitude": station_meta["Latitud"],
        })

    union_labels = sorted(names_set | summary_set | allowed_set)
    for label in union_labels:
        station = label.split(maxsplit=1)[0]
        in_names, in_summary, in_primary = label in names_set, label in summary_set, label in allowed_set
        summary_row = summary_by_label.get(label, {})
        if in_primary:
            reason = "included_by_pinned_train_allowed_names"
        elif station not in classified_by_code:
            reason = "omitted_from_summary_by_representative_source_missing_station_classification"
        else:
            reason = "reason_not_explicitly_documented"
        reconciliation_rows.append({
            "station_height_label": label, "station_id": station,
            "present_in_estaciones_alturas": in_names,
            "present_in_resumen_estaciones": in_summary,
            "present_in_train_allowed_names": in_primary,
            "days_valid_from_summary": summary_row.get("DiasValidos"),
            "cluster": summary_row.get("Cluster"), "final_primary_inclusion": in_primary,
            "documented_exclusion_reason": reason if not in_primary else "",
        })

    cohort = pd.DataFrame(cohort_rows)
    cohort.to_csv(DERIVED / "primary_cohort.csv", index=False)
    cohort.to_parquet(DERIVED / "primary_cohort.parquet", index=False)
    reconciliation = pd.DataFrame(reconciliation_rows)
    reconciliation.to_csv(DERIVED / "cohort_reconciliation.csv", index=False)

    schema_rows = []
    series_rows = []
    daily_series_rows = []
    for row in cohort_rows:
        label = row["station_height_label"]
        old_name, new_name = mapping[label]
        frames = []
        products = {}
        source_meta = {}
        for filename in (old_name, new_name):
            path = SNAPSHOT / "data" / filename
            frame, header_meta, actual_columns, counts = read_data_file(path)
            product = "NRT" if "_NRT_" in filename else "L2"
            frames.append(frame)
            products[product] = frame
            source_meta[product] = header_meta
            manifest_item = upstream_by_path[f"data/{filename}"]
            schema_rows.append({
                "station_height_label": label, "station_id": row["station_id"],
                "sampling_height": row["sampling_height"], "file_name": filename,
                "product_type": product, "upstream_path": f"data/{filename}",
                "upstream_blob_sha": manifest_item["upstream_blob_sha"],
                "local_sha256": manifest_item["local_sha256"], "size_bytes": manifest_item["size_bytes"],
                "header_fields": json.dumps(header_meta, ensure_ascii=False),
                "header_columns": json.dumps(actual_columns, ensure_ascii=False),
                "column_count": len(actual_columns), "expected_column_count": len(EXPECTED_COLUMNS),
                "timestamp_value_columns_match": actual_columns[:9] == EXPECTED_COLUMNS[:9],
                "full_schema_matches_expected": actual_columns == (EXPECTED_NRT_COLUMNS if product == "NRT" else EXPECTED_COLUMNS),
                "measurement_unit": header_meta.get("MEASUREMENT UNIT", ""),
                "reported_station_code": header_meta.get("STATION CODE", ""),
                "reported_station_name": header_meta.get("STATION NAME", ""),
                "reported_sampling_heights": header_meta.get("SAMPLING HEIGHTS", ""),
                "covering_period": header_meta.get("COVERING PERIOD", ""),
                "row_count": counts["row_count"],
                "sentinel_missing_count": counts["sentinel_count"],
                "invalid_timestamp_count": counts["invalid_timestamp_count"],
                "duplicate_timestamps_within_file": counts["duplicate_timestamps_within_file"],
                "raw_interval_mode_minutes": counts["raw_interval_mode_minutes"],
                "flag_counts": json.dumps(counts["flag_counts"], ensure_ascii=False),
                "first_timestamp": counts["first_timestamp"], "last_timestamp": counts["last_timestamp"],
                "co2_iqr": counts["value_iqr"],
            })

        nrt, l2 = products["NRT"], products["L2"]
        old_times = set(nrt["timestamp"].dropna())
        new_times = set(l2["timestamp"].dropna())
        overlap = old_times & new_times
        raw = pd.concat([nrt, l2], ignore_index=True)
        # Causal/primary source precedence: finalized L2 over NRT for exact duplicate
        # timestamps, then last source row within a product. Legacy retains all rows.
        raw["product_rank"] = raw["product"].map({"NRT": 0, "L2": 1})
        raw["source_order"] = np.arange(len(raw))
        canonical = raw.sort_values(["timestamp", "product_rank", "source_order"], kind="stable")
        canonical = canonical.drop_duplicates("timestamp", keep="last").sort_values("timestamp")
        canonical = canonical.loc[canonical["timestamp"].notna()]
        valid = canonical.loc[canonical["co2_value"].notna()].copy()
        if valid.empty:
            raise RuntimeError(f"no observed co2 values for {label}")
        daily = valid.set_index("timestamp")["co2_value"].resample("D").mean()
        first_day = pd.Timestamp(raw_timestamp_min := raw["timestamp"].min()).normalize()
        last_day = pd.Timestamp(raw_timestamp_max := raw["timestamp"].max()).normalize()
        daily_index = pd.date_range(first_day, last_day, freq="D")
        daily = daily.reindex(daily_index)
        missing = daily.isna().to_numpy()
        values = valid["co2_value"].to_numpy(dtype=float)
        flag_bad = int(canonical["Flag"].isin(["N", "K"]).sum())
        end_day = pd.Timestamp(daily.index[-1])
        terminal_cutoff = pd.Timestamp(end_day) - pd.Timedelta("365 days")
        available_pre_cutoff = max(0, (terminal_cutoff - daily.index[0]).days)
        series_rows.append({
            "station_id": row["station_id"], "station_name": source_meta["L2"].get("STATION NAME", ""),
            "height_m": row["sampling_height"], "station_height_label": label,
            "start_date": daily.index[0].date().isoformat(), "end_date": daily.index[-1].date().isoformat(),
            "raw_first_timestamp": raw_timestamp_min, "raw_last_timestamp": raw_timestamp_max,
            "raw_hourly_rows": int(sum(len(frame) for frame in frames)),
            "canonical_unique_timestamps": len(canonical),
            "duplicate_timestamps_within_products": int(sum(schema["duplicate_timestamps_within_file"] for schema in schema_rows[-2:])),
            "old_new_overlapping_timestamps": len(overlap),
            "old_new_overlapping_days": len({pd.Timestamp(x).date() for x in overlap}),
            "calendar_days": len(daily), "observed_daily_days": int(daily.notna().sum()),
            "missing_daily_days": int(daily.isna().sum()),
            "missing_fraction": float(daily.isna().mean()),
            "longest_gap_days": longest_true_run(missing),
            "raw_co2_median": float(np.median(values)),
            "raw_co2_iqr": float(np.quantile(values, 0.75) - np.quantile(values, 0.25)),
            "suspicious_value_count_flag_N_or_K": flag_bad,
            "sentinel_missing_hourly_rows": int(sum(int(frame["sentinel_missing"].sum()) for frame in frames)),
            "available_pre_cutoff_history_days": available_pre_cutoff,
            "esa_land_cover": row["esa_land_cover"], "koppen_class": row["koppen_class"],
            "elevation_m": row["elevation_level_m"], "latitude": row["latitude"],
            "longitude": source_meta["L2"].get("LONGITUDE", ""),
            "units": source_meta["L2"].get("MEASUREMENT UNIT", ""),
            "primary_cohort": True, "old_file": old_name, "new_file": new_name,
            "upstream_commit": COMMIT,
        })
        daily_series_rows.extend({
            "series_id": label, "station_id": row["station_id"],
            "sampling_height": row["sampling_height"], "date": day,
            "co2_umol_mol": value,
        } for day, value in daily.items())

    schema = pd.DataFrame(schema_rows)
    audit = pd.DataFrame(series_rows)
    schema.to_parquet(DERIVED / "raw_file_schema_audit.parquet", index=False)
    schema.to_csv(DERIVED / "raw_file_schema_audit.csv", index=False)
    audit.to_parquet(DERIVED / "dataset_audit.parquet", index=False)
    audit.to_csv(DERIVED / "dataset_audit.csv", index=False)
    pd.DataFrame(daily_series_rows).to_parquet(DERIVED / "daily_series.parquet", index=False)
    reconciliation.to_parquet(DERIVED / "cohort_reconciliation.parquet", index=False)

    counts = {
        "estaciones_alturas_labels": len(names_set),
        "estaciones_alturas_station_codes": len({x.split()[0] for x in names_set}),
        "resumen_estaciones_labels": len(summary_set),
        "resumen_estaciones_station_codes": len({x.split()[0] for x in summary_set}),
        "train_allowed_names_labels": len(allowed_set),
        "train_allowed_names_station_codes": len({x.split()[0] for x in allowed_set}),
        "primary_series": len(audit), "physical_stations": audit.station_id.nunique(),
        "source_files": len(schema), "missing_source_files": 140 - len(schema),
        "units": sorted(schema.measurement_unit.dropna().unique().tolist()),
        "schema_signatures": [
            {"product_type": product, "column_count": int(columns), "file_count": int(count)}
            for (product, columns), count in schema.groupby(["product_type", "column_count"]).size().items()
        ],
        "total_raw_rows": int(schema.row_count.sum()),
        "total_bytes": int(sum(item["size_bytes"] for item in upstream["retrieved_paths"])),
    }
    (DERIVED / "dataset_audit_summary.json").write_text(json.dumps(counts, indent=2, default=str) + "\n", encoding="utf-8")
    write_reports(counts, schema, audit, reconciliation, classified)
    print(json.dumps(counts, indent=2, default=str))


def write_reports(counts, schema, audit, reconciliation, classified) -> None:
    reconciliation_table = reconciliation.copy()
    reconciliation_table["days_valid_from_summary"] = reconciliation_table["days_valid_from_summary"].map(
        lambda value: "" if pd.isna(value) else str(int(value))
    )
    reconciliation_table["cluster"] = reconciliation_table["cluster"].map(
        lambda value: "" if pd.isna(value) else str(int(value))
    )
    table_columns = [
        "station_height_label", "present_in_estaciones_alturas", "present_in_resumen_estaciones",
        "present_in_train_allowed_names", "days_valid_from_summary", "cluster",
        "final_primary_inclusion", "documented_exclusion_reason",
    ]
    def markdown_cell(value):
        if pd.isna(value):
            return ""
        return str(value).replace("|", "\\|").replace("\n", " ")

    markdown_table = "| " + " | ".join(table_columns) + " |\n"
    markdown_table += "| " + " | ".join("---" for _ in table_columns) + " |\n"
    markdown_table += "\n".join(
        "| " + " | ".join(markdown_cell(value) for value in row) + " |"
        for row in reconciliation_table[table_columns].itertuples(index=False, name=None)
    )
    Path(ROOT / "reports/cohort_reconciliation.md").write_text(
        "# Cohort reconciliation\n\n"
        "Counts below come from the pinned source snapshot. The 91-name source list is joined to "
        "classification metadata by station code in `representatives_selection.py`; that code logs "
        "and skips names whose station code is absent from `ClasificacionesEstacion.csv`. The "
        "pinned `train.py` explicitly sets the final 70-label whitelist. The representative script "
        "does not document a per-series rule explaining the 19 additional omissions from its 89-row summary.\n\n"
        f"- `estaciones_alturas.txt`: {counts['estaciones_alturas_labels']} labels / {counts['estaciones_alturas_station_codes']} codes\n"
        f"- `resumen_estaciones.csv`: {counts['resumen_estaciones_labels']} rows / {counts['resumen_estaciones_station_codes']} codes\n"
        f"- `train.py::allowed_names`: {counts['train_allowed_names_labels']} series / {counts['train_allowed_names_station_codes']} codes\n\n"
        "The following table reconciles every label in the union of the three inventories. "
        "For the 19 summary rows omitted by the trainer's hardcoded whitelist, source code does not state an individual exclusion reason.\n\n"
        f"{markdown_table}\n",
        encoding="utf-8",
    )
    unit_values = sorted(schema.measurement_unit.dropna().unique().tolist())
    signatures = schema.groupby(["product_type", "column_count"]).size().to_dict()
    mismatches = schema.loc[~schema.timestamp_value_columns_match, "file_name"].tolist()
    full_schema_mismatches = schema.loc[~schema.full_schema_matches_expected, "file_name"].tolist()
    lines = [
        "# Raw CO₂ schema audit", "",
        f"Pinned source: `{COMMIT}`. Audited {len(schema)} files for the exact 70-series / 28-station primary cohort.",
        "", "## Verified source format", "",
        "- Delimiter: semicolon; comment/header records begin with `#`; the final comment line names the columns.",
        "- Delimited data columns are parsed by header. All files share the first 14 columns: `Site, SamplingHeight, Year, Month, Day, Hour, Minute, DecimalDate, co2, Stdev, NbPoints, Flag, InstrumentId, QualityId`; these include the timestamp, CO₂ value, uncertainty, count, quality flag, instrument and quality ID.",
        "- L2 files then contain `LTR, CMR, STTB, QcBias, QcBiasUncertainty, co2-WithoutSpikes, Stdev-WithoutSpikes, NbPoints-WithoutSpikes` (22 columns total). NRT files instead contain `InternalFlag, AutoDescriptiveFlag, ManualDescriptiveFlag` (17 total). The pinned trainer's positional label list names NRT columns 15–17 as `LTR/CMR/STTB`; its CO₂ pipeline only consumes the first 12 columns, so this mismatch does not alter the CO₂ field but is a schema caveat.",
        "- The audited parser maps by actual column headers and uses the first 12 named fields, rather than applying the trainer's full positional label list to differing products.",
        "- Timestamp/value schema inconsistencies: none in the first nine fields." if not mismatches else f"- Positional mapping inconsistencies: {mismatches}",
        f"- Header unit values across files: {', '.join(unit_values)}. `umol.mol⁻¹` means micromoles per mole (ppm by amount fraction); this unit is read from the file header, not inferred from numeric magnitude.",
        "- Observed sentinel spellings are counted separately. Legacy code replaces `-999.99` and `-9.99`; source files use their three-decimal forms as well.",
        "- Header quality descriptions define Flag U/N before manual QC and O/K after manual QC; N and K are described as incorrect. The legacy trainer does not apply this field as a filter.",
        f"- Product/schema signatures (product, column count → files): `{signatures}`.",
        f"- Full named header schema mismatches against audited product schemas: {len(full_schema_mismatches)}.",
        f"- Total data rows across source files: {int(schema.row_count.sum()):,}.",
        "- Per-file station, sampling height, product, period, unit, flag counts, duplicate timestamps, timestamp interval, and hashes are in `data/derived/raw_file_schema_audit.parquet`/`.csv`.",
        "", "## Header provenance", "",
        "Headers identify ICOS ATC product/version, station, sampling height, parameter, coverage period, measurement unit, measurement method, UTC convention, measurement scale, station contributor, and a CC BY 4.0 data-policy notice. No product-level DOI/PID field is present in these 140 headers. Header citations include Hazan et al. (2016), DOI 10.5194/amt-9-4719-2016; L2 headers also cite Yver Kwok et al. (2015), DOI 10.5194/amt-8-3867-2015, and El Yazidi et al. (2018), DOI 10.5194/amt-11-1599-2018.",
    ]
    (ROOT / "reports/raw_co2_schema_audit.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    overall_first = audit.start_date.min()
    overall_last = audit.end_date.max()
    median = lambda column: float(audit[column].median())
    minimum = lambda column: int(audit[column].min())
    maximum = lambda column: int(audit[column].max())
    metadata_missing = int(audit[["esa_land_cover", "koppen_class", "elevation_m", "latitude"]].isna().any(axis=1).sum())
    (ROOT / "reports/project_audit.md").write_text(
        "# Project and dataset audit (pinned source)\n\n"
        f"The atmospheric CO₂ source is `{COMMIT}` of `pacaru2/co2_icos_paper`; see `data/reference_catret_ruber/UPSTREAM_SOURCE.json`. "
        f"Acquired {counts['source_files']} source files with {counts['total_bytes']:,} bytes; file SHA-256 values were verified.\n\n"
        "## Cohort and coverage\n\n"
        f"The pinned trainer's cohort contains {counts['primary_series']} station-height series from {counts['physical_stations']} station codes. "
        f"Across the series, daily coverage spans {overall_first} to {overall_last}; per-series ranges, daily counts, missingness, gaps, source overlap, and metadata are in `data/derived/dataset_audit.csv`/`.parquet`.\n\n"
        "## Raw and daily audit summary\n\n"
        f"- Hourly rows per series: median {median('raw_hourly_rows'):.0f}, range {minimum('raw_hourly_rows'):,}–{maximum('raw_hourly_rows'):,}.\n"
        f"- Calendar days per series: median {median('calendar_days'):.0f}, range {minimum('calendar_days'):,}–{maximum('calendar_days'):,}; observed daily days median {median('observed_daily_days'):.0f}.\n"
        f"- Missing calendar days per series: median {median('missing_daily_days'):.0f}, range {minimum('missing_daily_days'):,}–{maximum('missing_daily_days'):,}; missing fraction median {median('missing_fraction'):.4f}, range {audit.missing_fraction.min():.4f}–{audit.missing_fraction.max():.4f}.\n"
        f"- Longest missing daily run: median {median('longest_gap_days'):.0f} days, range {minimum('longest_gap_days')}–{maximum('longest_gap_days')} days.\n"
        f"- Duplicate hourly timestamps within products: {int(audit.duplicate_timestamps_within_products.sum())}; timestamps shared by NRT and L2: {int(audit.old_new_overlapping_timestamps.sum())} ({int(audit.old_new_overlapping_days.sum())} overlapping days).\n"
        f"- CO₂ sentinel missing hourly rows: {int(audit.sentinel_missing_hourly_rows.sum()):,}. Values are treated as missing only after confirming the source dummy codes in headers and pinned code.\n\n"
        "## Metadata\n\n"
        f"The 28 primary station codes were matched against `ClasificacionesEstacion.csv` parsed with `sep=';'` and `decimal=','`; "
        f"metadata records available: {classified.Abbreviation.isin(audit.station_id).sum()}/{counts['physical_stations']}; primary series with missing ESA/Köppen/elevation/latitude fields: {metadata_missing}. The source metadata contains ESA, Köppen, Level, and latitude; longitude comes only from source file headers where present.\n\n"
        "See `reports/cohort_reconciliation.md`, `reports/raw_co2_schema_audit.md`, and `reports/preprocessing_leakage_audit.md` for detailed lineage and processing.\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
