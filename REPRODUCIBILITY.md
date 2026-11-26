# Reproducing the article

Use the clean source package together with the scientific artifact archive.
Extract both at the same root. The artifact archive includes the original 140
hourly primary ICOS files, the 2025 product files, and the derived datasets and
forecasts. Install Python 3.11 or later and:

```sh
python -m pip install -e '.[test,analysis,baselines]'
```

`requirements-release.lock` records the verification environment. The historical
numerical-revision environment is separately archived in
`results/revision_20261016/requirements_snapshot.txt`. Re-fitting with other
versions can change optimization outcomes; archived corrected ETS predictions
support rescoring without refitting.

## Verify

```sh
python scripts/verify_release.py path/to/package.zip
python scripts/check_final_manuscript.py
python -m pytest -q
```

The verifier checks safe paths, unique entries and every SHA-256 digest. Tests
check future-extreme invariance, target-station exclusion, metrics and frozen
scientific outputs. The raw-snapshot integration test requires acquisition below
and reports a skip when those original files are unavailable.

## Offline analysis

These commands use archived forecasts and do not call a provider. They write
outputs, so use an extracted working copy to preserve shipped files unchanged.

```sh
python scripts/analyze_interval_calibration.py
python scripts/analyze_calibration_robustness.py
python scripts/analyze_external_validation.py
python scripts/analyze_environmental_capabilities.py
python scripts/analyze_forecast_trust.py --archived-hourly-support
```

The primary design is frozen in `configs/protocol_v1.1.yaml`. Historical
calibration, robustness and 2025 validation have separate JSON plans and hashes.
Do not rerun selection or preparation to redefine the released populations.

The hourly-support option verifies the archived intermediate table against its
frozen SHA-256. Omit the option to reconstruct those daily hour counts directly
from the original `.CO2` products (either from `data/icos_original/` in the
extracted artifact archive or from `data/reference_catret_ruber/snapshot/data/`
after running acquisition).

`analyze_interval_calibration.py` and `analyze_external_validation.py`
automatically use the archived `contemporaneous_predictions.parquet` and
`response_audit.csv` when private raw provider JSONs (`results/raw_api/`) are
not present.

| Evidence | Location |
| --- | --- |
| Corrected primary scores and ETS | `results/revision_20261016/` |
| Hosted primary predictions | `results/predictions/tsfm_ai_benchmark.parquet` |
| Context and combinations | `results/context_ablation/`, `results/prophet_tsfm_hybrids/` |
| Interval calibration | `results/interval_calibration/` |
| Factorial controls and donors | `results/calibration_robustness/` |
| 2025 forecasts and evaluation | `results/external_validation/` |
| Supplementary tables | `manuscript/supplementary_data/submission_files/` |

## Figures and manuscript

```sh
python scripts/render_annual_mae.py
python scripts/render_interval_calibration.py
python scripts/render_calibration_robustness.py
python scripts/render_environmental_capabilities.py
python scripts/render_forecast_trust.py
python scripts/render_frozen_manuscript_figures.py
```

Historical generators that overwrite LaTeX are excluded from the active source
export. Some plotting helpers retain historical main functions: invoke only the
commands listed here. Figure 2 uses `render_annual_mae.py`, with eight-model
integrity assertions. Figure S4 uses `build_s4()` from
`build_supplementary_material.py`, not that module's historical main function.

For LaTeX, enter `manuscript/` and run pdfLaTeX, BibTeX and two further pdfLaTeX
passes for `manuscript_ems.tex`. Run pdfLaTeX twice for the supplement. The
separate Overleaf ZIP has portable figure paths and a short Spanish README.

## Acquire original observations

```sh
python scripts/acquire_reference.py
python scripts/audit_reference_dataset.py
python scripts/acquire_external_validation.py
```

Acquisition requires network access and Git for the primary snapshot. It parses
pinned `train.py::allowed_names`, asserting 70 series, 28 stations and 140 source
files. Original filenames, headers, Git blob IDs and SHA-256 hashes are preserved.
The 2025 products are acquired separately from pinned ICOS L2-2026.1. Source
observations retain ICOS attribution and CC BY 4.0 terms. See
THIRD_PARTY_NOTICES.md and the provenance report in the artifact archive.

## Historical execution

Provider runners and smoke scripts document the original TSFM.ai execution.
They are not part of offline reproduction. The November 2026 provider docs say
its former hosted API is unavailable. Archived responses and predictions allow
scientific reanalysis without credentials, API costs or substituted local models.
