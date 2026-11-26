# Reproducibility guide

Extract the companion artifact archive (`co2-tsfm-artifacts-v1.0.0.zip`) into the repository root so `data/`, `results/` and `manuscript/supplementary_data/` are in place. Run the commands below in a clean working copy with Python 3.11 or later:

```sh
python -m pip install -e ".[test,analysis,baselines]"
```

The verification environment is pinned in `requirements-release.lock` (and the historical numerical-revision environment in `results/revision_20261016/requirements_snapshot.txt`).

## 1. Verify archives and tests

```sh
python scripts/verify_release.py path/to/co2-tsfm-artifacts-v1.0.0.zip
python scripts/check_final_manuscript.py
python -m pytest -q
```

Tests requiring the raw `.CO2` snapshot skip automatically if those files have not been extracted or acquired.

## 2. Offline analyses

These scripts reproduce all tables and diagnostics from the archived forecasts without calling any external API:

```sh
python scripts/analyze_interval_calibration.py
python scripts/analyze_calibration_robustness.py
python scripts/analyze_external_validation.py
python scripts/analyze_environmental_capabilities.py
python scripts/analyze_forecast_trust.py --archived-hourly-support
```

Omit `--archived-hourly-support` to recompute daily hourly-support counts directly from the `.CO2` files in `data/icos_original/`.

Key archived outputs:
- Primary scores and corrected ETS: `results/revision_20261016/`
- Hosted TSFM predictions: `results/predictions/tsfm_ai_benchmark.parquet`
- Context ablation and hybrids: `results/context_ablation/`, `results/prophet_tsfm_hybrids/`
- Interval calibration and robustness: `results/interval_calibration/`, `results/calibration_robustness/`
- 2025 external validation: `results/external_validation/`
- Supplementary CSV tables: `manuscript/supplementary_data/submission_files/`

## 3. Figures

```sh
python scripts/render_annual_mae.py
python scripts/render_interval_calibration.py
python scripts/render_calibration_robustness.py
python scripts/render_environmental_capabilities.py
python scripts/render_forecast_trust.py
python scripts/render_frozen_manuscript_figures.py
```

## 4. Reacquire original ICOS observations (optional)

With network access and Git, the scripts below re-fetch the pinned 2024 snapshot (`pacaru2/co2_icos_paper` at `e3b97bbbc5f64ae30b2a4766e9916ccf4867a609`) and the 2025 ICOS L2-2026.1 release, verifying all SHA-256 checksums:

```sh
python scripts/acquire_reference.py
python scripts/audit_reference_dataset.py
python scripts/acquire_external_validation.py
```
