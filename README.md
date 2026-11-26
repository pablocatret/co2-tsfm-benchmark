# Year-ahead atmospheric CO2 forecasting and cross-station interval calibration

Code and reproducibility materials for *Year-ahead atmospheric CO2 forecasting with time-series foundation models: cross-station calibration of predictive uncertainty*. The study compares Chronos-2, TimesFM 2.5 and Sundial against five statistical baselines across 70 ICOS inlet-height series at 28 European stations (plus a 2025 evaluation on 40 series at 20 stations) and evaluates cross-station interval calibration excluding all inlets of the target station.

## Quick start and verification

Install Python 3.11 or later, then install the package and run the core offline checks:

```sh
python -m pip install -e ".[test,analysis,baselines]"
python -m pytest tests/test_causal.py tests/test_release_packages.py -q
```

If you downloaded the companion artifact archive (`co2-tsfm-artifacts-v1.0.0.zip`), extract it into the repository root so `data/`, `results/` and `manuscript/supplementary_data/` sit alongside `src/`. You can verify the archives before extraction with:

```sh
python scripts/verify_release.py path/to/co2-tsfm-source-v1.0.0.zip
python scripts/verify_release.py path/to/co2-tsfm-artifacts-v1.0.0.zip
```

## Reproduce offline analyses and figures

All published analyses and figures run offline from the archived predictions and observation tables in the companion artifact archive (no TSFM.ai API access required; the former hosted API is no longer available). See [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for the exact analysis, figure-rendering and source-acquisition commands.

## Repository layout

- `src/co2_tsfm/` — causal processing, baselines, metrics and cross-station calibration.
- `scripts/` — source acquisition, offline analyses, figure rendering and release packaging.
- `configs/` — frozen protocol (`protocol_v1.1.yaml`), experiment plans and hashes.
- `tests/` — causal-boundary, numerical and release-integrity tests.
- `docs/` — release and packaging notes ([docs/RELEASE.md](docs/RELEASE.md)).

## Citation and licence

Use [CITATION.cff](CITATION.cff) to cite the software (`https://github.com/pablocatret/co2-tsfm-benchmark`, release `v1.0.0`; Zenodo DOI: `10.5281/zenodo.24560029`). Original code and documentation in this repository are licensed under the [MIT License](LICENSE). ICOS observations, upstream model outputs and third-party materials retain their own terms as summarized in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
