# Year-ahead atmospheric CO2 forecasting and cross-station interval calibration

Research software for **Year-ahead atmospheric CO2 forecasting with time-series
foundation models: cross-station calibration of predictive uncertainty**.

The study compares Chronos-2, TimesFM 2.5 and Sundial with five statistical
references, and transfers historical interval corrections between ICOS stations
while excluding every inlet of the target station. Point forecasts are preserved.

## Study at a glance

- Source cohort: 70 inlet-height series, 28 physical stations, 140 hourly files.
- Inputs: 730 daily concentrations. Forecast horizon: 365 days.
- Primary evaluation: 45 terminal windows at 20 stations, and 144 rolling windows
  at 15 stations. Scores are aggregated by physical station.
- Additional validation: 40 series at 20 stations during 2025, from L2-2026.1.
- Calibration controls: symmetric/asymmetric tails, normalization, lead blocks,
  donor number and geographical restrictions.
- Diagnostics: seasonal fidelity, cross-inlet contrasts, forecast updates,
  interval failures, observational support and context sensitivity.

## Install

Python 3.11 or later is required. From the repository root:

```sh
python -m pip install -e '.[test,analysis,baselines]'
python -m pytest tests/test_causal.py tests/test_release_packages.py -q
```

Core tests run without hosted inference. Tests requiring the raw observations
skip until acquisition. The full scientific integration suite requires the
companion artifact archive. The verification environment is recorded in
`requirements-release.lock`.

## Reproduce without API access

Extract the companion scientific artifact archive into the repository root,
retaining its `data/`, `results/` and `manuscript/` paths. Follow
[REPRODUCIBILITY.md](REPRODUCIBILITY.md) for verification, offline rescoring,
figure rendering and source acquisition.

Archived predictions are the reproduction source for hosted experiments.
Corrected ETS results in `results/revision_20261016/` are authoritative for the
current manuscript. Historical Markdown drafts are provenance records in the
artifact archive; current LaTeX files define the article.

## Source observations

The primary snapshot is [pacaru2/co2_icos_paper at e3b97bb](https://github.com/pacaru2/co2_icos_paper/tree/e3b97bbbc5f64ae30b2a4766e9916ccf4867a609).
The acquisition script parses its cohort and verifies all 140 files. The separate
2025 evaluation uses [ICOS L2-2026.1](https://doi.org/10.18160/CAB2-Y7Z7).
Original ICOS observations and derived observation products retain CC BY 4.0
attribution. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Layout

| Directory | Purpose |
| --- | --- |
| `src/co2_tsfm/` | Causal processing, reference methods, metrics and calibration |
| `scripts/` | Acquisition, analysis, figures and release commands |
| `tests/` | Numerical, causal, protocol and archived-result checks |
| `configs/` | Frozen protocol, experiment plans and hashes |
| `docs/` | Reproduction and release guidance |
| `.github/workflows/` | Automated core tests |

Large observations, responses, predictions and scientific tables belong in the
companion archive. Its layout is compatible with these scripts.

## Historical hosted inference

Inference used TSFM.ai during the study. As checked on 26 November 2026, its
[current documentation](https://tsfm.ai/docs) states that the former hosted API
is no longer available. Request scripts and identifiers are preserved as
execution records, not a promise of new service availability. Reanalysis needs
no credentials or new inference calls. No local model is substituted.

## Citation and licence

See [CITATION.cff](CITATION.cff) and [docs/RELEASE.md](docs/RELEASE.md).
No public URL or release DOI has yet been assigned. Original code is MIT-licensed.
Data, model outputs and manuscript files retain their applicable rights as
described in THIRD_PARTY_NOTICES.md.
