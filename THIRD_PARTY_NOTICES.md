# Third-party notices and data attribution

The [MIT License](LICENSE) covers only the original source code and documentation in this repository. External datasets, model outputs and third-party assets retain their respective licences.

## ICOS atmospheric observations

Atmospheric CO2 observations are derived from ICOS Atmosphere Thematic Centre products and are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) ([ICOS citation guidance](https://www.icos-cp.eu/how-to-cite)).

- Primary 2015–2024 cohort: acquired from the pinned snapshot [`pacaru2/co2_icos_paper`](https://github.com/pacaru2/co2_icos_paper/tree/e3b97bbbc5f64ae30b2a4766e9916ccf4867a609), combining ICOS release **L2-2024.1** ([DOI: 10.18160/DJN9-WX30](https://doi.org/10.18160/DJN9-WX30)) and archived NRT files (per-file provenance and hashes in `data/icos_original/MANIFEST.csv`).
- 2025 external validation: ICOS release **L2-2026.1** ([DOI: 10.18160/CAB2-Y7Z7](https://doi.org/10.18160/CAB2-Y7Z7)).

## Foundation models and archived forecasts

Forecasts were generated via TSFM.ai (personal free tier, October 2026; the former hosted API is no longer active) using:
- **Chronos-2** (`amazon/chronos-2`, Apache 2.0): https://huggingface.co/amazon/chronos-2
- **TimesFM 2.5** (`google/timesfm-2.5-200m-pytorch`, Apache 2.0): https://github.com/google-research/timesfm
- **Sundial** (`thuml/sundial-base-128m`, Apache 2.0): https://huggingface.co/thuml/sundial-base-128m

No model weights, credentials or raw API logs are distributed. The artifact archive stores only the numeric forecast values used in the paper; reuse remains subject to the upstream model licences and TSFM.ai terms.

## Cartography

Map coastlines and country boundaries use Natural Earth Admin-0 Countries v5.1.1 (public domain; metadata in `data/reference_cartography/`).
