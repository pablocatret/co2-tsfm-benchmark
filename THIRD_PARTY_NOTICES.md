# Attribution and scope of the code licence

The MIT licence applies to this project's original software and documentation.
It does not relicense ICOS observations, third-party source code, model weights,
hosted-model outputs, or journal articles.

## Atmospheric observations

ICOS ATC observations and derived observation products retain Creative Commons
Attribution 4.0 attribution. The source cohort is from the public benchmark
repository `pacaru2/co2_icos_paper`, pinned to
`e3b97bbbc5f64ae30b2a4766e9916ccf4867a609`. This is external material, not software
authored by this project. Acquisition retrieves the exact upstream files and
retains their original headers and attribution. The public scientific-artifact
package includes the 140 primary hourly `.CO2` files (under `data/icos_original/`
with provenance index `data/icos_original/MANIFEST.csv`) and the 70 archived 2025
product ZIP files, but excludes unrelated scripts and configuration from the
upstream benchmark repository.

- L2-2024.1: https://doi.org/10.18160/DJN9-WX30
- L2-2026.1: https://doi.org/10.18160/CAB2-Y7Z7
- Data licence: https://creativecommons.org/licenses/by/4.0/
- Citation guidance: https://www.icos-cp.eu/how-to-cite

Processing changes include daily aggregation and context-only filtering and gap
handling, as described in the manuscript. File-level provenance is retained in
the source manifests. The exact historical NRT product PIDs remain unresolved
where absent from the archived headers. These are not replaced by invented IDs.

## Models and archived forecasts

The benchmark used the following model releases through TSFM.ai: Amazon
`amazon/chronos-2`, Google `google/timesfm-2.5-200m-pytorch`, and THUML
`thuml/sundial-base-128m`. Their upstream model cards declare Apache License 2.0:

- Chronos-2: https://huggingface.co/amazon/chronos-2
- TimesFM 2.5: https://github.com/google-research/timesfm
- Sundial: https://huggingface.co/thuml/sundial-base-128m
- Apache License 2.0: https://www.apache.org/licenses/LICENSE-2.0

No model weights or raw TSFM.ai response bodies, request logs, or service
credentials are included in the public artifact package. The package contains
the numeric forecast values used in the analyses, their model identifiers, and
aggregate evaluation outputs. These forecast values are not relicensed under
MIT or Apache 2.0 by this project. Their permissible reuse remains subject to
the applicable model terms and the TSFM.ai service terms accepted at execution.
The model-card links document upstream model provenance and are not a legal
determination that every service-generated output is separately licensed under
Apache 2.0.

Inference used TSFM.ai's personal free plan on 2026-10-01 (primary benchmark and
context ablation) and 2026-10-17 (historical interval calibration and 2025
external validation). The TSFM.ai terms published on 2026-05-19 (confirmed still
live on 2026-10-16 via Wayback Machine snapshot `20261016233925` of
`https://tsfm.ai/terms`, alongside privacy policy snapshot `20260930192938` of
`https://tsfm.ai/privacy`) state that the Free API tier may collect and use
inputs, outputs, logs and derived data for service and business purposes, and
refer to upstream model licences for model use and, where applicable, outputs.
Those terms do not expressly grant users a general right to redistribute raw API
responses. The current TSFM.ai documentation and terms (updated 2026-10-06) state
that the former hosted API and free-tier programs are retired (`https://tsfm.ai/terms`,
`https://tsfm.ai/ai-data-use`, `https://tsfm.ai/docs/api`). Provider catalog and
response payloads did not record immutable model build/version strings, sample
trajectories, random seeds, or internal inference hyperparameters (`version`,
`created_at`, `updated_at`, `license`, `supports_temperature`, and `fit_profile`
were empty or null), and no separate account-registration contract is archived
beyond local credit-ledger records. Preserve this notice and do not redistribute
raw service responses.

## Cartography

The basemap is Natural Earth Admin-0 Countries, version 5.1.1, public domain.
Attribution and source metadata are retained under `data/reference_cartography/`.

## Manuscript

The manuscript and supplement are author review versions, not a publisher's
version of record. The MIT software licence does not assign a publication
licence to those documents.
