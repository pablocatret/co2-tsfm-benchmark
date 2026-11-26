# GitHub and Zenodo publication

The local release builder creates a clean source export, a scientific artifact
archive and the current Overleaf project without rewriting the working history.
It excludes credentials, temporary files, compiled caches and old review ZIPs.

## Build locally

```sh
python scripts/build_release.py
```

The default destination is `release/`. Each build uses a new timestamped folder.
The source export is ready to initialise as the public GitHub repository. The
scientific artifact ZIP contains observations, archived predictions, analysis
tables and evidence required for offline reproduction. The Overleaf ZIP contains
the current manuscript, supplement, figures and tables.

The builder verifies checksums and scans selected text files for credential
fields and private-key material. It never reads `.env` or Git credential stores.
Review the manifests before publishing.

## Publish

1. Create the new article's GitHub repository and upload the source export,
   retaining MIT and THIRD_PARTY_NOTICES.md. Do not overwrite the previous
   article's repository or its pinned scientific snapshot.
2. Make a tagged version, `v1.0.0`, only after the authors approve the release.
3. Create the GitHub-integrated Zenodo **software** record for the source
   repository. Metadata in `.zenodo.json` applies MIT only to this source release.
   Do not attach the mixed scientific-artifact ZIP to that software record.
4. If archiving the scientific-artifact ZIP, make a separate Zenodo deposit and
   use Zenodo's multiple-licence controls to identify the applicable licence for
   each component. ICOS material is CC BY 4.0. Do not assign a blanket MIT or
   CC BY licence to model outputs or manuscript files. Confirm their applicable
   reuse terms first; if those terms cannot be established, omit those files
   from public distribution. Retain `THIRD_PARTY_NOTICES.md` in each deposit.
   The release builder excludes raw TSFM.ai response bodies and logs while
   retaining canonical numeric predictions and evaluation products.
5. Reserve the DOI in the Zenodo upload form before publication if it is needed
   in the files. A reserved DOI becomes registered when the record is published.
6. Add the actual source-repository URL and software DOI to CITATION.cff and the
   README. Add the software DOI and, if created, the separate artifact DOI to
   the manuscript's availability statement. Rebuild and upload final files,
   then publish the records. Cite the version-specific DOI for reproducibility.

No DOI or public URL is assigned by the local packaging command. GitHub CLI
authentication and a Zenodo account are required for remote publication.

Official instructions: https://help.zenodo.org/docs/deposit/create-new-upload/

### Component licence breakdown for the scientific-artifact archive

`.zenodo.json` applies **only** to the GitHub-integrated software deposit (MIT). For the separate scientific-artifact deposit (`co2-tsfm-artifacts-v1.0.0.zip`), declare component-appropriate licences in Zenodo's upload form:

| Archive path | Content | Applicable licence / status |
|---|---|---|
| `README.md`, `REPRODUCIBILITY.md`, `LICENSE` | Project documentation | MIT |
| `data/icos_original/`, `data/external_validation_2025/`, `data/derived/` | ICOS `.CO2`/`.zip` observations, headers and derived observation tables | CC BY 4.0 (ICOS ATC / Carbon Portal attribution) |
| `data/reference_cartography/` | Natural Earth Admin-0 Countries v5.1.1 | Public Domain |
| `results/metrics/`, `results/statistics/`, `results/tables/`, `results/figure_data/`, `results/revision_20261016/`, `results/environmental_capabilities/`, `results/forecast_trust/`, `results/calibration_robustness/`, `results/figures/`, `reports/` | Author-generated evaluation tables, figures and provenance reports | Project/author outputs (retain ICOS CC BY 4.0 attribution where derived from observations) |
| `results/predictions/`, `results/context_ablation/`, `results/prophet_tsfm_hybrids/`, `results/interval_calibration/`, `results/external_validation/` | Numeric TSFM predictions and interval calibration outputs | Upstream model cards declare Apache 2.0; TSFM.ai May 2026 Terms incorporate Model Licenses "to the extent applicable". Confirm redistribution scope or omit before final Zenodo upload |
| `manuscript/supplementary_data/` | Machine-readable supplementary CSV tables (the manuscript/supplement prose and PDFs are excluded from the Zenodo artifact archive and packaged separately in `co2-tsfm-overleaf-v1.0.0.zip`) | Project/author outputs (retain ICOS CC BY 4.0 attribution where derived from observations) |

## Frozen artifacts

Do not rerun origin selection or preparation scripts against the release merely
to make a new publication date. Protocol and experiment hashes remain unchanged.
Original software versions from the numerical revision are archived in
`results/revision_20261016/requirements_snapshot.txt`; `requirements-release.lock`
records the environment used to verify the public packages and does not replace
that historical record.
