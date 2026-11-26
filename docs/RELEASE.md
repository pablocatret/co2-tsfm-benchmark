# Release packaging guide

Run the release builder to generate a clean GitHub source export, the scientific artifact archive and the Overleaf/LaTeX package under `release/`:

```sh
python scripts/build_release.py
```

Each build writes a timestamped folder containing:
- `github-source/` and `co2-tsfm-source-v1.0.0.zip` — clean source code and documentation (MIT).
- `co2-tsfm-artifacts-v1.0.0.zip` — ICOS source files, derived series, archived forecasts, evaluation tables, figures and provenance reports. Manuscript/supplement prose and PDFs are excluded.
- `co2-tsfm-overleaf-v1.0.0.zip` — compiled manuscript/supplement PDFs, LaTeX sources, figures and supplementary CSV tables.

## Publishing to GitHub and Zenodo

1. Publish `github-source/` to GitHub (`https://github.com/pablocatret/co2-tsfm-benchmark`) and tag release `v1.0.0`.
2. In Zenodo, publish two linked records:
   - **Software** (MIT, using `.zenodo.json`): from the GitHub release or `co2-tsfm-source-v1.0.0.zip`.
   - **Artifacts** (`co2-tsfm-artifacts-v1.0.0.zip`): separate dataset deposit with CC BY 4.0 attribution for ICOS data and a reference to `THIRD_PARTY_NOTICES.md`.
3. Add the GitHub URL and Zenodo DOIs to `README.md`, `CITATION.cff` and the manuscript's *Software and data availability* section before final upload.
