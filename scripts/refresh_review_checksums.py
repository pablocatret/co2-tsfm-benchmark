"""Refresh mutable review deliverables; scientific freezes have separate hashes."""
from pathlib import Path
import hashlib

ROOT = Path(__file__).resolve().parents[1]
MANIFESTS = [ROOT / 'results/final_checksums.sha256',
             ROOT / 'results/revision_20261016/revision_checksums.sha256']


def digest_file(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    selected = set()
    for manifest in MANIFESTS:
        for line in manifest.read_text(encoding='utf-8').splitlines():
            if line.strip():
                _, name = line.split('  ', 1)
                path = ROOT / name
                if path.is_file():
                    selected.add(path)
    for folder, patterns in [
        ('configs', ['interval_calibration_v1.0.*','calibration_robustness_v1.0.*','external_validation_2025*']),
        ('scripts', ['*interval_calibration.py','*calibration_robustness.py','*external_validation.py','run_external_point_controls.py','check_final_manuscript.py',
                     'package_review_20261016.py', 'refresh_review_checksums.py', 'tsfm_ai_http.ps1',
                     'audit_current_manuscript.py', 'refine_manuscript_closure.py', 'render_study_design_closure.py', 'render_review_figures.py']),
        ('src/co2_tsfm', ['interval_calibration.py','calibration_robustness.py']),
        ('tests', ['test_interval_calibration.py','test_calibration_robustness.py']),
        ('results/interval_calibration', ['*.csv', '*.parquet', '*.json', '*.jsonl']),
        ('results/raw_api/interval_calibration_20261017', ['*.json']),
        ('results/calibration_robustness', ['*.csv','*.parquet','*.json']),
        ('results/external_validation', ['*.csv','*.parquet','*.json','*.jsonl']),
        ('results/raw_api/external_validation_2025', ['*.json']),
        ('data/external_validation_2025', ['UPSTREAM_SOURCE.json','metadata/*.json','raw/*.zip']),
        ('results/figures', ['figure_09_*.png','figure_10_*.png','supp_figure_S17_*.png','supp_figure_S18_*.png','supp_figure_S19_*.png','supp_figure_S20_*.png']),
        ('manuscript/supplementary_data/submission_files', ['Table_S2*.csv','Table_S3*.csv']),
        ('manuscript', ['*_20261017*.zip', '*_20261026*.zip', '*_20261027*.zip', 'author_review_latex.zip', '*.tex', '*.pdf', 'references.bib']),
        ('reports', ['interval_calibration.md', 'comparison_with_parent_article.md',
                     'revision_20261016_build.md', 'assessment_next_scientific_contribution.md',
                     'calibration_robustness_and_external_validation.md','data_provenance_and_citation.md',
                     'editorial_closure_20261017.md','manuscript_consistency_20261026.*']),
        ('results/revision_20261016', ['review_packages.json']),
    ]:
        for pattern in patterns:
            selected.update(p for p in (ROOT / folder).glob(pattern) if p.is_file())
    selected.difference_update(MANIFESTS)
    content = ''.join(f'{digest_file(p)}  '
                      f'{p.relative_to(ROOT).as_posix()}\n' for p in sorted(selected))
    for manifest in MANIFESTS:
        manifest.write_text(content, encoding='utf-8')
    for line in content.splitlines():
        digest, name = line.split('  ', 1)
        with (ROOT / name).open('rb') as stream:
            assert hashlib.file_digest(stream, 'sha256').hexdigest() == digest, name
    print(f'Updated and verified {len(selected)} file hashes in both review manifests.')


if __name__ == '__main__':
    main()
