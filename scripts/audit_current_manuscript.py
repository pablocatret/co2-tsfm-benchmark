"""Read-only consistency audit of manuscript claims and frozen result exports."""
from pathlib import Path
import hashlib
import json
import re

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main():
    tex = (ROOT/'manuscript/manuscript_ems.tex').read_text(encoding='utf-8')
    supp = (ROOT/'manuscript/supplementary_ems.tex').read_text(encoding='utf-8')
    checks = []
    primary = pd.read_csv(ROOT/'results/revision_20261016/corrected_primary_summary.csv')
    for row in primary.itertuples():
        assert f'{row.mean_station_mae:.3f}' in tex + supp
    checks.append('64 primary all-horizon MAE values present across manuscript and supplement')
    for row in primary[primary.horizon_days.eq(365)].itertuples():
        values = (f'& {row.mean_station_mae:.3f} ({row.mae_ci95_lower:.3f}--{row.mae_ci95_upper:.3f}) '
                  f'& {row.mean_station_rmse:.3f} & {row.mean_station_mase:.3f} '
                  f'& {row.skill_vs_seasonal_naive:.3f} & {row.mean_station_smape_percent:.3f}')
        assert values in tex, values
    checks.append('16 complete annual primary table rows match corrected summaries')
    old = pd.read_csv(ROOT/'results/interval_calibration/summary.csv')
    old = old[old.scope.eq('transfer_population') & old.block.eq('year')].copy()
    simple = pd.read_csv(ROOT/'results/calibration_robustness/summary.csv')
    simple = simple[simple.family.eq('ablation') & simple.variant.eq('n0_b0_a1') & simple.block.eq('year')].copy()
    simple['mode'] = 'pooled_asymmetric'
    for frame in [pd.concat([old, simple]), pd.read_csv(ROOT/'results/external_validation/all_interval_summary.csv')]:
        for model, name in [('chronos_2', 'Chronos-2'), ('sundial', 'Sundial')]:
            for mode, display in [('raw', 'Original'), ('pooled_asymmetric', 'Pooled asymmetric'), ('transfer', 'Full calibration')]:
                r = frame[frame.model_key.eq(model) & frame['mode'].eq(mode) & frame.block.eq('year')].iloc[0]
                values = f'{name} & {display} & {r.coverage:.3f} & {r.width:.3f} & {r.interval_score:.3f} & {r.longest_miss_run:.2f}'
                assert values in tex, values
    checks.append('12 complete main calibration/external table rows match canonical scores')
    sun = old[old.model_key.eq('sundial')].set_index('mode')
    retained = 100*(sun.loc['raw','interval_score']-simple[simple.model_key.eq('sundial')].interval_score.iloc[0])/(sun.loc['raw','interval_score']-sun.loc['transfer','interval_score'])
    assert f'{retained:.1f}' == '97.5'
    checks.append('97.5% retained score reduction verified from unrounded scores')

    source_index = {}
    sources = []
    for base in ['results', 'data/derived', 'manuscript/supplementary_data']:
        for path in (ROOT/base).rglob('*.csv'):
            if 'archive' in path.parts or 'submission_files' in path.parts:
                continue
            source_index.setdefault(hashlib.sha256(path.read_bytes()).hexdigest(), []).append(path)
            sources.append(path)
    matched = {}
    unmatched = []
    for path in (ROOT/'manuscript/supplementary_data/submission_files').glob('*.csv'):
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest in source_index:
            matched[path.name] = {'method':'identical bytes', 'source':source_index[digest][0].relative_to(ROOT).as_posix()}
            continue
        target = pd.read_csv(path).rename(columns={'mean_station_smape_proportion':'mean_station_smape'})
        match = None
        for source in sources:
            # Read only the header until a compatible schema is found.
            try:
                header = pd.read_csv(source, nrows=0)
            except pd.errors.EmptyDataError:
                continue
            if not set(target.columns).issubset(header.columns):
                continue
            candidate = pd.read_csv(source)
            if len(candidate) != len(target):
                continue
            try:
                pd.testing.assert_frame_equal(target.reset_index(drop=True), candidate[target.columns].reset_index(drop=True), check_dtype=False, rtol=1e-10, atol=1e-12)
            except AssertionError:
                continue
            match = source
            break
        if match:
            matched[path.name] = {'method':'same tabular values (format/column-name differences)', 'source':match.relative_to(ROOT).as_posix()}
        elif path.name == 'Table_S11.csv':
            source = ROOT/'results/metrics/environmental_skill/classification_descriptive_summary.csv'
            original = pd.read_csv(source)
            # Display labels were translated, with original labels preserved.
            assert target.category_source.tolist() == original.category.tolist()
            columns = [c for c in original.columns if c != 'category']
            pd.testing.assert_frame_equal(target[columns], original[columns], check_dtype=False, rtol=1e-10, atol=1e-12)
            matched[path.name] = {'method':'original categories preserved; numeric values identical', 'source':source.relative_to(ROOT).as_posix()}
        elif path.name == 'Table_S15b.csv':
            keys = ['experiment', 'series_id', 'station_id', 'cutoff_date']
            expected = pd.read_csv(ROOT/'results/revision_20261016/ets_optimizer_diagnostics.csv')
            original = pd.read_csv(ROOT/'results/metrics/causal_baseline_metrics.csv')
            original = original[original.model.eq('ETS') & original.horizon_days.eq(365)]
            revised = pd.read_csv(ROOT/'results/revision_20261016/ets_conditioned_metrics.csv')
            revised = revised[revised.horizon_days.eq(365)]
            expected = expected.merge(original[keys+['mae']].rename(columns={'mae':'original_mae_365'}), on=keys, validate='one_to_one')
            expected = expected.merge(revised[keys+['mae']].rename(columns={'mae':'converged_mae_365'}), on=keys, validate='one_to_one')
            expected['mae_change_365'] = expected.converged_mae_365-expected.original_mae_365
            pd.testing.assert_frame_equal(target.sort_values(keys).reset_index(drop=True), expected[target.columns].sort_values(keys).reset_index(drop=True), check_dtype=False, rtol=1e-10, atol=1e-12)
            matched[path.name] = {'method':'reconstructed diagnostic/initial-score/revised-score join', 'source':'results/revision_20261016/ets_optimizer_diagnostics.csv + original/revised window metrics'}
        else:
            unmatched.append(path.name)
    assert not unmatched, unmatched
    checks.append(f'{len(matched)} electronic supplementary files reconciled with archived source values')

    for name in ['protocol_v1.1', 'interval_calibration_v1.0', 'calibration_robustness_v1.0', 'external_validation_2025_v1.0']:
        manifest = (ROOT/'configs'/f'{name}.sha256').read_text(encoding='utf-8').split()
        path = ROOT/manifest[-1] if len(manifest)>1 else ROOT/'configs'/(name+('.yaml' if name.startswith('protocol') else '.json'))
        assert hashlib.sha256(path.read_bytes()).hexdigest() == manifest[0]
    checks.append('Four frozen design hashes unchanged')
    assert 'did not rearrange or calibrate provider output' not in tex
    assert 'most of the gain appears when asymmetry' not in tex
    assert 'reported separately in Figure 8 and Table S23' not in supp
    assert 'reported separately in main-text Figure 10 and Table S23' in supp
    checks.append('Obsolete calibration-scope wording and supplementary figure link removed')
    result = {'checks':checks, 'supplementary_exports':matched, 'pooled_gain_retained_percent':retained,
              'provider_requests':0, 'scientific_results_modified':False}
    output = ROOT/'reports/manuscript_consistency_20261026.json'
    output.write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
    print('\n'.join('PASS '+c for c in checks))


if __name__ == '__main__':
    main()
