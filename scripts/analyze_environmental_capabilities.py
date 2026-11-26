"""Secondary environmental diagnostics using frozen point forecasts and quantiles.

No fitting, provider calls, target interpolation, or modification of primary results.
"""
from datetime import UTC, datetime
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/environmental_capabilities'
WINDOW = ['experiment', 'station_id', 'series_id', 'cutoff_date', 'method']
KEY = WINDOW[:4] + ['lead', 'target_date']


def save(data, name):
    data.to_csv(OUT / (name + '.csv'), index=False)
    data.to_parquet(OUT / (name + '.parquet'), index=False)


def longest_run(values):
    best = current = 0
    for value in values:
        current = current + 1 if value else 0
        best = max(best, current)
    return best


def summarize(station, group, metrics):
    rows = []
    rng = np.random.default_rng(20261016)
    for key, g in station.groupby(group, sort=True):
        row = dict(zip(group, key if isinstance(key, tuple) else (key,)))
        row['n_stations'] = g.station_id.nunique()
        for metric in metrics:
            values = g[metric].dropna().to_numpy()
            row[metric] = values.mean() if len(values) else np.nan
            if len(values):
                indices = rng.integers(len(values), size=(10000, len(values)))
                lo, hi = np.quantile(values[indices].mean(axis=1), [.025, .975])
            else:
                lo = hi = np.nan
            row[metric + '_ci_lower'], row[metric + '_ci_upper'] = lo, hi
        rows.append(row)
    return pd.DataFrame(rows)


def load_predictions():
    ts = pd.read_parquet(ROOT / 'results/predictions/tsfm_ai_benchmark.parquet')
    b = pd.read_parquet(ROOT / 'results/predictions/causal_baselines.parquet')
    b = b[b.model.ne('ETS')].rename(columns={'model': 'method', 'lead_day': 'lead', 'actual': 'target'})
    e = pd.read_parquet(ROOT / 'results/revision_20261016/ets_conditioned_predictions.parquet')
    e = e.rename(columns={'lead_day': 'lead'}).assign(method='ETS')
    t = ts.rename(columns={'model_key': 'method', 'prediction_mean': 'prediction'})
    h = pd.read_parquet(ROOT / 'results/prophet_tsfm_hybrids/predictions.parquet')
    cols = KEY + ['method', 'target', 'prediction']
    for d in [b, e, t, h]:
        d['cutoff_date'] = d.cutoff_date.astype(str)
        d['target_date'] = pd.to_datetime(d.target_date)
    d = pd.concat([x[cols] for x in [b, e, t, h]], ignore_index=True)
    assert not d.duplicated(KEY + ['method']).any()
    assert len(d) == 189 * 365 * 11
    reference = t[KEY + ['target']].drop_duplicates(KEY)
    check = d.merge(reference, on=KEY, validate='many_to_one', suffixes=('', '_reference'))
    np.testing.assert_allclose(check.target, check.target_reference, equal_nan=True)
    assert t.target_observed.eq(t.target.notna()).all()
    return d, ts


def temporal_scales(d):
    blocks, windows = [], []
    for width in [1, 7, 30]:
        g = d[d.lead.le((365 // width) * width)].copy()
        g['block'] = (g.lead - 1) // width
        g['matched_prediction'] = g.prediction.where(g.target.notna())
        a = g.groupby(WINDOW + ['block'], as_index=False).agg(
            observed=('target', 'count'), target=('target', 'mean'),
            prediction=('matched_prediction', 'mean'))
        a['block_days'] = width
        a['coverage'] = a.observed / width
        a['eligible'] = a.coverage.ge(.9)
        a['absolute_error'] = (a.prediction - a.target).abs()
        blocks.append(a)
        valid = a[a.eligible]
        score = valid.groupby(WINDOW, as_index=False).agg(
            mae=('absolute_error', 'mean'), eligible_blocks=('block', 'count'))
        score['block_days'] = width
        score['possible_blocks'] = 365 // width
        windows.append(score)
    blocks = pd.concat(blocks, ignore_index=True)
    windows = pd.concat(windows, ignore_index=True)
    # Compare scales on windows that have at least one eligible block at every scale.
    common = windows.groupby(WINDOW).block_days.nunique()
    common = common[common.eq(3)].reset_index()[WINDOW]
    windows = windows.merge(common, on=WINDOW, validate='many_to_one')
    save(blocks, 'temporal_blocks')
    save(windows, 'temporal_window_scores')
    station = windows.groupby(['experiment', 'station_id', 'method', 'block_days'], as_index=False).mae.mean()
    save(station, 'temporal_station_scores')
    summary = summarize(station, ['experiment', 'method', 'block_days'], ['mae'])
    for ref, name in [('Seasonal Naive', 'seasonal_naive'), ('Prophet', 'prophet')]:
        r = summary[summary.method.eq(ref)][['experiment', 'block_days', 'mae']]
        summary = summary.merge(r.rename(columns={'mae': 'reference_mae'}), on=['experiment', 'block_days'], validate='many_to_one')
        summary['skill_vs_' + name] = 1 - summary.mae / summary.reference_mae
        summary = summary.drop(columns='reference_mae')
    save(summary, 'temporal_summary')
    complete = d[d.method.eq('chronos_2')].groupby(WINDOW[:4]).target.count()
    complete = complete[complete.eq(365)].reset_index()[WINDOW[:4]]
    sensitivity = windows.merge(complete, on=WINDOW[:4], validate='many_to_one')
    save(sensitivity, 'temporal_complete_target_window_scores')
    cs = sensitivity.groupby(['experiment', 'station_id', 'method', 'block_days'], as_index=False).mae.mean()
    save(summarize(cs, ['experiment', 'method', 'block_days'], ['mae']), 'temporal_complete_target_summary')


def complementarity(d):
    p = d[d.method.eq('Prophet')][KEY + ['prediction']].rename(columns={'prediction': 'prophet'})
    t = d[d.method.isin(['chronos_2', 'timesfm_2_5', 'sundial'])].merge(p, on=KEY, validate='many_to_one')
    rows = []
    for key, g in t.groupby(WINDOW):
        for lo, hi in [(1, 7), (8, 30), (31, 90), (91, 180), (181, 365), (1, 365)]:
            a = g[g.lead.between(lo, hi) & g.target.notna()]
            ep, et = (a.prophet - a.target).to_numpy(), (a.prediction - a.target).to_numpy()
            eh = (ep + et) / 2
            identity = (np.mean(ep**2) + np.mean(et**2) + 2*np.mean(ep*et)) / 4
            np.testing.assert_allclose(identity, np.mean(eh**2), rtol=1e-12, atol=1e-12)
            corr = np.corrcoef(ep, et)[0, 1] if len(ep) > 1 and ep.std() > 0 and et.std() > 0 else np.nan
            rows.append({**dict(zip(WINDOW, key)), 'lead_start': lo, 'lead_end': hi,
                         'n_observed': len(a), 'prophet_bias': ep.mean(), 'tsfm_bias': et.mean(),
                         'error_correlation': corr, 'opposite_sign_fraction': np.mean(ep * et < 0),
                         'error_cross_product': np.mean(ep*et), 'prophet_mse': np.mean(ep**2),
                         'tsfm_mse': np.mean(et**2), 'hybrid_mse': np.mean(eh**2),
                         'mae_gain_vs_tsfm': np.mean(abs(et)) - np.mean(abs(eh)),
                         'mae_gain_vs_prophet': np.mean(abs(ep)) - np.mean(abs(eh))})
    windows = pd.DataFrame(rows)
    save(windows, 'complementarity_window_scores')
    metrics = [x for x in rows[0] if x not in WINDOW + ['lead_start', 'lead_end', 'n_observed']]
    station = windows.groupby(['experiment', 'station_id', 'method', 'lead_start', 'lead_end'], as_index=False)[metrics].mean()
    save(station, 'complementarity_station_scores')
    save(summarize(station, ['experiment', 'method', 'lead_start', 'lead_end'], metrics), 'complementarity_summary')


def vertical_consistency(d):
    cohort = pd.read_parquet(ROOT / 'data/derived/primary_cohort.parquet')
    heights = cohort.set_index('station_height_label').sampling_height.to_dict()
    base = d[d.method.eq('chronos_2')][WINDOW[:4]].drop_duplicates()
    base['height'] = base.series_id.map(heights)
    assert base.height.notna().all()
    rows, eligibility = [], []
    for key, g in base.groupby(['experiment', 'station_id', 'cutoff_date']):
        if len(g) < 2:
            continue
        low, high = g.loc[g.height.idxmin()], g.loc[g.height.idxmax()]
        subset = d[d.experiment.eq(key[0]) & d.station_id.eq(key[1]) & d.cutoff_date.eq(key[2])]
        match = ['method', 'lead', 'target_date']
        pair = subset[subset.series_id.eq(low.series_id)].merge(
            subset[subset.series_id.eq(high.series_id)], on=match, suffixes=('_low', '_high'), validate='one_to_one')
        for method, a in pair.groupby('method'):
            observed = a.target_low.notna() & a.target_high.notna()
            eligible = observed.sum() >= np.ceil(.9 * 365)
            record = dict(zip(['experiment', 'station_id', 'cutoff_date'], key))
            record.update(method=method, low_series=low.series_id, high_series=high.series_id,
                          low_height=low.height, high_height=high.height,
                          n_joint_observed=int(observed.sum()), joint_coverage=observed.mean(), eligible=eligible)
            eligibility.append(record)
            if not eligible:
                continue
            a = a[observed]
            target = a.target_high - a.target_low
            prediction = a.prediction_high - a.prediction_low
            error = prediction - target
            rows.append({**record, 'mae': error.abs().mean(), 'bias': error.mean(),
                         'rmse': np.sqrt((error**2).mean()), 'observed_mean_difference': target.mean(),
                         'observed_absolute_difference': target.abs().mean(),
                         'predicted_absolute_difference': prediction.abs().mean(),
                         'variability_ratio': prediction.std()/target.std() if target.std() > 0 else np.nan,
                         'temporal_correlation': prediction.corr(target) if prediction.std() > 0 and target.std() > 0 else np.nan})
    save(pd.DataFrame(eligibility), 'vertical_eligibility')
    windows = pd.DataFrame(rows)
    save(windows, 'vertical_window_scores')
    metrics = ['mae', 'bias', 'rmse', 'observed_mean_difference', 'observed_absolute_difference',
               'predicted_absolute_difference', 'variability_ratio', 'temporal_correlation']
    station = windows.groupby(['experiment', 'station_id', 'method'], as_index=False)[metrics].mean()
    save(station, 'vertical_station_scores')
    save(summarize(station, ['experiment', 'method'], metrics), 'vertical_summary')
    pairs = []
    for (experiment, method), g in station.groupby(['experiment', 'method']):
        for reference in ['Prophet', 'Seasonal Naive']:
            r = station[station.experiment.eq(experiment) & station.method.eq(reference)]
            pair = g[['station_id', 'mae']].merge(r[['station_id', 'mae']], on='station_id', validate='one_to_one', suffixes=('', '_reference'))
            pair['delta_mae'] = pair.mae - pair.mae_reference
            pair['experiment'], pair['method'], pair['reference'] = experiment, method, reference
            pairs.append(pair)
    pair = pd.concat(pairs, ignore_index=True)
    save(summarize(pair, ['experiment', 'method', 'reference'], ['delta_mae']), 'vertical_paired_differences')


def interval_runs(ts):
    rows = []
    for key, g in ts[ts.model_key.isin(['chronos_2', 'sundial'])].groupby(WINDOW[:4] + ['model_key']):
        g = g.sort_values('lead')
        assert g.lead.tolist() == list(range(1, 366))
        observed = g.target.notna().to_numpy()
        below = (g.target < g['q0.05']).to_numpy() & observed
        above = (g.target > g['q0.95']).to_numpy() & observed
        outside = below | above
        valid_width = (g['q0.95'] - g['q0.05']).to_numpy()[observed]
        rows.append({**dict(zip(WINDOW, key)), 'n_observed': int(observed.sum()),
                     'coverage': 1 - outside.sum()/observed.sum(), 'width': valid_width.mean(),
                     'lower_miss_fraction': below.sum()/observed.sum(),
                     'upper_miss_fraction': above.sum()/observed.sum(),
                     'longest_miss_run': longest_run(outside),
                     'longest_lower_run': longest_run(below), 'longest_upper_run': longest_run(above),
                     'has_7day_miss_run': int(longest_run(outside) >= 7),
                     'all_observed_days_covered': int(not outside.any()),
                     'missing_target_days': int((~observed).sum())})
    windows = pd.DataFrame(rows)
    save(windows, 'interval_run_window_scores')
    metrics = [x for x in rows[0] if x not in WINDOW + ['n_observed', 'missing_target_days']]
    station = windows.groupby(['experiment', 'station_id', 'method'], as_index=False)[metrics].mean()
    save(station, 'interval_run_station_scores')
    save(summarize(station, ['experiment', 'method'], metrics), 'interval_run_summary')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    files = ['results/predictions/tsfm_ai_benchmark.parquet',
             'results/predictions/causal_baselines.parquet',
             'results/revision_20261016/ets_conditioned_predictions.parquet',
             'results/prophet_tsfm_hybrids/predictions.parquet', 'configs/protocol_v1.1.yaml']
    metadata = {'created_utc': datetime.now(UTC).isoformat(), 'status': 'secondary_after_primary_results',
                'new_provider_calls': 0, 'new_model_fitting': False, 'bootstrap_replicates': 10000,
                'seed': 20261016, 'unit': 'physical_station', 'new_p_values': False,
                'temporal_blocks': {'widths': [1, 7, 30], 'min_coverage': .9,
                                    'incomplete_final_block': 'discard', 'support': 'target-observed dates',
                                    'common_windows_across_scales': True},
                'vertical': {'pair': 'lowest and highest existing inlet per station-origin',
                             'min_joint_coverage': .9, 'sign_threshold': None},
                'runs': {'interval': .9, 'missing_days': 'break run', 'missing_day_break_is_conservative': True},
                'inputs': {p: hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in files}}
    plan = OUT/'analysis_plan.json'
    if not plan.exists():
        plan.write_text(json.dumps(metadata, indent=2)+'\n', encoding='utf-8')
    else:
        assert json.loads(plan.read_text(encoding='utf-8'))['inputs'] == metadata['inputs']
    d, ts = load_predictions()
    temporal_scales(d)
    complementarity(d)
    vertical_consistency(d)
    interval_runs(ts)
    for p, digest in metadata['inputs'].items():
        assert hashlib.sha256((ROOT/p).read_bytes()).hexdigest() == digest
    print('Completed four secondary studies; original inputs unchanged; zero provider requests.')


if __name__ == '__main__':
    main()
