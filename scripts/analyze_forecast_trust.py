"""Secondary update, uncertainty-resolution and hourly-support diagnostics.

Uses frozen forecasts and the same pinned hourly products; never calls a provider.
"""
from datetime import UTC, datetime
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from analyze_environmental_capabilities import load_predictions, summarize
from audit_reference_dataset import read_data_file, sha256_file

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'results/forecast_trust'
WINDOW = ['experiment', 'station_id', 'series_id', 'cutoff_date', 'method']


def save(d, name):
    d.to_csv(OUT/(name+'.csv'), index=False)
    d.to_parquet(OUT/(name+'.parquet'), index=False)


def update_analysis(d):
    rolling = d[d.experiment.eq('seasonal_rolling')].copy()
    origins = sorted(rolling.cutoff_date.unique())
    extent = rolling.groupby('cutoff_date').target_date.agg(['min', 'max'])
    start, end = extent['min'].max(), extent['max'].min()
    records, scores, eligibility = [], [], []
    for mode in ['common_four_origins', 'adjacent_overlap']:
        for old, new in zip(origins[:-1], origins[1:]):
            a = rolling[rolling.cutoff_date.eq(old)]
            b = rolling[rolling.cutoff_date.eq(new)]
            keys = ['station_id', 'series_id', 'method', 'target_date']
            pair = a.merge(b, on=keys, suffixes=('_old', '_new'), validate='one_to_one')
            if mode == 'common_four_origins':
                pair = pair[pair.target_date.between(start, end)]
            np.testing.assert_allclose(pair.target_old, pair.target_new, equal_nan=True)
            n_days = (end-start).days+1 if mode == 'common_four_origins' else len(pair.target_date.unique())
            for key, g in pair.groupby(['station_id', 'series_id', 'method']):
                valid = g.target_old.notna()
                eligible = valid.sum() >= np.ceil(.9*n_days)
                row = dict(zip(['station_id', 'series_id', 'method'], key))
                row.update(mode=mode, old_origin=old, new_origin=new, n_calendar=n_days,
                           n_observed=int(valid.sum()), eligible=bool(eligible))
                eligibility.append(row)
                if not eligible:
                    continue
                g = g[valid]
                eo, en = g.prediction_old-g.target_old, g.prediction_new-g.target_new
                revision = g.prediction_new-g.prediction_old
                records.append({**row, 'mae_old': eo.abs().mean(), 'mae_new': en.abs().mean(),
                                'mae_gain': eo.abs().mean()-en.abs().mean(),
                                'mean_absolute_revision': revision.abs().mean(),
                                'improved_day_fraction': (en.abs()<eo.abs()).mean(),
                                'old_bias': eo.mean(), 'new_bias': en.mean()})
    eligibility = pd.DataFrame(eligibility)
    save(eligibility, 'revision_eligibility')
    windows = pd.DataFrame(records)
    save(windows, 'revision_window_scores')
    metrics = ['mae_old', 'mae_new', 'mae_gain', 'mean_absolute_revision',
               'improved_day_fraction', 'old_bias', 'new_bias']
    station = windows.groupby(['mode', 'station_id', 'method', 'old_origin', 'new_origin'], as_index=False)[metrics].mean()
    save(station, 'revision_station_scores')
    save(summarize(station, ['mode', 'method', 'old_origin', 'new_origin'], metrics), 'revision_summary')
    # The four absolute scores use exactly the same eligible series and dates.
    common = eligibility[eligibility['mode'].eq('common_four_origins') & eligibility.eligible]
    allowed = common[['station_id', 'series_id', 'method']].drop_duplicates()
    a = rolling[rolling.target_date.between(start, end)].merge(allowed, on=['station_id','series_id','method'], validate='many_to_one')
    a = a[a.target.notna()].assign(absolute_error=lambda x: abs(x.prediction-x.target))
    w = a.groupby(WINDOW, as_index=False).absolute_error.mean().rename(columns={'absolute_error':'mae'})
    s = w.groupby(['station_id','method','cutoff_date'], as_index=False).mae.mean()
    save(s, 'common_date_origin_station_scores')
    save(summarize(s, ['method','cutoff_date'], ['mae']), 'common_date_origin_summary')
    return {'common_start':str(start.date()), 'common_end':str(end.date()), 'common_calendar_days':(end-start).days+1}


def partial_rank_correlation(width, error, lead):
    if len(width) < 8 or np.unique(width).size < 4:
        return np.nan
    x = pd.Series(width).rank().to_numpy()
    y = pd.Series(error).rank().to_numpy()
    z = pd.Series(lead).rank().to_numpy()
    design = np.column_stack([np.ones(len(z)), z])
    rx = x-design@np.linalg.lstsq(design,x,rcond=None)[0]
    ry = y-design@np.linalg.lstsq(design,y,rcond=None)[0]
    if rx.std() < 1e-8 or ry.std() < 1e-8:
        return np.nan
    return np.corrcoef(rx,ry)[0,1]


def uncertainty_resolution(ts):
    rows, bins = [], []
    models = ts[ts.model_key.isin(['chronos_2','sundial'])].copy()
    for key, g in models.groupby(WINDOW[:4]+['model_key']):
        for lo, hi in [(1,30),(31,90),(91,180),(181,365)]:
            a = g[g.lead.between(lo,hi)].copy()
            a['width'] = a['q0.95']-a['q0.05']
            assert a.width.ge(0).all()
            # Boundaries use all issued widths, without looking at observations.
            edges = np.quantile(a.width,[0,.25,.5,.75,1])
            unique = len(np.unique(edges)) == 5
            observed = a.target.notna()
            v = a[observed].copy()
            error = abs(v.prediction_mean-v.target)
            partial = partial_rank_correlation(v.width,error,v.lead)
            row = {**dict(zip(WINDOW,key)), 'lead_start':lo,'lead_end':hi,
                   'n_observed':len(v),'distinct_width_quartiles':unique,
                   'partial_rank_correlation':partial}
            if unique:
                a['width_quartile'] = pd.cut(a.width, bins=edges, include_lowest=True, labels=[1,2,3,4]).astype(int)
                a['error'] = abs(a.prediction_mean-a.target)
                b = a[a.target.notna()].groupby('width_quartile').agg(mae=('error','mean'),n_observed=('error','count'),width=('width','mean'))
                for q,r in b.iterrows():
                    bins.append({**row,'width_quartile':int(q),'mae':r.mae,'width':r.width,'bin_observed':int(r.n_observed)})
                row['high_minus_low_mae'] = b.loc[4,'mae']-b.loc[1,'mae'] if 1 in b.index and 4 in b.index else np.nan
            else:
                row['high_minus_low_mae'] = np.nan
            rows.append(row)
    windows = pd.DataFrame(rows)
    save(windows,'uncertainty_resolution_windows')
    save(pd.DataFrame(bins),'uncertainty_width_bins')
    metrics = ['partial_rank_correlation','high_minus_low_mae']
    station = windows.groupby(['experiment','station_id','method'],as_index=False)[metrics].mean()
    save(station,'uncertainty_resolution_station_scores')
    save(summarize(station,['experiment','method'],metrics),'uncertainty_resolution_summary')
    b = pd.DataFrame(bins).groupby(['experiment','station_id','method','lead_start','lead_end','width_quartile'],as_index=False)[['mae','width']].mean()
    save(summarize(b,['experiment','method','lead_start','lead_end','width_quartile'],['mae','width']),'uncertainty_width_bin_summary')


def reconstruct_hourly_support(d):
    cohort = pd.read_parquet(ROOT/'data/derived/primary_cohort.parquet')
    used = set(d.series_id.unique())
    metadata = json.loads((ROOT/'data/reference_catret_ruber/UPSTREAM_SOURCE.json').read_text(encoding='utf-8'))
    manifest = {Path(r['path']).name:r for r in metadata['retrieved_paths']}
    rows = []
    for c in cohort.itertuples():
        if c.station_height_label not in used:
            continue
        frames = []
        for filename in [c.old_file,c.new_file]:
            path = ROOT/'data/reference_catret_ruber/snapshot/data'/filename
            if not path.is_file():
                path = ROOT/'data/icos_original'/filename
            assert sha256_file(path) == manifest[filename]['local_sha256']
            frame,_,_,_ = read_data_file(path)
            frame['rank'] = frame['product'].map({'NRT':0,'L2':1})
            frames.append(frame[['timestamp','co2_value','rank']])
        raw = pd.concat(frames,ignore_index=True)
        raw['order'] = np.arange(len(raw))
        raw = raw.sort_values(['timestamp','rank','order'],kind='stable').drop_duplicates('timestamp',keep='last')
        valid = raw[raw.timestamp.notna() & raw.co2_value.notna()].copy()
        assert valid.timestamp.dt.minute.eq(0).all(), 'Distinct-hour counts require hourly timestamps.'
        valid['date'] = valid.timestamp.dt.normalize()
        valid['hour'] = valid.timestamp.dt.hour
        valid['quarter_day'] = valid.hour//6
        stats = valid.groupby('date').agg(n_valid_hours=('hour','nunique'),
                                        six_hour_bins=('quarter_day','nunique'),
                                        raw_daily_mean=('co2_value','mean')).reset_index()
        stats['series_id'] = c.station_height_label
        rows.append(stats)
    support = pd.concat(rows,ignore_index=True)
    return support


def load_archived_hourly_support():
    relative = 'results/forecast_trust/daily_hourly_support.parquet'
    hashes = dict((name, digest) for digest, name in
                  (line.split('  ', 1) for line in
                   (ROOT/'results/final_checksums.sha256').read_text().splitlines()))
    path = ROOT/relative
    if sha256_file(path) != hashes[relative]:
        raise ValueError('Archived hourly-support SHA-256 mismatch')
    return pd.read_parquet(path)


def hourly_support(d, *, archived=False):
    support = load_archived_hourly_support() if archived else reconstruct_hourly_support(d)
    assert support.n_valid_hours.between(1,24).all()
    assert not support.duplicated(['series_id','date']).any()
    if not archived:
        save(support,'daily_hourly_support')
    merged = d.merge(support.rename(columns={'date':'target_date'}),on=['series_id','target_date'],how='left',validate='many_to_one')
    observed = merged.target.notna()
    assert merged.loc[observed,'n_valid_hours'].notna().all()
    np.testing.assert_allclose(merged.loc[observed,'target'],merged.loc[observed,'raw_daily_mean'],rtol=0,atol=1e-10)
    specs = [('all_observed',1,1),('at_least_12_hours',12,1),('at_least_18_hours',18,1),
             ('all_24_hours',24,1),('at_least_18_hours_all_quarters',18,4)]
    scores = []
    for name,n,bins in specs:
        a = merged[observed & merged.n_valid_hours.ge(n) & merged.six_hour_bins.ge(bins)].copy()
        a['absolute_error'] = abs(a.prediction-a.target)
        s = a.groupby(WINDOW,as_index=False).agg(mae=('absolute_error','mean'),n_observed=('target','size'))
        s['support_rule'] = name
        scores.append(s)
    scores = pd.concat(scores,ignore_index=True)
    # Fixed windows across every support rule: at least 30 scored days per rule.
    eligible = scores[scores.n_observed.ge(30)].groupby(WINDOW).support_rule.nunique()
    eligible = eligible[eligible.eq(len(specs))].reset_index()[WINDOW]
    matched = scores.merge(eligible,on=WINDOW,validate='many_to_one')
    save(scores,'hourly_support_all_window_scores')
    save(matched,'hourly_support_matched_window_scores')
    station = matched.groupby(['experiment','station_id','method','support_rule'],as_index=False).mae.mean()
    save(station,'hourly_support_station_scores')
    summary = summarize(station,['experiment','method','support_rule'],['mae'])
    for ref,name in [('Seasonal Naive','seasonal_naive'),('Prophet','prophet')]:
        r = summary[summary.method.eq(ref)][['experiment','support_rule','mae']].rename(columns={'mae':'reference'})
        summary = summary.merge(r,on=['experiment','support_rule'],validate='many_to_one')
        summary['skill_vs_'+name] = 1-summary.mae/summary.reference
        summary = summary.drop(columns='reference')
    save(summary,'hourly_support_summary')
    canonical = merged[merged.method.eq('chronos_2') & observed]
    availability = []
    for exp,g in canonical.groupby('experiment'):
        for name,n,bins in specs:
            mask = g.n_valid_hours.ge(n)&g.six_hour_bins.ge(bins)
            availability.append({'experiment':exp,'support_rule':name,'n_window_days':len(g),
                                 'retained_window_days':int(mask.sum()),'retained_fraction':mask.mean()})
    save(pd.DataFrame(availability),'hourly_support_availability')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archived-hourly-support', action='store_true',
                        help='Verify and use archived daily hour counts instead of rereading raw products')
    args = parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    sources = ['results/predictions/tsfm_ai_benchmark.parquet','results/predictions/causal_baselines.parquet',
               'results/revision_20261016/ets_conditioned_predictions.parquet',
               'results/prophet_tsfm_hybrids/predictions.parquet','configs/protocol_v1.1.yaml',
               'data/derived/primary_cohort.parquet','data/reference_catret_ruber/UPSTREAM_SOURCE.json']
    plan = {'created_utc':datetime.now(UTC).isoformat(),'status':'secondary_after_primary_inspection',
            'new_provider_calls':0,'unit':'physical_station','bootstrap_replicates':10000,'seed':20261016,
            'revision':{'primary_support':'95 common calendar days across four origins','min_observed_fraction':.9,
                        'sensitivity':'pairwise adjacent-origin overlap','attribution':'updates combine recency and shorter lead'},
            'uncertainty':{'bounds':[.05,.95],'lead_blocks':[[1,30],[31,90],[91,180],[181,365]],
                           'quartile_boundaries':'all issued widths before observing targets','ties':'skip nonunique quartiles',
                           'partial_correlation':'rank-width and rank-absolute-error residualized on rank-lead within window-block'},
            'hourly':{'thresholds':[1,12,18,24],'distribution_check':'18 hours and all four six-hour bins',
                      'min_scored_days_per_window':30,'fixed_windows_across_rules':True,'daily_targets':'unchanged'},
            'inputs':{p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in sources}}
    path = OUT/'analysis_plan.json'
    if path.exists():
        assert json.loads(path.read_text(encoding='utf-8'))['inputs']==plan['inputs']
    else:
        path.write_text(json.dumps(plan,indent=2)+'\n',encoding='utf-8')
    d,ts = load_predictions()
    extent = update_analysis(d)
    uncertainty_resolution(ts)
    hourly_support(d, archived=args.archived_hourly_support)
    assert all(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h for p,h in plan['inputs'].items())
    (OUT/'execution_summary.json').write_text(json.dumps({**extent,'new_provider_calls':0,'input_hashes_unchanged':True},indent=2)+'\n',encoding='utf-8')
    print('Completed update, uncertainty-resolution and hourly-support studies; zero provider requests.')


if __name__=='__main__':
    main()
