"""Freeze the historical calibration extension before any extension forecasts."""
from datetime import UTC, datetime
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from co2_tsfm.causal import prepare_context

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/interval_calibration'
PLAN=ROOT/'configs/interval_calibration_v1.0.json'


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    daily=pd.read_parquet(ROOT/'data/derived/daily_series.parquet')
    series={s:g.set_index('date').co2_umol_mol.sort_index() for s,g in daily.groupby('series_id')}
    primary=pd.read_parquet(ROOT/'results/predictions/tsfm_ai_benchmark.parquet')
    evals=primary[primary.experiment.eq('seasonal_rolling') & primary.model_key.eq('chronos_2')][
        ['station_id','series_id','cutoff_date']].drop_duplicates().sort_values(['cutoff_date','series_id'])
    assert len(evals)==144
    cohort=pd.read_parquet(ROOT/'data/derived/primary_cohort.parquet')
    rows=[]; candidates=[]
    origins=sorted(evals.cutoff_date.unique())
    def case(role,station,s,cutoff,evaluation_cutoff):
        cutoff=pd.Timestamp(cutoff)
        dates=pd.date_range(end=cutoff,periods=730)
        raw=series[s].reindex(dates)
        cleaned=prepare_context(raw.tolist(),max_gap=7,filter_iqr_outliers=True)
        target=series[s].reindex(pd.date_range(start=cutoff+pd.Timedelta(days=1),periods=365))
        eligible=all(v is not None for v in cleaned.values) and target.notna().mean()>=.9
        candidates.append({'role':role,'station_id':station,'series_id':s,'cutoff_date':str(cutoff.date()),
                           'evaluation_cutoff':str(pd.Timestamp(evaluation_cutoff).date()),
                           'context_eligible':all(v is not None for v in cleaned.values),
                           'target_observed_fraction':target.notna().mean(),'eligible':eligible})
        if not eligible:return
        history=np.asarray(cleaned.values,float)
        scale=float(np.quantile(history,.75)-np.quantile(history,.25))
        if scale<=0:raise ValueError('Degenerate context IQR.')
        rows.append({'role':role,'station_id':station,'series_id':s,'cutoff_date':str(cutoff.date()),
                     'evaluation_cutoff':str(pd.Timestamp(evaluation_cutoff).date()),
                     'history_start':str(dates[0].date()),'history':history.tolist(),'history_iqr':scale,
                     'target':target.tolist(),'target_start':str(target.index[0].date()),
                     'target_end':str(target.index[-1].date()),
                     'context_missing_fraction':cleaned.missing_fraction_before,
                     'context_imputed_fraction':cleaned.imputed_fraction})
    for r in evals.itertuples():case('evaluation',r.station_id,r.series_id,r.cutoff_date,r.cutoff_date)
    for origin in origins:
        historical=pd.Timestamp(origin)-pd.Timedelta(days=365)
        for r in cohort.itertuples():case('calibration',r.station_id,r.station_height_label,historical,origin)
    cases=pd.DataFrame(rows).sort_values(['role','evaluation_cutoff','series_id']).reset_index(drop=True)
    assert len(cases[cases.role.eq('evaluation')])==144
    assert len(cases[cases.role.eq('calibration')])==134
    cal=cases[cases.role.eq('calibration')]
    assert (pd.to_datetime(cal.target_end)<=pd.to_datetime(cal.evaluation_cutoff)).all()
    original_files=['configs/protocol_v1.1.yaml','results/predictions/tsfm_ai_benchmark.parquet',
                    'results/predictions/causal_baselines.parquet','data/derived/daily_series.parquet']
    plan={'id':'icos-historical-interval-calibration','version':'1.0','created_utc':datetime.now(UTC).isoformat(),
          'status':'secondary_frozen_before_extension_outputs','primary_results_already_examined':True,
          'experiment':'seasonal_rolling_only','provider':'tsfm.ai','models':{'chronos_2':'amazon/chronos-2','sundial':'thuml/sundial-base-128m'},
          'context_days':730,'horizon_days':365,'quantile_levels':[.05,.1,.25,.5,.75,.9,.95],
          'calibration_origin':'evaluation cutoff minus 365 calendar days',
          'minimum_context_quality':'original context-only IQR and internal interpolation <=7 days; no unresolved gaps',
          'minimum_target_coverage':.9,'lead_blocks':[[1,30],[31,90],[91,180],[181,365]],
          'minimum_donor_window_block_coverage':.8,'minimum_transfer_stations':3,
          'method':{'type':'asymmetric empirical tail expansion','nominal_coverage':.9,
                    'lower_score':'max(q0.05-y,0)/historical context IQR',
                    'upper_score':'max(y-q0.95,0)/historical context IQR',
                    'offset':'station-balanced weighted empirical 95th percentile for each tail',
                    'weights':'equal station; equal series within station; equal observed day within series',
                    'apply':'subtract/add offset times evaluation-context IQR; point forecast unchanged',
                    'contraction':False,'finite_sample_distribution_free_guarantee':False},
          'modes':['local_all_available_inlets_of_same_station','transfer_exclude_entire_target_station'],
          'availability':'all lead blocks must have offsets; local unavailable is not replaced by transfer',
          'comparison_populations':['raw versus transfer on transfer-eligible windows',
                                    'raw versus transfer versus local on shared local-eligible windows'],
          'primary_diagnostic':'90-percent interval score, jointly interpreted with coverage and width',
          'secondary_diagnostics':['tail miss fractions','longest consecutive miss run','coverage by lead block'],
          'summary_unit':'physical station; mean windows within station; descriptive station bootstrap',
          'bootstrap_replicates':10000,'seed':20261017,'new_p_values':False,
          'controls':'new contemporaneous evaluation forecasts; archived primary forecasts remain separate',
          'cache':'results/raw_api/interval_calibration_20261017','global_credit_cap':80000,
          'extension_credit_cap':5000,'maximum_forecast_attempts':600,'reserved_credits_per_attempt':5,
          'maximum_estimated_cost_usd':2.,'request_count':len(cases)*2,
          'frozen_input_hashes':{p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in original_files}}
    plan['case_manifest_sha256']=hashlib.sha256(cases.to_json(orient='records',double_precision=15).encode()).hexdigest()
    if PLAN.exists():
        existing=json.loads(PLAN.read_text(encoding='utf-8'))
        assert existing['case_manifest_sha256']==plan['case_manifest_sha256']
        assert existing['frozen_input_hashes']==plan['frozen_input_hashes']
    else:
        PLAN.write_text(json.dumps(plan,indent=2)+'\n',encoding='utf-8')
        PLAN.with_suffix('.sha256').write_text(hashlib.sha256(PLAN.read_bytes()).hexdigest()+'\n',encoding='utf-8')
    cases.to_parquet(OUT/'cases.parquet',index=False)
    cases.drop(columns=['history','target']).to_csv(OUT/'case_manifest.csv',index=False)
    pd.DataFrame(candidates).to_csv(OUT/'candidate_eligibility.csv',index=False)
    availability=[]
    for origin in origins:
        source=cases[cases.role.eq('calibration') & cases.evaluation_cutoff.eq(origin)]
        stations=sorted(evals[evals.cutoff_date.eq(origin)].station_id.unique())
        for lo,hi in plan['lead_blocks']:
            donors=source[source.target.map(lambda a:np.isfinite(a[lo-1:hi]).mean()>=.8)]
            for station in stations:
                for mode in ['local','transfer']:
                    selected=donors[donors.station_id.eq(station) if mode=='local' else donors.station_id.ne(station)]
                    n=selected.station_id.nunique()
                    availability.append({'evaluation_cutoff':origin,'station_id':station,'mode':mode,
                                         'lead_start':lo,'lead_end':hi,'n_donor_stations':n,
                                         'n_donor_series':len(selected),'eligible':n>=(1 if mode=='local' else 3)})
    pd.DataFrame(availability).to_csv(OUT/'calibration_availability.csv',index=False)
    print(cases.groupby(['role','evaluation_cutoff']).agg(series=('series_id','size'),stations=('station_id','nunique')).to_string())
    print('Frozen plan; forecast requests:',len(cases)*2)


if __name__=='__main__':main()
