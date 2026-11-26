"""Score the external year using unchanged registered calibration and point controls."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import analyze_interval_calibration as engine
from co2_tsfm.baselines import forecast_metrics
from co2_tsfm.calibration_robustness import empirical_expansion

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/external_validation'


def main():
    engine.OUT=OUT
    engine.PLAN=ROOT/'configs/external_validation_2025_execution_v1.0.json'
    engine.DESIGN=ROOT/'configs/external_validation_2025_v1.0.json'
    engine.main()
    raw=pd.read_parquet(OUT/'contemporaneous_predictions.parquet')
    cases=pd.read_parquet(OUT/'cases.parquet')
    history={r.series_id:r.history for r in cases[cases.role.eq('evaluation')].itertuples()}
    rows=[]
    for (station,series,model),g in raw[raw.role.eq('evaluation')].groupby(['station_id','series_id','model_key']):
        g=g.sort_values('lead')
        for h in [7,30,90,365]:
            m=forecast_metrics(g.target.to_numpy()[:h],g.point.to_numpy()[:h],history[series])
            rows.append({'station_id':station,'series_id':series,'model_key':model,'horizon_days':h,**m.__dict__})
    point=pd.concat([pd.DataFrame(rows),pd.read_csv(OUT/'point_control_window_metrics.csv')],ignore_index=True)
    point.to_csv(OUT/'point_window_metrics.csv',index=False);point.to_parquet(OUT/'point_window_metrics.parquet',index=False)
    station=point.groupby(['station_id','model_key','horizon_days'],as_index=False)[['mae','rmse','mase','smape']].mean()
    engine.save(station,'point_station_metrics')
    engine.save(engine.summarize_with_seed(station,['model_key','horizon_days'],['mae','rmse','mase','smape']),'point_summary')
    # Frozen simple controls use the SAME historical rows and station-balanced weights.
    from analyze_calibration_robustness import score
    source=pd.read_parquet(OUT/'historical_tail_scores.parquet');scores=[]
    for key,g in raw[raw.role.eq('evaluation')].groupby(engine.WIN):
        station,series,cutoff,model=key;g=g.sort_values('lead')
        donor=source[source.model_key.eq(model)&source.station_id.ne(station)&source.target_date.le(pd.Timestamp(cutoff))]
        n=donor.station_id.nunique();assert n>=3
        weights=1/(n*donor.groupby('station_id').series_id.transform('nunique')*
                   donor.groupby(['station_id','series_id']).series_id.transform('size'))
        for name,asym in [('pooled_symmetric',False),('pooled_asymmetric',True)]:
            dl,du=empirical_expansion(donor.lower_score*donor.history_iqr,donor.upper_score*donor.history_iqr,
                                      weights,asymmetric=asym)
            scores.extend({**dict(zip(engine.WIN,key)),'mode':name,**r} for r in score(g,[(dl,du)]*4))
    controls=pd.DataFrame(scores);engine.save(controls,'simple_interval_control_window_scores')
    original=pd.read_parquet(OUT/'window_scores.parquet')
    original=original[original.scope.eq('transfer_population')].drop(columns='scope')
    combined=pd.concat([original,controls],ignore_index=True)
    metrics=['coverage','width','interval_score','point_mae','longest_miss_run']
    station=combined.groupby(['station_id','model_key','mode','block'],as_index=False)[metrics].mean()
    engine.save(station,'all_interval_station_scores')
    summary=engine.summarize_with_seed(station,['model_key','mode','block'],metrics)
    engine.save(summary,'all_interval_summary')
    rawref=station[station['mode'].eq('raw')][['station_id','model_key','block']+metrics]
    paired=station[station['mode'].ne('raw')].merge(rawref,on=['station_id','model_key','block'],suffixes=('','_raw'),validate='many_to_one')
    for m in metrics:paired['delta_'+m]=paired[m]-paired[m+'_raw']
    assert np.isclose(paired.delta_point_mae,0).all()
    engine.save(paired,'all_interval_paired_station_scores')
    print(summary[summary.block.eq('year')][['model_key','mode','n_stations','coverage','width','interval_score']].to_string(index=False))
    print(pd.read_csv(OUT/'point_summary.csv').query('horizon_days==365')[['model_key','mae','rmse']].to_string(index=False))


if __name__=='__main__':main()
