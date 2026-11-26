"""Secondary equal-weight Prophet--TSFM combinations from archived forecasts."""
from datetime import UTC, datetime
import json
from pathlib import Path
import numpy as np
import pandas as pd
from analyze_paper_statistics import exact_sign_flip_p, holm_adjust

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/prophet_tsfm_hybrids'
KEY=['experiment','series_id','station_id','cutoff_date','target_date']
LABELS={'chronos_2':'Prophet + Chronos-2','timesfm_2_5':'Prophet + TimesFM 2.5','sundial':'Prophet + Sundial'}


def save(df,name):
    df.to_csv(OUT/(name+'.csv'),index=False)
    df.to_parquet(OUT/(name+'.parquet'),index=False)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    plan=OUT/'analysis_plan.json'
    if not plan.exists():
        plan.write_text(json.dumps({'created_utc':datetime.now(UTC).isoformat(),
          'secondary_analysis':True,'previous_chronos_prophet_results_already_observed':True,
          'combination':'0.5 * archived Prophet + 0.5 * archived TSFM point forecast',
          'models':list(LABELS),'weights_tuned_on_targets':False,'horizons':[7,30,90,365],
          'comparators':['corresponding TSFM','Prophet'],
          'secondary_holm_family':48,'resampling_unit':'physical_station',
          'probabilistic_hybrid_claims':False,'new_provider_calls':0},indent=2)+'\n',encoding='utf-8')
    ts=pd.read_parquet(ROOT/'results/predictions/tsfm_ai_benchmark.parquet')
    bp=pd.read_parquet(ROOT/'results/predictions/causal_baselines.parquet')
    bp=bp[bp.model.eq('Prophet')].copy()
    bp.cutoff_date=bp.cutoff_date.astype(str)
    bp=bp[KEY+['prediction','actual']].rename(columns={'prediction':'prophet_prediction','actual':'prophet_actual'})
    d=ts.merge(bp,on=KEY,validate='many_to_one')
    assert len(d)==len(ts)==206955
    np.testing.assert_allclose(d.target,d.prophet_actual,equal_nan=True)
    d['prediction']=.5*d.prediction_mean+.5*d.prophet_prediction
    d['method']=d.model_key.map(LABELS)
    save(d[KEY+['lead','model_key','method','target','prediction_mean','prophet_prediction','prediction']], 'predictions')
    scales=pd.read_parquet(ROOT/'results/revision_20261016/history_mase_scales.parquet')
    scale_map=scales.set_index(KEY[:4]).daily_scale.to_dict()
    rows=[]
    for k,g in d.groupby(KEY[:4]+['model_key','method']):
        for h in [7,30,90,365]:
            a=g[g.lead.le(h)&g.target.notna()]
            e=a.prediction-a.target
            rows.append({**dict(zip(KEY[:4]+['model_key','method'],k)),
                'horizon_days':h,'mae':e.abs().mean(),'rmse':np.sqrt((e**2).mean()),
                'mase':e.abs().mean()/scale_map[k[:4]],
                'smape_percent':100*np.mean(2*np.abs(e)/(np.abs(a.prediction)+np.abs(a.target))),
                'n_observed':len(a)})
    metrics=pd.DataFrame(rows);save(metrics,'window_metrics')
    station=metrics.groupby(['experiment','station_id','model_key','method','horizon_days'],as_index=False)[['mae','rmse','mase','smape_percent']].mean()
    save(station,'station_scores')
    primary=pd.read_csv(ROOT/'results/revision_20261016/corrected_primary_station_scores.csv')
    rng=np.random.default_rng(20261016);summary=[];contrasts=[]
    for (exp,model,method,h),g in station.groupby(['experiment','model_key','method','horizon_days']):
        vals=g.mae.to_numpy();idx=rng.integers(len(vals),size=(10000,len(vals)))
        lo,hi=np.quantile(vals[idx].mean(axis=1),[.025,.975])
        row={'experiment':exp,'model_key':model,'method':method,'horizon_days':h,'n_stations':len(g),
             'mae':vals.mean(),'mae_ci95_lower':lo,'mae_ci95_upper':hi,
             'rmse':g.rmse.mean(),'mase':g.mase.mean(),'smape_percent':g.smape_percent.mean()}
        for comp in [model,'Prophet']:
            ref=primary[primary.experiment.eq(exp)&primary.horizon_days.eq(h)&primary.method.eq(comp)]
            pair=g[['station_id','mae']].merge(ref[['station_id','mae']],on='station_id',validate='one_to_one',suffixes=('_hybrid','_comparator'))
            delta=(pair.mae_hybrid-pair.mae_comparator).to_numpy()
            ix=rng.integers(len(delta),size=(10000,len(delta)))
            dl,dh=np.quantile(delta[ix].mean(axis=1),[.025,.975])
            contrasts.append({'experiment':exp,'model_key':model,'method':method,'horizon_days':h,
                'comparator':comp,'n_stations':len(delta),'delta_mae':delta.mean(),
                'delta_ci95_lower':dl,'delta_ci95_upper':dh,
                'better_station_fraction':np.mean(delta<0),'p_exact':exact_sign_flip_p(delta)})
            row['skill_vs_'+('tsfm' if comp==model else 'prophet')]=1-vals.mean()/ref.mae.mean()
        summary.append(row)
    summary=pd.DataFrame(summary);save(summary,'summary')
    contrasts=pd.DataFrame(contrasts);contrasts['p_holm_secondary']=holm_adjust(contrasts.p_exact.tolist())
    save(contrasts,'paired_contrasts')
    print(summary[summary.horizon_days.eq(365)].to_string(index=False))
    print(contrasts[contrasts.horizon_days.eq(365)].to_string(index=False))


if __name__=='__main__':main()
