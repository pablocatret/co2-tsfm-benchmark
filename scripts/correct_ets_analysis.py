"""Versioned numerical correction of ETS with all original artifacts preserved."""
from pathlib import Path
import numpy as np
import pandas as pd
from analyze_paper_statistics import exact_sign_flip_p,holm_adjust
from analyze_final_paper_material import lead_curves

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/revision_20261016'


def main():
    diag=pd.read_csv(OUT/'ets_optimizer_diagnostics.csv')
    assert len(diag)==189 and diag.converged.all()
    scores=pd.read_csv(OUT/'ets_conditioned_metrics.csv')
    scales=pd.read_parquet(OUT/'history_mase_scales.parquet')
    key=['experiment','series_id','station_id','cutoff_date']
    scores=scores.merge(scales,on=key,validate='many_to_one')
    ep=pd.read_parquet(OUT/'ets_conditioned_predictions.parquet')
    smape=[]
    for k,g in ep.groupby(key):
        g=g.sort_values('lead_day')
        for h in [7,30,90,365]:
            a=g[g.lead_day.le(h)&g.target.notna()]
            smape.append({**dict(zip(key,k)),'horizon_days':h,
                          'smape':np.mean(2*np.abs(a.prediction-a.target)/(np.abs(a.prediction)+np.abs(a.target)))})
    scores=scores.merge(pd.DataFrame(smape),on=key+['horizon_days'],validate='one_to_one')
    scores['mase']=scores.mae/scores.daily_scale
    scores['mase_365']=scores.mae/scores.annual_scale
    scores['method']='ETS'
    old=pd.read_parquet(OUT/'verified_point_metrics.parquet')
    primary=pd.concat([old[~old.method.eq('ETS')],scores],ignore_index=True)
    primary.to_parquet(OUT/'corrected_primary_window_metrics.parquet',index=False)
    station=primary.groupby(['experiment','horizon_days','station_id','method'],as_index=False)[['mae','rmse','mase','smape','mase_365']].mean()
    station.to_csv(OUT/'corrected_primary_station_scores.csv',index=False)
    summary=pd.read_parquet(OUT/'all_horizon_summary.parquet')
    rng=np.random.default_rng(20261016)
    for (exp,h),g in station[station.method.eq('ETS')].groupby(['experiment','horizon_days']):
        ix=summary.index[summary.experiment.eq(exp)&summary.horizon_days.eq(h)&summary.method.eq('ETS')][0]
        v=g.mae.to_numpy();draw=rng.integers(len(v),size=(10000,len(v)))
        lo,hi=np.quantile(v[draw].mean(axis=1),[.025,.975])
        for s in ['mae','rmse','mase','smape']:summary.loc[ix,f'mean_station_{s}']=g[s].mean()
        summary.loc[ix,'mean_station_mase_365']=g.mase_365.mean()
        summary.loc[ix,'mean_station_smape_percent']=100*g.smape.mean()
        summary.loc[ix,'mae_ci95_lower']=lo;summary.loc[ix,'mae_ci95_upper']=hi
        refs=summary[summary.experiment.eq(exp)&summary.horizon_days.eq(h)].set_index('method').mean_station_mae
        summary.loc[ix,'skill_vs_seasonal_naive']=1-g.mae.mean()/refs['Seasonal Naive']
        summary.loc[ix,'skill_vs_seasonal_drift']=1-g.mae.mean()/refs['Seasonal + Drift']
    summary.to_csv(OUT/'corrected_primary_summary.csv',index=False)
    summary.to_parquet(OUT/'corrected_primary_summary.parquet',index=False)
    contrasts=pd.read_parquet(ROOT/'results/statistics/paper_paired_contrasts.parquet')
    for ix,row in contrasts[contrasts.comparator.eq('ETS')].iterrows():
        g=station[station.experiment.eq(row.experiment)&station.horizon_days.eq(row.horizon_days)]
        wide=g.pivot(index='station_id',columns='method',values='mae')
        delta=(wide[row.candidate]-wide.ETS).to_numpy()
        sample=rng.integers(len(delta),size=(10000,len(delta)))
        lo,hi=np.quantile(delta[sample].mean(axis=1),[.025,.975])
        vals={'mean_station_mae_comparator':wide.ETS.mean(),'mean_paired_delta_mae':delta.mean(),
              'median_paired_delta_mae':np.median(delta),'delta_ci95_lower':lo,'delta_ci95_upper':hi,
              'candidate_better_station_fraction':np.mean(delta<0),
              'paired_sign_flip_p_two_sided':exact_sign_flip_p(delta)}
        for c,v in vals.items():contrasts.loc[ix,c]=v
    contrasts['p_holm_global']=holm_adjust(contrasts.paired_sign_flip_p_two_sided.tolist())
    contrasts['holm_significant_0_05']=contrasts.p_holm_global<.05
    contrasts.to_csv(OUT/'corrected_primary_paired_contrasts.csv',index=False)
    contrasts.to_parquet(OUT/'corrected_primary_paired_contrasts.parquet',index=False)
    # Corrected lead curves use the same daily targets and unchanged TSFM output.
    base=pd.read_parquet(ROOT/'results/predictions/causal_baselines.parquet')
    corrected=ep.rename(columns={'target':'actual'})
    corrected['model']='ETS'
    base=pd.concat([base[~base.model.eq('ETS')],corrected],ignore_index=True)
    ts=pd.read_parquet(ROOT/'results/predictions/tsfm_ai_benchmark.parquet')
    lead=lead_curves(ts,base)
    lead.to_csv(OUT/'corrected_lead_time_mae.csv',index=False)
    print(summary[summary.method.eq('ETS')&summary.horizon_days.eq(365)].to_string(index=False))
    print('Significant after global Holm:',int(contrasts.holm_significant_0_05.sum()))
    print(contrasts[contrasts.horizon_days.eq(365)&contrasts.candidate.eq('chronos_2')&contrasts.comparator.eq('Prophet')][['experiment','p_holm_global']].to_string(index=False))


if __name__=='__main__':main()
