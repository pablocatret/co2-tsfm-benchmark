"""Training-only numerical sensitivity of the frozen additive ETS baseline.

No targets enter fitting or optimizer selection; original forecasts are retained.
"""
from pathlib import Path
import json
import warnings
import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from co2_tsfm.causal import prepare_context

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/revision_20261016'


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    daily=pd.read_parquet(ROOT/'data/derived/daily_series.parquet')
    daily.date=pd.to_datetime(daily.date)
    sm={s:g.set_index('date').co2_umol_mol for s,g in daily.groupby('series_id')}
    preds=pd.read_parquet(ROOT/'results/predictions/causal_baselines.parquet')
    original=preds[preds.model.eq('ETS')].copy()
    original.cutoff_date=original.cutoff_date.astype(str)
    records=[];forecast_rows=[]
    for i,(key,g) in enumerate(original.groupby(['experiment','series_id','station_id','cutoff_date'])):
        exp,series,station,cutoff=key
        dates=pd.date_range(pd.Timestamp(cutoff)-pd.Timedelta(days=729),periods=730)
        y=np.asarray(prepare_context(sm[series].reindex(dates).tolist(),max_gap=7,filter_iqr_outliers=True).values,float)
        center,scale=float(y.mean()),float(y.std())
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter('always')
            # Same model and data; affine conditioning and a larger optimization budget.
            fit=ExponentialSmoothing((y-center)/scale,trend='add',seasonal='add',
                  seasonal_periods=365,initialization_method='estimated',use_boxcox=False).fit(
                      optimized=True,remove_bias=False,method='SLSQP',
                      minimize_kwargs={'options':{'maxiter':2000,'ftol':1e-9}})
        p=np.asarray(fit.forecast(365))*scale+center
        ok=bool(fit.mle_retvals.success) and bool(np.isfinite(p).all())
        records.append({'experiment':exp,'series_id':series,'station_id':station,'cutoff_date':cutoff,
                        'converged':ok,'iterations':int(fit.mle_retvals.nit),'training_sse':float(fit.sse*scale**2),
                        'warnings':'; '.join(str(w.message) for w in captured),
                        'max_forecast_change':float(np.max(np.abs(p-g.sort_values('lead_day').prediction.to_numpy())))})
        for row,estimate in zip(g.sort_values('lead_day').itertuples(index=False),p,strict=True):
            forecast_rows.append({'experiment':exp,'series_id':series,'station_id':station,'cutoff_date':cutoff,
                                 'lead_day':row.lead_day,'target_date':row.target_date,'target':row.actual,
                                 'prediction':estimate,'converged':ok})
        if (i+1)%10==0:
            pd.DataFrame(records).to_csv(OUT/'ets_optimizer_diagnostics.csv',index=False)
            print(f'ETS: {i+1}/189, converged {sum(r["converged"] for r in records)}',flush=True)
    diag=pd.DataFrame(records);forecast=pd.DataFrame(forecast_rows)
    diag.to_csv(OUT/'ets_optimizer_diagnostics.csv',index=False)
    forecast.to_parquet(OUT/'ets_conditioned_predictions.parquet',index=False)
    scores=[]
    for k,g in forecast.groupby(['experiment','series_id','station_id','cutoff_date']):
        for h in [7,30,90,365]:
            a=g[g.lead_day.le(h)&g.target.notna()]
            e=a.prediction-a.target
            scores.append({**dict(zip(['experiment','series_id','station_id','cutoff_date'],k)),
                           'horizon_days':h,'mae':e.abs().mean(),'rmse':np.sqrt((e**2).mean()),
                           'converged':bool(g.converged.all())})
    sc=pd.DataFrame(scores);sc.to_csv(OUT/'ets_conditioned_metrics.csv',index=False)
    st=sc.groupby(['experiment','station_id','horizon_days'],as_index=False)[['mae','rmse']].mean()
    summ=st.groupby(['experiment','horizon_days'],as_index=False).agg(mae=('mae','mean'),rmse=('rmse','mean'),n_stations=('station_id','nunique'))
    summ.to_csv(OUT/'ets_optimizer_summary.csv',index=False)
    print(json.dumps({'converged':int(diag.converged.sum()),'fits':len(diag)},indent=2))


if __name__=='__main__':main()
