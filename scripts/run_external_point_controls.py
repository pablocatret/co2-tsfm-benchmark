"""Run the two fixed point controls on the frozen external evaluation windows."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import logging
from pathlib import Path
import numpy as np
import pandas as pd
from co2_tsfm.baselines import seasonal_naive, forecast_metrics
from run_baselines import fit_prophet

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/external_validation'


def main():
    logging.getLogger('cmdstanpy').setLevel(logging.ERROR)
    design=ROOT/'configs/external_validation_2025_v1.0.json'
    assert design.with_suffix('.sha256').read_text().strip()==hashlib.sha256(design.read_bytes()).hexdigest()
    cases=pd.read_parquet(OUT/'cases.parquet');cases=cases[cases.role.eq('evaluation')]
    def one(row):
        history=pd.Series(np.array(row.history,float),index=pd.date_range(row.history_start,periods=730))
        dates=pd.date_range(row.target_start,periods=365)
        predictions=[];metrics=[]
        for method,p in [('seasonal_naive',seasonal_naive(history,dates)),('prophet',fit_prophet(history,dates))]:
            assert len(p)==365 and np.isfinite(p).all()
            predictions.append(pd.DataFrame({'station_id':row.station_id,'series_id':row.series_id,
                'model_key':method,'target_date':dates,'lead':np.arange(1,366),'target':row.target,'point':p}))
            for horizon in [7,30,90,365]:
                m=forecast_metrics(row.target[:horizon],p[:horizon],row.history)
                metrics.append({'station_id':row.station_id,'series_id':row.series_id,'model_key':method,
                    'horizon_days':horizon,**m.__dict__})
        return predictions,metrics
    predictions=[];metrics=[]
    with ThreadPoolExecutor(max_workers=2) as pool:
        for f in as_completed([pool.submit(one,r) for r in cases.itertuples()]):
            p,m=f.result();predictions+=p;metrics+=m
    pd.concat(predictions,ignore_index=True).to_parquet(OUT/'point_control_predictions.parquet',index=False)
    pd.DataFrame(metrics).to_csv(OUT/'point_control_window_metrics.csv',index=False)
    print(f'Completed both point controls for {len(cases)} windows.')


if __name__=='__main__':main()
