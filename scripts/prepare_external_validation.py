"""Audit eligibility and freeze the concrete 2025 cases without provider outputs."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from co2_tsfm.causal import prepare_context

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/external_validation'
DESIGN=ROOT/'configs/external_validation_2025_v1.0.json'
EXECUTION=ROOT/'configs/external_validation_2025_execution_v1.0.json'


def main():
    plan=json.loads(DESIGN.read_text(encoding='utf-8'))
    assert DESIGN.with_suffix('.sha256').read_text().strip()==hashlib.sha256(DESIGN.read_bytes()).hexdigest()
    daily=pd.read_parquet(OUT/'daily_series.parquet')
    rows=[];audit=[]
    for series,g in daily.groupby('series_id'):
        s=g.set_index('date').co2_umol_mol.sort_index()
        for role,cutoff in [('calibration',plan['calibration_cutoff']),('evaluation',plan['evaluation_cutoff'])]:
            cutoff=pd.Timestamp(cutoff); dates=pd.date_range(end=cutoff,periods=730)
            context=s.reindex(dates); clean=prepare_context(context.tolist(),max_gap=7,filter_iqr_outliers=True)
            target=s.reindex(pd.date_range(cutoff+pd.Timedelta(days=1),periods=365))
            complete=all(v is not None for v in clean.values)
            eligible=complete and target.notna().mean()>=.9
            record={'role':role,'station_id':series.split()[0],'series_id':series,'cutoff_date':str(cutoff.date()),
                    'evaluation_cutoff':plan['evaluation_cutoff'],'context_eligible':complete,
                    'target_observed_fraction':target.notna().mean(),'eligible':eligible,
                    'context_missing_fraction':clean.missing_fraction_before,'context_imputed_fraction':clean.imputed_fraction,
                    'reason':'' if eligible else ('unresolved_context_gaps' if not complete else 'target_coverage_below_90_percent')}
            audit.append(record)
            if not eligible:continue
            history=np.array(clean.values,float);iqr=float(np.subtract(*np.quantile(history,[.75,.25])))
            assert iqr>0
            rows.append({**record,'history_start':str(dates[0].date()),'history':history.tolist(),'history_iqr':iqr,
                         'target':target.tolist(),'target_start':str(target.index[0].date()),'target_end':str(target.index[-1].date())})
    cases=pd.DataFrame(rows).sort_values(['role','series_id']).reset_index(drop=True)
    audit=pd.DataFrame(audit);audit.to_csv(OUT/'eligibility.csv',index=False);audit.to_parquet(OUT/'eligibility.parquet',index=False)
    case_hash=hashlib.sha256(cases.to_json(orient='records',double_precision=15).encode()).hexdigest()
    if (OUT/'cases.parquet').exists():
        previous=pd.read_parquet(OUT/'cases.parquet')
        assert hashlib.sha256(previous.to_json(orient='records',double_precision=15).encode()).hexdigest()==case_hash
    else:cases.to_parquet(OUT/'cases.parquet',index=False)
    cases.drop(columns=['history','target']).to_csv(OUT/'case_manifest.csv',index=False)
    frozen={f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in [
        'configs/external_validation_2025_v1.0.json','results/external_validation/cases.parquet',
        'results/external_validation/daily_series.parquet','results/external_validation/source_manifest.parquet',
        'data/external_validation_2025/UPSTREAM_SOURCE.json']}
    frozen.update(plan['primary_input_hashes'])
    execution={'id':'external_validation_2025_execution','models':plan['models'],
               'quantile_levels':plan['quantile_levels'],'request_count':len(cases)*2,
               'cache':plan['cache'],'global_credit_cap':plan['global_credit_cap'],
               'extension_credit_cap':plan['extension_credit_cap'],'maximum_forecast_attempts':plan['maximum_forecast_attempts'],
               'reserved_credits_per_attempt':5,'maximum_estimated_cost_usd':2.,
               'request_surface':'icos_external_validation_2025','request_protocol':'external_2025_v1.0',
               'frozen_input_hashes':frozen,'case_manifest_sha256':case_hash}
    assert execution['request_count']<=execution['maximum_forecast_attempts']
    if EXECUTION.exists():assert json.loads(EXECUTION.read_text(encoding='utf-8'))==execution
    else:
        EXECUTION.write_text(json.dumps(execution,indent=2)+'\n',encoding='utf-8')
        EXECUTION.with_suffix('.sha256').write_text(hashlib.sha256(EXECUTION.read_bytes()).hexdigest()+'\n',encoding='utf-8')
    summary=cases.groupby('role').agg(windows=('series_id','size'),stations=('station_id','nunique')).reset_index()
    summary.to_csv(OUT/'eligibility_summary.csv',index=False)
    print(summary.to_string(index=False));print('Frozen requests:',len(cases)*2)


if __name__=='__main__':main()
