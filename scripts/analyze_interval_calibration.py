"""Score frozen historical interval calibration against contemporaneous controls."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from co2_tsfm.interval_calibration import expansion_offsets, interval_score
from analyze_environmental_capabilities import longest_run
from run_interval_calibration import validate_response

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/interval_calibration'
PLAN=ROOT/'configs/interval_calibration_v1.0.json'
DESIGN=None
WIN=['station_id','series_id','cutoff_date','model_key']


def save(d,name):
    d.to_csv(OUT/(name+'.csv'),index=False)
    d.to_parquet(OUT/(name+'.parquet'),index=False)


def summarize_with_seed(station, groups, metrics):
    """Match the extension's frozen seed rather than the older figure helper."""
    rng=np.random.default_rng(20261017)
    rows=[]
    for key,g in station.groupby(groups,sort=True):
        rec=dict(zip(groups,key if isinstance(key,tuple) else (key,)))
        rec['n_stations']=g.station_id.nunique()
        for metric in metrics:
            v=g[metric].dropna().to_numpy()
            index=rng.integers(len(v),size=(10000,len(v)))
            lo,hi=np.quantile(v[index].mean(axis=1),[.025,.975])
            rec[metric]=v.mean();rec[metric+'_ci_lower']=lo;rec[metric+'_ci_upper']=hi
        rows.append(rec)
    return pd.DataFrame(rows)


def main():
    plan=json.loads(PLAN.read_text(encoding='utf-8'))
    ph=hashlib.sha256(PLAN.read_bytes()).hexdigest()
    assert PLAN.with_suffix('.sha256').read_text().strip()==ph
    if DESIGN is not None:
        plan={**json.loads(DESIGN.read_text(encoding='utf-8')),**plan}
    for f,digest in plan['frozen_input_hashes'].items():
        assert hashlib.sha256((ROOT/f).read_bytes()).hexdigest()==digest
    cases=pd.read_parquet(OUT/'cases.parquet')
    lookup={(r.role,r.series_id,r.cutoff_date):r for r in cases.itertuples()}
    raw=[];response_audit=[]
    files=sorted((ROOT/plan['cache']).glob('*.json'))
    if files:
        assert len(files)==plan['request_count'], 'Campaign must complete before scoring.'
        for f in files:
            rec=json.loads(f.read_text(encoding='utf-8'))
            assert rec['plan_sha256']==ph
            validate_response(rec['response'],plan['models'][rec['model_key']])
            case=lookup[(rec['role'],rec['series_id'],rec['cutoff_date'])]
            output=rec['response']['outputs'][0]
            q={float(x['level']):np.asarray(x['values'],float).reshape(-1) for x in output['quantile_predictions']}
            mean=np.asarray(output['mean'],float).reshape(-1)
            frame=pd.DataFrame({'role':case.role,'station_id':case.station_id,'series_id':case.series_id,
                                'cutoff_date':case.cutoff_date,'evaluation_cutoff':case.evaluation_cutoff,
                                'model_key':rec['model_key'],'lead':np.arange(1,366),
                                'target_date':pd.date_range(case.target_start,periods=365),
                                'target':case.target,'point':mean,'lower':q[.05],'upper':q[.95],
                                'history_iqr':case.history_iqr,'response_id':rec['response'].get('id')})
            raw.append(frame)
            response_audit.append({'role':case.role,'series_id':case.series_id,'cutoff_date':case.cutoff_date,
                                   'model_key':rec['model_key'],'response_id':rec['response'].get('id'),
                                   'captured_utc':rec['captured_utc'],'raw_response_sha256':hashlib.sha256(f.read_bytes()).hexdigest(),
                                   'context_points_reported':output.get('input_points',rec['response'].get('input_points')),
                                   'truncation_reported':output.get('truncated_from',rec['response'].get('truncated_from')),
                                   'returned_horizon':len(mean),'invalid_90_intervals':int((q[.05]>q[.95]).sum())})
        raw=pd.concat(raw,ignore_index=True).sort_values(['role','evaluation_cutoff','series_id','model_key','lead'])
        raw.to_parquet(OUT/'contemporaneous_predictions.parquet',index=False)
        save(pd.DataFrame(response_audit),'response_audit')
        request_count=len(files)
    else:
        pred_path=OUT/'contemporaneous_predictions.parquet'
        audit_path=OUT/'response_audit.csv'
        assert pred_path.is_file() and audit_path.is_file(), 'Campaign must complete before scoring.'
        raw=pd.read_parquet(pred_path).sort_values(['role','evaluation_cutoff','series_id','model_key','lead'])
        audit_df=pd.read_csv(audit_path)
        assert len(audit_df)==plan['request_count'] and len(raw)==plan['request_count']*365, 'Archived prediction count mismatch.'
        request_count=len(audit_df)
    source=raw[raw.role.eq('calibration')].copy()
    source['block']=pd.cut(source.lead,bins=[0,30,90,180,365],labels=[0,1,2,3]).astype(int)
    sizes={i:hi-lo+1 for i,(lo,hi) in enumerate(plan['lead_blocks'])}
    observed_count=source.groupby(['evaluation_cutoff','series_id','model_key','block']).target.transform('count')
    source=source[(observed_count/source.block.map(sizes)).ge(.8) & source.target.notna()].copy()
    source['lower_score']=np.maximum(source.lower-source.target,0)/source.history_iqr
    source['upper_score']=np.maximum(source.target-source.upper,0)/source.history_iqr
    assert (source.target_date<=pd.to_datetime(source.evaluation_cutoff)).all()
    source.to_parquet(OUT/'historical_tail_scores.parquet',index=False)
    offsets=[];availability=[];predictions=[]
    evaluation=raw[raw.role.eq('evaluation')]
    for (station,series,cutoff,model),g in evaluation.groupby(WIN):
        g=g.sort_values('lead')
        scale=float(g.history_iqr.iloc[0])
        raw_case=g.copy();raw_case['mode']='raw'
        raw_case['lower_offset']=0.;raw_case['upper_offset']=0.
        predictions.append(raw_case)
        for mode in ['local','transfer']:
            out=[];valid=True
            for block,(lo,hi) in enumerate(plan['lead_blocks']):
                donor=source[source.evaluation_cutoff.eq(cutoff)&source.model_key.eq(model)&source.block.eq(block)]
                o=expansion_offsets(donor,target_station=station,mode=mode,cutoff=cutoff,min_stations=plan['minimum_transfer_stations'])
                if o is None:
                    availability.append({'station_id':station,'series_id':series,'cutoff_date':cutoff,'model_key':model,
                                         'mode':mode,'block':block,'eligible':False,'reason':'insufficient_historical_donor_stations'})
                    valid=False;continue
                selected=donor[donor.station_id.isin(o['donor_stations'])]
                assert selected.target_date.max()<=pd.Timestamp(cutoff)
                if mode=='transfer':assert station not in set(selected.station_id)
                availability.append({'station_id':station,'series_id':series,'cutoff_date':cutoff,'model_key':model,
                                     'mode':mode,'block':block,'eligible':True,'reason':''})
                offsets.append({'station_id':station,'series_id':series,'cutoff_date':cutoff,'model_key':model,'mode':mode,
                                'block':block,'lead_start':lo,'lead_end':hi,'normalized_lower_offset':o['lower'],
                                'normalized_upper_offset':o['upper'],'n_donor_stations':o['n_donor_stations'],
                                'n_donor_series':o['n_donor_series'],'n_donor_observed_days':o['n_donor_days'],
                                'donor_station_ids':'|'.join(o['donor_stations']),
                                'last_calibration_observation':str(selected.target_date.max().date()),
                                'local_has_matching_inlet':series in set(selected.series_id) if mode=='local' else False})
                a=g[g.lead.between(lo,hi)].copy()
                a['lower_offset']=o['lower']*scale;a['upper_offset']=o['upper']*scale
                a['lower']=a.lower-a.lower_offset;a['upper']=a.upper+a.upper_offset;a['mode']=mode
                out.append(a)
            if valid:
                result=pd.concat(out,ignore_index=True).sort_values('lead')
                assert len(result)==365
                np.testing.assert_array_equal(result.point,g.point)
                assert (result.lower<=g.lower.to_numpy()).all() and (result.upper>=g.upper.to_numpy()).all()
                predictions.append(result)
    save(pd.DataFrame(offsets),'offsets')
    availability=pd.DataFrame(availability);save(availability,'mode_availability')
    predictions=pd.concat(predictions,ignore_index=True)
    predictions.to_parquet(OUT/'calibrated_predictions.parquet',index=False)
    counts=predictions.groupby(WIN)['mode'].agg(set)
    all_transfer=set(counts[counts.map(lambda x:{'raw','transfer'}.issubset(x))].index)
    all_local=set(counts[counts.map(lambda x:{'raw','transfer','local'}.issubset(x))].index)
    scores=[]
    for key,g in predictions.groupby(WIN+['mode']):
        g=g.sort_values('lead')
        station,series,cutoff,model,mode=key
        for scope,eligible,modes in [('transfer_population',all_transfer,{'raw','transfer'}),
                                     ('local_common_population',all_local,{'raw','transfer','local'})]:
            if key[:4] not in eligible or mode not in modes:continue
            for label,lo,hi in [('year',1,365)]+[(f'{a}-{b}',a,b) for a,b in plan['lead_blocks']]:
                a=g[g.lead.between(lo,hi)];valid=a.target.notna();observed=a[valid]
                below=valid & (a.target<a.lower);above=valid & (a.target>a.upper)
                scores.append({'scope':scope,**dict(zip(WIN+['mode'],key)),'block':label,'lead_start':lo,'lead_end':hi,
                               'n_observed':int(valid.sum()),'coverage':1-(below.sum()+above.sum())/valid.sum(),
                               'width':(observed.upper-observed.lower).mean(),
                               'interval_score':interval_score(observed.target,observed.lower,observed.upper).mean(),
                               'point_mae':abs(observed.point-observed.target).mean(),
                               'lower_miss_fraction':below.sum()/valid.sum(),'upper_miss_fraction':above.sum()/valid.sum(),
                               'longest_miss_run':longest_run((below|above).to_numpy())})
    scores=pd.DataFrame(scores);save(scores,'window_scores')
    metrics=['coverage','width','interval_score','point_mae','lower_miss_fraction','upper_miss_fraction','longest_miss_run']
    station=scores.groupby(['scope','station_id','model_key','mode','block','lead_start','lead_end'],as_index=False)[metrics].mean()
    save(station,'station_scores')
    summary=summarize_with_seed(station,['scope','model_key','mode','block','lead_start','lead_end'],metrics)
    save(summary,'summary')
    origin_station=scores.groupby(['scope','station_id','model_key','mode','cutoff_date','block'],as_index=False)[metrics].mean()
    save(origin_station,'origin_station_scores')
    save(summarize_with_seed(origin_station,['scope','model_key','mode','cutoff_date','block'],metrics),'origin_summary')
    effects=[]
    for (scope,model,block),g in station.groupby(['scope','model_key','block']):
        reference=g[g['mode'].eq('raw')][['station_id']+metrics]
        for mode in ['local','transfer']:
            altered=g[g['mode'].eq(mode)]
            if altered.empty:continue
            pair=altered.merge(reference,on='station_id',suffixes=('','_raw'),validate='one_to_one')
            for metric in metrics:pair['delta_'+metric]=pair[metric]-pair[metric+'_raw']
            pair['scope'],pair['model_key'],pair['mode'],pair['block']=scope,model,mode,block
            effects.append(pair[['scope','model_key','mode','block','station_id']+['delta_'+m for m in metrics]])
    effects=pd.concat(effects,ignore_index=True)
    save(effects,'paired_station_effects')
    save(summarize_with_seed(effects,['scope','model_key','mode','block'],['delta_'+m for m in metrics]),'paired_effect_summary')
    # New and archived controls are kept separate, with no attribution of differences.
    if DESIGN is None:
        old=pd.read_parquet(ROOT/'results/predictions/tsfm_ai_benchmark.parquet')
        old=old[old.experiment.eq('seasonal_rolling') & old.model_key.isin(plan['models'])]
        check=evaluation.merge(old[WIN+['lead','prediction_mean']],on=WIN+['lead'],validate='one_to_one')
        check['absolute_point_change']=abs(check.point-check.prediction_mean)
        save(check.groupby(['model_key','station_id'],as_index=False).absolute_point_change.mean(),'new_vs_archived_control_changes')
    events=[json.loads(s) for s in (OUT/'attempt_ledger.jsonl').read_text(encoding='utf-8').splitlines()]
    reliability=[]
    for model in plan['models']:
        selected=[e for e in events if e['model_key']==model]
        attempted=sum(e['status']=='started' for e in selected);failed=sum(e['status']=='failure' for e in selected)
        reliability.append({'model_key':model,'forecast_attempts':attempted,'successful_responses':sum(e['status']=='success' for e in selected),
                            'failed_attempts':failed,'attempt_failure_fraction':failed/attempted})
    save(pd.DataFrame(reliability),'inference_reliability')
    for f,digest in plan['frozen_input_hashes'].items():assert hashlib.sha256((ROOT/f).read_bytes()).hexdigest()==digest
    coverage_counts=scores[scores.block.eq('year')].groupby(['scope','model_key','mode']).agg(
        windows=('series_id','size'),stations=('station_id','nunique')).reset_index()
    save(coverage_counts,'comparison_populations')
    qc={'plan_sha256':ph,'requests':request_count,'all_responses_complete':True,'primary_inputs_unchanged':True,
        'all_calibration_observations_at_or_before_evaluation_cutoff':True,'target_station_excluded_from_transfer':True,
        'point_forecasts_unchanged_by_calibration':True,'no_target_interpolation':True,
        'all_intervals_expand_or_remain_equal':True,'new_p_values':False}
    (OUT/'quality_checks.json').write_text(json.dumps(qc,indent=2)+'\n',encoding='utf-8')
    print(summary[summary.block.eq('year')][['scope','model_key','mode','n_stations','coverage','width','interval_score','longest_miss_run']].to_string(index=False))
    print(coverage_counts.to_string(index=False))


if __name__=='__main__':main()
