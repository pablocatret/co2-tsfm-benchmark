"""Budgeted, resumable TSFM.ai campaign for the frozen calibration extension.

Only this runner sends forecasts. No primary cache or results are overwritten.
"""
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
import argparse
import hashlib
import json
from pathlib import Path
import threading
import urllib.parse
import subprocess
import numpy as np
import pandas as pd
from tsfm_api_auth import get_tsfm_api_key

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/interval_calibration'
PLAN=ROOT/'configs/interval_calibration_v1.0.json'
LOCK=threading.Lock()


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def http(path, *, body=None, key):
    # Use the same proven .NET transport as the original hosted experiment.
    # The credential is inherited through the environment, never a command argument.
    command=['powershell.exe','-NoProfile','-ExecutionPolicy','Bypass','-File',
             str(ROOT/'scripts/tsfm_ai_http.ps1'),'-Path',path,
             '-Method','POST' if body is not None else 'GET']
    result=subprocess.run(command,input=json.dumps(body) if body is not None else '',
                          capture_output=True,text=True,encoding='utf-8',timeout=180,check=False)
    if result.returncode:
        raise RuntimeError('Provider transport failed at '+path+': '+result.stderr.strip()[:600])
    return json.loads(result.stdout)


def append_event(event):
    with LOCK:
        with (OUT/'attempt_ledger.jsonl').open('a',encoding='utf-8') as stream:
            stream.write(json.dumps(event,separators=(',',':'))+'\n')


def validate_response(response, model_id):
    if response.get('model')!=model_id or int(response.get('prediction_length',-1))!=365:
        raise ValueError('Model identity or returned horizon differs from request.')
    outputs=response.get('outputs',[])
    if len(outputs)!=1:raise ValueError('Expected exactly one forecast item.')
    output=outputs[0]
    mean=np.asarray(output.get('mean',[]),float).reshape(-1)
    if len(mean)!=365 or not np.isfinite(mean).all():raise ValueError('Incomplete or nonfinite point forecast.')
    q={float(x['level']):np.asarray(x['values'],float).reshape(-1) for x in output.get('quantile_predictions',[])}
    for level in [.05,.95]:
        if level not in q or len(q[level])!=365 or not np.isfinite(q[level]).all():
            raise ValueError('Missing, incomplete or nonfinite interval bounds.')
    if (q[.05]>q[.95]).any():raise ValueError('Reversed 90-percent bounds.')
    reported=output.get('input_points',response.get('input_points'))
    if reported is not None and int(reported)!=730:raise ValueError('Reported input count differs from 730.')
    truncation=output.get('truncated_from',response.get('truncated_from'))
    if truncation not in [None,0]:raise ValueError('Provider reports truncation.')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--limit',type=int,default=None)
    parser.add_argument('--retry-failed',action='store_true')
    args=parser.parse_args()
    key=get_tsfm_api_key()
    if not key:raise RuntimeError('Configured TSFM.ai credential is unavailable.')
    plan=json.loads(PLAN.read_text(encoding='utf-8'))
    plan_hash=hashlib.sha256(PLAN.read_bytes()).hexdigest()
    assert PLAN.with_suffix('.sha256').read_text().strip()==plan_hash
    for path,sha in plan['frozen_input_hashes'].items():
        assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==sha
    cache=ROOT/plan['cache'];cache.mkdir(parents=True,exist_ok=True)
    assert http('/v1/validate',body={},key=key).get('valid') is True
    billing=http('/api/account/billing',key=key)
    catalog={}
    for model,identifier in plan['models'].items():
        response=http('/api/models/'+urllib.parse.quote(identifier,safe=''),key=key)
        detail=response.get('model',response)
        assert detail['id']==identifier and detail.get('status') in ['available','online']
        context=detail.get('max_context_length') or detail.get('context_length')
        horizon=detail.get('max_output_tokens') or detail.get('max_prediction_length') or detail.get('max_output_length')
        assert context is not None and int(context)>=730
        assert horizon is not None and int(horizon)>=365
        assert detail.get('cost_per_request_usd') is not None and float(detail['cost_per_request_usd'])>0
        catalog[model]=detail
    preflight={'captured_utc':datetime.now(UTC).isoformat(),'plan_sha256':plan_hash,'models':catalog,
               'billing':{k:billing.get(k) for k in ['credits_remaining','credits_used']}}
    (OUT/'latest_preflight.json').write_text(json.dumps(preflight,indent=2)+'\n',encoding='utf-8')
    campaign=OUT/'campaign_start.json'
    if not campaign.exists():campaign.write_text(json.dumps(preflight,indent=2)+'\n',encoding='utf-8')
    start=json.loads(campaign.read_text(encoding='utf-8'))
    assert start['plan_sha256']==plan_hash
    starting_balance=int(start['billing']['credits_remaining'])
    starting_used=int(start['billing']['credits_used'] or 0)
    historical_smoke=json.loads((ROOT/'results/raw_api/tsfm_ai_smoke.json').read_text(encoding='utf-8'))
    original_balance=int(historical_smoke['credit_balance_before'])
    cases=pd.read_parquet(OUT/'cases.parquet')
    cases['priority']=cases.role.map({'evaluation':0,'calibration':1})
    cases=cases.sort_values(['evaluation_cutoff','priority','series_id'])
    requests=[]
    for row in cases.to_dict('records'):
        for model,identifier in plan['models'].items():
            payload={'model':identifier,'inputs':[{'start':row['history_start']+'T00:00:00Z',
                     'target':[[float(x)] for x in row['history']],
                     'metadata':{'item_id':row['role']+'|'+row['series_id']+'|'+row['cutoff_date']}}],
                     'parameters':{'prediction_length':365,'frequency':'D','quantile_levels':plan['quantile_levels']},
                     'metadata':{'surface':plan.get('request_surface','icos_interval_calibration'),
                                 'protocol':plan.get('request_protocol','calibration_v1.0'),'plan_sha256':plan_hash}}
            requests.append((row,model,payload,digest(payload)))
    assert len(requests)==plan['request_count']
    ledger_path=OUT/'attempt_ledger.jsonl'
    events=[json.loads(line) for line in ledger_path.read_text(encoding='utf-8').splitlines()] if ledger_path.exists() else []
    begun={e['request_sha256'] for e in events if e['status']=='started'}
    complete={e['request_sha256'] for e in events if e['status']=='success'}
    failures={e['request_sha256'] for e in events if e['status']=='failure'}
    pending=[]
    for request in requests:
        sha=request[3];path=cache/(sha+'.json')
        if path.exists():
            record=json.loads(path.read_text(encoding='utf-8'))
            assert record['plan_sha256']==plan_hash and record['payload_sha256']==sha
            validate_response(record['response'],plan['models'][request[1]])
            continue
        if sha in begun and sha not in failures:
            raise RuntimeError('An unfinished request has uncertain completion; inspect its ledger before resuming.')
        if sha in failures and not args.retry_failed:
            raise RuntimeError('Recorded failed request requires inspection and explicit --retry-failed.')
        count=sum(e['status']=='started' and e['request_sha256']==sha for e in events)
        if count>=2:raise RuntimeError('Per-request two-attempt limit reached.')
        pending.append(request)
    estimated=sum(float(catalog[m]['cost_per_request_usd']) for _,m,_,_ in pending)
    assert estimated<=plan['maximum_estimated_cost_usd']
    (OUT/'request_inventory.json').write_text(json.dumps({'plan_sha256':plan_hash,'total_requests':len(requests),
         'cached':len(requests)-len(pending),'outstanding':len(pending),'estimated_outstanding_cost_usd':estimated},indent=2)+'\n',encoding='utf-8')
    if args.limit is not None:pending=pending[:args.limit]
    def send(request):
        row,model,payload,sha=request
        base={'request_sha256':sha,'role':row['role'],'series_id':row['series_id'],'station_id':row['station_id'],
              'cutoff_date':row['cutoff_date'],'evaluation_cutoff':row['evaluation_cutoff'],'model_key':model}
        append_event({**base,'status':'started','utc':datetime.now(UTC).isoformat()})
        response=None
        try:
            response=http('/v1/forecast',body=payload,key=key)
            validate_response(response,payload['model'])
            record={**base,'plan_sha256':plan_hash,'payload_sha256':sha,'captured_utc':datetime.now(UTC).isoformat(),
                    'model_id':payload['model'],'catalog_model':catalog[model],'response':response}
            temporary=cache/(sha+'.tmp')
            temporary.write_text(json.dumps(record,separators=(',',':'))+'\n',encoding='utf-8')
            temporary.replace(cache/(sha+'.json'))
            append_event({**base,'status':'success','utc':datetime.now(UTC).isoformat(),'response_id':response.get('id')})
            return True
        except Exception as exc:
            detail={**base,'status':'failure','utc':datetime.now(UTC).isoformat(),'error':str(exc),
                    'billing_completion_unknown':True,'response':response}
            (OUT/('failure_'+sha+'.json')).write_text(json.dumps(detail,indent=2)+'\n',encoding='utf-8')
            append_event({k:v for k,v in detail.items() if k!='response'})
            return False
    for offset in range(0,len(pending),4):
        batch=pending[offset:offset+4]
        balance=http('/api/account/billing',key=key)
        remaining=int(balance['credits_remaining']);used=int(balance.get('credits_used') or 0)
        stage_usage=max(0,starting_balance-remaining,used-starting_used)
        global_usage=max(0,original_balance-remaining)
        attempts=sum(json.loads(line)['status']=='started' for line in ledger_path.read_text(encoding='utf-8').splitlines()) if ledger_path.exists() else 0
        reserve=len(batch)*plan['reserved_credits_per_attempt']
        if stage_usage+reserve>plan['extension_credit_cap'] or global_usage+reserve>plan['global_credit_cap'] or remaining<reserve:
            raise RuntimeError('Credit gate reached before sending next batch.')
        if attempts+len(batch)>plan['maximum_forecast_attempts']:raise RuntimeError('Attempt cap reached.')
        with ThreadPoolExecutor(max_workers=4) as executor:
            success=[f.result() for f in as_completed([executor.submit(send,r) for r in batch])]
        after=http('/api/account/billing',key=key)
        state={'captured_utc':datetime.now(UTC).isoformat(),'plan_sha256':plan_hash,
               'credits_remaining':int(after['credits_remaining']),
               'extension_credits_used':max(0,starting_balance-int(after['credits_remaining']),int(after.get('credits_used') or 0)-starting_used),
               'conservative_global_credits_used':max(0,original_balance-int(after['credits_remaining'])),
               'cache_files':len(list(cache.glob('*.json'))),'planned_requests':len(requests),
               'forecast_attempts':attempts+len(batch),'status':'running' if all(success) else 'stopped_after_failure'}
        (OUT/'execution_status.json').write_text(json.dumps(state,indent=2)+'\n',encoding='utf-8')
        print(f"Saved {state['cache_files']}/{len(requests)}; extension credits {state['extension_credits_used']}; balance {state['credits_remaining']}",flush=True)
        if not all(success):raise RuntimeError('Request failure recorded; further batches stopped.')
    if not pending:
        print('All requests already cached; no forecast calls sent.')
    if len(list(cache.glob('*.json')))==plan['request_count']:
        state=json.loads((OUT/'execution_status.json').read_text(encoding='utf-8'))
        state['status']='complete'
        (OUT/'execution_status.json').write_text(json.dumps(state,indent=2)+'\n',encoding='utf-8')


if __name__=='__main__':main()
