"""Pin the official 2026 L2 release and acquire only the 70 original inlet products."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
import base64
import hashlib
import http.cookiejar
import io
import json
from pathlib import Path
import re
import urllib.parse
import urllib.request
import zipfile
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/external_validation'
DATA=ROOT/'data/external_validation_2025'
PLAN=ROOT/'configs/external_validation_2025_v1.0.json'
RELEASE='https://meta.icos-cp.eu/collections/Xdf0uxgm9JJ0ETJEKF3JFTUY'


def freeze_plan():
    old=json.loads((ROOT/'configs/interval_calibration_v1.0.json').read_text(encoding='utf-8'))
    if PLAN.exists():
        assert PLAN.with_suffix('.sha256').read_text().strip()==hashlib.sha256(PLAN.read_bytes()).hexdigest()
        return
    plan={'id':'independent-calendar-year-2025','created_utc':datetime.now(UTC).isoformat(),
          'status':'secondary_frozen_before_external_case_analysis_and_inference',
          'scope':'separate external temporal validation; primary snapshot and results unchanged',
          'release_uri':RELEASE,'release_doi':'10.18160/CAB2-Y7Z7','release':'L2-2026.1',
          'cohort':'exact 70 inlet labels / 28 stations of original code; no replacements',
          'evaluation_cutoff':'2024-12-31','target_start':'2025-01-01','target_end':'2025-12-31',
          'calibration_cutoff':'2023-12-31','calibration_target_start':'2024-01-01',
          'calibration_target_end':'2024-12-30',
          'horizon_days':365,'context_days':730,'minimum_target_coverage':.9,
          'context_processing':'same context-only IQR and internal interpolation <=7 days as original calibration',
          'hourly_quality':'source CO2 column; verified sentinels masked; N/K invalid flags masked; other nonmissing flags must be O',
          'daily_target':'arithmetic mean of valid hourly values; no target interpolation',
          'models':old['models'],'quantile_levels':old['quantile_levels'],
          'calibration_method':'registered asymmetric IQR-normalized four-block expansion; exclude whole target station',
          'calibration_origin_rule':'fixed 2023-12-31 gives 365 targets ending 2024-12-30; leap-year final day deliberately unused',
          'lead_blocks':old['lead_blocks'],'minimum_donor_window_block_coverage':.8,'minimum_transfer_stations':3,
          'additional_interval_controls':['raw','unnormalized pooled symmetric expansion','unnormalized pooled asymmetric expansion'],
          'point_controls':['Seasonal Naive','Prophet'],'point_control_parameters':'existing causal baseline implementation unchanged',
          'aggregation':'mean windows and inlet heights within physical station; stations equally weighted',
          'metrics':['MAE','RMSE','interval_score','coverage','width','longest_miss_run'],
          'bootstrap_replicates':10000,'seed':20261017,'new_p_values':False,
          'no_tuning_on_2025':True,'provider':'tsfm.ai','global_credit_cap':80000,
          'extension_credit_cap':2000,'maximum_forecast_attempts':300,'reserved_credits_per_attempt':5,
          'cache':'results/raw_api/external_validation_2025',
          'interpretation':'retrospective new-year validation; no claim of exclusion from TSFM pretraining or vintage-real-time data',
          'primary_input_hashes':old['frozen_input_hashes']}
    PLAN.write_text(json.dumps(plan,indent=2)+'\n',encoding='utf-8')
    PLAN.with_suffix('.sha256').write_text(hashlib.sha256(PLAN.read_bytes()).hexdigest()+'\n',encoding='utf-8')


def fetch_json(url):
    with urllib.request.urlopen(urllib.request.Request(url,headers={'Accept':'application/json'}),timeout=45) as r:
        return r.read()


def acquire(member, series):
    name=member['name']; dest=DATA/'raw'/name; meta=DATA/'metadata'/(name+'.json')
    if meta.exists():md=json.loads(meta.read_text(encoding='utf-8'))
    else:
        meta.write_bytes(fetch_json(member['res']));md=json.loads(meta.read_text(encoding='utf-8'))
    expected=base64.urlsafe_b64decode(member['hash']+'='*(-len(member['hash'])%4)).hex()
    if dest.exists() and hashlib.sha256(dest.read_bytes()).hexdigest()==expected:b=dest.read_bytes()
    else:
        opener=urllib.request.build_opener(urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar()))
        response=opener.open(md['accessUrl'],timeout=60);b=response.read()
        if not zipfile.is_zipfile(io.BytesIO(b)):
            # Follow the portal's actual licence acknowledgement link, preserving its cookie.
            html=b.decode('utf-8')
            match=re.search(r'id="downloadBtn"[^>]*href=([^ >]+)',html)
            if not match:raise RuntimeError('No official download acknowledgement link: '+name)
            url=urllib.parse.urljoin(md['accessUrl'],match.group(1).strip('\"\''))
            b=opener.open(url,timeout=60).read()
        assert zipfile.is_zipfile(io.BytesIO(b)), 'Download is not a ZIP: '+name
        assert hashlib.sha256(b).hexdigest()==expected, 'Upstream SHA-256 mismatch: '+name
        dest.write_bytes(b)
    with zipfile.ZipFile(io.BytesIO(b)) as z:
        files=[n for n in z.namelist() if n.endswith('.CO2')]
        assert len(files)==1
        payload=z.read(files[0]);text=payload.decode('utf-8-sig')
    header=[line for line in text.splitlines() if line.startswith('#')]
    schema=[s[1:].strip().split(';') for s in header if s.startswith('#Site;')]
    assert len(schema)==1 and len(schema[0])==22 and schema[0][8]=='co2'
    assert any('MEASUREMENT UNIT' in s and 'umol' in s.lower() for s in header), name
    frame=pd.read_csv(io.StringIO(text),sep=';',comment='#',header=None,names=schema[0],na_values=[])
    station,height=series.rsplit(' ',1)
    assert set(frame.Site)=={station} and np.allclose(frame.SamplingHeight,float(height))
    time=pd.to_datetime(dict(year=frame.Year,month=frame.Month,day=frame.Day,hour=frame.Hour,minute=frame.Minute))
    assert not time.duplicated().any()
    values=pd.to_numeric(frame.co2,errors='coerce')
    sentinel=values.isin([-999.99,-9.99]);bad=frame.Flag.isin(['N','K'])
    assert set(frame.loc[values.notna() & ~sentinel & ~bad,'Flag'])<={'O'}, name
    invalid_nonmissing=int((bad & ~sentinel & values.notna()).sum())
    daily=pd.Series(values.mask(sentinel|bad).to_numpy(),index=time).resample('D').mean()
    record={'series_id':series,'station_id':station,'filename':name,'object_uri':member['res'],
            'access_url':md['accessUrl'],'pid':md.get('pid'),'release_uri':RELEASE,'release_doi':'10.18160/CAB2-Y7Z7',
            'upstream_sha256':expected,'local_sha256':hashlib.sha256(b).hexdigest(),'size_bytes':len(b),
            'acquired_utc':datetime.now(UTC).isoformat(),'first_timestamp':str(time.min()),'last_timestamp':str(time.max()),
            'hourly_rows':len(frame),'sentinel_rows':int(sentinel.sum()),'invalid_flag_nonmissing':invalid_nonmissing,
            'schema':'|'.join(schema[0]),'header':'\n'.join(header),'metadata_path':meta.relative_to(ROOT).as_posix(),
            'local_path':dest.relative_to(ROOT).as_posix(),'references':json.dumps(md.get('references'),ensure_ascii=False)}
    return record,pd.DataFrame({'series_id':series,'station_id':station,'date':daily.index,'co2_umol_mol':daily.values})


def main():
    OUT.mkdir(parents=True,exist_ok=True);(DATA/'raw').mkdir(parents=True,exist_ok=True);(DATA/'metadata').mkdir(exist_ok=True)
    freeze_plan()
    provenance_path=DATA/'UPSTREAM_SOURCE.json'
    if provenance_path.exists() and (OUT/'source_manifest.parquet').exists() and (OUT/'daily_series.parquet').exists():
        previous=json.loads(provenance_path.read_text(encoding='utf-8'))
        assert previous['release_uri']==RELEASE and len(previous['products'])==70
        for item in previous['products']:
            assert hashlib.sha256((ROOT/item['local_path']).read_bytes()).hexdigest()==item['local_sha256']
        print('Pinned external acquisition already complete; 70 upstream hashes verified; no files changed.')
        return
    release=OUT/'release_2026_metadata.json'
    if not release.exists():release.write_bytes(fetch_json(RELEASE))
    md=json.loads(release.read_text(encoding='utf-8'));assert md['doi']=='10.18160/CAB2-Y7Z7'
    names={m['name']:m for m in md['members']}
    cohort=pd.read_csv(ROOT/'data/derived/primary_cohort.csv')
    tasks=[]
    for r in cohort.itertuples():
        name=f'ICOS_ATC_L2_L2-2026.1_{r.station_id}_{r.sampling_height}_CTS_CO2.zip'
        assert name in names, 'Missing original inlet in release: '+name
        tasks.append((names[name],r.station_height_label))
    records=[];daily=[]
    with ThreadPoolExecutor(max_workers=4) as executor:
        futures=[executor.submit(acquire,*t) for t in tasks]
        for f in as_completed(futures):
            rec,d=f.result();records.append(rec);daily.append(d)
            if len(records)%10==0:print(f'Acquired and audited {len(records)}/70',flush=True)
    manifest=pd.DataFrame(records).sort_values('series_id')
    manifest.to_parquet(OUT/'source_manifest.parquet',index=False);manifest.to_csv(OUT/'source_manifest.csv',index=False)
    pd.concat(daily,ignore_index=True).sort_values(['series_id','date']).to_parquet(OUT/'daily_series.parquet',index=False)
    provenance={'release_uri':RELEASE,'doi':md['doi'],'release_metadata_sha256':hashlib.sha256(release.read_bytes()).hexdigest(),
                'acquired_utc':datetime.now(UTC).isoformat(),'source_files':70,'bytes':int(manifest.size_bytes.sum()),
                'licence':'CC BY 4.0; original product references and headers retained',
                'products':manifest.drop(columns=['header','references']).to_dict(orient='records')}
    (DATA/'UPSTREAM_SOURCE.json').write_text(json.dumps(provenance,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in provenance.items() if k!='products'},indent=2))


if __name__=='__main__':main()
