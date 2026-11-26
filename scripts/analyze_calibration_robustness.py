"""Execute the frozen offline factorial, donor-budget and distance experiments."""
from functools import lru_cache
import hashlib
import itertools
import json
from pathlib import Path
import re
import numpy as np
import pandas as pd
from co2_tsfm.calibration_robustness import empirical_expansion, haversine_km, station_subsets
from co2_tsfm.interval_calibration import interval_score
from analyze_environmental_capabilities import longest_run
from analyze_interval_calibration import summarize_with_seed

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/calibration_robustness'
PLAN = ROOT / 'configs/calibration_robustness_v1.0.json'
WIN = ['station_id', 'series_id', 'cutoff_date', 'model_key']
METRICS = ['interval_score', 'coverage', 'width', 'longest_miss_run', 'point_mae']
BLOCKS = [(1,30), (31,90), (91,180), (181,365)]


def save(frame, name):
    frame.to_csv(OUT / (name+'.csv'), index=False)
    frame.to_parquet(OUT / (name+'.parquet'), index=False)


def selection_sensitivity(scores):
    # Replicate numbers from different donor pools are not aligned experiments.
    # Summarize selection spread within each window before station aggregation.
    learning=scores[scores.family.eq('learning') & scores.block.eq('year')]
    rows=[]
    for key,g in learning.groupby(WIN+['variant']):
        row=dict(zip(WIN+['variant'],key));row['n_unique_subsets']=len(g)
        for m in METRICS:
            row[m+'_mean']=g[m].mean()
            row[m+'_selection_p05']=g[m].quantile(.05)
            row[m+'_selection_p95']=g[m].quantile(.95)
        rows.append(row)
    return pd.DataFrame(rows)


def write_geographic_donors():
    source=pd.read_parquet(ROOT/'results/interval_calibration/historical_tail_scores.parquet')
    evaluation=pd.read_parquet(ROOT/'results/interval_calibration/contemporaneous_predictions.parquet')
    evaluation=evaluation[evaluation.role.eq('evaluation')][WIN].drop_duplicates()
    distances=pd.read_csv(OUT/'station_distances.csv').set_index(['station_id','donor_station']).distance_km
    groups={}
    for key,h in source.groupby(['evaluation_cutoff','model_key','block']):
        assert (h.target_date<=pd.Timestamp(key[0])).all()
        groups[key]=h.groupby('station_id').target_date.max().to_dict()
    rows=[]
    for key in evaluation.itertuples(index=False,name=None):
        station,series,origin,model=key
        for radius in [0,250,500,1000]:
            for block in range(4):
                h=groups[(origin,model,block)]
                donors=sorted(s for s in h if s!=station and distances.loc[(station,s)]>=radius)
                rows.append({**dict(zip(WIN,key)),'radius_km':radius,'block':block,'donor_stations':'|'.join(donors),
                             'n_donors':len(donors),'minimum_actual_distance_km':min((distances.loc[(station,s)] for s in donors),default=np.nan),
                             'last_historical_observation':str(max((h[s] for s in donors),default=pd.NaT))})
    save(pd.DataFrame(rows),'geographic_donors')


def score(g, offsets):
    y = g.target.to_numpy(float); lower = g.lower.to_numpy(float).copy(); upper = g.upper.to_numpy(float).copy()
    for (lo, hi), (dl, du) in zip(BLOCKS, offsets):
        lower[lo-1:hi] -= dl; upper[lo-1:hi] += du
    observed = np.isfinite(y)
    assert np.all(lower <= g.lower.to_numpy()) and np.all(upper >= g.upper.to_numpy())
    rows = []
    for label, lo, hi in [('year',1,365)] + [(f'{lo}-{hi}',lo,hi) for lo,hi in BLOCKS]:
        ix = np.arange(lo-1,hi); good = observed[ix]; ix = ix[good]
        missed = ((y[lo-1:hi] < lower[lo-1:hi]) | (y[lo-1:hi] > upper[lo-1:hi])) & observed[lo-1:hi]
        rows.append({'block':label, 'interval_score':interval_score(y[ix],lower[ix],upper[ix]).mean(),
                     'coverage':np.mean((y[ix]>=lower[ix]) & (y[ix]<=upper[ix])),
                     'width':np.mean(upper[ix]-lower[ix]), 'longest_miss_run':longest_run(missed),
                     'point_mae':np.mean(abs(g.point.to_numpy()[ix]-y[ix])), 'n_observed':len(ix)})
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    plan = json.loads(PLAN.read_text(encoding='utf-8'))
    ph = hashlib.sha256(PLAN.read_bytes()).hexdigest()
    assert PLAN.with_suffix('.sha256').read_text().strip() == ph
    for f,h in plan['input_hashes'].items(): assert hashlib.sha256((ROOT/f).read_bytes()).hexdigest()==h, f
    historical = pd.read_parquet(ROOT/'results/interval_calibration/historical_tail_scores.parquet')
    raw = pd.read_parquet(ROOT/'results/interval_calibration/contemporaneous_predictions.parquet')
    evaluation = raw[raw.role.eq('evaluation')]
    audit = pd.read_csv(ROOT/'data/derived/dataset_audit.csv').drop_duplicates('station_id')
    coords = {r.station_id:(float(r.latitude), float(re.search(r'[-+]?\d+(?:\.\d+)?',str(r.longitude)).group())) for r in audit.itertuples()}
    assert len(coords)==28 and all(np.isfinite(v).all() for v in coords.values())
    save(pd.DataFrame([{'station_id':a,'donor_station':b,'distance_km':haversine_km(*coords[a],*coords[b])}
                       for a in sorted(coords) for b in sorted(coords)]),'station_distances')
    write_geographic_donors()
    # Within-station weights do not depend on which other stations are selected.
    arrays = {}
    for (origin,model),h in historical.groupby(['evaluation_cutoff','model_key']):
        assert (h.target_date<=pd.Timestamp(origin)).all()
        for block in [-1,0,1,2,3]:
            a = h if block==-1 else h[h.block.eq(block)]
            weights = 1/(a.groupby('station_id').series_id.transform('nunique') *
                         a.groupby(['station_id','series_id']).series_id.transform('size'))
            arrays[(origin,model,block)] = {
                'station':a.station_id.to_numpy(), 'weights':weights.to_numpy(float),
                'lower':a.lower_score.to_numpy(float), 'upper':a.upper_score.to_numpy(float),
                'scale':a.history_iqr.to_numpy(float), 'latest':a.target_date.max()}

    def pool(origin,model,block,station,radius=0):
        a = arrays[(origin,model,block)]
        return tuple(sorted(s for s in set(a['station']) if s!=station and
                            haversine_km(*coords[station],*coords[s])>=radius))

    @lru_cache(maxsize=None)
    def offset(origin,model,block,donors,normalize,asymmetric):
        a = arrays[(origin,model,block)]
        selected = np.isin(a['station'],donors)
        weights = a['weights'][selected]/len(donors)
        assert np.isclose(weights.sum(),1.)
        factor = 1. if normalize else a['scale'][selected]
        return empirical_expansion(a['lower'][selected]*factor,a['upper'][selected]*factor,
                                   weights,asymmetric=asymmetric)

    scores=[]; offsets_log=[]; availability=[]; subsets_log=[]
    for index,(key,g) in enumerate(evaluation.groupby(WIN)):
        station,series,origin,model=key; g=g.sort_values('lead')
        assert len(g)==365
        base=dict(zip(WIN,key)); scale=float(g.history_iqr.iloc[0])
        def emit(family,variant,offsets,**extra):
            scores.extend({**base,'family':family,'variant':variant,**extra,**r} for r in score(g,offsets))
            offsets_log.extend({**base,'family':family,'variant':variant,**extra,'lead_start':lo,'lead_end':hi,
                                'lower_offset':dl,'upper_offset':du}
                               for (lo,hi),(dl,du) in zip(BLOCKS,offsets))
        emit('ablation','raw',[(0.,0.)]*4)
        for norm,blocked,asym in itertools.product([False,True],repeat=3):
            variant=f'n{int(norm)}_b{int(blocked)}_a{int(asym)}'
            values=[]
            for b in range(4):
                block=b if blocked else -1
                donors=pool(origin,model,block,station)
                assert len(donors)>=3
                dl,du=offset(origin,model,block,donors,norm,asym)
                values.append((dl*scale if norm else dl,du*scale if norm else du))
            emit('ablation',variant,values)
        # Same complete-block donor pool and station subsets for both models and all inlets.
        eligible=tuple(sorted(set.intersection(*(set(pool(origin,model,b,station)) for b in range(4)))))
        for count in [3,5,'all']:
            n=len(eligible) if count=='all' else count
            subsets=[eligible] if count=='all' else station_subsets(eligible,n,30,f'20261017|{station}|{origin}|{n}')
            availability.append({**base,'family':'learning','variant':str(count),'eligible':bool(subsets),
                                 'donor_pool_size':len(eligible),'subsets':len(subsets)})
            for rep,donors in enumerate(subsets):
                values=[tuple(v*scale for v in offset(origin,model,b,donors,True,True)) for b in range(4)]
                emit('learning',str(count),values,replicate=rep)
                subsets_log.append({**base,'variant':str(count),'replicate':rep,'donor_station_ids':'|'.join(donors),
                                    'donor_count':len(donors)})
        for radius in plan['geography']['minimum_distances_km']:
            pools=[pool(origin,model,b,station,radius) for b in range(4)]
            valid=all(len(p)>=3 for p in pools)
            availability.append({**base,'family':'distance','variant':str(radius),'eligible':valid,
                                 'minimum_donors_across_blocks':min(map(len,pools))})
            if not valid:continue
            values=[tuple(v*scale for v in offset(origin,model,b,p,True,True)) for b,p in enumerate(pools)]
            emit('distance',str(radius),values)
        if index%36==0: print(f'Scored {index+1}/288 evaluation forecasts',flush=True)
    scores=pd.DataFrame(scores); save(scores,'window_replicate_scores')
    save(pd.DataFrame(offsets_log),'applied_offsets'); save(pd.DataFrame(subsets_log),'donor_subsets')
    availability=pd.DataFrame(availability);save(availability,'availability')
    # Average repeated donor sets BEFORE station aggregation, preserving the inferential unit.
    keys=WIN+['family','variant','block']
    windows=scores.groupby(keys,as_index=False)[METRICS].mean();save(windows,'window_scores')
    station=windows.groupby(['family','variant','model_key','block','station_id'],as_index=False)[METRICS].mean()
    save(station,'station_scores')
    save(summarize_with_seed(station,['family','variant','model_key','block'],METRICS),'summary')
    counts=windows[windows.block.eq('year')].groupby(['family','variant','model_key']).agg(
        windows=('series_id','size'),stations=('station_id','nunique')).reset_index();save(counts,'populations')
    # Raw and registered-full references on exactly the windows admitted by each experiment.
    ablation=windows[windows.family.eq('ablation')]
    comparisons=[]
    distance=windows[windows.family.eq('distance')]
    common=distance.groupby(WIN).variant.nunique()
    common=set(common[common.eq(4)].index)
    for family in ['ablation','learning','distance']:
        for variant,v in windows[windows.family.eq(family)].groupby('variant'):
            for scope in (['available','all_distances_common'] if family=='distance' else ['available']):
                if scope=='all_distances_common':v=v[v[WIN].apply(tuple,axis=1).isin(common)]
                if v.empty:continue
                for ref in ['raw','n1_b1_a1']:
                    pair=v.merge(ablation[ablation.variant.eq(ref)][WIN+['block']+METRICS],
                                 on=WIN+['block'],suffixes=('','_reference'),validate='one_to_one')
                    for m in METRICS:pair['delta_'+m]=pair[m]-pair[m+'_reference']
                    dms=['delta_'+m for m in METRICS]
                    pair=pair.groupby(['station_id','model_key','block'],as_index=False)[METRICS+dms].mean()
                    pair['family']=family;pair['variant']=variant;pair['reference']=ref;pair['scope']=scope
                    comparisons.append(pair)
    paired=pd.concat(comparisons,ignore_index=True);save(paired,'paired_station_scores')
    save(summarize_with_seed(paired,['scope','family','variant','reference','model_key','block'],
                             METRICS+['delta_'+m for m in METRICS]),'paired_summary')
    save(selection_sensitivity(scores),'selection_sensitivity')
    old=pd.read_parquet(ROOT/'results/interval_calibration/window_scores.parquet')
    old=old[old.scope.eq('transfer_population') & old['mode'].eq('transfer')]
    full=ablation[ablation.variant.eq('n1_b1_a1')].merge(old,on=WIN+['block'],suffixes=('','_old'),validate='one_to_one')
    for m in METRICS:np.testing.assert_allclose(full[m],full[m+'_old'],atol=1e-10,rtol=0)
    assert windows.point_mae.notna().all()
    assert np.isclose(paired.delta_point_mae,0).all()
    for f,h in plan['input_hashes'].items():assert hashlib.sha256((ROOT/f).read_bytes()).hexdigest()==h
    qc={'plan_sha256':ph,'input_hashes_unchanged':True,'registered_full_method_reproduced':True,
        'future_observations_excluded':True,'whole_target_station_excluded':True,
        'point_forecasts_unchanged':True,'target_interpolation':False,'provider_requests':0,
        'new_p_values':False,'evaluation_forecasts':288,'subset_replicates_averaged_before_station_aggregation':True}
    (OUT/'quality_checks.json').write_text(json.dumps(qc,indent=2)+'\n',encoding='utf-8')
    print(counts.to_string(index=False))


if __name__=='__main__':main()
