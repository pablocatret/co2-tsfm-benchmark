import hashlib
import json
from pathlib import Path
import unittest
import numpy as np
import pandas as pd
from co2_tsfm.calibration_robustness import empirical_expansion, haversine_km, station_subsets

ROOT=Path(__file__).resolve().parents[1]


class CalibrationRobustnessTests(unittest.TestCase):
    def test_geographic_distance_and_symmetry(self):
        self.assertAlmostEqual(haversine_km(0,0,0,0),0)
        self.assertAlmostEqual(haversine_km(0,0,0,1),111.19508,places=4)
        self.assertAlmostEqual(haversine_km(56,13,65,24),haversine_km(65,24,56,13))

    def test_unique_reproducible_station_subsets(self):
        stations=[str(i) for i in range(10)]
        first=station_subsets(stations,3,30,'fixed-origin')
        self.assertEqual(first,station_subsets(stations[::-1],3,30,'fixed-origin'))
        self.assertEqual(len(first),30)
        self.assertEqual(len(set(first)),30)
        self.assertTrue(all(len(set(s))==3 for s in first))
        self.assertEqual(station_subsets(['a','b'],3,30,'x'),[])
        self.assertEqual(station_subsets(['b','a'],2,30,'x'),[('a','b')])

    def test_symmetric_control_and_tail_expansion(self):
        lo=np.array([0.,0.,10.]);hi=np.array([0.,0.,0.]);w=np.array([.5,.46,.04])
        self.assertEqual(empirical_expansion(lo,hi,w,asymmetric=False),(0.,0.))
        w=np.array([.5,.44,.06])
        self.assertEqual(empirical_expansion(lo,hi,w,asymmetric=True),(10.,0.))

    def test_factorial_full_method_matches_archived_calibration(self):
        a=pd.read_parquet(ROOT/'results/calibration_robustness/window_scores.parquet')
        a=a[a.family.eq('ablation') & a.variant.eq('n1_b1_a1')]
        b=pd.read_parquet(ROOT/'results/interval_calibration/window_scores.parquet')
        b=b[b.scope.eq('transfer_population') & b['mode'].eq('transfer')]
        key=['station_id','series_id','cutoff_date','model_key','block']
        p=a.merge(b,on=key,suffixes=('_new','_old'),validate='one_to_one')
        self.assertEqual(len(p),144*2*5)
        for m in ['coverage','width','interval_score','point_mae']:
            np.testing.assert_allclose(p[m+'_new'],p[m+'_old'],atol=1e-10,rtol=0)

    def test_geographic_donors_exclude_station_and_neighbours(self):
        d=pd.read_csv(ROOT/'results/calibration_robustness/geographic_donors.csv').fillna({'donor_stations':''})
        for r in d.itertuples():
            self.assertNotIn(r.station_id,r.donor_stations.split('|'))
            if r.n_donors:self.assertGreaterEqual(r.minimum_actual_distance_km+1e-9,r.radius_km)
            if r.n_donors:self.assertLessEqual(pd.Timestamp(r.last_historical_observation),pd.Timestamp(r.cutoff_date))

    def test_frozen_design_and_inputs(self):
        p=ROOT/'configs/calibration_robustness_v1.0.json'
        self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(),'f086c5d73af2147bae760f0539cbe0a350df1c555213f6f2b9539d3c63ab4137')
        for f,h in json.loads(p.read_text(encoding='utf-8'))['input_hashes'].items():
            self.assertEqual(hashlib.sha256((ROOT/f).read_bytes()).hexdigest(),h)


class ExternalValidationTests(unittest.TestCase):
    def test_external_year_is_disjoint_and_history_ends_before_targets(self):
        c=pd.read_parquet(ROOT/'results/external_validation/cases.parquet')
        evaluated=c[c.role.eq('evaluation')]
        self.assertEqual(len(evaluated),40)
        self.assertEqual(evaluated.station_id.nunique(),20)
        self.assertTrue(evaluated.target_start.eq('2025-01-01').all())
        self.assertTrue(evaluated.target_end.eq('2025-12-31').all())
        self.assertTrue(c[c.role.eq('calibration')].target_end.eq('2024-12-30').all())
        self.assertTrue(c.history.map(len).eq(730).all())
        self.assertTrue((pd.to_datetime(c.cutoff_date)<pd.to_datetime(c.target_start)).all())
        original=pd.read_parquet(ROOT/'results/interval_calibration/contemporaneous_predictions.parquet')
        self.assertLess(original.target_date.max(),pd.Timestamp('2025-01-01'))

    def test_external_sources_match_official_hashes(self):
        d=pd.read_parquet(ROOT/'results/external_validation/source_manifest.parquet')
        self.assertEqual(len(d),70)
        self.assertEqual(d.station_id.nunique(),28)
        self.assertEqual(d.filename.nunique(),70)
        for r in d.itertuples():
            self.assertEqual(r.upstream_sha256,r.local_sha256)
            self.assertEqual(hashlib.sha256((ROOT/r.local_path).read_bytes()).hexdigest(),r.local_sha256)

    def test_external_requests_complete_and_not_duplicated(self):
        out=ROOT/'results/external_validation'
        audit=pd.read_csv(out/'response_audit.csv')
        self.assertEqual(len(audit),158)
        self.assertEqual(audit.response_id.nunique(),158)
        self.assertTrue(audit.returned_horizon.eq(365).all())
        self.assertTrue(audit.context_points_reported.eq(730).all())
        self.assertTrue(audit.truncation_reported.isna().all())
        events=[json.loads(s) for s in (out/'attempt_ledger.jsonl').read_text(encoding='utf-8').splitlines()]
        started=[e['request_sha256'] for e in events if e['status']=='started']
        self.assertEqual(len(started),len(set(started)))
        self.assertEqual(sum(e['status']=='success' for e in events),158)
        self.assertEqual(sum(e['status']=='failure' for e in events),0)

    def test_external_calibration_does_not_change_point_errors(self):
        d=pd.read_csv(ROOT/'results/external_validation/paired_station_effects.csv')
        np.testing.assert_array_equal(d.delta_point_mae,np.zeros(len(d)))
        plan=ROOT/'configs/external_validation_2025_execution_v1.0.json'
        self.assertEqual(hashlib.sha256(plan.read_bytes()).hexdigest(),plan.with_suffix('.sha256').read_text().strip())
        for p,h in json.loads(plan.read_text(encoding='utf-8'))['frozen_input_hashes'].items():
            self.assertEqual(hashlib.sha256((ROOT/p).read_bytes()).hexdigest(),h)


if __name__=='__main__':unittest.main()
