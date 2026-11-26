"""Checks of versioned numerical corrections and publication-unit consistency."""
import hashlib
import json
import re
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from co2_tsfm.causal import prepare_context

OUT=ROOT/'results/revision_20261016'


class ScientificRevisionTests(unittest.TestCase):
    def test_original_forecasts_protocol_and_contrasts_unchanged(self):
        m=json.loads((OUT/'analysis_metadata.json').read_text())
        for path,expected in m['frozen_inputs'].items():
            self.assertEqual(hashlib.sha256((ROOT/path).read_bytes()).hexdigest(),expected,path)

    def test_raw_response_mapping_is_exact_and_complete(self):
        d=pd.read_csv(OUT/'raw_response_verification.csv')
        self.assertEqual(len(d),567)
        self.assertEqual(d.max_quantile_extraction_difference.max(),0)
        self.assertEqual(d.max_point_extraction_difference.max(),0)
        self.assertTrue(d.input_points.eq(730).all())
        self.assertTrue(d.truncated_from.isna().all())

    def test_s4_has_all_experiments_models_horizons_and_percent_units(self):
        d=pd.read_csv(ROOT/'manuscript/supplementary_data/submission_files/Table_S4.csv')
        self.assertEqual(len(d),64)
        self.assertEqual(set(d.horizon_days),{7,30,90,365})
        self.assertEqual(d.groupby(['experiment','horizon_days']).size().tolist(),[8]*8)
        np.testing.assert_allclose(d.mean_station_smape_percent,100*d.mean_station_smape_proportion)

    def test_ets_refits_are_complete_converged_and_targets_unmodified(self):
        d=pd.read_csv(OUT/'ets_optimizer_diagnostics.csv')
        self.assertEqual(len(d),189)
        self.assertTrue(d.converged.all())
        n=pd.read_parquet(OUT/'ets_conditioned_predictions.parquet')
        old=pd.read_parquet(ROOT/'results/predictions/causal_baselines.parquet')
        old=old[old.model.eq('ETS')].copy();old.cutoff_date=old.cutoff_date.astype(str)
        keys=['experiment','series_id','cutoff_date','lead_day']
        a=n.merge(old[keys+['actual']],on=keys,validate='one_to_one')
        self.assertEqual(len(a),189*365)
        np.testing.assert_allclose(a.target,a.actual,equal_nan=True)

    def test_primary_changes_are_confined_to_ets(self):
        n=pd.read_csv(OUT/'corrected_primary_summary.csv')
        old=pd.read_parquet(ROOT/'results/statistics/paper_station_level_summary.parquet')
        key=['experiment','horizon_days','method']
        d=n[~n.method.eq('ETS')].merge(old,on=key,validate='one_to_one',suffixes=('_new','_old'))
        for c in ['mean_station_mae','mean_station_rmse','mean_station_mase','mean_station_smape']:
            np.testing.assert_allclose(d[c+'_new'],d[c+'_old'],rtol=0,atol=1e-14)

    def test_latex_table_1_matches_corrected_source(self):
        source=pd.read_csv(OUT/'corrected_primary_summary.csv')
        t=(ROOT/'manuscript/manuscript_ems.tex').read_text()
        t=t[t.index(r'\label{tab:1}'):t.index(r'\manuscriptfigure{figure_02')]
        exp=None;n=0
        names={'Chronos-2':'chronos_2','TimesFM 2.5':'timesfm_2_5','Sundial':'sundial'}
        for line in t.splitlines():
            if 'Terminal, 20 stations' in line:exp='terminal_year'
            if 'Seasonal rolling, 15 stations' in line:exp='seasonal_rolling'
            if ' & ' not in line or '(' not in line or line.startswith('Method'):continue
            cells=[s.strip() for s in line.rstrip('\\').split('&')]
            if cells[0] not in [*names,'Prophet','Seasonal Naive','Seasonal + Drift','ETS','Naive']:continue
            r=source[source.experiment.eq(exp)&source.horizon_days.eq(365)&source.method.eq(names.get(cells[0],cells[0]))].iloc[0]
            self.assertAlmostEqual(float(cells[1].split()[0]),r.mean_station_mae,places=3)
            self.assertAlmostEqual(float(cells[5]),r.mean_station_smape_percent,places=3)
            n+=1
        self.assertEqual(n,16)

    def test_hybrid_plan_and_complete_forecast_grid(self):
        folder=ROOT/'results/prophet_tsfm_hybrids'
        plan=json.loads((folder/'analysis_plan.json').read_text(encoding='utf-8'))
        self.assertFalse(plan['weights_tuned_on_targets'])
        self.assertEqual(plan['new_provider_calls'],0)
        d=pd.read_parquet(folder/'predictions.parquet')
        self.assertEqual(len(d),189*365*3)
        self.assertEqual(d.model_key.nunique(),3)

    def test_future_extremes_do_not_change_history_preparation(self):
        history=np.linspace(410,420,730).tolist();history[200]=None
        first=history+[0.]*365;second=history+[1e12]*365
        self.assertEqual(prepare_context(first[:730],max_gap=7,filter_iqr_outliers=True),
                         prepare_context(second[:730],max_gap=7,filter_iqr_outliers=True))

    def test_144_corrected_contrasts_have_valid_global_holm_adjustment(self):
        d=pd.read_csv(OUT/'corrected_primary_paired_contrasts.csv')
        self.assertEqual(len(d),144)
        p=d.sort_values('paired_sign_flip_p_two_sided')
        self.assertTrue((d.p_holm_global+1e-14>=d.paired_sign_flip_p_two_sided).all())
        self.assertTrue((np.diff(p.p_holm_global)>=-1e-14).all())


if __name__=='__main__':unittest.main(verbosity=2)
