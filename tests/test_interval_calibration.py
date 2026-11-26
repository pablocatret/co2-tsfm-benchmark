"""Temporal separation, station exclusion, weighting and frozen-plan checks."""
import hashlib
import json
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

from co2_tsfm.interval_calibration import expansion_offsets, interval_score, weighted_quantile

ROOT = Path(__file__).resolve().parents[1]


class IntervalCalibrationTests(unittest.TestCase):
    def frame(self):
        return pd.DataFrame([
            {'station_id': station, 'series_id': station + '_10',
             'target_date': pd.Timestamp('2020-01-01'),
             'lower_score': float(i), 'upper_score': float(2 * i)}
            for i, station in enumerate(['A', 'B', 'C', 'D'], 1)
        ])

    def offsets(self, frame):
        return expansion_offsets(frame, target_station='A', mode='transfer', cutoff='2020-01-01')

    def test_future_extreme_does_not_change_offsets(self):
        frame = self.frame()
        extreme = frame.copy()
        extreme['target_date'] = pd.Timestamp('2020-01-02')
        extreme[['lower_score', 'upper_score']] = 1e99
        self.assertEqual(self.offsets(frame), self.offsets(pd.concat([frame, extreme])))

    def test_all_target_station_heights_are_excluded(self):
        frame = self.frame()
        more_heights = frame[frame.station_id.eq('A')].copy()
        more_heights['series_id'] = 'A_200'
        more_heights[['lower_score', 'upper_score']] = 1e99
        self.assertEqual(self.offsets(frame), self.offsets(pd.concat([frame, more_heights])))
        self.assertEqual(self.offsets(frame)['donor_stations'], ['B', 'C', 'D'])

    def test_no_fallback_when_donor_pool_is_insufficient(self):
        frame = self.frame()
        self.assertIsNone(self.offsets(frame[frame.station_id.ne('D')]))
        self.assertIsNone(expansion_offsets(frame, target_station='E', mode='local', cutoff='2020-01-01'))

    def test_station_weight_is_not_proportional_to_number_of_rows(self):
        # One high-error day at C retains one third of donor mass despite
        # 100 observed rows at B. An unweighted quantile would return zero.
        frame = self.frame()
        frame[['lower_score', 'upper_score']] = 0.
        frame.loc[frame.station_id.eq('C'), ['lower_score', 'upper_score']] = 10.
        many = pd.concat([frame, *[frame[frame.station_id.eq('B')]] * 100])
        self.assertEqual(self.offsets(many)['lower'], 10.)
        self.assertEqual(self.offsets(many)['upper'], 10.)

    def test_weighted_quantile_and_interval_score(self):
        self.assertEqual(weighted_quantile([0, 10], [.96, .04], .95), 0.)
        self.assertEqual(weighted_quantile([0, 10], [.94, .06], .95), 10.)
        np.testing.assert_allclose(interval_score([.5, 2], [0, 0], [1, 1]), [1, 21])
        with self.assertRaises(ValueError):
            interval_score([0], [2], [1])

    def test_plan_and_primary_inputs_remain_frozen(self):
        plan_path = ROOT / 'configs/interval_calibration_v1.0.json'
        self.assertEqual(hashlib.sha256(plan_path.read_bytes()).hexdigest(),
                         '4b3a486e6e9a67ffa274cb50e5716beece5e21459ac2fbb79d85be85ada9c43d')
        plan = json.loads(plan_path.read_text(encoding='utf-8'))
        for path, expected in plan['frozen_input_hashes'].items():
            self.assertEqual(hashlib.sha256((ROOT / path).read_bytes()).hexdigest(), expected, path)


if __name__ == '__main__':
    unittest.main()
