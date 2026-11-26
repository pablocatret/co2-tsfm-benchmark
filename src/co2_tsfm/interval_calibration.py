"""Historical one-sided interval expansion with station-balanced empirical tails.

This is empirical calibration, not an exchangeability-based coverage guarantee.
"""
from __future__ import annotations
import numpy as np


def weighted_quantile(values, weights, probability):
    x, w = np.asarray(values, float), np.asarray(weights, float)
    if x.ndim != 1 or x.size == 0 or w.shape != x.shape:
        raise ValueError('Nonempty, aligned vectors are required.')
    if not np.isfinite(x).all() or not np.isfinite(w).all() or (w <= 0).any():
        raise ValueError('Values must be finite and weights positive.')
    if not 0 < probability <= 1:
        raise ValueError('Probability must belong to (0, 1].')
    order = np.argsort(x, kind='stable')
    cumulative = np.cumsum(w[order])/w.sum()
    index = min(np.searchsorted(cumulative, probability, side='left'), len(x)-1)
    return float(x[order[index]])


def expansion_offsets(frame, *, target_station, mode, cutoff, min_stations=3):
    """Input rows contain historical lower/upper scores and their source IDs.

    Give each donor station equal mass, each series equal mass within a station,
    and each observed day equal mass within a series. No target errors are read.
    """
    if mode not in {'local', 'transfer'}:
        raise ValueError('Unknown calibration mode.')
    historical=frame[frame.target_date.to_numpy(dtype='datetime64[ns]') <= np.datetime64(cutoff,'ns')]
    selected = historical[historical.station_id.eq(target_station) if mode == 'local'
                          else historical.station_id.ne(target_station)].copy()
    n_stations = selected.station_id.nunique()
    required = 1 if mode == 'local' else min_stations
    if n_stations < required:
        return None
    n_series = selected.groupby('station_id').series_id.transform('nunique')
    n_days = selected.groupby(['station_id','series_id']).series_id.transform('size')
    weights = 1/(n_stations*n_series*n_days)
    assert np.isclose(weights.sum(), 1.)
    if mode == 'transfer':
        assert target_station not in set(selected.station_id)
    return {'lower':weighted_quantile(selected.lower_score, weights, .95),
            'upper':weighted_quantile(selected.upper_score, weights, .95),
            'donor_stations':sorted(selected.station_id.unique().tolist()),
            'n_donor_stations':n_stations,
            'n_donor_series':selected[['station_id','series_id']].drop_duplicates().shape[0],
            'n_donor_days':len(selected)}


def interval_score(y, lower, upper, alpha=.1):
    y, lower, upper = np.asarray(y,float), np.asarray(lower,float), np.asarray(upper,float)
    if (lower > upper).any():
        raise ValueError('Reversed interval bounds.')
    return upper-lower + (2/alpha)*(lower-y)*(y<lower) + (2/alpha)*(y-upper)*(y>upper)
