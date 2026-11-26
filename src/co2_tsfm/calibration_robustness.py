"""Pure helpers for calibration controls and donor selection."""
import hashlib
import itertools
import math
import numpy as np
from .interval_calibration import weighted_quantile


def haversine_km(lat1, lon1, lat2, lon2):
    a, b = np.deg2rad([lat1, lon1]), np.deg2rad([lat2, lon2])
    v = np.sin((b[0]-a[0])/2)**2 + np.cos(a[0])*np.cos(b[0])*np.sin((b[1]-a[1])/2)**2
    return float(2 * 6371.0088 * np.arcsin(np.sqrt(np.clip(v, 0, 1))))


def station_subsets(stations, count, maximum, identity):
    stations = tuple(sorted(set(stations)))
    if count > len(stations):
        return []
    if math.comb(len(stations), count) <= maximum:
        return list(itertools.combinations(stations, count))
    seed = int.from_bytes(hashlib.sha256(identity.encode()).digest()[:8], 'big')
    rng = np.random.default_rng(seed)
    found = set()
    while len(found) < maximum:
        found.add(tuple(sorted(rng.choice(stations, count, replace=False).tolist())))
    return sorted(found)


def empirical_expansion(lower_scores, upper_scores, weights, *, asymmetric):
    if asymmetric:
        return (weighted_quantile(lower_scores, weights, .95),
                weighted_quantile(upper_scores, weights, .95))
    value = weighted_quantile(np.maximum(lower_scores, upper_scores), weights, .90)
    return value, value
