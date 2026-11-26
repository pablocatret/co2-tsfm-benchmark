"""Freeze secondary robustness questions before scoring their variants."""
from datetime import UTC, datetime
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / 'configs/calibration_robustness_v1.0.json'


def main():
    files = ['configs/interval_calibration_v1.0.json',
             'results/interval_calibration/contemporaneous_predictions.parquet',
             'results/interval_calibration/historical_tail_scores.parquet',
             'results/interval_calibration/window_scores.parquet',
             'data/derived/dataset_audit.csv', 'configs/protocol_v1.1.yaml']
    hashes = {f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in files}
    if PLAN.exists():
        old = json.loads(PLAN.read_text(encoding='utf-8'))
        assert old['input_hashes'] == hashes
        assert PLAN.with_suffix('.sha256').read_text().strip() == hashlib.sha256(PLAN.read_bytes()).hexdigest()
        print('Existing robustness plan verified; unchanged.')
        return
    plan = {
        'id': 'historical-calibration-robustness', 'version': '1.0',
        'created_utc': datetime.now(UTC).isoformat(),
        'status': 'secondary_specified_before_variant_results',
        'original_calibration_results_already_examined': True,
        'models': ['chronos_2', 'sundial'], 'population': '144 original rolling windows; 15 stations',
        'interval': .90, 'lead_blocks': [[1, 30], [31, 90], [91, 180], [181, 365]],
        'ablations': {
            'design': 'full 2 x 2 x 2 factorial; all 8 variants retained',
            'factors': ['context_IQR_normalization', 'separate_lead_blocks', 'asymmetric_tails'],
            'symmetric_rule': 'weighted empirical 90th percentile of max(lower-y, y-upper, 0)',
            'asymmetric_rule': 'weighted empirical 95th percentile of each nonnegative tail error',
            'weights': 'equal donor station; equal inlet within station; equal observed day within inlet',
            'donors': 'exclude entire target station; same archived historical score rows',
            'minimum_stations': 3,
            'selection': 'no variant chosen by evaluation score; retain registered full method',
        },
        'learning_curve': {
            'donor_counts': [3, 5, 'all'], 'maximum_unique_subsets': 30,
            'sampling': 'uniform unique station subsets without replacement; deterministic SHA-256 seed',
            'pool': 'intersection of eligible stations across all four historical lead blocks',
            'subsets': 'shared across models, inlet heights and lead blocks at each target station and origin',
            'aggregation': 'mean subset scores within window before physical-station aggregation',
            'uncertainty': 'station bootstrap after subset averaging; subset spread reported separately',
        },
        'geography': {
            'minimum_distances_km': [0, 250, 500, 1000],
            'distance': 'great-circle haversine, Earth radius 6371.0088 km',
            'coordinates': 'archived dataset audit; signed numeric longitude as in existing station map',
            'eligibility': 'at least 3 donor stations in every lead block; all heights excluded by station code',
            'comparison': 'raw, original full calibration and distant-donor calibration on identical eligible windows per distance',
            'additional_common_set': 'intersection of windows eligible at all specified distances',
            'no_fallback': True,
        },
        'metrics': ['interval_score', 'coverage', 'width', 'longest_miss_run', 'point_mae'],
        'score_targets': 'identical observed future targets; never interpolated',
        'summary_unit': 'physical station after averaging inlet heights and origins',
        'bootstrap_replicates': 10000, 'seed': 20261017, 'new_p_values': False,
        'provider_requests': 0, 'input_hashes': hashes,
        'external_validation': {
            'stage': 'feasibility and provenance audit first; separate prospective specification before scoring',
            'primary_snapshot_unchanged': True,
        },
    }
    PLAN.write_text(json.dumps(plan, indent=2) + '\n', encoding='utf-8')
    digest = hashlib.sha256(PLAN.read_bytes()).hexdigest()
    PLAN.with_suffix('.sha256').write_text(digest + '\n', encoding='utf-8')
    print(digest)


if __name__ == '__main__':
    main()
