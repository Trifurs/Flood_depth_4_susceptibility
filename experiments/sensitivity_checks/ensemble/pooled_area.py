"""Compute pooled area coverage for each model and the mean-percentile ensemble.

After running the European family benchmarks, supply the repository root,
the experiment output containing next/, and a fresh results directory.
"""
import argparse
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('repository', type=Path)
    parser.add_argument('experiment', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    os.environ['FLOOD_NEXT'] = str(args.experiment.resolve() / 'next')
    sys.path.insert(0, str(args.repository.resolve() / 'experiments/europe'))
    from family_results import D, names, inputs, get, sampling, cutoffs, choose

    test, n_reference, records, rows = sampling()
    baseline = np.load(D / 'rank13.npz')
    assert np.array_equal(test[:n_reference], baseline['test'])
    assert list(baseline['names']) == names
    events = pd.read_csv(args.experiment / 'next/qa/test_ids.csv').sort_values('e')
    den = np.bincount(records.e, weights=records.a)
    assert events.event_id.is_unique
    np.testing.assert_array_equal(events.e.to_numpy(), np.arange(len(den)))
    # The original grid diagnostics are optional in the processed distribution.
    diagnostic = D.parent / 'diagnostic_test.csv'
    if diagnostic.is_file():
        areas = pd.read_csv(diagnostic).query('scale_m == 500').set_index('event_id').a
        np.testing.assert_allclose(den, areas.loc[events.event_id].to_numpy(), rtol=1.e-6)
    out = pd.DataFrame({'event_id': events.event_id.to_numpy(), 'flooded_area_m2': den})
    results = []
    avg = np.zeros(len(test), dtype=np.float64)

    def coverage(name, prediction):
        q = prediction.astype('f4')
        cut = next(cutoffs(q[:n_reference], np.ones(n_reference, 'u1'), [0.1]))
        hits = choose(q[rows], cut)
        num = np.bincount(records.e, weights=hits * records.a)
        out[name + '_covered_area_m2'] = num
        pooled = 100 * num.sum() / den.sum()
        results.append((name, pooled, cut['threshold'], cut['tie_fraction']))
        return pooled

    for i, name in enumerate(names):
        score = sum(get(np.load(inputs(name, sd)))['Bal'].astype('f8') / 3
                    for sd in (17, 43, 71))
        ref = np.sort(score[:n_reference])
        # Midrank percentiles against the same one-location-per-block reference.
        pct = (np.searchsorted(ref, score, 'left') +
               np.searchsorted(ref, score, 'right')) * (50 / n_reference)
        np.testing.assert_allclose(pct[:n_reference].astype('f4'), baseline['score'][i],
                                   rtol=1.e-6)
        avg += pct / len(names)
        pooled = coverage(name, score)
        previous = pd.read_csv(D / (name.replace('/', '_') + '_ensemble.csv'))
        original = previous.query("scope=='all' and target=='area' and score=='Bal'")
        np.testing.assert_allclose(pooled, original.pooled.item(), rtol=1.e-7)
    coverage('Mean_percentile', avg)
    report = pd.DataFrame(results, columns=['model', 'pooled_area_coverage_pct',
                                            'threshold', 'tie_fraction'])
    args.output.mkdir(exist_ok=True, parents=True)
    report.to_csv(args.output / 'ensemble_area_summary.csv', index=False)
    out.to_csv(args.output / 'ensemble_area_by_event.csv', index=False)
    print(report.to_string(index=False))


if __name__ == '__main__':
    main()
