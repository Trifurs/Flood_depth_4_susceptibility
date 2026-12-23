"""Reproduce the paired comparisons and pointwise 95% basin bootstrap intervals."""
from pathlib import Path
import argparse
import pandas as pd
import numpy as np

DRAWS = 20_000
SEED = 20261221
METRICS = ['depth_m', 'area_ha', 'volume_m3']
KEYS = ['unit', 'basin', 'p_band']


def add_measures(t):
    d = t.copy()
    d['depth_m'] = d.volume_m3 / d.area_m2
    d['area_ha'] = d.area_m2 / d.records / 1e4
    d['volume_m3'] = d.volume_m3 / d.records
    return d[METRICS]


def prepare(data, src, model, pooled):
    d = pd.read_csv(data / f'{src}_{model}.csv.gz', float_precision='round_trip')
    assert (d[['area_m2', 'records', 'volume_m3']] > 0).all().all()
    overall = d.groupby('d_quintile')[['area_m2', 'records', 'volume_m3']].sum()
    pooled.append(add_measures(overall).assign(source=src, model=model).reset_index())
    if src.startswith('rp100'):
        d = d[d.basin != 0] # no paired comparisons for unmapped cells
    t = add_measures(d.set_index(KEYS + ['d_quintile'])).unstack('d_quintile')
    paired = pd.concat([t.xs(k, axis=1, level=1).add_suffix(f'_q{k}') for k in [1, 5]], axis=1).dropna()
    for v in METRICS:
        paired[v + '_delta'] = paired[v + '_q5'] - paired[v + '_q1']
    return paired


def bootstrap(g):
    groups, ix = np.unique(g.index.get_level_values('basin'), return_inverse=True)
    n = len(groups)
    total = np.array([np.bincount(ix, weights=x, minlength=n) for x in g.to_numpy().T])
    nt = np.bincount(ix, minlength=n)
    rng = np.random.default_rng(SEED)
    means = []
    for start in range(0, DRAWS, 1000):
        draws = min(1000, DRAWS - start)
        ri = rng.integers(n, size=(draws, n), dtype='i4')
        c = np.bincount((ri + n * np.arange(draws, dtype='i4')[:, None]).ravel(), minlength=draws * n).reshape(draws, n)
        denom = np.einsum('ij,j->i', c, nt, optimize=False)
        means.append(np.einsum('ij,kj->ik', c, total, optimize=False) / denom[:, None])
    return pd.DataFrame(np.quantile(np.vstack(means), [.025, .975], axis=0), columns=g.columns)


def summarize(paired, src, model, scope, rows, records):
    g = paired.groupby(level=['unit', 'basin']).mean()
    g['comparisons'] = paired.groupby(level=['unit', 'basin']).size()
    records.append(g.assign(source=src, model=model, scope=scope).reset_index())
    ci = bootstrap(g[[m + '_delta' for m in METRICS]])
    for m in METRICS:
        x = g[m + '_delta']
        rows.append(dict(source=src, model=model, scope=scope, measure=m,
                         comparisons=len(paired), units=len(g), basin_groups=g.index.get_level_values('basin').nunique(),
                         mean_q1=g[m + '_q1'].mean(), mean_q5=g[m + '_q5'].mean(),
                         difference=x.mean(), lo95=ci[m + '_delta'][0], hi95=ci[m + '_delta'][1],
                         positive=(x > 0).sum(), negative=(x < 0).sum(), zero=(x == 0).sum()))


def main(data, out):
    out.mkdir(parents=True, exist_ok=True)
    rows, records, pooled = [], [], []
    for src in ['events', 'rp100']:
        paired = {k: prepare(data, src, k, pooled) for k in ['full', 'depth_no_climate']}
        common = paired['full'].index.intersection(paired['depth_no_climate'].index)
        for model, p in paired.items():
            summarize(p, src, model, 'all', rows, records)
            summarize(p.loc[common], src, model, 'common', rows, records)
        change = paired['depth_no_climate'].loc[common] - paired['full'].loc[common]
        summarize(change, src, 'depth_no_climate_minus_full', 'common', rows, records)
        # Rebuilding the susceptibility map also changes the P bands.
        # Do not match by band number across alternative occurrence maps.
        both = prepare(data, src, 'both_no_climate', pooled)
        summarize(both, src, 'both_no_climate', 'all', rows, records)
    clear = prepare(data, 'rp100_clear', 'full', pooled)
    summarize(clear, 'rp100_clear', 'full', 'all', rows, records)
    results = pd.DataFrame(rows)
    assert results.units.eq(results.positive + results.negative + results.zero).all()
    assert results.comparisons.ge(results.units).all()
    np.testing.assert_allclose(results.difference, results.mean_q5 - results.mean_q1, atol=1e-9)
    results.to_csv(out / 'paired_summary.csv', index=False)
    pd.concat(records, ignore_index=True).to_csv(out / 'paired_units.csv', index=False)
    pd.concat(pooled, ignore_index=True).to_csv(out / 'pooled_groups.csv', index=False)
    print(results.to_string(index=False))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input', type=Path, default=Path('contributions'))
    ap.add_argument('--out', type=Path, default=Path('results'))
    args = ap.parse_args()
    main(args.input, args.out)
