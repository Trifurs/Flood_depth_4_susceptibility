"""Refit the occurrence model under alternative background designs. No records from testing
enter the fitted model, reference quantiles or odds factor."""
import argparse
import gc
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path, help='Staged European next directory')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--threads', type=int, default=3)
    args = parser.parse_args()
    where = args.out
    where.mkdir(parents=True, exist_ok=True)
    os.environ['FLOOD_NEXT'] = str(args.run.resolve())
    os.environ['MORE_THREADS'] = str(args.threads)
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'europe'))
    from settings import C, load, seeds
    from more import fit
    from evaluate import cutoffs, choose
    from labels_extra import damage
    from family import sampling

    test, ncal, t, ix = sampling()
    d = pd.read_parquet(C / 'train_500.parquet')
    x = load(500, 'X')
    xp = x[test]
    ii = d.ix.to_numpy()
    dis = {key: load(500, 'dist_' + key) for key in ['wet', 'single', 'multi']}
    dry = dis['wet'] > 0
    dom = dry.sum() / len(d)
    target = damage(t.v / t.a) * t.a.to_numpy()
    n = 40000
    refweights = np.ones(ncal, 'u1')

    def pooled(v):
        cut = next(cutoffs(v[:ncal], refweights, [.1]))
        return 100 * (target * choose(v[ix], cut)).sum() / target.sum()

    cases = {
        'B0': ('wet', 0, True),
        **{f'B_buf{k}': ('wet', k, True) for k in [5, 10, 20]},
        'C_ptm_clean_10': ('multi', 10, True),
        **{f'C_ptm_raw_{k}': ('multi', k, False) for k in [5, 10, 20]},
        'C_pt1_raw_10': ('single', 10, False),
    }
    rows = []
    for sd in seeds:
        obs = np.random.default_rng(sd + 300).choice(len(d), n, replace=False)
        f0 = fit('F', sd, x, ii[obs], np.log(d.freq.to_numpy('f4'))[obs],
                 predict=xp, save=False)
        d0 = fit('D', sd, x, ii[obs], np.log1p(d.depth.to_numpy('f4'))[obs],
                 predict=xp, save=False)
        f = np.exp(f0.clip(0, 4.5))
        dep = np.expm1(d0.clip(0, 4))
        designs = list(cases) + (['half', 'double', 'population_ratio'] if sd in seeds[:3] else [])
        for name in designs:
            kind, b, clean = cases.get(name, cases['B0'])
            mask = dis[kind] > 1000 * b
            if clean:
                mask &= dry
            count = round(n * {'half': .5, 'double': 2, 'population_ratio': dom}.get(name, 1))
            bg = np.random.default_rng(sd + 900).choice(np.flatnonzero(mask), count, replace=False)
            p = fit('Occurrence', sd, x, np.r_[ii[obs], bg], np.r_[np.ones(n, 'f4'), np.zeros(count, 'f4')],
                    'binary:logistic', predict=xp, save=False)
            if name == 'B0':
                ref = np.sort(p[:ncal])
            # Match the occurrence distribution to B0 separately for each seed.
            src = np.sort(p[:ncal])
            u, lo, sz = np.unique(src, return_index=True, return_counts=True)
            q = np.interp(p, u, (ref[lo] + ref[lo + sz - 1]) * .5).astype('f4')
            scores = {'raw': p, 'reference': q}
            if name in ['B0', 'half', 'double', 'population_ratio']:
                factor = count / n / dom
                scores['odds'] = (p * factor / (1 - p + p * factor)).astype('f4')
            for change, pv in scores.items():
                for score, val in [('Full', pv * f * dep), ('Rec', pv * f), ('Binary', pv)]:
                    rows.append(dict(case=name, seed=sd, method=change, score=score, pooled=pooled(val)))
            pd.DataFrame(rows).to_csv(where / 'check_background.csv', index=False)
            gc.collect()
    r = pd.DataFrame(rows)
    for which, group in [
        ('nine', r[r.case.isin(cases) & (r.method != 'odds')]),
        ('ratio', r[(r.seed.isin(seeds[:3])) & (r.case.isin(['B0', 'half', 'double', 'population_ratio']))]),
    ]:
        v = group.groupby(['method', 'score', 'case']).pooled.mean().unstack()
        v['span'] = v.max(axis=1) - v.min(axis=1)
        print(v.to_string())
        v.to_csv(where / (which + '.csv'))


if __name__ == '__main__':
    main()
