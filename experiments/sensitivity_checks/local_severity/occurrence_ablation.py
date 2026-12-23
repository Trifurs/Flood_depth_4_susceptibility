"""Sensitivity analysis removing the same six predictors from both P and D."""
from pathlib import Path
import argparse
import json
import time
import numpy as np
import pandas as pd
import xgboost as xgb
from depth_ablation import DROP, top_zone


def fit(root, out, threads):
    params = json.loads((root / 'models/500/params.json').read_text())
    seeds = params['seeds']
    keep = np.flatnonzero([k not in DROP for k in params['inputs']])
    assert DROP.issubset(params['inputs'])
    assert len(keep) == len(params['inputs']) - len(DROP)
    x = np.load(root / 'cache/X_500.npy', mmap_mode='r')
    tr = pd.read_parquet(root / 'cache/train_500.parquet', columns=['ix'], use_threads=False).ix.to_numpy()
    n = len(tr)
    assert n == params['npos'] == 2126103 and np.all(np.diff(tr) > 0)
    is_wet = np.zeros(len(x), bool)
    is_wet[tr] = True
    bg = np.flatnonzero(~is_wet)
    labels = np.r_[np.ones(n, 'f4'), np.zeros(n, 'f4')]
    train = np.empty((2 * n, len(keep)), dtype='f4')
    train[:n] = x[tr[:, None], keep]
    params_p = dict(params['params'], nthread=threads, objective='binary:logistic')
    models = []
    for seed in seeds:
        t0 = time.monotonic()
        path = out / 'fit' / f'P_no_climate_{seed}.ubj'
        if not path.exists():
            negs = np.random.default_rng(seed).choice(bg, n, replace=False)
            saved = root / f'models/500/bg_{seed}.npy'
            if saved.exists():
                assert np.array_equal(negs, np.load(saved))
            train[n:] = x[negs[:, None], keep]
            matrix = xgb.QuantileDMatrix(train, label=labels, nthread=threads, max_bin=params_p['max_bin'])
            mdl = xgb.train(dict(params_p, seed=seed), matrix, num_boost_round=params['rounds'])
            del matrix
            mdl.save_model(path)
        else:
            mdl = xgb.Booster()
            mdl.load_model(path)
            mdl.set_param({'nthread': threads})
        models.append(mdl)
        print(seed, 'P training seconds', round(time.monotonic() - t0, 2), flush=True)
    del train, labels, is_wet, bg
    p = np.empty(len(x), dtype='f4')
    t0 = time.monotonic()
    for j in range(0, len(x), 1_000_000):
        sl = slice(j, j + 1_000_000)
        batch = np.ascontiguousarray(x[sl][:, keep])
        p[sl] = sum(mdl.inplace_predict(batch).astype('f8') / len(seeds) for mdl in models)
        if j % 5_000_000 == 0:
            print(j, 'P prediction elapsed seconds', round(time.monotonic() - t0, 2), flush=True)
    assert np.isfinite(p).all() and p.min() >= 0 and p.max() <= 1
    goal = len(p) // 10
    threshold = np.partition(p, -goal)[-goal]
    high = np.flatnonzero(p >= threshold)
    ties = np.sum(p[high] == threshold)
    fraction = (goal - len(high) + ties) / ties
    weights = np.where(p[high] == threshold, fraction, 1.0)
    assert np.isclose(weights.sum(), goal, rtol=0, atol=1e-6)
    print('P cutoff', threshold, 'ties', ties, 'fraction', fraction, flush=True)
    predx = x[high[:, None], keep]
    d = np.zeros(len(high), dtype='f8')
    for seed in seeds:
        mdl = xgb.Booster()
        mdl.load_model(out / 'fit' / f'D_no_climate_{seed}.ubj')
        mdl.set_param({'nthread': threads})
        d += np.expm1(mdl.inplace_predict(predx).clip(0, 4)).astype('f8') / len(seeds)
    d = d.astype('f4')
    full, _ = top_zone(root)
    _, i, j = np.intersect1d(high, full, assume_unique=True, return_indices=True)
    np.testing.assert_array_equal(d[i], np.load(out / 'depth_no_climate_high.npy')[j])
    print('Shared top zone', weights[i].sum() / goal, flush=True)
    np.savez(out / 'zone_no_climate.npz', high=high, p=p[high], d=d, w=weights)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('root', type=Path)
    ap.add_argument('--out', type=Path, default=Path('work'))
    ap.add_argument('--threads', type=int, default=4)
    args = ap.parse_args()
    fit(args.root, args.out, args.threads)
