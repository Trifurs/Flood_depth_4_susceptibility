"""Refit the development-period conditional depth model after removing six climate predictors."""
from pathlib import Path
import numpy as np
import pandas as pd
import xgboost as xgb
import time
import json
import argparse

DROP = {'BIO01_MAT', 'BIO04_Tseas', 'BIO12_MAP', 'BIO15_Pseas', 'Rx5_pre15_cv', 'H05_Rx5day'}


def top_zone(root):
    p = np.load(root / 'cache/scores/Binary.npy', mmap_mode='r')
    cut = pd.read_csv(root / 'results/primary/cut_Binary.csv', float_precision='round_trip')
    rule = cut.query('quota=="all" and budget==0.1').iloc[0]
    assert rule.tie_fraction == 1
    high = np.flatnonzero(p >= np.float32(rule.threshold))
    assert len(high) == 4206390
    return high, p[high]


def fit(root, out, threads=4, model_dir=None):
    params = json.loads((root / 'models/500/params.json').read_text())
    high, _ = top_zone(root)
    keep = np.flatnonzero([k not in DROP for k in params['inputs']])
    assert DROP.issubset(params['inputs'])
    assert len(keep) == len(params['inputs']) - len(DROP)
    x = np.load(root / 'cache/X_500.npy', mmap_mode='r')
    train = pd.read_parquet(root / 'cache/train_500.parquet', columns=['ix', 'depth'], use_threads=False)
    assert len(train) == params['npos'] == 2126103 and np.all(np.diff(train.ix) > 0)
    y = np.log1p(train.depth.to_numpy('f4').clip(0, 20))
    wet = x[train.ix.to_numpy()[:, None], keep]
    predx = x[high[:, None], keep]
    dmat = xgb.QuantileDMatrix(wet, nthread=threads, max_bin=params['params']['max_bin'])
    dmat.set_label(y)
    del wet
    conf = dict(params['params'], nthread=threads, objective='reg:squarederror')
    pred = np.zeros(len(high), dtype='f8')
    for seed in params['seeds']:
        t0 = time.monotonic()
        boost = xgb.train(dict(conf, seed=seed), dmat, num_boost_round=params['rounds'])
        if model_dir is not None:
            model_dir.mkdir(exist_ok=True, parents=True)
            boost.save_model(model_dir / f'D_no_climate_{seed}.ubj')
        logdepth = boost.inplace_predict(predx)
        pred += np.expm1(logdepth.clip(0, 4)).astype('f8') / len(params['seeds'])
        print(seed, 'training and prediction seconds', round(time.monotonic() - t0, 2), flush=True)
    assert np.isfinite(pred).all() and pred.min() >= 0
    np.save(out / 'depth_no_climate_high.npy', pred.astype('f4'))
    meta = dict(params, params=conf, inputs=[params['inputs'][i] for i in keep], removed=sorted(DROP),
              xgb_version=xgb.__version__, output_order='Ascending indices of Binary Extent top 10%')
    (out / 'depth_no_climate_fit.json').write_text(json.dumps(meta, indent=2) + '\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('--out', type=Path, default=Path('work'))
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--models', type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    fit(args.root, args.out, args.threads, args.models)
