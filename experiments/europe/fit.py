"""Four common XGBoost heads per scale and seed; ensemble products, not heads."""

from settings import C, M, X, clim, cols, load, scales, seeds, stamp
import json
import numpy as np
import pandas as pd
import time
import xgboost as xgb
import argparse
import gc


def train(m, sdlist, threads, noclim, trainonly=False, five_minute=False):
    if five_minute and noclim:
        raise ValueError("Choose a single climate treatment")
    suffix = "_noclim" if noclim else ("_5min" if five_minute else "")
    root = X / "models" / f"{m}{suffix}"
    root.mkdir(exist_ok=True)
    inputs = cols if not noclim else [f for f in cols if f not in clim]
    xf = np.load(M / "experiment/cache" / f"X_{m}.npy", mmap_mode="r") if five_minute else load(m, "X")
    if xf.shape[1] != len(cols):
        raise ValueError("Expected the screened input matrix")
    if noclim:
        xf = np.ascontiguousarray(xf.T[[cols.index(name) for name in inputs]].T)
    d = pd.read_parquet(C / f"train_{m}.parquet")
    pos = d.ix.to_numpy()
    assert np.all(np.diff(pos) > 0)
    n = len(pos)
    nr = len(xf)
    dry = np.ones(nr, bool)
    dry[pos] = False
    di = np.flatnonzero(dry)
    xwet = xf[pos]
    labels = {
        "F": np.log(d.freq.to_numpy("f4")),
        "D4": np.log1p(d.depth_four.to_numpy("f4")),
        "D": np.log1p(d.depth.to_numpy("f4").clip(0, 20)),
    }
    assert all(np.isfinite(a).all() for a in labels.values())
    pars = dict(
        max_depth=5,
        eta=0.05,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_lambda=1.0,
        min_child_weight=5,
        tree_method="hist",
        max_bin=256,
        nthread=threads,
        device="cpu",
    )
    iterations = 400
    meta = dict(
        inputs=inputs,
        params=pars,
        rounds=iterations,
        seeds=list(sdlist),
        version=xgb.__version__,
        scale_m=m,
        npos=n,
        ndry=len(di),
        domain=nr,
    )
    (root / "params.json").write_text(json.dumps(meta, indent=2))
    stamp("model", m, suffix, "train n", n, "domain", nr, "threads", threads, "seeds", sdlist)
    wet = None
    for seed in sdlist:
        neg = np.random.default_rng(seed).choice(di, n, replace=False)
        np.save(root / f"bg_{seed}.npy", neg.astype("i4"))
        for key in ["P", "F", "D4", "D"]:
            mdl = root / f"{key}_{seed}.ubj"
            pred = C / f"pred{suffix}_{m}_{seed}_{key}.npy"
            if pred.exists() and mdl.exists():
                continue
            t0 = time.monotonic()
            if not mdl.exists():
                if key == "P":
                    Xall = np.empty((2 * n, len(inputs)), dtype="f4")
                    Xall[:n] = xwet
                    Xall[n:] = xf[neg]
                    yy = np.zeros(2 * n, "f4")
                    yy[:n] = 1
                    data = xgb.QuantileDMatrix(Xall, label=yy, nthread=threads, max_bin=256)
                    del Xall, yy
                else:
                    if wet is None:
                        wet = xgb.QuantileDMatrix(xwet, nthread=threads, max_bin=256)
                    wet.set_label(labels[key])
                    data = wet
                stamp(m, seed, key, "matrix ready", round(time.monotonic() - t0, 2))
                booster = xgb.train(
                    dict(
                        **pars,
                        seed=seed,
                        objective="binary:logistic" if key == "P" else "reg:squarederror",
                    ),
                    data,
                    num_boost_round=iterations,
                )
                del data
                q = mdl.with_suffix(".tmp.ubj")
                booster.save_model(q)
                q.replace(mdl)
                stamp(m, seed, key, "fitted", round(time.monotonic() - t0, 2))
            else:
                booster = xgb.Booster()
                booster.load_model(mdl)
                booster.set_param({"nthread": threads})
            assert booster.num_boosted_rounds() == iterations
            if trainonly:
                continue
            tt = time.monotonic()
            pr = np.empty(nr, "f4")
            step = 1_500_000
            fast = None
            checks = 0
            if m != 5000:
                try:
                    from fastpred import FastPred

                    fast = FastPred(booster, threads=min(threads, 10))
                except (ImportError, OSError, ValueError):
                    fast = None
            for s in range(0, nr, step):
                chunk = xf[s : s + step]
                if fast is None:
                    pr[s : s + step] = booster.inplace_predict(chunk)
                else:
                    pr[s : s + step] = fast.predict(chunk)
                    sample = np.arange(s, s + len(chunk), 113)
                    truth = booster.inplace_predict(xf[sample])
                    checks += len(sample)
                    if not np.array_equal(truth.view("u4"), pr[sample].view("u4")):
                        stamp("using standard predictor for entire domain", m, seed, key)
                        for j in range(0, nr, step):
                            pr[j : j + step] = booster.inplace_predict(xf[j : j + step])
                        fast = None
                        break
            stamp("prediction checks", m, seed, key, checks, "fast" if fast is not None else "xgb")
            assert np.isfinite(pr).all()
            if key == "P":
                assert 0 <= pr.min() <= pr.max() <= 1
            tmp = pred.with_suffix(".tmp")
            with tmp.open("wb") as fp:
                np.save(fp, pr)
            tmp.replace(pred)
            stamp(
                m,
                seed,
                key,
                "predicted",
                round(time.monotonic() - tt, 2),
                "s, total",
                round(time.monotonic() - t0, 2),
                "s",
            )
            del pr, booster
        gc.collect()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("scales", type=int, nargs="*", default=scales)
    p.add_argument("--seeds", type=int, nargs="+", default=seeds)
    p.add_argument("--threads", type=int, default=10)
    p.add_argument("--five-minute", action="store_true")
    p.add_argument("--noclim", action="store_true")
    p.add_argument("--trainonly", action="store_true")
    a = p.parse_args()
    for m in a.scales:
        train(m, a.seeds, a.threads, a.noclim, a.trainonly, a.five_minute)
