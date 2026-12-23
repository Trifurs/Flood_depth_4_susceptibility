"""Refit all additional main 500 m XGBoost comparisons. Same samples and 400 rounds."""

from settings import C, X, load, seeds, stamp
import numpy as np
import os
import pandas as pd
import time
from fastpred import FastPred
import xgboost as xgb
import sys
import gc

threads = int(os.environ.get("MORE_THREADS", "3"))
model = X / "models" / "additional"
model.mkdir(exist_ok=True)


def fit(
    name,
    seed,
    x,
    ix,
    y,
    objective="reg:squarederror",
    weights=None,
    predict=None,
    save=True,
    rounds=400,
):
    file = model / f"{name}_{seed}.ubj"
    cache = C / f"more_{name}_{seed}.npy"
    if save and cache.exists():
        return np.load(cache, mmap_mode="r")
    t = time.time()
    if save and file.exists():
        b = xgb.Booster()
        b.load_model(file)
        b.set_param({"nthread": threads})
    else:
        kw = dict(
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
            seed=seed,
            objective=objective,
        )
        if objective == "reg:tweedie":
            kw["tweedie_variance_power"] = 1.5
        d = xgb.QuantileDMatrix(x[ix], label=y, weight=weights, max_bin=256, nthread=threads)
        b = xgb.train(kw, d, num_boost_round=rounds)
        del d
        if save:
            b.save_model(file)
        stamp("trained", name, seed, len(ix), round(time.time() - t, 1))
    if predict is None:
        predict = x
    z = np.empty(len(predict), "f4")
    # Get the exact intercept on the margin scale, including for non-balanced classifiers.
    import json

    l = json.loads(b.save_raw(raw_format="json"))
    base = float(l["learner"]["learner_model_param"]["base_score"].strip("[]"))
    if objective in ("reg:tweedie", "count:poisson"):
        base = np.log(np.float32(base))
    if objective == "binary:logistic":
        base = -np.log(np.float32(1.0) / np.float32(base) - np.float32(1.0))
    l["learner"]["objective"] = {
        "name": "reg:squarederror",
        "reg_loss_param": {"scale_pos_weight": "1"},
    }
    l["learner"]["learner_model_param"]["base_score"] = str(float(base))

    class Wrapper:
        def save_raw(self, **kw):
            return json.dumps(l)

    try:
        fast = FastPred(Wrapper(), threads=threads)
    except (ValueError, OSError):
        fast = None
    err = 0.0
    for i in range(0, len(z), 1000000):
        block = np.ascontiguousarray(predict[i : i + 1000000])
        if fast is None:
            pr = b.inplace_predict(block)
        else:
            pr = fast.predict(block)
            if objective == "binary:logistic":
                from scipy.special import expit

                pr = expit(pr)
            if objective in ("reg:tweedie", "count:poisson"):
                pr = np.exp(pr)
            truth = b.inplace_predict(block[::249])
            err = max(err, float(np.max(abs(pr[::249] - truth) / np.maximum(abs(truth), 1.0))))
            if err > 1.0e-5:
                stamp("native prediction", name, seed, err)
                for j in range(0, len(z), 1000000):
                    z[j : j + 1000000] = b.inplace_predict(predict[j : j + 1000000])
                break
        z[i : i + len(pr)] = pr
    assert np.isfinite(z).all()
    if save:
        tmp = cache.with_suffix(".tmp")
        with tmp.open("wb") as f:
            np.save(f, z)
        tmp.replace(cache)
    stamp("predicted", name, seed, len(z), round(time.time() - t, 1), err)
    return z


def extra(keys, sds):
    x = load(500, "X")
    d = pd.read_parquet(C / "train_500.parquet")
    add = pd.read_parquet(C / "extra_500.parquet")
    assert np.array_equal(d.ix, add.ix)
    p = d.ix.to_numpy()
    n = len(p)
    ixpoint = load(500, "points_single")
    pointpool = np.flatnonzero(load(500, "dist_single") > 10000)
    mask = np.ones(len(x), bool)
    mask[p] = False
    dry = np.flatnonzero(mask)
    one = np.ones(n, "f4")
    zero = np.zeros(n, "f4")
    wt = add.w.to_numpy("f4")
    f = np.log(d.freq.to_numpy("f4"))
    a = (d.a.to_numpy() / 250000).clip(0, 200).astype("f4") * 100
    v = (d.v.to_numpy() / 250000).clip(0, 200).astype("f4") * 100
    y = d.depth.to_numpy("f4")
    binobj = "binary:logistic"
    for sd in sds:
        rng = np.random.default_rng(sd)
        bg = rng.choice(dry, n, replace=False)
        orig = X / "models/500" / f"bg_{sd}.npy"
        if orig.exists():
            assert np.array_equal(bg, np.load(orig))
        both = np.r_[p, bg]
        bgn = rng.choice(pointpool, len(ixpoint), replace=False)
        for name in keys:
            if name == "Point":
                fit(
                    name,
                    sd,
                    x,
                    np.r_[ixpoint, bgn],
                    np.repeat([1.0, 0.0], len(ixpoint)).astype("f4"),
                    binobj,
                )
            elif name == "A":
                fit(name, sd, x, p, np.log1p(a))
            elif name == "Twa":
                fit(name, sd, x, both, np.r_[a, zero], "reg:tweedie")
            elif name == "Twv":
                fit(name, sd, x, both, np.r_[v, zero], "reg:tweedie")
            elif name == "Thr":
                fit(name, sd, x, both, np.r_[np.float32(y >= 1), zero], binobj)
            elif name == "Pw":
                fit(name, sd, x, both, np.r_[one, zero], binobj, np.r_[wt, one])
            elif name == "Fw":
                fit(name, sd, x, p, f, weights=wt)
            elif name == "Dw":
                fit(name, sd, x, p, np.log1p(y), weights=wt)
            elif name in ["med", "after", "aftermed", "after2"]:
                fit(name, sd, x, p, np.log1p(add[name].to_numpy("f4")))
            else:
                raise ValueError(name)
            gc.collect()


if __name__ == "__main__":
    extra(
        sys.argv[1:]
        or [
            "Point",
            "A",
            "Thr",
            "Twv",
            "Twa",
            "Pw",
            "Fw",
            "Dw",
            "med",
            "after",
            "aftermed",
            "after2",
        ],
        seeds,
    )
