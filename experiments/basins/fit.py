"""Refit independent 500 m scores in each held-out domain. Checkpoint every head."""

from shared import BASINS, CACHE, MODELS, QA, SEEDS, cols, save_npy, sha, stamp, write_json
from pathlib import Path
import json
import numpy as np
import pandas as pd
import sys
import time
import argparse
import resource
import gc
import datetime
import xgboost as xgb
from fastpred import FastPred

HEADS = ["P", "F", "D4", "D"]


def now():
    return datetime.datetime.now().isoformat(timespec="seconds")


def rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (
        1e6 if sys.platform == "darwin" else 1e3
    )


def predict(booster, xt, threads):
    try:
        fast = FastPred(booster, threads=threads)
    except (ImportError, OSError, ValueError):
        fast = None
    y = np.empty(len(xt), np.float32)
    ncheck = 0
    if fast is not None:
        for j in range(0, len(y), 1000000):
            sl = slice(j, j + 1000000)
            y[sl] = fast.predict(xt[sl])
            ii = np.arange(j, min(j + 1000000, len(y)), 113)
            standard = booster.inplace_predict(xt[ii])
            if not np.array_equal(y[ii].view("u4"), standard.view("u4")):
                fast = None
                break
            ncheck += len(ii)
    if fast is None:
        for j in range(0, len(y), 1000000):
            sl = slice(j, j + 1000000)
            y[sl] = booster.inplace_predict(xt[sl])
        ncheck = len(y)
    assert np.isfinite(y).all()
    return y, "fast_verified" if fast is not None else "native", ncheck


def save_progress(tag, info):
    p = QA / tag / "progress.csv"
    row = pd.DataFrame([info])
    if p.exists():
        z = pd.read_csv(p)
        row = pd.concat([z, row], ignore_index=True).drop_duplicates(
            ["basin", "seed", "head"], keep="last"
        )
    tmp = p.with_suffix(".tmp")
    row.to_csv(tmp, index=False)
    tmp.replace(p)


def fit_fold(tag, b, seedlist, threads, xf, params, meta):
    t0 = time.monotonic()
    d = MODELS / tag / b
    d.mkdir(exist_ok=True, parents=True)
    qa = QA / tag
    setup = json.loads((qa / (b + "_imputation.json")).read_text())
    split = CACHE / (b + "_split.npz")
    assert setup["training_split_sha256"] == sha(split) and setup["x_sha256"] == meta["x_sha256"]
    loc = setup["medians"]
    metadata = dict(
        basin=b,
        tag=tag,
        columns=cols,
        seeds=SEEDS,
        scale_m=500,
        rounds=400,
        params=params,
        xgboost=xgb.__version__,
        x_sha256=meta["x_sha256"],
        medians=loc,
        split=setup["training_split_sha256"],
        labels_sha256=sha(CACHE / (b + "_train.parquet")),
    )
    config = d / "params.json"
    if config.exists():
        assert json.loads(config.read_text()) == metadata, "Checkpoint inputs changed"
    else:
        write_json(config, metadata)
    seedlist = [sd for sd in seedlist if not (d / f"complete_{sd}.json").exists()]
    if not seedlist:
        return
    with np.load(CACHE / tag / "missing.npz") as z:
        for k in loc:
            xf[z[k], cols.index(k)] = loc[k]
    with np.load(split) as z:
        train = z["train"]
        test = z["test"]
    parent = np.load(CACHE / "parent.npy", mmap_mode="r")
    ev = np.flatnonzero(test[parent]).astype("i4")
    assert not np.any(train[parent[ev]]) and len(ev) == 100 * int(test.sum())
    if (d / "eval_ix.npy").exists():
        assert np.array_equal(np.load(d / "eval_ix.npy"), ev)
    else:
        save_npy(d / "eval_ix.npy", ev)
    wetdata = pd.read_parquet(
        CACHE / (b + "_train.parquet"), columns=["ix", "freq", "depth", "depth_four"]
    )
    pos = wetdata.ix.to_numpy()
    n = len(pos)
    assert (np.diff(pos) > 0).all() and train[parent[pos]].all() and not test[parent[pos]].any()
    dry = train[parent]
    dry[pos] = False
    di = np.flatnonzero(dry).astype("i4")
    assert len(di) + n == setup["n_train"] and len(di) >= n
    xwet = xf[pos]
    xt = xf[ev]
    assert np.isfinite(xwet).all()
    labels = {
        "F": np.log(wetdata.freq.to_numpy("f4")),
        "D": np.log1p(wetdata.depth.to_numpy("f4").clip(0, 20)),
        "D4": np.log1p(wetdata.depth_four.to_numpy("f4")),
    }
    assert all(np.isfinite(y).all() for y in labels.values())
    wet = None
    stamp("fold prepared", tag, b, len(ev), n, seedlist, round(time.monotonic() - t0, 2))
    for sd in seedlist:
        ts = time.monotonic()
        neg = np.random.default_rng(sd).choice(di, n, replace=False)
        assert np.all(dry[neg]) and not np.any(test[parent[neg]]) and len(np.unique(neg)) == n
        save_npy(d / f"bg_{sd}.npy", neg)
        for head in HEADS:
            model = d / f"{head}_{sd}.ubj"
            prediction = d / f"{head}_{sd}.npy"
            record = d / f"{head}_{sd}.json"
            if model.exists() and prediction.exists() and record.exists():
                continue
            t = time.monotonic()
            write_json(
                qa / "active.json", dict(tag=tag, basin=b, seed=sd, head=head, started=now())
            )
            if not model.exists():
                if head == "P":
                    xx = np.empty((2 * n, len(cols)), "f4")
                    xx[:n] = xwet
                    xx[n:] = xf[neg]
                    yy = np.zeros(2 * n, "f4")
                    yy[:n] = 1
                    assert np.isfinite(xx).all()
                    matrix = xgb.QuantileDMatrix(xx, label=yy, nthread=threads, max_bin=256)
                    del xx, yy
                else:
                    if wet is None:
                        wet = xgb.QuantileDMatrix(xwet, nthread=threads, max_bin=256)
                    wet.set_label(labels[head])
                    matrix = wet
                obj = "binary:logistic" if head == "P" else "reg:squarederror"
                booster = xgb.train(
                    dict(**params, seed=sd, objective=obj), matrix, num_boost_round=400
                )
                del matrix
                tmp = model.with_suffix(".tmp.ubj")
                booster.save_model(tmp)
                tmp.replace(model)
            else:
                booster = xgb.Booster()
                booster.load_model(model)
                booster.set_param({"nthread": threads})
            assert booster.num_boosted_rounds() == 400
            tt = time.monotonic()
            y, engine, ncheck = predict(booster, xt, threads)
            if head == "P":
                assert 0 <= y.min() <= y.max() <= 1
            save_npy(prediction, y)
            detail = dict(
                basin=b,
                seed=sd,
                head=head,
                fit_s=round(tt - t, 3),
                predict_s=round(time.monotonic() - tt, 3),
                n_wet=n,
                n_background=n,
                n_evaluate=len(ev),
                engine=engine,
                checked=ncheck,
                peak_mb=round(rss(), 2),
                completed=now(),
                model_sha256=sha(model),
                scores_sha256=sha(prediction),
            )
            write_json(record, detail)
            save_progress(tag, detail)
            stamp(
                b,
                sd,
                head,
                "fit",
                detail["fit_s"],
                "prediction",
                detail["predict_s"],
                "peak_MB",
                detail["peak_mb"],
            )
            del booster, y
        write_json(
            d / f"complete_{sd}.json",
            dict(
                basin=b,
                seed=sd,
                heads=HEADS,
                completed=now(),
                wet=n,
                dry=n,
                domain=len(ev),
                negative_intersection=0,
                positive_intersection=0,
                negative_sha256=sha(d / f"bg_{sd}.npy"),
                evaluation_sha256=sha(d / "eval_ix.npy"),
            ),
        )
        stamp("complete", b, sd, round(time.monotonic() - ts, 2))


def run(tag, basins, sdlist, threads, x):
    meta = json.loads((QA / tag / "inputs.json").read_text())
    x = x or Path(meta["x"])
    assert sha(x) == meta["x_sha256"]
    xf = np.load(x, mmap_mode="c")
    assert xf.shape == (42063900, len(cols))
    params = dict(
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
    xgb.set_config(nthread=threads)
    stamp("start", tag, basins, sdlist, threads, xgb.__version__)
    # First complete one common seed across all folds, then reuse the regression
    # quantiles for the four remaining seeds of each fold.
    for block in [sdlist[:1], sdlist[1:]]:
        if not block:
            continue
        for b in basins:
            fit_fold(tag, b, block, threads, xf, params, meta)
            gc.collect()
    write_json(
        QA / tag / "active.json", dict(tag=tag, basins=basins, seeds=sdlist, completed=now())
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--x", type=Path)
    p.add_argument("--tag", default="original")
    p.add_argument("--basins", nargs="+", choices=BASINS, default=BASINS)
    p.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    p.add_argument("--threads", type=int, default=8, choices=range(1, 9))
    a = p.parse_args()
    run(a.tag, a.basins, a.seeds, a.threads, a.x)
