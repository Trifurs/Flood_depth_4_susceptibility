"""Full-domain inventory, lagged history and predictor sensitivity refits."""

from settings import C, I, X, cols, load, remap, seeds
import numpy as np
import pandas as pd
from more import fit
from labels_extra import distance
from numpy.lib.format import open_memmap
import gc
import sys


def lookup(frame, file, k, mask=None):
    ids = load(500, "ids")
    x = load(500, "X")
    nr = len(x)
    n = x.shape[1] + 6
    tmp = C / (file + ".stage")
    target = open_memmap(tmp, mode="w+", dtype="f4", shape=(nr, n))
    if k == "pre":
        if not (C / "dist_pre_500.npy").exists():
            distance(frame.ix.to_numpy(), k)
    dist = load(500, "dist_" + k)
    ix = frame.ix.to_numpy()
    for i in range(0, nr, 750000):
        sl = slice(i, i + 750000)
        buf = np.zeros((len(x[sl]), n), "f4")
        buf[:, :-6] = x[sl]
        buf[:, -3] = np.log1p(dist[sl] / 1000)
        target[sl] = buf
    target[ix, -6] = 1
    target[ix, -5] = np.log1p(frame.freq.to_numpy("f4"))
    target[ix, -4] = np.log1p(frame.a.to_numpy("f4") / 2500.0)
    target[ix, -2] = np.log1p((frame.v / frame.a).to_numpy("f4"))
    target[ix, -1] = np.log1p(frame.v.to_numpy("f4") / 2500.0)
    target.flush()
    del target
    tmp.replace(C / (file + ".npy"))


def background(p, n, sd):
    mask = np.ones(n, bool)
    mask[p] = False
    return (
        np.random.default_rng(sd).choice(np.flatnonzero(mask), len(p), replace=False).astype("i4")
    )


def lag():
    pre = pd.read_parquet(C / "lag_features.parquet")
    train = pd.read_parquet(C / "lag_outcomes.parquet")
    dev = pd.read_parquet(C / "train_500.parquet")
    for df, key, tag in [(pre, "lag_train", "pre"), (dev, "lag_eval", "wet")]:
        if not (C / (key + ".npy")).exists():
            lookup(df, key, tag)
    x, y = [np.load(C / (k + ".npy"), mmap_mode="r") for k in ["lag_train", "lag_eval"]]
    p = train.ix.to_numpy()
    n = len(p)
    for sd in seeds:
        both = np.r_[p, background(p, len(x), sd + 500)]
        for suf, t, q in [("", x, y), ("0", x[:, :-2], y[:, :-2])]:
            fit(
                "LagP" + suf,
                sd,
                t,
                both,
                np.repeat([1.0, 0.0], n).astype("f4"),
                "binary:logistic",
                predict=q,
            )
            fit("LagF" + suf, sd, t, p, np.log(train.freq.to_numpy("f4")), predict=q)
            if suf == "":
                fit("LagD", sd, t, p, np.log1p((train.v / train.a).to_numpy("f4")), predict=q)
            gc.collect()


def extra():
    x = load(500, "X")
    tr = pd.read_parquet(C / "train_500.parquet")
    p = tr.ix.to_numpy()
    mp = load(500, "points_multi")
    pool = np.flatnonzero(load(500, "dist_multi") > 10000)
    for sd in seeds:
        b = np.load(X / "models/500" / f"bg_{sd}.npy")
        rng = np.random.default_rng(sd)
        fit(
            "Multi",
            sd,
            x,
            np.r_[mp, rng.choice(pool, len(mp), replace=False)],
            np.repeat([1.0, 0.0], len(mp)).astype("f4"),
            "binary:logistic",
        )
        fit(
            "Poisson",
            sd,
            x,
            np.r_[p, b],
            np.r_[tr.freq.to_numpy("f4"), np.zeros(len(p), "f4")],
            "count:poisson",
        )


def pre2015():
    x = load(500, "X")
    tr = pd.read_parquet(C / "train_500.parquet")
    p = tr.ix.to_numpy()
    if (C / "Rx5_pre15_mean.npy").exists():
        v = np.load(C / "Rx5_pre15_mean.npy")
    else:
        f = pd.read_parquet(
            I / "factors_europe_5km.parquet", columns=["grid_index", "Rx5_pre15_mean"]
        ).set_index("grid_index")
        v = f.loc[load(5000, "ids")].Rx5_pre15_mean.to_numpy("f4")
    v[~np.isfinite(v)] = np.nanmedian(v)
    yfile = C / "context_pre.npy"
    if not yfile.exists():
        y = open_memmap(yfile.with_suffix(".tmp"), mode="w+", dtype="f4", shape=x.shape)
        lookup = np.full(1240 * 1180, np.nan, "f4")
        lookup[load(5000, "ids")] = v
        ids = load(500, "ids")
        for j in range(0, len(x), 500000):
            s = slice(j, j + 500000)
            y[s] = x[s]
            y[s, cols.index("H05_Rx5day")] = lookup[remap(ids[s], 5000)]
        assert np.isfinite(y[:, cols.index("H05_Rx5day")]).all()
        y.flush()
        del y
        yfile.with_suffix(".tmp").replace(yfile)
    y = np.load(yfile, mmap_mode="r")
    for sd in seeds:
        b = np.load(X / "models/500" / f"bg_{sd}.npy")
        fit(
            "PreP",
            sd,
            y,
            np.r_[p, b],
            np.repeat([1.0, 0.0], len(p)).astype("f4"),
            "binary:logistic",
        )
        fit("PreF", sd, y, p, np.log(tr.freq.to_numpy("f4")))
        fit("PreD", sd, y, p, np.log1p(tr.depth.to_numpy("f4")))


if __name__ == "__main__":
    if "wait" in sys.argv:
        if not (C / "pred_500_137_D.npy").exists():
            raise FileNotFoundError("Missing prerequisite: check preceding stages.")
    for name in sys.argv[1:]:
        if name != "wait":
            {"extra": extra, "lag": lag, "pre": pre2015}[name]()
