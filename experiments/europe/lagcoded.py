"""Secondary 500 m lagged comparison. Hold the log-frequency and occurrence heads
fixed without prior depth/volume predictors. Compare two/four/continuous targets.
The optional fully coded model also replaces both historical depth-based covariates.
"""

from settings import C, Q, R, X, load, seeds, stamp
import numpy as np
import pandas as pd
from score500 import D, S, dep, freq, head
import score500
import more
import lag
from pairs import estimate_draws, cluster_draws
from numpy.lib.format import open_memmap

D2 = R / "lag_labels"
D2.mkdir(exist_ok=True)
more.model = X / "models_lag"
more.model.mkdir(exist_ok=True)


def coded():
    events = pd.read_csv(Q / "dev_ids.csv").event_id
    z = pd.read_parquet(C / "devrows.parquet")
    u = (z.v / z.a).to_numpy()
    for k in [0.5, 1.0, 2.0]:
        u[np.abs(u - k) < 1e-12] = k
    z["v4"] = np.array([0.25, 0.75, 1.5, 3.0])[np.digitize(u, [0.5, 1.0, 2.0])] * z.a
    z["v2"] = np.where(u >= 1.0, 2.0, 0.5) * z.a
    dt = []
    for which, ok, name in [
        ("early", events.str.split("_").str[2].lt("20210101"), "lag_features"),
        ("post", events.str.split("_").str[1].ge("20210101"), "lag_outcomes"),
        ("full", np.ones(len(events), bool), "train_500"),
    ]:
        p = (
            z[np.asarray(ok)[z.e.to_numpy()]]
            .groupby("ix")[["a", "v", "v4", "v2"]]
            .sum()
            .reset_index()
        )
        match = pd.read_parquet(C / (name + ".parquet"))
        assert (
            np.array_equal(p.ix, match.ix)
            and np.allclose(p.a, match.a)
            and np.allclose(p.v, match.v)
        )
        if which == "full":
            assert np.allclose(p.v4 / p.a, match.depth_four) and np.allclose(
                p.v2 / p.a, load(500, "depthtwo")
            )
        dt.append(p)
    return dt


def matrix(a, name, src0):
    f = C / f"lag_four_{name}.npy"
    if not f.exists():
        m = open_memmap(f.with_suffix(".tmp"), dtype="f4", shape=src0.shape, mode="w+")
        for i in range(0, len(m), 800000):
            m[i : i + 800000] = src0[i : i + 800000]
        m[a.ix, -2] = np.log1p((a.v4 / a.a).to_numpy("f4"))
        m[a.ix, -1] = np.log1p(a.v4.to_numpy("f4") / 2500.0)
        m.flush()
        del m
        f.with_suffix(".tmp").replace(f)
    return np.load(f, mmap_mode="r")


def fit():
    early, post, full = coded()
    tr, te = [np.load(C / ("lag_" + nm + ".npy"), mmap_mode="r") for nm in ["train", "eval"]]
    train = pd.read_parquet(C / "lag_outcomes.parquet")
    p = post.ix.to_numpy()
    n = len(p)
    stamp("post", n)
    for sd in seeds:
        for tag, lab in [("DC", "v"), ("D4", "v4"), ("D2", "v2")]:
            y = np.log1p((post[lab] / post.a).to_numpy("f4"))
            more.fit("H0" + tag, sd, tr[:, :-2], p, y, predict=te[:, :-2])
    tr4 = matrix(early, "train", tr)
    te4 = matrix(full, "eval", te)
    for sd in seeds:
        both = np.r_[p, lag.background(p, len(tr), sd + 500)]
        more.fit(
            "H4P",
            sd,
            tr4,
            both,
            np.repeat([1.0, 0.0], n).astype("f4"),
            "binary:logistic",
            predict=te4,
        )
        more.fit("H4F", sd, tr4, p, np.log(train.freq.to_numpy("f4")), predict=te4)
        more.fit("H4D", sd, tr4, p, np.log1p((post.v4 / post.a).to_numpy("f4")), predict=te4)


def scores():
    score500.D = D2
    keys = ["LagNoD2", "LagNoD4", "LagNoDC", "LagAll4"]
    for key in keys:
        total = np.zeros(len(load(500, "ids")), "f8")
        for sd in seeds:
            if key == "LagAll4":
                p, f, k = "H4P", "H4F", "H4D"
            else:
                p, f, k = "LagP0", "LagF0", "H0" + key[-2:]
            total += (head(sd, p) * freq(head(sd, f)) * dep(head(sd, k))).astype("f8") / 5
        np.save(S / (key + ".npy"), total.astype("f4"))
    score500.analyze(keys)
    labels = keys + ["HybridPF", "HybridRec", "Hybrid"]

    def used(k):
        return D2 if k in keys else D

    z = pd.concat([pd.read_csv(used(k) / f"summary_{k}.csv") for k in labels])
    z.to_csv(D2 / "summary.csv", index=False)
    df = pd.concat([pd.read_parquet(used(k) / f"events_{k}.parquet") for k in labels])
    df.to_parquet(D2 / "paired_events.parquet", index=False)
    ev = pd.read_csv(R / "stats/event_clusters.csv").set_index("event_id").sort_index()
    pair = [(k, "HybridPF") for k in keys] + [
        ("LagNoDC", "LagNoD2"),
        ("LagNoDC", "LagNoD4"),
        ("LagNoD4", "LagNoD2"),
        ("Hybrid", "LagAll4"),
        ("Hybrid", "LagNoDC"),
        ("Hybrid", "HybridRec"),
        ("Hybrid", "HybridPF"),
    ]
    rows = []
    for (scope, target), a in df.query(
        "budget==.1 and target in ['native','cell','area','volume']"
    ).groupby(["scope", "target"]):
        den = a.pivot(index="event_id", columns="model", values="den").loc[ev.index, labels]
        assert np.array_equal(den.max(axis=1), den.min(axis=1))
        w = den.iloc[:, 0].to_numpy()
        ok = w > 0
        cap = a.pivot(index="event_id", columns="model", values="capture").loc[ev.index, labels]
        y = np.stack([(cap[k] - cap[r]).to_numpy()[ok] for k, r in pair], axis=1)
        inv, b = cluster_draws(ev.loc[ok, "basin"], 20000, 20261221)
        mean, pool = estimate_draws(y, w[ok], inv, b)
        for j, (k, r) in enumerate(pair):
            rows.append(
                dict(
                    scope=scope,
                    target=target,
                    budget=0.1,
                    n=ok.sum(),
                    model=k,
                    reference=r,
                    macro=y[:, j].mean(),
                    lo=np.quantile(mean[:, j], 0.025),
                    hi=np.quantile(mean[:, j], 0.975),
                    pooled=np.average(y[:, j], weights=w[ok]),
                    poollo=np.quantile(pool[:, j], 0.025),
                    poolhi=np.quantile(pool[:, j], 0.975),
                )
            )
    pd.DataFrame(rows).to_csv(D2 / "contrasts.csv", index=False)
    stamp("done", len(rows))


if __name__ == "__main__":
    fit()
    scores()
