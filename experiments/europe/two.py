"""Two-class event-label sensitivity with exactly the same frequency and occurrence heads."""

from settings import C, I, Q, R, X, load, meta, out, scales, seeds, stamp
import numpy as np
import pandas as pd
import time
import targets
import argparse
import xgboost as xgb


def labels():
    events = meta().query("outer_split=='dev'").sort_values("event_id").event_id.to_numpy()
    targets.ok = np.zeros(1240 * 1180, dtype=bool)
    targets.ok[load(5000, "ids")] = True
    w = pd.read_parquet(
        I / "wet_events.parquet",
        columns=["event_id", "pixel_n", "grid_index", "area_m2", "volume_cap20_m3"],
    )
    w = w[w.event_id.isin(events) & targets.ok[w.grid_index]]
    d = targets.stack(events, "dev", w)[["e", "gid", "a", "v"]]
    for m in scales:
        z = targets.aggregate(d, m)
        b = z.a * np.where((z.v / z.a) >= (1 - 1e-12), 2.0, 0.5)
        group = z.assign(b=b).groupby("gid")[["a", "b"]].sum()
        y = group.b / group.a
        train = pd.read_parquet(C / f"train_{m}.parquet")
        assert np.array_equal(load(m, "ids")[train.ix], group.index) and np.allclose(
            group.a, train.a, rtol=1e-9
        )
        out(m, "depthtwo", y.to_numpy("f4"))
        stamp("two-class targets", m, len(y))


def fit(m, threads):
    from fastpred import FastPred

    root = X / "models" / str(m)
    root.mkdir(exist_ok=True)
    y = np.log1p(load(m, "depthtwo"))
    xf = load(m, "X")
    ix = pd.read_parquet(C / f"train_{m}.parquet", columns=["ix"]).ix.to_numpy()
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
        objective="reg:squarederror",
    )
    data = xgb.QuantileDMatrix(xf[ix], label=y, nthread=threads, max_bin=256)
    for sd in seeds:
        mdl = root / f"D2_{sd}.ubj"
        pred = C / f"pred_{m}_{sd}_D2.npy"
        if mdl.exists() and pred.exists():
            continue
        start = time.monotonic()
        b = xgb.train(dict(**params, seed=sd), data, num_boost_round=400)
        b.save_model(mdl)
        try:
            fast = FastPred(b, threads)
        except (ImportError, OSError, ValueError):
            fast = None
        g = np.empty(len(xf), "f4")
        for j in range(0, len(g), 1500000):
            sl = slice(j, j + 1500000)
            g[sl] = fast.predict(xf[sl]) if fast else b.inplace_predict(xf[sl])
        q = np.arange(0, len(xf), 113)
        if fast and not np.array_equal(g[q].view("u4"), b.inplace_predict(xf[q]).view("u4")):
            fast = None
            g = b.inplace_predict(xf)
        tmp = pred.with_suffix(".tmp")
        with tmp.open("wb") as f:
            np.save(f, g)
        tmp.replace(pred)
        stamp("D2", m, sd, "elapsed", round(time.monotonic() - start, 2), "fast", fast is not None)


def evaluate():
    from evaluate import Test, cutoffs

    values = []
    cuts = []
    for m in scales:
        t = Test(m)
        w = load(m, "ns")
        score = np.zeros(len(w), "f8")
        for sd in seeds:

            def part(key):
                return np.load(C / f"pred_{m}_{sd}_{key}.npy", mmap_mode="r")

            s = part("P") * np.exp(part("F").clip(0, 4.5)) * np.expm1(part("D2").clip(0, 4))
            score += s.astype("f8") / len(seeds)
        score = score.astype("f4")
        for ct in cutoffs(score, w, [0.01, 0.02, 0.05, 0.1, 0.15, 0.2]):
            values.append(t.calc("all", score, "Full_two", ct))
            cuts.append(dict(**ct, scale_m=m, score="Full_two"))
        out(m, "twoscore", score)
    pd.concat(values, ignore_index=True).to_csv(R / "per_event_two.csv", index=False)
    pd.DataFrame(cuts).to_csv(Q / "cutoffs_two.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--labels", action="store_true")
    p.add_argument("--fit", nargs="+", type=int)
    p.add_argument("--evaluate", action="store_true")
    p.add_argument("--threads", type=int, default=4)
    a = p.parse_args()
    if a.labels:
        labels()
    for m in a.fit or []:
        fit(m, a.threads)
    if a.evaluate:
        evaluate()
