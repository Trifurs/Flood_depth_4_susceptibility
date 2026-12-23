"""Matched 500 m model-family comparison. Fixed balanced training sets and fixed stratified support reference, every wet test location scored."""

from settings import C, R, X, load, seeds, stamp
import numpy as np
import os
import pandas as pd
import time
from evaluate import cutoffs, choose
import sys
import gc
from labels_extra import damage

jobs = int(os.getenv("FAMILY_THREADS", "2"))
F = R / "families"
F.mkdir(exist_ok=True)
store = C / "families"
store.mkdir(exist_ok=True)


def sampling():
    gid = load(500, "ids")
    base = load(5000, "ids")
    n = len(gid)
    assert len(base) * 100 == n
    rand = np.random.default_rng(871535).integers(0, 100, size=len(base))
    targets = (base // 1240 * 10 + rand // 10) * 12400 + base % 1240 * 10 + rand % 10
    cal = np.searchsorted(gid, targets).astype("i4")
    assert np.array_equal(gid[cal], targets)
    tst = pd.read_parquet(C / "test_500.parquet", columns=["e", "ix", "a", "v", "deep20", "cell_v"])
    wet = np.unique(tst.ix.to_numpy())
    test = np.r_[cal, wet].astype("i4")
    ix = np.searchsorted(wet, tst.ix.values) + len(cal)
    assert np.array_equal(test[ix], tst.ix.values)
    return test, len(cal), tst, ix


def training(sd, d, n=40000):
    rng = np.random.default_rng(sd + 427)
    col = d.ix.to_numpy("i4")
    a = rng.choice(len(d), n, replace=False)
    pos = col[a]
    bg = (
        np.load(X / "models/500" / f"bg_{sd}.npy")[:n]
        if (X / "models/500" / f"bg_{sd}.npy").exists()
        else None
    )
    if bg is None:
        mask = np.ones(len(load(500, "ids")), bool)
        mask[col] = False
        bg = np.random.default_rng(sd).choice(np.flatnonzero(mask), len(d), replace=False)[:n]
    assert not np.intersect1d(bg, col).size
    rows = d.iloc[a]
    ys = [
        np.repeat([1, 0], n).astype("f4"),
        np.log(rows.freq.to_numpy("f4")),
        np.log1p((rows.a.to_numpy() / 2500.0).astype("f4")),
        np.log1p(rows.depth.to_numpy("f4")),
    ]
    return np.r_[pos, bg].astype("i4"), ys


def scale(x, xp):
    a = x.mean(axis=0, dtype="f8").astype("f4")
    b = x.std(axis=0, dtype="f8").astype("f4")
    return (x - a) / np.maximum(b, 1e-6), (xp - a) / np.maximum(b, 1e-6)


def evaluate(tst, ix, cal, output, family, sd):
    e = tst.e.to_numpy()
    rows = []
    p, lf, la, ld = output
    f = np.exp(lf.clip(0, 4.5))
    a = np.expm1(la.clip(0, 9.5)) / 100
    d = np.expm1(ld.clip(0, 4))
    labels = {"Binary": p, "Rec": p * f, "PA": p * a}
    if not family.endswith("zero"):
        labels.update(
            PD=p * d,
            Full=p * f * d,
            Bal=p * f * np.sqrt(d.clip(min=1e-6)),
            PAD=p * a * d,
            Damage=p * a * damage(d),
        )
    for key, vals in labels.items():
        vals = vals.astype("f4")
        vals[vals == 0] = 0.0
        ct = next(cutoffs(vals[:cal], np.ones(cal, "u1"), [0.1]))
        sel = choose(vals[ix], ct)
        for target in ["a", "v", "deep20", "cell_v"]:
            v = tst[target].to_numpy()
            den = np.bincount(e, v)
            num = np.bincount(e, v * sel)
            ok = den > 0
            cap = 100 * num[ok] / den[ok]
            rows.append(
                dict(
                    family=family,
                    seed=sd,
                    score=key,
                    target=target,
                    n=len(cap),
                    macro=cap.mean(),
                    pooled=100 * num.sum() / den.sum(),
                    reference=cal,
                    threshold=ct["threshold"],
                    fraction=ct["tie_fraction"],
                )
            )
    return pd.DataFrame(rows)


def nnfit(name, sd, x, y, xp):
    import nets

    nets.torch.set_num_threads(jobs)
    if name.startswith("Quad"):
        ne = y[0].size // 2
        ext = [np.r_[v, np.zeros(ne, "f4")] for v in y[1:]]
        if name.endswith("zero"):
            ext[-1].fill(0.0)
        return nets.train_quad_head(
            x, y[0], *ext, xp, epochs=20, seed=sd, coefficient=0.0 if name.endswith("zero") else 2.0
        )
    model = nets.TabMLP if name == "MLP" else nets.TabResNet
    return [
        nets.train_single(model, x[: len(v)], v, xp, j == 0, epochs=16, seed=sd + j)
        for j, v in enumerate(y)
    ]


def fit_std(name, sp, x, y, xp):
    cls, reg = sp[3:]
    res = []
    for j, t in enumerate(y):
        est = cls() if j == 0 else reg()
        if (
            name
            in (
                "RandomForest",
                "ExtraTrees",
                "Nystroem-RBF",
                "SplineGAM+Ridge",
                "Logistic/Ridge",
                "KNN-25",
            )
            and j == 1
        ):
            t = np.stack(y[1:], axis=1)
        est.fit(x[: len(t)], t)
        preds = []
        for i in range(0, len(xp), 25000):
            batch = xp[i : i + 25000]
            kwargs = dict(thread_count=jobs) if name == "CatBoost" else {}
            pred = (
                est.predict_proba(batch, **kwargs)[:, 1] if j == 0 else est.predict(batch, **kwargs)
            )
            preds.append(pred.astype("f4"))
        if t.ndim == 2:
            res.extend(np.concatenate(preds).T)
            break
        res.append(np.concatenate(preds))
    return res


def main(mode):
    if mode == "neural":
        import nets

        stamp("torch", nets.torch.__version__, nets.get_device())
        config = [(s, True) for s in ["QuadHead-MTNet", "QuadHead-zero", "MLP", "ResNet"]]
    else:
        from specs import specs_for
    test, cal, tst, ix = sampling()
    np.save(store / "support.npy", test)
    d = pd.read_parquet(C / "train_500.parquet")
    xf = load(500, "X")
    xp = xf[test]
    for sd in seeds[:3]:
        a, y = training(sd, d)
        x = xf[a]
        np.save(store / f"training_{sd}.npy", a)
        z, zp = scale(x, xp)
        if mode != "neural":
            config = specs_for(sd, jobs)
        for sp in config:
            name, scaled = sp[:2]
            if mode == "std" and name == "KNN-25" or mode == "knn" and name != "KNN-25":
                continue
            key = name.replace("/", "_") + "_" + str(sd)
            f = F / (key + ".csv")
            if f.exists():
                continue
            t = time.time()
            stamp("start", name, sd)
            saved = store / (key + ".npy")
            if saved.is_file():
                res = np.load(saved)
                assert res.shape == (4, len(test)) and np.isfinite(res).all()
                evaluate(tst, ix, cal, res, name, sd).to_csv(f, index=False)
                stamp("verified cached", name, sd)
                continue
            if mode == "neural":
                res = nnfit(name, sd, z, y, zp)
            elif mode == "knn":
                from near import nearest

                res = nearest(z, y, zp, jobs)
            else:
                res = fit_std(name, sp, z if scaled else x, y, zp if scaled else xp)
            assert len(res) == 4 and all(
                v.shape == (len(test),) and np.isfinite(v).all() for v in res
            )
            np.save(store / (key + ".npy"), np.array(res, "f4"))
            tab = evaluate(tst, ix, cal, res, name, sd)
            tab.to_csv(f, index=False)
            stamp("done", name, sd, round(time.time() - t, 2))
            del res
            gc.collect()


if __name__ == "__main__":
    main(sys.argv[1])
