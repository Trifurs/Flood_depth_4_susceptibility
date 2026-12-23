"""Evaluate matching per-seed and ensemble scores on wet test locations, with fixed independent stratified reference."""

from settings import C, R, load, seeds, stamp
import numpy as np
import pandas as pd
from family import sampling, store, F
from labels_extra import damage
from evaluate import cutoffs, choose
from scipy.stats import rankdata

names = [
    "XGBoost",
    "LightGBM",
    "CatBoost",
    "HistGBM",
    "RandomForest",
    "ExtraTrees",
    "QuadHead-MTNet",
    "ResNet",
    "MLP",
    "SplineGAM+Ridge",
    "Nystroem-RBF",
    "Logistic/Ridge",
    "KNN-25",
]
labels = [
    "XGBoost",
    "LightGBM",
    "CatBoost",
    "Histogram GBM",
    "Random Forest",
    "Extra Trees",
    "QuadHead-MTNet",
    "Tabular ResNet",
    "MLP",
    "Spline GAM",
    "RBF Kernel Ridge",
    "Logistic / Ridge",
    "K-Nearest Neighbors",
]
D = R / "benchmark"
D.mkdir(exist_ok=True)


def inputs(nm, sd):
    return store / (nm.replace("/", "_") + "_" + str(sd) + ".npy")


def get(v):
    p, lf, la, ld = v
    f = np.exp(lf.clip(0, 4.5))
    d = np.expm1(ld.clip(0, 4))
    a = np.expm1(la.clip(0, 9.5)) / 100
    return dict(
        Binary=p,
        Rec=p * f,
        Bal=p * f * np.sqrt(d.clip(min=1e-6)),
        Full=p * f * d,
        PA=p * a,
        PAD=p * a * d,
    )


def calc(name, sd, labels, test, cal, t, ix, save=True):
    pop = load(500, "exposure")
    dm = damage(t.v / t.a) * t.a.values
    ev = t.e.to_numpy()
    targets = dict(
        area=t.a,
        volume=t.v,
        cell=t.cell_v,
        native=t.deep20,
        damage=dm,
        built=dm * pop[t.ix, 1] / 250000.0,
        pop=t.a * pop[t.ix, 0] / 250000.0 * (t.cell_v > 0),
    )
    u = load(500, "dist_wet")[test] > 0
    rows = []
    for key, v in labels.items():
        assert np.isfinite(v).all()
        if name == "QuadHead-zero" and key not in ["Binary", "Rec", "PA"]:
            continue
        for zone, mask in [("all", np.ones(len(u), "u1")), ("unseen", u.astype("u1"))]:
            ct = next(cutoffs(v[:cal], mask[:cal], [0.1]))
            z = choose(v[ix], ct) * mask[ix]
            for target, w in targets.items():
                num = np.bincount(ev, w * z)
                den = np.bincount(ev, w * mask[ix])
                ok = den > 0
                rows.append(
                    dict(
                        family=name,
                        seed=sd,
                        scope=zone,
                        target=target,
                        score=key,
                        n=ok.sum(),
                        macro=100 * (num[ok] / den[ok]).mean(),
                        pooled=100 * num.sum() / den.sum(),
                        cut=ct["threshold"],
                        reference=mask[:cal].sum(),
                    )
                )
    tab = pd.DataFrame(rows)
    if save:
        tab.to_csv(D / f"{name.replace('/', '_')}_{sd}.csv", index=False)
    return tab


def checkref(test, cal, t, ix):
    from score500 import score

    w = load(500, "ns")
    stats = []
    for key in ["Rec", "Full", "Full_four", "Bal", "Binary"]:
        a = score(key)
        qs = a[test].copy()
        exact = next(cutoffs(a, w, [0.1]))
        ref = next(cutoffs(qs[:cal], w[:cal], [0.1]))
        selected = np.sum(choose(a, ref)) / len(a) * 100
        for k in ["cell_v", "deep20", "a", "v"]:
            den = np.bincount(t.e, t[k])
            ok = den > 0
            diff = choose(qs[ix], ref) - choose(qs[ix], exact)
            z = np.bincount(t.e, t[k] * diff)
            stats.append(
                dict(
                    model=key,
                    actual_area_percent=selected,
                    target=k,
                    macro_error_pp=100 * (z[ok] / den[ok]).mean(),
                    pooled_error_pp=100 * z.sum() / den.sum(),
                )
            )
    pd.DataFrame(stats).to_csv(D / "reference_check.csv", index=False)


def main():
    if not (C / "exposure_500.npy").is_file():
        raise FileNotFoundError("Missing prerequisite: check preceding stages.")
    test, cal, t, ix = sampling()
    assert np.array_equal(test, np.load(store / "support.npy"))
    done = set()
    qcheck = False
    while len(done) < 14 * 3:
        for nm in names + ["QuadHead-zero"]:
            for sd in seeds[:3]:
                f = inputs(nm, sd)
                if (nm, sd) in done or not f.exists() or not (F / (f.stem + ".csv")).exists():
                    continue
                if not (D / (f.stem + ".csv")).exists():
                    calc(nm, sd, get(np.load(f)), test, cal, t, ix)
                    stamp("benchmarked", nm, sd)
                done.add((nm, sd))
        if not qcheck and (C / "scores/Binary.npy").exists():
            checkref(test, cal, t, ix)
            qcheck = True
        if len(done) < 42:
            raise FileNotFoundError("Missing family results. Run the family models first.")
    rows = []
    ranks = []
    for nm in names + ["QuadHead-zero"]:
        for sd in seeds[:3]:
            rows.append(pd.read_csv(D / (inputs(nm, sd).stem + ".csv")))
        ens = {}
        for sd in seeds[:3]:
            for k, v in get(np.load(inputs(nm, sd))).items():
                ens[k] = ens.get(k, 0.0) + v.astype("f8") / 3
        out = calc(
            nm,
            "mean_map",
            {k: v.astype("f4") for k, v in ens.items()},
            test,
            cal,
            t,
            ix,
            save=False,
        )
        out.to_csv(D / (nm.replace("/", "_") + "_ensemble.csv"), index=False)
        if nm in names:
            ranks.append((rankdata(ens["Bal"][:cal]) - 0.5) / cal * 100)
    pd.DataFrame(np.corrcoef(ranks), columns=names, index=names).to_csv(D / "agreement.csv")
    np.savez_compressed(D / "rank13.npz", names=names, score=np.float32(ranks), test=test[:cal])
    allv = pd.concat(rows)
    allv.to_csv(D / "all.csv", index=False)
    means = (
        allv.groupby(["family", "scope", "target", "score"])[["macro", "pooled"]]
        .mean()
        .reset_index()
    )
    means.to_csv(D / "mean.csv", index=False)
    if not qcheck:
        checkref(test, cal, t, ix)
    stamp("all families complete")


if __name__ == "__main__":
    main()
