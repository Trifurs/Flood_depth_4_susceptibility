"""Background pool eligibility on the full domain and perturbation refits on a paired sample."""

from settings import C, R, load, seeds, stamp
import numpy as np
import pandas as pd
from more import fit
from family import sampling
from labels_extra import damage
from evaluate import cutoffs, choose
import gc

D = R / "diagnostics"
D.mkdir(exist_ok=True)


def risk(frame, ck, preds, zone, sd):
    p, f, a, d = preds
    f = np.exp(f.clip(0, 4.5))
    d = np.expm1(d.clip(0, 4))
    a = np.expm1(a.clip(0, 9.5)) / 100.0
    e = frame[0].e.to_numpy()
    y = frame[0]
    dmg = damage(y.v / y.a) * y.a.to_numpy()
    rows = []
    for key, v in {
        "Rec": p * f,
        "Bal": p * f * np.sqrt(d.clip(min=1e-6)),
        "Full": p * f * d,
        "Binary": p,
        "PA": p * a,
        "PAD": p * a * d,
    }.items():
        ct = next(cutoffs(v[:ck], np.ones(ck, "u1"), [0.1]))
        z = choose(v[frame[1]], ct)
        for name, tgt in [
            ("damage", dmg),
            ("cell_v", y.cell_v),
            ("deep20", y.deep20),
            ("area", y.a),
            ("volume", y.v),
        ]:
            den = np.bincount(e, tgt)
            ok = den > 0
            num = np.bincount(e, tgt * z)
            rows.append(
                dict(
                    case=zone,
                    seed=sd,
                    score=key,
                    target=name,
                    n=ok.sum(),
                    macro=100 * np.mean(num[ok] / den[ok]),
                    pooled=100 * num.sum() / den.sum(),
                )
            )
    return rows


def main():
    d = pd.read_parquet(C / "train_500.parquet")
    p = d.ix.to_numpy()
    n = len(p)
    z = pd.read_parquet(C / "devrows.parquet")
    deep = np.bincount(
        np.searchsorted(p, z.ix.to_numpy()), z.v.to_numpy() * (z.v >= z.a), minlength=n
    )
    del z
    a = d.a.to_numpy()
    v = d.v.to_numpy()
    dep = d.depth.to_numpy()
    dist = {k: load(500, "dist_" + k) for k in ["wet", "single", "multi"]}
    dry = dist["wet"] > 0
    assert (~dry).sum() == n
    cases = {
        "B0": ("wet", 0, True),
        **{f"B_buf{k}": ("wet", k, True) for k in [5, 10, 20]},
        "C_ptm_clean_10": ("multi", 10, True),
        **{f"C_ptm_raw_{k}": ("multi", k, False) for k in [5, 10, 20]},
        "C_pt1_raw_10": ("single", 10, False),
    }
    rows = []
    for name, (kind, b, clean) in list(cases.items()) + [
        (f"Diag_{k}_{t}", (k, t, False))
        for k in ["single", "multi"]
        for t in [0, 5, 10, 15, 20, 30]
    ]:
        ok = dist[kind] > b * 1000
        if clean:
            ok &= dry
        wet = ok[p]
        rows.append(
            dict(
                case=name,
                buffer_km=b,
                source=kind,
                n_pool=ok.sum(),
                wet_cells=wet.sum(),
                wet_pct=100 * wet.mean(),
                area_pct=100 * a[wet].sum() / a.sum(),
                volume_pct=100 * v[wet].sum() / v.sum(),
                deep_pct=100 * deep[wet].sum() / deep.sum(),
            )
        )
    pd.DataFrame(rows).to_csv(D / "contamination.csv", index=False)
    stamp(rows[8])
    test, cal, t, ix = sampling()
    x = load(500, "X")
    xp = x[test]
    count = 40000
    files = []
    for sd in seeds:
        rng = np.random.default_rng(sd + 300)
        chosen = rng.choice(n, count, replace=False)

        def regress(q):
            return [
                fit("Sensitivity" + tag, sd, x, p[q], target[q], predict=xp, save=False)
                for tag, target in [
                    ("F", np.log(d.freq.to_numpy("f4"))),
                    ("A", np.log1p((a / 2500).astype("f4"))),
                    ("D", np.log1p(dep.astype("f4"))),
                ]
            ]

        def record(label, obs, neg, cond):
            occ = fit(
                "Occurrence" + label,
                sd,
                x,
                np.r_[p[obs], neg],
                np.r_[np.ones(len(obs), "f4"), np.zeros(len(neg), "f4")],
                "binary:logistic",
                predict=xp,
                save=False,
            )
            frame = pd.DataFrame(risk((t, ix), cal, [occ, *cond], label, sd))
            frame["n_wet_fit"] = len(obs)
            frame["n_bg_fit"] = len(neg)
            frame["overlap_drawn"] = np.count_nonzero(~dry[neg])
            frame.to_csv(D / f"fit_{label}_{sd}.csv", index=False)

        def pending(key):
            return not (D / f"fit_{key}_{sd}.csv").exists()

        cond = regress(chosen)
        for name, (kind, b, clean) in cases.items():
            if not pending(name):
                continue
            ok = dist[kind] > b * 1000
            if clean:
                ok &= dry
            neg = np.random.default_rng(sd + 900).choice(np.flatnonzero(ok), count, replace=False)
            record(name, chosen, neg, cond)
        pool = np.flatnonzero(dry)
        if sd in seeds[:3]:
            for name, ratio in [
                ("half", 0.5),
                ("double", 2.0),
                ("population_ratio", len(pool) / n),
            ]:
                if pending(name):
                    record(
                        name,
                        chosen,
                        np.random.default_rng(sd + 900).choice(
                            pool, int(round(count * ratio)), replace=False
                        ),
                        cond,
                    )
        for mode, weight in [
            ("uniform", np.ones(n)),
            ("shallow", 1.0 / np.maximum(dep, 0.05)),
            ("small", 1.0 / np.maximum(a / 250000.0, 1e-4)),
            ("distant", dist["single"][p].astype("f8") + 1000.0),
        ]:
            for f in [10, 20, 30]:
                name = f"omit_{mode}_{f}"
                drop = rng.choice(
                    n, int(round(n * f / 100)), replace=False, p=weight / weight.sum()
                )
                keep = np.ones(n, bool)
                keep[drop] = False
                obs = chosen[keep[chosen]]
                bg = rng.choice(np.r_[pool, p[drop]], len(obs), replace=False)
                if pending(name):
                    record(name, obs, bg, regress(obs))
        del pool
        gc.collect()
    a = pd.concat([pd.read_csv(i) for i in D.glob("fit_*.csv")], ignore_index=True)
    assert len(a) == (21 * 5 + 3 * 3) * 30
    a.to_csv(D / "background_runs.csv", index=False)
    a.groupby(["case", "score", "target"])[
        ["macro", "pooled", "n_wet_fit", "n_bg_fit", "overlap_drawn"]
    ].mean().reset_index().to_csv(D / "background.csv", index=False)


if __name__ == "__main__":
    main()
