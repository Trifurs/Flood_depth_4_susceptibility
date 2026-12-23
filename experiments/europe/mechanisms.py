"""Terrain associations on actual development support, stratified diagnostics, and exact TreeSHAP."""

from settings import C, R, X, candidate_cols, cols, load, scales, seeds, stamp
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
import xgboost as xgb
import gc

D = R / "terrain"
D.mkdir(exist_ok=True)


def corr(x, y):
    return float(np.corrcoef(x, y)[0, 1])


def ranks(x):
    return (rankdata(x) - 0.5) / len(x)


def residual(x, f):
    beta, _, rank, _ = np.linalg.lstsq(f, x, rcond=None)
    assert rank == f.shape[1] and np.isfinite(beta).all()
    r = x - np.einsum("ij,j->i", f, beta, optimize=False)
    assert np.isfinite(r).all()
    assert np.max(np.abs(np.einsum("ij,i->j", f, r, optimize=False))) < 1e-9 * len(r)
    return r


def landscape():
    rows = []
    vif = []
    for m in scales[::-1]:
        x = load(m, "X")
        tr = pd.read_parquet(C / f"train_{m}.parquet")
        p = tr.ix.to_numpy()
        layer = "HAND_HS10"
        h = x[:, cols.index(layer)]
        a = ranks(h)
        score = (a[p].mean() - 0.5) * np.sqrt(len(p) / (len(a) - len(p))) / a.std()
        rows.append(
            dict(scale_m=m, factor=layer, target="any", n=len(h), rho=score, partial=np.nan)
        )
        del a
        h0 = ranks(h[p])
        # Partial rank correlations control for retained terrain and rainfall variables.
        features = np.column_stack(
            [np.ones(len(p))]
            + [
                ranks(x[p, cols.index(k)])
                for k in ["Elev_m", "UPA_cell_max", "TPI_500m", "BIO12_MAP"]
            ]
        )
        for target, y in [
            ("freq", tr.freq),
            ("area", tr.a / (250000.0 * load(m, "ns")[p])),
            ("depth", tr.depth),
            ("vol", tr.v / (250000.0 * load(m, "ns")[p])),
        ]:
            z = ranks(y)
            rows.append(
                dict(
                    scale_m=m,
                    factor=layer,
                    target=target,
                    n=len(p),
                    rho=corr(h0, z),
                    partial=corr(residual(h0, features), residual(z, features)),
                )
            )
        del features
        gc.collect()
        j = np.random.default_rng(9327).choice(len(x), min(len(x), 420639), replace=False)
        f = pd.DataFrame(x[j], columns=cols)
        continuous = [k for k in cols if not k.startswith("C3S_")]
        f.corr(method="spearman").to_csv(D / f"rank_{m}.csv")
        for raw, cols0 in [("raw_continuous", continuous), ("raw_all", cols),
                           ("log_continuous", continuous)]:
            z = f[cols0].copy()
            if raw == "log_continuous":
                for k in [
                    "HAND_HS10",
                    "UPA_cell_max",
                    "Elev_m",
                ]:
                    if k in z:
                        z[k] = np.log1p(z[k].clip(lower=0))
            for k, v in zip(cols0, np.linalg.inv(z.corr()).diagonal()):
                vif.append(dict(scale_m=m, features=raw, field=k, n=len(z), vif=v))
        stamp(m, rows[-5:])
        pd.DataFrame(rows).to_csv(D / "correlation.csv", index=False)
        pd.DataFrame(vif).to_csv(D / "VIF.csv", index=False)


def shap_calc():
    rng = np.random.default_rng(42)
    x = load(500, "X")
    p = pd.read_parquet(C / "train_500.parquet", columns=["ix"]).ix.to_numpy()
    i = {"P": rng.choice(len(x), 6000, replace=False), "wet": rng.choice(p, 4000, replace=False)}
    groups = [
        "HAND",
        "Temperature",
        "Temperature",
        "Elevation",
        "Rainfall",
        "Rainfall",
        "Soil",
        "Catchment",
        "Rainfall",
        "Soil",
        "Terrain",
        "Rainfall",
        "Terrain",
        "Soil",
        "Soil",
        "Terrain",
        "Terrain",
        "HAND",
    ] + 5 * ["Land cover"]
    groups = [groups[candidate_cols.index(k)] for k in cols]
    rows = []
    summary = []
    for sd in seeds:
        for key in ["P", "F", "D", "D4"]:
            path = X / "models/500" / f"{key}_{sd}.ubj"
            if not path.exists():
                raise FileNotFoundError("Missing prerequisite: check preceding stages.")
            b = xgb.Booster()
            b.load_model(path)
            b.set_param({"nthread": 1})
            ix = i["P" if key == "P" else "wet"]
            a = x[ix]
            mat = xgb.DMatrix(a, nthread=1)
            val = b.predict(mat, pred_contribs=True, approx_contribs=False)
            ref = b.predict(mat, output_margin=True)
            err = np.abs(val.sum(axis=1) - ref).max()
            assert err < 1.0e-4
            u = val[:, :-1]
            amean = np.abs(u).mean(axis=0)
            frac = amean / amean.sum() * 100.0
            for j, k in enumerate(cols):
                rows.append(
                    dict(
                        scale_m=500,
                        seed=sd,
                        model=key,
                        field=k,
                        group=groups[j],
                        mean_abs=amean[j],
                        share=frac[j],
                        rho=spearmanr(a[:, j], u[:, j]).statistic,
                        n=len(a),
                        max_additivity_error=err,
                    )
                )
            np.savez_compressed(
                D / f"shap_{sd}_{key}.npz",
                ix=ix,
                X=a,
                sv=u,
                expected=val[:, -1],
                margin=ref,
                features=np.array(cols),
            )
            df = pd.DataFrame(rows)
            df.to_csv(D / "contributions.csv", index=False)
            df.groupby(["model", "seed", "group"]).share.sum().reset_index().to_csv(
                D / "groups.csv", index=False
            )
            stamp(sd, key, err, sum(v for k, v in zip(cols, frac) if k.startswith("HAND_")))


if __name__ == "__main__":
    landscape()
    shap_calc()
