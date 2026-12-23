"""Independent checks on the frozen 500 m scores."""

from settings import C, Q, R, X, cols, load, seeds, stamp
import numpy as np
import pandas as pd
from score500 import D, score
from scipy.stats import spearmanr
import sys
from evaluate import cutoffs, choose
import rasterio as rio
import xgboost as xgb

folder = R / "legacy"
folder.mkdir(exist_ok=True)
cases = [
    "20231127_20231225_355",
    "20231211_20240101_358",
    "20231009_20231127_346",
    "20231127_20240101_356",
    "20240101_20240129_335",
    "20240909_20241118_366",
    "20240513_20240701_364",
    "20240325_20240527_352",
]
regions = [
    "Northern France",
    "United Kingdom",
    "Northern France",
    "Elbe–Weser",
    "Oder–Pomerania",
    "Central Europe",
    "Bavaria–Morava",
    "Elbe–Oder",
]


def event_checks():
    ids = load(500, "ids")
    with rio.open(X / "hydraulic/inputs/rp100_nonpermanent_500m.tif") as ds:
        assert ds.crs.to_epsg() == 3035 and ds.width == 12400
        v = ds.read(1).ravel()[ids]
        mask = np.asarray(v != ds.nodata, "u1")
    assert np.isfinite(v[mask > 0]).all() and (v[mask > 0] >= 0).all()
    v[mask == 0] = 0
    test = pd.read_parquet(C / "test_500.parquet")
    test0 = pd.read_csv(Q / "test_ids.csv").set_index("event_id")
    eids = ["JRC_" + i for i in cases]
    refs = test0.loc[eids].e.to_numpy()
    sub = test[test.e.isin(refs)]
    obs = sub.ix.to_numpy()
    res = []
    for name in ["Binary", "Rec", "Bal", "Full_four", "Full", "HistFD", "LISFLOOD_RP100"]:
        x = v if name == "LISFLOOD_RP100" else score(name)
        for support in ["all", "common"]:
            if support == "all" and name == "LISFLOOD_RP100":
                continue
            w = mask if support == "common" else load(500, "ns")
            ct = next(cutoffs(x, w, [0.10]))
            y = choose(x[obs], ct) * w[obs]
            for what, metric in [("cell", "cell_v"), ("native", "deep20")]:
                den = np.bincount(sub.e, sub[metric] * w[obs])[refs]
                cap = np.bincount(sub.e, sub[metric] * y)[refs]
                for j, i in enumerate(eids):
                    res.append(
                        dict(
                            event_id=i,
                            region=regions[j],
                            support=support,
                            model=name,
                            target=what,
                            total_m3=den[j],
                            capture=100 * cap[j] / den[j] if den[j] > 0 else np.nan,
                            **ct,
                        )
                    )
    z = pd.DataFrame(res)
    z.to_csv(folder / "eight_events.csv", index=False)
    assert len(z) == 208
    for tag in ["cell", "native"]:
        flat = z.query("support=='common' and target==@tag").pivot(
            index=["event_id", "region", "total_m3"], columns="model", values="capture"
        )
        flat.reset_index().set_index("event_id").loc[eids].to_csv(
            folder / ("case_coverage_" + tag + ".csv")
        )
    stamp("cases", mask.sum(), len(z))


def shap_area():
    terrain = R / "terrain"
    q = pd.read_csv(terrain / "contributions.csv").query("model!='A'")
    groups = q.drop_duplicates("field").set_index("field").loc[cols].group.tolist()
    samples = np.load(terrain / "shap_17_D.npz")
    mat = xgb.DMatrix(samples["X"], nthread=1)
    rows = []
    for sd in seeds:
        p = X / "models/additional" / f"A_{sd}.ubj"
        if not (C / f"more_A_{sd}.npy").is_file():
            raise FileNotFoundError("Missing prerequisite: check preceding stages.")
        b = xgb.Booster()
        b.load_model(p)
        b.set_param({"nthread": 1})
        v = b.predict(mat, pred_contribs=True)
        ref = b.predict(mat, output_margin=True)
        err = np.abs(v.sum(axis=1) - ref).max()
        assert err < 1.0e-4
        u = v[:, :-1]
        amean = np.abs(u).mean(axis=0)
        frac = amean / amean.sum() * 100
        for j, k in enumerate(cols):
            rows.append(
                dict(
                    scale_m=500,
                    seed=sd,
                    model="A",
                    field=k,
                    group=groups[j],
                    mean_abs=amean[j],
                    share=frac[j],
                    rho=spearmanr(samples["X"][:, j], u[:, j]).statistic,
                    n=len(v),
                    max_additivity_error=err,
                )
            )
        np.savez_compressed(
            terrain / f"shap_{sd}_A.npz",
            ix=samples["ix"],
            X=samples["X"],
            sv=u,
            expected=v[:, -1],
            margin=ref,
            features=np.array(cols),
        )
    df = pd.concat([q, pd.DataFrame(rows)], ignore_index=True)
    df.to_csv(terrain / "contributions.csv", index=False)
    g = df.groupby(["model", "seed", "group"]).share.sum().reset_index()
    assert np.allclose(g.groupby(["model", "seed"]).share.sum(), 100.0, atol=0.001)
    g.to_csv(terrain / "groups.csv", index=False)
    g.groupby(["model", "group"]).share.agg(["mean", "std"]).reset_index().to_csv(
        folder / "group_contributions.csv", index=False
    )
    stamp("SHAP area", len(g))


def metrics():
    test = pd.read_parquet(C / "test_500.parquet", columns=["e", "ix", "v", "a"])
    ix = test.ix.to_numpy()
    wet = np.unique(ix)
    cdf = pd.DataFrame(
        {
            "depth_m": [0, 0.5, 1, 1.5, 2, 3, 4, 5, 6],
            "residential": [0, 0.25, 0.4, 0.5, 0.6, 0.75, 0.85, 0.95, 1.0],
            "commercial": [0, 0.15, 0.3, 0.45, 0.55, 0.75, 0.9, 1, 1],
            "industrial": [0, 0.15, 0.27, 0.4, 0.52, 0.7, 0.85, 1, 1],
            "agriculture": [0, 0.3, 0.55, 0.65, 0.75, 0.85, 0.95, 1, 1],
        }
    )
    cdf.to_csv(folder / "depth_damage_curves.csv", index=False)
    weights = {
        k: test.a.to_numpy() * np.interp(test.v / test.a, cdf.depth_m, cdf[k])
        for k in cdf.columns[1:]
    }
    rows = []
    sectors = []
    for name in [
        "Binary",
        "Rec",
        "Bal",
        "Full_four",
        "Full",
        "Full_two",
        "Point",
        "PA",
        "Multi",
        "Poisson",
        "Thr",
        "Twv",
        "Twa",
        "Damage",
        "PAD",
        "PD",
    ]:
        if not (D / f"events_{name}.parquet").exists():
            raise FileNotFoundError(f"Missing event results for {name}")
        x = score(name)
        obs = np.sort(x[wet])
        vec = np.sort(np.asarray(x))
        n = len(wet)
        nn = len(x) - n
        lo = np.searchsorted(vec, obs, "left")
        hi = np.searchsorted(vec, obs, "right")
        auc = (0.5 * (lo + hi).sum() - 0.5 * n**2) / (n * nn)
        del vec, lo, hi
        rows.append(dict(model=name, auc=auc, wet=n, no_record_in_test=nn))
        c = next(cutoffs(x, load(500, "ns"), [0.1]))
        sel = choose(x[ix], c)
        for k, w in weights.items():
            den = np.bincount(test.e, w)
            num = np.bincount(test.e, w * sel)
            assert (den > 0).all()
            sectors.append(
                dict(
                    model=name,
                    sector=k,
                    n=len(den),
                    macro=100 * np.mean(num / den),
                    pooled=100 * num.sum() / den.sum(),
                )
            )
        stamp("AUC", name, round(auc, 5))
    pd.DataFrame(rows).to_csv(folder / "test_occurrence.csv", index=False)
    df = pd.DataFrame(sectors)
    df.to_csv(folder / "sector_proxies.csv", index=False)
    z = pd.read_csv(D / "summary.csv").query("scope=='all' and target=='damage' and budget==.1")
    p = z.merge(df.query("sector=='residential'"), on="model", validate="one_to_one")
    assert len(p) == len(rows) and np.allclose(p.pooled_x, p.pooled_y)


if __name__ == "__main__":
    for action in sys.argv[1:]:
        globals()[action]()
