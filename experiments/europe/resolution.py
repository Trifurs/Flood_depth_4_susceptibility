"""Separate coarsening the ranking surface from refitting at coarser supports.
Also compute simultaneous error bands for finite sets of common-endpoint contrasts.
"""

from settings import R, load, remap, scales, stamp
import numpy as np
import pandas as pd
from score500 import cutoffs, score
from evaluate import Test
from pairs import cluster_draws, estimate_draws

folder = R / "resolution"
folder.mkdir(exist_ok=True)


def rerank():
    out = []
    checks = []
    for m in scales[1:]:
        n = load(m, "ns")
        ids = load(m, "ids")
        f = load(500, "ids")
        j = remap(f, m)
        test = Test(m)
        assert np.array_equal(np.bincount(j)[ids], n)
        for k in ["Rec", "Full_four", "Full", "Bal", "Binary"]:
            v = np.bincount(j, weights=score(k))[ids]
            mean = np.asarray(v / n, dtype="f4")
            ct = next(cutoffs(mean, n, [0.1]))
            u = test.calc("all", mean, k, ct)
            out.append(u)
            checks.append(dict(scale_m=m, model=k, **ct))
        del j, test
        stamp(m, "frozen-score aggregation")
    pd.DataFrame(checks).to_csv(folder / "thresholds.csv", index=False)
    pd.concat(out).to_csv(folder / "mean_score_events.csv", index=False)


def compare():
    d = pd.read_csv(R / "per_event.csv").query("budget==.1")
    a = pd.read_csv(folder / "mean_score_events.csv")
    ev = pd.read_csv(R / "stats/event_clusters.csv").set_index("event_id").sort_index()
    rows = []
    sets = []
    for target, den in [
        ("native_deep_pct", "native_deep_m3"),
        ("area_pct", "area_m2"),
        ("all_volume_pct", "total_m3"),
    ]:
        y = d.pivot(index="event_id", columns=["scale_m", "score"], values=target).reindex(ev.index)
        r = a.pivot(index="event_id", columns=["scale_m", "score"], values=target).reindex(ev.index)
        q = d.groupby("event_id")[den].first().reindex(ev.index)
        ok = q > 0
        assert np.allclose(q, a.groupby("event_id")[den].first().reindex(ev.index))
        assert y.loc[ok].notna().all().all() and r.loc[ok].notna().all().all()
        w = q[ok].to_numpy()
        y = y.loc[ok]
        r = r.loc[ok]
        inv, c = cluster_draws(ev.loc[ok, "basin"], 20000, 20261221)

        def describe(z, meta, dst, sim=False):
            z = np.stack(z, axis=1)
            b, p = estimate_draws(z, w, inv, c)
            for stat, values, x in [
                ("macro", z.mean(axis=0), b),
                ("pooled", np.average(z, axis=0, weights=w), p),
            ]:
                se = x.std(axis=0, ddof=1)
                if sim:
                    err = np.abs((x - values) / se)
                    assert np.isfinite(err).all()
                    crit = np.quantile(err.max(axis=1), 0.95)
                for j, row in enumerate(meta):
                    lo, hi = np.quantile(x[:, j], [0.025, 0.975])
                    v = dict(
                        target=target, n=len(w), stat=stat, **row, estimate=values[j], lo=lo, hi=hi
                    )
                    if sim:
                        v.update(
                            family_size=len(values),
                            se=se[j],
                            critical=crit,
                            sim_lo=values[j] - se[j] * crit,
                            sim_hi=values[j] + se[j] * crit,
                        )
                    dst.append(v)

        z = []
        meta = []
        for m, k in r.columns:
            g = y[500, k] - r[m, k]
            h = r[m, k] - y[m, k]
            t = y[500, k] - y[m, k]
            assert np.allclose(g + h, t)
            for stage, v in [
                ("fine", y[500, k]),
                ("coarsened", r[m, k]),
                ("coarse_fit", y[m, k]),
                ("fine_minus_coarsened", g),
                ("coarsened_minus_coarse_fit", h),
                ("fine_minus_coarse_fit", t),
            ]:
                z.append(v)
                meta.append(dict(model=k, grid_m=m, stage=stage))
        describe(z, meta, rows)
        z = []
        meta = []
        for k in ["Rec", "Full_four"]:
            for m in scales:
                z.append(y[m, "Full"] - y[m, k])
                meta.append(dict(family="labels", reference=k, scale_m=m, ref_scale_m=m))
        describe(z, meta, sets, True)
        z = [y[500, "Full"] - y[m, "Full"] for m in scales[1:]]
        describe(
            z,
            [
                dict(family="resolution", reference="Full", scale_m=500, ref_scale_m=m)
                for m in scales[1:]
            ],
            sets,
            True,
        )
    pd.DataFrame(rows).to_csv(folder / "fixed_model.csv", index=False)
    z = pd.DataFrame(sets)
    z.to_csv(folder / "simultaneous.csv", index=False)
    a = pd.read_csv(R / "stats/paired.csv").query(
        "resample=='basin' and subset=='all' and score=='Full'"
    )
    b = z.query("stat=='macro'").merge(
        a,
        on=["target", "scale_m", "ref_scale_m", "reference"],
        suffixes=["", "_ref"],
        validate="one_to_one",
    )
    assert len(b) == 33
    for k, ref in [("estimate", "macro"), ("lo", "lo_ref"), ("hi", "hi_ref")]:
        assert np.allclose(b[k], b[ref], atol=1e-7)
    stamp("checked", len(rows), len(z))


if __name__ == "__main__":
    rerank()
    compare()
