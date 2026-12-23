"""Exploratory sensitivity of native deep-volume capture to the area budget.
Use one family of 18 contrasts per score and estimand, retaining all event pairs."""

from settings import R, scales
import numpy as np
import pandas as pd
from pairs import cluster_draws, estimate_draws


def main():
    base = R / "resolution"
    base.mkdir(exist_ok=True)
    t = pd.read_csv(R / "per_event.csv").query("native_deep_m3>0")
    den = t.groupby("event_id").native_deep_m3.agg(["min", "max"]).sort_index()
    np.testing.assert_allclose(den["min"], den["max"], rtol=1e-7, atol=1e-7)
    w = den["min"].values
    c = pd.read_csv(R / "stats/event_clusters.csv").set_index("event_id").loc[den.index]
    inv, mult = cluster_draws(c.basin, 20000, 20261221)
    values = t.pivot(
        index="event_id", columns=["score", "budget", "scale_m"], values="native_deep_pct"
    ).loc[c.index]
    assert len(values) == 525 and values.notna().all().all()
    out = []
    for model in ["Rec", "Full_two", "Full_four", "Full"]:
        keys = [(b, m) for b in sorted(t.budget.unique()) for m in scales[1:]]
        a = np.stack([values[model, b, 500] for b, m in keys], axis=1)
        z = np.stack([values[model, b, m] for b, m in keys], axis=1)
        macro, pool = estimate_draws(a - z, w, inv, mult)
        for stat, mat, weight in [("macro", macro, None), ("pooled", pool, w)]:
            first = np.average(a, weights=weight, axis=0)
            second = np.average(z, weights=weight, axis=0)
            point = first - second
            se = np.std(mat, axis=0, ddof=1)
            q = np.quantile(np.max(np.abs(mat - point) / se, axis=1), 0.95)
            limits = np.quantile(mat, [0.025, 0.975], axis=0)
            for i, (b, m) in enumerate(keys):
                out.append(
                    dict(
                        score=model,
                        stat=stat,
                        n=len(values),
                        budget=b,
                        scale_m=500,
                        ref_scale_m=m,
                        fine=first[i],
                        reference=second[i],
                        delta=point[i],
                        lo=limits[0, i],
                        hi=limits[1, i],
                        sim_lo=point[i] - q * se[i],
                        sim_hi=point[i] + q * se[i],
                        family_size=len(keys),
                        critical=q,
                    )
                )
    res = pd.DataFrame(out)
    orig = pd.read_csv(base / "simultaneous.csv").query(
        "target=='native_deep_pct' and family=='resolution'"
    )
    k = res.query("score=='Full' and budget==.1").merge(
        orig, on=["stat", "ref_scale_m"], validate="one_to_one", suffixes=("_new", "_orig")
    )
    assert len(k) == 6 and len(res) == 144
    np.testing.assert_allclose(
        k[["delta", "lo_new", "hi_new"]], k[["estimate", "lo_orig", "hi_orig"]], atol=1e-7, rtol=0
    )
    res.to_csv(base / "scale_by_budget.csv", index=False)
    print(
        res.query("score=='Full' and ref_scale_m==5000 and stat=='macro'")
        .round(3)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
