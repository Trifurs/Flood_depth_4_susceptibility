"""Pointwise paired label contrasts for other area budgets. Fixed maps and no multiplicity correction."""

from settings import R, scales
import numpy as np
import pandas as pd
from pairs import estimate_draws


def run():
    z = pd.read_csv(R / "per_event.csv")
    c = pd.read_csv(R / "stats/event_clusters.csv").set_index("event_id")
    output = []
    for target, den in [("native_deep_pct", "native_deep_m3"), ("area_pct", "area_m2")]:
        y = z[z[den] > 0]
        v = y.pivot(
            index="event_id", columns=["scale_m", "budget", "score"], values=target
        ).sort_index()
        d = y.groupby("event_id")[den].first().reindex(v.index).to_numpy()
        assert v.notna().all().all()
        labels = c.loc[v.index, "basin"].to_numpy()
        from pairs import cluster_draws

        groups, mult = cluster_draws(labels, 20000, 20261221)
        for m in scales:
            for base in ["Rec", "Full_four"]:
                table = v[m].xs("Full", axis=1, level=1) - v[m].xs(base, axis=1, level=1)
                a, b = estimate_draws(table.to_numpy(), d, groups, mult)
                bounds = np.quantile(a, [0.025, 0.975], axis=0)
                pool = np.quantile(b, [0.025, 0.975], axis=0)
                for k, q in enumerate(table.columns):
                    vals = table[q]
                    output.append(
                        dict(
                            target=target,
                            n=len(d),
                            scale_m=m,
                            score="Full",
                            reference=base,
                            budget=q,
                            macro=vals.mean(),
                            lo=bounds[0, k],
                            hi=bounds[1, k],
                            pooled=np.average(vals, weights=d),
                            poollo=pool[0, k],
                            poolhi=pool[1, k],
                        )
                    )
    res = pd.DataFrame(output)
    benchmark = pd.read_csv(R / "stats/paired.csv").query(
        "subset=='all' and resample=='basin' and contrast=='label'"
    )
    check = res.query("budget==0.1").merge(
        benchmark, on=["target", "scale_m", "score", "reference", "budget"], validate="one_to_one"
    )
    assert len(check) == 16
    for key in ["macro", "lo", "hi", "pooled", "poollo", "poolhi"]:
        assert np.allclose(check[key + "_x"], check[key + "_y"], atol=1e-7, rtol=0), key
    res.to_csv(R / "budget_differences.csv", index=False)


if __name__ == "__main__":
    run()
