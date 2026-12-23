"""Quantify the effect of spatial averaging on the 1 m threshold for held-out floods."""

import numpy as np
import pandas as pd
from settings import C, Q, R, scales


def heldout_events(m, events):
    fields = ["gid", "e", "n", "a", "v", "deep20", "cell_v"]
    z = pd.read_parquet(C / f"test_{m}.parquet", columns=fields)
    deep = z.cell_v.to_numpy() > 0
    depth = z.v.to_numpy() / z.a.to_numpy()
    depth[np.abs(depth - 1) < 1e-12] = 1
    assert np.array_equal(deep, depth >= 1)
    z["missed"] = z.deep20 * ~deep
    z["added"] = np.maximum(z.v - z.deep20, 0.0) * deep
    d = z.groupby("e").agg(
        n_pixels=("n", "sum"),
        n_wet=("gid", "size"),
        a=("a", "sum"),
        v=("v", "sum"),
        deep20=("deep20", "sum"),
        cell_v=("cell_v", "sum"),
        missed=("missed", "sum"),
        added=("added", "sum"),
    )
    assert np.array_equal(d.index, events.index)
    assert np.allclose(d.deep20 + d.added - d.missed, d.cell_v, rtol=1e-10, atol=1e-4)
    d["scale_m"] = m
    d["event_id"] = events.event_id
    d["miss_pct"] = 100 * d.missed / d.deep20.replace(0, np.nan)
    d["shallow_pct"] = 100 * d.added / d.cell_v.replace(0, np.nan)
    return d


def compare(d, subset, m):
    baseline = d[d.scale_m == 5000].set_index("event_id").sort_index()
    b = d[d.scale_m == m].set_index("event_id").sort_index()
    assert b.index.equals(baseline.index)
    for field in ("a", "v", "deep20", "n_pixels"):
        assert np.allclose(b[field], baseline[field], rtol=1e-12, atol=1e-5)
    paired = (baseline.miss_pct - b.miss_pct).dropna()
    rows = b.loc[paired.index]
    groups, ix = np.unique(rows.basin, return_inverse=True)
    n = len(groups)
    rng = np.random.default_rng(20261221)
    counts = rng.multinomial(n, np.full(n, 1 / n), size=20000)

    def group(v):
        return np.einsum("ij,j->i", counts, np.bincount(ix, weights=v))

    interval = np.quantile(group(paired) / group(np.ones(len(ix))), [0.025, 0.975])
    pooled = np.quantile(group(paired * rows.deep20) / group(rows.deep20), [0.025, 0.975])
    return dict(
        subset=subset,
        scale_m=m,
        test_events=len(b),
        positive_native=len(paired),
        positive_cell=int((b.cell_v > 0).sum()),
        groups=n,
        mean_miss=b.miss_pct.mean(),
        pooled_miss=100 * b.missed.sum() / b.deep20.sum(),
        mean_shallow=b.shallow_pct.mean(),
        pooled_shallow=100 * b.added.sum() / b.cell_v.sum(),
        reduction_vs5=paired.mean(),
        lo=interval[0],
        hi=interval[1],
        pooled_reduction_vs5=np.average(paired, weights=rows.deep20),
        poollo=pooled[0],
        poolhi=pooled[1],
        lower=int((paired > 1e-8).sum()),
        higher=int((paired < -1e-8).sum()),
        equal=int((paired.abs() <= 1e-8).sum()),
    )


def main():
    events = pd.read_csv(Q / "test_ids.csv").set_index("e").sort_index()
    assert len(events) == 550 and events.event_id.is_unique
    clusters = pd.read_csv(R / "stats/event_clusters.csv").set_index("event_id")
    frame = pd.concat([heldout_events(m, events) for m in scales], ignore_index=True)
    frame.to_csv(R / "diagnostic_test.csv", index=False)
    frame = frame.join(clusters[["basin", "diagnosed10"]], on="event_id", validate="many_to_one")
    assert frame[["basin", "diagnosed10"]].notna().all().all()
    rows = []
    for subset, d in [("all", frame), ("omit10", frame[~frame.diagnosed10])]:
        rows.extend(compare(d, subset, m) for m in scales)
    pd.DataFrame(rows).to_csv(R / "threshold_loss.csv", index=False)


if __name__ == "__main__":
    main()
