"""Optional full-domain sampling experiment. Requires the fitted next/ directory
including 500 m predictors, development and test tables, five original binary models'
negative samples, frozen Binary scores, and the project's model-fitting module.
Usage: python refit.py /path/to/run/next /path/to/empty_output
"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np

root = Path(sys.argv[1]).resolve()
out = Path(sys.argv[2]).resolve()
out.mkdir(exist_ok=True, parents=True)
sys.path.insert(0, str(root / "code"))
from more import fit
from settings import load, seeds

c = root / "cache"
x = load(500, "X")
d = pd.read_parquet(c / "devrows.parquet", columns=["ix", "e"])
ix = d.ix.to_numpy()
ev = d.e.to_numpy()
assert (np.diff(ev) >= 0).all()
counts = np.bincount(ev)
assert len(counts) == 2274 and counts.min() > 0
pos = np.unique(ix)
assert np.array_equal(pos, pd.read_parquet(c / "train_500.parquet", columns=["ix"]).ix)
beg = np.cumsum(counts) - counts
test = pd.read_parquet(c / "test_500.parquet", columns=["ix", "a", "e"])
tid = test.ix.to_numpy()
u = np.unique(tid)
te = test.e.to_numpy()
areas = test.a.to_numpy()
tt = pd.read_csv(root / "qa/test_ids.csv").sort_values("e")
assert np.array_equal(tt.e, np.arange(550))
tt = tt[["event_id"]].merge(
    pd.read_csv(root / "results/stats/event_clusters.csv")[["event_id", "basin"]],
    on="event_id",
    validate="one_to_one",
    how="left",
)
assert len(tt) == 550 and tt.basin.notna().all()
tt["area_m2"] = np.bincount(te, areas)
outputs = []
curves = []


def record(z, scheme, seed, n):
    q = len(z) / 10
    assert q.is_integer()
    h = int(q)
    th = np.partition(z, len(z) - h)[len(z) - h]
    above = np.count_nonzero(z > th)
    tied = np.count_nonzero(z == th)
    frac = (h - above) / tied
    assert 0 <= frac <= 1
    hit = lambda j: (z[j] > th).astype("f8") + frac * (z[j] == th)
    a = np.bincount(te, areas * hit(tid))
    b = tt.area_m2.to_numpy()
    rows = tt.copy()
    rows["scheme"] = scheme
    rows["seed"] = seed
    rows["inside_m2"] = a
    outputs.append(rows)
    curves.append(
        dict(
            scheme=scheme,
            seed=seed,
            positive_cells=n,
            eligible=len(z),
            above=above,
            tied=tied,
            locations=len(u),
            wet_above=np.count_nonzero(z[u] > th),
            wet_tied=np.count_nonzero(z[u] == th),
        )
    )
    print(
        scheme,
        seed,
        n,
        100 * hit(u).mean(),
        100 * np.mean(a / b),
        100 * a.sum() / b.sum(),
        flush=True,
    )


sums = {k: np.zeros(len(x), "f8") for k in ["OnePerEvent", "UniformArea"]}
for sd in seeds:
    rng = np.random.default_rng(700000 + sd)
    ep = np.unique(ix[beg + rng.integers(0, counts)])
    area = np.sort(rng.choice(pos, len(ep), replace=False))
    neg = np.load(root / "models" / "500" / f"bg_{sd}.npy")[: len(ep)]
    assert not np.intersect1d(pos, neg).size
    for key, sel in [("OnePerEvent", ep), ("UniformArea", area)]:
        print("Run", key, sd, len(sel), flush=True)
        pred = fit(
            key,
            sd,
            x,
            np.r_[sel, neg],
            np.repeat([1.0, 0.0], len(sel)).astype("f4"),
            "binary:logistic",
            save=False,
        )
        sums[key] += pred.astype("f8") / len(seeds)
        record(pred, key, sd, len(sel))
for k, z in sums.items():
    record(z.astype("f4"), k, 0, None)
record(np.load(c / "scores/Binary.npy", mmap_mode="r"), "Binary", 0, len(pos))
pd.DataFrame(curves).to_csv(out / "thresholds.csv", index=False)
pd.concat(outputs).to_csv(out / "contributions.csv.gz", compression="gzip", index=False)
