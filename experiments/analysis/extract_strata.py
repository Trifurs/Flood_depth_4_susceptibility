"""Stratify the top decile of the frozen binary map by the conditional depth score.
Run: python extract_strata.py /path/to/run/next --out extract
"""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd


def fractional_bins(x, w, k, descending=False):
    """Return index and fractional weight arrays for equal-weight rank intervals.
    A tie crossing a boundary contributes the same fraction from every tied item.
    """
    key = -x if descending else x
    i = np.argsort(key, kind="stable")
    y = key[i]
    start = np.r_[0, np.flatnonzero(y[:-1] != y[1:]) + 1]
    size = np.diff(np.r_[start, len(i)])
    mass = np.add.reduceat(w[i], start)
    end = np.cumsum(mass)
    begin = np.r_[0.0, end[:-1]]
    assert (mass > 0).all()
    for left, right in zip(np.linspace(0, end[-1], k + 1)[:-1], np.linspace(0, end[-1], k + 1)[1:]):
        f = np.clip((np.minimum(end, right) - np.maximum(begin, left)) / mass, 0, 1)
        frac = np.repeat(f, size) * w[i]
        positive = frac > 1.0e-9
        assert np.isclose(frac[positive].sum(), end[-1] / k, rtol=0, atol=1.0e-5)
        yield i[positive], frac[positive]


def extract(root, folder):
    c = root / "cache"
    p = np.load(c / "scores/Binary.npy", mmap_mode="r")
    d = np.load(c / "scores/Dhat.npy", mmap_mode="r")
    assert len(p) == len(d) == 42063900
    cut = pd.read_csv(root / "results/primary/cut_Binary.csv", float_precision="round_trip")
    q = cut.loc[(cut.quota == "all") & (cut.budget == 0.1)].iloc[0]
    assert q.tie_fraction == 1
    high = np.flatnonzero(p >= np.float32(q.threshold))
    assert len(high) == len(p) // 10
    pp = p[high]
    dd = d[high]
    assert np.isfinite(dd).all() and dd.min() >= 0
    t = pd.read_parquet(c / "test_500.parquet", columns=["ix", "a", "v", "e"])
    test_ids = pd.read_csv(root / "qa/test_ids.csv").sort_values("e").event_id
    groups = (
        pd.read_csv(root / "results/stats/event_clusters.csv").set_index("event_id").loc[test_ids]
    )
    assert len(groups) == 550
    u = t.ix.to_numpy()
    yes = p[u] >= np.float32(q.threshold)
    vix = np.searchsorted(high, u[yes])
    assert np.array_equal(high[vix], u[yes])
    e = t.e.to_numpy()[yes]
    area = t.a.to_numpy()[yes]
    vol = t.v.to_numpy()[yes]
    wet = np.zeros(len(high), bool)
    wet[vix] = True
    one = np.ones(len(high), "f8")
    weights = np.zeros(len(high), "f8")
    total = np.zeros(len(high), "f8")
    rows = []
    ev = []
    for j, (ix, w) in enumerate(fractional_bins(pp, one, 10, descending=True), 1):
        for k, (iy, z) in enumerate(fractional_bins(dd[ix], w, 5), 1):
            idx = ix[iy]
            weights[idx] = z
            total[idx] += z
            sel = weights[vix]
            weights[idx] = 0.0
            a = np.bincount(e, weights=sel * area, minlength=len(groups))
            v = np.bincount(e, weights=sel * vol, minlength=len(groups))
            rows.append(
                dict(
                    p_band=j,
                    d_quintile=k,
                    weight=z.sum(),
                    recorded_weight=z[wet[idx]].sum(),
                    p_mean=np.average(pp[idx], weights=z),
                    d_hat_mean_m=np.average(dd[idx], weights=z),
                    p_min=pp[idx].min(),
                    p_max=pp[idx].max(),
                    d_hat_min=dd[idx].min(),
                    d_hat_max=dd[idx].max(),
                    flooded_m2=a.sum(),
                    volume_m3=v.sum(),
                )
            )
            ev.append(
                pd.DataFrame(
                    dict(
                        p_band=j,
                        d_quintile=k,
                        event_id=test_ids.to_numpy(),
                        basin=groups.basin.values,
                        former_diagnostic=groups.diagnosed10.values,
                        flooded_m2=a,
                        volume_m3=v,
                    )
                )
            )
    assert np.allclose(total, 1, atol=1e-8, rtol=0)
    st = pd.DataFrame(rows)
    ev = pd.concat(ev, ignore_index=True)
    assert np.isclose(st.volume_m3.sum(), vol.sum()) and np.isclose(st.flooded_m2.sum(), area.sum())
    assert np.isclose(st.recorded_weight.sum(), wet.sum()) and np.allclose(st.weight, len(p) / 500)
    st.to_csv(folder / "pd_strata.csv", index=False)
    ev.to_csv(
        folder / "pd_amounts.csv.gz",
        index=False,
        compression={"method": "gzip", "compresslevel": 7, "mtime": 1},
    )
    print(
        st.assign(d=st.volume_m3 / st.flooded_m2).pivot(
            index="p_band", columns="d_quintile", values="d"
        )
    )
    print(
        st.groupby("d_quintile")
        .agg(
            {
                "flooded_m2": "sum",
                "volume_m3": "sum",
                "p_mean": "mean",
                "d_hat_mean_m": "mean",
                "weight": "sum",
                "recorded_weight": "sum",
            }
        )
        .eval("d=volume_m3/flooded_m2")
        .eval("hit=recorded_weight/weight")
        .to_string()
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--out", type=Path, default=Path("extract"))
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    extract(a.root, a.out)
