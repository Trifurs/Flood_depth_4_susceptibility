"""Compute 500 m targets, points and background definitions using the development partition only."""

from settings import C, I, Q, load, out, stamp
import json
import numpy as np
import pandas as pd
from numba import njit
import targets


def damage(x):
    return np.interp(
        x, [0, 0.5, 1, 1.5, 2, 3, 4, 5, 6], [0, 0.25, 0.40, 0.50, 0.60, 0.75, 0.85, 0.95, 1.0]
    )


@njit
def edt1(a):
    v = np.empty(a.shape[1], np.int32)
    z = np.empty(a.shape[1] + 1, np.float64)
    buf = np.empty(a.shape[1], np.float32)
    for i in range(len(a)):
        k = 0
        v[0] = 0
        z[0] = -np.inf
        z[1] = np.inf
        for q in range(1, len(v)):
            while True:
                j = v[k]
                s = (a[i, q] - a[i, j] + q * q - j * j) / (2.0 * (q - j))
                if s > z[k]:
                    break
                k -= 1
            k += 1
            v[k] = q
            z[k] = s
            z[k + 1] = np.inf
        k = 0
        for q in range(len(v)):
            while z[k + 1] < q:
                k += 1
            j = v[k]
            buf[q] = a[i, j] + (q - j) * (q - j)
        a[i, :] = buf


def distance(ix, name):
    from scipy.spatial import cKDTree

    ids = load(500, "ids")
    z = np.full((11800, 12400), 1e9, np.float32)
    z.ravel()[ids[ix]] = 0
    edt1(z)
    z = np.ascontiguousarray(z.T)
    edt1(z)
    v = np.sqrt(z[ids % 12400, ids // 12400]) * 500

    def xy(g):
        return np.c_[g % 12400, g // 12400]

    q = ids[::3245]
    check = cKDTree(xy(ids[ix])).query(xy(q))[0] * 500
    np.testing.assert_allclose(check, v[::3245], rtol=3e-7, atol=0.001)
    out(500, "dist_" + name, v)
    stamp("distance", name, len(ix), v.max())


def points():
    ids = load(500, "ids")
    dev = pd.read_csv(Q / "dev_ids.csv").event_id
    rows = []
    for key in ["single", "multi"]:
        z = np.load(I / ("points_" + key + "_dev.npz"), allow_pickle=True)
        ok = np.isin(z["event_id"], dev)
        xy = z["xy"][ok]
        g = ((6800000.0 - xy[:, 1]) // 500 * 12400 + (xy[:, 0] - 1800000.0) // 500).astype("i4")
        i = np.searchsorted(ids, g).clip(0, len(ids) - 1)
        v = ids[i] == g
        ix = np.unique(i[v]).astype("i4")
        rows.append(
            dict(
                points=key,
                sources=ok.sum(),
                in_domain=v.sum(),
                n_events=len(np.unique(z["event_id"][ok][v])),
                cells=len(ix),
            )
        )
        out(500, "points_" + key, ix)
        distance(ix, key)
    pd.DataFrame(rows).to_csv(Q / "points.csv", index=False)
    distance(pd.read_parquet(C / "train_500.parquet", columns=["ix"]).ix.to_numpy(), "wet")


def labels():
    events = pd.read_csv(Q / "dev_ids.csv").event_id
    targets.ok = np.zeros(1240 * 1180, bool)
    targets.ok[load(5000, "ids")] = True
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(3) as pool:
        data = list(pool.map(targets.getwet, events))
    n = list(map(len, data))
    d = pd.concat(data, ignore_index=True)
    del data
    ids = load(500, "ids")
    ix = np.searchsorted(ids, d.gid.to_numpy()).astype("i4")
    assert np.array_equal(ids[ix], d.gid)
    a = d.a.to_numpy()
    v = d.v.to_numpy()
    dep = v / a
    for k in [0.5, 1, 2]:
        dep[np.abs(dep - k) < 1e-12] = k
    z = pd.DataFrame(dict(ix=ix, e=np.repeat(np.arange(len(n), dtype=np.int16), n), a=a, v=v))
    z.to_parquet(C / "devrows.parquet", index=False)
    tr = pd.read_parquet(C / "train_500.parquet")
    dm = tr.depth.to_numpy()
    bin4 = lambda a: np.digitize(a, [0.5, 1.0, 2.0])
    codes = bin4(dm)
    med = np.array([np.median(dm[codes == j]) for j in range(4)])
    grp = (
        pd.DataFrame(
            dict(
                ix=ix,
                w=np.repeat(1.0 / np.array(n), n),
                damage=a * damage(dep),
                med=a * med[bin4(dep)],
            )
        )
        .groupby("ix")
        .sum()
    )
    assert np.array_equal(grp.index, tr.ix)
    grp["damage"] /= tr.a.values
    grp["med"] /= tr.a.values
    grp["after"] = np.array([0.25, 0.75, 1.5, 3.0])[codes]
    grp["aftermed"] = med[codes]
    grp["after2"] = np.where(dm >= 1.0, 2.0, 0.5)
    assert np.isclose(grp.w.sum(), len(events))
    grp["w"] /= grp.w.mean()
    grp.reset_index().to_parquet(C / "extra_500.parquet", index=False)
    bef = events.str.split("_").str[2].lt("20210101").to_numpy()
    aft = events.str.split("_").str[1].ge("20210101").to_numpy()

    def agg(where):
        return (
            z[where[z.e.to_numpy()]]
            .groupby("ix")
            .agg(freq=("e", "size"), a=("a", "sum"), v=("v", "sum"))
            .reset_index()
        )

    assert (bef & aft).sum() == 0
    for k, where in [("lag_features", bef), ("lag_outcomes", aft)]:
        agg(where).to_parquet(C / (k + ".parquet"), index=False)
    meta = dict(
        dev_rows=len(z),
        medians=med.tolist(),
        n_pre=int(bef.sum()),
        n_post=int(aft.sum()),
        n_excluded=int((~(bef | aft)).sum()),
        kish=float(len(grp) ** 2 / (grp.w**2).sum()),
    )
    stamp(meta)
    (Q / "labels_extra.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    labels()
    points()
