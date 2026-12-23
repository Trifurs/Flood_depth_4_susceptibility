"""Split native pixels by projected area and retain the JRC quality flags.

Use the compiled overlap.cpp helper. The four projected corners define a
quadrilateral. This linearizes source arcs over one pixel (3 arc seconds).
Adjacent pixels share edges, including across neighbouring input files.
"""

from pathlib import Path
import argparse
import contextlib
import ctypes as c
import time
import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window
from native import BASE, HERE, DEFAULT, W, H, TO_EU, RR, VARS, files

DEST = HERE / "polygon"


def kernel():
    fn = c.CDLL(str(HERE / "overlap.dylib")).intersect
    fn.argtypes = [c.c_int, c.c_int] + [c.c_void_p] * 8
    fn.restype = c.c_int
    return fn


def split(sel, lons, lats, domain, fn):
    # Transform each necessary shared corner only once per strip.
    corners = np.zeros((sel.shape[0] + 1, sel.shape[1] + 1), dtype=bool)
    for q in (0, 1):
        for k in (0, 1):
            corners[q : q + sel.shape[0], k : k + sel.shape[1]] |= sel
    i, j = np.nonzero(corners)
    x = np.empty(corners.shape, dtype="f8")
    y = np.empty_like(x)
    x[i, j], y[i, j] = TO_EU.transform(lons[j], lats[i])
    del i, j
    ii, jj = np.nonzero(sel)
    top = (ii * len(lons) + jj).astype("i4")
    g = np.empty(len(top) * 4, "i4")
    src = np.empty_like(g)
    a = np.empty(len(g), "f8")
    err = np.zeros(1, "f8")
    n = fn(len(top), len(lons), *[q.ctypes.data for q in (top, x, y, domain, g, src, a, err)])
    assert n >= 0 and err[0] < 1e-4, (n, err)
    return ii, jj, g[:n], src[:n], a[:n], err[0]


def process(t, root, domain, fn):
    flag = HERE / "flags" / f"{t}_spurious_depth_areas.tif"
    rows = []
    log = dict(tile=t, max_abs_overlap_error_m2=0)
    with contextlib.ExitStack() as ctx:
        pw, *sets = [ctx.enter_context(rasterio.open(p)) for p in files(root, t) + [flag]]
        sp = sets.pop()
        assert pw.crs.to_epsg() == 4326 and pw.nodata == sp.nodata == 255
        assert all(
            s.transform == pw.transform and s.shape == pw.shape and s.crs == pw.crs
            for s in sets + [sp]
        )
        tf = pw.transform
        lons = tf.c + tf.a * np.arange(pw.width + 1)
        lats = tf.f + tf.e * np.arange(pw.height + 1)
        for start in range(0, pw.height, 512):
            win = Window(0, start, pw.width, min(512, pw.height - start))
            permanent = pw.read(1, window=win) == 1
            z = [s.read(1, window=win) for s in sets]
            sel = permanent.copy()
            for d in z:
                sel |= (d > 0) & (d < 100)
            if not np.any(sel):
                continue
            ii, jj, g, ix, a, maxerr = split(
                sel, lons, lats[start : start + int(win.height) + 1], domain, fn
            )
            log["max_abs_overlap_error_m2"] = max(maxerr, log["max_abs_overlap_error_m2"])
            if not len(g):
                continue
            gid, inv = np.unique(g, return_inverse=True)
            flagraw = sp.read(1, window=win)
            assert np.all((flagraw == 1) | (flagraw == 255) | (flagraw == 0))
            fl = flagraw[ii, jj][ix] == 1
            p = permanent[ii, jj][ix]
            row = {"gid": gid, "pw": np.bincount(inv, weights=a * p)}
            for rp, b in zip(RR, z):
                d = b[ii, jj][ix].astype("f8")
                wet = (d > 0) & (d < 100) & ~p
                v = np.minimum(d, 20) * a * wet
                row[f"n_{rp}"] = np.bincount(inv, weights=wet).astype("i4")
                for name, y in zip(VARS, [a * wet, v, v * (d >= 1), v * (d >= 2), v * (d >= 3)]):
                    row[f"{name}_{rp}"] = np.bincount(inv, weights=y)
                    row[f"flag_{name}_{rp}"] = np.bincount(inv, weights=y * fl)
            rows.append(pd.DataFrame(row))
    if not rows:
        return None, log
    data = pd.concat(rows, ignore_index=True).groupby("gid", as_index=False, sort=True).sum()
    for rp in RR:
        for v in VARS:
            log[f"{v}_{rp}"] = data[f"{v}_{rp}"].sum()
    return data, log


def merge(dest, blocks, logs):
    log = pd.concat(logs, ignore_index=True)
    log.to_csv(dest / "overlap_qa.csv", index=False)

    def get(cols):
        return pd.concat(
            (pd.read_parquet(p, columns=["gid", *cols], use_threads=False) for p in blocks),
            ignore_index=True,
        )

    w = get(["pw"])
    pw = w[w.pw > 0].groupby("gid", sort=True, as_index=False).sum()
    del w
    assert pw.pw.max() <= 250000.01
    pw.to_parquet(dest / "permanent_water.parquet", index=False, compression="zstd")
    for r in RR:
        fields = ["n", *VARS, *["flag_" + k for k in VARS]]
        q = get([f"{k}_{r}" for k in fields])
        q.columns = ["gid", *fields]
        x = q[q.n > 0].groupby("gid", sort=True, as_index=False).sum()
        del q
        a = x.a.to_numpy() + pw.set_index("gid").pw.reindex(x.gid, fill_value=0).to_numpy()
        print(
            "RP",
            r,
            "wet",
            len(x),
            "km2",
            x.a.sum() / 1e6,
            "km3",
            x.v.sum() / 1e9,
            "max(wet+PW)",
            a.max(),
            "flag pct",
            100 * x.flag_v.sum() / x.v.sum(),
            flush=True,
        )
        assert a.max() <= 250000.01
        for k in VARS:
            np.testing.assert_allclose(x[k].sum(), log[f"{k}_{r}"].sum(), rtol=1e-10)
            assert (x[k] >= x["flag_" + k] - 1e-6).all()
        assert (
            (x.v + 1e-6 >= x.d1).all()
            and (x.d1 + 1e-6 >= x.d2).all()
            and (x.d2 + 1e-6 >= x.d3).all()
        )
        x.to_parquet(dest / f"rp{r}_500m.parquet", index=False, compression="zstd")
        del x


def run(root, dest):
    tiles = pd.read_csv(HERE / "native/source_inventory.csv")
    cache = dest / "tiles"
    cache.mkdir(exist_ok=True, parents=True)
    with rasterio.open(BASE / "europe/domain500.tif") as s:
        domain = s.read(1)
    assert domain.flags.c_contiguous and domain.dtype == "uint8" and domain.shape == (H, W)
    fn = kernel()
    start = time.monotonic()
    files = []
    logs = []
    for k, t in enumerate(tiles.tile):
        p = cache / f"{t}.parquet"
        qa = cache / f"{t}.csv"
        if not qa.exists():
            d, log = process(t, root, domain, fn)
            if d is not None:
                d.to_parquet(p, index=False, compression="zstd")
                del d
            pd.DataFrame([log]).to_csv(qa, index=False)
        logs.append(pd.read_csv(qa))
        if p.exists():
            files.append(p)
        print(f"{k + 1}/{len(tiles)} {t}  {time.monotonic() - start:.1f}s", flush=True)
    merge(dest, files, logs)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=DEFAULT)
    p.add_argument("--dest", type=Path, default=DEST)
    a = p.parse_args()
    with rasterio.Env(GDAL_CACHEMAX=140000000):
        run(a.root, a.dest)
