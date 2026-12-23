"""Intersect nonzero GHSL pixels directly with the eligible equal-area 500 m grid.
Preserve population and built-up square metres by fractional source area.
"""

from settings import Q, R, X, load, out, stamp
from pathlib import Path
import numpy as np
import os
import pandas as pd
import rasterio as rio
from rasterio.windows import Window
from contextlib import ExitStack
from pyproj import Transformer
from numba import njit
from overlap import cover

D = Path(os.environ.get("FLOOD_EXPOSURE_INPUT", X / "exposure"))


@njit
def distribute(x, y, vals, lookup, totals):
    err = 0.0
    dmin = 5.0
    dmax = 0.0
    sums = np.zeros(2)
    within = 0
    for t in range(vals.shape[0]):
        k = t * 2
        xx = x[:, k : k + 2]
        yy = y[:, k : k + 2]
        if not np.isfinite(xx[0, 0]) or not np.isfinite(yy[1, 1]):
            continue
        c0 = int(np.floor(xx.min()))
        c1 = int(np.floor(xx.max()))
        r0 = int(np.floor(-yy.max()))
        r1 = int(np.floor(-yy.min()))
        if r0 >= 11800 or c0 >= 12400 or r1 < 0 or c1 < 0:
            continue
        if c1 - c0 > 3 or r1 - r0 > 3:
            continue
        a, b = 0.0, 0.0
        for r in range(r0, r1 + 1):
            for c in range(c0, c1 + 1):
                w = cover(x, y, 0, k, c, -r - 1.0)
                a += w
                if c >= 0 and c < 12400 and r >= 0 and r < 11800 and lookup[r, c] >= 0:
                    b += w
        if b <= 0:
            continue
        within += 1
        dmin = min(a, dmin)
        dmax = max(a, dmax)
        for z in range(2):
            sums[z] += vals[t, z] * b / a
        for r in range(max(0, r0), min(11800, r1 + 1)):
            for c in range(max(0, c0), min(12400, c1 + 1)):
                j = lookup[r, c]
                if j < 0:
                    continue
                w = cover(x, y, 0, k, c, -r - 1.0) / a
                for z in range(2):
                    totals[j, z] += vals[t, z] * w
        err = max(err, b / a - 1.0)
    return err, dmin, dmax, sums, within


def main():
    tiles = pd.read_csv(D / "tiles.csv")
    ids = load(500, "ids")
    lookup = np.full((11800, 12400), -1, "i4")
    lookup.ravel()[ids] = np.arange(len(ids), dtype="i4")
    trans = Transformer.from_crs("ESRI:54009", 3035, always_xy=True)
    arr = np.zeros((len(ids), 2), "f8")
    rows = []
    for tile, g in tiles.groupby("tile"):
        files = [D / (name + "_" + tile + ".tif") for name in ["POP", "BUILT_S"]]
        assert len(g) == 2
        if not all(f.exists() for f in files):
            raise FileNotFoundError(files)
        with ExitStack() as s:
            inp = [s.enter_context(rio.open(p)) for p in files]
            row, col = map(int, tile[1:].split("_C"))
            ox = -18041000 + (col - 1) * 1000000
            oy = 9000000 - (row - 1) * 1000000
            offsets = [
                (int((u.transform.c - ox) / 100), int((oy - u.transform.f) / 100)) for u in inp
            ]
            for q, (c0, r0) in zip(inp, offsets):
                assert (
                    q.crs.to_string() == "ESRI:54009"
                    and q.transform
                    == rio.transform.from_origin(ox + c0 * 100, oy - r0 * 100, 100, 100)
                )
                assert 0 <= c0 <= 10000 - q.width and 0 <= r0 <= 10000 - q.height

            def strip(q, off, i):
                left, top = off
                h = min(256, 10000 - i)
                data = np.zeros((h, 10000), dtype=q.dtypes[0])
                a, b = max(top, i), min(top + q.height, i + h)
                if a < b:
                    data[a - i : b - i, left : left + q.width] = q.read(
                        1, window=Window(0, a - top, q.width, b - a), masked=True
                    ).filled(0)
                return data

            sums = np.zeros(2)
            n = 0
            npos = 0
            worst = 0.0
            lo = 1.0
            hi = 0.0
            for i in range(0, 10000, 256):
                aa = [strip(q, a, i) for q, a in zip(inp, offsets)]
                assert aa[0].min() >= 0 and aa[1].min() >= 0 and aa[1].max() <= 10000.01
                r, c = np.nonzero((aa[0] > 0) | (aa[1] > 0))
                npos += len(r)
                for j in range(0, len(r), 120000):
                    b = slice(j, j + 120000)
                    x0 = ox + 100 * c[b]
                    y0 = oy - 100 * (r[b] + i)
                    xp = (
                        np.stack([x0, x0 + 100, x0, x0 + 100])
                        .reshape(2, 2, -1)
                        .transpose(0, 2, 1)
                        .reshape(2, -1)
                    )
                    yp = (
                        np.stack([y0, y0, y0 - 100, y0 - 100])
                        .reshape(2, 2, -1)
                        .transpose(0, 2, 1)
                        .reshape(2, -1)
                    )
                    x, y = trans.transform(xp, yp)
                    val = np.stack([a[r[b], c[b]] for a in aa], axis=1).astype("f8")
                    err, dmin, dmax, a, nwet = distribute(
                        (x - 1800000) / 500, (y - 6800000) / 500, val, lookup, arr
                    )
                    sums += a
                    n += nwet
                    lo = min(lo, dmin)
                    hi = max(hi, dmax)
                    worst = max(err, worst)
        assert worst < 1.0e-9 and lo > 0.036 and hi < 0.044
        rows.append(
            dict(
                tile=tile,
                source_nonzero=npos,
                touch=n,
                pop=sums[0],
                built_m2=sums[1],
                min_area=lo,
                max_area=hi,
            )
        )
        stamp(rows[-1])
    pd.DataFrame(rows).to_csv(Q / "ghsl_aggregate.csv", index=False)
    np.testing.assert_allclose(
        pd.DataFrame(rows)[["pop", "built_m2"]].sum(), arr.sum(axis=0), rtol=1e-8
    )
    stamp("population, built m2", arr.sum(axis=0), arr.max(axis=0))
    assert arr[:, 0].sum() > 300e6 and np.all(arr >= 0) and arr[:, 1].max() < 260000.0
    out(500, "exposure", arr.astype("f4"))
    pd.DataFrame(
        dict(gid=ids, population=arr[:, 0].astype("f4"), built_m2=arr[:, 1].astype("f4"))
    ).to_parquet(R / "GHSL500.parquet", index=False, compression="zstd")


if __name__ == "__main__":
    main()
