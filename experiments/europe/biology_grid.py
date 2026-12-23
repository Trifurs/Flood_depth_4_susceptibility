"""30 arcsecond bioclimatic normals. Exact planar polygon-intersection quadrature on eligible 500 m cells."""

from settings import C, Q, X, candidate_cols, clim, load, out, remap, stamp
from pathlib import Path
import json
import numpy as np
import os
import pandas as pd
from overlap import cover
from numba import njit
from pyproj import Transformer
import rasterio as rio
from rasterio.windows import Window
from concurrent.futures import ThreadPoolExecutor
from numpy.lib.format import open_memmap
from rasterio.transform import from_origin

D = Path(os.environ.get("FLOOD_CLIMATE_INPUT", X / "climate"))
names = clim[:4]
assert names == ["BIO01_MAT", "BIO04_Tseas", "BIO12_MAP", "BIO15_Pseas"]
biocols = [candidate_cols.index(k) for k in names]
fwd = Transformer.from_crs(4326, 3035, always_xy=True)
inv = Transformer.from_crs(3035, 4326, always_xy=True)


def read():
    src = []
    for k in [1, 4, 12, 15]:
        with rio.open(D / f"wc2.1_30s_bio_{k}.tif") as z:
            assert z.shape == (21600, 43200) and z.crs.to_epsg() == 4326
            assert z.transform.almost_equals(from_origin(-180, 90, 1 / 120, 1 / 120))
            arr = z.read(1, window=Window(150 * 120, 0, 108 * 120, 65 * 120), masked=True).astype(
                np.float32
            ).filled(np.nan) * np.float32(z.scales[0]) + np.float32(z.offsets[0])
            arr[abs(arr) > 100000] = np.nan
            stamp(
                z.name,
                z.scales,
                z.offsets,
                z.nodata,
                z.dtypes,
                np.nanmin(arr),
                np.nanmean(arr),
                np.nanmax(arr),
            )
            src.append(arr)
    return np.stack(src)


@njit(nogil=True)
def accum(rows, cs, spx, spy, x, y, r0, c0, raw):
    out = np.full((len(rows), 5), np.nan, np.float32)
    err = 0.0
    for k in range(len(rows)):
        i = rows[k]
        j = cs[k]
        sums = np.zeros(4, np.float64)
        count = np.zeros(4, np.float64)
        total = 0.0
        for b in range(int(np.floor(spy[k, 0] - 0.003)), int(np.ceil(spy[k, 1] + 0.003))):
            for q in range(int(np.floor(spx[k, 0] - 0.003)), int(np.ceil(spx[k, 1] + 0.003))):
                t = cover(x, y, b, q, j, -i - 1.0)
                total += t
                if t <= 1e-12:
                    continue
                for u in range(4):
                    v = raw[u, b + r0, q + c0]
                    if np.isfinite(v):
                        sums[u] += v * t
                        count[u] += t
        for u in range(4):
            if count[u] > 1.0e-8:
                out[k, u] = sums[u] / count[u]
        out[k, 4] = min(1.0, count.min())
        err = max(err, abs(total - 1))
    return out, err


def block(job):
    i, j = job
    sub = mask[i : i + 256, j : j + 256]
    r, c = np.nonzero(sub)
    h, w = sub.shape
    left, top = 1800000 + j * 500, 6800000 - i * 500
    lon, lat = inv.transform(
        *np.meshgrid(left + 500 * np.arange(w + 1), top - 500 * np.arange(h + 1))
    )

    def spans(g):
        v = np.array([g[r, c], g[r, c + 1], g[r + 1, c], g[r + 1, c + 1]])
        z = np.column_stack((v.min(axis=0), v.max(axis=0)))
        a = int(np.floor(z.min() - 0.003))
        b = int(np.ceil(z.max() + 0.003))
        return z - a, a, b

    sx, c0, c1 = spans((lon + 30) * 120)
    sy, r0, r1 = spans((90 - lat) * 120)
    assert 0 <= c0 < c1 <= raw.shape[2] and 0 <= r0 < r1 <= raw.shape[1], (c0, c1, r0, r1)
    x, y = fwd.transform(
        *np.meshgrid(-30.0 + np.arange(c0, c1 + 1) / 120.0, 90.0 - np.arange(r0, r1 + 1) / 120.0)
    )
    a, err = accum(r, c, sx, sy, (x - left) / 500.0, (y - top) / 500.0, r0, c0, raw)
    assert err < 1e-6, (err, job)
    index = np.searchsorted(ids, ((r + i) * 12400 + c + j).astype("i4"))
    return index, a, err


def build500():
    global ids, mask, raw
    raw = read()
    ids = load(500, "ids")
    mask = np.zeros((11800, 12400), bool)
    mask.ravel()[ids] = True
    jobs = [
        (i, j)
        for i in range(0, 11800, 256)
        for j in range(0, 12400, 256)
        if mask[i : i + 256, j : j + 256].any()
    ]
    values = np.full((len(ids), 4), np.nan, "f4")
    frac = np.full(len(ids), -1.0, "f4")
    maxerr = 0.0
    stamp("regrid", len(jobs))
    block(jobs[0])
    with ThreadPoolExecutor(6) as pool:
        for k, (idx, a, err) in enumerate(pool.map(block, jobs)):
            maxerr = max(err, maxerr)
            values[idx] = a[:, :4]
            frac[idx] = a[:, 4]
            if not k % 200:
                stamp(k, maxerr)
    assert frac.min() >= 0 and frac.max() <= 1 and np.isfinite(values).all(axis=1).mean() > 0.93
    out(500, "BIO", values)
    out(500, "coverage", frac)
    (Q / "worldclim_geometry.json").write_text(
        json.dumps(
            dict(
                cells=len(ids),
                max_overlap_error=maxerr,
                all_missing=int(np.isnan(values).all(axis=1).sum()),
                full_coverage=int((frac >= 0.999999).sum()),
            ),
            indent=2,
        )
    )
    del raw, mask


def coarsen(m):
    g = load(500, "ids")
    ids = load(m, "ids")
    z = load(500, "BIO")
    nr = len(ids)
    result = np.full((nr, 4), np.nan, "f4")
    dim = (12400 // (m // 500)) * (11800 // (m // 500))
    lookup = np.full(dim, -1, "i4")
    lookup[ids] = np.arange(nr, dtype="i4")
    idx = lookup[remap(g, m)]
    assert idx.min() >= 0 and np.array_equal(np.bincount(idx), load(m, "ns"))
    for k in range(4):
        vals = z[:, k].copy()
        ok = np.isfinite(vals)
        counts = np.bincount(idx, ok, minlength=nr)
        vals[~ok] = 0.0
        sums = np.bincount(idx, vals, minlength=nr)
        result[:, k] = sums / np.where(counts, counts, np.nan)
        assert np.isclose(np.nansum(counts * result[:, k]), np.sum(vals, dtype=float), rtol=1e-6)
    out(m, "BIO", result)


def design(m):
    template = json.loads((Q / f"design_{m}.json").read_text())
    before = load(m, "X")
    if template["columns"] != candidate_cols or before.shape[1] != len(candidate_cols):
        raise ValueError("Reaggregate climate before screening the candidate matrix")
    coarse = load(m, "climate5min")
    a = load(m, "BIO")
    tmp = C / f"X_{m}.tmp"
    new = open_memmap(tmp, mode="w+", dtype="f4", shape=before.shape)
    for j in range(0, len(new), 1000000):
        new[j : j + 1000000] = before[j : j + 1000000]
    audit = []
    for q, k in enumerate(biocols):
        name = candidate_cols[k]
        x = a[:, q].copy()
        keep = np.isfinite(x)
        mid = float(np.nanmedian(x))
        x[~keep] = mid
        new[:, k] = x
        template["medians"][name] = mid
        template["n_missing"][name] = int((~keep).sum())
        ref = coarse[::103, q]
        v = x[::103]
        ok = keep[::103]
        rho = np.corrcoef(v[ok], ref[ok])[0, 1]
        stamp(m, name, "median", mid, "coverage", keep.mean(), "r", rho)
        assert rho > 0.72 and np.isfinite(mid)
        audit.append(
            dict(
                scale_m=m,
                field=name,
                rows=len(x),
                valid=int(keep.sum()),
                min=float(x.min()),
                max=float(x.max()),
                median=mid,
                sampled_r=rho,
            )
        )
    template["source_bio"] = "WorldClim 2.1 1970-2000, 30 arcsec, direct polygon intersection"
    (Q / f"design_{m}.json").write_text(json.dumps(template, indent=2))
    pd.DataFrame(audit).to_csv(Q / f"WC_{m}.csv", index=False)
    new.flush()
    del new
    tmp.replace(C / f"X_{m}.npy")
    stamp("matrix ready", m)


if __name__ == "__main__":
    for k in [1, 4, 12, 15]:
        if not (D / f"wc2.1_30s_bio_{k}.tif").exists():
            raise FileNotFoundError(D / f"wc2.1_30s_bio_{k}.tif")
    build500()
    for m in [500, 5000, 2000, 1000]:
        if m != 500:
            coarsen(m)
        design(m)
