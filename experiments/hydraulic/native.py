"""Build a sparse 500-m hydraulic benchmark directly from native paired JRC GeoTIFFs."""

from pathlib import Path
import argparse
import contextlib
import os
import time
import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer
from rasterio.windows import Window

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
DEFAULT = (
    Path(os.environ.get("FLOOD_PROJECT", BASE / "source_project"))
    / "result/01_data_and_factors/raw_external/jrc_glofas"
)
W, H = 12400, 11800
RR = (10, 100, 500)
VARS = ("a", "v", "d1", "d2", "d3")
TO_EU = Transformer.from_crs(4326, 3035, always_xy=True)
TO_LL = Transformer.from_crs(3035, 4326, always_xy=True)


def rowarea(lat, dlat, dlon):
    """Exact area between meridians and parallels on WGS84."""
    f = 1 / 298.257223563
    e = np.sqrt(f * (2 - f))

    def prim(phi):
        s = np.sin(np.radians(phi))
        return 0.5 * (s / (1 - (e * s) ** 2) + np.arctanh(e * s) / e)

    return (
        6378137.0**2
        * (1 - e * e)
        * np.radians(dlon)
        * (prim(lat + dlat / 2) - prim(lat - dlat / 2))
    )


def files(root, t):
    return [root / "pw" / f"{t}_permanent_water.tif"] + [
        root / f"rp{rp}" / f"{t}_RP{rp}_depth.tif" for rp in RR
    ]


def process(root, t, domain):
    stats = dict(tile=t)
    rows = []
    with contextlib.ExitStack() as ctx:
        pw, *sc = [ctx.enter_context(rasterio.open(p)) for p in files(root, t)]
        assert (
            pw.crs.to_epsg() == 4326 and pw.nodata == 255 and pw.transform.b == pw.transform.d == 0
        )
        for s in sc:
            assert (s.shape, s.crs, s.transform, s.nodata) == (
                pw.shape,
                pw.crs,
                pw.transform,
                -9999,
            )
        stats.update(dict(zip(("west", "south", "east", "north"), pw.bounds)))
        for rp in RR:
            for var in (
                "positive",
                "perm_excluded",
                "outlier_ge100",
                "domain_n",
                "cap_n",
                "area_m2",
                "volume_m3",
            ):
                stats[f"{var}_{rp}"] = 0
        src = pw.transform
        lats = src.f + src.e * (np.arange(pw.height) + 0.5)
        lons = src.c + src.a * (np.arange(pw.width) + 0.5)
        area = rowarea(lats, -src.e, src.a)
        for start in range(0, pw.height, 1024):
            window = Window(0, start, pw.width, min(1024, pw.height - start))
            p = pw.read(1, window=window)
            if not np.all((p == 255) | (p == 1) | (p == 0)):
                raise ValueError(f"Unexpected permanent-water codes {np.unique(p)}")
            a = [s.read(1, window=window) for s in sc]
            anywet = np.zeros(p.shape, bool)
            for rp, z in zip(RR, a):
                wet = z > 0
                stats[f"positive_{rp}"] += int(wet.sum())
                stats[f"outlier_ge100_{rp}"] += int(np.count_nonzero(z >= 100))
                stats[f"perm_excluded_{rp}"] += int(np.count_nonzero(wet & (p == 1)))
                anywet |= wet & (z < 100)
            anywet &= p != 1
            ii, jj = np.nonzero(anywet)
            if len(ii) == 0:
                continue
            x, y = TO_EU.transform(lons[jj], lats[ii + start])
            r = np.floor((6800000 - y) / 500).astype(np.int32)
            c = np.floor((x - 1800000) / 500).astype(np.int32)
            keep = (r >= 0) & (r < H) & (c >= 0) & (c < W)
            keep[keep] = domain[r[keep], c[keep]]
            if not keep.any():
                continue
            ii, jj = ii[keep], jj[keep]
            gids, ix = np.unique(r[keep] * W + c[keep], return_inverse=True)
            obs = area[ii + start]
            out = {"gid": gids}
            for rp, z in zip(RR, a):
                dep = z[ii, jj].astype(np.float64)
                wet = (dep > 0) & (dep < 100)
                stats[f"domain_n_{rp}"] += int(wet.sum())
                stats[f"cap_n_{rp}"] += int(np.sum(wet & (dep > 20)))
                vol = obs * np.where(wet, np.minimum(dep, 20), 0)
                stats[f"area_m2_{rp}"] += obs[wet].sum()
                stats[f"volume_m3_{rp}"] += vol.sum()
                out[f"n{rp}"] = np.bincount(ix, weights=wet).astype("i4")
                out[f"a{rp}"] = np.bincount(ix, weights=obs * wet)
                out[f"v{rp}"] = np.bincount(ix, weights=vol)
                for depth in [1, 2, 3]:
                    out[f"d{depth}{rp}"] = np.bincount(ix, weights=vol * (dep >= depth))
            rows.append(pd.DataFrame(out))
        if not rows:
            return None, stats
    q = pd.concat(rows, ignore_index=True).groupby("gid", as_index=False, sort=True).sum()
    return q, stats


def coverage(tiles, domain, folder):
    """Check tile envelope intersects the actual domain mask using 500-m centres."""
    seen = np.zeros(H * W, bool)
    ids = np.flatnonzero(domain).astype("i4")
    west, south, east, north = tiles[["west", "south", "east", "north"]].values.T
    for j in range(0, len(tiles)):
        assert not np.any(
            (np.minimum(east[j], east[:j]) - np.maximum(west[j], west[:j]) > 1e-7)
            & (np.minimum(north[j], north[:j]) - np.maximum(south[j], south[:j]) > 1e-7)
        )
    for b in range(0, len(ids), 800000):
        g = ids[b : b + 800000]
        x, y = TO_LL.transform(1800250 + 500.0 * (g % W), 6799750 - 500.0 * (g // W))
        ok = np.zeros(len(x), bool)
        for l, s, r, n in zip(west, south, east, north):
            ok |= (x >= l) & (x < r) & (y >= s) & (y < n)
        seen[g] = ok
    missing = ids[~seen[ids]]
    np.save(folder / "outside_envelopes.npy", missing)
    print("Centres outside nominal tile coverage:", len(missing), "of", len(ids), flush=True)


def main(root, folder):
    folder.mkdir(exist_ok=True, parents=True)
    cache = folder / "tiles"
    cache.mkdir(exist_ok=True)
    with rasterio.open(BASE / "europe/domain500.tif") as src:
        assert (src.shape, src.crs.to_epsg(), src.transform) == (
            (H, W),
            3035,
            rasterio.transform.from_origin(1800000, 6800000, 500, 500),
        )
        domain = src.read(1).astype(bool)
    assert domain.sum() == 42063900
    t0 = time.monotonic()
    names = sorted(
        p.name.removesuffix("_RP100_depth.tif")
        for p in (root / "rp100").glob("ID*_RP100_depth.tif")
    )
    assert names
    blocks = []
    logs = []
    for k, t in enumerate(names):
        f = cache / f"{t}.parquet"
        l = cache / f"{t}.csv"
        if not l.exists():
            q, s = process(root, t, domain)
            if q is not None:
                q.to_parquet(f, compression="zstd", index=False)
            pd.DataFrame([s]).to_csv(l, index=False)
        if f.exists():
            blocks.append(f)
        log = pd.read_csv(l)
        logs.append(log)
        print(
            f"{k + 1}/{len(names)} {t} n100={log.domain_n_100.iloc[0]}  {time.monotonic() - t0:.1f}s",
            flush=True,
        )
    tiles = pd.concat(logs, ignore_index=True)
    tiles.to_csv(folder / "source_inventory.csv", index=False)
    coverage(tiles, domain, folder)
    for rp in RR:
        cols = ["gid"] + [v + str(rp) for v in ("n",) + VARS]
        a = pd.concat(
            (pd.read_parquet(f, columns=cols, use_threads=False) for f in blocks), ignore_index=True
        )
        a.columns = ["gid", "n", *VARS]
        x = a[a.n > 0].groupby("gid", sort=True, as_index=False).sum()
        assert (
            x.n.sum() == tiles[f"domain_n_{rp}"].sum()
            and (x.v >= x.d1 - 1e-7).all()
            and (x.d1 >= x.d2 - 1e-7).all()
            and (x.d2 >= x.d3 - 1e-7).all()
        )
        np.testing.assert_allclose(
            [x.a.sum(), x.v.sum()],
            [tiles[f"area_m2_{rp}"].sum(), tiles[f"volume_m3_{rp}"].sum()],
            rtol=1e-11,
        )
        x.to_parquet(folder / f"rp{rp}_500m.parquet", index=False, compression="zstd")
        print(
            "RP",
            rp,
            "cells",
            len(x),
            "pixels",
            x.n.sum(),
            "km2",
            x.a.sum() / 1e6,
            "km3",
            x.v.sum() / 1e9,
            "extreme (>250000 m²)",
            sum(x.a > 250000),
            flush=True,
        )
        del a, x


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=DEFAULT)
    p.add_argument("--folder", type=Path, default=HERE / "native")
    args = p.parse_args()
    with rasterio.Env(GDAL_CACHEMAX=130000000):
        main(args.root, args.folder)
