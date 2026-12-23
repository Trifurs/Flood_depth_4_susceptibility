"""Compare conservative pixel splits with GEOS and with ellipsoidal source area."""

from conservative import kernel, split
from native import HERE, DEFAULT, TO_EU, W, H, files, rowarea
import numpy as np
import pandas as pd
import rasterio
from shapely.geometry import Polygon, box


def check(portable=False):
    sites = pd.read_csv(HERE / "native/source_inventory.csv")
    fn = kernel()
    domain = np.ones((H, W), dtype="u1")
    rng = np.random.default_rng(20261222)
    rows = []
    for t in sites.tile:
        if portable:
            row = sites[sites.tile == t].iloc[0]
            tr = rasterio.transform.from_bounds(
                row.west, row.south, row.east, row.north, 11999, 11999
            )
            ny = nx = 11999
        else:
            with rasterio.open(files(DEFAULT, t)[1]) as ds:
                tr = ds.transform
                ny, nx = ds.shape
        for trial in range(4):
            y = int(rng.integers(0, ny - 8))
            x = int(rng.integers(0, nx - 8))
            lons = tr.c + tr.a * np.arange(x, x + 9)
            lats = tr.f + tr.e * np.arange(y, y + 9)
            east, north = TO_EU.transform(*np.meshgrid(lons, lats))
            if not (
                1800000 < east.min() < east.max() < 8000000
                and 900000 < north.min() < north.max() < 6800000
            ):
                continue
            ii, jj, g, idx, a, err = split(np.ones((8, 8), bool), lons, lats, domain, fn)
            src_area = rowarea((lats[1:] + lats[:-1]) / 2, -tr.e, tr.a)[ii]
            ratios = np.bincount(idx, a, minlength=len(ii)) / src_area
            exact = []
            for gid, k in zip(g, idx):
                ir, jc = ii[k], jj[k]
                pts = [
                    (east[r, c], north[r, c])
                    for r, c in [(ir, jc), (ir, jc + 1), (ir + 1, jc + 1), (ir + 1, jc)]
                ]
                l = 1800000.0 + 500 * (gid % W)
                u = 6800000.0 - 500 * (gid // W)
                exact.append(Polygon(pts).intersection(box(l, u - 500, l + 500, u)).area)
            rows.append(
                dict(
                    tile=t,
                    col=x,
                    row=y,
                    n_source=len(ii),
                    n_parts=len(g),
                    max_abs_geos_m2=np.max(np.abs(np.array(exact) - a)),
                    max_abs_rel_wgs84=np.max(np.abs(ratios - 1)),
                    max_abs_closure_m2=err,
                )
            )
    results = pd.DataFrame(rows)
    assert results.n_source.sum() > 2000
    assert results.max_abs_geos_m2.max() < 1e-4
    assert results.max_abs_rel_wgs84.max() < 1e-7
    results.to_csv(HERE / ("replay" if portable else "polygon") / "overlap_check.csv", index=False)
    print(
        "source",
        results.n_source.sum(),
        "pieces",
        results.n_parts.sum(),
        results.iloc[:, -3:].max(),
    )


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--portable", action="store_true")
    check(p.parse_args().portable)
