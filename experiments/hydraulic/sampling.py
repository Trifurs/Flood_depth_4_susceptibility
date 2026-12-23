"""Compare drainage definitions and quantify the effect of hydraulic subsampling."""

from pathlib import Path
import time
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import rasterio
from rasterio.windows import Window
from native import HERE, files
from conservative import kernel, split

OUT = HERE / "replay/terrain"


def drainage_agreement():
    f = HERE / "terrain/drainage_tiles.csv"
    d = pd.read_csv(f)
    assert d.tile.nunique() == 17
    d.to_csv(OUT / "drainage_tiles.csv", index=False)
    z = d.groupby("scale_m").rho_d8_vs_euclid.agg(["count", "median", "mean", "min", "max"])
    z.columns = ["n_tiles", "median_rho", "mean_rho", "minimum_rho", "maximum_rho"]
    ref = np.array(
        [
            [17, 0.830, 0.812, 0.641, 0.928],
            [17, 0.838, 0.823, 0.655, 0.933],
            [17, 0.870, 0.852, 0.683, 0.943],
            [17, 0.882, 0.861, 0.691, 0.950],
            [17, 0.898, 0.876, 0.690, 0.958],
            [17, 0.929, 0.892, 0.607, 0.969],
            [16, 0.945, 0.918, 0.511, 0.978],
        ]
    )
    np.testing.assert_allclose(z.round(3).to_numpy(), ref, atol=1e-9)
    z.to_csv(OUT / "drainage_agreement.csv")
    print(z.round(3).to_string(), flush=True)


def subsample_tile(t, dom, fn):
    # Compare all nine sampling phases in the central 3600 by 3600 window.
    p = files(HERE / "inputs/sampling", t)
    with rasterio.open(p[0]) as pw, rasterio.open(p[2]) as z:
        assert z.crs == pw.crs and z.shape == pw.shape and z.transform == pw.transform
        r0, c0 = (z.height - 3600) // 2, (z.width - 3600) // 2
        lons = z.transform.c + (c0 + np.arange(3601)) * z.transform.a
        lats = z.transform.f + (r0 + np.arange(3601)) * z.transform.e
        valid = dom.ravel()
        tiledata = []
        for offset in range(0, 3600, 240):
            w = Window(c0, r0 + offset, 3600, 240)
            a = z.read(1, window=w)
            m = pw.read(1, window=w)
            dep = np.where((m != 1) & (a > 0) & (a < 100), np.minimum(a, 20), 0)
            ii, jj, g, ix, area, err = split(
                np.ones(a.shape, bool), lons, lats[offset : offset + 241], dom, fn
            )
            if not len(g):
                continue
            ids, inv = np.unique(g, return_inverse=True)
            ii = ii[ix]
            jj = jj[ix]
            phase = (ii + offset) % 3 * 3 + jj % 3
            k = inv * 9 + phase
            d = dep[ii, jj]
            weighted = [
                np.bincount(k, v, minlength=len(ids) * 9).reshape(-1, 9)
                for v in (area, area * (d > 0), area * d)
            ]
            tiledata.append((ids, np.stack(weighted, axis=1)))
            del ii, jj, g, ix, area, phase, inv, k, d, weighted
    ids = np.concatenate([u[0] for u in tiledata])
    ix, inv = np.unique(ids, return_inverse=True)
    arr = np.zeros((len(ix), 3, 9))
    np.add.at(arr, inv, np.concatenate([u[1] for u in tiledata]))
    del tiledata
    keep = np.abs(arr[:, 0, :].sum(axis=1) - 250000.0) < 0.01
    sample = arr[keep]
    assert sample[:, 0, :].min() > 0
    full = sample.sum(axis=2)
    d = pd.read_parquet(
        HERE / "polygon/rp100_500m.parquet", columns=["gid", "a", "v"], use_threads=False
    ).set_index("gid")
    expected = d.reindex(ix[keep], fill_value=0)
    np.testing.assert_allclose(expected.a, full[:, 1], atol=1e-5, rtol=1e-9)
    np.testing.assert_allclose(expected.v, full[:, 2], atol=1e-4, rtol=1e-9)
    return sample, full


def analyze(t, sample, full):
    out = []

    def measures(a):
        wet = a[:, 1] > 0
        d = np.divide(a[:, 2], a[:, 1], where=wet, out=np.full(len(a), np.nan))
        return wet, a[:, 1] / a[:, 0], d, a[:, 2] / a[:, 0]

    w, f, d, v = measures(full)
    for phase in range(9):
        s, fs, ds, vs = measures(sample[:, :, phase])
        common = w & s
        row = dict(
            tile=t,
            row_phase=phase // 3,
            col_phase=phase % 3,
            n_cells=len(full),
            n_wet_full=w.sum(),
            n_both=common.sum(),
            pct_wet_missed=100 * (w & ~s).sum() / w.sum(),
            rho_wet_fraction=spearmanr(f, fs).statistic,
            rho_wet_depth=spearmanr(d[common], ds[common]).statistic,
            mae_wet_depth_m=np.mean(np.abs(d[common] - ds[common])),
            rho_volume_density=spearmanr(v, vs).statistic,
        )
        for h in [1, 2, 3]:
            row[f"deep{h}_full"] = np.count_nonzero(d >= h)
            row[f"deep{h}_missed"] = np.count_nonzero((d >= h) & ~(ds >= h))
            row[f"deep{h}_added"] = np.count_nonzero(~(d >= h) & (ds >= h))
            row[f"deep{h}_switch_pct"] = 100 * np.count_nonzero((d >= h) != (ds >= h)) / w.sum()
        out.append(row)
    return pd.DataFrame(out)


def main():
    drainage_agreement()
    old = pd.read_csv(HERE / "terrain/sampling_60px.csv")
    assert len(old) == 5
    old.to_csv(OUT / "sampling_60px.csv", index=False)
    fn = kernel()
    with rasterio.open(HERE / "inputs/domain500.tif") as z:
        dom = z.read(1)
    checks = []
    start = time.monotonic()
    for t in old.tile:
        sample, full = subsample_tile(t, dom, fn)
        checks.append(analyze(t, sample, full))
        print(t, len(sample), "elapsed", round(time.monotonic() - start, 1), flush=True)
    d = pd.concat(checks, ignore_index=True)
    d.to_csv(OUT / "sampling_500m_phases.csv", index=False)
    main = d[(d.row_phase == 0) & (d.col_phase == 0)]
    main.to_csv(OUT / "sampling_500m.csv", index=False)
    print(main.iloc[:, :11].round(4).to_string(index=False))


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=OUT)
    args = p.parse_args()
    OUT = args.out
    OUT.mkdir(exist_ok=True, parents=True)
    with rasterio.Env(GDAL_CACHEMAX=80000000):
        main()
