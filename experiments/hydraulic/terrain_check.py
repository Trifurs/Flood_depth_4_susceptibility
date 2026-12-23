"""Evaluate HAND and conditional wet depth over complete blocks on 17 terrain tiles."""

from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from native import HERE

SCALES = (50, 100, 250, 500, 1000, 2000, 2500, 5000)


def corr(x):
    return np.corrcoef(rankdata(x[:, :3], axis=0), rowvar=False)[0, 1:3]


def aggregate(w, v, h, t, row, m):
    # Original tile edges are multiples of 5 km, not always multiples of 2 km.
    # Clip to complete blocks of the European origin-anchored lattice.
    s = m // 50
    sx = int((1800000 - row.x0_m) % m / 50)
    sy = int((row.y1_m - 6800000) % m / 50)
    ny, nx = h.shape
    nr, nc = (ny - sy) // s, (nx - sx) // s
    clip = np.s_[sy : sy + nr * s, sx : sx + nc * s]

    def total(a):
        return a if s == 1 else a.reshape(nr, s, nc, s).sum(axis=(1, 3), dtype=np.float64)

    z = h[clip]
    ok = np.isfinite(z)
    z = np.where(ok, z, 0.0)
    ww = w[clip] * ok
    vv = v[clip] * ok
    sw = total(ww)
    good = sw >= 0.05
    n = sw[good]
    depth = total(vv)[good] / n
    hall = total(z)[good] / total(ok)[good]
    hwet = total(ww.astype(float) * z)[good] / n if s > 1 else hall
    upa = np.where(ww > 0, t[clip], 0)
    upa = upa.reshape(nr, s, nc, s).max(axis=(1, 3))[good] if s > 1 else upa[good]
    values = np.column_stack([depth, hall, hwet, n / s**2, upa])
    assert np.isfinite(values).all()
    return values, nr * nc * m * m / (ny * nx * 2500), sw.sum(dtype="f8")


def crossing(m, y):
    for i in range(1, len(m)):
        if y[i - 1] < 0 <= y[i]:
            return m[i - 1] * (m[i] / m[i - 1]) ** (-y[i - 1] / (y[i] - y[i - 1]))
    return np.nan


def main(cache, archive, out):
    out.mkdir(exist_ok=True)
    support = pd.read_csv(archive / "hand_support.csv")
    old = pd.read_csv(archive / "hand_local.csv")
    ref = old[(old.domain == "buffer") & (old.min_wet_fraction == 0)]
    group = dict(zip(ref.tile, ref.region))
    saved = {}
    rows = []
    for tile, events in support.groupby("tile"):
        print(tile, flush=True)
        with np.load(cache / f"{tile}_terrain.npz") as terr:
            h, t = terr["buffer"], terr["upa"]
            assert h.shape == t.shape
        for row in events.itertuples():
            with np.load(cache / f"{tile}_{row.event_id}.npz") as f:
                w, v = f["w"], f["v"]
            assert w.shape == v.shape == h.shape
            initial = np.sum(w[np.isfinite(h)], dtype="f8")
            for m in SCALES:
                x, frac, sw = aggregate(w, v, h, t, row, m)
                if row.original_pair:
                    saved[(tile, row.source, m)] = x[:, :3].copy()
                for th in (0.0, 0.01):
                    if th and not row.original_pair:
                        continue
                    xx = x[x[:, 3] >= th]
                    use = len(xx) >= 25 and np.all(np.ptp(xx[:, :3], axis=0) > 0)
                    rho = corr(xx) if use else (np.nan, np.nan)
                    rows.append(
                        dict(
                            tile=tile,
                            region=group[tile],
                            event_id=row.event_id,
                            source=row.source,
                            original_pair=row.original_pair,
                            scale_m=m,
                            min_wet_fraction=th,
                            n=len(xx),
                            retained_area_fraction=frac,
                            retained_wet_fraction=sw / initial if initial > 0 else np.nan,
                            usable=use,
                            rho_all=rho[0],
                            rho_wet=rho[1],
                        )
                    )
    df = pd.DataFrame(rows)
    check = ref.merge(
        df[df.scale_m != 2000],
        on=["tile", "event_id", "source", "scale_m", "min_wet_fraction"],
        suffixes=["_prior", ""],
        validate="one_to_one",
    )
    assert len(check) == len(ref)
    for col in ("n", "rho_all", "rho_wet"):
        np.testing.assert_allclose(
            check[col], check[col + "_prior"], rtol=1e-9, atol=1e-10, equal_nan=True
        )
    df["common"] = df.groupby(["tile", "event_id", "min_wet_fraction", "source"]).usable.transform(
        "all"
    )
    df.to_csv(out / "hand_local.csv", index=False)
    fixed = df[df.common & df.original_pair & (df.min_wet_fraction == 0)]
    common = set(fixed[fixed.source == "RP100"].tile) & set(fixed[fixed.source == "JRC"].tile)
    report = []
    for name, d in [
        ("primary", fixed),
        ("paired_tiles", fixed[fixed.tile.isin(common)]),
        ("variable_tiles", df[df.usable & df.original_pair & (df.min_wet_fraction == 0)]),
        ("expanded_events", df[df.common & (df.min_wet_fraction == 0)]),
        ("wet_fraction_1pct", df[df.common & (df.min_wet_fraction == 0.01)]),
    ]:
        for (src, m), g in d.groupby(["source", "scale_m"]):
            pooled = (
                corr(np.vstack([saved[(tile, src, m)] for tile in g.tile]))
                if name == "primary"
                else [np.nan, np.nan]
            )
            for i, a in enumerate(["all", "wet"]):
                rho = g["rho_" + a]
                exclude = [rho[g.region != r].mean() for r in g.region.unique()]
                report.append(
                    dict(
                        source=src,
                        selection=name,
                        scale_m=m,
                        hand=a,
                        n_pairs=len(g),
                        n_tiles=g.tile.nunique(),
                        n_events=g.event_id.nunique() if src == "JRC" else np.nan,
                        n_regions=g.region.nunique(),
                        n_blocks=g.n.sum(),
                        mean_rho=rho.mean(),
                        median_rho=rho.median(),
                        pooled_rho=pooled[i],
                        equal_region_mean=rho.groupby(g.region).mean().mean(),
                        n_positive=(rho > 0).sum(),
                        leave_region_min=min(exclude),
                        leave_region_max=max(exclude),
                    )
                )
    stats = pd.DataFrame(report)
    stats.to_csv(out / "hand_summary.csv", index=False)
    summarize_correlations(df, stats, out)
    crosses = []
    for (src, a), g in stats[stats.selection == "primary"].groupby(["source", "hand"]):
        p = g.sort_values("scale_m")
        assert list(p.scale_m) == list(SCALES)
        for col in ["mean_rho", "pooled_rho", "equal_region_mean"]:
            crosses.append(
                dict(
                    source=src,
                    hand=a,
                    analysis=col,
                    first_upward_crossing_m=crossing(p.scale_m.to_numpy(), p[col].to_numpy()),
                )
            )
    pd.DataFrame(crosses).to_csv(out / "hand_crossing.csv", index=False)
    print("Confirmed previous N and Spearman rho in", len(check), "comparisons.")
    print(
        stats[(stats.selection == "primary") & stats.scale_m.isin([500, 1000, 2000, 5000])][
            ["source", "scale_m", "hand", "n_tiles", "n_blocks", "mean_rho", "pooled_rho"]
        ].to_string(index=False)
    )


def summarize_correlations(df, stats, out):
    s = df[df.usable & df.original_pair & (df.min_wet_fraction == 0)]
    a = (
        s.groupby(["source", "region", "scale_m"], as_index=False)
        .agg(rho_hand_all=("rho_all", "mean"), n_tiles=("tile", "nunique"))
        .rename(columns={"region": "regime"})
    )
    a.to_csv(out / "hand_by_regime.csv", index=False)
    b = stats[stats.selection == "primary"][
        ["source", "scale_m", "hand", "pooled_rho", "mean_rho", "n_tiles", "n_blocks"]
    ]
    b.to_csv(out / "hand_by_scale.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=HERE / "inputs/terrain")
    p.add_argument("--archive", type=Path, default=HERE / "inputs/hand")
    p.add_argument("--out", type=Path, default=HERE / "terrain")
    a = p.parse_args()
    main(a.cache, a.archive, a.out)
