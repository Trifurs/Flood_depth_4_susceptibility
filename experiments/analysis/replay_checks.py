"""Compute sampling metrics and depth contrasts from event contributions.
Pass --input the matched directory.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import argparse

src = Path(__file__).resolve().parent


def load(n):
    return pd.read_csv(src / n, float_precision="round_trip")


def bootstrap(b, values):
    labels, code = np.unique(b, return_inverse=True)
    k = len(labels)
    s = np.random.default_rng(20261221).integers(k, size=(20000, k), dtype="i4")
    c = np.bincount((s + np.arange(20000)[:, None] * k).ravel(), minlength=k * 20000).reshape(
        20000, k
    )
    a = np.array(
        [
            np.einsum("ij,j->i", c, np.bincount(code, weights=v, minlength=k), optimize=False)
            for v in values
        ]
    )
    assert np.isfinite(a).all()
    return a


def interval(v):
    return np.quantile(v, [0.025, 0.975]).tolist()


def main(out):
    out.mkdir(exist_ok=True, parents=True)
    t = load("thresholds.csv")
    v = load("contributions.csv.gz")
    rows = []
    for a in t.itertuples():
        r = v[(v.seed == a.seed) & (v.scheme == a.scheme)].sort_values("event_id")
        assert len(r) == 550
        hits = a.wet_above + a.wet_tied * ((a.eligible / 10 - a.above) / a.tied)
        rows.append(
            dict(
                scheme=a.scheme,
                seed=a.seed,
                positives=a.positive_cells,
                location_pct=100 * hits / a.locations,
                pooled_pct=100 * r.inside_m2.sum() / r.area_m2.sum(),
                event_mean_pct=100 * (r.inside_m2 / r.area_m2).mean(),
            )
        )
    tab = pd.DataFrame(rows)
    tab.to_csv(out / "sampling_metrics.csv", index=False)
    print(tab[tab.seed == 0].to_string(index=False))
    d = v[v.seed == 0].set_index(["event_id", "scheme"]).sort_index().unstack("scheme")
    w = d.inside_m2.UniformArea - d.inside_m2.OnePerEvent
    area = d.area_m2.OnePerEvent
    a, b, c, n = bootstrap(d.basin.Binary, [w, area, w / area, np.ones(len(w))])
    z = [
        ["pooled", 100 * w.sum() / area.sum(), *interval(100 * a / b)],
        ["event mean", 100 * (w / area).mean(), *interval(100 * c / n)],
    ]
    pd.DataFrame(z, columns=["difference", "pp", "lo", "hi"]).to_csv(
        out / "sampling_contrasts.csv", index=False
    )
    print(z)
    u = (
        load("local_amounts.csv.gz")
        .groupby(["d_quintile", "event_id", "basin"])[
            ["flooded_m2", "volume_m3", "records", "threshold_volume_m3"]
        ]
        .sum()
    )
    m = u.groupby(level=0).sum()
    by_depth = m.assign(
        area_ha=m.flooded_m2 / m.records / 1e4,
        volume_m3_per_record=m.volume_m3 / m.records,
        wet_depth_m=m.volume_m3 / m.flooded_m2,
        volume_share_pct=100 * m.volume_m3 / m.volume_m3.sum(),
        area_share_pct=100 * m.flooded_m2 / m.flooded_m2.sum(),
    )
    by_depth.to_csv(out / "depth_group_metrics.csv")
    z = u.unstack(level=0)
    keep = (z.records[[1, 5]] > 0).all(axis=1)
    assert 0 < keep.sum() <= len(z) and z.index.is_unique
    result = []
    for a, b, f in [
        ("flooded_m2", "records", 0.0001),
        ("volume_m3", "records", 1),
        ("volume_m3", "flooded_m2", 1),
    ]:
        aa, bb = z[a], z[b]
        raw = np.array([aa[k].sum() / bb[k].sum() for k in (1, 5)]) * f
        x1, r1, x5, r5 = bootstrap(z.index.get_level_values("basin"), [aa[1], bb[1], aa[5], bb[5]])
        result.append(
            ["pooled", a, b, len(z), *raw, raw[1] - raw[0], *interval(f * (x5 / r5 - x1 / r1))]
        )
        y = (f * aa / bb)[keep]
        x1, x5, n = bootstrap(y.index.get_level_values("basin"), [y[1], y[5], np.ones(len(y))])
        result.append(
            [
                "paired",
                a,
                b,
                len(y),
                y[1].mean(),
                y[5].mean(),
                (y[5] - y[1]).mean(),
                *interval((x5 - x1) / n),
            ]
        )
    c = pd.DataFrame(
        result, columns=["sample", "num", "den", "events", "Q1", "Q5", "difference", "lo", "hi"]
    )
    print(c.to_string(index=False))
    c.to_csv(out / "depth_group_contrasts.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("replayed"))
    p.add_argument("--input", type=Path, default=src)
    args = p.parse_args()
    src = args.input
    main(args.out)
