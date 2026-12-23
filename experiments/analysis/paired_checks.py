"""Estimate event influence and matched depth contrasts.
Pass --input the numerical results directory and --out a separate directory.
Requires NumPy and pandas. No model fitting or access to raw files is needed.
"""

from pathlib import Path
import pandas as pd
import numpy as np
import argparse

BASE = Path(__file__).resolve().parent
SEED = 20261221


def boot_mean(frame):
    basins, x = np.unique(frame.index.get_level_values("basin"), return_inverse=True)
    n = len(basins)
    ix = np.random.default_rng(SEED).integers(n, size=(20000, n), dtype="i4")
    count = np.bincount(
        (ix + n * np.arange(20000, dtype="i4")[:, None]).ravel(), minlength=20000 * n
    ).reshape(20000, n)
    s = np.array([np.bincount(x, weights=a, minlength=n) for a in frame.to_numpy().T])
    denom = np.einsum("ij,j->i", count, np.bincount(x), optimize=False)
    means = np.einsum("ij,kj->ik", count, s, optimize=False) / denom[:, None]
    assert np.isfinite(means).all()
    return np.quantile(means, [0.025, 0.975], axis=0)


def compare(z, condition):
    keys = ["event_id", "basin"]
    groups = keys + (["p_band"] if condition else [])
    cols = ["flooded_m2", "volume_m3", "records"]
    d = z.groupby(groups + ["d_quintile"])[cols].sum().unstack("d_quintile")
    ok = (d.records[1] > 0) & (d.records[5] > 0)
    d = d.loc[ok]
    assert (d.flooded_m2[[1, 5]] > 0).all().all()
    data = []
    for outcome, unit, values in [
        ("area", "ha", d.flooded_m2 / d.records / 1e4),
        ("volume", "m3", d.volume_m3 / d.records),
        ("wet_depth", "m", d.volume_m3 / d.flooded_m2),
    ]:
        t = values[[1, 5]].copy()
        t.columns = ["q1", "q5"]
        if condition:
            t = t.groupby(level=keys).mean()
        t["delta"] = t.q5 - t.q1
        assert t.index.get_level_values("event_id").is_unique
        assert len(t) > 0 and len(t) == d.index.get_level_values("event_id").nunique()
        lo, hi = boot_mean(t)
        data.append(
            dict(
                pairing="event_and_band" if condition else "event",
                measure=outcome,
                units=unit,
                comparisons=len(values),
                events=len(t),
                basin_groups=t.index.get_level_values("basin").nunique(),
                mean_q1=t.q1.mean(),
                mean_q5=t.q5.mean(),
                difference=t.delta.mean(),
                difference_lo95=lo[2],
                difference_hi95=hi[2],
                ratio_of_means=t.q5.mean() / t.q1.mean(),
                median_difference=t.delta.median(),
                q5_higher=(t.delta > 0).sum(),
                q5_lower=(t.delta < 0).sum(),
                ties=(t.delta == 0).sum(),
            )
        )
    return data


def size_checks(z, out):
    g = z[(z.domain == "all") & (z.target == "area") & z.model.isin(["Point", "Multi", "Binary"])]
    a = g.pivot(
        index=["event_id", "basin", "total"], columns="model", values="within_top10"
    ).reset_index()
    a = a.sort_values(["total", "event_id"], ascending=[False, True])
    assert len(a) == 550 and a.event_id.is_unique and a.basin.nunique() == 165

    def summary(key, leave, subset):
        pct = 100 * subset[["Point", "Multi", "Binary"]].sum() / subset.total.sum()
        return dict(
            sample=key,
            omitted_basin=leave,
            events=len(subset),
            retained_area_pct=100 * subset.total.sum() / a.total.sum(),
            point_pct=pct.Point,
            multi_pct=pct.Multi,
            binary_pct=pct.Binary,
            binary_minus_point_pp=pct.Binary - pct.Point,
        )

    rows = [summary("all", "", a), summary("without_largest_tenth", "", a.iloc[55:])]
    assert a.total.iloc[54] > a.total.iloc[55]
    for label in sorted(a.basin.unique()):
        rows.append(summary("omit_basin", label, a[a.basin != label]))
    frame = pd.DataFrame(rows)
    frame.to_csv(out / "event_influence.csv", index=False)
    print(frame.iloc[:2].to_string(index=False))
    print(
        "Range for Binary minus Point after omitting one basin group at a time",
        frame.binary_minus_point_pp.iloc[2:].agg(["min", "max"]).to_dict(),
    )


def main(base, out):
    out.mkdir(exist_ok=True, parents=True)
    z = pd.read_csv(base / "matched/local_amounts.csv.gz", float_precision="round_trip")
    assert len(z) == 550 * 10 * 5 and not z.duplicated(["event_id", "p_band", "d_quintile"]).any()
    d = pd.DataFrame(compare(z, False) + compare(z, True))
    ref = pd.read_csv(base / "matched/depth_group_contrasts.csv", float_precision="round_trip").query(
        "sample=='paired'"
    )
    assert np.allclose(
        d[["mean_q1", "mean_q5", "difference", "difference_lo95", "difference_hi95"]].iloc[:3],
        ref[["Q1", "Q5", "difference", "lo", "hi"]],
        rtol=1e-11,
        atol=1e-12,
    )
    d.to_csv(out / "paired_depth_groups.csv", index=False)
    print(d.to_string(index=False))
    g = pd.read_csv(base / "susceptibility_500m/event_amounts.csv.gz", float_precision="round_trip")
    size_checks(g, out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("paired_replayed"))
    p.add_argument("--input", type=Path, default=BASE)
    args = p.parse_args()
    main(args.input, args.out)
