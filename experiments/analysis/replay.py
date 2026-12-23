"""Replay flood susceptibility comparisons. Requires NumPy and pandas.
Pass --input the susceptibility_500m directory.
"""

from pathlib import Path
import argparse
import numpy as np
import pandas as pd

SEED = 20261221
N_BOOT = 20000
MODELS = ["Point", "Multi", "Binary", "Rec", "Full_two", "Full_four", "Bal", "Full", "PD"]
TARGETS = ["area", "volume", "native"]
PAIRS = [
    ("Multi", "Point"),
    ("Binary", "Point"),
    ("Binary", "Multi"),
    ("Rec", "Point"),
    ("Rec", "Multi"),
    ("Bal", "Point"),
    ("Full", "Point"),
    ("Full", "Multi"),
    ("Rec", "Binary"),
    ("Full_two", "Binary"),
    ("Full_four", "Binary"),
    ("Bal", "Binary"),
    ("Full", "Binary"),
    ("PD", "Binary"),
    ("Full_two", "Rec"),
    ("Full_four", "Rec"),
    ("Bal", "Rec"),
    ("Full", "Rec"),
    ("Full", "Full_two"),
    ("Full", "Full_four"),
    ("Full", "Bal"),
]


def read(folder, name):
    return pd.read_csv(folder / name, float_precision="round_trip")


def ranks(inp, out):
    b = read(inp, "rank_contributions.csv")
    t = read(inp, "rank_thresholds.csv")
    assert not b.duplicated(["domain", "model", "score_percentile_from_top"]).any()
    z = b.groupby(["domain", "model"]).agg(
        n=("eligible", "first"),
        p=("recorded", "sum"),
        pairs_x2=("concordance_x2", "sum"),
        sum_precision=("sum_precision", "sum"),
    )
    z["roc_auc"] = z.pairs_x2 / (2 * z.p * (z.n - z.p))
    z["average_precision"] = z.sum_precision / z.p
    z["prevalence_pct"] = 100 * z.p / z.n
    a = t.merge(z.reset_index(), on=["domain", "model"], validate="many_to_one")
    k = a.top_fraction * a.n
    f = (k - a.higher) / a.tied
    assert f.between(0, 1).all()
    hits = a.recorded_higher + a.recorded_tied * f
    a["recall_pct"] = 100 * hits / a.p
    a["precision_pct"] = 100 * hits / k
    a["false_positive_rate_pct"] = 100 * (k - hits) / (a.n - a.p)
    assert a.roc_auc.between(0, 1).all() and a.average_precision.between(0, 1).all()
    assert (a.groupby(["domain", "model"]).recall_pct.diff().dropna() >= -1.0e-8).all()
    a[
        [
            "domain",
            "model",
            "top_fraction",
            "recall_pct",
            "precision_pct",
            "false_positive_rate_pct",
        ]
    ].to_csv(out / "grid_curve.csv", index=False)
    return a.loc[
        a.top_fraction == 0.1,
        [
            "domain",
            "model",
            "prevalence_pct",
            "roc_auc",
            "average_precision",
            "recall_pct",
            "precision_pct",
        ],
    ]


def event_table(inp, out, grid):
    ev = read(inp, "event_amounts.csv.gz")
    assert not ev.duplicated(["domain", "model", "event_id", "target"]).any()
    assert np.all(ev.within_top10 <= ev.total * (1.0 + 1.0e-10)) and np.all(ev.within_top10 >= 0)
    sm = ev.loc[ev.total > 0].copy()
    sm["capture"] = 100 * sm.within_top10 / sm.total
    sm = sm.groupby(["domain", "model", "target"]).agg(
        events=("capture", "count"),
        mean=("capture", "mean"),
        total=("total", "sum"),
        amount=("within_top10", "sum"),
    )
    sm["pooled"] = 100 * sm.amount / sm.total
    sm.reset_index().to_csv(out / "event_summary.csv", index=False)
    a = sm["mean"].unstack().reindex(columns=TARGETS).add_prefix("event_mean_pct_")
    a["pooled_wet_depth_m"] = sm.amount.unstack()["volume"] / sm.amount.unstack()["area"]
    a = grid.merge(a.reset_index(), on=["domain", "model"], validate="one_to_one")
    a = a.set_index(["domain", "model"]).reindex(
        pd.MultiIndex.from_product([["all", "unseen"], MODELS], names=["domain", "model"])
    )
    assert not a.isna().any().any()
    a.to_csv(out / "susceptibility.csv")
    return ev


def sampling(basin):
    group, inv = np.unique(np.asarray(basin), return_inverse=True)
    n = len(group)
    ix = np.random.default_rng(SEED).integers(0, n, size=(N_BOOT, n), dtype="i4")
    cnt = (
        np.bincount((ix + n * np.arange(N_BOOT, dtype="i4")[:, None]).ravel(), minlength=N_BOOT * n)
        .reshape(N_BOOT, n)
        .astype("f8")
    )
    return cnt, inv


def totals(a, plan):
    cnt, inv = plan
    a = np.asarray(a, dtype="f8")
    if a.ndim == 1:
        a = a[:, None]
    assert len(a) == len(inv) and np.isfinite(a).all()
    g = np.array([np.bincount(inv, weights=col, minlength=cnt.shape[1]) for col in a.T]).T
    out = np.einsum("ij,jk->ik", cnt, g, optimize=False)
    assert np.isfinite(out).all()
    return out


def average(a, plan):
    return totals(a, plan) / totals(np.ones(len(a)), plan)


def percentile(v):
    v = np.asarray(v)
    assert np.isfinite(v).all()
    return np.quantile(v, [0.025, 0.975], axis=0)


def max_interval(est, rep):
    se = rep.std(0)
    assert (se > 0).all()
    critical = np.quantile(np.abs((rep - est) / se).max(1), 0.95)
    return est - critical * se, est + critical * se


def event_differences(ev, out):
    rows = []
    for (domain, target), g in ev.groupby(["domain", "target"]):
        g = g[g.total > 0].copy()
        assert (g.groupby("event_id").total.nunique() == 1).all()
        g["pct"] = 100 * g.within_top10 / g.total
        m = g.pivot(index="event_id", columns="model", values="pct")
        assert not m.isna().any().any()
        b = g.groupby("event_id").basin.first().loc[m.index]
        plan = sampling(b)
        r = pd.DataFrame(average(m, plan), columns=m.columns)
        for x, y in PAIRS:
            z = m[x] - m[y]
            lo, hi = percentile(r[x] - r[y])
            rows.append(
                dict(
                    domain=domain,
                    target=target,
                    model=x,
                    reference=y,
                    events=len(b),
                    basin_groups=b.nunique(),
                    delta_pp=z.mean(),
                    lo95=lo,
                    hi95=hi,
                    gains=int((z > 1.0e-8).sum()),
                    losses=int((z < -1.0e-8).sum()),
                    ties=int((abs(z) <= 1.0e-8).sum()),
                )
            )
    pd.DataFrame(rows).to_csv(out / "event_differences.csv", index=False)


def area_by_size(ev, out):
    """Full-domain coverage, by the event area inside the eligible mask.
    Keep the size quartiles fixed when resampling the represented basin groups.
    """
    g = ev[
        (ev.domain == "all") & (ev.target == "area") & ev.model.isin(["Point", "Multi", "Binary"])
    ]
    assert g.groupby("event_id").total.nunique().eq(1).all() and (g.total > 0).all()
    z = g.groupby("event_id").first().sort_index()
    assert len(z) == 550
    m = g.pivot(index="event_id", columns="model", values="within_top10").loc[
        z.index, ["Point", "Multi", "Binary"]
    ]
    labels, edges = pd.qcut(z.total, 4, labels=False, retbins=True)
    group_names = ["all", "Q1", "Q2", "Q3", "Q4"]
    rows = []
    for j, key in enumerate(group_names):
        frame = z if not j else z[labels == j - 1]
        plan = sampling(frame.basin)
        d = frame.total.to_numpy()[:, None]
        v = m.loc[frame.index].to_numpy()
        share = v / d
        cc = totals(v, plan) / totals(d, plan)
        for mode, est, sims in [
            ("event_mean", 100 * share.mean(0), 100 * average(share, plan)),
            ("pooled", 100 * v.sum(0) / d.sum(), 100 * cc),
        ]:
            rec = dict(
                size_group=key,
                aggregation=mode,
                events=len(frame),
                basin_groups=plan[0].shape[1],
                minimum_km2=d.min() / 1e6,
                maximum_km2=d.max() / 1e6,
                event_area_km2=d.sum() / 1e6,
                share_total_area_pct=100 * d.sum() / z.total.sum(),
            )
            for i, k in enumerate(m.columns):
                lo, hi = percentile(sims[:, i])
                rec[k + "_pct"] = est[i]
                rec[k + "_lo95"] = lo
                rec[k + "_hi95"] = hi
            for i, h in [(2, 0), (1, 0), (2, 1)]:
                key2 = m.columns[i] + "_minus_" + m.columns[h]
                lo, hi = percentile(sims[:, i] - sims[:, h])
                rec[key2 + "_pp"] = est[i] - est[h]
                rec[key2 + "_lo95"] = lo
                rec[key2 + "_hi95"] = hi
            rows.append(rec)
    result = pd.DataFrame(rows)
    for mode, part in result.groupby("aggregation"):
        assert np.isclose(part.share_total_area_pct.iloc[1:].sum(), 100)
        assert part.events.iloc[1:].sum() == 550
        weights = part.events if mode == "event_mean" else part.event_area_km2
        for k in ("Point_pct", "Multi_pct", "Binary_pct"):
            assert np.isclose(
                part[k].iloc[0], np.average(part[k].iloc[1:], weights=weights.iloc[1:])
            )
    result.to_csv(out / "area_by_size.csv", index=False)


def pd_strata(inp, out, ev):
    st = read(inp, "pd_strata.csv")
    vals = read(inp, "pd_amounts.csv.gz")
    assert (
        len(st) == 50
        and np.isclose(st.weight.sum(), 4206390)
        and np.allclose(st.weight, st.weight.iloc[0])
    )
    assert not vals.duplicated(["event_id", "p_band", "d_quintile"]).any()
    assert len(vals) == 50 * 550
    ref = ev[(ev.domain == "all") & (ev.model == "Binary")].pivot(
        index="event_id", columns="target", values="within_top10"
    )
    den = ev[(ev.domain == "all") & (ev.model == "Binary")].pivot(
        index="event_id", columns="target", values="total"
    )
    gov = vals.groupby("event_id").first().loc[ref.index]
    plan = sampling(gov.basin)
    by_q = st.groupby("d_quintile")[["weight", "recorded_weight", "flooded_m2", "volume_m3"]].sum()
    st["recorded_pct"] = 100 * st.recorded_weight / st.weight
    st["depth_m"] = st.volume_m3 / st.flooded_m2
    all_ends = []
    sims = []
    summary = []
    contrasts = []
    for j in range(11):
        sub = vals if not j else vals[vals.p_band == j]
        frame = (
            sub.groupby(["event_id", "d_quintile"])[["flooded_m2", "volume_m3"]]
            .sum()
            .unstack()
            .loc[ref.index]
        )
        v = frame["volume_m3"].values
        a = frame["flooded_m2"].values
        if not j:
            assert np.allclose(a.sum(axis=1), ref.area) and np.allclose(v.sum(axis=1), ref.volume)
            assert np.allclose(a.sum(0), by_q.flooded_m2) and np.allclose(v.sum(0), by_q.volume_m3)
            a0 = a
            v0 = v
        pooled = v.sum(0) / a.sum(0)
        sim = totals(v, plan) / totals(a, plan)
        assert np.isfinite(sim).all()
        note = st if j == 0 else st.loc[st.p_band == j]
        for k in range(5):
            g = note.loc[note.d_quintile == k + 1]
            lo, hi = percentile(sim[:, k])
            assert np.isclose(g.volume_m3.sum() / g.flooded_m2.sum(), pooled[k])
            summary.append(
                dict(
                    band=j,
                    d_quintile=k + 1,
                    p_mean=np.average(g.p_mean, weights=g.weight),
                    d_hat_mean_m=np.average(g.d_hat_mean_m, weights=g.weight),
                    recorded_pct=100 * g.recorded_weight.sum() / g.weight.sum(),
                    pooled_wet_depth_m=pooled[k],
                    lo95=lo,
                    hi95=hi,
                    events_wet=(a[:, k] > 0).sum(),
                    event_mean_area_pct=np.mean(100 * a[:, k] / den.area.values),
                    event_mean_volume_pct=np.mean(100 * v[:, k] / den.volume.values),
                    share_binary_area_pct=100 * a[:, k].sum() / ref.area.sum(),
                    share_binary_volume_pct=100 * v[:, k].sum() / ref.volume.sum(),
                )
            )
        all_ends.append(pooled[4] - pooled[0])
        sims.append(sim[:, 4] - sim[:, 0])
        lo, hi = percentile(sims[-1])
        rlo, rhi = percentile(sim[:, 4] / sim[:, 0])
        contrasts.append(
            dict(
                band=j,
                delta_m=all_ends[-1],
                lo95=lo,
                hi95=hi,
                ratio=pooled[4] / pooled[0],
                ratio_lo95=rlo,
                ratio_hi95=rhi,
                strictly_increasing=bool(np.all(np.diff(pooled) > 0)),
            )
        )
    adj_lo, adj_hi = max_interval(np.array(all_ends[1:]), np.stack(sims[1:], axis=1))
    for j, row in enumerate(contrasts[1:]):
        row.update(sim10_lo95=adj_lo[j], sim10_hi95=adj_hi[j])
    pd.DataFrame(summary).to_csv(out / "depth_strata.csv", index=False)
    pd.DataFrame(contrasts).to_csv(out / "depth_within_band.csv", index=False)
    checks = []

    def record(key, n, ng, x, y, boot, scale):
        lo, hi = percentile(boot)
        checks.append(
            dict(
                subset=key,
                unit=scale,
                events=n,
                groups=ng,
                q1=x,
                q5=y,
                q5_minus_q1=y - x,
                lo95=lo,
                hi95=hi,
            )
        )

    for name, inc in [
        ("all", np.ones(len(ref), bool)),
        ("without_pilot", ~gov.former_diagnostic.to_numpy()),
        ("2023", np.array(ref.index.str.startswith("JRC_2023"))),
        ("2024", np.array(ref.index.str.startswith("JRC_2024"))),
    ]:
        b = gov.basin.values[inc]
        a = a0[inc][:, [0, 4]]
        v = v0[inc][:, [0, 4]]
        p = sampling(b)
        # Pooled V/A includes all events and retains area as the weighting variable.
        z = v.sum(0) / a.sum(0)
        vb = totals(v, p) / totals(a, p)
        record(name, len(b), p[0].shape[1], z[0], z[1], vb[:, 1] - vb[:, 0], "pooled_m")
        # Restrict to floods that intersect both comparison groups for an equal-event mean.
        ok = (a > 0).all(1)
        p2 = sampling(b[ok])
        ez = v[ok] / a[ok]
        r = average(ez, p2)
        record(
            name,
            int(ok.sum()),
            p2[0].shape[1],
            ez[:, 0].mean(),
            ez[:, 1].mean(),
            r[:, 1] - r[:, 0],
            "event_mean_m_both_wet",
        )
        if name == "all":
            for no, h in [("area", a), ("volume", v)]:
                z = 100 * h / den[no].values[:, None]
                rb = average(z, p)
                record(
                    name,
                    len(b),
                    p[0].shape[1],
                    z[:, 0].mean(),
                    z[:, 1].mean(),
                    rb[:, 1] - rb[:, 0],
                    "event_mean_" + no + "_pct",
                )
    pd.DataFrame(checks).to_csv(out / "depth_sensitivity.csv", index=False)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, default=Path(__file__).resolve().parent)
    p.add_argument("--out", type=Path, default=Path("replayed"))
    arg = p.parse_args()
    arg.out.mkdir(exist_ok=True, parents=True)
    g = ranks(arg.input, arg.out)
    ev = event_table(arg.input, arg.out, g)
    event_differences(ev, arg.out)
    area_by_size(ev, arg.out)
    pd_strata(arg.input, arg.out, ev)
    print(
        "Completed grid ranking, event-level paired contrasts, size quartiles and depth stratification."
    )


if __name__ == "__main__":
    main()
