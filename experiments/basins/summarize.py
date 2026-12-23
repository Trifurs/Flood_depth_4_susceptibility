"""Evaluate simultaneous temporal and regional holdouts under a local 10% area budget."""

from shared import (
    BASINS,
    C,
    CACHE,
    KEYS,
    MODELS,
    OLD,
    OUT,
    Q,
    QA,
    SEEDS,
    WEST,
    load,
    save_npz,
    stamp,
    write_json,
)
import json
import numpy as np
import pandas as pd
import argparse
import gc
from evaluate import cutoffs, choose

TARGETS = {
    "native_deep": ("native_deep_m3", "deep20"),
    "area": ("area_m2", "a"),
    "cell_deep": ("cell_deep_m3", "cell_v"),
    "all_volume": ("total_m3", "v"),
}
METRICS = [k + "_" + m for k in TARGETS for m in ["macro", "pooled"]]
PAIRS = [
    ("Full", "Rec"),
    ("Full_four", "Rec"),
    ("Full", "Full_four"),
    ("Bal", "Rec"),
    ("Bal_four", "Rec"),
    ("Bal", "Bal_four"),
    ("Full", "Bal"),
    ("Rec", "Binary"),
]


def save(out, k, data):
    frame = data if isinstance(data, pd.DataFrame) else pd.DataFrame(data)
    frame.to_csv(out / (k + ".csv"), index=False, float_format="%.14g")


def scores(d, sd):
    def head(name):
        return np.load(d / f"{name}_{sd}.npy", mmap_mode="r")

    p = head("P")
    rec = p * np.exp(head("F").clip(0, 4.5))
    four = np.expm1(head("D4").clip(0, 4))
    depth = np.expm1(head("D").clip(0, 4))
    return dict(
        Rec=rec,
        Full_four=rec * four,
        Full=rec * depth,
        Bal_four=rec * np.sqrt(four.clip(min=1.0e-6)),
        Bal=rec * np.sqrt(depth.clip(min=1.0e-6)),
        Binary=p,
    )


def results_location(tag, basins, seeds):
    root = OUT / tag
    if basins != BASINS:
        root = root / ("only_" + "_".join(basins))
    if seeds != SEEDS:
        root = root / ("interim_" + "_".join(map(str, seeds)))
    root.mkdir(exist_ok=True, parents=True)
    return root


def one(tag, b, sdlist, test, ids, prior, parent):
    folder = MODELS / tag / b
    with np.load(CACHE / (b + "_split.npz")) as z:
        val = z["test"]
        train = z["train"]
    eval_ix = np.load(folder / "eval_ix.npy", mmap_mode="r")
    assert np.array_equal(eval_ix, np.flatnonzero(val[parent]))
    assert not np.any(train[parent[eval_ix]])
    ok = val[parent[test.ix]]
    t = test.loc[ok]
    local = np.searchsorted(eval_ix, t.ix.to_numpy())
    assert np.array_equal(eval_ix[local], t.ix)
    ev, ei = pd.factorize(t.e, sort=True)
    event_ids = ids[ei]
    old = prior.loc[prior.basin == b].set_index("event_id").sort_index()
    assert np.array_equal(event_ids, old.index)
    n = len(eval_ix)
    w = np.ones(n, dtype="u1")
    y = {}
    diagnostics = dict(
        basin=b,
        n_cells=n,
        domain_km2=n / 4,
        n_events=len(ei),
        n_test_rows=len(t),
        n_test_wet_cells=t.ix.nunique(),
    )
    for k, (column, field) in TARGETS.items():
        value = t[field].to_numpy()
        den = np.bincount(ev, weights=value)
        assert (den > 0).any()
        if k == "area":
            np.testing.assert_allclose(den, old.wet_m2, rtol=2.0e-8, atol=1.0e-5)
        y[k] = value, den
        diagnostics.update(
            {
                "n_" + k: int((den > 0).sum()),
                "sum_" + column: den.sum(),
                "largest_" + k + "_pct": 100 * den.max() / den.sum(),
            }
        )
    details = {
        k: diagnostics[k] for k in ("basin", "n_cells", "n_events", "n_native_deep", "n_cell_deep")
    }
    records = []
    seeds_out = []
    events = []
    cuts = []

    def evaluate(s, key, seed):
        assert s.dtype == "f4" and s.shape == (n,) and np.isfinite(s).all()
        ct = next(cutoffs(s, w, [0.1]))
        if seed == 0:
            j = n - int(np.ceil(0.1 * n))
            assert np.partition(s, j)[j] == ct["threshold"]
        pick = choose(s, ct)
        actual = pick.sum()
        assert abs(actual - 0.1 * n) < 1.0e-6
        cuts.append(
            dict(basin=b, model=key, seed=seed, **ct, absolute_error_km2=abs(actual - 0.1 * n) / 4)
        )
        hits = pick[local]
        row = {**details, "model": key, "budget": 0.1}
        per = dict(event_id=event_ids, basin=b, model=key, budget=0.1)
        for k, (value, den) in y.items():
            num = np.bincount(ev, weights=value * hits)
            assert np.all((num >= 0) & (num <= den * 1.00000001 + 1e-6))
            cap = np.divide(num, den, out=np.full(len(den), np.nan), where=den > 0).clip(0, 1) * 100
            row[k + "_macro"] = np.nanmean(cap)
            row[k + "_pooled"] = 100 * num.sum() / den.sum()
            per[k + "_pct"] = cap
            per[TARGETS[k][0]] = den
        if seed:
            seeds_out.append(dict(**row, seed=seed))
        else:
            events.append(pd.DataFrame(per))
            records.append(dict(**row, n_seeds=len(sdlist)))

    agg = {k: np.zeros(n, "f8") for k in KEYS}
    for sd in sdlist:
        assert (folder / f"complete_{sd}.json").exists()
        maps = scores(folder, sd)
        for k in KEYS:
            v = maps[k]
            agg[k] += v.astype("f8") / len(sdlist)
            evaluate(v, k, sd)
        del maps, v
    means = {}
    for k in KEYS:
        v = agg.pop(k).astype("f4")
        evaluate(v, k, 0)
        means[k] = v
    if sdlist == SEEDS:
        # Local indices in the corresponding held-out grid, in ascending 500 m gid.
        save_npz(CACHE / tag / f"scores_{b}.npz", gid=load(500, "ids")[eval_ix], **means)
    stamp(
        "summarized", tag, b, len(sdlist), "seeds", details["n_native_deep"], "native-deep events"
    )
    return records, seeds_out, pd.concat(events, ignore_index=True), cuts, diagnostics


def comparisons(frame, by):
    for key in ["Rec", "Full_four", "Bal_four"]:
        base = frame.loc[frame.model == key].set_index(by)[METRICS]
        tmp = frame.join(base.add_suffix("_ref"), on=by, validate="many_to_one")
        for metric in METRICS:
            frame[metric + "_vs_" + key.lower()] = frame[metric] - tmp[metric + "_ref"]
    return frame


def grouped(df, sd, t, out):
    west = df[df.basin.isin(WEST)]
    d = west.groupby("model")[METRICS + [k for k in df if "_vs_" in k]].mean().reset_index()
    for k in METRICS:
        v = west.groupby("model")[k + "_vs_rec"]
        d[k + "_wins_vs_rec"] = d.model.map(v.apply(lambda x: (x > 1.0e-8).sum()))
    assert len(d) == len(KEYS)
    save(out, "west_mean", d)
    compare = []
    omit = []
    for key, ref in PAIRS:
        for metric in METRICS:
            base = west.pivot(index="basin", columns="model", values=metric)
            pts = base[key] - base[ref]
            xx = sd[sd.basin.isin(WEST)].pivot(
                index=["seed", "basin"], columns="model", values=metric
            )
            seed_means = (xx[key] - xx[ref]).groupby(level="seed").mean()
            loo = (pts.sum() - pts) / (len(pts) - 1)
            for b, v in loo.items():
                omit.append(dict(omitted=b, metric=metric, model=key, reference=ref, delta=v))
            count = (
                "n_native_deep"
                if metric.startswith("native_deep")
                else ("n_cell_deep" if metric.startswith("cell_deep") else "n_events")
            )
            n = west[west.model == key].set_index("basin")[count]
            eligible = pts[n.reindex(pts.index) >= 10]
            compare.append(
                dict(
                    model=key,
                    reference=ref,
                    metric=metric,
                    n_basins=len(pts),
                    mean=pts.mean(),
                    median=pts.median(),
                    minimum=pts.min(),
                    maximum=pts.max(),
                    better=(pts > 1.0e-8).sum(),
                    equal=(pts.abs() <= 1.0e-8).sum(),
                    worse=(pts < -1.0e-8).sum(),
                    omit_one_min=loo.min(),
                    omit_one_max=loo.max(),
                    n_basins_ge10=len(eligible),
                    mean_ge10=eligible.mean(),
                    seed_mean_min=seed_means.min(),
                    seed_mean_max=seed_means.max(),
                )
            )
    save(out, "west_heterogeneity", compare)
    save(out, "west_omit_one", omit)
    w = t[(t.model == "Rec") & t.basin.isin(WEST)]
    assert len(w) == 319 and w.event_id.nunique() == 151
    assert t[(t.model == "Rec") & (t.basin == "East_joint")].event_id.nunique() == 189
    print(
        d[["model", "native_deep_macro", "native_deep_pooled", "cell_deep_macro", "area_macro"]]
        .round(4)
        .to_string(index=False)
    )


def run(tag, basins, sdlist):
    out = results_location(tag, basins, sdlist)
    parent = np.load(CACHE / "parent.npy", mmap_mode="r")
    t = pd.read_parquet(C / "test_500.parquet", columns=["e", "ix", "deep20", "a", "v", "cell_v"])
    ids = pd.read_csv(Q / "test_ids.csv").event_id.to_numpy()
    prior = pd.read_csv(OLD / "basin_events.csv")
    prior = prior[prior.model == "Rec"]
    rows = []
    seedrows = []
    events = []
    cuts = []
    diags = []
    for b in basins:
        r, s, tb, c, d = one(tag, b, sdlist, t, ids, prior, parent)
        rows.extend(r)
        seedrows.extend(s)
        events.append(tb)
        cuts.extend(c)
        diags.append(d)
        gc.collect()
    df = comparisons(pd.DataFrame(rows), ["basin"])
    sd = comparisons(pd.DataFrame(seedrows), ["basin", "seed"])
    tt = pd.concat(events, ignore_index=True)
    assert not tt.duplicated(["basin", "event_id", "model"]).any()
    diag = pd.DataFrame(diags).merge(
        pd.read_csv(QA / "folds.csv"), on="basin", validate="one_to_one"
    )
    assert np.array_equal(diag.n_test_events, diag.n_events)
    assert np.array_equal(diag.n_cells, diag.eligible_grid_500)
    save(out, "basin_results", df)
    save(out, "basin_seeds", sd)
    save(out, "basin_events", tt)
    save(out, "basin_diagnostics", diag)
    save(out, "cutoffs", cuts)
    if basins == BASINS:
        grouped(df, sd, tt, out)
    write_json(
        out / "summary_run.json",
        dict(
            tag=tag,
            seeds=sdlist,
            basins=basins,
            budget=0.1,
            n_policies=len(KEYS),
            outcomes=TARGETS,
            scale_m=500,
            x_sha256=json.loads((QA / tag / "inputs.json").read_text())["x_sha256"],
        ),
    )
    stamp("saved", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tag", default="wc30")
    p.add_argument("--basins", nargs="+", choices=BASINS, default=BASINS)
    p.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    a = p.parse_args()
    run(a.tag, a.basins, a.seeds)
