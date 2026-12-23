"""Rebuild each fold's eligible development labels from individual 500 m event cells."""

from shared import (
    BASINS,
    C,
    CACHE,
    OLD,
    P,
    Q,
    QA,
    SCALE,
    WEST,
    basin_inputs,
    load,
    remap,
    save_npy,
    save_npz,
    sha,
    stamp,
    write_json,
)
import numpy as np
import pyarrow as pa
import pandas as pd
import pyarrow.parquet as pq


def domain():
    pg = np.zeros(1240 * 1180, bool)
    pg[load(5000, "ids")] = True
    g = load(500, "ids")
    parent = remap(g, 5000).astype("i4")
    assert np.array_equal(np.bincount(parent, minlength=len(pg)), pg.astype("i4") * 100)
    save_npy(CACHE / "parent.npy", parent)
    return pg, parent


def events(pg):
    dev = pd.read_csv(Q / "dev_ids.csv")
    test = pd.read_csv(Q / "test_ids.csv")
    assert (
        dev.event_id.nunique() == len(dev) == 2274 and test.event_id.nunique() == len(test) == 550
    )
    assert not set(dev.event_id) & set(test.event_id)
    assert (dev.year < 2023).all() and (test.year >= 2023).all()
    assert np.array_equal(dev.e, np.arange(len(dev)))
    ref = pd.read_parquet(
        P / "result/01_data_and_factors/wet_events.parquet",
        columns=[
            "event_id",
            "grid_index",
            "outer_split",
            "scr_c20_05",
            "end_date",
            "start_date",
            "area_m2",
            "volume_cap20_m3",
        ],
    )
    ref = ref[(ref.scr_c20_05 == 1) & pg[ref.grid_index]]
    rdev = ref[ref.outer_split == "dev"]
    rtest = ref[ref.outer_split == "test"]
    assert set(rdev.event_id) == set(dev.event_id) and set(rtest.event_id) == set(test.event_id)
    assert rdev.end_date.astype(str).max() < "2023-01-01" <= rtest.start_date.astype(str).min()
    p = CACHE / "dev_cells.parquet"
    if not p.exists():
        parts = []
        for i, e in enumerate(dev.event_id):
            tab = pq.read_table(
                SCALE / "grids" / (e + ".parquet"),
                columns=["gid", "parent", "a", "v"],
                use_threads=False,
            )
            ok = pg[tab["parent"].to_numpy()]
            tab = tab.filter(ok).append_column("e", pa.array(np.full(int(ok.sum()), i, dtype="i2")))
            parts.append(tab)
        d = pa.concat_tables(parts).to_pandas(use_threads=False)
        del parts
        g = load(500, "ids")
        ix = np.searchsorted(g, d.gid.to_numpy()).astype("i4")
        assert np.array_equal(g[ix], d.gid) and np.array_equal(remap(g[ix], 5000), d.parent)
        d["ix"] = ix
        dep = (d.v / d.a).to_numpy()
        for edge in [0.5, 1.0, 2.0]:
            dep[np.abs(dep - edge) < 1e-12] = edge
        d["four"] = (
            d.a.to_numpy() * np.array([0.25, 0.75, 1.5, 3.0])[np.digitize(dep, [0.5, 1.0, 2.0])]
        )
        d = d[["e", "ix", "parent", "a", "v", "four"]]
        d.to_parquet(p.with_suffix(".tmp"), index=False)
        p.with_suffix(".tmp").replace(p)
    else:
        d = pd.read_parquet(p, use_threads=False)
    assert len(d) == 5371233 and not d.duplicated(["e", "ix"]).any()
    z = d.groupby("ix").agg(
        freq=("a", "size"), a=("a", "sum"), v=("v", "sum"), four=("four", "sum")
    )
    old = pd.read_parquet(C / "train_500.parquet").set_index("ix")
    assert z.index.equals(old.index) and np.array_equal(z.freq, old.freq)
    for k in ["a", "v", "four"]:
        np.testing.assert_array_equal(z[k], old[k])
    q = d.groupby(["e", "parent"])[["a", "v"]].sum()
    event_index = pd.Index(dev.event_id)
    ref0 = (
        rdev.assign(e=event_index.get_indexer(rdev.event_id))
        .set_index(["e", "grid_index"])
        .sort_index()
    )
    assert q.index.equals(ref0.index)
    np.testing.assert_allclose(q.a, ref0.area_m2, rtol=2e-8, atol=1e-5)
    np.testing.assert_allclose(q.v, ref0.volume_cap20_m3, rtol=2e-8, atol=1e-5)
    stamp("development labels agree with 500 m and archived 5 km data", len(d))
    return d, dev, test


def prepare():
    individual, joint = basin_inputs()
    pg, parent = domain()
    d, dev, test = events(pg)
    assert pd.read_csv(individual / "basins.csv").key.tolist() == WEST
    eids = (
        pd.read_csv(P / "result/01_data_and_factors/event_folds.csv")
        .sort_values("event_id")
        .event_id.to_numpy()
    )
    old = pd.read_csv(OLD / "basin_diagnostics.csv").set_index("basin")
    t = pd.read_parquet(C / "test_500.parquet", columns=["e", "ix"]).copy()
    valid = np.zeros(pg.shape, dtype="u1")
    masks = []
    diag = []
    events_out = []
    for b in BASINS:
        filename = joint if b == "East_joint" else individual / (b + ".npz")
        with np.load(filename) as z:
            train = np.zeros_like(pg)
            val = np.zeros_like(pg)
            train[z["train_grid"]] = True
            val[z["test_grid"]] = True
            train &= pg
            val &= pg
            allowed = dev.event_id.isin(eids[z["fit_event"].astype(int)]).to_numpy()
        assert not np.any(train & val)
        if b in WEST:
            valid += val
        touched = np.bincount(d.e[val[d.parent]], minlength=len(dev)) > 0
        in_train = train[d.parent.to_numpy()]
        candidate = np.bincount(d.e[in_train], minlength=len(dev)) > 0
        overlapping = touched & allowed & candidate
        use_event = allowed & ~touched & candidate
        kept = in_train & use_event[d.e]
        rows = d.loc[kept]
        assert not np.any(val[rows.parent]) and not np.any(touched[rows.e])
        assert np.array_equal(np.unique(rows.e), np.flatnonzero(use_event))
        grouped = rows.groupby("ix").agg(
            freq=("a", "size"), a=("a", "sum"), v=("v", "sum"), four=("four", "sum")
        )
        grouped["depth"] = grouped.v / grouped.a
        grouped["depth_four"] = grouped.four / grouped.a
        assert (grouped.depth > 0).all() and (grouped.depth <= 20.0001).all()
        assert np.all(train[parent[grouped.index]])
        ref = old.loc[b]
        trparents = rows[["e", "parent"]].drop_duplicates()
        tsel = val[parent[t.ix]]
        nt = t.e[tsel].nunique()
        check = dict(
            training_grid=int(train.sum()),
            eligible_grid=int(val.sum()),
            fitting_events=int(use_event.sum()),
            wet_training_grid=int(rows.parent.nunique()),
            wet_training_rows=len(trparents),
            held_out_dev_overlap=int(overlapping.sum()),
            n_events=int(nt),
        )
        for k, v in check.items():
            assert v == ref[k], (b, k, v, ref[k])
        diag.append(
            dict(
                basin=b,
                training_grid_500=int(train.sum()) * 100,
                eligible_grid_500=int(val.sum()) * 100,
                wet_training_grid_500=len(grouped),
                wet_training_rows_500=len(rows),
                n_test_rows_500=int(tsel.sum()),
                n_test_events=int(nt),
                any_dev_touch=int(touched.sum()),
                fitting_events=int(use_event.sum()),
                allowed_touch_conflicts=int(overlapping.sum()),
                post_exclusion_conflicts=int((touched & use_event).sum()),
                training_grid_5km=check["training_grid"],
                eligible_grid_5km=check["eligible_grid"],
                ignored_grid_500=int((pg & ~(train | val)).sum()) * 100,
                split_sha256=sha(filename),
            )
        )
        events_out.append(
            pd.DataFrame(
                dict(
                    basin=b,
                    event_id=dev.event_id,
                    allowed=allowed,
                    has_train=candidate,
                    touches_holdout=touched,
                    used=use_event,
                )
            )
        )
        masks.append(val)
        save_npz(CACHE / (b + "_split.npz"), train=train, test=val, events=use_event)
        table = CACHE / (b + "_train.parquet")
        grouped.reset_index().to_parquet(table.with_suffix(".tmp"), index=False)
        table.with_suffix(".tmp").replace(table)
        stamp("fold", b, "train labels", len(grouped), "test", int(val.sum()) * 100)
    assert valid.max() == 1
    pd.DataFrame(diag).to_csv(QA / "folds.csv", index=False)
    pd.concat(events_out, ignore_index=True).to_csv(QA / "events.csv", index=False)
    write_json(
        QA / "development.json",
        dict(
            folds=len(diag),
            dev_events=len(dev),
            test_events=len(test),
            n_500_rows=len(d),
            n_500_wet=int(d.ix.nunique()),
            n_5km_rows=499973,
            matches_500_aggregate=True,
            matches_5km_splits=True,
            west_nonoverlap=True,
            all_heldout_development_events_excluded=True,
        ),
    )


if __name__ == "__main__":
    prepare()
