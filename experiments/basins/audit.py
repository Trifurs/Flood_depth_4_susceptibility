"""Verify held-out cells and events, training-only imputation and independently replay predictions."""

from shared import (
    BASINS,
    CACHE,
    KEYS,
    MODELS,
    OLD,
    P,
    Q,
    QA,
    SEEDS,
    WEST,
    basin_inputs,
    cols,
    load,
    sha,
    stamp,
    write_json,
)
from pathlib import Path
import json
import numpy as np
import pandas as pd
import argparse
import gc
import xgboost as xgb
from summarize import results_location, TARGETS, save


def independently_reconstruct(tag, basins, sdlist, xfile, threads):
    individual, joint = basin_inputs()
    info = json.loads((QA / tag / "inputs.json").read_text())
    path = xfile or Path(info["x"])
    assert sha(path) == info["x_sha256"]
    x = np.load(path, mmap_mode="r")
    ids = load(500, "ids")
    parent = np.load(CACHE / "parent.npy", mmap_mode="r")
    assert len(x) == len(parent) == len(ids)
    for j in range(0, len(ids), 500000):
        sl = slice(j, j + 500000)
        z = ids[sl].astype("i8")
        assert np.array_equal(parent[sl], (z // 124000) * 1240 + (z % 12400) // 10)
    folds = pd.read_csv(QA / "folds.csv").set_index("basin")
    oldmeta = pd.read_csv(OLD / "basin_diagnostics.csv").set_index("basin")
    test = pd.read_csv(Q / "test_ids.csv")
    dev = pd.read_csv(Q / "dev_ids.csv")
    legacy_eids = (
        pd.read_csv(P / "result/01_data_and_factors/event_folds.csv")
        .sort_values("event_id")
        .event_id.to_numpy()
    )
    wet = pd.read_parquet(
        P / "result/01_data_and_factors/wet_events.parquet",
        columns=["event_id", "grid_index", "outer_split", "scr_c20_05"],
    )
    d = wet[
        (wet.outer_split == "dev") & (wet.scr_c20_05 == 1) & wet.grid_index.isin(load(5000, "ids"))
    ]
    assert set(dev.event_id) == set(d.event_id) and not set(d.event_id) & set(test.event_id)
    seen = np.zeros(len(ids), dtype="u1")
    misses = dict(np.load(CACHE / tag / "missing.npz"))
    geo = []
    rows = []
    mid_rows = []
    for b in basins:
        f = folds.loc[b]
        old_file = joint if b == "East_joint" else individual / (b + ".npz")
        assert sha(old_file) == f.split_sha256
        z = np.load(old_file)
        eligible = pd.Index(legacy_eids[z["fit_event"].astype(int)])
        touched = pd.Index(d.event_id[d.grid_index.isin(z["test_grid"])].unique())
        train_cells = d.grid_index.isin(z["train_grid"])
        fit_event = d.event_id.isin(eligible) & ~d.event_id.isin(touched)
        valid_events = pd.Index(d.event_id[train_cells & fit_event].unique())
        split = np.load(CACHE / (b + "_split.npz"))
        train = split["train"]
        val = split["test"]
        assert np.array_equal(
            np.flatnonzero(train), np.intersect1d(z["train_grid"], load(5000, "ids"))
        )
        assert np.array_equal(
            np.flatnonzero(val), np.intersect1d(z["test_grid"], load(5000, "ids"))
        )
        assert not (train & val).any()
        assert set(dev.event_id[split["events"]]) == set(valid_events)
        assert len(valid_events.intersection(touched)) == 0
        assert len(valid_events) == f.fitting_events == oldmeta.loc[b, "fitting_events"]
        directory = MODELS / tag / b
        eval_ix = np.load(directory / "eval_ix.npy", mmap_mode="r")
        assert np.array_equal(eval_ix, np.flatnonzero(val[parent]))
        if b in WEST:
            seen[eval_ix] += 1
        assert len(eval_ix) == 100 * int(oldmeta.loc[b, "n_cells"])
        pfile = CACHE / (b + "_train.parquet")
        params = json.loads((directory / "params.json").read_text())
        assert params["labels_sha256"] == sha(pfile) and params["x_sha256"] == info["x_sha256"]
        positives = pd.read_parquet(pfile, columns=["ix"]).ix.to_numpy()
        assert train[parent[positives]].all() and not val[parent[positives]].any()
        assert np.array_equal(
            np.unique(parent[positives]), np.unique(d.grid_index[train_cells & fit_event])
        )
        dry = train[parent]
        dry[positives] = False
        bg = np.flatnonzero(dry)
        assert len(bg) + len(positives) == f.training_grid_500
        impute = json.loads((QA / tag / (b + "_imputation.json")).read_text())
        assert impute["medians"] == params["medians"]
        samples = [
            np.random.default_rng(9343).choice(len(eval_ix), min(4096, len(eval_ix)), replace=False)
        ]
        for k, ix in misses.items():
            valid_count = int(f.training_grid_500 - train[parent[ix]].sum())
            if len(ix):
                assert impute["valid_training_values"][k] == valid_count
                missing_here = ix[val[parent[ix]]]
                if len(missing_here):
                    samples.append(np.searchsorted(eval_ix, missing_here[:32]))
            mid_rows.append(
                dict(
                    basin=b,
                    predictor=k,
                    n_train=f.training_grid_500,
                    nonmissing_training_grid=valid_count,
                    missing_training_grid=f.training_grid_500 - valid_count,
                    missing_test_grid=int(val[parent[ix]].sum()),
                    median=impute["medians"].get(k, np.nan),
                )
            )
        idx = np.unique(np.concatenate(samples))
        indices = eval_ix[idx]
        test_x = x[indices]
        for k, value in impute["medians"].items():
            test_x[np.isin(indices, misses[k]), cols.index(k)] = value
        assert np.isfinite(test_x).all()
        score_maps = np.load(CACHE / tag / f"scores_{b}.npz") if sdlist == SEEDS else None
        if score_maps is not None:
            assert np.array_equal(score_maps["gid"], ids[eval_ix])
        model_checks = 0
        reconstructed = {k: np.zeros(len(idx), dtype=float) for k in KEYS}
        for sd in sdlist:
            complete = json.loads((directory / f"complete_{sd}.json").read_text())
            bg_path = directory / f"bg_{sd}.npy"
            assert sha(bg_path) == complete["negative_sha256"]
            actual = np.load(bg_path)
            expected = np.random.default_rng(sd).choice(bg, len(positives), replace=False)
            assert np.array_equal(actual, expected)
            assert not val[parent[actual]].any()
            head = {}
            for h in ["P", "F", "D4", "D"]:
                model = directory / f"{h}_{sd}.ubj"
                raw = directory / f"{h}_{sd}.npy"
                meta = json.loads((directory / f"{h}_{sd}.json").read_text())
                assert meta["model_sha256"] == sha(model) and meta["scores_sha256"] == sha(raw)
                booster = xgb.Booster(params={"nthread": threads})
                booster.load_model(model)
                booster.set_param({"nthread": threads})
                assert booster.num_boosted_rounds() == 400
                expected_y = booster.inplace_predict(test_x)
                actual_y = np.load(raw, mmap_mode="r")
                assert len(actual_y) == len(eval_ix)
                assert np.array_equal(expected_y.view("u4"), actual_y[idx].view("u4"))
                head[h] = expected_y
                model_checks += 1
            rr = head["P"] * np.exp(np.clip(head["F"], 0, 4.5))
            dd = np.expm1(np.clip(head["D"], 0, 4))
            four = np.expm1(np.clip(head["D4"], 0, 4))
            pred = dict(
                Rec=rr,
                Full=rr * dd,
                Full_four=rr * four,
                Binary=head["P"],
                Bal=rr * np.sqrt(np.maximum(dd, 1.0e-6)),
                Bal_four=rr * np.sqrt(np.maximum(four, 1.0e-6)),
            )
            for k in KEYS:
                reconstructed[k] += pred[k].astype(float) / len(sdlist)
            rows.append(
                dict(
                    basin=b,
                    seed=sd,
                    n_wet=len(positives),
                    n_background=len(actual),
                    overlap_train_test=0,
                    background_reproduced=True,
                    sample_size=len(idx),
                    booster_checks=4,
                    prediction_mismatches=0,
                )
            )
        if score_maps is not None:
            for k in KEYS:
                assert np.array_equal(score_maps[k][idx], reconstructed[k].astype("f4"))
        geo.append(
            dict(
                basin=b,
                held_out_dev_events=len(touched),
                training_events=len(valid_events),
                conflict_events=0,
                overlap_cells=0,
                n_test=len(eval_ix),
                heads=model_checks,
            )
        )
        stamp("replayed predictions", tag, b, model_checks, len(idx))
        del dry, bg
        gc.collect()
    assert seen.max() <= 1
    return geo, rows, mid_rows


def run(tag, basins, sdlist, xfile, threads):
    xgb.set_config(nthread=threads)
    out = results_location(tag, basins, sdlist)
    geo, rows, med = independently_reconstruct(tag, basins, sdlist, xfile, threads)
    save(out, "training_audit", geo)
    save(out, "seed_audit", rows)
    save(out, "medians", med)
    cut = pd.read_csv(out / "cutoffs.csv")
    assert len(cut) == len(basins) * len(KEYS) * (1 + len(sdlist))
    selected = cut.above_n500 + cut.tie_fraction * cut.ties_n500
    np.testing.assert_allclose(selected / 4, 0.1 * cut.domain_km2, rtol=0, atol=1e-5)
    events = pd.read_csv(out / "basin_events.csv")
    summary = pd.read_csv(out / "basin_results.csv").set_index(["basin", "model"])
    for (b, key), z in events.groupby(["basin", "model"]):
        table = summary.loc[(b, key)]
        for name, (den, source) in TARGETS.items():
            valid = z[den] > 0
            col = name + "_pct"
            assert np.array_equal(valid, z[col].notna())
            pts = z.loc[valid, col]
            assert pts.min() >= 0 and pts.max() <= 100
            np.testing.assert_allclose(
                [table[name + "_macro"], table[name + "_pooled"]],
                [pts.mean(), np.average(pts, weights=z.loc[valid, den])],
                rtol=0,
                atol=1e-8,
            )
    audit = dict(
        folds=len(geo),
        seeds=sdlist,
        n_models=4 * len(rows),
        heads_inference_checks=sum(4 * v["sample_size"] for v in rows),
        mismatch=0,
        max_budget_error_km2=float(cut.absolute_error_km2.max()),
        max_heldout_conflicts=0,
        max_spatial_intersection=0,
        reproduced_negative_samples=True,
        archived_parent_masks_verified=True,
        product_then_mean_verified=(sdlist == SEEDS),
        all_event_metrics_verified=True,
    )
    write_json(out / "audit.json", audit)
    stamp("audit complete", audit)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tag", default="wc30")
    p.add_argument("--x", type=Path)
    p.add_argument("--basins", nargs="+", choices=BASINS, default=BASINS)
    p.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    p.add_argument("--threads", type=int, choices=range(1, 9), default=4)
    a = p.parse_args()
    run(a.tag, a.basins, a.seeds, a.x, a.threads)
