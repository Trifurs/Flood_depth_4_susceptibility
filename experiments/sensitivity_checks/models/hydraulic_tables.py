"""Summarize five-fold hydraulic validation and recompute main-basin intervals.

Use --cv with the staged hydraulic fit directory, or --input with the compact
hydraulic/cv directory from the verification dataset and --out with a new folder.
Both options use the same five holdouts per seed and the same paired bootstrap.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


KEYS = ["seed", "fold", "metric"]
AMOUNTS = ["denominator", "captured"]
BASIN_KEYS = ["metric", "model", "MAIN_BAS", "seed"]
BOOTSTRAP_SEED = 20261222


def read(path):
    return pd.read_csv(path, float_precision="round_trip")


def complete(records, expected):
    counts = records.groupby("seed").fold.nunique()
    seeds = sorted(counts[counts == 5].index)
    if expected is not None and set(seeds) != set(expected):
        raise ValueError(f"Complete seeds {seeds} differ from requested seeds {expected}")
    if not seeds:
        raise ValueError("No seed has results for all five folds")
    d = records[records.seed.isin(seeds)].copy()
    assert set(d.model) == {"area", "volume"}
    assert len(d) == 5 * len(seeds) * 2 * d.metric.nunique()
    assert not d.duplicated(KEYS + ["model"]).any()
    assert d.auc_wet.between(0, 1).all() and d.capture_pct.between(0, 100).all()
    np.testing.assert_allclose(d.capture_pct, 100 * d.captured / d.denominator, atol=1e-10)
    return d, seeds


def basin_records(folder, mapping, seeds):
    files = sorted(folder.glob("fold*_seed*.parquet"))
    chunks = [pd.read_parquet(p, use_threads=False) for p in files]
    d = pd.concat(chunks, ignore_index=True)
    d = d[d.seed.isin(seeds)]
    merged = d.merge(mapping, on=["index", "fold"], validate="many_to_one")
    assert len(merged) == len(d)
    return merged.groupby(BASIN_KEYS)[AMOUNTS].sum().reset_index()


def fold_means(d, mapping, seeds, response=None):
    pairs = d[d.model == "volume"].merge(
        d[d.model == "area"], on=KEYS, validate="one_to_one", suffixes=("_vol", "_area")
    )
    assert len(pairs) == len(d) // 2
    for name in [
        "denominator", "n_test", "heldout_sha256", "background_sha256",
        "wet_sha256", "n_train_wet", "n_train_background",
    ]:
        assert (pairs[name + "_vol"] == pairs[name + "_area"]).all()
    assert (pairs.n_train_wet_vol == pairs.n_train_background_vol).all()
    assert pairs.groupby("fold").heldout_sha256_vol.nunique().eq(1).all()
    assert pairs.groupby("fold").wet_sha256_vol.nunique().eq(1).all()
    assert pairs.groupby("fold").background_sha256_vol.nunique().eq(len(seeds)).all()
    wet = pairs.n_train_wet_vol + pairs.n_test_wet_vol
    assert wet.nunique() == 1
    if response is not None:
        assert response.shape == (wet.iloc[0], d.metric.nunique())
        totals = response.sum(axis=0)
    for _, one in d[d.model == "area"].groupby("seed"):
        assert one.drop_duplicates("fold").n_test.sum() == mapping.complete_n.sum()
        if response is not None:
            names = one[one.fold == 1].metric
            actual = one.groupby("metric").denominator.sum().reindex(names)
            np.testing.assert_allclose(actual, totals, rtol=1e-9)
    pairs["difference_pp"] = pairs.capture_pct_vol - pairs.capture_pct_area
    rows = []
    for metric, g in pairs.groupby("metric"):
        pooled = 100 * (g.captured_vol - g.captured_area).sum() / g.denominator_vol.sum()
        rows.append(dict(
            metric=metric, n_folds=5, n_seeds=len(seeds), pairs=len(g),
            area_pct=g.capture_pct_area.mean(), volume_pct=g.capture_pct_vol.mean(),
            difference_pp=g.difference_pp.mean(),
            positive_fold_seed_pairs=(g.difference_pp > 0).sum(),
            min_difference_pp=g.difference_pp.min(), max_difference_pp=g.difference_pp.max(),
            pooled_difference_pp=pooled,
        ))
    return pd.DataFrame(rows)


def intervals(d, records, mapping, seeds, draws):
    """Average predictions over seeds and draw whole main basins with replacement."""
    assert not records.duplicated(BASIN_KEYS).any()
    assert set(records.seed) == set(seeds)
    grouped = records.groupby(BASIN_KEYS[:-1])[AMOUNTS].mean().reset_index()
    ids = np.sort(mapping.loc[mapping.complete_n > 0, "MAIN_BAS"].unique())
    n = len(ids)
    freq = np.random.default_rng(BOOTSTRAP_SEED).multinomial(
        n, np.full(n, 1 / n), size=draws
    ).astype("f8")
    rows = []
    for metric, g in grouped.groupby("metric"):
        def pivot(key):
            values = g.pivot(index="MAIN_BAS", columns="model", values=key)
            return values.reindex(ids, fill_value=0.0)

        den = pivot("denominator")
        num = pivot("captured")
        np.testing.assert_allclose(den.area, den.volume, rtol=1e-11)
        expected = d[d.metric == metric].groupby("model")[AMOUNTS].sum() / len(seeds)
        for model in ["area", "volume"]:
            np.testing.assert_allclose(expected.loc[model, "captured"], num[model].sum(), rtol=1e-10)
            np.testing.assert_allclose(expected.loc[model, "denominator"], den[model].sum(), rtol=1e-10)
        amounts = den.area.to_numpy()
        diff = (num.volume - num.area).to_numpy()
        totals = np.einsum("ij,j->i", freq, amounts, optimize=False)
        samples = np.einsum("ij,j->i", freq, diff, optimize=False) * 100 / totals
        assert np.isfinite(samples).all()
        lo, hi = np.percentile(samples, [2.5, 97.5])
        rows.append(dict(
            metric=metric, pooled_delta_pp=100 * diff.sum() / amounts.sum(),
            pooled_lo_pp=lo, pooled_hi_pp=hi, main_basins=n, draws=draws, seeds=len(seeds),
        ))
    return pd.DataFrame(rows)


def run(folder, out, expected, draws, compact):
    out.mkdir(exist_ok=True, parents=True)
    mapping = read(folder / "basins_folds.csv")[["index", "MAIN_BAS", "fold", "complete_n"]]
    d, seeds = complete(read(folder / ("complete_folds.csv" if compact else "by_fold.csv")), expected)
    if compact:
        response = None
        records = read(folder / "basin_amounts.csv.gz")
    else:
        response = np.load(folder / "response.npy", mmap_mode="r")
        records = basin_records(folder, mapping, seeds)
    means = fold_means(d, mapping, seeds, response)
    pooled = intervals(d, records, mapping, seeds, draws)
    result = means.merge(pooled, on="metric", validate="one_to_one")
    assert len(result) == d.metric.nunique()
    np.testing.assert_allclose(result.pooled_difference_pp, result.pooled_delta_pp, atol=1e-10)
    if compact:
        pd.testing.assert_frame_equal(result, read(folder / "complete_summary.csv"),
                                      rtol=1e-10, atol=1e-10, check_dtype=False)
    else:
        records.to_csv(out / "basin_amounts.csv.gz", index=False,
                       compression={"method": "gzip", "compresslevel": 7, "mtime": 1})
        d.to_csv(out / "complete_folds.csv", index=False)
    pooled.to_csv(out / "pooled_main_basin.csv", index=False)
    result.to_csv(out / "complete_summary.csv", index=False)
    print("Verified", len(result), "metrics for five folds and seeds", seeds)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--cv", type=Path)
    source.add_argument("--input", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--draws", type=int, default=5000)
    args = parser.parse_args()
    if args.input and (not args.out or args.out.resolve() == args.input.resolve()):
        parser.error("Compact replay requires a separate output directory")
    run(args.input or args.cv, args.out or args.cv, args.seeds, args.draws, bool(args.input))
