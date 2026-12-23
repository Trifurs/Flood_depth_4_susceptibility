"""Paired event-ID resampling, retaining shared events across the 12 western basins."""

from shared import BASINS, KEYS, OUT, Q, WEST, stamp
from pathlib import Path
import numpy as np
import pandas as pd
from summarize import TARGETS, PAIRS, save
import argparse

SEED = 20261222


def contrasts(x):
    return np.stack([x[..., KEYS.index(a)] - x[..., KEYS.index(b)] for a, b in PAIRS], axis=-1)


def sample(tab, basins, target, draws, seed):
    den = TARGETS[target][0]
    rate = target + "_pct"
    keep = tab.loc[tab.basin.isin(basins) & (tab[den] > 0)]
    mat = keep.pivot(index=["basin", "event_id", den], columns="model", values=rate)[KEYS]
    assert np.isfinite(mat.to_numpy()).all()
    bindex = mat.index.get_level_values("basin")
    assert set(bindex) == set(basins)
    codes, events = pd.factorize(mat.index.get_level_values("event_id"), sort=True)
    mass = mat.index.get_level_values(den).to_numpy()
    x = mat.to_numpy()
    n = len(events)
    rng = np.random.default_rng(seed)
    weights = np.empty((draws, n), dtype=np.uint16)
    for first in range(0, draws, 1000):
        num = min(1000, draws - first)
        picked = rng.integers(0, n, size=(num, n), dtype=np.int32)
        picked += np.arange(num, dtype="i4")[:, None] * n
        weights[first : first + num] = np.bincount(picked.ravel(), minlength=num * n).reshape(
            num, n
        )
    valid = np.ones(draws, bool)
    means = np.zeros((2, len(KEYS)))
    samples = np.zeros((2, draws, len(KEYS)))
    indiv = np.zeros((len(basins), 2, len(KEYS)))
    for i, b in enumerate(basins):
        loc = np.flatnonzero(bindex == b)
        weights_b = weights[:, codes[loc]].astype("f8")
        valid &= weights_b.sum(axis=1) > 0
        for m in (0, 1):
            wt = weights_b if not m else weights_b * mass[None, loc]
            total = wt.sum(axis=1)
            num = np.einsum("ij,jk->ik", wt, x[loc], optimize=False)
            samples[m] += num / np.where(total > 0, total, 1)[:, None] / len(basins)
            indiv[i, m] = (
                x[loc].mean(axis=0) if not m else np.average(x[loc], weights=mass[loc], axis=0)
            )
    means = indiv.mean(axis=0)
    assert valid.any() and (valid.all() or len(basins) > 1)
    assert np.isfinite(samples).all()
    counts = dict(
        n_basins=len(basins),
        n_event_basin=len(mat),
        unique_events=n,
        events_in_multiple_basins=int((np.bincount(codes) > 1).sum()),
        reps=draws,
        valid_reps=int(valid.sum()),
        discarded=int((~valid).sum()),
        bootstrap_seed=seed,
    )
    return means, samples[:, valid], counts, indiv, x


def run(out, draws, exclude10=False):
    df = pd.read_csv(out / "basin_events.csv")
    if exclude10:
        local = pd.read_csv(Q / "test_ids.csv")
        assert local.local.sum() == 10
        df = df[~df.event_id.isin(local.event_id[local.local])]
    summary = pd.read_csv(out / "basin_results.csv")
    available = set(df.basin)
    regions = {b: [b] for b in BASINS if b in available}
    if set(WEST) <= available:
        regions = {"West12": WEST, **regions}
    rows = []
    single = []
    for region, basins in regions.items():
        for target in TARGETS:
            result = sample(df, basins, target, draws, SEED)
            means, sampled, counts, individual, event = result
            for ix, agg in enumerate(("macro", "pooled")):
                metric = target + "_" + agg
                observed = means[ix]
                if not exclude10:
                    check = (
                        summary[summary.basin.isin(basins)]
                        .groupby("model")[metric]
                        .mean()
                        .loc[KEYS]
                    )
                    np.testing.assert_allclose(observed, check, rtol=0, atol=1.0e-8)
                low, high = np.quantile(sampled[ix], [0.025, 0.975], axis=0)
                row = dict(basin=region, metric=metric, target=target, aggregation=agg, **counts)
                for i, key in enumerate(KEYS):
                    single.append(
                        dict(**row, model=key, capture=observed[i], lo95=low[i], hi95=high[i])
                    )
                est = contrasts(observed)
                lo, hi = np.quantile(contrasts(sampled[ix]), [0.025, 0.975], axis=0)
                differences = contrasts(individual[:, ix])
                for i, (a, b) in enumerate(PAIRS):
                    col = contrasts(event)[:, i]
                    rows.append(
                        dict(
                            **row,
                            model=a,
                            reference=b,
                            delta=est[i],
                            lo95=lo[i],
                            hi95=hi[i],
                            basins_improved=int((differences[:, i] > 1.0e-8).sum()),
                            event_basin_wins=int((col > 1.0e-8).sum()),
                            event_basin_ties=int((abs(col) <= 1.0e-8).sum()),
                            event_basin_losses=int((col < -1.0e-8).sum()),
                        )
                    )
    suffix = "_omit10" if exclude10 else ""
    both = pd.DataFrame(rows)
    se = pd.DataFrame(single)
    save(out, "basin_event_intervals" + suffix, both)
    save(out, "basin_capture_intervals" + suffix, se)
    charts = both[(both.model == "Full") & both.reference.isin(["Rec", "Full_four"])].copy()
    for field in ["model", "reference"]:
        q = se[["basin", "metric", "model", "capture"]].rename(
            columns={"model": field, "capture": field + "_pct"}
        )
        charts = charts.merge(q, on=["basin", "metric", field], validate="many_to_one")
    save(out, "chart_data" + suffix, charts)
    stamp("paired intervals", len(both), "omit10", exclude10)
    print(
        charts[
            (charts.metric == "native_deep_macro") & charts.basin.isin(["West12", "East_joint"])
        ][
            [
                "basin",
                "model",
                "reference",
                "model_pct",
                "reference_pct",
                "delta",
                "lo95",
                "hi95",
                "unique_events",
                "valid_reps",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=OUT / "wc30")
    p.add_argument("--draws", type=int, default=20_000)
    p.add_argument(
        "--omit10",
        action="store_true",
        help="Also run sensitivity excluding the ten prior diagnostic events",
    )
    a = p.parse_args()
    run(a.out, a.draws)
    if a.omit10:
        run(a.out, a.draws, True)
