"""Compute within-flood depth contrasts by held-out basin.

The compact replay reads paired flooded areas and volumes. Pass --run with
the path to a staged next directory to rebuild those inputs from basin fits.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

if __package__:
    from .regions import BASINS, SEEDS
else:
    from regions import BASINS, SEEDS


def fractional_bins(scores, weights, count, descending=False):
    """Split land into equal areas, allocating ties proportionally at boundaries."""
    key = -scores if descending else scores
    order = np.argsort(key, kind="stable")
    sorted_scores = key[order]
    start = np.r_[0, np.flatnonzero(sorted_scores[1:] != sorted_scores[:-1]) + 1]
    sizes = np.diff(np.r_[start, len(order)])
    weight = weights[order]
    mass = np.add.reduceat(weight, start)
    assert (mass > 0).all()
    end = np.cumsum(mass)
    begin = np.r_[0.0, end[:-1]]
    bounds = np.linspace(0, end[-1], count + 1)
    for left, right in zip(bounds[:-1], bounds[1:]):
        fraction = np.clip((np.minimum(end, right) - np.maximum(begin, left)) / mass, 0, 1)
        allocated = np.repeat(fraction, sizes) * weight
        keep = allocated > 1.0e-9
        assert np.isclose(allocated[keep].sum(), end[-1] / count, rtol=0, atol=1.0e-5)
        yield order[keep], allocated[keep]


def estimate(folder, head, size):
    """Back-transform each conditional depth prediction before averaging seeds."""
    total = np.zeros(size)
    for seed in SEEDS:
        values = np.load(folder / f"{head}_{seed}.npy", mmap_mode="r")
        assert values.shape == (size,) and np.isfinite(values).all()
        if head == "D":
            values = np.expm1(values.clip(0, 4))
        total += values.astype("float64") / len(SEEDS)
    return total.astype("float32")


def paired_records(folder, observations, event_ids):
    """Return area and volume in the two extreme depth groups for each valid pair."""
    grid = np.load(folder / "eval_ix.npy")
    assert np.all(grid[1:] > grid[:-1])
    p = estimate(folder, "P", len(grid))
    d = estimate(folder, "D", len(grid))

    # Each region receives its own 10% allowance. Sort by cell ID for the join.
    zone, weights = next(fractional_bins(p, np.ones(len(grid)), 10, descending=True))
    order = np.argsort(zone)
    zone, weights = zone[order], weights[order]
    selected = grid[zone]
    ix = observations["ix"].to_numpy()
    loc = np.searchsorted(selected, ix).clip(max=len(selected) - 1)
    keep = selected[loc] == ix
    loc = loc[keep]
    area = observations["a"].to_numpy()[keep]
    volume = observations["v"].to_numpy()[keep]
    events = observations["e"].to_numpy()[keep]

    # Match on occurrence score and event before comparing predicted depth groups.
    intervals = fractional_bins(p[zone], weights, 10, descending=True)
    for interval, (cells, mass) in enumerate(intervals, 1):
        sums = []
        groups = fractional_bins(d[zone[cells]], mass, 5)
        for rank, (subset, share) in enumerate(groups, 1):
            if rank not in (1, 5):
                continue
            w = np.zeros(len(zone))
            w[cells[subset]] = share
            sums.extend(
                np.bincount(events, weights=w[loc] * x, minlength=len(event_ids))
                for x in (area, volume)
            )
        a1, v1, a5, v5 = sums
        for i in np.flatnonzero((a1 > 0) & (a5 > 0)):
            yield (folder.name, event_ids[i], interval, a1[i], v1[i], a5[i], v5[i])


def collect(root, tag):
    observed = pd.read_parquet(root / "cache/test_500.parquet", columns=["ix", "e", "a", "v"])
    ids = pd.read_csv(root / "qa/test_ids.csv").sort_values("e")
    np.testing.assert_array_equal(ids.e, np.arange(len(ids)))
    assert ids.event_id.is_unique and observed.e.between(0, len(ids) - 1).all()
    records = []
    for basin in sorted(BASINS):
        folder = root / "basins/models" / tag / basin
        records.extend(paired_records(folder, observed, ids.event_id.to_numpy()))
    columns = [
        "basin", "event_id", "P_interval", "area_low_m2", "volume_low_m3",
        "area_high_m2", "volume_high_m3",
    ]
    return pd.DataFrame(records, columns=columns)


def summarise(data):
    """Weight intervals equally within each flood, then floods equally within each region."""
    assert not data.duplicated(["basin", "event_id", "P_interval"]).any()
    assert data.P_interval.between(1, 10).all()
    assert (data.area_low_m2 > 0).all() and (data.area_high_m2 > 0).all()
    diff = data.volume_high_m3 / data.area_high_m2 - data.volume_low_m3 / data.area_low_m2
    assert np.isfinite(diff).all()
    events = diff.groupby([data.basin, data.event_id]).mean()
    by_basin = events.groupby(level="basin")
    return by_basin.agg(
        paired_events="size",
        mean_contrast_m="mean",
        positive_events=lambda x: (x > 0).sum(),
    ).reset_index()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--run", type=Path, help="Run directory containing cache, qa and basins")
    source.add_argument("--input", type=Path, help="Extracted basin_severity data directory")
    parser.add_argument("--tag", default="replica", help="Model directory name under basins/models")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.run:
        data = collect(args.run, args.tag)
    else:
        data = pd.read_csv(args.input / "area_volume.csv", float_precision="round_trip")
    summary = summarise(data)
    assert set(summary.basin) == set(BASINS)
    if args.input:
        expected = pd.read_csv(args.input / "basin_contrasts.csv")
        pd.testing.assert_frame_equal(summary, expected, rtol=1e-10, atol=1e-10)
        print("Verified all 13 regional depth contrasts.")
    args.out.mkdir(exist_ok=True, parents=True)
    if args.run:
        data.to_csv(args.out / "area_volume.csv", index=False)
    summary.to_csv(args.out / "basin_contrasts.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
