"""Compute partial Spearman correlations for valid wet blocks."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from terrain_check import HERE, aggregate


def main(cache, archive, folder):
    local = pd.read_csv(folder / "hand_local.csv")
    fixed = local[(local.min_wet_fraction == 0) & local.original_pair & local.common]
    old = pd.read_csv(archive / "hand_summary.csv")
    old = old[(old.selection == "primary") & (old.hand == "wet")]
    support = pd.read_csv(archive / "hand_support.csv")
    rows = []
    for tile, d in fixed.groupby("tile"):
        with np.load(cache / f"{tile}_terrain.npz") as t:
            h = t["buffer"]
            upa = t["upa"]
        for event, xx in d.groupby("event_id"):
            info = next(support[(support.tile == tile) & (support.event_id == event)].itertuples())
            with np.load(cache / f"{tile}_{event}.npz") as a:
                w, v = a["w"], a["v"]
            for r in xx.itertuples():
                a, _, _ = aggregate(w, v, h, upa, info, r.scale_m)
                assert len(a) == r.n
                u = rankdata(a, axis=0)
                Z = np.column_stack([np.ones(len(a)), u[:, 3:]])
                resid = u[:, :3] - np.einsum(
                    "ij,jk->ik", Z, np.linalg.lstsq(Z, u[:, :3], rcond=None)[0]
                )
                rho = np.corrcoef(resid, rowvar=False)[0, 1:3] if len(a) >= 30 else (np.nan, np.nan)
                rows.append(
                    dict(
                        tile=tile,
                        event_id=event,
                        scale_m=r.scale_m,
                        source=r.source,
                        n=len(a),
                        partial_all=rho[0],
                        partial_wet=rho[1],
                    )
                )
    by = pd.DataFrame(rows)
    by.to_csv(folder / "partial_by_tile.csv", index=False)
    avg = (
        by.groupby(["source", "scale_m"])
        .agg(
            partial_wet=("partial_wet", "mean"),
            n_partial=("partial_wet", "count"),
            partial_whole=("partial_all", "mean"),
            n=("n", "sum"),
        )
        .reset_index()
    )
    check = old.merge(avg, on=["source", "scale_m"], validate="one_to_one")
    assert len(check) == len(old)
    np.testing.assert_allclose(check.partial_mean, check.partial_wet, atol=1e-11)
    assert np.array_equal(check.n_partial_x, check.n_partial_y)
    allrows = pd.read_csv(folder / "hand_by_scale.csv")
    wet = allrows[allrows.hand == "wet"].rename(
        columns={"pooled_rho": "pooled_wet", "mean_rho": "tile_mean_wet"}
    )
    whole = allrows[allrows.hand == "all"].rename(
        columns={"pooled_rho": "pooled_whole", "mean_rho": "tile_mean_whole"}
    )
    joined = whole.merge(
        wet, on=["source", "scale_m", "n_tiles", "n_blocks"], validate="one_to_one"
    ).merge(avg, on=["source", "scale_m"], validate="one_to_one")
    assert len(joined) == 16 and np.array_equal(joined.n_blocks, joined.n)
    result = joined[
        [
            "source",
            "scale_m",
            "pooled_whole",
            "pooled_wet",
            "tile_mean_whole",
            "tile_mean_wet",
            "n_blocks",
            "partial_wet",
            "n_tiles",
            "n_partial",
            "partial_whole",
        ]
    ]
    result.to_csv(folder / "hand_partial_correlations.csv", index=False)
    print(result[result.scale_m.isin([500, 2000])].round(6).to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=HERE / "inputs/terrain")
    p.add_argument("--archive", type=Path, default=HERE / "inputs/hand")
    p.add_argument("--out", type=Path, default=HERE / "terrain")
    a = p.parse_args()
    main(a.cache, a.archive, a.out)
