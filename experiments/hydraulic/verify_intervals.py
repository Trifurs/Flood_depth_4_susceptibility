"""Independent rerun from saved basin totals, using direct weighted summation."""

from pathlib import Path
import pandas as pd
import numpy as np
from transfer import SCORES, HERE


def check(name):
    folder = HERE / name
    x = pd.read_parquet(folder / "capture_by_hybas5.parquet")
    pairs = pd.read_csv(folder / "paired.csv")
    seed = 20261221
    rng = np.random.default_rng(seed)
    errors = []
    for scenario in ("10", "100", "500", "integral"):
        sub = x[x.scenario == scenario]
        ids = np.sort(sub.loc[(sub.metric == "area_m2") & (sub.HYBAS_ID != 0), "HYBAS_ID"].unique())
        n = len(ids)
        draws = rng.multinomial(n, np.full(n, 1 / n), size=5000).astype("f8")
        sel = pairs[pairs.scenario.astype(str) == scenario]
        for metric, g in sub.groupby("metric"):
            sims = {}
            for m, h in g.groupby("scale_m"):
                q = h.set_index("HYBAS_ID").reindex(ids, fill_value=0.0)
                v = q[["denominator", *SCORES]].to_numpy("f8")
                assert np.isfinite(v).all() and v.min() >= 0
                out = np.einsum("ij,jk->ik", draws, v, optimize=False)
                assert np.all(out[:, 0] > 0) and np.isfinite(out).all()
                for j, k in enumerate(SCORES, 1):
                    sims[m, k] = 100 * out[:, j] / out[:, 0]
            for r in sel[sel.metric == metric].itertuples():
                diff = sims[r.scale_m, r.score] - sims[r.ref_scale_m, r.reference]
                lo, hi = np.quantile(diff, [0.025, 0.975])
                errors.append(max(abs(lo - r.mapped_lo_pp), abs(hi - r.mapped_hi_pp)))
    assert len(errors) == len(pairs) and max(errors) < 1.0e-8, (name, len(errors), max(errors))
    return dict(
        directory=name, paired_intervals=len(errors), max_abs_endpoint_difference_pp=max(errors)
    )


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folders", nargs="*")
    p.add_argument("--out", type=Path, default=HERE / "interval_check.csv")
    args = p.parse_args()
    folders = args.folders or [
        "reference_area",
        "reference_core",
        "reference",
        "primary",
        "primary_core",
        "primary_clear",
        "primary_centre",
        "primary_eligible",
    ]
    assert all((HERE / f / "run.json").exists() for f in folders)
    result = pd.DataFrame([check(f) for f in folders if (HERE / f / "run.json").exists()])
    print(result.to_string(index=False))
    result.to_csv(args.out, index=False)
