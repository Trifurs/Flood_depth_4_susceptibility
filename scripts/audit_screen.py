"""Check the locked predictor selection against every eligible grid cell.

The full-grid audit follows selection and does not change model inputs.
A temporary disk-backed rank matrix requires about 8 GiB at 500 m.
"""
import argparse
import gc
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from screen_predictors import FIELDS, GRIDS, maximum_sets, variance_inflation


def corr(x, block=100000):
    """Compute double precision covariance in two passes with bounded memory."""
    mean = x.mean(axis=0, dtype=np.float64)
    gram = np.zeros((x.shape[1], x.shape[1]))
    for start in range(0, len(x), block):
        diff = x[start:start + block] - mean
        gram += np.einsum("ni,nj->ij", diff, diff, optimize=False)
    sd = np.sqrt(np.diag(gram))
    values = gram / np.outer(sd, sd)
    if not np.isfinite(values).all():
        raise ValueError("Undefined correlation")
    return pd.DataFrame(values, columns=FIELDS, index=FIELDS)


def audit(cache, out):
    out.mkdir(exist_ok=True, parents=True)
    keep = json.loads((Path(__file__).resolve().parents[1] / "experiments/europe/retained.json").read_text())
    matrices = {}
    rows = []
    for m in reversed(GRIDS):
        print(f"Checking {m} m", flush=True)
        x = np.load(cache / f"X_candidates_{m}.npy", mmap_mode="r")
        if x.shape[1] != len(FIELDS):
            raise ValueError("Expected all candidate columns")
        p = corr(x)
        with tempfile.TemporaryDirectory(dir=out) as tmp:
            ranks = np.memmap(Path(tmp) / "ranks", dtype="f8", mode="w+", shape=x.shape, order="F")
            for i in range(x.shape[1]):
                ranks[:, i] = rankdata(x[:, i], method="average")
                print(f"Ranked {FIELDS[i]}", flush=True)
                gc.collect()
            s = corr(ranks)
            del ranks
        matrices[m] = s, p
        for kind, a in [("pearson", p), ("spearman", s)]:
            a.to_csv(out / f"{kind}_{m}.csv")
        for stage, cols in [("candidate", FIELDS), ("retained", keep)]:
            v = variance_inflation(p, cols)
            temp = s.loc[cols, cols].abs().to_numpy()
            np.fill_diagonal(temp, 0.0)
            i, j = np.unravel_index(temp.argmax(), temp.shape)
            rows.append([m, len(x), stage, len(cols), cols[i], cols[j], temp[i, j],
                         v.idxmax(), v.max(), 1 / v.max()])
    pd.DataFrame(rows, columns=[
        "scale_m", "cells", "stage", "predictors", "a", "b", "max_abs_rho",
        "max_vif_field", "max_vif", "min_tolerance",
    ]).to_csv(out / "summary.csv", index=False)
    sets = maximum_sets(matrices)
    check = {"max_size": len(sets[0][0]), "sets": len(sets), "retained": sets[0][0],
             "same_as_locked": sets[0][0] == keep}
    (out / "audit.json").write_text(json.dumps(check, indent=2) + "\n")
    print(check, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    opts = parser.parse_args()
    audit(opts.cache, opts.out)
