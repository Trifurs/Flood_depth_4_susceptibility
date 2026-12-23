"""Reproduce the predictor screen using environmental covariates only.

Example:
    python scripts/screen_predictors.py --cache runs/full/next/cache --out screening
"""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

FIELDS = [
    "HAND_HS10", "BIO01_MAT", "BIO04_Tseas", "Elev_m", "BIO12_MAP", "BIO15_Pseas",
    "SOC_0_5", "UPA_cell_max", "Rx5_pre15_cv", "Clay_0_5", "TRI_500m", "H05_Rx5day",
    "Curv_mean", "CFVO_0_5", "Silt_0_5", "TWI_proxy", "TPI_500m", "HAND_fstd3",
    "C3S_cropland_pct", "C3S_tree_pct", "C3S_wetland_pct", "C3S_urban_pct", "C3S_water_pct",
]
PRIORITY = ("HAND_HS10", "BIO01_MAT", "TPI_500m")
GRIDS = (500, 1000, 2000, 5000)
SEED = 9327
LIMIT = 420639
VIF_LIMIT = 10.0
RHO = 0.80


def diagnostics(frame):
    if not np.isfinite(frame.to_numpy()).all():
        raise ValueError("Expected the same imputed environmental inputs used for fitting")
    return frame.corr(method="spearman"), frame.corr(method="pearson")


def variance_inflation(pearson, fields):
    block = pearson.loc[fields, fields].to_numpy()
    return pd.Series(np.linalg.inv(block).diagonal(), index=fields)


def maximum_sets(matrices, threshold=RHO):
    """Search by increasing deletion count, using the union of conflicts across grids."""
    fields = list(next(iter(matrices.values()))[0].columns)
    edges = {
        (a, b) for s, _ in matrices.values() for a, b in itertools.combinations(fields, 2)
        if abs(s.at[a, b]) >= threshold
    }
    for n in range(len(fields)):
        feasible = []
        for excluded in itertools.combinations(fields, n):
            if any(a not in excluded and b not in excluded for a, b in edges):
                continue
            keep = [x for x in fields if x not in excluded]
            try:
                worst = max(variance_inflation(p, keep).max() for _, p in matrices.values())
            except np.linalg.LinAlgError:
                continue
            if np.isfinite(worst) and worst < VIF_LIMIT:
                feasible.append((keep, float(worst)))
        if feasible:
            # Prefer drainage-relative height, the climate normal and topographic position.
            return sorted(feasible, key=lambda x: (tuple(p not in x[0] for p in PRIORITY), x[1], x[0]))
    raise ValueError("No feasible subset")


def run(cache, out):
    out.mkdir(parents=True, exist_ok=True)
    matrices, conflicts, records = {}, [], []
    for grid in GRIDS:
        file = cache / f"X_candidates_{grid}.npy"
        if not file.is_file():
            file = cache / f"X_{grid}.npy"
        matrix = np.load(file, mmap_mode="r")
        if matrix.ndim != 2 or matrix.shape[1] != len(FIELDS):
            raise ValueError(f"Expected {len(FIELDS)} candidates for {grid} m")
        j = np.random.default_rng(SEED).choice(len(matrix), LIMIT, replace=False)
        s, p = diagnostics(pd.DataFrame(matrix[np.sort(j)], columns=FIELDS))
        matrices[grid] = s, p
        for a, b in itertools.combinations(FIELDS, 2):
            if abs(s.at[a, b]) >= RHO:
                conflicts.append((grid, a, b, s.at[a, b]))
        s.to_csv(out / f"spearman_{grid}.csv")
        p.to_csv(out / f"pearson_{grid}.csv")
    choices = maximum_sets(matrices)
    keep = choices[0][0]
    (out / "keep.json").write_text(json.dumps(keep, indent=2) + "\n")
    pd.DataFrame(conflicts, columns=["scale_m", "a", "b", "rho"]).to_csv(
        out / "correlated_pairs.csv", index=False
    )
    pd.DataFrame([
        {"selected": i == 0, "max_vif": worst, "excluded": " ".join(x for x in FIELDS if x not in k)}
        for i, (k, worst) in enumerate(choices)
    ]).to_csv(out / "maximum_subsets.csv", index=False)
    logs = []
    for grid, (s, p) in matrices.items():
        pre = variance_inflation(p, FIELDS)
        post = variance_inflation(p, keep)
        for x in FIELDS:
            records.append((grid, x, x in keep, pre[x], post.get(x, np.nan)))
        for fields, name, values in [(FIELDS, "candidate", pre), (keep, "retained", post)]:
            r, a, b = max((abs(s.at[a, b]), a, b) for a, b in itertools.combinations(fields, 2))
            logs.append((grid, LIMIT, SEED, name, len(fields), a, b, r, values.idxmax(),
                         values.max(), 1 / values.max()))
    df = pd.DataFrame(records, columns=["scale_m", "field", "retained", "vif_before", "vif_after"])
    df.to_csv(out / "vif.csv", index=False)
    tab = df.pivot(index="field", columns="scale_m", values="vif_after").reindex(FIELDS)
    tab.columns = [f"vif_kept_{n}" for n in tab.columns]
    tab.insert(0, "retained", [x in keep for x in tab.index])
    tab.insert(1, "vif_candidate_500", df.loc[df.scale_m == 500, "vif_before"].values)
    tab.to_csv(out / "predictor_vif.csv")
    pd.DataFrame(logs, columns=[
        "scale_m", "n", "seed", "stage", "count", "a", "b", "max_abs_rho", "worst_field",
        "max_vif", "min_tolerance"
    ]).to_csv(out / "summary.csv", index=False)
    return keep


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    result = run(args.cache, args.out)
    reference = Path(__file__).resolve().parents[1] / "experiments/europe/retained.json"
    if reference.is_file() and result != json.loads(reference.read_text()):
        raise ValueError("Selected subset differs from the locked experimental design")
    print("Retained", len(result), "predictors:", ", ".join(result))
