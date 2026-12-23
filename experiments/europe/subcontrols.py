"""Matched predictor and loss controls. Same 40,000 positives, 40,000 sampled backgrounds and reference panel as family benchmark."""

from settings import C, R, clim, cols, load, seeds
import json
import numpy as np
import pandas as pd
from family import sampling, training
from family_results import calc, get
from more import fit
import gc

dest = R / "features"
dest.mkdir(exist_ok=True)


def main():
    test, cal, t, ix = sampling()
    np.random.seed(809)
    x = load(500, "X")
    tr = pd.read_parquet(C / "train_500.parquet")
    omit = {
        "complete": [],
        "omit_temp": ["BIO01_MAT", "BIO04_Tseas"],
        "omit_climate": clim,
        "reduced": ["TWI_proxy", "TPI_500m"],
        "omit_rain_extreme": ["Rx5_pre15_cv", "H05_Rx5day"],
        "omit_terrain": ["HAND_HS10"],
    }
    for nm, drop in omit.items():
        xp = np.ascontiguousarray(x[test][:, [k not in drop for k in cols]])
        for sd in seeds[:3]:
            f = dest / (nm + "_" + str(sd) + ".csv")
            if f.exists():
                continue
            idx, y = training(sd, tr)
            xx = np.ascontiguousarray(x[idx][:, [k not in drop for k in cols]])
            pr = []
            for j, v in enumerate(y):
                pr.append(
                    fit(
                        nm + str(j),
                        sd,
                        xx,
                        np.arange(len(v)),
                        v,
                        "binary:logistic" if j == 0 else "reg:squarederror",
                        predict=xp,
                        save=False,
                    )
                )
            calc(nm, sd, get(pr), test, cal, t, ix, save=False).to_csv(f, index=False)
        del xp
        gc.collect()
    z = pd.concat([pd.read_csv(dest / f"{nm}_{sd}.csv") for nm in omit for sd in seeds[:3]])
    z.groupby(["family", "scope", "target", "score"])[
        ["macro", "pooled"]
    ].mean().reset_index().to_csv(dest / "means.csv", index=False)
    (dest / "drop.json").write_text(json.dumps(omit, indent=2))


if __name__ == "__main__":
    main()
