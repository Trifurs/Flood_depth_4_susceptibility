"""Five matched initialization and sample pairs for the shared-head ablation."""

from settings import C, R, load, seeds, stamp
import numpy as np
import pandas as pd
from family import F, evaluate, nnfit, sampling, scale, store, training
from family_results import calc, get


def extra():
    if not (F / "ResNet_71.csv").exists():
        raise FileNotFoundError("Missing prerequisite: check preceding stages.")

    test, cal, tst, ix = sampling()
    d = pd.read_parquet(C / "train_500.parquet")
    xf = load(500, "X")
    xp = xf[test]
    data = []
    for sd in seeds:
        a, y = training(sd, d)
        x = xf[a]
        z, zp = scale(x, xp)
        for nm in ["QuadHead-MTNet", "QuadHead-zero"]:
            name = nm + "_" + str(sd)
            file = store / (name + ".npy")
            if not file.exists():
                stamp("run", name)
                res = nnfit(nm, sd, z, y, zp)
                np.save(file, np.array(res, "f4"))
                evaluate(tst, ix, cal, res, nm, sd).to_csv(F / (name + ".csv"), index=False)
            data.append(calc(nm, sd, get(np.load(file)), test, cal, tst, ix, save=False))
    q = pd.concat(data)
    q.to_csv(R / "benchmark/ablation_five.csv", index=False)
    out = (
        q.groupby(["family", "scope", "target", "score"])[["macro", "pooled"]].mean().reset_index()
    )
    out.to_csv(R / "benchmark/ablation_means.csv", index=False)


if __name__ == "__main__":
    extra()
