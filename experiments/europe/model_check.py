"""Replay saved boosters on a stratified deterministic sample and validate negative draws."""

from settings import C, M, Q, X, clim, cols, load, scales, seeds, stamp
import numpy as np
import pandas as pd
import xgboost as xgb


def wait(files):
    if not all(p.exists() for p in files):
        raise FileNotFoundError("Missing prerequisite: check preceding stages.")


def run():
    logs = []
    sample = []
    for suffix in ["", "_noclim", "_5min"]:
        for m in scales:
            train = pd.read_parquet(C / f"train_{m}.parquet", columns=["ix"])
            fit = train.ix.to_numpy()
            n = len(fit)
            xf = (
                np.load(M / "experiment/cache" / f"X_{m}.npy", mmap_mode="r")
                if suffix == "_5min" else load(m, "X")
            )
            assert xf.shape[1] == len(cols)
            dry = np.ones(len(xf), bool)
            dry[fit] = False
            di = np.flatnonzero(dry)
            used = np.zeros(len(xf), bool)
            inputs = [c for c in cols if suffix != "_noclim" or c not in clim]
            pos = [cols.index(name) for name in inputs]
            xcheck = np.r_[
                np.random.default_rng(31).choice(fit, 4096, replace=False),
                np.random.default_rng(32).choice(di, 4096, replace=False),
            ]
            batch = np.ascontiguousarray(xf[xcheck][:, pos])
            for seed in seeds:
                model_path = X / "models" / f"{m}{suffix}"
                keys = ["P", "F", "D4", "D"] + ([] if suffix else ["D2"])
                wait([C / f"pred{suffix}_{m}_{seed}_{k}.npy" for k in keys])
                bg = np.load(model_path / f"bg_{seed}.npy")
                assert np.array_equal(np.random.default_rng(seed).choice(di, n, replace=False), bg)
                assert dry[bg].all()
                used[bg] = True
                for key in keys:
                    b = xgb.Booster()
                    b.load_model(model_path / f"{key}_{seed}.ubj")
                    b.set_param({"nthread": 2})
                    assert b.num_boosted_rounds() == 400 and b.num_features() == len(pos)
                    ref = b.inplace_predict(batch)
                    saved = np.load(C / f"pred{suffix}_{m}_{seed}_{key}.npy", mmap_mode="r")
                    assert len(saved) == len(xf)
                    diff = (ref.view("u4") != saved[xcheck].view("u4")).sum()
                    logs.append(
                        dict(
                            scale_m=m,
                            climate=suffix != "_noclim",
                            treatment=suffix.lstrip("_") or "primary",
                            seed=seed,
                            head=key,
                            trees=400,
                            channels=len(pos),
                            n=len(ref),
                            different=int(diff),
                        )
                    )
                    assert not diff, logs[-1]
            stamp("Verified", suffix, m, len(logs), "models")
            sample.append(
                dict(
                    scale_m=m,
                    climate=suffix != "_noclim",
                    treatment=suffix.lstrip("_") or "primary",
                    domain=len(xf),
                    observed=n,
                    background_per_seed=n,
                    unrecorded=len(di),
                    unique_background=int(used.sum()),
                    coverage_pct=100 * used.sum() / len(di),
                )
            )
    assert len(logs) == len(scales) * len(seeds) * (5 + 4 + 4)
    pd.DataFrame(logs).to_csv(Q / "model_replay.csv", index=False)
    pd.DataFrame(sample).to_csv(Q / "background.csv", index=False)


if __name__ == "__main__":
    run()
