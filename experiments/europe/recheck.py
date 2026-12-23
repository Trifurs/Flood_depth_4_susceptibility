"""Independently replay saved secondary XGBoost heads on 8,192 wet and background rows."""

from settings import C, Q, R, X, load, stamp
import numpy as np
import pandas as pd
import xgboost as xgb


def validate():
    tr = pd.read_parquet(C / "train_500.parquet", columns=["ix"])
    wet = tr.ix.values
    dry = np.flatnonzero(load(500, "dist_wet") > 0)
    sample = np.r_[
        np.random.default_rng(31).choice(wet, 4096, replace=False),
        np.random.default_rng(32).choice(dry, 4096, replace=False),
    ]
    a = load(500, "X")[sample]
    lag = np.load(C / "lag_eval.npy", mmap_mode="r")[sample]
    pre = np.load(C / "context_pre.npy", mmap_mode="r")[sample]
    out = []
    for p in sorted((X / "models/additional").glob("*.ubj")):
        k, s = p.stem.rsplit("_", 1)
        if k.startswith("Lag"):
            x = lag[:, :-2] if k.endswith("0") else lag
        else:
            x = pre if k.startswith("Pre") else a
        b = xgb.Booster()
        b.load_model(p)
        b.set_param({"nthread": 2})
        assert b.num_boosted_rounds() == 400 and b.num_features() == x.shape[1]
        v = b.inplace_predict(np.ascontiguousarray(x))
        cached = np.load(C / f"more_{k}_{s}.npy", mmap_mode="r")[sample]
        err = np.abs(v - cached)
        assert np.allclose(v, cached, atol=1e-5, rtol=1e-5)
        out.append(
            dict(
                model=k,
                seed=s,
                trees=400,
                features=x.shape[1],
                n=len(sample),
                abs_max=err.max(),
                changed=(err > 0).sum(),
            )
        )
    assert len(out) == 130
    d = pd.DataFrame(out)
    d.to_csv(Q / "secondary_replay.csv", index=False)
    stamp("verified", len(d), d.abs_max.max(), d.changed.sum())


def replay():
    if not (R / "land_refit/stats/run.json").is_file():
        raise FileNotFoundError("Missing prerequisite: check preceding stages.")
    validate()


if __name__ == "__main__":
    replay()
