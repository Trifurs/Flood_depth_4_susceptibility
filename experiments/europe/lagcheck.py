"""Check lag-only and fully coded XGBoost predictions."""

from settings import C, Q, X, load, stamp
import numpy as np
import pandas as pd
import xgboost as xgb


def replay():
    ix = np.random.default_rng(714).choice(len(load(500, "ids")), 8192, replace=False)
    mats = {
        k: np.load(C / ("lag_" + key + "eval.npy"), mmap_mode="r")[ix]
        for k, key in (("H0", ""), ("H4", "four_"))
    }
    mats["H0"] = mats["H0"][:, :-2]
    rows = []
    for p in sorted((X / "models_lag").glob("*.ubj")):
        k, s = p.stem.rsplit("_", 1)
        x = np.ascontiguousarray(mats[k[:2]])
        b = xgb.Booster()
        b.load_model(p)
        b.set_param({"nthread": 2})
        assert b.num_boosted_rounds() == 400 and b.num_features() == x.shape[1]
        y = b.inplace_predict(x)
        v = np.load(C / f"more_{p.stem}.npy", mmap_mode="r")[ix]
        err = np.abs(y - v)
        assert np.allclose(y, v, atol=1e-5, rtol=1e-5)
        rows.append(
            dict(
                model=k,
                seed=s,
                trees=400,
                features=x.shape[1],
                n=len(v),
                abs_max=err.max(),
                changed=(err > 0).sum(),
            )
        )
    assert len(rows) == 30
    a = pd.DataFrame(rows)
    a.to_csv(Q / "replay_lag.csv", index=False)
    stamp("verified", len(a), a.abs_max.max(), a.changed.sum())


if __name__ == "__main__":
    replay()
