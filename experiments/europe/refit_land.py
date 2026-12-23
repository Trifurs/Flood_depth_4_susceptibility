"""500 m strict-land refit with the same imputations, objectives, seeds and score definition."""

from settings import C, R, X, load, seeds, stamp
import numpy as np
import pandas as pd
import gc
import sys
import subprocess
from more import fit
from evaluate import Test, cutoffs

folder = R / "land_refit"
folder.mkdir(exist_ok=True)


def main():
    x = load(500, "X")
    w = load(500, "land")
    wet = pd.read_parquet(C / "train_500.parquet")
    wet = wet.loc[w[wet.ix] == 1].reset_index(drop=True)
    p = wet.ix.to_numpy()
    assert len(p) > 0 and len(p) < 2126103 and w.sum() == 39557520
    keep = np.asarray(w, dtype=bool)
    keep[p] = False
    neg = np.flatnonzero(keep)
    t = Test(500)
    ev = []
    bounds = []
    for sd in seeds:
        bg = np.random.default_rng(sd).choice(neg, len(p), replace=False)
        assert np.all(w[bg]) and not np.intersect1d(p, bg).size
        np.save(X / "models/additional" / f"LandBG_{sd}.npy", bg.astype("i4"))
        occ = fit(
            "LandP", sd, x, np.r_[p, bg], np.repeat([1, 0], len(p)).astype("f4"), "binary:logistic"
        )
        f = fit("LandF", sd, x, p, np.log(wet.freq.to_numpy("f4")))
        d = fit("LandD", sd, x, p, np.log1p(wet.depth.to_numpy("f4")))
        c = fit("LandD4", sd, x, p, np.log1p(wet.depth_four.to_numpy("f4")))
        del occ, f, d, c
        gc.collect()
    for name in ["Rec", "Full_four", "Full", "Bal", "Binary"]:
        z = np.zeros(len(w), "f8")
        for sd in seeds:
            v = lambda key: np.load(C / f"more_Land{key}_{sd}.npy", mmap_mode="r")
            vec = v("P")
            if name != "Binary":
                vec = vec * np.exp(v("F").clip(0, 4.5))
            if name in ["Full", "Full_four", "Bal"]:
                d = np.expm1(v("D4" if name == "Full_four" else "D").clip(0, 4))
                vec = vec * (np.sqrt(d.clip(min=1.0e-6)) if name == "Bal" else d)
            z += vec.astype("f8") / 5
        s = z.astype("f4")
        del z
        ct = next(cutoffs(s, w, [0.10]))
        assert abs(ct["selected_km2"] - 988938.0) < 1.0e-5
        ev.append(t.calc("land", s, "Land_" + name, ct))
        bounds.append(dict(model=name, nwet=len(p), ndry=len(neg), **ct))
    prev = pd.read_csv(R / "per_event_land.csv").query("budget==.1 and scale_m==500")
    assert len(prev) == 1650
    from score500 import score

    for nm in ["Bal", "Binary"]:
        v = score(nm)
        ev.append(t.calc("land", v, nm, next(cutoffs(v, w, [0.10]))))
    frame = pd.concat([prev, *ev], ignore_index=True)
    assert len(frame) == 5500
    frame.to_csv(folder / "per_event.csv", index=False)
    pd.DataFrame(bounds).to_csv(folder / "thresholds.csv", index=False)
    subprocess.run(
        [
            sys.executable,
            "-B",
            "code/pairs.py",
            "--input",
            folder / "per_event.csv",
            "--out",
            folder / "stats",
            "--clusters",
            R / "stats/event_clusters.csv",
            "--restricted-domain",
            "--scores",
            *frame.score.unique().tolist(),
        ],
        check=True,
    )
    stamp("complete", len(p), len(neg))


if __name__ == "__main__":
    main()
