"""Build paired severity inputs from the screened five-seed no-climate fits."""
import argparse
import json
from pathlib import Path

import numpy as np

from depth_ablation import DROP, top_zone


def extract(root, out):
    original = json.loads((root / "models/500/params.json").read_text())
    reduced = json.loads((root / "models/500_noclim/params.json").read_text())
    assert DROP.issubset(original["inputs"])
    assert reduced["inputs"] == [x for x in original["inputs"] if x not in DROP]
    for name in ("seeds", "rounds", "scale_m", "npos", "ndry", "domain", "version"):
        assert original[name] == reduced[name]
    for name, value in original["params"].items():
        if name != "nthread":
            assert reduced["params"][name] == value
    size, seeds = reduced["domain"], reduced["seeds"]
    assert len(seeds) == len(set(seeds)) == 5
    p, d = np.zeros(size, dtype="f8"), np.zeros(size, dtype="f8")
    for seed in seeds:
        np.testing.assert_array_equal(
            np.load(root / f"models/500/bg_{seed}.npy"),
            np.load(root / f"models/500_noclim/bg_{seed}.npy"),
        )
        for key, values in (("P", p), ("D", d)):
            assert (root / f"models/500_noclim/{key}_{seed}.ubj").is_file()
            pred = np.load(root / f"cache/pred_noclim_500_{seed}_{key}.npy", mmap_mode="r")
            assert pred.shape == (size,) and np.isfinite(pred).all()
            for j in range(0, size, 1_000_000):
                sl = slice(j, j + 1_000_000)
                part = pred[sl] if key == "P" else np.expm1(pred[sl].clip(0, 4))
                values[sl] += part.astype("f8") / len(seeds)
    p, d = p.astype("f4"), d.astype("f4")
    assert 0 <= p.min() <= p.max() <= 1 and d.min() >= 0
    full, _ = top_zone(root)
    goal = size // 10
    threshold = np.partition(p, -goal)[-goal]
    high = np.flatnonzero(p >= threshold)
    ties = np.sum(p[high] == threshold)
    fraction = (goal - len(high) + ties) / ties
    weights = np.where(p[high] == threshold, fraction, 1.0)
    assert np.isclose(weights.sum(), goal, rtol=0, atol=1e-6)
    print("No-climate cutoff", threshold, "ties", ties, "fraction", fraction, flush=True)
    out.mkdir(exist_ok=True, parents=True)
    np.save(out / "depth_no_climate_high.npy", d[full])
    np.savez(out / "zone_no_climate.npz", high=high, p=p[high], d=d[high], w=weights)
    meta = dict(
        reduced,
        params=dict(reduced["params"], objective="reg:squarederror"),
        removed=sorted(DROP),
        xgb_version=reduced["version"],
        output_order="Ascending indices of Binary Extent top 10%",
    )
    (out / "depth_no_climate_fit.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--out", type=Path, default=Path("work"))
    args = parser.parse_args()
    extract(args.root, args.out)
