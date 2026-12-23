"""Rebuild the hydraulic checks and evaluate freshly screened European maps."""
from pathlib import Path
import argparse
import json
import numpy as np
import subprocess
import sys
import shutil
import os
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "replay"


def execute(name, *args):
    cmd = [sys.executable, "-B", str(HERE / name), *map(str, args)]
    print(" ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=HERE, check=True)


def frames(left, right):
    a = pd.read_csv(left)
    b = pd.read_csv(right)
    pd.testing.assert_frame_equal(
        a, b, check_exact=False, check_dtype=False, rtol=1.0e-8, atol=1.0e-8
    )
    print("Matched", right.name, len(a), flush=True)


def support():
    cache = HERE.parent / "cache"
    os.environ["HYDRO_INDEX_DIR"] = str(cache)
    if not (cache / "ids_500.npy").is_file():
        raise FileNotFoundError("Stage the European grid inputs before hydraulic evaluation.")


def terrain():
    folder = OUT / "terrain"
    folder.mkdir(exist_ok=True)
    for name in ["terrain_check.py", "partial.py"]:
        execute(name, "--cache", "inputs/terrain", "--archive", "inputs/hand", "--out", folder)
    shared = HERE / "overlap.dylib"
    if not shared.exists():
        compiler = shutil.which("clang++") or shutil.which("c++")
        if not compiler:
            raise RuntimeError("C++17 compiler required for the polygon intersection check.")
        flag = ["-dynamiclib"] if sys.platform == "darwin" else ["-shared", "-fPIC"]
        subprocess.run(
            [compiler, "-O3", "-std=c++17", *flag, str(HERE / "overlap.cpp"), "-o", str(shared)],
            check=True,
        )
    execute("check_overlap.py", "--portable")
    execute("sampling.py", "--out", folder)
    for name in (
        "drainage_agreement.csv",
        "sampling_500m.csv",
        "sampling_500m_phases.csv",
        "hand_partial_correlations.csv",
        "hand_by_regime.csv",
        "hand_by_scale.csv",
    ):
        frames(HERE / "terrain" / name, folder / name)


SPECS = [
    ("primary", "", "polygon", []),
    ("primary_core", "", "polygon", ["--local-mask", "polygon/core.npy"]),
    ("primary_eligible", "", "polygon", ["--local-mask", "polygon/eligible.npy"]),
    ("primary_clear", "", "polygon", ["--exclude-spurious"]),
    ("primary_centre", "", "native", []),
    ("reference_area", "_5min", "polygon", []),
    ("reference_core", "_5min", "polygon", ["--local-mask", "polygon/core.npy"]),
    ("reference", "_5min", "native", []),
]


def transfer(stage):
    support()
    for tag, suffix, raw, extra in SPECS:
        if stage == "primary" and tag != "primary":
            continue
        if (stage == "current" and suffix) or (stage == "coarse" and not suffix):
            continue
        os.environ["HYDRO_SCORE_SUFFIX"] = suffix
        execute("transfer.py", "--scores", HERE.parent / "results", "--raw", raw,
                "--out", OUT / tag, *extra)
        for name in ("capture.csv", "paired.csv"):
            if pd.read_csv(OUT / tag / name).empty:
                raise ValueError(f"Missing transfer result for {tag}")


def cv(threads):
    support()
    feat = HERE.parent / "cache/X_500.npy"
    retained = json.loads((HERE.parent / "code/retained.json").read_text())
    if np.load(feat, mmap_mode="r").shape[1] != len(retained):
        raise ValueError("Hydraulic fits require the same screened columns as the main models")
    out = OUT / "cv"
    execute("scenario.py", "--out", out, "--features", feat, "--threads", threads)
    pairs = pd.read_csv(out / "paired.csv")
    if (
        set(pairs.fold) != set(range(1, 6))
        or set(pairs.seed) != {17, 43, 71}
        or pairs.metric.nunique() != 26
        or len(pairs) != 5 * 3 * 26
        or pairs.duplicated(["fold", "seed", "metric"]).any()
    ):
        raise ValueError("Incomplete scenario cross-validation")


def run():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "stage",
        nargs="?",
        choices=("check", "terrain", "primary", "transfer", "current", "coarse", "fit"),
        default="check",
    )
    p.add_argument("--threads", type=int, default=3)
    a = p.parse_args()
    OUT.mkdir(exist_ok=True)
    if a.stage == "check":
        execute("verify_intervals.py", *["replay/" + s[0] for s in SPECS],
                "--out", OUT / "interval_check.csv")
    elif a.stage == "terrain":
        terrain()
    elif a.stage in ("primary", "transfer", "current", "coarse"):
        transfer(a.stage)
    else:
        cv(a.threads)


if __name__ == "__main__":
    run()
