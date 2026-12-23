"""Local paths and fixed experiment parameters."""

from pathlib import Path
import os
import sys
import json
import hashlib

from regions import BASINS, SEEDS, WEST

for v in [
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "OMP_NUM_THREADS",
]:
    os.environ[v] = "1"
ROOT = Path(__file__).resolve().parents[1]
SCALE = Path(os.environ.get("SCALE500_ROOT", ROOT.parents[1]))
DEFAULT_EXP = (
    SCALE / "experiment" if (SCALE / "experiment/code/settings.py").is_file() else SCALE / "next"
)
EXP = Path(os.environ.get("SCALE500_EXPERIMENT", DEFAULT_EXP))
sys.path.insert(0, str(EXP / "code"))
from settings import (
    C as C,
    Q as Q,
    P,
    T as T,
    load as load,
    seeds,
    cols as cols,
    clim as clim,
    remap as remap,
    stamp as stamp,
)
import numpy as np
import pyarrow as pa

pa.set_cpu_count(1)
pa.set_io_thread_count(1)
CACHE = ROOT / "cache"
MODELS = ROOT / "models"
OUT = ROOT / "results"
QA = ROOT / "qa"
LOG = ROOT / "logs"
for d in [CACHE, MODELS, OUT, QA, LOG]:
    d.mkdir(exist_ok=True, parents=True)
OLD = Path(os.environ.get("BASIN_REVISION", ROOT / "inputs/reference_5km"))
M = 500
assert SEEDS == seeds
KEYS = ["Rec", "Full_four", "Full", "Bal_four", "Bal", "Binary"]


def basin_inputs():
    """Find the individual and joint masks in the numbered European input folders."""

    def locate(pattern):
        paths = [p for p in (P / "data").glob(pattern) if p.is_file()]
        if len(paths) != 1:
            raise ValueError(f"Expected one European mask source at data/{pattern}, found {len(paths)}")
        return paths[0]

    return locate("04_*/europe/basins.csv").parent, locate("05_*/01_*/Group.npz")


def write_json(path, info):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(info, indent=2, ensure_ascii=False) + "\n", encoding="utf8")
    tmp.replace(path)


def save_npy(path, arr):
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.save(f, arr)
    tmp.replace(path)


def save_npz(path, **arr):
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez(f, **arr)
    tmp.replace(path)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()
