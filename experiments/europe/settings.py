"""Four aligned European grid supports. IDs in raster order."""

from pathlib import Path
import numpy as np
import pandas as pd
import json
import os
import time

X = Path(os.environ.get("FLOOD_NEXT", Path(__file__).resolve().parents[1]))
M = X.parent
P = Path(os.environ.get("FLOOD_PROJECT", "source_project"))
R = X / "results"
C = X / "cache"
Q = X / "qa"
T = M / "europe/tables"
I = P / "result/01_data_and_factors"
if not (T / "fields.json").is_file():
    raise FileNotFoundError("Missing staged field schema. Start with tools/run_all.py.")
for d in [R, C, Q, X / "logs", X / "models"]:
    d.mkdir(exist_ok=True, parents=True)
seeds = [17, 43, 71, 101, 137]
scales = [500, 1000, 2000, 5000]
clim = json.loads((T / "fields.json").read_text())["coarse_context"]
candidate_cols = [
    "HAND_HS10",
    "BIO01_MAT",
    "BIO04_Tseas",
    "Elev_m",
    "BIO12_MAP",
    "BIO15_Pseas",
    "SOC_0_5",
    "UPA_cell_max",
    "Rx5_pre15_cv",
    "Clay_0_5",
    "TRI_500m",
    "H05_Rx5day",
    "Curv_mean",
    "CFVO_0_5",
    "Silt_0_5",
    "TWI_proxy",
    "TPI_500m",
    "HAND_fstd3",
] + ["C3S_" + k + "_pct" for k in ["cropland", "tree", "wetland", "urban", "water"]]
assert set(candidate_cols) == set(
    json.loads((T / "fields.json").read_text())["core"] + clim + candidate_cols[-5:]
)
keep = Path(__file__).with_name("retained.json")
cols = json.loads(keep.read_text())
assert cols == [k for k in candidate_cols if k in cols] and len(cols) < len(candidate_cols)
assert set(clim).issubset(cols)

src = {
    500: T / "factors_500m.parquet",
    1000: T / "control_1km.parquet",
    2000: C / "control_2km.parquet",
    5000: T / "control_5km.parquet",
}


def remap(g, m):
    k = m // 500
    return (g // 12400 // k) * (12400 // k) + (g % 12400) // k if k != 1 else g


def load(m, what):
    return np.load(C / f"{what}_{m}.npy", mmap_mode="r")


def meta():
    return pd.read_csv(M / "results/all_europe.csv")


def stamp(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def out(m, what, data):
    f = C / f"{what}_{m}.npy"
    tmp = f.with_suffix(".tmp")
    with tmp.open("wb") as p:
        np.save(p, data)
    tmp.replace(f)
