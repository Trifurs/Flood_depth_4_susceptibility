"""Opt-in CPU benchmarking, not part of training or scoring unless explicitly called.
Compile on Apple Silicon:
mkdir -p cache/fastpred
clang++ -O3 -std=c++17 -ffp-contract=off -mcpu=native -dynamiclib code/fastpred.cpp -o cache/fastpred/libfastpred.dylib
python -B code/fastpred.py
"""

import ctypes as ct
import json
from pathlib import Path
from time import perf_counter as clock
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LIB = ROOT / "cache/fastpred/libfastpred.dylib"


def require(x, msg):
    if not x:
        raise ValueError(msg)


class FastPred:
    def __init__(self, booster, threads=4):
        self.threads = int(threads)
        require(1 <= self.threads <= 32, "out of range threads")
        self.fn = ct.CDLL(str(LIB)).fp_predict
        self.fn.argtypes = [
            ct.c_void_p,
            ct.c_int,
            ct.c_int,
            ct.c_void_p,
            ct.c_void_p,
            ct.c_void_p,
            ct.c_int,
            ct.c_float,
            ct.c_int,
            ct.c_void_p,
            ct.c_int,
        ]
        self.fn.restype = None
        model = json.loads(booster.save_raw(raw_format="json"))["learner"]
        lmp = model["learner_model_param"]
        self.cols = int(lmp["num_feature"])
        require(
            int(lmp["num_target"]) == 1 and int(lmp["num_class"]) == 0 and 1 <= self.cols <= 32,
            "single scalar target and 1-32 columns required",
        )
        require(model["gradient_booster"]["name"] == "gbtree", "gbtree only")
        obj = model["objective"]["name"]
        require(obj in ["reg:squarederror", "binary:logistic"], "unsupported objective")
        self.logistic = int(obj == "binary:logistic")
        self.base = float(lmp["base_score"].strip("[]"))
        if self.logistic:
            require(self.base == 0.5, "binary fit must have base score 0.5")
            self.base = 0.0
        trees = model["gradient_booster"]["model"]["trees"]
        nodes = np.zeros((len(trees), 32, 2), dtype="uint8")
        th = np.zeros((len(trees), 32), dtype="float32")
        leaves = np.empty((len(trees), 32), dtype="float32")
        for i, t in enumerate(trees):
            require(not any(t["split_type"]), "categorical input not supported")
            left, right, feature, cut = (
                t[name]
                for name in ["left_children", "right_children", "split_indices", "split_conditions"]
            )

            def expand(h, j, first, n):
                if left[j] < 0:
                    leaves[i, first : first + n] = cut[j]
                else:
                    require(n > 1 and feature[j] < self.cols, "too deep or invalid feature index")
                    nodes[i, h, 0] = feature[j]
                    nodes[i, h, 1] = 1
                    th[i, h] = cut[j]
                    expand(h * 2 + 1, left[j], first, n // 2)
                    expand(h * 2 + 2, right[j], first + n // 2, n // 2)

            expand(0, 0, 0, 32)
        self.cuts = np.full((self.cols, 256), np.inf, dtype="float32")
        self.lut = np.empty((self.cols, 65536), dtype="uint8")
        codes = np.arange(65536, dtype="uint32")
        lower = ((codes << 16) | ((codes >> 15) * 65535)).view(np.float32)
        for f in range(self.cols):
            mask = (nodes[:, :, 0] == f) & (nodes[:, :, 1] != 0)
            unique, ranks = np.unique(th[mask], return_inverse=True)
            require(len(unique) < 256 and np.isfinite(unique).all(), "too many numeric thresholds")
            nodes[:, :, 1][mask] = ranks + 1
            self.cuts[f, : len(unique)] = unique
            self.lut[f] = np.searchsorted(unique, lower, side="right")
        self.packed = np.concatenate(
            [
                nodes.reshape(-1, 64),
                leaves.view(np.uint8).reshape(-1, 32, 4).transpose(0, 2, 1).reshape(-1, 128),
            ],
            axis=1,
        )
        require(
            self.packed.flags.c_contiguous and self.packed.ctypes.data % 16 == 0, "invalid layout"
        )

    def predict(self, x):
        require(
            x.dtype == np.float32
            and x.flags.c_contiguous
            and x.ndim == 2
            and x.shape[1] == self.cols,
            "need dense contiguous float32 input",
        )
        n = len(x)
        require(0 < n <= (2**31 - 1) // self.cols, "batch too large")
        for start in range(0, n, 131072):
            require(np.isfinite(x[start : start + 131072]).all(), "non-finite feature")
        result = np.empty(n, np.float32)
        self.fn(
            x.ctypes.data,
            n,
            self.cols,
            self.lut.ctypes.data,
            self.cuts.ctypes.data,
            self.packed.ctypes.data,
            len(self.packed),
            self.base,
            self.logistic,
            result.ctypes.data,
            self.threads,
        )
        return result


def bench():
    import xgboost as xgb
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--models", type=Path, default=ROOT / "models/5000")
    p.add_argument("--data", type=Path, default=ROOT / "cache/X_5000.npy")
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--runs", type=int, default=1)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    x = np.load(a.data, mmap_mode="r")
    reports = []
    for head in ("P", "F", "D4", "D"):
        b = xgb.Booster(params={"nthread": a.threads})
        b.load_model(a.models / f"{head}_{a.seed}.ubj")
        b.set_param({"nthread": a.threads})
        t0 = clock()
        pred = FastPred(b, a.threads)
        packing = clock() - t0
        pred.predict(x[:1024])
        b.inplace_predict(x[:1024])
        tf = []
        tx = []
        for rep in range(a.runs):
            t0 = clock()
            est = pred.predict(x)
            tf.append(clock() - t0)
            t0 = clock()
            ref = b.inplace_predict(x)
            tx.append(clock() - t0)
        mask = est.view(np.uint32) != ref.view(np.uint32)
        if mask.any():
            print("mismatch", est[mask][:4], ref[mask][:4])
            if head == "P":
                pred.logistic = 0
                print(
                    "margins",
                    np.count_nonzero(
                        pred.predict(x) != b.inplace_predict(x, predict_type="margin")
                    ),
                )
        item = dict(
            head=head,
            n=len(x),
            different=int(mask.sum()),
            max_error=float(np.abs(est - ref).max()),
            pack_s=packing,
            fast_s=tf,
            xgb_s=tx,
            median_speedup=float(np.median(tx) / np.median(tf)),
        )
        reports.append(item)
        print(item, flush=True)
    if a.output:
        a.output.write_text(
            json.dumps(dict(threads=a.threads, version=xgb.__version__, results=reports), indent=2)
            + "\n"
        )
    require(not any(r["different"] for r in reports), "Prediction mismatch")


if __name__ == "__main__":
    bench()
