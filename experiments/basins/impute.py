"""Recover missing predictors from raw tables. Estimate each imputation constant on the fold's training grid."""

from shared import (
    BASINS,
    C,
    CACHE,
    Q,
    QA,
    ROOT,
    SCALE,
    T,
    clim,
    cols,
    load,
    save_npz,
    sha,
    stamp,
    write_json,
)
from pathlib import Path
import json
import numpy as np
import os
import pandas as pd
import pyarrow.parquet as pq
import argparse
from concurrent.futures import ThreadPoolExecutor

BIO = ["BIO01_MAT", "BIO04_Tseas", "BIO12_MAP", "BIO15_Pseas"]


def raw_missing():
    target = CACHE / "missing_original.npz"
    if target.exists():
        with np.load(target) as masks:
            return {k: masks[k] for k in cols}
    ids = load(500, "ids")
    x = load(500, "X")
    table = pq.ParquetFile(T / "factors_500m.parquet")
    design = json.loads((Q / "design_500.json").read_text())
    rem = pd.read_parquet(T / "climate_parent5km.parquet")
    a = np.full((1180 * 1240, len(clim)), np.nan, dtype="f4")
    a[rem.parent] = rem[clim].to_numpy()
    missing = {k: [] for k in cols}
    i = 0
    for bat in table.iter_batches(
        batch_size=500000,
        columns=["gid", "parent"] + [k for k in cols if k not in clim],
        use_threads=False,
    ):
        b = bat.to_pandas(use_threads=False)
        j = i + len(b)
        assert np.array_equal(b.gid, ids[i:j])
        b[clim] = a[b.parent.to_numpy()]
        v = b[cols].to_numpy("f4")
        for k, col in enumerate(cols):
            idx = np.flatnonzero(~np.isfinite(v[:, k]))
            missing[col].append((i + idx).astype("i4"))
            v[idx, k] = design["medians"][col]
        assert np.array_equal(v, x[i:j])
        i = j
    assert i == len(x)
    result = {col: np.concatenate(ix) for col, ix in missing.items()}
    assert {k: len(v) for k, v in result.items()} == design["n_missing"]
    save_npz(target, **result)
    stamp("original predictor masks verified")
    return result


def new_masks(file, x):
    data = np.load(file, mmap_mode="r")
    assert data.shape == (len(x), 4)
    out = {}
    for i, k in enumerate(BIO):
        a = data[:, i]
        if data.dtype == bool or data.dtype == "uint8":
            assert a.min() >= 0 and a.max() <= 1
            bad = a.astype(bool)
        else:
            bad = ~np.isfinite(a)
            np.testing.assert_array_equal(a[~bad].astype("f4"), x[:, cols.index(k)][~bad])
        out[k] = np.flatnonzero(bad).astype("i4")
    return out


def run(tag, x_file, bio, basins, threads):
    directory = CACHE / tag
    directory.mkdir(exist_ok=True)
    report = QA / tag
    report.mkdir(exist_ok=True)
    miss = raw_missing()
    x = np.load(x_file, mmap_mode="r")
    assert x.shape == (42063900, len(cols)) and x.dtype == "f4"
    if bio is not None:
        miss.update(new_masks(bio, x))
    if x_file.resolve() != (C / "X_500.npy").resolve():
        assert bio is not None
        if os.environ.get("BASIN_PACKAGED_INPUTS") == "1":
            # The full original 5 km-climate matrix was compared before archiving.
            # Restrict this route to the exact vetted files used in that comparison.
            files = json.loads((ROOT / "inputs/manifest.json").read_text())["files"]
            for p in [x_file, bio, CACHE / "missing_original.npz"]:
                assert sha(p) == files[str(p.absolute().relative_to(SCALE))]["sha256"]
        else:
            orig = load(500, "X")
            for j in range(0, len(x), 400000):
                sl = slice(j, j + 400000)
                for i, k in enumerate(cols):
                    if k not in BIO:
                        assert np.array_equal(orig[sl, i], x[sl, i])
    for j in range(0, len(x), 400000):
        z = x[j : j + 400000]
        if not np.isfinite(z).all():
            bad = np.where(~np.isfinite(z))
            for i, k in enumerate(cols):
                assert np.isin(j + bad[0][bad[1] == i], miss[k]).all()
    meta = dict(
        tag=tag,
        columns=cols,
        x=str(x_file.resolve()),
        x_sha256=sha(x_file),
        bio_mask=str(bio.resolve()) if bio else None,
        bio_columns=BIO,
        bio_mask_sha256=sha(bio) if bio else None,
        n_missing={k: len(v) for k, v in miss.items()},
    )
    if bio is not None:
        design = x_file.parent.parent / "qa/design_500.json"
        if design.exists():
            extra = json.loads(design.read_text())
            assert extra["columns"] == cols and extra["n_missing"] == meta["n_missing"]
            if "source_bio" in extra:
                meta["source_bio"] = extra["source_bio"]
    if (report / "inputs.json").exists():
        previous = json.loads((report / "inputs.json").read_text())
        for loc in ["x", "bio_mask"]:
            previous[loc] = meta[loc]
        assert previous == meta, "Predictors changed. Use another tag."
    write_json(report / "inputs.json", meta)
    save_npz(directory / "missing.npz", **miss)
    parent = np.load(CACHE / "parent.npy", mmap_mode="r")
    train = {b: np.load(CACHE / (b + "_split.npz"))["train"][parent] for b in basins}
    med = {b: {} for b in basins}
    counts = {b: {} for b in basins}
    for i, col in enumerate(cols):
        if len(miss[col]) == 0:
            continue
        v = x[:, i].copy()
        v[miss[col]] = np.nan
        valid = np.isfinite(v)
        assert valid.sum() == len(v) - len(miss[col])

        def one(b):
            vals = v[valid & train[b]]
            assert len(vals) > 0
            return float(np.median(vals, overwrite_input=True)), len(vals)

        with ThreadPoolExecutor(min(threads, len(basins))) as workers:
            for b, (value, count) in zip(basins, workers.map(one, basins)):
                assert np.isfinite(value)
                med[b][col] = value
                counts[b][col] = count
        stamp("training-only medians", col, len(basins))
    for b in basins:
        write_json(
            report / (b + "_imputation.json"),
            dict(
                basin=b,
                valid_training_values=counts[b],
                medians=med[b],
                n_train=int(train[b].sum()),
                x_sha256=meta["x_sha256"],
                training_split_sha256=sha(CACHE / (b + "_split.npz")),
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tag", default="original")
    p.add_argument("--x", type=Path, default=C / "X_500.npy")
    p.add_argument("--bio-mask", type=Path)
    p.add_argument("--basins", nargs="+", choices=BASINS, default=BASINS)
    p.add_argument("--threads", type=int, choices=range(1, 9), default=4)
    args = p.parse_args()
    run(args.tag, args.x, args.bio_mask, args.basins, args.threads)
