"""Rebuild nested 500 m event layers from native JRC depth maps, validating against 5 km cells.

All command-line paths are directories.
The inventory supplies byte hashes and native pixel counts. No point labels,
5 km cell values or exposure layers enter the 500 m depth calculation.

Each event parquet contains one row per wet 500 m cell in EPSG:3035.
gid = row*12400+column and parent = (row//10)*1240+column//10.
n counts valid 20 m centres, a is corrected wet area (m²), v is volume (m³)
after a 20 m depth cap, deep20 is the portion of v from depths >= 1 m at
the native 20 m resolution. Compute mean wet depth as v/a. No screening by
event or land suitability occurs here. Join these masks before modelling.
"""

from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
from pathlib import Path
import os
import struct
from time import monotonic

import numpy as np
import pandas as pd
from pyproj import Proj, Transformer
import rasterio

if __package__:
    from .project_paths import inventory, native_maps
else:
    from project_paths import inventory, native_maps

HOME = Path(__file__).resolve().parents[1]
VERSION = "1.0"
WIDTH, HEIGHT, CELL, LEFT, TOP = 12400, 11800, 500, 1800000, 6800000
CELL_DTYPES = dict(
    gid="int32", parent="int32", n="int32", a="float64", v="float64", deep20="float64"
)
PROJ = Transformer.from_crs(27704, 3035, always_xy=True)
ANGLE = Transformer.from_crs(27704, 4326, always_xy=True)
NATIVE = Proj("EPSG:27704")


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def checked_source(path, expected):
    if path.stat().st_size != expected.file_size_bytes or sha(path) != expected.raw_sha256:
        raise ValueError(f"Input differs from verified inventory: {path.name}")


def ranges(src, path):
    """Skip only byte-identical strips after validating that a representative decodes to zero."""
    H, W = src.height, src.width
    allrows = [(0, H)]
    if src.block_shapes != [(1, W)]:
        return allrows
    with path.open("rb") as f:
        if f.read(4) != b"II*\x00":
            return allrows
        f.seek(struct.unpack("<I", f.read(4))[0])
        cnt = struct.unpack("<H", f.read(2))[0]
        tags = {
            i: (dt, n, offset) for i, dt, n, offset in struct.iter_unpack("<HHII", f.read(12 * cnt))
        }
        if any(t not in tags or tags[t][:2] != (4, H) for t in (273, 279)):
            return allrows
        f.seek(tags[273][2])
        offsets = np.frombuffer(f.read(H * 4), dtype="<u4")
        f.seek(tags[279][2])
        sizes = np.frombuffer(f.read(H * 4), dtype="<u4")
        common = int(np.bincount(sizes).argmax())
        candidates = np.flatnonzero(sizes == common)
        row = int(candidates[0])
        if common == 0 or np.any(src.read(1, window=((row, row + 1), (0, W)))):
            return allrows
        f.seek(0)
        contents = f.read()
        signature = contents[int(offsets[row]) : int(offsets[row]) + common]
        keep = np.ones(H, dtype=bool)
        for i in candidates:
            off = int(offsets[i])
            if contents[off : off + common] == signature:
                keep[i] = False
    # Merge short gaps to keep read windows contiguous.
    active = np.flatnonzero(keep)
    if not len(active):
        return []
    parts = np.split(active, np.flatnonzero(np.diff(active) > 12) + 1)
    return [(int(p[0]), int(p[-1]) + 1) for p in parts]


def area_grid(src):
    """Ground area per 20 m pixel at 5 km nodes in the native azimuthal equidistant CRS."""
    x = src.transform.c + np.arange(0, src.width + 250, 250, dtype=float) * 20
    y = src.transform.f - np.arange(0, src.height + 250, 250, dtype=float) * 20
    lon, lat = ANGLE.transform(*np.meshgrid(x, y))
    return 400.0 / NATIVE.get_factors(lon, lat).areal_scale


def areas(nodes, r, c):
    """Bilinear interpolation of inverse areal scale at native pixel centres."""
    ir, ic = r // 250, c // 250
    fr, fc = ((r % 250) + 0.5) / 250, ((c % 250) + 0.5) / 250
    return (1 - fr) * ((1 - fc) * nodes[ir, ic] + fc * nodes[ir, ic + 1]) + fr * (
        (1 - fc) * nodes[ir + 1, ic] + fc * nodes[ir + 1, ic + 1]
    )


def batch(src, nodes, r, c, z):
    x, y = PROJ.transform(src.transform.c + c * 20.0 + 10.0, src.transform.f - r * 20.0 - 10.0)
    gc = np.floor((x - LEFT) / CELL).astype("int32")
    gr = np.floor((TOP - y) / CELL).astype("int32")
    ok = (gc >= 0) & (gc < WIDTH) & (gr >= 0) & (gr < HEIGHT)
    if not np.all(ok):
        r, c, z, gr, gc = (item[ok] for item in (r, c, z, gr, gc))
    gid, codes, n = np.unique(gr * WIDTH + gc, return_inverse=True, return_counts=True)
    a = areas(nodes, r, c)
    v = a * (np.minimum(z, 2000) / 100.0)
    return pd.DataFrame(
        dict(
            gid=gid,
            n=n,
            a=np.bincount(codes, weights=a),
            v=np.bincount(codes, weights=v),
            deep20=np.bincount(codes, weights=v * (z >= 100)),
        )
    )


def make_grid(path, rec):
    parts = []
    nvalid = 0
    with rasterio.Env(GDAL_PAM_ENABLED="NO", GDAL_CACHEMAX=4 << 20), rasterio.open(path) as src:
        if (
            src.crs.to_epsg() != 27704
            or tuple(src.transform)[:2] != (20.0, 0.0)
            or tuple(src.transform)[3:5] != (0.0, -20.0)
            or src.dtypes != ("uint16",)
            or src.nodata != 0
            or src.mask_flag_enums[0] != [rasterio.enums.MaskFlags.nodata]
            or src.width != rec.width
            or src.height != rec.height
        ):
            raise ValueError("Unexpected native JRC raster structure")
        nodes = area_grid(src)
        W = src.width
        block = max(1, 8_000_000 // W)
        bundle = []
        bundled = 0
        spans = ranges(src, path)
        for first, last in spans:
            for start in range(first, last, block):
                stop = min(start + block, last)
                raw = src.read(1, window=((start, stop), (0, W))).ravel()
                ix = np.flatnonzero((raw >= 10) & (raw <= 9998))
                nvalid += len(ix)
                if len(ix):
                    ri, ci = np.divmod(ix, W)
                    bundle.append((ri.astype("int32") + start, ci.astype("int32"), raw[ix]))
                    bundled += len(ix)
                if bundled >= 350_000:
                    parts.append(batch(src, nodes, *(np.concatenate(arr) for arr in zip(*bundle))))
                    bundle = []
                    bundled = 0
        if bundled:
            parts.append(batch(src, nodes, *(np.concatenate(arr) for arr in zip(*bundle))))
    if nvalid != rec.valid_pixel_count or not parts:
        raise ValueError(
            f"Native depth pixel count {nvalid} differs from inventory {rec.valid_pixel_count}"
        )
    df = pd.concat(parts, ignore_index=True).groupby("gid", as_index=False, sort=True).sum()
    r, c = np.divmod(df.gid.to_numpy(), WIDTH)
    df["parent"] = (r // 10) * 1240 + c // 10
    df = df[list(CELL_DTYPES)].astype(CELL_DTYPES)
    if (
        df.n.sum() != nvalid
        or (df.a <= 0).any()
        or (df.deep20 > df.v + 1e-7).any()
        or not np.isfinite(df[["a", "v", "deep20"]]).all().all()
    ):
        raise ValueError("Invalid 500 m grid or native pixels outside target domain")
    return df


def compare(df, ref, domain):
    """Compare every recorded 5 km parent. The archive omits cells outside the 5 km land mask."""
    parents = df.groupby("parent")[["n", "a", "v"]].sum()
    valid = parents[domain[parents.index.to_numpy()]]
    ref = ref.set_index("grid_index").sort_index()
    if not np.array_equal(valid.index, ref.index) or not np.array_equal(valid.n, ref.pixel_n):
        raise ValueError("5 km cell IDs or native pixel counts differ from original")
    da = valid.a.to_numpy() - ref.area_m2.to_numpy()
    dv = valid.v.to_numpy() - ref.volume_cap20_m3.to_numpy()
    ra = np.abs(da) / ref.area_m2.to_numpy()
    rv = np.abs(dv) / ref.volume_cap20_m3.to_numpy()
    if not (np.all(ra <= 2e-8) and np.all(rv <= 2e-8)):
        raise ValueError(
            f"5 km relative discrepancy in area {ra.max():.3g} or volume {rv.max():.3g}"
        )
    return dict(
        n500=len(df),
        n500_in5km_land=int(np.count_nonzero(domain[df.parent.to_numpy()])),
        n5_all=len(parents),
        n5_compared=len(ref),
        n_pixels=int(df.n.sum()),
        area_m2_all=df.a.sum(),
        vol_cap20_m3_all=df.v.sum(),
        deep20_m3_all=df.deep20.sum(),
        area_m2_compared=valid.a.sum(),
        vol_cap20_m3_compared=valid.v.sum(),
        max_area_abs_m2=np.max(abs(da), initial=0.0),
        max_vol_abs_m3=np.max(abs(dv), initial=0.0),
        max_area_rel=np.max(ra, initial=0.0),
        max_vol_rel=np.max(rv, initial=0.0),
        counts_exact=True,
        status="passed",
    )


def init_worker(project):
    global LAND
    idx = pd.read_parquet(
        project / "result/01_data_and_factors/factors_europe_5km.parquet", columns=["grid_index"]
    )
    LAND = np.zeros(1180 * 1240, dtype=bool)
    LAND[idx.grid_index.to_numpy()] = True


def process(path, out, record, reference):
    rec = pd.Series(record)
    eid = rec.event_id
    target = out / (eid + ".parquet")
    temporary = target.with_suffix(f".{os.getpid()}.tmp")
    checked_source(path, rec)
    grid = make_grid(path, rec)
    check = compare(grid, reference, LAND)
    grid.to_parquet(temporary, index=False, compression="zstd")
    temporary.replace(target)
    return dict(
        event_id=eid, version=VERSION, raw_sha256=rec.raw_sha256, grid_sha256=sha(target), **check
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--raw", type=Path, default=HOME / "raw")
    parser.add_argument("--out", type=Path, default=HOME / "grids")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--event", action="append", default=[])
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    start = monotonic()
    iv = pd.read_csv(
        inventory(args.project),
        usecols=[
            "event_id",
            "filename",
            "width",
            "height",
            "valid_pixel_count",
            "raw_sha256",
            "file_size_bytes",
        ],
    )
    verification = out / "conservation.csv"
    previous = (
        pd.read_csv(verification, dtype={"version": str}, float_precision="round_trip")
        if verification.exists()
        else pd.DataFrame()
    )
    checks = {
        r["event_id"]: r
        for r in previous.to_dict(orient="records")
        if (out / (r["event_id"] + ".parquet")).exists()
    }
    candidates = {}
    for folder in (native_maps(args.project, required=False), args.raw):
        if folder is not None and folder.is_dir():
            for path in folder.rglob("WD*.tif"):
                candidates[path.name] = path
    todo = []
    for rec in iv[iv.filename.isin(candidates)].to_dict(orient="records"):
        eid = rec["event_id"]
        if args.event and eid not in args.event:
            continue
        target = out / (eid + ".parquet")
        done = checks.get(eid, {})
        if (
            not args.force
            and done.get("status") == "passed"
            and done.get("version") == VERSION
            and done.get("raw_sha256") == rec["raw_sha256"]
            and target.exists()
            and done.get("grid_sha256") == sha(target)
        ):
            continue
        todo.append(rec)
    print(f"Indexed {len(candidates)} raster files, {len(todo)} pending. Output: {out}", flush=True)
    if args.event and set(args.event) - set(checks) - {r["event_id"] for r in todo}:
        raise FileNotFoundError("Missing requested event raster or metadata")
    if not todo:
        if not checks:
            raise FileNotFoundError("No matching event GeoTIFFs")
        return
    todo.sort(key=lambda r: r["file_size_bytes"], reverse=True)
    wet = pd.read_parquet(
        args.project / "result/01_data_and_factors/wet_events.parquet",
        columns=["event_id", "grid_index", "pixel_n", "area_m2", "volume_cap20_m3"],
    )
    selected = wet[wet.event_id.isin([r["event_id"] for r in todo])]
    rows = selected.groupby("event_id").indices
    subset = selected.drop(columns="event_id").reset_index(drop=True)
    errors = []
    with ProcessPoolExecutor(
        max_workers=args.workers, initializer=init_worker, initargs=(args.project,)
    ) as pool:
        tasks = {
            pool.submit(
                process,
                candidates[r["filename"]],
                out,
                r,
                subset.iloc[rows.get(r["event_id"], [])].copy(),
            ): r["event_id"]
            for r in todo
        }
        for i, item in enumerate(as_completed(tasks), 1):
            eid = tasks[item]
            try:
                stats = item.result()
                checks[eid] = stats
                print(
                    f"{i}/{len(todo)} {eid} 500m rows={stats['n500']}, parent cells checked={stats['n5_compared']}, max rel. error={max(stats['max_area_rel'], stats['max_vol_rel']):.2g}, elapsed={monotonic() - start:.1f}s",
                    flush=True,
                )
            except Exception as exc:
                errors.append(eid)
                print(f"ERROR {eid}: {type(exc).__name__}: {exc}", flush=True)
            if checks and (i <= 20 or i % 10 == 0 or i == len(todo)):
                temp = verification.with_suffix(f".{os.getpid()}.tmp")
                pd.DataFrame([checks[k] for k in sorted(checks)]).to_csv(temp, index=False)
                temp.replace(verification)
    if errors:
        raise RuntimeError(f"Failed {len(errors)} events, see output above")


if __name__ == "__main__":
    main()
