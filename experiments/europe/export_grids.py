"""Export and verify seven-band, tiled GeoTIFFs of the European priorities.

Call python -B export_grids.py [500 1000 2000 5000]. Uses settings.load for the
canonical row-major IDs and represented area in 500 m units. Inputs are
results/scores_{m}.parquet. Each output is verified before replacing the
previous raster. Score and selection columns are never estimated, interpolated
or recomputed by this utility.

All arrays are streamed in strips or Parquet batches. Both the source
row order and the complete raster readback are checked against the cache.
"""

from pathlib import Path
import argparse
import csv
import os
import time

for env in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[env] = "1"

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import rasterio as rio
from rasterio.transform import from_origin
from rasterio.windows import Window
from settings import load, scales, Q, R

SCORES = ("Rec", "Full_four", "Full")
SEL = tuple("sel_" + field for field in SCORES)
FRACTION = "eligible_fraction"
BANDS = SCORES + SEL + (FRACTION,)
INPUT = ("gid", "n500") + SCORES + SEL
LABELS = (
    "Occurrence and frequency",
    "Occurrence, frequency and four depth classes",
    "Occurrence, frequency and continuous depth",
)
UNITS = ("score",) * 3 + ("fraction",) * 4
X0, Y0 = 1_800_000, 6_800_000
EXTENT = (1_800_000, 900_000, 8_000_000, 6_800_000)
W_UNITS, H_UNITS = 12400, 11800
DOMAIN_UNITS = 42_063_900
NODATA = -9999.0
BLOCK = 256
BUDGET = 0.10


def require(test, reason):
    if not test:
        raise ValueError(reason)


class Rows:
    """Read at most one extra Arrow batch ahead of each complete raster strip."""

    def __init__(self, path, ids, ns):
        self.p = pq.ParquetFile(path, pre_buffer=False)
        require(self.p.metadata.num_rows == len(ids) == len(ns), f"Row count differs for {path}")
        require(set(INPUT) <= set(self.p.schema_arrow.names), f"Columns missing in {path}")
        self.ids, self.ns = ids, ns
        self.stream = self.p.iter_batches(batch_size=131072, columns=list(INPUT), use_threads=False)
        self.pos = self.limit = self.offset = 0

    def take(self, count):
        vals = np.empty((6, count), dtype="f4")
        i = 0
        while i < count:
            if self.pos == self.limit:
                t = next(self.stream)
                self.cols = {
                    name: t.column(j).to_numpy(zero_copy_only=False)
                    for j, name in enumerate(t.schema.names)
                }
                self.pos, self.limit = 0, len(t)
            n = min(count - i, self.limit - self.pos)
            seg = slice(self.pos, self.pos + n)
            actual = slice(self.offset, self.offset + n)
            for k, reference in [("gid", self.ids), ("n500", self.ns)]:
                require(
                    np.array_equal(self.cols[k][seg], reference[actual]),
                    f"{k} differs from cache near row {self.offset}",
                )
            for j, k in enumerate(SCORES + SEL):
                v = self.cols[k][seg]
                require(np.isfinite(v).all(), f"{k} contains missing or non-finite scores")
                if j >= 3:
                    require(v.min() >= 0 and v.max() <= 1, f"Invalid {k} values")
                vals[j, i : i + n] = v
            self.offset += n
            self.pos += n
            i += n
        require(
            np.isfinite(vals).all() and not np.any(vals == NODATA),
            "Float32 conversion overflow or collision with the NoData sentinel",
        )
        return vals

    def finish(self):
        require(
            self.pos == self.limit
            and self.offset == len(self.ids)
            and next(self.stream, None) is None,
            "Parquet rows did not exactly match the target",
        )
        self.p.close()


def layout(m, compression):
    require(m in scales, f"Unsupported scale {m}")
    opts = dict(
        driver="GTiff",
        width=6_200_000 // m,
        height=5_900_000 // m,
        transform=from_origin(X0, Y0, m, m),
        crs="EPSG:3035",
        dtype="float32",
        count=len(BANDS),
        nodata=NODATA,
        tiled=True,
        blockxsize=BLOCK,
        blockysize=BLOCK,
        interleave="band",
        predictor=3,
        num_threads="2",
        compress=compression,
        bigtiff="IF_SAFER",
    )
    if compression == "ZSTD":
        opts["zstd_level"] = 3
    elif compression == "DEFLATE":
        opts["zlevel"] = 4
    else:
        raise ValueError(compression)
    return opts


def tags(ds, m, source):
    ds.update_tags(
        AREA_OR_POINT="Area",
        GRID="ETRS89 / LAEA Europe, EPSG:3035",
        CELL_WIDTH_M=str(m),
        SOURCE=source.name,
        ID_CONVENTION="gid = row * raster_width + column, zero based, north to south",
        DOMAIN="Original European 5 km eligibility mask intersected with output cells",
        ELIGIBLE_UNITS_500M=str(DOMAIN_UNITS),
        ELIGIBLE_AREA_KM2="10515975",
        BUDGET_PCT="10",
        TARGET_AREA_KM2="1051597.5",
        SCORES="Relative priority scores. Larger values indicate higher priority.",
        SELECTION="0 excluded, 1 included. A fractional weight apportions ties at the cutoff.",
        AREA_RULE="Selected km2 = band 4, 5 or 6 * band 7 * cell area in km2",
        NODATA_RULE="Outside the eligible area all bands equal -9999. Zero is valid.",
    )
    for i, (band, unit) in enumerate(zip(BANDS, UNITS), 1):
        ds.set_band_description(i, band)
        ds.set_band_unit(i, unit)
        if i <= 3:
            ds.update_tags(
                i, DEFINITION=LABELS[i - 1], ROLE="ranking", PAIRED_SELECTION_BAND=str(i + 3)
            )
        elif i <= 6:
            ds.update_tags(
                i,
                DEFINITION="10% eligible-area selection weight for " + SCORES[i - 4],
                ROLE="allocation",
                PAIRED_SCORE_BAND=str(i - 3),
                VALID_RANGE="0 to 1",
            )
        else:
            ds.update_tags(
                i,
                DEFINITION=f"n500 / {(m // 500) ** 2}",
                ROLE="eligible area fraction",
                VALID_RANGE="greater than 0 to 1",
                N500_UNIT_KM2="0.25",
            )


def strips(m, ids, ns, source):
    w, h, cap = 6_200_000 // m, 5_900_000 // m, (m // 500) ** 2
    rows = Rows(source, ids, ns)
    start, previous = 0, -1
    for y in range(0, h, BLOCK):
        dy = min(BLOCK, h - y)
        end = int(np.searchsorted(ids, (y + dy) * w, side="left"))
        g = ids[start:end]
        n = ns[start:end]
        if len(g):
            require(
                g[0] > previous
                and g[0] >= y * w
                and g[-1] < (y + dy) * w
                and (g[1:] > g[:-1]).all(),
                "The cache must contain each eligible gid once in ascending raster order",
            )
            require(
                n.min() >= 1 and n.max() <= cap and (n % 1 == 0).all(), "Bad eligible area counts"
            )
            require(
                (n % 4 == 0).all() if m == 2000 else (n == cap).all(),
                "The support does not match the eligible 5 km footprint",
            )
            previous = int(g[-1])
        vals = rows.take(end - start)
        idx = g - y * w
        frac = n.astype("f4") / np.float32(cap)
        yield Window(0, y, w, dy), idx, vals, frac, n
        start = end
    rows.finish()


def fill(path, m, ids, ns, src, compression):
    opts = layout(m, compression)
    with rio.open(path, "w", **opts) as ds:
        tags(ds, m, src)
        buf = np.empty((7, BLOCK, ds.width), dtype="float32")
        for win, idx, values, frac, n in strips(m, ids, ns, src):
            slab = buf[:, : win.height]
            slab.fill(NODATA)
            # Flatten separately per band to preserve write-through on the short final strip.
            for b in range(6):
                slab[b].ravel()[idx] = values[b]
            slab[6].ravel()[idx] = frac
            ds.write(slab, window=win)


def verify(path, m, ids, ns, src, compression):
    opts = layout(m, compression)
    low = np.full(7, np.inf)
    high = np.full(7, -np.inf)
    selected = np.zeros(3)
    partial = np.zeros(3, "i8")
    min_positive = np.full(3, np.inf)
    max_excluded = np.full(3, -np.inf)
    counts = units = partial_area = 0
    check_area = 0.0
    with rio.open(path) as ds:
        require(
            ds.crs.to_epsg() == 3035
            and ds.transform == opts["transform"]
            and tuple(ds.bounds) == EXTENT
            and ds.shape == (opts["height"], opts["width"]),
            "Georeferencing mismatch",
        )
        require(
            ds.count == 7
            and ds.descriptions == BANDS
            and ds.units == UNITS
            and ds.dtypes == ("float32",) * 7
            and ds.nodatavals == (NODATA,) * 7
            and ds.block_shapes == [(BLOCK, BLOCK)] * 7
            and ds.tags(ns="IMAGE_STRUCTURE")["COMPRESSION"] == compression,
            "Band or storage metadata mismatch",
        )
        require(ds.tags()["SOURCE"] == src.name and ds.tags()["BUDGET_PCT"] == "10", "Tags missing")
        for win, idx, values, frac, n in strips(m, ids, ns, src):
            cube = ds.read(window=win)
            counts += len(idx)
            units += int(n.sum(dtype="i8"))
            partial_area += int((frac < 1).sum())
            for i, key in enumerate(BANDS):
                layer = cube[i].ravel()
                # Equality at every eligible ID plus exact count of non-NoData
                # cells proves all remaining grid positions are NoData.
                require(
                    np.count_nonzero(layer != NODATA) == len(idx),
                    f"Wrong footprint for band {key} in row strip {win.row_off}",
                )
                if not len(idx):
                    continue
                a = layer[idx]
                ref = values[i] if i < 6 else frac
                require(
                    np.array_equal(a, ref), f"Output mismatch for {key} in row strip {win.row_off}"
                )
                low[i] = min(low[i], float(a.min()))
                high[i] = max(high[i], float(a.max()))
            if len(idx):
                area = cube[6].ravel()[idx].astype("f8") * (m / 1000.0) ** 2
                np.testing.assert_array_equal(area, n.astype("f8") * 0.25)
                check_area += area.sum()
                for b in range(3):
                    sel = cube[b + 3].ravel()[idx]
                    selected[b] += np.sum(sel * area, dtype="f8")
                    partial[b] += np.count_nonzero((sel > 0) & (sel < 1))
                    min_positive[b] = min(
                        min_positive[b], np.min(values[b], where=sel > 0, initial=np.inf)
                    )
                    max_excluded[b] = max(
                        max_excluded[b], np.max(values[b], where=sel < 1, initial=-np.inf)
                    )
    require(
        counts == len(ids) and units == DOMAIN_UNITS and check_area == DOMAIN_UNITS * 0.25,
        "The European grid area was not preserved",
    )
    target = check_area * BUDGET
    atol = target * np.finfo(np.float32).eps
    # One Float32 relative epsilon covers even an extreme tied-score plateau.
    # The actual measured residual is reported for each selection band.
    require(
        (abs(selected - target) <= atol).all(),
        f"Weighted area budget mismatch: {selected} vs {target}",
    )
    result = []
    for i, key in enumerate(BANDS):
        j = i - 3
        weight = 0 <= j < 3
        result.append(
            dict(
                scale_m=m,
                band=i + 1,
                field=key,
                unit=UNITS[i],
                eligible_cells=counts,
                outside_cells=ds.width * ds.height - counts,
                partial_area_cells=partial_area,
                eligible_units_500m=units,
                eligible_km2=check_area,
                minimum=float(low[i]),
                maximum=float(high[i]),
                target_km2=target if weight else None,
                selected_km2=float(selected[j]) if weight else None,
                residual_km2=float(selected[j] - target) if weight else None,
                fractional_weight_cells=int(partial[j]) if weight else None,
                min_score_positive_weight=float(min_positive[j]) if weight else None,
                max_score_below_unit_weight=float(max_excluded[j]) if weight else None,
                ranking_consistent=bool(min_positive[j] >= max_excluded[j]) if weight else None,
                same_order_as_cache=True,
                exact_float32_readback=True,
                outside_is_nodata=True,
                codec=compression,
            )
        )
    return result


def save_rows(path, rows):
    tmp = path.with_suffix(".csv.part")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def build(m, scores_dir=R, out_dir=R / "maps", qa_dir=Q, compression="ZSTD"):
    src = scores_dir / f"scores_{m}.parquet"
    if not src.is_file():
        raise FileNotFoundError(src)
    ids = load(m, "ids")
    ns = load(m, "ns")
    require(
        ids.ndim == ns.ndim == 1 and ids.dtype.kind in "iu" and ns.dtype.kind in "iu",
        "Invalid cache type",
    )
    require(
        len(ids) == len(ns) and ns.sum(dtype="i8") == DOMAIN_UNITS,
        "The eligibility cache is incomplete",
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    qa_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"scores_{m}.tif"
    tmp = path.with_suffix(".part.tif")
    start = time.monotonic()
    with rio.Env(GDAL_CACHEMAX=96 * 1024 * 1024, GDAL_PAM_ENABLED="NO"):
        fill(tmp, m, ids, ns, src, compression)
        print(f"{m} m written in {time.monotonic() - start:.1f} s, checking every band", flush=True)
        rows = verify(tmp, m, ids, ns, src, compression)
    tmp.replace(path)
    for rec in rows:
        rec.update(file=path.name, file_bytes=path.stat().st_size)
    save_rows(qa_dir / f"maps_{m}.csv", rows)
    print(
        f"{m} m verified: {len(ids):,} cells, {path.stat().st_size / 2**20:.1f} MiB, "
        f"{time.monotonic() - start:.1f} s",
        flush=True,
    )
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("levels", nargs="*", type=int, default=scales)
    p.add_argument("--scores-dir", type=Path, default=R)
    p.add_argument("--out", type=Path, default=R / "maps")
    p.add_argument("--qa", type=Path, default=Q)
    p.add_argument("--compression", choices=["ZSTD", "DEFLATE"], default="ZSTD")
    a = p.parse_args()
    require(
        set(a.levels) <= set(scales) and len(a.levels) == len(set(a.levels)),
        f"Expected unique scales from {scales}",
    )
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    for m in a.levels:
        build(m, a.scores_dir, a.out, a.qa, a.compression)
        combined = []
        for s in scales:
            file = a.qa / f"maps_{s}.csv"
            tif = a.out / f"scores_{s}.tif"
            if file.is_file() and tif.is_file():
                with file.open("r", encoding="utf-8") as f:
                    records = list(csv.DictReader(f))
                if len(records) == 7 and all(
                    int(r["file_bytes"]) == tif.stat().st_size for r in records
                ):
                    combined.extend(records)
        save_rows(a.qa / "maps.csv", combined)


if __name__ == "__main__":
    main()
