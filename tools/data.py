"""Read the numbered data archives. Stage data only, preserving source files."""

from pathlib import PurePosixPath
import csv
import shutil
import zipfile
import hashlib
import io

TYPES = {
    ".csv",
    ".json",
    ".npy",
    ".npz",
    ".parquet",
    ".tif",
    ".ubj",
    ".gpkg",
    ".geojson",
    ".gz",
    ".txt",
}
INPUTS = (
    "susceptibility_500m/rank_contributions.csv",
    "susceptibility_500m/rank_thresholds.csv",
    "susceptibility_500m/event_amounts.csv.gz",
    "susceptibility_500m/pd_strata.csv",
    "susceptibility_500m/pd_amounts.csv.gz",
    "matched/thresholds.csv",
    "matched/contributions.csv.gz",
    "matched/local_amounts.csv.gz",
    "basin_severity/area_volume.csv",
    "basin_severity/basin_contrasts.csv",
)
ARCHIVES = {
    "samples": ("01_*.zip", "next/cache/test_500.parquet"),
    "features": ("02_*.zip", "next/cache/X_500.npy"),
    "climate": ("03_*.zip", "next/cache/climate5min_500.npy"),
    "models": ("05_*.zip", "next/models/500/P_17.ubj"),
    "hydraulic": ("07_*/04_*.zip", "next/hydraulic/polygon/rp100_500m.parquet"),
    "basins": ("08_*/01_*.zip", "next/basins/inputs/manifest.json"),
}


def unique(root, pattern):
    options = [p for p in root.glob(pattern) if not p.name.startswith(".")]
    if len(options) != 1:
        raise ValueError(f"Expected one {pattern} in {root}, found {len(options)}")
    return options[0]


def archive_root(path):
    """Accept an archive directory or its parent with a numbered distribution folder."""
    if any(f.is_file() for f in path.glob("01_*.zip")):
        return path
    parent = path.parent if not path.exists() and path.name == "05_experiments" else path
    candidates = {
        f.parent for f in parent.glob("05_*/01_*.zip")
        if f.is_file() and not f.name.startswith(".")
    }
    if len(candidates) > 1:
        raise ValueError(f"Multiple archive directories under {parent}. Set --data-base explicitly.")
    return next(iter(candidates), path)


def relative(name):
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts or "\\" in name or ":" in name:
        raise ValueError(f"Unsafe input path {name}")
    if path.suffix.lower() not in TYPES:
        raise ValueError(f"Unexpected data type in {name}")
    return path


def replay_target(key):
    # Keep the reference basin means separate from the newly computed estimates.
    root = "inputs" if key.startswith("basin_severity/") else "reanalysis"
    return relative(f"{root}/{key}")


def terrain_alias(archive, item):
    """Use measurement fields to identify drainage and hydraulic sampling inputs."""
    with archive.open(item) as stream, io.TextIOWrapper(stream, encoding="utf-8-sig") as text:
        reader = csv.DictReader(text)
        fields = set(reader.fieldnames or ())
        if {"row_phase", "col_phase", "tile", "rho_wet_depth"} <= fields:
            phases = {(row["row_phase"], row["col_phase"]) for row in reader}
            if phases == {("0", "0")}:
                return "sampling_500m.csv"
            if len(phases) == 9:
                return "sampling_500m_phases.csv"
            raise ValueError("Expected one or nine sampling phases")
        for field, alias in (
            ("rho_d8_vs_euclid", "drainage_tiles.csv"),
            ("n_wet_s1", "sampling_60px.csv"),
            ("median_rho", "drainage_agreement.csv"),
            ("rho_hand_all", "hand_by_regime.csv"),
            ("partial_whole", "hand_partial_correlations.csv"),
        ):
            if field in fields and "selection" not in fields:
                return alias
        if {"pooled_rho", "mean_rho", "hand"} <= fields and "selection" not in fields:
            return "hand_by_scale.csv"
    return None


def physical_input(archive, item, name):
    """Map hydraulic input archives to stable, measurement-based paths."""
    path = relative(name)
    base = PurePosixPath("next/hydraulic")
    if not path.is_relative_to(base):
        return path
    if path.name == "rp100_nonpermanent_500m.tif" or path.name.endswith("_RP100_nonPW_500m.tif"):
        return base / "inputs/rp100_nonpermanent_500m.tif"
    if path.parent == base / "terrain" and path.suffix == ".csv":
        alias = terrain_alias(archive, item)
        return base / "terrain" / alias if alias else None
    if path.is_relative_to(base / "inputs") and path.parent.name in {"pw", "rp100"}:
        return base / "inputs/sampling" / path.parent.name / path.name
    if path.is_relative_to(base / "inputs/old") or path.is_relative_to(base / "inputs/new"):
        return None
    if path.relative_to(base).parts[0] in {"native", "polygon", "inputs", "flags"}:
        return path
    return None


def catalogue(base, replay_data, groups, models=False):
    """Return (container, source path, run-relative target, bytes, modification time)."""
    result = []
    needs = set()
    if "labels" in groups:
        needs.add("samples")
    if groups.intersection({"main", "basins", "hydraulic-fit"}):
        needs.update(("samples", "features"))
    if "main" in groups:
        needs.add("climate")
        if models:
            needs.add("models")
    if "basins" in groups:
        needs.add("basins")
    if "hydraulic" in groups or "terrain" in groups or "hydraulic-fit" in groups:
        needs.add("hydraulic")
    if needs:
        base = archive_root(base)
    for key in sorted(needs):
        pattern, required = ARCHIVES[key]
        file = unique(base, pattern)
        ts = file.stat().st_mtime_ns
        with zipfile.ZipFile(file) as z:
            if required not in z.namelist():
                raise ValueError(f"Missing {required} in {file}")
            for item in z.infolist():
                name = item.filename
                if item.is_dir() or PurePosixPath(name).suffix.lower() not in TYPES:
                    continue
                if (
                    key == "samples"
                    and name.startswith("grids/")
                    and not groups.intersection({"labels", "basins"})
                ):
                    continue
                if key == "basins" and not name.startswith(
                    ("next/basins/inputs/", "next/basins/cache/")
                ):
                    continue
                if key == "models" and not name.startswith("next/models/"):
                    continue
                if name.startswith(("experiment/results/climate/", "experiment/qa/design_")):
                    continue
                if key == "hydraulic" and not name.startswith("next/hydraulic/"):
                    continue
                target = physical_input(z, item, name)
                if target is not None:
                    result.append((file, name, target, item.file_size, ts))
    if "full" in groups and not any(
        str(r[2]) == "next/hydraulic/inputs/rp100_nonpermanent_500m.tif" for r in result
    ):
        raise ValueError("A 500 m RP100 depth raster excluding permanent water is required")
    if "replay" in groups:
        if replay_data.is_file():
            ts = replay_data.stat().st_mtime_ns
            with zipfile.ZipFile(replay_data) as z:
                names = set(z.namelist())
                first = INPUTS[0]
                roots = {k[:-len(first)] for k in names if k == first or
                         (k.endswith("/" + first) and k.count("/") == first.count("/") + 1)}
                if len(roots) != 1:
                    raise ValueError("Missing input or ambiguous dataset root")
                prefix = roots.pop()
                for key in INPUTS:
                    name = prefix + key
                    if name not in names:
                        raise ValueError(f"Expected {key} in {replay_data}")
                    result.append(
                        (
                            replay_data,
                            name,
                            replay_target(key),
                            z.getinfo(name).file_size,
                            ts,
                        )
                    )
        else:
            top = replay_data
            if not (top / INPUTS[0]).is_file():
                matches = [p for p in top.iterdir() if p.is_dir() and (p / INPUTS[0]).is_file()]
                if len(matches) != 1:
                    raise FileNotFoundError("Expected one numerical input directory")
                top = matches[0]
            for key in INPUTS:
                file = top / key
                result.append(
                    (
                        file,
                        None,
                        replay_target(key),
                        file.stat().st_size,
                        file.stat().st_mtime_ns,
                    )
                )
    files = {}
    for row in result:
        old = files.setdefault(row[2], row)
        if old[3] != row[3]:
            raise ValueError(f"Input collision: {row[2]}")
    return list(files.values())


def fingerprint(records):
    return hashlib.sha256(repr(records).encode()).hexdigest()


def stage(records, run):
    """Materialize into a new isolated run. ZIP files cannot install executable code."""
    from contextlib import ExitStack

    with ExitStack() as stack:
        archives = {}
        for file, name, dest, size, _ in records:
            out = run / dest
            out.parent.mkdir(parents=True, exist_ok=True)
            if out.exists():
                raise FileExistsError(out)
            if name is not None:
                if file not in archives:
                    archives[file] = stack.enter_context(zipfile.ZipFile(file))
                source = archives[file].open(name)
            else:
                source = file.open("rb")
            with source, out.open("xb") as target:
                shutil.copyfileobj(source, target, 2**20)
            if out.stat().st_size != size:
                raise OSError(f"Truncated input: {dest}")


def validate_split(run):
    """Read calendar fields and ensure events were not split across 1 January 2023."""
    seen = set()
    for code, n, years in [("dev", 2274, range(2015, 2023)), ("test", 550, range(2023, 2025))]:
        with (run / "next/qa" / f"{code}_ids.csv").open(encoding="utf8") as stream:
            rows = list(csv.DictReader(stream))
        if len(rows) != n:
            raise ValueError(f"{code} has {len(rows)} events, expected {n}")
        for i, row in enumerate(rows):
            key = row["event_id"]
            _, start, end, _ = key.split("_")
            if (
                key in seen
                or row["outer_split"] != code
                or int(row["e"]) != i
                or int(row["year"]) not in years
                or end < start
                or (code == "dev" and end >= "20230101")
                or (code == "test" and start < "20230101")
            ):
                raise ValueError(f"Unexpected split for {key}")
            seen.add(key)
    print("Validated 2,274 training and 550 held-out events.", flush=True)
