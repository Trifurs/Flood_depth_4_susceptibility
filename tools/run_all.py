"""Run the European flood susceptibility experiments in an isolated output tree."""

from pathlib import Path
import argparse
import json
import os
import shlex
import subprocess
import sys
import shutil
import importlib.util
from data import catalogue, fingerprint, stage, validate_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/preprocessing"))
from project_paths import inventory, native_maps

DEFAULT = ROOT / "local/settings.json"
CONFIG = {
    "data_base": "data/05_experiments",
    "output": "runs/experiment",
    "replay_data": "data/derived_data.zip",
    "project": "data/source_project",
    "threads": 4,
}
DEST = {
    "europe": "next/code",
    "hydraulic": "next/hydraulic",
    "analysis": "analysis",
    "preprocessing": "preprocessing",
    "basins": "next/basins/code",
}
CHOICES = (
    "labels",
    "main",
    "full",
    "basins",
    "hydraulic",
    "hydraulic-fit",
    "terrain",
    "replay",
)


def parse():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    p.add_argument("--config", type=Path, help="JSON overrides, paths relative to repository root")
    p.add_argument(
        "--raw-depth",
        action="store_true",
        help="Rebuild gridded events from native maps before labels",
    )
    p.add_argument(
        "--geotiff",
        action="store_true",
        help="Export and verify georeferenced numerical score grids",
    )
    p.add_argument(
        "--worldclim",
        type=Path,
        help="Reaggregate the four 30 arcsecond normals from this directory",
    )
    p.add_argument(
        "--ghsl", type=Path, help="Reaggregate population and built surface from this directory"
    )
    p.add_argument("--groups", nargs="+", choices=CHOICES, default=["full"])
    for key, description in [
        ("data_base", "Directory of numbered European input archives"),
        ("output", "New run directory"),
        ("project", "Original project for label reconstruction"),
        ("replay_data", "ZIP or folder used for replay"),
    ]:
        p.add_argument("--" + key.replace("_", "-"), type=Path, help=description)
    p.add_argument(
        "--threads",
        type=int,
        choices=range(1, 9),
        help="XGBoost threads for the main and basin fits",
    )
    p.add_argument(
        "--use-models", action="store_true", help=argparse.SUPPRESS
    )
    p.add_argument(
        "--resume",
        action="store_true",
        help="Reuse completed steps after checking the run signature",
    )
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--dry-run", action="store_true", help="Display the plan without accessing data"
    )
    mode.add_argument(
        "--preflight-only",
        action="store_true",
        help="Validate environment and input catalogue without running",
    )
    mode.add_argument(
        "--prepare-only", action="store_true", help="Stage inputs and numerical source files only"
    )
    a = p.parse_args()
    cfg = a.config or DEFAULT
    local = json.loads(cfg.read_text()) if a.config or cfg.is_file() else {}
    if not isinstance(local, dict) or set(local) - set(CONFIG):
        p.error("Unexpected configuration fields")
    for key, default in CONFIG.items():
        v = getattr(a, key)
        if v is None:
            value = os.getenv("FLOOD_" + key.upper(), local.get(key, default))
            v = int(value) if key == "threads" else ROOT / Path(value).expanduser()
        setattr(a, key, v if key == "threads" else v.expanduser().resolve())
    if not 1 <= a.threads <= 8:
        p.error("threads must be between 1 and 8")
    a.groups = set(a.groups)
    if a.groups.intersection({"full", "hydraulic"}):
        a.groups.add("main")
    if a.raw_depth:
        a.groups.add("labels")
    if a.geotiff and "main" not in a.groups:
        p.error("--geotiff requires main or full")
    if a.worldclim and "main" not in a.groups:
        p.error("--worldclim requires main or full")
    if a.ghsl and "full" not in a.groups:
        p.error("--ghsl requires full")
    if a.use_models:
        p.error("Archived boosters predate screening. Refit all models without --use-models.")
    if "replay" in a.groups and len(a.groups) > 1:
        p.error("Run compact replay separately from refits")
    if {ROOT, a.data_base, a.project, a.replay_data}.intersection(
        [a.output]
    ) or a.output in ROOT.parents:
        p.error("Use a dedicated output directory")
    return a


def commands(a):
    g = a.groups

    def job(stage, folder, script, *args):
        return (stage, folder, [script + ".py", *map(str, args)])

    def eu(stage, script, *args):
        return job(stage, "next", "code/" + script, *args)

    def basin(script, *args):
        return job("basins", "next/basins", "code/" + script, *args)

    def calc(script, *args):
        return job("analysis", ".", "analysis/" + script, *args)

    if a.raw_depth:
        yield job(
            "labels",
            ".",
            "preprocessing/aggregate_depth",
            "--project",
            a.project,
            "--out",
            "grids",
            "--workers",
            min(a.threads, 3),
        )
    if "labels" in g:
        for role in ("dev", "test"):
            yield eu("labels", "targets", role)
        yield eu("labels", "two", "--labels")
        yield eu("labels", "labels_extra")
    if a.worldclim:
        yield eu("climate", "biology_grid")
    if g.intersection({"main", "basins", "hydraulic-fit"}):
        yield eu("screening", "screen_predictors", "--cache", "cache", "--out", "results/screening")
        yield eu("screening", "screen_design")
    if "main" in g:
        yield eu("main", "portable")
        if a.ghsl:
            yield eu("exposure", "ghsl_grid")
        yield eu("main", "launch", "portable")
        yield eu("main", "model_check")
        yield eu("main", "threshold_loss")
        if a.geotiff:
            yield eu("main", "export_grids")
    if "full" in g:
        for step in (
            "more",
            "lag extra lag pre",
            "extend",
            "resolution",
            "quota_scale",
            "refit_land",
            "mechanisms",
            "references500 event_checks shap_area metrics",
            "robustness surface policy",
            "extended_pairs",
            "lagcoded",
            "lagcheck",
            "recheck",
        ):
            yield eu("comparisons", *step.split())
        if a.geotiff:
            yield eu("comparisons", "export_500m")
        yield calc("extract_scores", "next", "--out", "reanalysis/susceptibility_500m")
        yield calc("extract_strata", "next", "--out", "reanalysis/susceptibility_500m")
        yield calc("refit", "next", "reanalysis/matched")
        yield calc("extract_local", "next", "--out", "reanalysis/matched")
    if g.intersection({"full", "replay"}):
        for script, part in [("replay", "susceptibility_500m"), ("replay_checks", "matched")]:
            path = "reanalysis/" + part
            yield calc(script, "--input", path, "--out", path)
        yield calc("paired_checks", "--input", "reanalysis", "--out", "reanalysis/matched")
    if "replay" in g:
        yield job(
            "analysis",
            ".",
            "next/basins/code/basin_severity",
            "--input",
            "inputs/basin_severity",
            "--out",
            "reanalysis/basin_severity",
        )
    if "full" in g:
        for step in (
            "family std",
            "family knn",
            "family neural",
            "twins",
            "family_results",
            "subcontrols",
            "background",
        ):
            yield eu("sensitivity", *step.split())
    if "basins" in g:
        yield basin("prepare")
        yield basin("check_reference")
        model = ("--tag", "replica", "--x", "../cache/X_500.npy", "--threads", a.threads)
        yield basin("impute", *model, "--bio-mask", "../cache/BIO_500.npy")
        yield basin("fit", *model)
        yield basin("summarize", "--tag", "replica")
        yield basin("intervals", "--out", "results/replica", "--omit10")
        yield basin("audit", *model)
        yield basin(
            "basin_severity",
            "--run",
            "..",
            "--tag",
            "replica",
            "--out",
            "results/replica/basin_severity",
        )
    for group, stages in [
        ("hydraulic", ["transfer", "check"]),
        ("terrain", ["terrain"]),
        ("hydraulic-fit", ["fit"]),
    ]:
        if group in g:
            for name in stages:
                yield job(group, "next/hydraulic", "replay", name, "--threads", a.threads)


def environment(a):
    modules = ["numpy", "pandas"]
    if a.groups != {"replay"}:
        modules += ["scipy", "pyarrow", "pyproj", "numba", "xgboost", "rasterio", "threadpoolctl"]
    if "full" in a.groups:
        modules += ["sklearn", "lightgbm", "torch", "catboost"]
    if "terrain" in a.groups:
        modules += ["shapely"]
        if not any(shutil.which(x) for x in ("clang++", "c++")):
            raise ValueError("Install a C++17 compiler for terrain")
    missing = [m for m in modules if importlib.util.find_spec(m) is None]
    if missing:
        raise ValueError("Missing imports: " + ", ".join(missing))
    if "labels" in a.groups:
        for k in ("wet_events.parquet", "points_single_dev.npz", "points_multi_dev.npz"):
            path = a.project / "result/01_data_and_factors" / k
            if not path.is_file():
                raise FileNotFoundError(path)
    if a.worldclim:
        for k in (1, 4, 12, 15):
            f = a.worldclim / f"wc2.1_30s_bio_{k}.tif"
            if not f.is_file():
                raise FileNotFoundError(f)
    if a.ghsl:
        import csv

        with (a.ghsl / "tiles.csv").open() as stream:
            for r in csv.DictReader(stream):
                f = a.ghsl / (r["product"] + "_" + r["tile"] + ".tif")
                if not f.is_file():
                    raise FileNotFoundError(f)
    if a.raw_depth:
        for f in [
            inventory(a.project),
            a.project / "result/01_data_and_factors/factors_europe_5km.parquet",
        ]:
            if not f.is_file():
                raise FileNotFoundError(f)
        raw = native_maps(a.project)
        if not next(raw.rglob("WD*.tif"), None):
            raise FileNotFoundError(f"No source rasters in {raw}")
    return modules


def prepare(a, plan, records):
    root = a.output
    sources = {
        root / d / p.name: p
        for kind, d in DEST.items()
        for p in sorted((ROOT / "experiments" / kind).glob("*"))
        if p.suffix in (".cpp", ".py") or p.name == "retained.json"
    }
    sources[root / "next/code/screen_predictors.py"] = ROOT / "scripts/screen_predictors.py"
    signature = {
        "groups": sorted(a.groups),
        "climate": str(a.worldclim.resolve()) if a.worldclim else None,
        "exposure": str(a.ghsl.resolve()) if a.ghsl else None,
        "threads": a.threads,
        "models": a.use_models,
        "inputs": fingerprint(records),
        "source": fingerprint([i.read_bytes() for i in sources.values()]),
        "plan": fingerprint(plan),
        "project": str(a.project) if "labels" in a.groups else None,
    }
    manifest = root / "run.json"
    if a.resume:
        state = json.loads(manifest.read_text())
        if state["signature"] != signature:
            raise ValueError("Configuration, code or inputs changed. Choose a fresh --output.")
        if not all(dest.read_bytes() == p.read_bytes() for dest, p in sources.items()):
            raise ValueError("Run sources changed, use a fresh output directory")
    else:
        if root.exists() and any(root.iterdir()):
            raise FileExistsError("Nonempty output. Supply --resume or a new directory.")
        root.mkdir(parents=True, exist_ok=True)
        for dest, p in sources.items():
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(p, dest)
        stage(records, root)
        if a.groups.intersection({"main", "labels", "basins"}):
            validate_split(root)
        state = {"signature": signature, "completed": []}
        write_state(root, state)
    return state


def write_state(folder, state):
    tmp = folder / "run.json.part"
    tmp.write_text(json.dumps(state, indent=2) + "\n")
    tmp.replace(folder / "run.json")


def main():
    if not __debug__:
        raise ValueError("Use Python without -O. Data integrity checks require assertions.")
    a = parse()
    plan = list(commands(a))
    print(f"Groups: {', '.join(sorted(a.groups))}\nOutput: {a.output}")
    if "replay" in a.groups:
        print("Replay data:", a.replay_data)
    else:
        print("Input archives:", a.data_base)
    for j, (group, folder, cmd) in enumerate(plan, 1):
        print(f"{j:02d} [{group}] ({folder}) python {shlex.join(cmd)}")
    if a.dry_run:
        return
    environment(a)
    records = catalogue(a.data_base, a.replay_data, a.groups, a.use_models)
    if a.raw_depth:
        records = [r for r in records if r[2].parts[0] != "grids"]
    gb = sum(r[3] for r in records) / 1e9
    print(f"Input inventory: {len(records)} files, {gb:.3f} GB before model outputs.", flush=True)
    if a.preflight_only:
        return
    state = prepare(a, plan, records)
    if a.prepare_only:
        return
    for i, (group, folder, cmd) in enumerate(plan, 1):
        if i in state["completed"]:
            continue
        print(f"[{i}/{len(plan)}] {group}: {shlex.join(cmd)}", flush=True)
        env = os.environ.copy()
        env.update(
            FLOOD_THREADS=str(a.threads),
            MORE_THREADS=str(a.threads),
            FLOOD_PROJECT=str(a.project),
            FLOOD_NEXT=str(a.output / "next"),
            OPENBLAS_NUM_THREADS="1",
            VECLIB_MAXIMUM_THREADS="1",
            OMP_NUM_THREADS="2",
            MKL_NUM_THREADS="1",
        )
        if a.worldclim:
            env["FLOOD_CLIMATE_INPUT"] = str(a.worldclim.resolve())
        if a.ghsl:
            env["FLOOD_EXPOSURE_INPUT"] = str(a.ghsl.resolve())
        if group == "basins":
            b = a.output / "next/basins/inputs"
            env.update(
                FLOOD_PROJECT=str(b / "project"),
                BASIN_REVISION=str(b / "reference_5km"),
                SCALE500_ROOT=str(a.output),
                SCALE500_EXPERIMENT=str(a.output / "next"),
                BASIN_PACKAGED_INPUTS="1",
            )
        subprocess.run([sys.executable, "-B", *cmd], cwd=a.output / folder, env=env, check=True)
        state["completed"].append(i)
        write_state(a.output, state)
    print("Completed", len(plan), "steps in", a.output)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        sys.exit(f"Experiment stopped: {exc}")
