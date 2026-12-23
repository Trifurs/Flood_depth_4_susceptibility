"""Paired uncertainty for fixed priority maps on the original 550-event test set.

Examples (from run/next):
  python -B code/pairs.py --prepare-only
  python -B code/pairs.py
  python -B code/pairs.py --input results/other.csv --out results/other_stats --quick

Use --clusters results/stats/event_clusters.csv to reuse the verified assignment
without access to the original 5 km project. Input percentages are on 0-100.
Intervals are descriptive marginal 95% percentile intervals, conditional on
the supplied fitted maps. Cross-scale contrasts use only common outcomes.
"""

from __future__ import annotations
import os

for _var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_var, "1")
from pathlib import Path
import argparse
from itertools import combinations
import json
from time import monotonic
import hashlib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT.parent
PROJECT = Path(os.environ.get("FLOOD_PROJECT", BASE / "source_project"))
ARCHIVE = BASE / "reference"
SCORES = ("Rec", "Full_four", "Full")
OUTCOMES = {
    "native_deep_pct": "native_deep_m3",
    "area_pct": "area_m2",
    "all_volume_pct": "total_m3",
    "cell_deep_pct": "cell_deep_m3",
}
EPS = 1e-8
SEED = 20261221
NBOOT = 20000


def check(cond, msg):
    if not cond:
        raise ValueError(msg)


def sha(file):
    with open(file, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def make_clusters(project, archive=ARCHIVE):
    """Freeze the 5 km basin map before seeing scores or scale-specific outcomes."""
    import geopandas as gp

    i = project / "result/01_data_and_factors"
    a = project / "result/14_jh_flagship_upgrade/partA_clean_three_layer"
    f = pd.read_parquet(i / "factors_europe_5km.parquet", columns=["lon", "lat"])
    wet = pd.read_parquet(
        i / "wet_events.parquet",
        columns=[
            "event_id",
            "dom_idx",
            "outer_split",
            "area_m2",
            "volume_cap20_m3",
            "start_date",
            "scr_c20_05",
        ],
    )
    dom = np.load(a / "clean_dev_pools.npz")["dom_std"]
    t = wet[(wet.outer_split == "test") & (wet.scr_c20_05 == 1) & dom[wet.dom_idx]].copy()
    check(t.event_id.nunique() == 550, "Unexpected size of original test set")
    pts = gp.GeoDataFrame(geometry=gp.points_from_xy(f.lon, f.lat), crs=4326)
    pattern = "04_*/hydro/hybas_eu_lev05_v1c.shp"
    matches = [p for p in (project / "data").glob(pattern) if p.is_file()]
    check(len(matches) == 1, f"Expected one European basin layer at data/{pattern}")
    polygons = matches[0]
    hy = gp.read_file(polygons, columns=["HYBAS_ID", "geometry"])
    lab = gp.sjoin(pts, hy, predicate="within", how="left")
    hyid = lab[~lab.index.duplicated()].reindex(f.index).HYBAS_ID.fillna(-1).to_numpy()
    t["basin"] = hyid[t.dom_idx.to_numpy()].astype(np.int64)
    t["cell_deep5_m3"] = np.where(t.volume_cap20_m3 >= t.area_m2, t.volume_cap20_m3, 0.0)
    # Same ordering, largest flooded area and unassigned (-1) group as analyze.py.
    bs = t.groupby(["event_id", "basin"]).area_m2.sum().reset_index()
    largest = (
        bs.sort_values("area_m2", ascending=False).drop_duplicates("event_id").set_index("event_id")
    )
    totals = t.groupby("event_id").agg(
        start_date=("start_date", "first"),
        area5_m2=("area_m2", "sum"),
        total5_m3=("volume_cap20_m3", "sum"),
        cell_deep5_m3=("cell_deep5_m3", "sum"),
    )
    totals["month"] = totals.start_date.str[:7]
    totals["basin"] = largest.basin
    totals["dominant_share"] = largest.area_m2 / totals.area5_m2
    totals["mapped"] = totals.basin >= 0
    initial = (
        pd.read_csv(BASE / "results/all_europe.csv")
        .query("outer_split=='test'")
        .set_index("event_id")
    )
    check(set(initial.index) == set(totals.index), "Test-event manifest mismatch")
    ids = pd.read_csv(BASE / "results/diagnostic_local/per_event.csv").event_id.unique()
    check(set(ids) == set(initial.index[initial.local]), "Initial diagnostic subset changed")
    totals["diagnosed10"] = totals.index.isin(ids)
    totals = totals.reset_index()
    validate_clusters(totals)
    if archive is not None and (archive / "events.csv").exists():
        old = pd.read_csv(archive / "events.csv").set_index("event")
        deep = totals[totals.cell_deep5_m3 > 0].set_index("event_id")
        check(set(old.index) == set(deep.index), "Archived deep-event identifiers differ")
        check(
            np.array_equal(old.basin, deep.loc[old.index, "basin"]), "Archived basin groups differ"
        )
        check(
            np.allclose(old.deep_m3, deep.loc[old.index, "cell_deep5_m3"], rtol=1e-8),
            "Archived 5 km deep-water volumes differ",
        )
    return totals


def validate_clusters(tab):
    check(len(tab) == tab.event_id.nunique() == 550, "Need exactly 550 distinct test events")
    check(
        (tab.diagnosed10.isin([True, False])).all() and tab.diagnosed10.sum() == 10,
        "Expected 10 distinct initial diagnostic events",
    )
    check(
        (tab.mapped == (tab.basin >= 0)).all() and not tab.basin.isna().any(),
        "Missing or inconsistent basin assignments",
    )
    check(tab.basin.nunique() == 165, "Expected 165 groups for all 550 area events")
    d = tab.loc[tab.cell_deep5_m3 > 0]
    check(
        len(d) == 387 and d.mapped.sum() == 375 and d.basin.nunique() == 129,
        "Check original 5 km deep-event identifiers and L05 basin assignments",
    )
    check(
        (tab.month == tab.event_id.str[4:8] + "-" + tab.event_id.str[8:10]).all(),
        "Calendar block must equal the event start month",
    )
    check((tab.area5_m2 > 0).all() and (tab.total5_m3 > 0).all(), "Invalid event totals")


def cluster_draws(labels, draws, seed):
    """Cluster multiplicities from a fixed order of draws."""
    _, inverse = np.unique(labels, return_inverse=True)
    k = int(inverse.max()) + 1
    # Use batches so a 20,000 x 550 index tensor need not coexist with the counts.
    rng = np.random.default_rng(seed)
    counts = np.empty((draws, k), dtype=np.float64)
    for first in range(0, draws, 512):
        n = min(draws - first, 512)
        sample = rng.integers(0, k, (n, k), dtype=np.int32)
        sample += np.arange(n, dtype=np.int32)[:, None] * k
        counts[first : first + n] = np.bincount(sample.ravel(), minlength=n * k).reshape(n, k)
    return inverse, counts


def estimate_draws(values, weights, inv, mult):
    """Recompute each ratio in each replicate, retaining the same map pairs."""
    group_totals = np.zeros((mult.shape[1], values.shape[1] * 2 + 2), dtype=np.float64)
    nmap = values.shape[1]
    np.add.at(
        group_totals,
        inv,
        np.column_stack((values, values * weights[:, None], np.ones(len(values)), weights)),
    )
    # Apple Accelerate can set floating-point flags on finite matrix products.
    # Check the product and both denominators explicitly before any division.
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        sums = mult @ group_totals
    check(
        np.isfinite(sums).all() and (sums[:, -2:] > 0).all(),
        "Non-finite bootstrap total or empty resampled denominator",
    )
    return sums[:, :nmap] / sums[:, [-2]], sums[:, nmap:-2] / sums[:, [-1]]


def prepare_inputs(file, clusters, budget, scores, restricted=False):
    src = pd.read_parquet(file) if file.suffix == ".parquet" else pd.read_csv(file)
    required = {
        "event_id",
        "scale_m",
        "score",
        "budget",
        "native_deep_m3",
        "native_deep_pct",
        "area_m2",
        "area_pct",
    }
    check(required.issubset(src), f"Missing columns: {sorted(required - set(src))}")
    targets = [target for target, den in OUTCOMES.items() if {target, den}.issubset(src)]
    sub = src[np.isclose(src.budget, budget, atol=1e-10, rtol=0) & src.score.isin(scores)].copy()
    check(not sub.empty, "No matching scores or budget")
    check((sub.scale_m > 0).all() and (sub.scale_m % 1 == 0).all(), "Expected scale in metres")
    sub["scale_m"] = sub.scale_m.astype(int)
    scales = sorted(sub.scale_m.unique().tolist())
    ids = clusters.event_id.to_numpy()
    maps = list((s, k) for s in scales for k in scores)
    keys = ["event_id", "scale_m", "score"]
    check(not sub.duplicated(keys).any(), "Duplicate event, scale and score rows at budget")
    check(set(sub.event_id) == set(ids), "Expected exactly the 550 original test events")
    check(
        len(sub) == len(maps) * len(ids), "Missing test rows. Retain rows with zero denominators."
    )
    ix = pd.MultiIndex.from_product([ids, scales, scores], names=keys)
    sub = sub.set_index(keys).loc[ix]

    def matrix(col):
        return sub[col].to_numpy(dtype=float).reshape(len(ids), len(maps))

    datasets = []
    for target in targets:
        den = matrix(OUTCOMES[target])
        pct = matrix(target)
        check(np.all(np.isfinite(den) & (den >= 0)), f"{target}: invalid denominator")
        pos = den > 0
        check(
            np.all(np.isfinite(pct[pos]) & (pct[pos] >= -1e-6) & (pct[pos] <= 100 + 1e-6)),
            f"{target}: invalid capture percentages for positive denominators",
        )
        check(
            np.all(~np.isfinite(pct[~pos]) | (pct[~pos] == 0)),
            f"{target}: nonzero capture on a zero denominator",
        )
        if target in {"area_pct", "all_volume_pct"}:
            old = clusters["area5_m2" if target == "area_pct" else "total5_m3"].to_numpy()
            if restricted:
                check(
                    (den <= old[:, None] * (1 + 2e-7) + 1e-5).all(),
                    f"{target}: totals exceed original European support",
                )
            else:
                check(
                    np.allclose(den, old[:, None], rtol=2e-7, atol=1e-5),
                    f"{target}: totals do not reproduce common European support",
                )
        if target == "native_deep_pct" and "total_m3" in sub:
            check(
                (den <= matrix("total_m3") * (1 + 1e-8) + 1e-5).all(), "Native volume exceeds total"
            )
        # Thresholding cell means changes the outcome. Within-scale comparisons only.
        groups = (
            [[i for i, m in enumerate(maps) if m[0] == s] for s in scales]
            if target == "cell_deep_pct"
            else [list(range(len(maps)))]
        )
        for group in groups:
            d = den[:, group]
            check(
                np.array_equal(d > 0, np.broadcast_to(d[:, [0]] > 0, d.shape)),
                f"{target}: changing positive-denominator event sets in a paired comparison",
            )
            check(
                np.allclose(d, d[:, [0]], rtol=1e-8, atol=1e-6),
                f"{target}: mismatched denominators across maps",
            )
            datasets.append((target, [maps[i] for i in group], d[:, 0], pct[:, group]))
    return scales, targets, datasets


def contrasts(maps):
    """Label gains at fixed scale, scale gains at fixed label and differences of gains."""
    ix = {m: i for i, m in enumerate(maps)}
    scales = sorted({s for s, _ in maps})
    scores = list(dict.fromkeys(k for _, k in maps))
    spec = []
    # Later label in the ordered score list minus earlier label.
    for s in scales:
        for ref, score in combinations(scores, 2):
            spec.append(("label", s, score, s, ref, [ix[s, score]], [ix[s, ref]]))
    # Finer grid minus coarser grid.
    for s, r in combinations(scales, 2):
        for k in scores:
            spec.append(("scale", s, k, r, k, [ix[s, k]], [ix[r, k]]))
        for ref, score in combinations(scores, 2):
            spec.append(
                (
                    "interaction",
                    s,
                    score,
                    r,
                    ref,
                    [ix[s, score], ix[r, ref]],
                    [ix[s, ref], ix[r, score]],
                )
            )
    return spec


def run_stats(data, clusters, budget, draws, seed):
    table = []
    subsets = {
        "all": np.ones(len(clusters), bool),
        "omit10": ~clusters.diagnosed10.to_numpy(),
        "mapped": clusters.mapped.to_numpy(),
    }
    blocks = {
        "basin": clusters.basin.to_numpy(),
        "event": clusters.event_id.to_numpy(),
        "month": clusters.month.to_numpy(),
    }
    # Reuse identical draws across all contrasts and outcomes on identical support.
    for subset, scope in subsets.items():
        jobs = {}
        for target, maps, d, v in data:
            valid = scope & (d > 0)
            check(valid.any(), f"No eligible events for {target}, {subset}")
            jobs.setdefault(valid.tobytes(), []).append((target, maps, d[valid], v[valid], valid))
        for jobs_on_support in jobs.values():
            valid = jobs_on_support[0][-1]
            for resample, lab in blocks.items():
                inv, multi = cluster_draws(lab[valid], draws, seed)
                for target, maps, d, v, _ in jobs_on_support:
                    macro, pool = estimate_draws(v, d, inv, multi)
                    am = v.mean(axis=0)
                    ap = np.average(v, weights=d, axis=0)
                    spec = contrasts(maps)
                    nmap = len(maps)

                    def combine(a):
                        parts = [a]
                        if spec:
                            parts.append(
                                np.stack(
                                    [
                                        a[..., i[0]] - a[..., j[0]]
                                        if len(i) == 1
                                        else (a[..., i[0]] - a[..., j[0]])
                                        - (a[..., j[1]] - a[..., i[1]])
                                        for *_, i, j in spec
                                    ],
                                    axis=-1,
                                )
                            )
                        return np.concatenate(parts, axis=-1)

                    diff = combine(v)
                    mean = combine(am)
                    pooled = combine(ap)
                    check(
                        np.allclose(mean, diff.mean(axis=0), atol=1e-9)
                        and np.allclose(pooled, np.average(diff, axis=0, weights=d), atol=1e-9),
                        "Inconsistent pooled or event-average contrast",
                    )
                    mci = np.quantile(combine(macro), [0.025, 0.975], axis=0)
                    pci = np.quantile(combine(pool), [0.025, 0.975], axis=0)
                    keys = [("capture", s, k, s, k) for s, k in maps] + [a[:5] for a in spec]
                    for col, (kind, s, k, r, h) in enumerate(keys):
                        x = diff[:, col]
                        table.append(
                            dict(
                                subset=subset,
                                target=target,
                                budget=budget,
                                contrast=kind,
                                scale_m=s,
                                score=k,
                                ref_scale_m=r,
                                reference=h,
                                n=int(valid.sum()),
                                groups=multi.shape[1],
                                resample=resample,
                                draws=draws,
                                macro=mean[col],
                                lo=mci[0, col],
                                hi=mci[1, col],
                                pooled=pooled[col],
                                poollo=pci[0, col],
                                poolhi=pci[1, col],
                                wins=int((x > EPS).sum()),
                                ties=int((abs(x) <= EPS).sum()),
                                losses=int((x < -EPS).sum()),
                                median=np.median(x),
                                sum_den=d.sum(),
                                events_in_scope=int(scope.sum()),
                                zero_den=int(scope.sum() - valid.sum()),
                            )
                        )
                del multi
    z = pd.DataFrame(table)
    check((z.wins + z.ties + z.losses == z.n).all(), "Inconsistent pair counts")
    check(((z.lo <= z.hi) & (z.poollo <= z.poolhi)).all(), "Invalid intervals")
    return z


def check_reference(tab, archive):
    """Recompute an archived subset for regression testing."""
    old = pd.read_csv(archive / "events.csv").set_index("event")
    old = old.reindex(tab.loc[tab.cell_deep5_m3 > 0, "event_id"])
    contrast = old.Full - old.Full_four
    weights = old.deep_m3.to_numpy()
    inv, multi = cluster_draws(old.basin, NBOOT, SEED)
    mm, pp = estimate_draws(contrast.to_numpy()[:, None], weights, inv, multi)
    vals = [
        contrast.mean(),
        *np.quantile(mm, [0.025, 0.975]),
        np.average(contrast, weights=weights),
        *np.quantile(pp, [0.025, 0.975]),
    ]
    prior = pd.read_csv(archive / "paired.csv")
    row = prior.query(
        "scope=='all' and budget==0.1 and target=='deep' and groups=='all' and model=='Full' and reference=='Full_four'"
    )
    cols = ["macro", "lo", "hi", "pooled", "poollo", "poolhi"]
    expected = row.iloc[0][cols].to_numpy(float)
    check(
        np.allclose(vals, expected, atol=2e-7, rtol=0), "Original bootstrap could not be reproduced"
    )
    print(
        "Archived paired bootstrap reproduced:",
        dict(zip(cols, np.round(vals, 5).tolist())),
        flush=True,
    )
    return dict(zip(cols, vals))


def export(tab, out):
    for kind, file in (
        ("capture", "capture"),
        ("interaction", "interactions"),
        ("label", "paired"),
    ):
        z = tab[
            tab.contrast.isin(["label", "scale"]) if kind == "label" else tab.contrast == kind
        ].copy()
        if kind == "capture":
            z = z.drop(columns=["wins", "ties", "losses", "reference", "ref_scale_m", "contrast"])
        z.to_csv(out / (file + ".csv"), index=False, float_format="%.12g")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=ROOT / "results/per_event.csv")
    p.add_argument("--out", type=Path, default=ROOT / "results/stats")
    p.add_argument("--clusters", type=Path, help="Verified event_clusters.csv from a previous run")
    p.add_argument("--project", type=Path, default=PROJECT)
    p.add_argument("--archive", type=Path, default=ARCHIVE)
    p.add_argument("--budget", type=float, default=0.1)
    p.add_argument("--draws", type=int, default=NBOOT)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--scores", nargs="+", default=SCORES, help="In reference-first order")
    p.add_argument("--quick", action="store_true", help="Use 500 draws for a smoke test")
    p.add_argument(
        "--restricted-domain",
        action="store_true",
        help="Allow smaller denominators in a common restricted geographic domain",
    )
    p.add_argument(
        "--prepare-only", action="store_true", help="Only build or validate event clusters"
    )
    p.add_argument(
        "--check-reference", action="store_true", help="Also reproduce the previous 5 km bootstrap"
    )
    a = p.parse_args()
    check(0 < a.budget <= 1 and a.draws > 0, "Invalid budget or resampling count")
    check(len(set(a.scores)) == len(a.scores), "Repeated score requested")
    check_reference_output = None
    t0 = monotonic()
    a.out.mkdir(parents=True, exist_ok=True)
    draws = 500 if a.quick else a.draws
    refs = a.out / "event_clusters.csv"
    old = a.clusters if a.clusters is not None else (refs if refs.exists() else None)
    if old is None:
        tab = make_clusters(a.project, a.archive)
    else:
        tab = (
            pd.read_csv(old, float_precision="round_trip")
            .sort_values("event_id")
            .reset_index(drop=True)
        )
        validate_clusters(tab)
    if old is None or old.resolve() != refs.resolve():
        tab.to_csv(refs, index=False)
    if a.check_reference:
        check_reference_output = check_reference(tab, a.archive)
    print(
        "Groups:",
        len(tab),
        "events,",
        tab.basin.nunique(),
        "basin groups,",
        tab.month.nunique(),
        "months",
        flush=True,
    )
    if a.prepare_only:
        return
    scales, targets, data = prepare_inputs(a.input, tab, a.budget, a.scores, a.restricted_domain)
    print("Scales", scales, "outcomes", targets, "draws", draws, flush=True)
    z = run_stats(data, tab, a.budget, draws, a.seed)
    export(z, a.out)
    meta = dict(
        input=a.input.name,
        input_sha256=sha(a.input),
        clusters_sha256=sha(refs),
        seed=a.seed,
        draws=draws,
        budget=a.budget,
        scales=scales,
        scores=list(a.scores),
        targets=targets,
        restricted_domain=a.restricted_domain,
        rows_by_type=z.contrast.value_counts().to_dict(),
        reference_check=check_reference_output,
    )
    (a.out / "run.json").write_text(json.dumps(meta, indent=2) + "\n")
    print("Done in %.2f seconds" % (monotonic() - t0), flush=True)


if __name__ == "__main__":
    main()
