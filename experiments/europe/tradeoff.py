"""Expected-area matched randomized policy for a 10% land allocation.

Run after pairs.py has produced event_clusters.csv. No model fitting.
  python -B code/tradeoff.py --check-reference
  python -B code/tradeoff.py --check-only
  python -B code/tradeoff.py --input results/per_event_noclim.csv --out results/noclim_tradeoff


The probability of choosing Full is recalibrated from mean area capture
in every draw. No extrapolation and no conditional random choice by event.
"""

from __future__ import annotations
import argparse
from pathlib import Path
import json
import pandas as pd
import numpy as np
from pairs import ROOT, ARCHIVE, SCORES, NBOOT, EPS, check, sha, prepare_inputs, validate_clusters

BUDGET = 0.10
POLICY_SEED = 216
R, B, C = 0, 1, 2  # Rec, Full_four, Full
assert SCORES == ("Rec", "Full_four", "Full")


def draw_blocks(labels, draws, seed):
    group, ix = np.unique(labels, return_inverse=True)
    probs = np.ones(len(group), dtype=float) / len(group)
    rng = np.random.default_rng(seed)
    counts = np.empty((draws + 1, len(group)), dtype=np.float64)
    counts[0] = 1
    counts[1:] = rng.multinomial(len(group), probs, size=draws)
    return ix, counts


def replicate_means(y, ix, counts):
    """One shared cluster sample across separate outcome-specific eligible sets."""
    ok = np.isfinite(y).all(axis=1)
    check(not np.isfinite(y[~ok]).any(), "Positive-denominator events differ by score")
    check(ok.any(), "No events support the outcome")
    k = counts.shape[1]
    sizes = np.bincount(ix[ok], minlength=k)
    n = np.einsum("ij,j->i", counts, sizes)
    out = np.full((len(counts), 3), np.nan)
    for j in (R, B, C):
        raw = np.bincount(ix[ok], weights=y[ok, j], minlength=k)
        np.divide(np.einsum("ij,j->i", counts, raw), n, out=out[:, j], where=n > 0)
    return out


def ci(draws, valid=None):
    x = draws[1:]
    ok = np.isfinite(x)
    if valid is not None:
        ok &= valid[1:]
    if not ok.any() or not np.isfinite(draws[0]):
        return np.nan, np.nan
    return np.quantile(x[ok], [0.025, 0.975])


def sign_counts(x, tag):
    if not np.isfinite(x).any():
        return {tag + s: np.nan for s in ("wins", "ties", "losses")}
    return {
        tag + "wins": int((x > EPS).sum()),
        tag + "ties": int((abs(x) <= EPS).sum()),
        tag + "losses": int((x < -EPS).sum()),
    }


def match(area, deep, ix, weights, events):
    """Area weights use all wet events. Deep outcomes use positive deep denominators."""
    av = replicate_means(area, ix, weights)
    dv = replicate_means(deep, ix, weights)
    gap = av[:, C] - av[:, R]
    # Numerical equivalence of the endpoints gives no uniquely identified mixing weight.
    enough = np.isfinite(av).all(axis=1) & np.isfinite(dv).all(axis=1)
    tied = enough & (np.abs(gap) <= 1e-12)
    ratio = np.full(len(gap), np.nan)
    np.divide(av[:, B] - av[:, R], gap, out=ratio, where=enough & ~tied)
    feasible = enough & ~tied & (ratio >= 0.0) & (ratio <= 1.0)
    outside = enough & ~tied & ~feasible
    ratio[~feasible] = np.nan
    matched_area = av[:, R] + ratio * (av[:, C] - av[:, R])
    mix = dv[:, R] + ratio * (dv[:, C] - dv[:, R])
    gain = mix - dv[:, B]
    area_delta = av[:, C] - av[:, B]
    deep_delta = dv[:, C] - dv[:, B]
    paired_change = gain - deep_delta
    check(
        np.allclose(matched_area[feasible], av[feasible, B], rtol=0, atol=1e-10),
        "Policy did not match mean area capture",
    )
    # Independently calculate expected paired gains event by event at the point weight.
    area_direct = area[:, C] - area[:, B]
    deep_direct = deep[:, C] - deep[:, B]
    area_ev = area[:, R] + ratio[0] * (area[:, C] - area[:, R]) - area[:, B]
    deep_ev = deep[:, R] + ratio[0] * (deep[:, C] - deep[:, R]) - deep[:, B]
    if feasible[0]:
        check(abs(np.nanmean(area_ev)) < 1e-10, "Area match failed on original events")
        check(
            abs(np.nanmean(deep_ev) - gain[0]) < 1e-10, "Point estimator disagrees with paired mean"
        )
    nboot = len(weights) - 1
    valid = int(feasible[1:].sum())
    info = dict(
        n_scope=len(area),
        n_area=int(np.isfinite(area[:, B]).sum()),
        n_deep=int(np.isfinite(deep[:, B]).sum()),
        groups=weights.shape[1],
        draws=nboot,
        valid=valid,
        infeasible=nboot - valid,
        outside=int(outside[1:].sum()),
        equal_endpoints=int(tied[1:].sum()),
        empty=int((~enough[1:]).sum()),
        feasible=bool(feasible[0]),
        weight_second=ratio[0],
        weight_lo=ci(ratio)[0],
        weight_hi=ci(ratio)[1],
        area_rec=av[0, R],
        area_full=av[0, C],
        area_target=av[0, B],
        mixture_area=matched_area[0],
        area_diff=area_delta[0],
        area_lo=ci(area_delta)[0],
        area_hi=ci(area_delta)[1],
        deep_rec=dv[0, R],
        deep_full=dv[0, C],
        target_deep=dv[0, B],
        direct_diff=deep_delta[0],
        direct_lo=ci(deep_delta)[0],
        direct_hi=ci(deep_delta)[1],
        mixture_deep=mix[0],
        diff=gain[0],
        lo=ci(gain)[0],
        hi=ci(gain)[1],
        matched_minus_direct=paired_change[0],
        change_lo=ci(paired_change)[0],
        change_hi=ci(paired_change)[1],
        **sign_counts(area_direct, "area_"),
        **sign_counts(deep_direct, "direct_"),
        **sign_counts(deep_ev, "matched_"),
    )
    check(
        info["outside"] + info["equal_endpoints"] + info["empty"] == info["infeasible"],
        "Draw exclusion count mismatch",
    )
    pairs = pd.DataFrame(
        dict(
            event_id=events,
            area_direct_pp=area_direct,
            area_matched_pp=area_ev,
            deep_direct_pp=deep_direct,
            deep_matched_pp=deep_ev,
        )
    )
    return info, pairs


def run(datasets, clusters, draws, seed, with_omit10=True):
    out = []
    detail = []
    masks = {"all": np.ones(len(clusters), bool)}
    if with_omit10:
        masks["omit10"] = ~clusters.diagnosed10.to_numpy()
    frames = {}
    for target, maps, d, pct in datasets:
        if target not in ("area_pct", "native_deep_pct", "cell_deep_pct"):
            continue
        for scale in sorted({s for s, k in maps}):
            cols = [maps.index((scale, k)) for k in SCORES]
            frames[scale, target] = np.where(d[:, None] > 0, pct[:, cols], np.nan)
    for ss, keep in masks.items():
        ix, weights = draw_blocks(clusters.basin.to_numpy()[keep], draws, seed)
        for (scale, target), table in frames.items():
            if target == "area_pct":
                continue
            item, per = match(
                frames[scale, "area_pct"][keep],
                table[keep],
                ix,
                weights,
                clusters.event_id.to_numpy()[keep],
            )
            meta = dict(subset=ss, target=target, scale_m=scale, budget=BUDGET)
            out.append(dict(**meta, anchor="Rec", towards="Full", match="Full_four", **item))
            detail.append(per.assign(**meta))
    return pd.DataFrame(out), pd.concat(detail, ignore_index=True)


def verify_legacy(clusters, archive):
    # Historical cell definition only. The 20 m endpoint was absent from this archive.
    old = pd.read_csv(archive / "basin/basin_events.csv").query("basin=='all' and model in @SCORES")

    def ordered(name):
        return (
            old.pivot(index="event_id", columns="model", values=name)
            .loc[clusters.event_id, list(SCORES)]
            .to_numpy()
        )

    ix, weights = draw_blocks(clusters.basin.to_numpy(), NBOOT, POLICY_SEED)
    area, deep = ordered("area_pct"), ordered("deep_pct")
    check(
        np.isfinite(area).all() and np.isfinite(deep).all(axis=1).sum() == 387,
        "Archive support mismatch",
    )
    rec, _ = match(area, deep, ix, weights, clusters.event_id)
    expected = (
        pd.read_csv(archive / "equal_area.csv")
        .query("anchor=='Rec' and towards=='Full' and match=='Full_four'")
        .iloc[0]
    )
    check(rec["valid"] == expected.valid == 19996, "Archived count of feasible mixes differs")
    keys = ["weight_second", "area_target", "mixture_deep", "target_deep", "diff", "lo", "hi"]
    check(
        np.allclose([rec[k] for k in keys], expected[keys].to_numpy(float), rtol=0, atol=2e-7),
        "Legacy matched-area estimate or interval did not reproduce",
    )
    return {k: rec[k] for k in keys + ["valid", "infeasible"]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=ROOT / "results/per_event.csv")
    p.add_argument("--out", type=Path, default=ROOT / "results/tradeoff")
    p.add_argument("--clusters", type=Path, default=ROOT / "results/stats/event_clusters.csv")
    p.add_argument("--archive", type=Path, default=ARCHIVE)
    p.add_argument("--draws", type=int, default=NBOOT)
    p.add_argument("--seed", type=int, default=POLICY_SEED)
    p.add_argument("--all-only", action="store_true")
    p.add_argument("--restricted-domain", action="store_true")
    p.add_argument("--check-only", action="store_true")
    p.add_argument("--check-reference", action="store_true")
    a = p.parse_args()
    clusters = pd.read_csv(a.clusters).sort_values("event_id").reset_index(drop=True)
    validate_clusters(clusters)
    check(a.draws > 0, "Draws must be positive")
    old = None
    if a.check_only or a.check_reference:
        old = verify_legacy(clusters, a.archive)
        print("Original 5 km cell-label matched policy reproduced:", old, flush=True)
    if a.check_only:
        return
    scales, targets, data = prepare_inputs(a.input, clusters, BUDGET, SCORES, a.restricted_domain)
    res, detail = run(data, clusters, a.draws, a.seed, not a.all_only)
    a.out.mkdir(parents=True, exist_ok=True)
    res.to_csv(a.out / "equal_area.csv", index=False, float_format="%.12g")
    detail.to_csv(a.out / "paired_events.csv", index=False, float_format="%.12g")
    (a.out / "settings.json").write_text(
        json.dumps(
            dict(
                input=a.input.name,
                input_sha256=sha(a.input),
                clusters_sha256=sha(a.clusters),
                draws=a.draws,
                seed=a.seed,
                scales=scales,
                budget=BUDGET,
                restricted_domain=a.restricted_domain,
                archive_check=old,
            ),
            indent=2,
        )
        + "\n"
    )
    print(
        res[
            [
                "subset",
                "target",
                "scale_m",
                "weight_second",
                "valid",
                "infeasible",
                "direct_diff",
                "diff",
                "lo",
                "hi",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
