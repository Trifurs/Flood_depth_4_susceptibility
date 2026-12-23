"""Compare fixed satellite-derived susceptibility maps against European hydraulic scenarios.

All existing top-10%-by-land selections are reused, including boundary ties.
No ranking is fitted or changed using the reference model. Physical contributions
are evaluated on the same 500 m base cells at all ranking resolutions.
"""

from pathlib import Path
import argparse
import json
import time
import os
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from native import BASE, HERE, RR, VARS, W

SCORES = ("Rec", "Full_four", "Full")
WEIGHTS = {10: 0.045, 100: 0.049, 500: 0.006}
METRICS = ("area_m2", "volume_m3", "native_ge1_m3", "native_ge2_m3", "native_ge3_m3")
CELL = ("cell_ge1_m3", "cell_ge2_m3", "cell_ge3_m3")
SCALES = (500, 1000, 2000, 5000)
CACHE = Path(os.environ.get("HYDRO_INDEX_DIR", HERE.parent / "cache"))


def score_path(path, m):
    suffix = os.environ.get("HYDRO_SCORE_SUFFIX", "")
    if suffix not in ("", "_5min"):
        raise ValueError("Unrecognized climate control")
    return path / f"scores{suffix}_{m}.parquet"


def load(name):
    f = CACHE / name
    if not f.is_file():
        f = BASE / "next/cache" / name
    return np.load(f, mmap_mode="r")


def remap(g, m):
    k = m // 500
    return (g // W // k) * (W // k) + (g % W) // k if k != 1 else g


def exact(ids, g):
    i = np.searchsorted(ids, g).astype("i4")
    assert np.array_equal(ids[i], g)
    return i


def union(raw):
    pieces = [
        pd.read_parquet(
            raw / f"rp{rp}_500m.parquet", columns=["gid"], use_threads=False
        ).gid.to_numpy()
        for rp in RR
    ]
    return np.unique(np.concatenate(pieces))


def obs(raw, rp, exclude_spurious):
    columns = ["gid", "n", *VARS]
    if exclude_spurious:
        columns.extend("flag_" + k for k in VARS)
    d = pd.read_parquet(raw / f"rp{rp}_500m.parquet", columns=columns, use_threads=False)
    if exclude_spurious:
        for k in VARS:
            d[k] = np.maximum(0, d[k] - d.pop("flag_" + k))
        d = d[d.a > 1e-6].reset_index(drop=True)
        # The original fragment count refers to all pixels and is not
        # meaningful after removing flagged contributions.
        d["n"] = np.nan
    return d


def select(path, m, gid):
    ids = load(f"ids_{m}.npy")
    units = load(f"ns_{m}.npy")
    file = score_path(path, m)
    r = pq.ParquetFile(file)
    assert r.metadata.num_rows == len(ids) and units.sum() == 42063900
    fields = ["sel_" + k for k in SCORES]
    keep = np.empty((len(ids), 3), "f4")
    sums = np.zeros(3)
    first = 0
    for batch in r.iter_batches(
        columns=["gid", "n500"] + fields, batch_size=500000, use_threads=False
    ):
        x = batch.to_pandas(use_threads=False)
        sl = slice(first, first + len(x))
        assert np.array_equal(x.gid, ids[sl]) and np.array_equal(x.n500, units[sl])
        vals = x[fields].to_numpy(dtype="f4")
        assert np.all((vals >= 0) & (vals <= 1))
        sums += (vals * units[sl, None]).sum(axis=0, dtype="f8")
        keep[sl] = vals
        first += len(x)
    np.testing.assert_allclose(sums, 4206390, rtol=0, atol=0.02)
    return keep[exact(ids, remap(gid, m))]


def local_select(path, m, gid, mask, out):
    # Recompute a 10% quota within the eligible subset. A boundary cell retains
    # only the number of represented 500 m subcells, including the 2 km fringe.
    base = load("ids_500.npy")
    ids = load(f"ids_{m}.npy")
    if m == 500:
        weights = mask.astype("u1")
    else:
        k = m // 500
        n = np.zeros((11800 // k) * (W // k), dtype="u1")
        for off in range(0, len(mask), 900000):
            s = slice(off, off + 900000)
            np.add.at(n, remap(base[s], m), mask[s])
        weights = n[ids]
        assert np.all(weights <= load(f"ns_{m}.npy"))
    assert weights.sum() == mask.sum()
    target = 0.1 * weights.sum()
    pos = exact(ids, remap(gid, m))
    answer = np.empty((len(pos), len(SCORES)), dtype="f8")
    rows = []
    for col, name in enumerate(SCORES):
        ds = pq.ParquetFile(score_path(path, m))
        score = np.empty(len(ids), "f4")
        first = 0
        for b in ds.iter_batches(columns=["gid", name], use_threads=False, batch_size=500000):
            x = b.to_pandas(use_threads=False)
            assert np.array_equal(x.gid.to_numpy(), ids[first : first + len(x)])
            score[first : first + len(x)] = x[name]
            first += len(x)
        assert first == len(ids) and np.isfinite(score).all() and score.min() >= 0
        # Exact order statistic: two histograms over the bits of positive float32.
        bits = score.view("u4")
        hi = (bits >> 16).astype("u2")
        hist = np.zeros(65536)
        for off in range(0, len(score), 2000000):
            s = slice(off, off + 2000000)
            hist += np.bincount(hi[s], weights=weights[s], minlength=65536)
        C = np.cumsum(hist[::-1])
        hit = np.searchsorted(C, target)
        above = C[hit - 1] if hit > 0 else 0.0
        sel = hi == 65535 - hit
        low = np.bincount(bits[sel] & 65535, weights=weights[sel], minlength=65536)
        C = np.cumsum(low[::-1])
        q = np.searchsorted(C, target - above)
        if q > 0:
            above += C[q - 1]
        frac = (target - above) / low[65535 - q]
        cutoff = np.uint32(((65535 - hit) << 16) + (65535 - q)).view("f4")
        assert (
            0 <= frac <= 1
            and abs(target - weights[score > cutoff].sum() - frac * weights[score == cutoff].sum())
            < 1e-5
        )
        z = score[pos]
        answer[:, col] = (z > cutoff).astype("f8") + frac * (z == cutoff)
        rows.append(
            dict(
                scale_m=m,
                score=name,
                eligible_500m=int(weights.sum()),
                selected_500m=target,
                cutoff=float(cutoff),
                tie_fraction=frac,
            )
        )
    pd.DataFrame(rows).to_csv(out / f"quota_{m}.csv", index=False)
    return answer


def aggregate(raw, path, scales, exclude_spurious, mask, out):
    g = union(raw)
    x = exact(load("ids_500.npy"), g)
    if mask is not None:
        in_support = mask[x]
        g = g[in_support]
        x = x[in_support]
    base = HERE / "native"
    hydro = np.load(base / "l5_indices.npy", mmap_mode="r")
    labels = hydro[x].astype("i4")
    outside = np.load(base / "outside_envelopes.npy")
    print(
        "Union",
        len(g),
        "500 m wet; outside nominal tile-centre envelope",
        np.isin(g, outside).sum(),
        flush=True,
    )
    table = pd.read_csv(base / "basins.csv")
    ids = np.r_[0, table.HYBAS_ID.to_numpy("i8")]
    n = len(ids)
    by = {}
    stats = []
    for m in scales:
        selected = select(path, m, g) if mask is None else local_select(path, m, g, mask, out)
        integrated = np.zeros((len(METRICS) + len(CELL), 4, n))
        for rp, w in WEIGHTS.items():
            data = obs(raw, rp, exclude_spurious)
            if mask is not None:
                data = data[mask[exact(load("ids_500.npy"), data.gid.to_numpy())]]
            sub = exact(g, data.gid.to_numpy())
            labs = labels[sub]
            choices = selected[sub]
            if m == 500:
                q = data.v.to_numpy() / data.a.to_numpy()
                nw = len(data)
            else:
                gids, k = np.unique(remap(data.gid.to_numpy(), m), return_inverse=True)
                q = (np.bincount(k, data.v) / np.bincount(k, data.a))[k]
                nw = len(gids)
            agg = np.empty_like(integrated)
            for j in range(len(METRICS) + len(CELL)):
                if j < len(VARS):
                    val = data[VARS[j]].to_numpy()
                else:
                    val = data.v.to_numpy() * (q >= j + 1 - len(METRICS))
                agg[j, 0] = np.bincount(labs, val, minlength=n)
                for i in range(3):
                    agg[j, i + 1] = np.bincount(labs, val * choices[:, i], minlength=n)
            by[m, str(rp)] = agg
            integrated += w * agg
            stats.append(
                dict(
                    scale_m=m,
                    scenario=str(rp),
                    n_wet_at_scale=nw,
                    n_wet_500m=len(data),
                    n_source_pixels_or_fragments=data.n.sum(min_count=1),
                    unassigned_l5_wet_500m=np.count_nonzero(labs == 0),
                    n_area_over_500m=np.count_nonzero(data.a > 250000.01),
                )
            )
            del data
        by[m, "integral"] = integrated
        print("Mapped", m, flush=True)
    return by, pd.DataFrame(stats), ids


def describe(by, stats, ids, out, draws, scales):
    total = []
    contrasts = []
    rng = np.random.default_rng(20261221)
    rows = []
    for scenario in ["10", "100", "500", "integral"]:
        ref = by[scales[0], scenario]
        use = (ref[0, 0] > 0) & (ids > 0)
        n = use.sum()
        # The unassigned stratum is part of pooled capture but never called a basin.
        # Paired intervals target mapped wet cells only, holding the rankings fixed.
        b = rng.multinomial(n, np.full(n, 1 / n), size=draws).astype("f8")
        for j, metric in enumerate(METRICS + CELL):
            iscell = metric in CELL
            den = {}
            num = {}
            sim = {}
            for m in scales:
                a = by[m, scenario][j]
                if not iscell:
                    np.testing.assert_allclose(a[0], ref[j, 0], rtol=1e-10, atol=0.1)
                den[m] = a[0]
                if den[m].sum() <= 0:
                    continue
                dat = np.einsum("ij,kj->ik", b, a[:, use], optimize=False)
                assert np.isfinite(dat).all() and np.all(dat >= 0)
                for i, model in enumerate(SCORES, 1):
                    key = m, model
                    num[key] = a[i]
                    sim[key] = np.divide(
                        100 * dat[:, i],
                        dat[:, 0],
                        out=np.full(len(dat), np.nan),
                        where=dat[:, 0] > 0,
                    )
                    total.append(
                        dict(
                            scenario=scenario,
                            scale_m=m,
                            score=model,
                            metric=metric,
                            captured=a[i].sum(),
                            denominator=a[0].sum(),
                            capture_pct=100 * a[i].sum() / a[0].sum(),
                            hydrobasins=n,
                            unmapped_pct=100 * a[0, 0] / a[0].sum(),
                            mapped_capture_pct=100 * a[i, use].sum() / a[0, use].sum(),
                        )
                    )
                block = pd.DataFrame(a[:, a[0] > 0].T, columns=["denominator", *SCORES])
                block.insert(0, "HYBAS_ID", ids[a[0] > 0])
                rows.append(block.assign(scenario=scenario, metric=metric, scale_m=m))
            pairs = []
            for m in scales:
                for left, right in [("Full", "Rec"), ("Full_four", "Rec"), ("Full", "Full_four")]:
                    pairs.append(((m, left), (m, right)))
            if not iscell and 500 in scales:
                for m in scales:
                    if m != 500:
                        pairs.extend([((500, k), (m, k)) for k in SCORES])
            for lhs, rhs in pairs:
                if lhs not in num or rhs not in num:
                    continue
                np.testing.assert_allclose(den[lhs[0]], den[rhs[0]], atol=0.1, rtol=1e-10)
                den0 = den[lhs[0]]
                dx = num[lhs] - num[rhs]
                lo, hi = np.nanpercentile(sim[lhs] - sim[rhs], [2.5, 97.5])
                contrasts.append(
                    dict(
                        scenario=scenario,
                        metric=metric,
                        scale_m=lhs[0],
                        score=lhs[1],
                        ref_scale_m=rhs[0],
                        reference=rhs[1],
                        delta_pp=100 * dx.sum() / den0.sum(),
                        mapped_delta_pp=100 * dx[use].sum() / den0[use].sum(),
                        mapped_lo_pp=lo,
                        mapped_hi_pp=hi,
                        hydrobasins=n,
                        draws=draws,
                    )
                )
    cap = pd.DataFrame(total)
    cap.to_csv(out / "capture.csv", index=False)
    stats.to_csv(out / "wet_support.csv", index=False)
    pd.concat(rows, ignore_index=True).to_parquet(
        out / "capture_by_hybas5.parquet", index=False, compression="zstd"
    )
    d = pd.DataFrame(contrasts)
    d.to_csv(out / "paired.csv", index=False)
    print(
        cap[(cap.scenario == "100") & cap.metric.isin(METRICS)]
        .pivot(index=["scale_m", "score"], columns="metric", values="capture_pct")
        .round(3)
    )
    print(
        d[(d.scenario == "100") & (d.scale_m == 500) & (d.score == "Full") & (d.reference == "Rec")]
        .round(3)
        .to_string(index=False)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scores", type=Path, default=HERE.parent / "results")
    p.add_argument("--out", type=Path, default=HERE / "reference")
    p.add_argument("--raw", type=Path, default=HERE / "native")
    p.add_argument("--draws", type=int, default=5000)
    p.add_argument("--exclude-spurious", action="store_true")
    p.add_argument(
        "--local-mask",
        type=Path,
        help="Boolean vector in ids_500.npy order, re-rank within this quota",
    )
    p.add_argument("--scales", type=int, nargs="+", choices=SCALES, default=SCALES)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    start = time.monotonic()
    mask = np.load(args.local_mask) if args.local_mask is not None else None
    if mask is not None:
        assert mask.dtype == bool and mask.shape == load("ids_500.npy").shape
    by, stats, ids = aggregate(
        args.raw, args.scores, args.scales, args.exclude_spurious, mask, args.out
    )
    describe(by, stats, ids, args.out, args.draws, args.scales)
    (args.out / "run.json").write_text(
        json.dumps(
            dict(
                scores=str(args.scores),
                score_files=[score_path(args.scores, m).name for m in args.scales],
                weights=WEIGHTS,
                draws=args.draws,
                raw=str(args.raw),
                exclude_spurious=args.exclude_spurious,
                local_mask=str(args.local_mask),
                scales=args.scales,
                elapsed_s=time.monotonic() - start,
            ),
            indent=2,
        )
    )
