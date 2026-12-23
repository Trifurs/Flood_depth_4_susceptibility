"""Exact area-matched prioritization, including irregular 2km cells and fractional ties."""

from settings import C, I, M, Q, R, load, out, remap, scales, seeds, stamp
import numpy as np
import pandas as pd
import argparse
import gc

primary = ["Rec", "Full_four", "Full"]
allkeys = primary + ["Binary", "Bal_four", "Bal"]


def pred(m, sd, suffix):
    def arr(k):
        return np.load(C / f"pred{suffix}_{m}_{sd}_{k}.npy", mmap_mode="r")

    p = arr("P")
    r = p * np.exp(arr("F").clip(0, 4.5))
    d = np.expm1(arr("D").clip(0, 4))
    d4 = np.expm1(arr("D4").clip(0, 4))
    return {
        "Binary": p,
        "Rec": r,
        "Full": r * d,
        "Full_four": r * d4,
        "Bal": r * np.sqrt(d.clip(min=1e-6)),
        "Bal_four": r * np.sqrt(d4.clip(min=1e-6)),
    }


def supports(m):
    ids = load(m, "ids")
    ans = {"all": load(m, "ns")}
    for tag in ["land", "south"]:
        w = load(500, tag)
        if m == 500:
            ans[tag] = w
            continue
        if (C / f"{tag}_{m}.npy").exists():
            ans[tag] = load(m, tag)
            continue
        g = load(500, "ids")
        z = np.zeros(11800 // (m // 500) * (12400 // (m // 500)), dtype="u1")
        for j in range(0, len(g), 1_000_000):
            sl = slice(j, j + 1_000_000)
            np.add.at(z, remap(g[sl], m), w[sl])
        ans[tag] = z[ids]
        assert ans[tag].sum() == w.sum() and (ans[tag] <= ans["all"]).all()
        out(m, tag, ans[tag])
    return ans


def cutoffs(score, w, budgets):
    # Nonnegative float32 scores have monotone bit patterns. Two passes give weighted order statistics.
    assert score.dtype == np.float32 and score.min() >= 0 and np.isfinite(score).all()
    a = score.view("u4")
    high = (a >> 16).astype("u2")
    hist = np.zeros(65536)
    for j in range(0, len(a), 4000000):
        s = slice(j, j + 4000000)
        hist += np.bincount(high[s], weights=w[s], minlength=65536)
    cc = np.cumsum(hist[::-1])
    for budget in budgets:
        goal = cc[-1] * budget
        hit = int(np.searchsorted(cc, goal))
        mass = 0 if hit == 0 else cc[hit - 1]
        h = 65535 - hit
        sel = np.flatnonzero(high == h)
        low = np.bincount(a[sel] & 65535, weights=w[sel], minlength=65536)
        cum = low[::-1].cumsum()
        k = int(np.searchsorted(cum, goal - mass))
        above = mass + (cum[k - 1] if k > 0 else 0)
        l = 65535 - k
        tie = low[l]
        t = np.array((h << 16) + l, dtype="u4").view("f4")[()]
        q = float((goal - above) / tie)
        assert 0 <= q <= 1.0000001 and abs(above + tie * q - goal) < 1e-6
        yield dict(
            budget=budget,
            threshold=float(t),
            tie_fraction=q,
            above_n500=int(above),
            ties_n500=int(tie),
            domain_km2=cc[-1] / 4,
            selected_km2=goal / 4,
        )


def choose(x, ct):
    return (x > ct["threshold"]).astype("f8") + ct["tie_fraction"] * (x == ct["threshold"])


class Test:
    def __init__(self, m):
        self.m = m
        z = pd.read_parquet(C / f"test_{m}.parquet")
        self.ix = z.ix.to_numpy()
        self.e = z.e.to_numpy()
        self.ids = pd.read_csv(Q / "test_ids.csv").event_id.to_numpy()
        assert np.array_equal(load(m, "ids")[self.ix], z.gid)
        self.y = {}
        for mask in ["all", "land", "south"]:
            pre = "" if mask == "all" else mask + "_"
            targets = [
                ("native_deep_m3", "native_deep_pct", pre + "deep20"),
                ("area_m2", "area_pct", pre + "a"),
                ("total_m3", "all_volume_pct", pre + "v"),
            ]
            if mask == "all":
                targets.append(("cell_deep_m3", "cell_deep_pct", "cell_v"))
            self.y[mask] = [
                (
                    den,
                    rate,
                    z[k].to_numpy(),
                    np.bincount(self.e, z[k].to_numpy(), minlength=len(self.ids)),
                )
                for den, rate, k in targets
            ]

    def calc(self, mask, x, key, ct):
        selected = choose(x[self.ix], ct)
        rec = {"event_id": self.ids, "scale_m": self.m, "score": key, "budget": ct["budget"]}
        for den, pct, val, tot in self.y[mask]:
            part = np.bincount(self.e, selected * val, minlength=len(self.ids))
            assert np.all(part <= tot + np.maximum(tot * 1e-9, 1e-5))
            rec[den] = tot
            rec[pct] = 100 * part / np.where(tot > 0, tot, np.nan)
        return pd.DataFrame(rec)


def run(m, sdlist, suffix="", original=False):
    import pyarrow as pa
    import pyarrow.parquet as pq

    t = Test(m)
    ids = load(m, "ids")
    n = len(ids)
    sup = supports(m)
    capture = {"all": [], "land": [], "south": []}
    picks = []
    seedout = []
    if original:
        assert m == 5000
        legacy = np.load(M / "reference/basin/scores_all.npz")
        f = pd.read_parquet(I / "factors_europe_5km.parquet", columns=["grid_index"])
        ix = pd.Index(f.grid_index).get_indexer(ids)
        assert (ix >= 0).all()
        scores = {k: legacy[k][ix].astype("f4") for k in allkeys}
    else:
        sums = {k: np.zeros(n, dtype="f8") for k in allkeys}
        for sd in sdlist:
            single = pred(m, sd, suffix)
            for k, q in single.items():
                sums[k] += q.astype("f8") / len(sdlist)
                if k in primary:
                    ct = next(cutoffs(q, sup["all"], [0.1]))
                    seedout.append(t.calc("all", q, k, ct).assign(seed=sd))
            del single
            stamp(m, suffix, sd, "seed aggregation")
        scores = {k: sums.pop(k).astype("f4") for k in allkeys}
        pd.concat(seedout).to_csv(C / f"seeds{suffix}_{m}.csv", index=False)
    fields = {"gid": ids, "n500": sup["all"], **scores}
    for k, vals in scores.items():
        for mask, acc in capture.items():
            if mask != "all" and k not in primary:
                continue
            budgets = [0.01, 0.02, 0.05, 0.10, 0.15, 0.20] if mask == "all" else [0.10]
            for ct in cutoffs(vals, sup[mask], budgets):
                picks.append({**ct, "scale_m": m, "mask": mask, "score": k})
                acc.append(t.calc(mask, vals, k, ct))
                if mask == "all" and k in primary and ct["budget"] == 0.10:
                    keep = choose(vals, ct)
                    actual = float(np.sum(keep * sup[mask])) / 4
                    assert abs(actual - ct["selected_km2"]) < 0.00001
                    fields["sel_" + k] = keep.astype("f4")
        stamp(m, suffix, k, "ranked")
    for mask, acc in capture.items():
        pd.concat(acc).to_csv(C / f"per_event{suffix}_{mask}_{m}.csv", index=False)
    pd.DataFrame(picks).to_csv(Q / f"cutoffs{suffix}_{m}.csv", index=False)
    if not original:
        # Keep bounded row groups and avoid unnecessarily copying the full-domain arrays.
        tmp = R / f"scores{suffix}_{m}.tmp"
        writer = None
        for i in range(0, n, 750000):
            tab = pa.table({k: v[i : i + 750000] for k, v in fields.items()})
            if writer is None:
                writer = pq.ParquetWriter(
                    tmp, tab.schema, compression="zstd", compression_level=1, use_dictionary=False
                )
            writer.write_table(tab)
        writer.close()
        tmp.replace(R / f"scores{suffix}_{m}.parquet")
    stamp(m, suffix, "complete")


def merge(suffix):
    for mask in ["all", "land", "south"]:
        data = pd.concat(
            [pd.read_csv(C / f"per_event{suffix}_{mask}_{m}.csv") for m in scales],
            ignore_index=True,
        )
        assert len(data) == 550 * 4 * (36 if mask == "all" else 3)
        data.to_csv(
            R / ("per_event" + suffix + ("" if mask == "all" else "_" + mask) + ".csv"), index=False
        )
    z = pd.concat([pd.read_csv(C / f"seeds{suffix}_{m}.csv") for m in scales])
    z.to_csv(R / f"per_seed{suffix}.csv", index=False)
    cut = pd.concat([pd.read_csv(Q / f"cutoffs{suffix}_{m}.csv") for m in scales])
    cut.to_csv(R / f"cutoffs{suffix}.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("scales", nargs="*", type=int)
    p.add_argument("--seeds", nargs="+", type=int, default=seeds)
    p.add_argument("--five-minute", action="store_true")
    p.add_argument("--noclim", action="store_true")
    p.add_argument("--original", action="store_true")
    p.add_argument("--merge", action="store_true")
    a = p.parse_args()
    suffix = "_5min" if a.five_minute else ("_legacy" if a.original else ("_noclim" if a.noclim else ""))
    for m in a.scales:
        run(m, a.seeds, suffix, a.original)
        gc.collect()
    if a.merge:
        merge(suffix)
