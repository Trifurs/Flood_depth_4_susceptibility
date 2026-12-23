"""Full-domain 500 m sensitivity in exponents, decision stability and allocation to recorded locations."""

from settings import C, load, seeds, stamp
import numpy as np
import pandas as pd
from score500 import D, S, choose, cutoffs, dep, freq, head, score
import sys
from itertools import combinations


def surfaces():
    w = load(500, "ns")
    t = pd.read_parquet(C / "test_500.parquet", columns=["e", "ix", "a", "v", "cell_v", "deep20"])
    rows = []
    budgets = [0.1]
    for g in [0, 0.5, 1]:
        for alpha in [0, 0.25, 0.5, 0.75, 1, 1.5, 2]:
            output = np.zeros(len(w), "f8")
            for sd in seeds:
                p = head(sd, "P")
                f = head(sd, "F")
                d = head(sd, "D")
                for i in range(0, len(p), 1000000):
                    sl = slice(i, i + 1000000)
                    val = p[sl]
                    if g > 0:
                        val = val * (np.sqrt(freq(f[sl])) if g == 0.5 else freq(f[sl]))
                    if alpha > 0:
                        u = dep(d[sl])
                        u = u.clip(min=1e-6) if alpha != 1 else u
                        val = val * (
                            {
                                0.25: lambda v: np.sqrt(np.sqrt(v)),
                                0.5: np.sqrt,
                                0.75: lambda v: np.sqrt(v) * np.sqrt(np.sqrt(v)),
                                1: lambda v: v,
                                1.5: lambda v: v * np.sqrt(v),
                                2: np.square,
                            }[alpha](u)
                        )
                    output[sl] += val.astype("f8") / len(seeds)
            v = output.astype("f4")
            del output
            ct = next(cutoffs(v, w, budgets))
            sel = choose(v[t.ix.values], ct)
            row = dict(gamma_frec=g, beta_aev=0.0, alpha_depth=alpha, scope="std_all")
            for key, name in [
                ("v", "vol"),
                ("a", "area"),
                ("cell_v", "d10_vol"),
                ("deep20", "native"),
            ]:
                val = t[key].to_numpy()
                num = np.bincount(t.e, sel * val)
                den = np.bincount(t.e, val)
                ok = den > 0
                row[name + "_cap_10"] = 100 * np.mean(num[ok] / den[ok])
                row[name + "_pool_10"] = 100 * num.sum() / den.sum()
            stamp(g, alpha, row["d10_vol_pool_10"])
            rows.append(row)
            pd.DataFrame(rows).to_csv(D / "exponents.csv", index=False)


def overlap():
    w = load(500, "ns")
    choices = {}

    def ranked(key, a):
        ct = next(cutoffs(a, w, [0.1]))
        choices[key] = (
            np.flatnonzero(a >= ct["threshold"]).astype("i4"),
            ct,
            np.flatnonzero(a == ct["threshold"]).astype("i4"),
        )

    for nm in ["Binary", "Rec", "Full_four", "Full", "Bal", "Full_two"]:
        ranked(nm, score(nm))
    for sd in seeds:
        ranked("Full_" + str(sd), head(sd, "P") * freq(head(sd, "F")) * dep(head(sd, "D")))
    rows = []
    for a, b in combinations(choices, 2):
        i, ct, tie = choices[a]
        j, ct2, tie2 = choices[b]
        x = np.zeros(len(w), "f4")
        x[i] = 1.0
        x[tie] = ct["tie_fraction"]
        v = x[j].sum(dtype="f8") - np.maximum(x[tie2] - ct2["tie_fraction"], 0).sum(dtype="f8")
        rows.append(
            dict(
                model=a,
                reference=b,
                overlap_pct=100 * v / (0.1 * len(w)),
                jaccard=v / (0.2 * len(w) - v),
            )
        )
    pd.DataFrame(rows).to_csv(D / "overlap.csv", index=False)


def policy():
    w = load(500, "ns")
    known = (load(500, "dist_wet") == 0).astype("u1")
    t = pd.read_parquet(C / "test_500.parquet", columns=["e", "ix", "a", "v", "cell_v", "deep20"])
    ix = t.ix.to_numpy()
    budget = len(w) * 0.1
    covered = known.sum()
    hist = score("HistD")
    rows = []
    for ratio in sorted(
        set(
            [
                float(1 - covered / budget),
                0.5,
                0.55,
                0.6,
                0.65,
                0.7,
                0.75,
                0.8,
                0.85,
                0.9,
                0.95,
                1.0,
            ]
        )
    ):
        new_ct = budget * ratio
        hist_ct = budget - new_ct
        if hist_ct > covered + 1e-6:
            continue
        if hist_ct > 0:
            cut = next(cutoffs(hist, known, [min(hist_ct / covered, 1.0)]))
            hs = choose(hist[ix], cut) * known[ix]
        else:
            hs = np.zeros(len(ix))
        for key in ["Rec", "Full_four", "Full", "Bal"]:
            a = score(key)
            q = next(cutoffs(a, 1 - known, [new_ct / (len(w) - covered)]))
            z = hs + (1 - known[ix]) * choose(a[ix], q)
            for loc, mask in [("all", np.ones(len(ix))), ("unseen", 1 - known[ix])]:
                for y in ["cell_v", "deep20", "a", "v"]:
                    val = t[y].values * mask
                    den = np.bincount(t.e, val)
                    num = np.bincount(t.e, val * z)
                    ok = den > 0
                    rows.append(
                        dict(
                            scope=loc,
                            target=y,
                            model=key,
                            unseen_share=ratio,
                            known_selected=hist_ct,
                            unseen_selected=new_ct,
                            macro=100 * np.mean(num[ok] / den[ok]),
                            pooled=100 * num.sum() / den.sum(),
                        )
                    )
    pd.DataFrame(rows).to_csv(D / "allocation.csv", index=False)


if __name__ == "__main__":
    if not (C / "pred_500_137_D.npy").exists():
        raise FileNotFoundError("Missing prerequisite: check preceding stages.")
    if "surface" in sys.argv:
        surfaces()
    if "policy" in sys.argv:
        if not (S / "Full_two.npy").exists():
            raise FileNotFoundError("Missing prerequisite: check preceding stages.")
        overlap()
        policy()
