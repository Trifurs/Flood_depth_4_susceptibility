"""Extract exact test-record rank contributions and event captures from frozen 500 m maps.
Run: python extract_scores.py /path/to/run/next --out new_folder
Run extract_strata.py with the same output folder to complete the inputs for replay.py.
"""

from pathlib import Path
import argparse
import numpy as np
import pandas as pd

MODELS = ("Point", "Multi", "Binary", "Rec", "Full", "Full_two", "Full_four", "Bal", "PD")
QUOTAS = (0.01, 0.02, 0.05, 0.10, 0.15, 0.20)


def grid_metrics(xs, ys, model, domain):
    """xs are all domain scores; ys are positive cell scores (one per unique cell).
    Compute pair concordance and the weighted precision at all distinct positive scores.
    Inputs xs are sorted in place and never backed by the original score file.
    """
    n = len(xs)
    p = len(ys)
    m = n - p
    assert 0 < p < n and np.isfinite(xs).all()
    xs.sort()
    vals, cnt = np.unique(ys, return_counts=True)
    pp = np.cumsum(cnt, dtype=np.int64)
    # Entries lower than or tied at each positive score. Negatives are the remainder.
    below = xs.searchsorted(vals, "left")
    end = xs.searchsorted(vals, "right")
    tied = end - below
    assert np.all(tied >= cnt)
    neg_lower = below - (pp - cnt)
    neg_tied = tied - cnt
    assert np.all(neg_lower >= 0) and np.all(neg_lower + neg_tied <= m)
    # Double the pair count to retain exact integer numerators including half-ties.
    wins2 = cnt * (2 * neg_lower + neg_tied)
    prec = (p - pp + cnt) / (n - below)
    weighted = cnt * prec
    auc = wins2.sum() / (2 * p * m)
    ap = weighted.sum() / p
    # Bin contributions only AFTER exact pair and AP calculations, for a small replay file.
    # Each tied positive group stays in one bin, assigned by the end of its threshold.
    block = ((n - below - 1) * 100 // n).astype("i4")
    data = pd.DataFrame(
        dict(
            score_percentile_from_top=block + 1,
            recorded=cnt,
            concordance_x2=wins2,
            sum_precision=weighted,
        )
    )
    agg = data.groupby("score_percentile_from_top", as_index=False).sum()
    agg.insert(0, "domain", domain)
    agg.insert(1, "model", model)
    agg.insert(2, "eligible", n)
    assert agg.recorded.sum() == p and agg.concordance_x2.sum() == wins2.sum()
    cuts = []
    ys.sort()
    for q in QUOTAS:
        count = q * n
        val = xs[n - int(np.ceil(count))]
        gt = n - xs.searchsorted(val, "right")
        tie = n - xs.searchsorted(val, "left") - gt
        pos_gt = p - ys.searchsorted(val, "right")
        pos_eq = p - ys.searchsorted(val, "left") - pos_gt
        frac = (count - gt) / tie
        assert 0 <= frac <= 1 and 0 <= pos_eq <= tie and pos_gt <= gt
        cuts.append(
            dict(
                domain=domain,
                model=model,
                top_fraction=q,
                threshold=float(val),
                higher=gt,
                tied=tie,
                recorded_higher=pos_gt,
                recorded_tied=pos_eq,
            )
        )
        if q == 0.10:
            hit = pos_gt + pos_eq * frac
            print(
                domain,
                model,
                "ROC AUC, AP, recall@10%, precision@10%",
                *(round(v, 6) for v in (auc, ap, hit / p, hit / count)),
                flush=True,
            )
    return agg, cuts


def records(n, out):
    c = n / "cache"
    r = n / "results"
    ids = np.load(c / "ids_500.npy", mmap_mode="r")
    size = len(ids)
    assert size == 42063900 and (ids[1:] > ids[:-1]).all()
    t = pd.read_parquet(c / "test_500.parquet", columns=["ix", "gid", "e", "a", "v", "deep20"])
    assert (t.a > 0).all() and (t.v > 0).all() and (t.deep20 >= 0).all()
    ix = t.ix.to_numpy()
    e = t.e.to_numpy()
    assert np.array_equal(ids[ix], t.gid)
    wet_ix = np.unique(ix)
    assert len(wet_ix) == 1667097
    train = pd.read_parquet(c / "train_500.parquet", columns=["ix"]).ix.to_numpy()
    new = np.ones(size, bool)
    new[train] = False
    assert (~new).sum() == len(train) == 2126103
    new_ix = wet_ix[new[wet_ix]]
    test = pd.read_csv(n / "qa/test_ids.csv").sort_values("e")
    cl = pd.read_csv(r / "stats/event_clusters.csv").set_index("event_id").loc[test.event_id]
    assert len(cl) == 550 and np.array_equal(test.e, np.arange(550)) and np.unique(e).size == 550
    assert cl.basin.notna().all()
    old = pd.read_csv(r / "primary/cut.csv", float_precision="round_trip")
    old = old.loc[old.budget == 0.10].set_index(["quota", "model"])
    compare = pd.read_parquet(r / "primary/paired_events.parquet")
    compare = (
        compare.loc[compare.budget == 0.10]
        .set_index(["scope", "target", "model", "event_id"])
        .sort_index()
    )
    group = []
    cuts = []
    events = []
    for model in MODELS:
        x = np.load(c / "scores" / (model + ".npy"), mmap_mode="r")
        assert len(x) == size and x.dtype == np.float32
        for domain, positive in [("all", wet_ix), ("unseen", new_ix)]:
            # np.array copies into writable memory before sorting.
            z, a = grid_metrics(
                np.array(x) if domain == "all" else np.array(x[new]),
                np.array(x[positive]),
                model,
                domain,
            )
            group.append(z)
            cuts.extend(a)
            row = next(k for k in a if k["top_fraction"] == 0.1)
            xcut = np.float32(row["threshold"])
            denom = len(x) if domain == "all" else new.sum()
            tie_fraction = (0.1 * denom - row["higher"]) / row["tied"]
            ct = old.loc[domain, model]
            assert xcut == np.float32(ct.threshold) and abs(tie_fraction - ct.tie_fraction) < 1e-7
            assert row["higher"] == ct.above_n500 and row["tied"] == ct.ties_n500
            keep = 1.0 if domain == "all" else new[ix].astype("f8")
            pred = x[ix]
            selected = (pred > xcut).astype("f8")
            selected[pred == xcut] = tie_fraction
            scope = "all" if domain == "all" else "unseen_local"
            for target, col in [("area", "a"), ("volume", "v"), ("native", "deep20")]:
                w = t[col].to_numpy() * keep
                total = np.bincount(e, weights=w, minlength=550)
                within = np.bincount(e, weights=w * selected, minlength=550)
                event_pct = 100 * within / np.where(total > 0, total, np.nan)
                verify = compare.loc[(scope, target, model)].loc[cl.index]
                assert np.allclose(total, verify.den, rtol=1e-10, atol=1e-5)
                assert np.allclose(event_pct, verify.capture, rtol=0, atol=1e-7, equal_nan=True)
                events.append(
                    pd.DataFrame(
                        dict(
                            event_id=cl.index,
                            basin=cl.basin.to_numpy(),
                            former_diagnostic=cl.diagnosed10.to_numpy(),
                            domain=domain,
                            model=model,
                            target=target,
                            total=total,
                            within_top10=within,
                        )
                    )
                )
        del x
    pd.concat(group, ignore_index=True).to_csv(out / "rank_contributions.csv", index=False)
    pd.DataFrame(cuts).to_csv(out / "rank_thresholds.csv", index=False)
    pd.concat(events, ignore_index=True).to_csv(
        out / "event_amounts.csv.gz",
        index=False,
        compression={"method": "gzip", "compresslevel": 7, "mtime": 1},
    )
    print("Compared all nine maps, cutoffs, event denominators and captures to original outputs.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--out", type=Path, default=Path("extract"))
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    records(args.root, args.out)
