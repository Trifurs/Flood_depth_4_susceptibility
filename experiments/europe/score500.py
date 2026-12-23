"""Primary 500 m scores, original outcomes, new common pixel outcome, local/global quotas and exposure.
Run from N after model batches. All event-level percentages have paired denominators.
"""

from settings import C, Q, R, load, seeds, src, stamp
import numpy as np
import pandas as pd
from evaluate import cutoffs, choose
from labels_extra import damage
import sys
from scipy.stats import spearmanr

D = R / "primary"
D.mkdir(exist_ok=True)
S = C / "scores"
S.mkdir(exist_ok=True)
steps = {
    "core": [
        "Rec",
        "Full_four",
        "Full",
        "Bal",
        "Bal_four",
        "Binary",
        "PD",
        "Dhat",
        "HistF",
        "HistD",
        "HistCell",
        "HistFD",
    ],
    "two": ["Full_two"],
    "point": ["Point", "PA", "PAD", "Damage", "Twa", "Twv", "Thr"],
    "weight": ["Rec_w", "Bal_w", "Full_w", "Binary_w"],
    "code": ["After", "Median", "AfterMedian", "AfterTwo"],
    "extra": ["Multi", "Poisson"],
    "lag": ["Hybrid", "HybridRec", "HybridPF"],
    "pre": ["PreRec", "PreBal", "PreFull"],
}
dep = lambda d: np.expm1(d.clip(0, 4))
freq = lambda f: np.exp(f.clip(0, 4.5))


def head(sd, k):
    tag = "pred_500_" if k in ["P", "F", "D", "D4", "D2"] else "more_"
    path = C / (f"{tag}{sd}_{k}.npy" if tag.startswith("pred") else f"{tag}{k}_{sd}.npy")
    return np.load(path, mmap_mode="r")


def score(key):
    return np.load(S / (key + ".npy"), mmap_mode="r")


def combine(key, j):
    def get(k):
        return head(j, k)

    if key in ["Point", "Multi", "Poisson", "Twa", "Twv", "Thr"]:
        return get(key)
    if key.startswith("Hybrid"):
        suff = "0" if key == "HybridPF" else ""
        z = get("LagP" + suff) * freq(get("LagF" + suff))
        return z * dep(get("LagD")) if key == "Hybrid" else z
    if key.endswith("_w") or key.startswith("Pre"):
        kk = lambda k: get(k + "w" if key.endswith("_w") else "Pre" + k)
        if key == "Binary_w":
            return kk("P")
        r = kk("P") * freq(kk("F"))
        if "Rec" in key:
            return r
        d = dep(kk("D"))
        return r * np.sqrt(d.clip(min=1.0e-6)) if "Bal" in key else r * d
    if key == "Dhat":
        return dep(get("D"))
    if key == "PD":
        return get("P") * dep(get("D"))
    if key in ["PA", "PAD", "Damage"]:
        base = get("P") * (np.expm1(get("A").clip(0, 9.5)) / 100)
        if key == "PA":
            return base
        d = dep(get("D"))
        return base * d if key == "PAD" else base * damage(d)
    h = {
        "After": "after",
        "Median": "med",
        "AfterMedian": "aftermed",
        "AfterTwo": "after2",
        "Full_two": "D2",
    }[key]
    return get("P") * freq(get("F")) * dep(get(h))


def assemble(key):
    dest = S / (key + ".npy")
    if dest.exists():
        return
    if key in steps["core"][:6]:
        v = pd.read_parquet(R / "scores_500.parquet", columns=[key])[key].to_numpy()
    elif key.startswith("Hist"):
        tr = pd.read_parquet(C / "train_500.parquet")
        v = np.zeros(len(load(500, "ids")), "f4")
        v[tr.ix] = {
            "HistD": tr.depth,
            "HistF": tr.freq,
            "HistFD": tr.freq * tr.depth,
            "HistCell": tr.v / 250000.0,
        }[key]
    else:
        v = np.zeros(len(load(500, "ids")), "f8")
        for sd in seeds:
            v += combine(key, sd).astype("f8") / len(seeds)
        v = v.astype("f4")
    assert np.isfinite(v).all() and v.min() >= 0
    tmp = dest.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.save(f, v)
    tmp.replace(dest)
    stamp("assembled", key)


def load_test():
    t = pd.read_parquet(C / "test_500.parquet", columns=["e", "ix", "a", "v", "cell_v", "deep20"])
    ix = t.ix.to_numpy()
    e = t.e.to_numpy()
    a = t.a.to_numpy()
    v = t.v.to_numpy()
    d = v / a
    for h in [0.5, 1, 1.5, 2]:
        d[np.abs(d - h) < 1e-12] = h
    ex = load(500, "exposure")
    pop = ex[:, 0]
    built = np.clip(ex[ix, 1] / 250000.0, 0.0, 1.0)
    dmg = a * damage(d)
    metrics = dict(
        area=a,
        volume=v,
        cell=t.cell_v.to_numpy(),
        native=t.deep20.to_numpy(),
        damage=dmg,
        pop=a * pop[ix] * (d >= 1) / 250000.0,
        built=dmg * built,
        h05=v * (d >= 0.5),
        h15=v * (d >= 1.5),
        h20=v * (d >= 2.0),
    )
    seen = np.zeros(len(pop), "u1")
    seen[pd.read_parquet(C / "train_500.parquet", columns=["ix"]).ix.values] = 1
    return ix, e, metrics, pop, seen


def analyze(keys):
    ix, e, measures, pop, seen = load_test()
    ids = pd.read_csv(Q / "test_ids.csv").event_id
    base = load(500, "ns")
    zones = {"all": base, "unseen": 1 - seen, "seen": seen}
    den = {
        zone: {
            k: np.bincount(e, weights=v * w[ix], minlength=len(ids)) for k, v in measures.items()
        }
        for zone, w in zones.items()
    }
    for key in keys:
        dest = D / f"events_{key}.parquet"
        if dest.exists():
            continue
        x = score(key)
        rows = []
        ev = []
        bounds = []
        for mask, w in zones.items():
            budgets = [0.01, 0.02, 0.05, 0.1, 0.15, 0.2] if mask == "all" else [0.1]
            for ct in cutoffs(x, w, budgets):
                b = ct["budget"]
                bounds.append(dict(model=key, quota=mask, **ct))
                got = choose(x[ix], ct)
                totalpop = 0.0
                nsel = 0.0
                nseen = 0.0
                for j in range(0, len(x), 2000000):
                    s = slice(j, j + 2000000)
                    take = choose(x[s], ct) * w[s]
                    totalpop += (pop[s] * take).sum()
                    nsel += take.sum()
                    nseen += (take * seen[s]).sum()
                assert np.isclose(nsel, ct["selected_km2"] * 4, atol=0.0001, rtol=0)
                for zone in ["all", "unseen", "seen"] if mask == "all" and b == 0.1 else [mask]:
                    scope = (
                        "all"
                        if zone == "all"
                        else zone + ("_global" if mask == "all" else "_local")
                    )
                    take = got * zones[zone][ix]
                    for name, vals in measures.items():
                        if name.startswith("h") and (scope != "all" or b != 0.1):
                            continue
                        q = den[zone][name]
                        ok = q > 0
                        u = np.bincount(e, weights=vals * take, minlength=len(ids))
                        cap = 100 * u / np.where(ok, q, np.nan)
                        assert np.nanmax(cap) < 100.000001
                        zone_n = (
                            nsel if zone == "all" else (nseen if zone == "seen" else nsel - nseen)
                        )
                        rows.append(
                            dict(
                                model=key,
                                scope=scope,
                                budget=b,
                                target=name,
                                n=int(ok.sum()),
                                macro=np.nanmean(cap),
                                pooled=100 * u.sum() / q.sum(),
                                total=q.sum(),
                                selected_km2=zone_n / 4,
                                budget_population=totalpop,
                            )
                        )
                        ev.append(
                            pd.DataFrame(
                                dict(
                                    event_id=ids,
                                    model=key,
                                    scope=scope,
                                    budget=b,
                                    target=name,
                                    den=q,
                                    capture=cap,
                                )
                            )
                        )
        pd.DataFrame(rows).to_csv(D / f"summary_{key}.csv", index=False)
        pd.DataFrame(bounds).to_csv(D / f"cut_{key}.csv", index=False)
        tmp = dest.with_suffix(".stage")
        pd.concat(ev).to_parquet(tmp, index=False, compression="zstd")
        tmp.replace(dest)
        stamp("evaluated", key)


def merge():
    valid = [k for k in sum(steps.values(), []) if (D / f"events_{k}.parquet").exists()]
    for prefix in ["summary", "cut"]:
        z = pd.concat([pd.read_csv(D / f"{prefix}_{k}.csv") for k in valid], ignore_index=True)
        z.to_csv(D / (prefix + ".csv"), index=False)
    df = pd.concat([pd.read_parquet(D / f"events_{k}.parquet") for k in valid])
    assert not df.duplicated(["event_id", "scope", "budget", "target", "model"]).any()
    df.to_parquet(D / "paired_events.parquet", index=False, compression="zstd")
    stamp("available", valid)


def grouped_errors():
    d = pd.read_parquet(C / "devrows.parquet")
    md = float(np.median(d.v / d.a))
    tr = pd.read_parquet(C / "train_500.parquet")
    t = pd.read_parquet(C / "test_500.parquet", columns=["ix", "v", "a"])
    seen = load(500, "dist_wet") == 0
    slope = (
        np.load(C / "slope_deg.npy")
        if (C / "slope_deg.npy").exists()
        else pd.read_parquet(src[500], columns=["slope_deg"]).slope_deg.to_numpy()
    )
    rows = []
    for unit, tt in [("record", t), ("cell", t.groupby("ix")[["a", "v"]].sum().reset_index())]:
        h = (tt.v / tt.a).to_numpy()
        ix = tt.ix.to_numpy()
        pr = score("Dhat")[ix]
        flat = (slope[ix] < 2.0) & (~seen[ix])
        if unit == "cell":
            np.savez(C / "errors.npz", depth=h, pred=pr, ix=ix, flat=flat)
        for what, mask in [
            ("all", h > 0),
            ("unseen", ~seen[ix]),
            ("seen", seen[ix]),
            ("flat_unseen", flat),
            ("deep", h >= 1),
        ]:
            for k, v in [
                ("Dhat", pr),
                ("median", np.full(len(ix), md if unit == "record" else np.median(tr.depth))),
            ]:
                er = v[mask] - h[mask]
                rows.append(
                    dict(
                        unit=unit,
                        subset=what,
                        score=k,
                        n=len(er),
                        mae=np.abs(er).mean(),
                        rmse=np.sqrt((er**2).mean()),
                        bias=er.mean(),
                        rho=spearmanr(h[mask], v[mask]).statistic if k == "Dhat" else np.nan,
                        median_dev=md if unit == "record" else np.median(tr.depth),
                    )
                )
    pd.DataFrame(rows).to_csv(D / "depth_errors.csv", index=False)


if __name__ == "__main__":
    for stage in sys.argv[1:]:
        if stage == "merge":
            merge()
            continue
        if stage == "errors":
            grouped_errors()
            continue
        for k in steps[stage]:
            assemble(k)
        analyze(steps[stage])
