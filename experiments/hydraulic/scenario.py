"""500 m paired hydraulic Tweedie models with out-of-basin prediction.

All projected native wet contributions enter the physical test outcomes.
Training labels divide each by non-permanent area. The same sampled background
and predictors are used in both fits and the same full validation fold is ranked.
"""

from pathlib import Path
import argparse
import hashlib
import json
import gc
import time
import sys
import numpy as np
import pandas as pd
import xgboost as xgb
from transfer import HERE, BASE, load, union, exact, WEIGHTS, VARS, METRICS, CELL

CELLAREA = 250000.0
NAMES = METRICS + CELL
OUTCOMES = (
    NAMES
    + tuple("rp100_" + n for n in NAMES)
    + tuple(f"rp{r}_" + n for r in (10, 500) for n in METRICS)
)
DEFAULTX = BASE / "next/cache/X_500.npy"
DEFAULTDIR = HERE / "cv"
PARAMS = dict(
    objective="reg:tweedie",
    tweedie_variance_power=1.5,
    max_depth=5,
    eta=0.06,
    subsample=0.85,
    colsample_bytree=0.85,
    reg_lambda=1.0,
    min_child_weight=5,
    tree_method="hist",
    max_bin=256,
    device="cpu",
)


def log(*s):
    print(time.strftime("%H:%M:%S"), *s, flush=True)


def digest(x):
    if isinstance(x, Path):
        with open(x, "rb") as f:
            return hashlib.file_digest(f, "sha256").hexdigest()
    return hashlib.sha256(np.ascontiguousarray(x).view("u1")).hexdigest()


def prepare(raw, folder, kind):
    folder.mkdir(exist_ok=True, parents=True)
    nbase = HERE / "native"
    basins = pd.read_csv(nbase / "basins.csv")
    l5 = np.load(nbase / "l5_indices.npy", mmap_mode="r")
    ok = np.load(nbase / "complete_coverage.npy")
    pix = load("ids_500.npy")
    assert len(ok) == len(pix) == len(l5)
    qa = dict(
        base=len(ok),
        outside_or_partial=int(np.count_nonzero(~ok)),
        inside_without_basin=int(np.count_nonzero(ok & (l5 == 0))),
    )
    ok &= l5 > 0
    pw = pd.read_parquet(raw / "permanent_water.parquet", use_threads=False)
    wp = exact(pix, pw.gid.to_numpy())
    full = pw.pw.to_numpy() >= CELLAREA - 1e-4
    qa["mapped_permanent_only"] = int(np.count_nonzero(ok[wp[full]]))
    ok[wp[full]] = False
    qa["eligible"] = int(ok.sum())
    assert sum(v for k, v in qa.items() if k != "base") == qa["base"]
    # Descending-size greedy allocation, groups never split between folds.
    basins["complete_n"] = np.bincount(l5[ok], minlength=len(basins) + 1)[1:]
    sizes = basins.groupby("MAIN_BAS").complete_n.sum().reset_index()
    sizes = sizes[sizes.complete_n > 0].sort_values(
        ["complete_n", "MAIN_BAS"], ascending=[False, True]
    )
    allocation = {}
    count = np.zeros(5, "i8")
    for x in sizes.itertuples():
        f = int(count.argmin())
        count[f] += x.complete_n
        allocation[x.MAIN_BAS] = f + 1
    basins["fold"] = basins.MAIN_BAS.map(allocation).fillna(0).astype(int)
    basins.to_csv(folder / "basins_folds.csv", index=False)
    folds = np.r_[np.uint8(0), basins.fold.to_numpy("u1")][l5]
    folds[~ok] = 0
    np.testing.assert_array_equal(np.bincount(folds)[1:], count)
    qa["main_basins"] = len(allocation)
    qa["l5_basins"] = int((basins.complete_n > 0).sum())
    np.save(folder / "fold_500.npy", folds)
    gu = union(raw)
    qa["union_before_masks"] = len(gu)
    gi = exact(pix, gu)
    wet = ok[gi]
    area = CELLAREA - pw.set_index("gid").pw.reindex(gu, fill_value=0).to_numpy()
    assert np.all(area[wet] > 0)
    del pw, wp, full
    y = np.zeros((len(gu), len(OUTCOMES)), "f8")
    for rp, w in WEIGHTS.items():
        d = pd.read_parquet(raw / f"rp{rp}_500m.parquet", columns=["gid", *VARS], use_threads=False)
        ix = exact(gu, d.gid.to_numpy())
        val = d[list(VARS)].to_numpy()
        assert np.all(val[:, 0] <= area[ix] + 1e-3)
        mean = val[:, 1] / val[:, 0]
        y[ix, :5] += w * val
        for k in range(1, 4):
            y[ix, 4 + k] += w * val[:, 1] * (mean >= k)
        if rp == 100:
            y[ix, 8:13] = val
            for k in range(1, 4):
                y[ix, 12 + k] = val[:, 1] * (mean >= k)
        elif rp == 10:
            y[ix, 16:21] = val
        else:
            y[ix, 21:26] = val
        del d, ix, val
    qa["wet_union_outside_rp100"] = int(np.count_nonzero(wet & (y[:, 8] == 0)))
    qa["training_target"] = kind
    if kind == "rp100":
        wet &= y[:, 8] > 0
    qa["eligible_union_wet"] = int(wet.sum())
    qa["eligible_without_simulated_wet"] = qa["eligible"] - qa["eligible_union_wet"]
    y = y[wet]
    idx = gi[wet].astype("i4")
    nonpw = area[wet]
    labels = (1000 * y[:, :2] if kind == "integral" else 100 * y[:, 8:10]) / nonpw[:, None]
    assert (labels > 0).all() and labels[:, 0].max() < 100.001 and labels[:, 1].max() < 2000.01
    qa["wet_min_nonpw_m2"] = float(nonpw.min())
    qa["wet_min_integrated_area_m2"] = float(y[:, 0].min())
    np.save(folder / "wet_positions.npy", idx)
    np.save(folder / "response.npy", y)
    np.save(folder / "target.npy", labels.astype("f4"))
    qa["fold_sizes"] = count.tolist()
    qa["fold_wet_sizes"] = np.bincount(folds[idx])[1:].tolist()
    qa["return_period_weights"] = WEIGHTS
    qa["fold_hash"] = digest(folds)
    qa["labels_hash"] = digest(labels.astype("f4"))
    (folder / "support.json").write_text(json.dumps(qa, indent=2))
    log(qa)


def index_rows(path, indices, out):
    # Read ordered chunks. Closing the mapping lets the OS release older pages.
    assert np.all(np.diff(indices) > 0)
    last = 0
    for stop in range(3000000, 42063900 + 3000000, 3000000):
        end = np.searchsorted(indices, stop)
        if end > last:
            mat = np.load(path, mmap_mode="r")
            out[last:end] = mat[indices[last:end]]
            del mat
            last = end
    assert last == len(indices) and np.isfinite(out).all()


def pick(score, q=0.1):
    # Equal 500 m cells. Split ties with the same selection fraction.
    assert np.isfinite(score).all() and score.min() >= 0
    target = q * len(score)
    k = len(score) - int(np.ceil(target))
    cut = np.partition(score, k)[k]
    use = score > cut
    eq = score == cut
    frac = (target - use.sum()) / eq.sum()
    sel = use.astype("f8")
    sel[eq] = frac
    assert abs(sel.sum() - target) < 1.0e-5 and -0.00001 <= frac <= 1.00001
    return sel, float(cut), float(frac), int(eq.sum())


class Timer(xgb.callback.TrainingCallback):
    def __init__(self, t0):
        self.t0 = t0

    def after_iteration(self, model, epoch, evals_log):
        if epoch in (9, 49, 99, 199, 299):
            log("trees", epoch + 1, "seconds", round(time.monotonic() - self.t0, 1))
        return False


def run(args, f, seed):
    folder = args.out
    modeldir = folder / "models"
    modeldir.mkdir(exist_ok=True)
    saved = folder / f"fold{f}_seed{seed}.csv"
    if saved.exists():
        log("already complete", saved.name)
        return
    folds = np.load(folder / "fold_500.npy", mmap_mode="r")
    idx = np.load(folder / "wet_positions.npy", mmap_mode="r")
    labels = np.load(folder / "target.npy", mmap_mode="r")
    yf = np.load(folder / "response.npy", mmap_mode="r")
    assert len(labels) == len(idx) == len(yf)
    test = np.flatnonzero(folds == f).astype("i4")
    testwet = folds[idx] == f
    trainwet = idx[~testwet]
    dry = (folds > 0) & (folds != f)
    dry[idx] = False
    candidates = np.flatnonzero(dry).astype("i4")
    seed_bg = seed + 77 * (f - 1)
    neg = np.random.default_rng(seed_bg).choice(candidates, len(trainwet), replace=False)
    neg.sort()
    assert (folds[trainwet] != f).all() and (folds[neg] != f).all() and dry[neg].all()
    n = len(trainwet)
    settings = dict(
        fold=f,
        seed=seed,
        n_train_wet=n,
        n_train_background=len(neg),
        n_background_candidates=len(candidates),
        n_test=len(test),
        n_test_wet=int(testwet.sum()),
        seed_background=seed_bg,
        background_sha256=digest(neg),
        wet_sha256=digest(trainwet),
        heldout_sha256=digest(test),
    )
    log("train", f, seed, "n=", n, "test", len(test), "threads", args.threads)
    del dry, candidates
    target = labels[~testwet]
    obs = yf[testwet]
    wet_eval = exact(test, idx[testwet])
    l5 = np.load(HERE / "native/l5_indices.npy", mmap_mode="r")[idx[testwet]]
    assert l5.min() > 0
    wetgroups = np.unique(l5)
    by_basin = []
    pred = np.empty(len(test), dtype="f4")
    records = []
    dm = None
    for j, key in enumerate(("area", "volume")):
        p = modeldir / f"fold{f}_seed{seed}_{key}.ubj"
        if p.exists():
            model = xgb.Booster()
            model.load_model(p)
            model.set_param({"nthread": args.threads})
        else:
            if dm is None:
                t = time.monotonic()
                X = np.empty((2 * n, np.load(args.features, mmap_mode="r").shape[1]), "f4")
                index_rows(args.features, trainwet, X[:n])
                index_rows(args.features, neg, X[n:])
                log("array", round(time.monotonic() - t, 1))
                dm = xgb.QuantileDMatrix(X, max_bin=256, nthread=args.threads)
                del X
                gc.collect()
                log("matrix ready", round(time.monotonic() - t, 1))
            dm.set_label(np.r_[target[:, j], np.zeros(n, "f4")])
            t = time.monotonic()
            model = xgb.train(
                dict(PARAMS, seed=seed, nthread=args.threads),
                dm,
                num_boost_round=300,
                callbacks=[Timer(t)],
                verbose_eval=False,
            )
            tmp = p.with_name(p.stem + "_part.ubj")
            model.save_model(tmp)
            tmp.replace(p)
            log("fit", f, seed, key, round(time.monotonic() - t, 1))
        assert model.num_boosted_rounds() == 300
        t = time.monotonic()
        for first in range(0, len(test), 420000):
            sel = slice(first, first + 420000)
            X = np.load(args.features, mmap_mode="r")
            xx = X[test[sel]]
            del X
            pred[sel] = model.inplace_predict(xx)
            del xx
        use, cut, frac, ties = pick(pred)
        order = np.sort(pred)
        left = np.searchsorted(order, pred[wet_eval], "left")
        right = np.searchsorted(order, pred[wet_eval], "right")
        nw = len(wet_eval)
        auc = ((left + right + 1).sum() / 2 - nw * (nw + 1) / 2) / (nw * (len(test) - nw))
        del order, left, right
        joint = obs * use[wet_eval, None]
        records.extend(
            dict(
                **settings,
                model=key,
                budget=0.1,
                threshold=cut,
                tie_fraction=frac,
                ties=ties,
                auc_wet=auc,
                metric=outcome,
                denominator=obs[:, k].sum(),
                captured=joint[:, k].sum(),
                capture_pct=100 * joint[:, k].sum() / obs[:, k].sum(),
            )
            for k, outcome in enumerate(OUTCOMES)
            if args.target == "integral" or 8 <= k < 16
        )
        for k, metric in enumerate(OUTCOMES):
            if args.target == "rp100" and not 8 <= k < 16:
                continue
            by_basin.append(
                pd.DataFrame(
                    dict(
                        fold=f,
                        seed=seed,
                        model=key,
                        index=wetgroups,
                        metric=metric,
                        denominator=np.bincount(l5, obs[:, k])[wetgroups],
                        captured=np.bincount(l5, joint[:, k])[wetgroups],
                    )
                )
            )
        log(
            "predict",
            f,
            seed,
            key,
            round(time.monotonic() - t, 1),
            "s",
            np.round(100 * joint.sum(axis=0) / obs.sum(axis=0), 3),
        )
        del model, joint, use
    pd.concat(by_basin, ignore_index=True).to_parquet(
        saved.with_suffix(".parquet"), index=False, compression="zstd"
    )
    pd.DataFrame(records).to_csv(saved.with_suffix(".part"), index=False)
    saved.with_suffix(".part").replace(saved)
    del dm
    gc.collect()


def report(folder):
    files = sorted(folder.glob("fold*_seed*.csv"))
    if not files:
        return
    d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    d.to_csv(folder / "by_fold.csv", index=False)
    k = ["fold", "seed", "metric"]
    pair = d[d.model == "volume"].merge(
        d[d.model == "area"], on=k, suffixes=["_volume", "_area"], validate="one_to_one"
    )
    for v in ("denominator", "background_sha256", "heldout_sha256", "wet_sha256"):
        assert (pair[v + "_volume"] == pair[v + "_area"]).all()
    pair["delta_pp"] = pair.capture_pct_volume - pair.capture_pct_area
    cols = k + [
        "capture_pct_area",
        "capture_pct_volume",
        "delta_pp",
        "n_test_area",
        "n_test_wet_area",
        "n_train_wet_area",
    ]
    pair[cols].to_csv(folder / "paired.csv", index=False)
    groups = []
    for metric, g in pair.groupby("metric"):
        groups.append(
            dict(
                metric=metric,
                folds=g.fold.nunique(),
                seeds=g.seed.nunique(),
                pairs=len(g),
                area_pct=g.capture_pct_area.mean(),
                volume_pct=g.capture_pct_volume.mean(),
                mean_delta_pp=g.delta_pp.mean(),
                min_fold_seed_delta_pp=g.delta_pp.min(),
                max_fold_seed_delta_pp=g.delta_pp.max(),
                positive_fold_seeds=(g.delta_pp > 0).sum(),
                pooled_delta_pp=100
                * (g.captured_volume - g.captured_area).sum()
                / g.denominator_area.sum(),
            )
        )
    pd.DataFrame(groups).to_csv(folder / "summary.csv", index=False)
    log(
        pd.DataFrame(groups)[["metric", "pairs", "area_pct", "volume_pct", "mean_delta_pp"]]
        .round(3)
        .to_string(index=False)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--features", type=Path, default=DEFAULTX)
    p.add_argument("--out", type=Path, default=DEFAULTDIR)
    p.add_argument("--raw", type=Path, default=HERE / "polygon")
    p.add_argument("--target", choices=("integral", "rp100"), default="integral")
    p.add_argument("--threads", type=int, default=3)
    p.add_argument(
        "--boost-after",
        type=Path,
        help="Use five threads once this marker from the main run exists",
    )
    p.add_argument("--seeds", type=int, nargs="+", default=[17, 43, 71])
    p.add_argument("--folds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    p.add_argument("--prepare-only", action="store_true")
    p.add_argument("--report-only", action="store_true")
    args = p.parse_args()
    if args.report_only:
        report(args.out)
        sys.exit()
    if not all(
        (args.out / k).exists()
        for k in ["support.json", "fold_500.npy", "wet_positions.npy", "response.npy", "target.npy"]
    ):
        prepare(args.raw, args.out, args.target)
    assert json.loads((args.out / "support.json").read_text())["training_target"] == args.target
    if args.prepare_only:
        sys.exit()
    params = dict(
        params=PARAMS,
        trees=300,
        xgboost=xgb.__version__,
        features=str(args.features),
        sha256=digest(args.features),
        folds=digest(args.out / "fold_500.npy"),
        targets=digest(args.out / "target.npy"),
    )
    p = args.out / "config.json"
    if p.exists():
        assert json.loads(p.read_text()) == params
    else:
        p.write_text(json.dumps(params, indent=2))
    for seed in args.seeds:
        for f in args.folds:
            if args.boost_after is not None and args.boost_after.exists():
                args.threads = 5
            run(args, f, seed)
            report(args.out)
