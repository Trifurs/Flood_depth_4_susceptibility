"""Give recorded development cells priority, then rank the rest by model score.

From run/next, run python -B code/hybrid.py once the 500 m and
1 km score tables exist. The 2 and 5 km diagnostics need no model output.
Use --scales 1000 for a single-scale run, then rerun without flags to merge.
"""

import argparse
import gc
import os

for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[v] = "1"

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from settings import C, R, load, scales, stamp
from evaluate import Test, choose, cutoffs

OUT = R / "hybrid"
BUDGET = 0.10
MODELS = ("Rec", "Full_four", "Full")
TARGETS = {"native_deep": "native_deep_m3", "area": "area_m2"}
HIGHEST = np.finfo("f4").max


def read_model(m, key, x, w):
    """Read the exact score, never the model's original whole-domain selection."""
    file = pq.ParquetFile(R / f"scores_{m}.parquet")
    ids = load(m, "ids")
    assert file.metadata.num_rows == len(ids) == len(x) == len(w)
    i = 0
    for batch in file.iter_batches(
        batch_size=500_000, columns=["gid", "n500", key], use_threads=False
    ):
        sl = slice(i, i + len(batch))
        assert np.array_equal(ids[sl], batch.column("gid").to_numpy())
        assert np.array_equal(w[sl], batch.column("n500").to_numpy())
        values = batch.column(key).to_numpy()
        assert values.dtype == np.float32 and np.isfinite(values).all()
        assert values.min() >= 0 and values.max() < HIGHEST
        x[sl] = values
        i += len(batch)
    assert i == len(x)
    x[x == 0] = 0  # Give any signed zero the same bit representation.


def percent(part, total):
    positive = total > 0
    assert np.all(part >= 0) and np.all(part <= total * (1 + 1e-10) + 1e-6)
    return np.divide(part, total, out=np.full(len(total), np.nan), where=positive).clip(0, 1) * 100


def partition_test(test, seen):
    """Keep separate event denominators for all cells and unrecorded cells."""
    result = {}
    for den, rate, val, total in test.y["all"]:
        name = rate.removesuffix("_pct")
        if name not in TARGETS:
            continue
        assert den == TARGETS[name]
        new = np.bincount(test.e[~seen], weights=val[~seen], minlength=len(test.ids))
        recorded = np.bincount(test.e[seen], weights=val[seen], minlength=len(test.ids))
        np.testing.assert_allclose(new + recorded, total, atol=1e-6, rtol=1e-10)
        result[name] = val, total, new
    assert set(result) == set(TARGETS)
    return result


def evaluate(test, targets, seen, x, ct, key, base, has_remainder):
    cols = ["event_id", "scale_m", "score", "budget"]
    for name, den in TARGETS.items():
        cols.extend([den, name + "_pct"])
    frame = test.calc("all", x, key, ct)[cols].copy()
    weights = choose(x[test.ix], ct)
    for name, (val, total, new) in targets.items():
        pct = name + "_pct"
        v = weights * val
        a = np.bincount(test.e[seen], weights=v[seen], minlength=len(total))
        b = np.bincount(test.e[~seen], weights=v[~seen], minlength=len(total))
        np.testing.assert_allclose(
            frame[pct], percent(a + b, total), atol=1e-7, rtol=0, equal_nan=True
        )
        frame[pct] = frame[pct].clip(0, 100)
        frame["recorded_" + name + "_pp"] = percent(a, total)
        inc = "unrecorded_" + name + "_pp"
        frame[inc] = percent(b, total)
        if not has_remainder:
            assert (b == 0).all()
            continue
        extra = "unrecorded_" + pct
        frame["unrecorded_" + TARGETS[name]] = new
        frame[extra] = percent(b, new)
        ref = frame if base is None else base
        gain = frame[pct] - ref[pct]
        frame["gain_" + name + "_pp"] = gain
        frame["unrecorded_gain_" + name + "_pp"] = frame[extra] - ref[extra]
        np.testing.assert_allclose(gain, frame[inc] - ref[inc], atol=1e-7, rtol=0, equal_nan=True)
        if base is None:
            np.testing.assert_allclose(
                frame[extra][new > 0], ct["tie_fraction"] * 100, atol=1e-7, rtol=0
            )
    return frame


def run_scale(m):
    w = load(m, "ns")
    tr = pd.read_parquet(C / f"train_{m}.parquet", columns=["ix", "depth"], use_threads=False)
    ix = tr.ix.to_numpy()
    assert (np.diff(ix) > 0).all() and ix[0] >= 0 and ix[-1] < len(w)
    n = int(w.sum(dtype="i8"))
    known = int(w[ix].sum(dtype="i8"))
    assert n == 42_063_900 and w.min() > 0
    goal = BUDGET * n
    extra = max(0, goal - known)
    assert (extra > 0) == (m in (500, 1000))
    x = np.zeros(len(w), dtype="f4")
    x[ix] = tr.depth.to_numpy()
    assert x[ix].min() > 0
    # The historical score uses one weighted entry for the common zero tie.
    scores = np.r_[x[ix], np.float32(0)]
    units = np.r_[w[ix].astype("i8"), n - known]
    baseline = next(cutoffs(scores, units, [BUDGET]))
    del scores, units, tr
    test = Test(m)
    seen = x[test.ix] > 0
    targets = partition_test(test, seen)
    out, budgets = [], []
    for model in (None, *MODELS) if extra else (None,):
        if model is None:
            key, ct = "HistD", baseline
        else:
            key = "Fill_" + model
            read_model(m, model, x, w)
            # A common priority above all model scores forces every recorded cell
            # into the selection. The resulting cutoff depends only on other cells.
            x[ix] = HIGHEST
            ct = next(cutoffs(x, w, [BUDGET]))
            assert ct["threshold"] < HIGHEST
        recorded_selected = np.sum(choose(x[ix], ct) * w[ix])
        selected = 0.0
        for j in range(0, len(w), 1_000_000):
            sl = slice(j, j + 1_000_000)
            selected += np.sum(choose(x[sl], ct) * w[sl])
        np.testing.assert_allclose(
            [selected, recorded_selected, selected - recorded_selected],
            [goal, min(goal, known), extra],
            atol=1e-5,
            rtol=0,
        )
        if extra:
            assert (choose(x[ix], ct) == 1).all()
        budgets.append(
            dict(
                scale_m=m,
                score=key,
                **ct,
                model_fill_applicable=bool(extra),
                recorded_km2=known / 4,
                recorded_domain_pct=100 * known / n,
                selected_recorded_km2=min(goal, known) / 4,
                selected_unrecorded_km2=extra / 4,
                unrecorded_budget_pct=100 * extra / goal,
                unrecorded_selection_pct=100 * extra / (n - known),
                budget_error_km2=(selected - goal) / 4,
            )
        )
        out.append(evaluate(test, targets, seen, x, ct, key, out[0] if out else None, bool(extra)))
        stamp("hybrid", m, key, "native-deep mean %.5f%%" % out[-1].native_deep_pct.mean())
    # Independent comparison with history.py when available.
    old = R / "history/per_event.csv"
    if old.exists():
        h = pd.read_csv(old)
        h = h[(h.scale_m == m) & (h.score == "HistD")].set_index("event_id")
        for k in ("native_deep_pct", "area_pct"):
            np.testing.assert_allclose(
                out[0][k], h.loc[test.ids, k], atol=1e-7, rtol=0, equal_nan=True
            )
    return pd.concat(out, ignore_index=True), pd.DataFrame(budgets)


def summarize(events, fill):
    rows = []
    for (m, key), df in events.groupby(["scale_m", "score"], sort=False):
        assert len(df) == df.event_id.nunique() == 550
        for target, den in TARGETS.items():
            valid = df[den] > 0
            d = df[valid]
            assert len(d) == (525 if target == "native_deep" else 550)
            row = dict(
                scale_m=m,
                score=key,
                target=target,
                budget=BUDGET,
                n_events=len(d),
                model_fill_applicable=fill,
            )

            def both(col, prefix, unit, data=d, weight=den):
                assert data[col].notna().all()
                row[prefix + "macro_" + unit] = data[col].mean()
                row[prefix + "pooled_" + unit] = np.average(data[col], weights=data[weight])

            both(target + "_pct", "", "pct")
            both("recorded_" + target + "_pp", "recorded_", "pp")
            both("unrecorded_" + target + "_pp", "unrecorded_", "pp")
            if fill:
                both("gain_" + target + "_pp", "gain_", "pp")
                den_u = "unrecorded_" + den
                u = d[d[den_u] > 0]
                row["unrecorded_n_events"] = len(u)
                both("unrecorded_" + target + "_pct", "unrecorded_", "pct", u, den_u)
                both("unrecorded_gain_" + target + "_pp", "unrecorded_gain_", "pp", u, den_u)
            rows.append(row)
    return pd.DataFrame(rows)


def save(results, outdir):
    outdir.mkdir(parents=True, exist_ok=True)
    budgets = pd.concat([v for _, v in results], ignore_index=True)
    tables = {"cutoffs": budgets}
    for fill, prefix in ((True, ""), (False, "coarse_")):
        subset = [
            events for events, cuts in results if bool(cuts.model_fill_applicable.iloc[0]) == fill
        ]
        if not subset:
            continue
        all_events = pd.concat(subset, ignore_index=True)
        tables[prefix + "per_event"] = all_events
        tables[prefix + "summary"] = summarize(all_events, fill)
        if fill:
            for m, one in all_events.groupby("scale_m"):
                conditional = one[["event_id", "scale_m", "score", "budget"]].copy()
                for target, den in TARGETS.items():
                    for col in (target + "_pct", den):
                        conditional[col] = one["unrecorded_" + col]
                tables[f"unrecorded_{m}"] = conditional
    for name, table in tables.items():
        table.to_csv(outdir / f"{name}.csv", index=False, float_format="%.14g")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scales", type=int, choices=scales, nargs="+", default=scales)
    selected = sorted(set(p.parse_args().scales))
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    for m in selected:
        if m in (500, 1000) and not (R / f"scores_{m}.parquet").exists():
            raise FileNotFoundError(R / f"scores_{m}.parquet")
    outdir = OUT if selected == sorted(scales) else OUT / ("only_" + "_".join(map(str, selected)))
    result = []
    for m in selected:
        result.append(run_scale(m))
        gc.collect()
        pa.default_memory_pool().release_unused()
    save(result, outdir)
    stamp("hybrid saved to", outdir)


if __name__ == "__main__":
    main()
