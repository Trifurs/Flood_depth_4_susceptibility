"""Historical scores and coverage of the development footprint.

Run after targets.py for dev and test. Only results/history/ is written.
"""

import gc
import json
import os

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import pandas as pd
import pyarrow as pa
from settings import C, M, Q, R, load, scales, stamp
from evaluate import Test, cutoffs, choose

OUT = R / "history"
BUDGET = 0.10
SCORES = {"HistD": "depth", "HistF": "freq", "HistD_four": "depth_four"}
TARGETS = {
    "native_deep": ("native_deep_m3", "native_deep_pct"),
    "area": ("area_m2", "area_pct"),
    "all_volume": ("total_m3", "all_volume_pct"),
    "cell_deep": ("cell_deep_m3", "cell_deep_pct"),
}


def summarize(records):
    rows = []
    for (m, score, budget), df in records.groupby(["scale_m", "score", "budget"], sort=False):
        for target, (den, rate) in TARGETS.items():
            ok = df[den] > 0
            assert (df[rate].notna() == ok).all()
            d = df[ok]
            row = dict(
                scale_m=m,
                score=score,
                budget=budget,
                target=target,
                n_events=len(d),
                macro_pct=d[rate].mean(),
                pooled_pct=np.average(d[rate], weights=d[den]),
            )
            for source in ("recorded", "unrecorded"):
                col = f"{source}_{target}_pp"
                if col in d:
                    row[f"{source}_macro_pp"] = d[col].mean()
                    row[f"{source}_pooled_pp"] = np.average(d[col], weights=d[den])
            rows.append(row)
    return pd.DataFrame(rows)


def scale(m, development, testing):
    w = load(m, "ns")
    n = int(w.sum(dtype="i8"))
    assert n == 42_063_900 and len(w) == development.domain == testing.domain
    assert w.min() > 0 and w.max() <= (m // 500) ** 2
    tr = pd.read_parquet(C / f"train_{m}.parquet", use_threads=False)
    ix = tr.ix.to_numpy()
    assert len(ix) == development.n_cells and tr.freq.sum() == development.n_rows
    assert (np.diff(ix) > 0).all() and 0 <= ix[0] <= ix[-1] < len(w)
    assert (tr.freq >= 1).all() and (tr.a > 0).all()
    np.testing.assert_allclose(tr.depth, tr.v / tr.a, rtol=1e-13)
    np.testing.assert_allclose(tr.depth_four, tr.four / tr.a, rtol=1e-13)
    t = Test(m)
    assert len(t.ix) == testing.n_rows and len(t.ids) == testing.n_events
    assert set((den, rate) for den, rate, _, _ in t.y["all"]) == set(TARGETS.values())
    x = np.zeros(len(w), dtype="f4")
    x[ix] = 1
    known = int(w[ix].sum(dtype="i8"))
    unknown = n - known
    footprint = t.calc(
        "all", x, "Recorded", dict(budget=known / n, threshold=0.5, tie_fraction=0.0)
    )
    for _, rate in TARGETS.values():
        assert footprint[rate].max() <= 100 + 1e-9
        footprint[rate] = footprint[rate].clip(upper=100)
    assert footprint.cell_deep_pct.count() == testing.n_deep_cell
    assert footprint.native_deep_pct.count() == testing.n_deep20
    np.testing.assert_allclose(
        footprint[["area_m2", "total_m3", "native_deep_m3", "cell_deep_m3"]].sum(),
        testing[["area_m2", "volume_m3", "native_deep_m3", "cell_deep_m3"]].astype(float),
        rtol=1e-10,
    )
    # All unrecorded cells share exactly one score (0). Compress that tie for
    # ranking only. The full, uncompressed allocation is verified below.
    weights = np.empty(len(ix) + 1, dtype="i8")
    weights[:-1], weights[-1] = w[ix], unknown
    s = np.zeros(len(weights), dtype="f4")
    policies, allocations = [], []
    for key, col in SCORES.items():
        s[:-1] = tr[col].to_numpy()
        assert s[:-1].min() > 0
        x[ix] = s[:-1]
        ct = next(cutoffs(s, weights, [BUDGET]))
        q = float(choose(s[-1:], ct)[0])
        assert np.isclose(q, max(0, BUDGET * n - known) / unknown, atol=1e-14, rtol=0)
        spent = 0.0
        for j in range(0, len(w), 1_000_000):
            sl = slice(j, j + 1_000_000)
            spent += np.sum(w[sl] * choose(x[sl], ct))
        ranked = float(np.sum(weights[:-1] * choose(s[:-1], ct)))
        spill = q * unknown
        np.testing.assert_allclose([spent, ranked + spill], n * BUDGET, rtol=0, atol=1e-5)
        assert abs(ranked - min(n * BUDGET, known)) < 1e-5
        alloc = dict(
            scale_m=m,
            score=key,
            **ct,
            domain_cells=len(w),
            recorded_cells=len(ix),
            recorded_km2=known / 4,
            recorded_domain_pct=100 * known / n,
            selected_recorded_km2=ranked / 4,
            selected_unrecorded_km2=spill / 4,
            unrecorded_budget_pct=100 * spill / (n * BUDGET),
            unrecorded_selection_pct=100 * q,
            budget_error_km2=(spent - n * BUDGET) / 4,
        )
        df = t.calc("all", x, key, ct)
        for target, (den, rate) in TARGETS.items():
            assert df[rate].max() <= 100 + 1e-9
            df[rate] = df[rate].clip(upper=100)
            all_known = footprint[rate]
            unrecorded = q * (100 - all_known)
            # If the zero-score tie is reached, every recorded cell has weight 1.
            recorded = all_known if q > 0 else df[rate]
            valid = df[den] > 0
            assert (recorded[valid] >= 0).all()
            assert (recorded[valid] <= all_known[valid] + 1e-7).all()
            np.testing.assert_allclose(
                df[rate], recorded + unrecorded, atol=1e-7, rtol=0, equal_nan=True
            )
            df["recorded_" + rate] = all_known
            df[f"recorded_{target}_pp"] = recorded
            df[f"unrecorded_{target}_pp"] = unrecorded
        policies.append(df)
        allocations.append(alloc)
    stamp(
        m,
        "recorded %.4f%% of eligible area, spillover %.4f%% of budget"
        % (100 * known / n, allocations[0]["unrecorded_budget_pct"]),
    )
    return footprint, pd.concat(policies, ignore_index=True), pd.DataFrame(allocations)


def verify(foot, events, summary, allocation):
    # Nested supports for recorded-area coverage. Two and five km are not nested.
    by_scale = {m: z.set_index("event_id").sort_index() for m, z in foot.groupby("scale_m")}
    for fine, coarse in [(500, 1000), (1000, 2000), (1000, 5000)]:
        a, b = by_scale[fine], by_scale[coarse]
        assert a.index.equals(b.index)
        for name in ["native_deep", "area", "all_volume"]:
            den, rate = TARGETS[name]
            np.testing.assert_allclose(a[den], b[den], atol=1e-5, rtol=1e-10)
            assert (a[rate] - b[rate]).dropna().max() < 1e-7
    assert len(events) == 550 * len(scales) * len(SCORES)
    assert not events.duplicated(["event_id", "scale_m", "score"]).any()
    # Legacy 5 km cell-defined deep target under the same 10% area budget.
    old = summary.query("scale_m == 5000 and target == 'cell_deep'").set_index("score")
    assert old.n_events.eq(387).all()
    ref = {"HistD": [54.6452124, 41.58880186], "HistF": [40.40259432, 30.26859174]}
    for k, pair in ref.items():
        actual = old.loc[k, ["macro_pct", "pooled_pct"]].to_numpy(float)
        np.testing.assert_allclose(actual, pair, rtol=0, atol=1e-6)
    report = dict(
        test_events=550,
        native_deep_events=525,
        max_abs_budget_error_km2=float(allocation.budget_error_km2.abs().max()),
        legacy_cell_deep_events_5km=387,
        HistD_5km_cell_deep_macro_pct=float(old.loc["HistD", "macro_pct"]),
        HistD_5km_cell_deep_pooled_pct=float(old.loc["HistD", "pooled_pct"]),
        legacy_reference_pct=ref,
        nested_footprints=True,
        conserved_denominators=True,
    )
    archive = M / "reference/events.csv"
    if archive.exists():
        legacy = pd.read_csv(archive).set_index("event").sort_index()
        for k in ref:
            cur = (
                events[
                    (events.scale_m == 5000) & (events.score == k) & events.cell_deep_pct.notna()
                ]
                .set_index("event_id")
                .sort_index()
            )
            assert legacy.index.equals(cur.index)
            np.testing.assert_allclose(legacy.deep_m3, cur.cell_deep_m3, rtol=1e-8, atol=1e-5)
            diff = (cur.cell_deep_pct - legacy[k]).abs().max()
            assert diff < 1e-6
            report[f"{k}_max_abs_legacy_event_diff_pp"] = float(diff)
    for m in allocation.query("unrecorded_budget_pct > 0").scale_m.unique():
        tied = events.loc[events.scale_m == m]
        for den, rate in TARGETS.values():
            assert tied.groupby("event_id")[rate].nunique().max() == 1
    return report


def main():
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    dev = pd.read_csv(Q / "counts_dev.csv").set_index("scale_m")
    test = pd.read_csv(Q / "counts_test.csv").set_index("scale_m")
    assert (dev.n_events == 2274).all() and (test.n_events == 550).all()
    assert (test.n_deep20 == 525).all()
    dev_ids = pd.read_csv(Q / "dev_ids.csv")
    test_ids = pd.read_csv(Q / "test_ids.csv")
    assert dev_ids.event_id.nunique() == 2274 and test_ids.event_id.nunique() == 550
    assert dev_ids.year.max() < 2023 <= test_ids.year.min()
    assert set(dev_ids.event_id).isdisjoint(test_ids.event_id)
    outputs = []
    for m in scales:
        outputs.append(scale(m, dev.loc[m], test.loc[m]))
        gc.collect()
        pa.default_memory_pool().release_unused()
    foot, events, alloc = [pd.concat(parts, ignore_index=True) for parts in zip(*outputs)]
    summary = summarize(events)
    report = verify(foot, events, summary, alloc)
    OUT.mkdir(exist_ok=True)
    for name, table in [
        ("recorded_per_event", foot),
        ("recorded_summary", summarize(foot)),
        ("per_event", events),
        ("summary", summary),
        ("cutoffs", alloc),
    ]:
        table.to_csv(OUT / f"{name}.csv", index=False, float_format="%.14g")
    (OUT / "checks.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    stamp("history results saved", OUT)
    print(summary[summary.target.isin(["native_deep", "cell_deep"])].to_string(index=False))


if __name__ == "__main__":
    main()
