"""Build event labels independently at each scale. Only calibration records enter target fitting."""

from settings import C, I, M, Q, R, load, meta, remap, stamp
import numpy as np
import pandas as pd
import argparse
from concurrent.futures import ThreadPoolExecutor


def getwet(e):
    z = pd.read_parquet(M / "grids" / (e + ".parquet"), use_threads=False)
    z = z[ok[z.parent.to_numpy()]]
    assert (
        len(z) > 0 and z.gid.is_unique and np.array_equal(z.parent, remap(z.gid.to_numpy(), 5000))
    )
    return z


def stack(events, part, ref):
    with ThreadPoolExecutor(5) as pool:
        data = list(pool.map(getwet, events))
    lengths = np.array(list(map(len, data)))
    d = pd.concat(data, ignore_index=True)
    del data
    d["e"] = np.repeat(np.arange(len(events), dtype=np.int16), lengths)
    assert len(d) and len(lengths) == len(events)
    native = d.groupby("e")[["n", "a", "v", "deep20"]].sum()
    r = ref.groupby("event_id")[["pixel_n", "area_m2", "volume_cap20_m3"]].sum().loc[events]
    assert (
        np.array_equal(native.n, r.pixel_n)
        and np.allclose(native.a, r.area_m2, rtol=2e-8, atol=1e-4)
        and np.allclose(native.v, r.volume_cap20_m3, rtol=2e-8, atol=1e-4)
    )
    assert (native.deep20 <= native.v + 1e-5).all()
    stamp("joined", part, len(events), len(d), int(d.n.sum()))
    if part == "test":
        ix = np.searchsorted(load(500, "ids"), d.gid.to_numpy())
        for mask in ["land", "south"]:
            w = load(500, mask)[ix]
            for k in ["a", "v", "deep20"]:
                d[mask + "_" + k] = w * d[k]
    return d.drop(columns=["parent"])


def aggregate(d, m):
    if m == 500:
        return d.copy()
    # Group on the 500 m lattice after applying the common eligibility mask.
    idm = remap(d.gid.to_numpy(), m)
    return (
        d.drop(columns="gid")
        .groupby([d.e, pd.Series(idm, name="gid")], as_index=True, sort=True)
        .sum(numeric_only=True)
        .drop(columns="e", errors="ignore")
        .reset_index()
    )


def run(part):
    global ok
    manifest = meta()
    panel = manifest[manifest.outer_split == part].sort_values("event_id")
    events = panel.event_id.to_numpy()
    assert len(events) == (2274 if part == "dev" else 550) and len(set(events)) == len(events)
    ok = np.zeros(1240 * 1180, dtype="bool")
    ok[load(5000, "ids")] = True
    ref = pd.read_parquet(
        I / "wet_events.parquet",
        columns=[
            "event_id",
            "grid_index",
            "pixel_n",
            "area_m2",
            "volume_cap20_m3",
            "outer_split",
            "scr_c20_05",
            "start_date",
            "end_date",
        ],
    )
    ref = ref[(ref.scr_c20_05 == 1) & (ref.outer_split == part) & ok[ref.grid_index]].sort_values(
        ["event_id", "grid_index"]
    )
    assert set(ref.event_id) == set(events)
    if part == "dev":
        assert ref.end_date.astype(str).max() < "2023-01-01"
    else:
        assert ref.start_date.astype(str).min() >= "2023-01-01"
    check = pd.read_csv(M / "grids/conservation.csv").set_index("event_id").loc[events]
    assert (check.status == "passed").all() and np.array_equal(panel.raw_sha256, check.raw_sha256)
    d = stack(events, part, ref)
    store = []
    tests = []
    for m in [500, 1000, 2000, 5000]:
        z = aggregate(d, m)
        a = z.a.to_numpy()
        v = z.v.to_numpy()
        h = z.deep20.to_numpy()
        g = z.gid.to_numpy()
        idx = load(m, "ids")
        pos = np.searchsorted(idx, g).astype("i4")
        assert np.array_equal(idx[pos], g)
        if m == 5000:
            assert np.array_equal(z.gid, ref.grid_index) and np.array_equal(z.n, ref.pixel_n)
            assert np.allclose(a, ref.area_m2, rtol=2e-8, atol=1e-5) and np.allclose(
                v, ref.volume_cap20_m3, rtol=2e-8, atol=1e-5
            )
        depth = v / a
        # Relative numerical noise near exact class edges must not round ties into the lower class.
        for edge in [0.5, 1.0, 2.0]:
            depth[np.abs(depth - edge) < 1e-12] = edge
        deep = depth >= 1
        d4 = np.array([0.25, 0.75, 1.5, 3.0])[np.digitize(depth, [0.5, 1.0, 2.0])]
        z["cell_v"] = v * deep
        z["missed"] = h * ~deep
        z["added"] = np.maximum(v - h, 0.0) * deep
        summary = z.groupby("e").agg(
            n_pixels=("n", "sum"),
            n_wet=("gid", "size"),
            a=("a", "sum"),
            v=("v", "sum"),
            deep20=("deep20", "sum"),
            cell_v=("cell_v", "sum"),
            missed=("missed", "sum"),
            added=("added", "sum"),
        )
        assert np.allclose(
            summary.deep20 + summary.added - summary.missed, summary.cell_v, rtol=1e-10, atol=1e-4
        )
        assert np.array_equal(summary.index, np.arange(len(events)))
        if m == 500:
            native = summary
        else:
            assert np.array_equal(summary.n_pixels, native.n_pixels)
            for k in ["a", "v", "deep20"]:
                assert np.allclose(summary[k], native[k], rtol=1e-12, atol=1e-5)
        summary["scale_m"] = m
        summary["event_id"] = events
        summary["miss_pct"] = 100 * summary.missed / summary.deep20.replace(0, np.nan)
        summary["shallow_pct"] = 100 * summary.added / summary.cell_v.replace(0, np.nan)
        store.append(summary)
        if part == "dev":
            group = (
                pd.DataFrame(dict(ix=pos, a=a, v=v, four=a * d4))
                .groupby("ix")
                .agg(freq=("a", "size"), a=("a", "sum"), v=("v", "sum"), four=("four", "sum"))
            )
            group["depth"] = group.v / group.a
            group["depth_four"] = group.four / group.a
            assert (
                (group.depth > 0).all() and group.depth.max() < 20.00001 and (group.freq > 0).all()
            )
            assert group.freq.sum() == len(z) and len(group) * 2 < len(idx)
            group.reset_index().to_parquet(C / f"train_{m}.parquet", index=False)
            ng = len(group)
        else:
            z["ix"] = pos
            z.drop(columns=["missed", "added"]).to_parquet(
                C / f"test_{m}.parquet", index=False, compression="zstd"
            )
            ng = z.gid.nunique()
        if m == 5000:
            assert ng == (125672 if part == "dev" else 93190)
        stats = dict(
            scale_m=m,
            part=part,
            domain=len(idx),
            n_events=len(events),
            n_rows=len(z),
            n_cells=ng,
            n_pixels=int(z.n.sum()),
            n_deep20=int((summary.deep20 > 0).sum()),
            n_deep_cell=int((summary.cell_v > 0).sum()),
            area_m2=float(summary.a.sum()),
            volume_m3=float(summary.v.sum()),
            native_deep_m3=float(summary.deep20.sum()),
            cell_deep_m3=float(summary.cell_v.sum()),
        )
        tests.append(stats)
        stamp(part, stats)
        del z
    pd.DataFrame(tests).to_csv(Q / f"counts_{part}.csv", index=False)
    pd.concat(store, ignore_index=True).to_csv(R / f"diagnostic_{part}.csv", index=False)
    panel[["event_id", "outer_split", "year", "local"]].reset_index(drop=True).to_csv(
        Q / f"{part}_ids.csv", index_label="e"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("part", choices=["dev", "test"])
    run(p.parse_args().part)
