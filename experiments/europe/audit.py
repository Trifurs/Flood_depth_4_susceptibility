"""Independent event replay using individual 500 m test footprints and final selections."""

from settings import C, Q, R, load, meta, scales
import json
import numpy as np
import pandas as pd
import hashlib


def main():
    data = pd.read_csv(R / "per_event.csv")
    assert (
        len(data) == 4 * 7 * 6 * 550
        and data.groupby(["event_id", "scale_m", "score", "budget"]).size().eq(1).all()
    )
    complete = meta()
    valid = set(complete.query("outer_split=='test'").event_id)
    assert set(data.event_id) == valid and not valid & set(pd.read_csv(Q / "dev_ids.csv").event_id)
    t = pd.read_parquet(C / "test_500.parquet", columns=["e", "gid", "deep20", "a", "v"])
    e = t.e.to_numpy()
    ids = pd.read_csv(Q / "test_ids.csv").event_id
    assert set(ids) == valid
    audits = []
    clust = pd.read_csv(R / "stats/event_clusters.csv")
    for m in scales:
        x = pd.read_parquet(
            R / f"scores_{m}.parquet",
            columns=["gid", "n500", "sel_Rec", "sel_Full_four", "sel_Full"],
        )
        assert np.array_equal(x.gid, load(m, "ids")) and np.array_equal(x.n500, load(m, "ns"))
        factor = m // 500
        gy, gx = np.divmod(t.gid.to_numpy(), 12400)
        g = (gy // factor) * (12400 // factor) + gx // factor
        loc = pd.Index(x.gid).get_indexer(g)
        assert np.all(loc >= 0)
        for name in ["Rec", "Full_four", "Full"]:
            pick = x["sel_" + name].to_numpy().astype("f8")
            selected = float(np.sum(x.n500 * pick) * 0.25)
            assert np.isclose(selected, 1051597.5, atol=0.0001, rtol=0)
            frac = pick[loc]
            s = (
                data[(data.scale_m == m) & (data.score == name) & (data.budget == 0.1)]
                .set_index("event_id")
                .loc[ids]
            )
            for k, target in [
                ("deep20", "native_deep_pct"),
                ("a", "area_pct"),
                ("v", "all_volume_pct"),
            ]:
                den = np.bincount(e, t[k])
                pct = 100 * np.bincount(e, t[k] * frac) / np.where(den > 0, den, np.nan)
                ref = s[target].to_numpy()
                assert np.array_equal(np.isfinite(pct), np.isfinite(ref))
                err = float(np.nanmax(np.abs(pct - ref)))
                assert err < 4e-6, (m, name, target, err)
                audits.append(
                    dict(
                        scale_m=m,
                        score=name,
                        target=target,
                        n=int(np.isfinite(pct).sum()),
                        max_abs_error_pp=err,
                        selected_km2=selected,
                    )
                )
        del x
    pd.DataFrame(audits).to_csv(Q / "native_replay.csv", index=False)
    print("All 12 priority selections replayed against original eligible 500 m test footprints.")
    for metric, den in [
        ("native_deep_pct", "native_deep_m3"),
        ("area_pct", "area_m2"),
        ("all_volume_pct", "total_m3"),
        ("cell_deep_pct", "cell_deep_m3"),
    ]:
        z = data[den] > 0
        assert (data.loc[~z, metric].isna()).all() and data.loc[z, metric].between(
            -1e-8, 100.0000001
        ).all()
        if metric != "cell_deep_pct":
            g = data.groupby("event_id")[den]
            assert np.allclose(g.max(), g.min(), rtol=1e-10, atol=1.0e-7)
    assert set(pd.read_csv(R / "stats/paired.csv").draws) == {20000}
    assert (
        hashlib.sha256((R / "per_event.csv").read_bytes()).hexdigest()
        == json.loads((R / "stats/run.json").read_text())["input_sha256"]
    )
    print("Validated denominators, all seeds and bootstrap input checksum.")
    val = pd.read_csv(R / "per_seed.csv")
    sd = (
        val.groupby(["scale_m", "score", "seed"])[
            ["native_deep_pct", "area_pct", "all_volume_pct", "cell_deep_pct"]
        ]
        .mean()
        .reset_index()
    )
    sd.to_csv(R / "seed_summary.csv", index=False)
    assert len(sd) == 4 * 3 * 5
    buf = []
    for key, b in data.groupby(["scale_m", "score", "budget"]):
        outrow = dict(zip(["scale_m", "score", "budget"], key))
        for label, target, den in [
            ("native", "native_deep_pct", "native_deep_m3"),
            ("area", "area_pct", "area_m2"),
            ("volume", "all_volume_pct", "total_m3"),
            ("cell", "cell_deep_pct", "cell_deep_m3"),
        ]:
            outrow["n_" + label] = int(b[target].count())
            outrow["mean_" + label] = b[target].mean()
            outrow["pooled_" + label] = (b[target] * b[den]).sum() / b[den].sum()
        buf.append(outrow)
    pd.DataFrame(buf).to_csv(R / "summary.csv", index=False)
    print("Finished QA and summary")


if __name__ == "__main__":
    main()
