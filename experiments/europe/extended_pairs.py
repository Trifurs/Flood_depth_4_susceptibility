"""Paired event, onset-month and dominant-basin resampling on the 500 m outcomes."""

from settings import R, stamp
import numpy as np
import pandas as pd
from score500 import D, steps
from pairs import estimate_draws, cluster_draws
from scipy.stats import false_discovery_control


def main():
    df = pd.read_parquet(D / "paired_events.parquet")
    order = [q for q in sum(steps.values(), []) if q in set(df.model)]
    assert "Rec" in order
    ev = pd.read_csv(R / "stats/event_clusters.csv").set_index("event_id").sort_index()
    ref = (
        df.query("model=='Rec' and target=='h20' and budget==.1 and scope=='all'")
        .set_index("event_id")
        .loc[ev.index]
        .den
    )
    contrasts = (
        [(k, "Rec") for k in order if k != "Rec"]
        + [
            ("Full", x)
            for x in [
                "Full_four",
                "Full_two",
                "Binary",
                "Bal",
                "After",
                "Median",
                "AfterMedian",
                "Point",
                "Thr",
                "PD",
                "PA",
                "PAD",
                "Twa",
                "Twv",
                "HistD",
                "Hybrid",
            ]
        ]
        + [
            ("Full_four", "Full_two"),
            ("Bal", "Full"),
            ("Full", "Full_w"),
            ("Full", "PreFull"),
            ("Rec", "PreRec"),
            ("Binary", "HistD"),
            ("Full_four", "HistD"),
            ("Hybrid", "Full_four"),
            ("HistD", "HistF"),
            ("Bal", "Bal_four"),
            ("Bal", "Binary"),
            ("Bal", "Full_four"),
            ("Binary", "Point"),
            ("After", "Full_four"),
            ("AfterMedian", "Median"),
            ("Median", "Full_four"),
            ("AfterMedian", "After"),
            ("Full_w", "Rec_w"),
            ("Bal_w", "Rec_w"),
            ("Hybrid", "HistD"),
            ("Hybrid", "HybridPF"),
            ("Hybrid", "HybridRec"),
            ("PreBal", "PreRec"),
            ("PreFull", "PreRec"),
        ]
    )
    contrasts = [(m, n) for m, n in contrasts if m in order and n in order]
    out = []
    rob = []
    for (scope, budget, target), q in df.groupby(["scope", "budget", "target"]):
        if (
            budget not in [0.1, 0.2]
            or scope != "all"
            and target not in ["cell", "native", "area", "volume", "pop", "built", "damage"]
        ):
            continue
        if budget == 0.2 and target not in ["cell", "native", "area", "volume", "damage"]:
            continue
        cap = q.pivot(index="event_id", columns="model", values="capture").loc[ev.index, order]
        den = q.pivot(index="event_id", columns="model", values="den").loc[ev.index, order]
        assert np.array_equal(den.max(axis=1), den.min(axis=1))
        valid = den.Rec > 0
        assert cap.loc[valid].notna().all().all()
        if target.startswith("h") or target == "cell" and scope == "all" and budget == 0.1:
            valid_fixed = (ref > 0) & valid
        else:
            valid_fixed = None
        for subset, ok in [("all", valid), ("fixed_2m", valid_fixed)]:
            if ok is None:
                continue
            a = cap.loc[ok].to_numpy()
            b = den.loc[ok, "Rec"].to_numpy()
            lab = ev.loc[ok]
            which = (
                contrasts
                if scope == "all"
                and budget == 0.1
                and subset == "all"
                and not target.startswith("h")
                else [
                    c
                    for c in contrasts
                    if c
                    in [
                        ("Full", "Rec"),
                        ("Bal", "Rec"),
                        ("Binary", "Rec"),
                        ("Full", "HistD"),
                        ("Full", "Hybrid"),
                        ("Bal", "Full"),
                        ("Full", "PreFull"),
                        ("Full", "Full_two"),
                        ("Full", "Binary"),
                        ("Full", "Thr"),
                        ("Full", "Full_four"),
                        ("Full_four", "Rec"),
                        ("Hybrid", "HistD"),
                        ("Hybrid", "HybridPF"),
                        ("Hybrid", "HybridRec"),
                        ("Hybrid", "Rec"),
                        ("Bal", "Binary"),
                        ("Full_w", "Rec_w"),
                        ("Bal_w", "Rec_w"),
                    ]
                ]
            )
            if not which:
                continue
            for group, count in [("basin", 20000), ("event", 2000), ("month", 2000)]:
                if group != "basin" and (
                    scope != "all"
                    or budget != 0.1
                    or subset != "all"
                    or target not in ["cell", "native", "area", "volume", "damage"]
                ):
                    continue
                inv, weights = cluster_draws(
                    lab.index.to_numpy() if group == "event" else lab[group].to_numpy(),
                    count,
                    20261221,
                )
                mu, pool = estimate_draws(a, b, inv, weights)
                for k, r in which:
                    i = order.index(k)
                    j = order.index(r)
                    v = a[:, i] - a[:, j]
                    row = dict(
                        scope=scope,
                        budget=budget,
                        target=target,
                        subset=subset,
                        model=k,
                        reference=r,
                        n=len(a),
                        resample=group,
                        groups=weights.shape[1],
                        draws=count,
                        wins=int((v > 1e-8).sum()),
                        losses=int((v < -1e-8).sum()),
                        ties=int((abs(v) <= 1e-8).sum()),
                        median=float(np.median(v)),
                        macro=v.mean(),
                        pooled=np.average(v, weights=b),
                    )
                    for y, key in [(mu, "macro"), (pool, "pooled")]:
                        diff = y[:, i] - y[:, j]
                        row[key + "_lo"], row[key + "_hi"] = np.quantile(diff, [0.025, 0.975])
                        row[key + "_tail"] = min(
                            1.0,
                            2 * (1 + min((diff <= 0.0).sum(), (diff >= 0.0).sum())) / (count + 1),
                        )
                    out.append(row)
            if (
                scope == "all"
                and target in ["native", "cell"]
                and budget == 0.1
                and subset == "all"
            ):
                for k, r in [("Full", "Rec"), ("Full", "Full_four")]:
                    i = order.index(k)
                    j = order.index(r)
                    v = a[:, i] - a[:, j]
                    for u in lab.basin.unique():
                        keep = lab.basin.to_numpy() != u
                        rob.append(
                            dict(
                                target=target,
                                model=k,
                                reference=r,
                                omit_basin=u,
                                n=keep.sum(),
                                macro=v[keep].mean(),
                                pooled=np.average(v[keep], weights=b[keep]),
                            )
                        )
    z = pd.DataFrame(out)
    for col in ["macro", "pooled"]:
        z[col + "_bh"] = z.groupby("resample")[col + "_tail"].transform(
            lambda x: false_discovery_control(x.to_numpy(), method="bh")
        )
    z.to_csv(D / "contrasts.csv", index=False)
    pd.DataFrame(rob).to_csv(D / "leave_basin.csv", index=False)
    stamp("paired", len(z), len(order), len(rob))


if __name__ == "__main__":
    main()
