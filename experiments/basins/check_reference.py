"""Replay legacy 5 km event-resampling with the new paired routine."""

from shared import OLD, QA, WEST, stamp
import numpy as np
import pandas as pd
from intervals import PAIRS, SEED, contrasts, sample


def main():
    d = pd.read_csv(OLD / "basin_events.csv").rename(
        columns={"deep_m3": "cell_deep_m3", "deep_pct": "cell_deep_pct"}
    )
    old = pd.read_csv(OLD / "basin_event_intervals.csv").query("basin=='West12'")
    pts, draws, counts, _, _ = sample(d, WEST, "cell_deep", 20_000, SEED)
    rows = []
    for m, mode in enumerate(["macro", "pooled"]):
        intervals = np.quantile(contrasts(draws[m]), (0.025, 0.975), axis=0)
        deltas = contrasts(pts[m])
        for k, (model, reference) in enumerate(PAIRS):
            match = old[
                (old.metric == "deep_" + mode) & (old.model == model) & (old.reference == reference)
            ]
            if not len(match):
                continue
            expected = match.iloc[0]
            for v, n in counts.items():
                if v != "bootstrap_seed":
                    assert expected[v] == n
            calc = np.array([deltas[k], *intervals[:, k]])
            error = abs(calc - expected[["delta", "lo95", "hi95"]].to_numpy(float))
            assert error.max() < 1.0e-6
            rows.append(
                dict(
                    basin="West12",
                    metric="cell_deep_" + mode,
                    model=model,
                    reference=reference,
                    estimate=calc[0],
                    lo95=calc[1],
                    hi95=calc[2],
                    max_abs_error_pp=error.max(),
                    **counts,
                )
            )
    assert len(rows) == 10
    frame = pd.DataFrame(rows)
    frame.to_csv(QA / "reference_5km.csv", index=False)
    stamp("archived intervals reproduced", len(frame), frame.max_abs_error_pp.max())


if __name__ == "__main__":
    main()
