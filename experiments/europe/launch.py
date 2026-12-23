from settings import C, M, R, X, clim, cols, load, scales, stamp
import numpy as np
import os
import pandas as pd
import sys
import subprocess as sp


def run(*a):
    stamp("run", *a)
    sp.run([sys.executable, "-B", "code/" + a[0] + ".py", *map(str, a[1:])], check=True)


def climate():
    previous = M / "experiment/results"
    controls = []
    for suffix, label in [("_5min", "_5min"), ("_noclim", "_no")]:
        tab = pd.read_csv(R / f"per_event{suffix}.csv").query(
            "budget==.1 and score in ['Rec','Full_four','Full']"
        ).copy()
        tab["score"] += label
        controls.append(tab)
    old = pd.concat(controls, ignore_index=True)
    new = pd.read_csv(R / "per_event.csv").query(
        "budget==.1 and score in ['Rec','Full_four','Full']"
    )
    allc = pd.concat([new, old], ignore_index=True)
    assert len(allc) == 4 * 9 * 550 and not allc.duplicated(["event_id", "scale_m", "score"]).any()
    dest = R / "climate"
    dest.mkdir(exist_ok=True)
    allc.to_csv(dest / "per_event.csv", index=False)
    for m in scales:
        oldx = np.load(previous.parent / "cache" / f"X_{m}.npy", mmap_mode="r")
        newx = load(m, "X")
        sel = [j for j, k in enumerate(cols) if k not in clim[:4]]
        for i in range(0, len(newx), 500000):
            assert np.array_equal(oldx[i : i + 500000, sel], newx[i : i + 500000, sel])
    run(
        "pairs",
        "--input",
        dest / "per_event.csv",
        "--clusters",
        R / "stats/event_clusters.csv",
        "--out",
        dest / "stats",
        "--scores",
        *list(allc.score.unique()),
    )


def main():
    os.chdir(X)
    if "climate_only" in sys.argv:
        climate()
        return
    if "post" not in sys.argv:
        for m in scales:
            if not (C / f"X_{m}.npy").exists():
                raise FileNotFoundError("Missing prerequisite: check preceding stages.")
            run("fit", m, "--threads", os.environ.get("FLOOD_THREADS", "4"))
            run("evaluate", m)
            run("two", "--fit", m, "--threads", os.environ.get("FLOOD_THREADS", "4"))
    run("evaluate", "--merge")
    run("two", "--evaluate")
    both = pd.concat(
        [pd.read_csv(R / "per_event.csv"), pd.read_csv(R / "per_event_two.csv")], ignore_index=True
    )
    assert len(both) == 4 * 550 * 7 * 6
    both.to_csv(R / "per_event.csv", index=False)
    run(
        "pairs",
        *(
            ["--clusters", R / "stats/event_clusters.csv"]
            if "portable" in sys.argv
            else ["--check-reference"]
        ),
        "--scores",
        "Rec",
        "Full_two",
        "Full_four",
        "Full",
    )
    run("audit")
    run("budget")
    run("tradeoff", *([] if "portable" in sys.argv else ["--check-reference"]))
    for mask in ["land", "south"]:
        run(
            "pairs",
            "--input",
            R / f"per_event_{mask}.csv",
            "--out",
            R / ("stats_" + mask),
            "--clusters",
            R / "stats/event_clusters.csv",
            "--restricted-domain",
        )
    run("history")
    run("hybrid")
    run(
        "pairs",
        "--input",
        R / "hybrid/per_event.csv",
        "--clusters",
        R / "stats/event_clusters.csv",
        "--out",
        R / "hybrid/stats",
        "--scores",
        "HistD",
        "Fill_Rec",
        "Fill_Full_four",
        "Fill_Full",
    )
    if "defer_climate" in sys.argv:
        return
    for which in ["--noclim", "--five-minute"]:
        for m in scales:
            run("fit", m, which, "--threads", os.environ.get("FLOOD_THREADS", "4"))
            if not (C / f"per_event{'_noclim' if which == '--noclim' else '_5min'}_all_{m}.csv").exists():
                run("evaluate", m, which)
        run("evaluate", "--merge", which)
    climate()
    stamp("completed all")


if __name__ == "__main__":
    main()
