"""Incrementally evaluate the 500 m refits, resuming at the model level."""

from settings import C, R, seeds
from score500 import analyze, assemble, grouped_errors, head, merge, steps
import gc

ready = {
    "core": ["scores"],
    "two": ["D2"],
    "point": ["Point", "A", "Twv", "Twa", "Thr"],
    "weight": ["Pw", "Fw", "Dw"],
    "code": ["after", "aftermed", "med", "after2"],
    "extra": ["Multi", "Poisson"],
    "lag": ["LagP", "LagF", "LagD", "LagF0", "LagP0"],
    "pre": ["PreP", "PreF", "PreD"],
}


def available(k):
    if k == "scores":
        return (R / "scores_500.parquet").is_file()
    try:
        head(seeds[-1], k)
        return True
    except FileNotFoundError:
        return False


if __name__ == "__main__":
    done = set()
    while len(done) < len(ready):
        for stage, kk in ready.items():
            if stage in done:
                continue
            if (
                not (C / "exposure_500.npy").is_file()
                or not available("scores")
                or not all(available(k) for k in kk)
            ):
                continue
            for key in steps[stage]:
                assemble(key)
            analyze(steps[stage])
            merge()
            if stage == "core":
                grouped_errors()
            done.add(stage)
            gc.collect()
        if len(done) < len(ready):
            raise FileNotFoundError("Missing 500 m inputs for " + str(set(ready) - done))
