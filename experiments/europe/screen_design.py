"""Project the input matrices onto the common, prespecified predictor set."""

import json
from pathlib import Path
import numpy as np
from settings import C, Q, candidate_cols, cols, scales, stamp


def project(m):
    source = C / f"X_candidates_{m}.npy"
    dest = C / f"X_{m}.npy"
    original = Q / f"design_candidates_{m}.json"
    record = Q / f"design_{m}.json"
    if not source.exists():
        dest.rename(source)
    if record.exists() and not original.exists():
        record.rename(original)
    design = json.loads(original.read_text()) if original.exists() else {}
    assert design.get("columns", candidate_cols) == candidate_cols
    x = np.load(source, mmap_mode="r")
    take = [candidate_cols.index(k) for k in cols]
    assert x.shape[1] == len(candidate_cols) and x.dtype == np.float32
    out = np.lib.format.open_memmap(
        dest.with_suffix(".partial"), mode="w+", dtype="f4", shape=(len(x), len(take))
    )
    for start in range(0, len(x), 300000):
        s = slice(start, start + 300000)
        np.take(x[s], take, axis=1, out=out[s])
        if not np.isfinite(out[s]).all():
            raise ValueError("Invalid screened predictor")
    out.flush()
    del out
    design.update(columns=cols, candidate_columns=candidate_cols, candidate_indices=take)
    for k in ("medians", "n_missing"):
        if k in design:
            design[k] = {name: design[k][name] for name in cols}
    record.parent.mkdir(parents=True, exist_ok=True)
    record.write_text(json.dumps(design, indent=2))
    dest.with_suffix(".partial").replace(dest)
    stamp("screened", m, len(x), len(take), cols)


if __name__ == "__main__":
    selected = C.parent / "results/screening/keep.json"
    if json.loads(selected.read_text()) != cols:
        raise ValueError("Screened columns differ from the locked design")
    for m in scales:
        if (C / f"X_{m}.npy").is_file() or (C / f"X_candidates_{m}.npy").is_file():
            project(m)
