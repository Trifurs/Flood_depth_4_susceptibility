"""Restore the original climate comparison matrix from the aligned normals."""

from settings import M, X, clim, cols, load, scales, stamp
from numpy.lib.format import open_memmap
import shutil

previous = M / "experiment"
biocols = [cols.index(k) for k in clim[:4]]


def recover():
    for sub, names in [
        ("cache", ["ids_500.npy", "ids_5000.npy", "train_500.parquet", "test_500.parquet"]),
        ("qa", ["dev_ids.csv", "test_ids.csv"]),
    ]:
        (previous / sub).mkdir(parents=True, exist_ok=True)
        for name in names:
            if not (previous / sub / name).exists():
                shutil.copyfile(X / sub / name, previous / sub / name)
    for m in scales:
        f = previous / "cache" / f"X_{m}.npy"
        if f.is_file():
            continue
        current = load(m, "X")
        bio = load(m, "climate5min")
        u = open_memmap(f.with_suffix(".stage"), mode="w+", dtype="f4", shape=current.shape)
        for i in range(0, len(u), 1000000):
            t = slice(i, i + 1000000)
            u[t] = current[t]
            u[t, biocols] = bio[t]
        u.flush()
        del u
        f.with_suffix(".stage").replace(f)
        stamp("context", m)


if __name__ == "__main__":
    recover()
