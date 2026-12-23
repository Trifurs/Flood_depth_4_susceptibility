"""Export continuous and binary scores to a verified EPSG:3035 GeoTIFF."""

from settings import Q, R, load, stamp
import numpy as np
import pandas as pd
from score500 import D, choose, score
import rasterio as rio
from rasterio.transform import from_origin
from rasterio.windows import Window


def export(points=False):
    names = ["Point", "Multi"] if points else ["Binary", "Bal", "Full_two"]
    vectors = [score(k) for k in names]
    if not points:
        vectors.append(score("Dhat"))
    covered = load(500, "dist_wet") == 0
    ct = pd.read_csv(D / "cut.csv").query("quota=='all' and budget==.1").set_index("model")
    folder = R / "maps"
    folder.mkdir(exist_ok=True)
    basename = "points_500" if points else "additional_500"
    file = folder / f"{basename}.tif"
    labels = names + ([] if points else ["Dhat_m", "Seen"]) + ["sel_" + n for n in names]
    if not points:
        vectors.append(covered)
    ids = load(500, "ids")
    nt = len(labels)
    meta = dict(
        driver="GTiff",
        count=nt,
        width=12400,
        height=11800,
        transform=from_origin(1800000, 6800000, 500, 500),
        crs=3035,
        nodata=-9999.0,
        dtype="float32",
        tiled=True,
        blockxsize=256,
        blockysize=256,
        predictor=3,
        compress="ZSTD",
        BIGTIFF="IF_SAFER",
    )
    for mode in ["w", "r"]:
        total = np.zeros(nt, "f8")
        counts = 0
        with rio.open(file, mode, **(meta if mode == "w" else {})) as ds:
            if mode == "w":
                ds.descriptions = tuple(labels)
                ds.update_tags(
                    BUDGET="0.10 of eligible area",
                    SUPPORT="500 m LAEA",
                )
                if points:
                    ds.update_tags(
                        Point="One representative point per flood",
                        Multi="Points from multiple patches",
                    )
                else:
                    ds.update_tags(
                        Dhat_m="Predicted conditional mean-depth score in metres",
                        Seen="At least one recorded development flood",
                    )
            else:
                assert list(ds.descriptions) == labels and ds.transform == meta["transform"]
            for r in range(0, 11800, 256):
                nr = min(11800 - r, 256)
                sl = slice(*np.searchsorted(ids, [r * 12400, (r + nr) * 12400]))
                g = ids[sl] - r * 12400
                counts += len(g)
                mask = Window(0, r, 12400, nr)
                block = np.full((nt, nr, 12400), -9999.0, "f4")
                for j, a in enumerate(vectors):
                    block[j].ravel()[g] = a[sl]
                    if j < len(names):
                        block[len(vectors) + j].ravel()[g] = choose(a[sl], ct.loc[names[j]])
                if mode == "w":
                    ds.write(block, window=mask)
                else:
                    buf = ds.read(window=mask)
                    assert np.array_equal(buf, block)
                    for j in range(nt):
                        total[j] += buf[j].ravel()[g].sum(dtype="f8")
    assert (
        counts == 42063900
        and (points or total[4] == 2126103)
        and np.allclose(total[-len(names):], 4206390, atol=1e-6, rtol=0)
    )
    pd.DataFrame(
        dict(band=range(1, nt + 1), name=labels, n=counts, total=total, exact=True)
    ).to_csv(Q / f"{basename}.csv", index=False)
    stamp(file, counts, total)


if __name__ == "__main__":
    export()
    export(points=True)
