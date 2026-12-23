import ctypes as ct
import numpy as np
from settings import C, stamp


def nearest(z, y, zp, jobs):
    if not (C / "nearest.dylib").is_file():
        from sklearn.neighbors import KNeighborsRegressor

        return np.array(
            [
                KNeighborsRegressor(
                    n_neighbors=25, weights="distance", algorithm="brute", n_jobs=jobs
                )
                .fit(z[: len(yy)], yy)
                .predict(zp)
                for yy in y
            ],
            dtype="f4",
        )
    fn = ct.CDLL(str(C / "nearest.dylib")).near25
    fn.restype = None
    fn.argtypes = [ct.c_void_p] * 4 + [ct.c_int] * 3
    a = np.ascontiguousarray(z, dtype="f8")
    v = np.zeros((len(z), 4), "f8")
    for j, t in enumerate(y):
        v[: len(t), j] = t
    result = np.zeros((len(zp), 4), "f8")
    for i in range(0, len(zp), 8192):
        x = np.ascontiguousarray(zp[i : i + 8192], dtype="f8")
        fn(
            a.ctypes.data,
            x.ctypes.data,
            v.ctypes.data,
            result[i:].ctypes.data,
            len(x),
            len(a),
            x.shape[1],
        )
        if i % 131072 == 0:
            for j, n in [(0, len(z)), (1, len(z) // 2)]:
                dist = np.linalg.norm(a[:n] - x[0], axis=1)
                kk = np.argsort(dist, kind="stable")[:25]
                w = (dist[kk] == 0).astype("f8") if dist[kk[0]] == 0 else 1.0 / dist[kk]
                fields = slice(0, 1) if j == 0 else slice(1, 4)
                np.testing.assert_allclose(
                    np.average(v[kk, fields], axis=0, weights=w),
                    result[i, fields],
                    rtol=1e-5,
                    atol=2e-6,
                )
            stamp("nearest 25", i, len(zp))
    return result.astype("f4").T
