"""Aggregate reconstructed and simulated inundation by the satellite-derived groups."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from depth_ablation import top_zone


def fractional_bins(x, w, k, descending=False):
    """Apply equal-area score boundaries with proportional allocation of ties."""
    key = -x if descending else x
    i = np.argsort(key, kind="stable")
    y = key[i]
    start = np.r_[0, np.flatnonzero(y[:-1] != y[1:]) + 1]
    size = np.diff(np.r_[start, len(i)])
    mass = np.add.reduceat(w[i], start)
    end = np.cumsum(mass)
    begin = np.r_[0.0, end[:-1]]
    assert (mass > 0).all()
    breaks = np.linspace(0, end[-1], k + 1)
    for left, right in zip(breaks[:-1], breaks[1:]):
        f = np.clip((np.minimum(end, right) - np.maximum(begin, left)) / mass, 0, 1)
        frac = np.repeat(f, size) * w[i]
        positive = frac > 1.0e-9
        assert np.isclose(frac[positive].sum(), end[-1] / k, rtol=0, atol=1.0e-5)
        yield i[positive], frac[positive]


def observed(root, high):
    t = pd.read_parquet(root / 'cache/test_500.parquet', columns=['ix', 'a', 'v', 'e'], use_threads=False)
    events = pd.read_csv(root / 'qa/test_ids.csv').sort_values('e').event_id
    gr = pd.read_csv(root / 'results/stats/event_clusters.csv').set_index('event_id').loc[events]
    assert len(gr) == 550
    h = np.zeros(42063900, bool)
    h[high] = True
    t = t.loc[h[t.ix]].reset_index(drop=True)
    ix = np.searchsorted(high, t.ix)
    assert np.array_equal(high[ix], t.ix)
    return (ix, t.e.to_numpy(), t.a.to_numpy(), t.v.to_numpy(),
            pd.DataFrame(dict(unit=events.to_numpy(), basin=gr.basin.to_numpy())))


def simulated(root, high, exclude_flagged=False):
    folder = root / 'hydraulic'
    ids = np.load(root / 'cache/ids_500.npy', mmap_mode='r')
    labels = np.load(folder / 'native/l5_indices.npy', mmap_mode='r')
    basins = pd.read_csv(folder / 'native/basins.csv')
    assert np.array_equal(basins['index'], np.arange(1, len(basins) + 1))
    basin_ids = np.r_[0, basins.HYBAS_ID.to_numpy('i8')]
    # Same subset and area intersections as the satellite-map transfer rows.
    z = pd.read_parquet(folder / 'polygon/rp100_500m.parquet', columns=['gid', 'a', 'v', 'flag_a', 'flag_v'], use_threads=False)
    assert len(z) == 4069243 and z.gid.is_unique and np.isclose(z.a.sum() / 1e6, 541485.8584636447)
    if exclude_flagged:
        z['a'] = (z.a - z.flag_a).clip(lower=0)
        z['v'] = (z.v - z.flag_v).clip(lower=0)
        z = z[z.a > 1e-6].reset_index(drop=True)
    h = ids[high]
    pos = np.searchsorted(h, z.gid)
    ok = h[np.minimum(pos, len(h) - 1)] == z.gid.to_numpy()
    ix = pos[ok]
    assert np.array_equal(h[ix], z.gid[ok])
    return (ix, labels[high[ix]], z.a.to_numpy()[ok], z.v.to_numpy()[ok],
            pd.DataFrame(dict(unit=basin_ids, basin=basin_ids)))


def aggregate(p, d, sets, out, name, weights=None):
    assert np.isfinite(d).all() and d.min() >= 0
    tmp = np.zeros(len(p), 'f8')
    total = np.zeros_like(tmp)
    if weights is None:
        weights = np.ones_like(tmp)
    blocks = {k: [] for k in sets}
    meta = []
    for j, (ps, pw) in enumerate(fractional_bins(p, weights, 10, True), 1):
        for k, (ds, dw) in enumerate(fractional_bins(d[ps], pw, 5), 1):
            ix = ps[ds]
            tmp[ix] = dw
            total[ix] += dw
            meta.append(dict(p_band=j, d_quintile=k, area_ha=25 * dw.sum(),
                             p_mean=np.average(p[ix], weights=dw), d_mean_m=np.average(d[ix], weights=dw)))
            for key, (pos, u, a, v, groups) in sets.items():
                w = tmp[pos]
                block = groups.assign(p_band=j, d_quintile=k,
                                    area_m2=np.bincount(u, weights=w * a, minlength=len(groups)),
                                    volume_m3=np.bincount(u, weights=w * v, minlength=len(groups)),
                                    records=np.bincount(u, weights=w, minlength=len(groups)))
                blocks[key].append(block.loc[block.records > 0])
            tmp[ix] = 0
    assert np.allclose(total, weights, rtol=0, atol=1e-8)
    pd.DataFrame(meta).to_csv(out / f'groups_{name}.csv', index=False)
    for key, b in blocks.items():
        t = pd.concat(b, ignore_index=True)
        pos, u, a, v, groups = sets[key]
        assert np.isclose(t.area_m2.sum(), (a * weights[pos]).sum()) and np.isclose(t.volume_m3.sum(), (v * weights[pos]).sum())
        assert np.isclose(t.records.sum(), weights[pos].sum())
        assert not t.duplicated(['unit', 'p_band', 'd_quintile']).any()
        t.to_csv(out / f'{key}_{name}.csv.gz', index=False, compression={'method': 'gzip', 'compresslevel': 7, 'mtime': 1})
        print(name, key, len(t), flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('root', type=Path)
    ap.add_argument('--out', type=Path, default=Path('contributions'))
    ap.add_argument('--depth-no-climate', type=Path, default=Path('work/depth_no_climate_high.npy'))
    ap.add_argument('--zone-no-climate', type=Path, default=Path('work/zone_no_climate.npz'))
    args = ap.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    high, p = top_zone(args.root)
    d = np.load(args.root / 'cache/scores/Dhat.npy', mmap_mode='r')[high]
    sets = {'events': observed(args.root, high), 'rp100': simulated(args.root, high)}
    aggregate(p, d, dict(sets, rp100_clear=simulated(args.root, high, True)), args.out, 'full')
    aggregate(p, np.load(args.depth_no_climate), sets, args.out, 'depth_no_climate')

    del sets
    with np.load(args.zone_no_climate) as zone:
        high, weights = zone['high'], zone['w']
        original, _ = top_zone(args.root)
        _, new_ix, _ = np.intersect1d(high, original, assume_unique=True, return_indices=True)
        shared = float(weights[new_ix].sum())
        pd.DataFrame([dict(original_ha=len(original) * 25, both_no_climate_ha=weights.sum() * 25,
                           shared_ha=shared * 25, overlap_pct=100 * shared / len(original))]).to_csv(
            args.out / 'zone_overlap.csv', index=False
        )
        sets = {'events': observed(args.root, high), 'rp100': simulated(args.root, high)}
        aggregate(zone['p'], zone['d'], sets, args.out, 'both_no_climate', weights=zone['w'])
