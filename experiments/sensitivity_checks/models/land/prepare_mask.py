"""Reconstruct mask diagnostics from the European run and its input factors.

python prepare_mask.py --run RUN/next --factors RUN/europe/tables/factors_500m.parquet --out OUT
The base and strict-domain experiments must already have run. Only OUT is written.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq


def prepare(run, factors, out):
    out.mkdir(exist_ok=True, parents=True)
    c = run / 'cache'
    r = run / 'results'
    ids = np.load(c / 'ids_500.npy', mmap_mode='r')
    w = np.load(c / 'land_500.npy', mmap_mode='r')
    assert len(w) == 42063900 and w.sum() == 39557520
    # Assign each cell a bit for every failed criterion. Categories can overlap.
    bits = np.zeros(len(w), dtype=np.uint8)
    j = 0
    columns = ['gid','complete12','land_sensitivity','Elev_m','C3S_mode','slope_deg']
    for batch in pq.ParquetFile(factors).iter_batches(columns=columns, batch_size=400000, use_threads=False):
        t = batch.to_pandas()
        n = len(t)
        np.testing.assert_array_equal(t.gid, ids[j:j+n])
        dry = ~np.isin(t.C3S_mode, [200,201,202,210,220])
        eligible = dry & (t.Elev_m < 1500) & (t.slope_deg < 15)
        np.testing.assert_array_equal(eligible, t.land_sensitivity)
        np.testing.assert_array_equal(eligible & t.complete12, w[j:j+n])
        flags = [t.C3S_mode == 210, np.isin(t.C3S_mode, [200,201,202]), t.C3S_mode == 220,
                 t.Elev_m >= 1500, t.slope_deg >= 15, ~t.complete12,
                 ~np.isfinite(t.Elev_m) | ~np.isfinite(t.slope_deg)]
        for k, flag in enumerate(flags):
            bits[j:j+n] |= np.asarray(flag, dtype='u1') << k
        j += n
    assert j == len(w)
    np.testing.assert_array_equal(bits == 0, w)
    dev = pd.read_parquet(c / 'train_500.parquet', columns=['ix'])
    t = pd.read_parquet(c / 'test_500.parquet', columns=['e','ix','a','v','deep20','land_a','land_v','land_deep20'])
    b = bits[t.ix]
    for target in ['a','v','deep20']:
        np.testing.assert_array_equal(t['land_'+target], t[target] * (b == 0))
    ii = np.arange(128)
    flags = {'water':1,'bare':2,'snow':4,'elevation':8,'slope':16,'incomplete_core':32,'missing_topography':64}
    summary = pd.DataFrame({'bits':ii,'reason':['+'.join(k for k,m in flags.items() if i & m) or 'retained' for i in ii],
                            'cells':np.bincount(bits, minlength=128),
                            'training_wet_cells':np.bincount(bits[dev.ix], minlength=128)})
    for k, key in [('a','area_m2'),('v','volume_m3'),('deep20','H_m3')]:
        summary[key] = np.bincount(b, weights=t[k], minlength=128)
    summary[summary.cells > 0].to_csv(out / 'mask_intersections.csv', index=False)
    event = pd.read_csv(run/'qa/test_ids.csv').set_index('e')[['event_id']]
    event['basin'] = pd.read_csv(r/'stats/event_clusters.csv').set_index('event_id').loc[event.event_id,'basin'].values
    for i, target in [('a','area_m2'),('v','volume_m3'),('deep20','H_m3')]:
        event['base_'+target] = np.bincount(t.e,weights=t[i])
        event['screen_'+target] = np.bincount(t.e,weights=t['land_'+i])
    for k,m in flags.items():
        event[k+'_H_m3'] = np.bincount(t.e, weights=t.deep20 * ((b & m) > 0))
    base = pd.read_csv(r/'per_event.csv').query('scale_m == 500 and budget == 0.1')
    screen = pd.read_csv(r/'land_refit/per_event.csv').query('scale_m == 500 and budget == 0.1')
    cuts = pd.read_csv(run/'qa/cutoffs_500.csv').query('budget == 0.1').set_index(['mask','score'])
    for score in ['Full','Rec']:
        values = np.load(c/'scores'/(score+'.npy'),mmap_mode='r')[t.ix]
        for key, mask, src, prefix in [('base','all',base,''),('screen','land',screen,''),('refit','land',screen,'Land_')]:
            tab = src[src.score == prefix+score].set_index('event_id').loc[event.event_id]
            event[key+'_'+score] = tab.native_deep_pct.to_numpy()
            if key == 'refit':
                continue
            ct = cuts.loc[(mask,score)]
            threshold = np.float32(ct.threshold)
            keep = (values > threshold).astype('f8') + (values == threshold) * ct.tie_fraction
            def pct(v):
                den = np.bincount(t.e,weights=v)
                selected = np.bincount(t.e,weights=v*keep)
                return 100 * selected / np.where(den > 0, den, np.nan)
            np.testing.assert_allclose(pct(t.deep20 if mask == 'all' else t.land_deep20),
                                       tab.native_deep_pct, rtol=1e-9, atol=1e-9, equal_nan=True)
            if key == 'base':
                event['fixed_'+score] = pct(t.land_deep20)
    event.to_csv(out/'mask_events.csv',index=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['run','factors','out']:
        parser.add_argument('--'+name, type=Path, required=True)
    prepare(**vars(parser.parse_args()))
