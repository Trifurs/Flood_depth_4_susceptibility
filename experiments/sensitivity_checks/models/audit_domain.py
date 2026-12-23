"""Reconstruct basin exclusions from the 500 m setup and the source basin data.

Run with Python 3.11 and the repository's requirements-full.txt.
python audit_domain.py --run RUN/next --project PROJECT --output OUTPUT
Both paths are read-only. The basin experiment and the 500 m labels must be available.
"""

from argparse import ArgumentParser
from pathlib import Path
import json
import numpy as np
import pandas as pd
import geopandas as gpd
from rasterio.features import rasterize
from rasterio.transform import from_origin


def audit(run, project, output):
    output.mkdir(exist_ok=True, parents=True)
    source = next((project / 'data').glob('04_*/europe/domain.npz')).parent
    joint = next((project / 'data').glob('05_*/01_*/Group.npz'))
    vector_file = source.parent / 'hydro' / 'hybas_eu_lev05_v1c.shp'
    regions = gpd.read_file(vector_file).to_crs(3035)
    transform = from_origin(1800000, 6800000, 5000, 5000)
    def grid(values):
        return rasterize(zip(regions.geometry, values), out_shape=(1180, 1240),
                         transform=transform, fill=0, dtype='int32').ravel()

    # 0 = outside the source polygons, 1 = eligible basin, 2 = coastal aggregation.
    status = grid(regions.COAST + 1)
    basins = grid(regions.MAIN_BAS)
    with np.load(source / 'domain.npz') as d:
        g = d['grid_index']
        b = d['main_bas']
    assert np.array_equal(b, np.where(status[g] == 1, basins[g], 0))
    candidates = g[b > 0]
    assert len(candidates) == 368733
    dev = pd.read_csv(run / 'qa/dev_ids.csv').set_index('e').event_id
    assert dev.is_unique and len(dev) == 2274
    full = pd.read_parquet(project / 'result/01_data_and_factors/wet_events.parquet',
                           columns=['event_id','grid_index','area_m2'])
    full = full[full.event_id.isin(dev)].copy()
    full['e'] = pd.Index(dev).get_indexer(full.event_id)
    ids = np.load(run / 'cache/ids_5000.npy')
    filtered = full[full.grid_index.isin(ids)].set_index(['e','grid_index']).sort_index()
    d500 = pd.read_parquet(run / 'basins/cache/dev_cells.parquet', columns=['e','parent','a'])
    parents = d500.groupby(['e','parent']).a.sum().sort_index()
    assert len(d500) == 5371233 and len(parents) == 499973
    assert parents.index.equals(filtered.index)
    np.testing.assert_allclose(parents.to_numpy(), filtered.area_m2.to_numpy(), rtol=2e-8, atol=1e-5)
    d = parents.reset_index()
    assert d.parent.isin(g).all()
    d['status'] = status[d.parent]
    counts = pd.crosstab(d.e, d.status)
    assert counts.index.equals(dev.index)
    only_coast = (counts[1] == 0) & (counts[0] == 0)
    only_out = (counts[1] == 0) & (counts[2] == 0)
    mixed = (counts[1] == 0) & (counts[2] > 0) & (counts[0] > 0)
    fully = (counts[1] == counts.sum(axis=1))
    partly = (counts[1] > 0) & ~fully
    cls = pd.Series(np.select([only_coast, only_out, mixed, fully, partly],
        ['coastal_aggregations_only','outside_polygons_only','coastal_and_outside','fully_assigned','partly_assigned'],
        default='unclassified'), index=counts.index, name='domain_class')
    assert [only_coast.sum(), only_out.sum(), mixed.sum(), fully.sum(), partly.sum()] == [393,45,132,704,1000]
    event_totals = pd.concat([dev, cls, d.groupby('e').a.sum().rename('event_area_m2')], axis=1)
    grouped = event_totals.groupby('domain_class').agg(events=('event_id','size'),
                  area_m2=('event_area_m2','sum'), median_area_m2=('event_area_m2','median'))
    grouped['event_pct'] = 100 * grouped.events / len(dev)
    grouped['area_pct'] = 100 * grouped.area_m2 / grouped.area_m2.sum()
    grouped.to_csv(output / 'basin_assignment.csv')
    not_assigned = set(dev[counts[1] == 0])
    audit = pd.read_csv(run / 'basins/qa/events.csv')
    rows = []
    for fold, z in audit.groupby('basin', sort=True):
        mask = joint if fold == 'East_joint' else source / (fold + '.npz')
        with np.load(mask) as f:
            train, test, contact = f['train_grid'], f['test_grid'], f['touched_grid']
        np.testing.assert_array_equal(train, np.setdiff1d(candidates, contact))
        primary = set(dev[d[d.parent.isin(test)].e])
        inmask = set(dev[d[d.parent.isin(contact)].e])
        any_contact = set(full[full.grid_index.isin(contact)].event_id)
        assert primary <= inmask <= any_contact
        outside = any_contact - inmask
        boundary = inmask - primary
        no_cell = not_assigned - any_contact
        used = set(dev) - any_contact - no_cell
        assert primary == set(z[z.touches_holdout].event_id)
        assert any_contact == set(z[~z.allowed].event_id)
        assert no_cell == set(z[z.allowed & ~z.has_train].event_id)
        assert used == set(z[z.used].event_id)
        assert not primary.intersection(not_assigned)
        rows.append(dict(holdout=fold, start=len(dev), intersects=len(primary),
                    further_contacts=len(boundary) + len(outside),
                    boundary_only=len(boundary), outside_mask_only=len(outside),
                    no_training_cell=len(no_cell), already_counted=len(any_contact & not_assigned),
                    used=len(used)))
    assert len(rows) == 13
    pd.DataFrame(rows).to_csv(output / 'holdout_flow.csv', index=False)
    m = event_totals.event_id.isin(not_assigned)
    result = dict(development_events=len(dev), wholly_unassigned_events=len(not_assigned),
        wholly_unassigned_event_pct=100 * m.mean(),
        wholly_unassigned_area_pct=100 * event_totals.event_area_m2[m].sum() / event_totals.event_area_m2.sum(),
        eligible_events=int((~m).sum()), assigned_event_area_pct=100 * d.a[d.status == 1].sum() / d.a.sum(),
        checked_folds=len(rows), checked_500m_event_cells=len(d500), checked_5km_event_cells=len(d))
    print(json.dumps(result, indent=2))
    (output / 'domain_summary.json').write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for key in ['run','project','output']:
        parser.add_argument('--' + key, required=True, type=Path)
    audit(**vars(parser.parse_args()))
