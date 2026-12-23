"""Recalculate eligibility, event contrasts and basin percentile intervals at 500 m.

Use --input for the directory with mask_events.csv and
mask_intersections.csv. Coverage differences are linear depth minus Recurrence.
The fixed-threshold step diagnoses the change in outcome support alone. It does
not force a 10% allocation within the smaller domain. The next step restores
that allocation without refitting. Each common-event change uses paired draws.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--input', type=Path, required=True)
parser.add_argument('--out', type=Path, required=True)
args = parser.parse_args()
ROOT = args.input
OUT = args.out
OUT.mkdir(parents=True, exist_ok=True)
e = pd.read_csv(ROOT/'mask_events.csv')
f = pd.read_csv(ROOT/'mask_intersections.csv')
assert len(e) == 550
eligible = e.base_H_m3 > 0
common = e.screen_H_m3 > 0
lost = eligible & ~common
assert (eligible.sum(),common.sum(),lost.sum()) == (525,498,27)
draws = 20000
seed = 20261221

def bootstrap(key, mask, vals, weights):
    a = np.asarray(vals[mask])
    w = np.asarray(weights[mask])
    assert np.isfinite(a).all() and np.min(w) > 0
    labels, groups = np.unique(e.basin[mask].to_numpy(), return_inverse=True)
    k = len(labels)
    sums = np.bincount(groups, weights=a)
    sizes = np.bincount(groups)
    rng = np.random.default_rng(seed)
    sample = rng.integers(0,k,(draws,k),dtype=np.int32)
    boot = sums[sample].sum(axis=1) / sizes[sample].sum(axis=1)
    lo,hi = np.quantile(boot,[.025,.975])
    return dict(comparison=key, floods=mask.sum(),basin_groups=k,mean_pp=a.mean(),low_pp=lo,high_pp=hi,
                pooled_pp=np.average(a,weights=w))

a,b,c,d = [e[k+'_Full']-e[k+'_Rec'] for k in ['base','fixed','screen','refit']]
rows = [bootstrap('original',eligible,a,e.base_H_m3),
        bootstrap('original_common', common,a,e.base_H_m3),
        bootstrap('screened_fixed_threshold',common,b,e.screen_H_m3),
        bootstrap('screened_new_threshold',common,c,e.screen_H_m3),
        bootstrap('screened_refit',common,d,e.screen_H_m3)]
for key, change in [('support_only',b-a),('threshold_only',c-b),('refit_only',d-c),('total_common_change',d-a)]:
    row = bootstrap(key,common,change,e.screen_H_m3)
    row['pooled_pp'] = np.nan
    rows.append(row)
stats = pd.DataFrame(rows)
stats.to_csv(OUT/'mask_contrasts.csv',index=False)
print(stats.to_string(index=False))
out = []
for label,mask in [('all_test',np.ones(len(e),bool)), ('original_positive_H',eligible),
                   ('common_positive_H',common), ('no_positive_H_after_screening',lost)]:
    row = {'sample':label,'events':mask.sum()}
    for den in ['area_m2','volume_m3','H_m3']:
        for key in ['base','screen']:
            v = e[key+'_'+den][mask]
            row[key+'_'+den] = v.sum()
            row[key+'_'+den+'_events'] = (v > 0).sum()
        row['removed_'+den+'_pct'] = 100 * (1 - row['screen_'+den] / row['base_'+den])
    out.append(row)
pd.DataFrame(out).to_csv(OUT/'mask_totals.csv',index=False)
print(pd.DataFrame(out).T.to_string())
flags = {'water':1,'bare':2,'snow':4,'elevation_or_slope':24,'incomplete_core':32,'missing_topography':64}
rows=[]
for key,bit in flags.items():
    row={'overlapping_reasons':key}
    for den in ['cells','training_wet_cells','area_m2','volume_m3','H_m3']:
        row['share_of_excluded_'+den+'_pct'] = 100 * f.loc[(f.bits & bit)>0,den].sum() / f.loc[f.bits>0,den].sum()
    v = (e.elevation_H_m3 + e.slope_H_m3) if bit==24 else e[key+'_H_m3']
    row['lost_events_affected'] = (lost & (v>0)).sum()
    row['lost_events_fully_explained'] = (lost & np.isclose(v,e.base_H_m3,atol=1e-7,rtol=1e-10)).sum() if bit!=24 else np.nan
    rows.append(row)
pd.DataFrame(rows).to_csv(OUT/'mask_reasons.csv',index=False)
print(pd.DataFrame(rows).round(3).to_string())
print('Excluded-event mean pp',a[lost].mean())
print('Proportion of unfiltered H in the 27 events (%)',100*e.base_H_m3[lost].sum()/e.base_H_m3.sum())
