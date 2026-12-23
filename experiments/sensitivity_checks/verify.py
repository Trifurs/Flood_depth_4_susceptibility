"""Verify model settings, background sampling, eligibility masks and local depth contrasts."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import pandas as pd

SOURCE = Path(__file__).resolve().parent

# Read only numerical input files, never code from the input archive.
REQUIRED = (
    'models/models.json',
    'sensitivity/check_background.csv',
    'sensitivity/nine.csv',
    'sensitivity/ratio.csv',
    'verification/model_parameters.csv',
    'verification/background_ranges.csv',
    'verification/mask_effects.csv',
    'verification/local_depth.csv',
    *(f'models/land/mask_{key}.csv' for key in (
        'events', 'intersections', 'totals', 'reasons', 'contrasts')),
    *(f'local_severity/contributions/{key}_{model}.csv.gz'
      for key in ('events', 'rp100') for model in ('full', 'depth_no_climate', 'both_no_climate')),
    'local_severity/contributions/rp100_clear_full.csv.gz',
    *(f'local_severity/results/{key}.csv' for key in (
        'paired_summary', 'paired_units', 'pooled_groups')),
)


def data_root(path, temp):
    if path.is_dir():
        root = path
        if not (root / REQUIRED[0]).is_file():
            matches = [p for p in path.iterdir() if p.is_dir() and (p / REQUIRED[0]).is_file()]
            if len(matches) == 1:
                root = matches[0]
        for rel in REQUIRED:
            if not (root / rel).is_file():
                raise FileNotFoundError(f'Missing validation input {rel}')
        return root
    with ZipFile(path) as archive:
        names = set(archive.namelist())
        first = REQUIRED[0]
        roots = {k[:-len(first)] for k in names
                 if k == first or (k.endswith('/' + first) and k.count('/') == first.count('/') + 1)}
        if len(roots) != 1:
            raise FileNotFoundError('Missing validation input or ambiguous dataset root')
        prefix = roots.pop()
        for rel in REQUIRED:
            name = prefix + rel
            if name not in names:
                raise FileNotFoundError(f'Missing validation input {rel}')
            if archive.getinfo(name).file_size > 32 * 1024 * 1024:
                raise ValueError(f'Unexpected validation input size for {name}')
            target = temp / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(name) as src, target.open('wb') as dst:
                shutil.copyfileobj(src, dst)
    return temp


def read(file):
    return pd.read_csv(file, float_precision='round_trip')


def verify(calculated, reference):
    pd.testing.assert_frame_equal(calculated, read(ROOT / reference),
                                  rtol=1.e-10, atol=1.e-10, check_dtype=False)
    print('Verified', reference, flush=True)


def settings(out):
    params = json.loads((ROOT / 'models/models.json').read_text(encoding='utf-8'))
    raw = params['en']['table']
    cfg = pd.DataFrame(raw[1:], columns=raw[0])
    cfg.to_csv(out / 'model_parameters.csv', index=False)
    verify(cfg, 'verification/model_parameters.csv')


def backgrounds(out):
    d = read(ROOT / 'sensitivity/check_background.csv')
    ratios = ['B0', 'double', 'half', 'population_ratio']
    all_seeds = [17, 43, 71, 101, 137]
    spatial = ~d.case.isin(ratios[1:]) & d.method.ne('odds')
    ratio = d.seed.isin(all_seeds[:3]) & d.case.isin(ratios)
    records = []
    for code, filename, count, ok in [('spatial', 'nine', 5, spatial), ('ratio', 'ratio', 3, ratio)]:
        group = d.loc[ok]
        cols = ['method', 'score', 'case']
        sizes = group.groupby(cols).seed.nunique()
        assert (sizes == count).all() and not group.duplicated(cols + ['seed']).any()
        assert set(group.seed) == set(all_seeds[:count])
        values = group.groupby(cols).pooled.mean().unstack()
        assert values.notna().all().all()
        k = values.shape[1]
        for (method, model), x in values.iterrows():
            records.append(dict(design=code, settings=k, seeds=count, method=method,
                                score=model, minimum_pct=x.min(), maximum_pct=x.max(),
                                range_pp=x.max() - x.min()))
        values['span'] = values.max(axis=1) - values.min(axis=1)
        values.to_csv(out / (filename + '.csv'))
        verify(read(out / (filename + '.csv')), 'sensitivity/' + filename + '.csv')
    result = pd.DataFrame(records)
    result.to_csv(out / 'background_ranges.csv', index=False)
    verify(result, 'verification/background_ranges.csv')


def land(out):
    folder = out / 'land'
    subprocess.run([sys.executable, '-B', str(SOURCE / 'models/land/replay_mask.py'),
                    '--input', str(ROOT / 'models/land'), '--out', str(folder)], check=True)
    for name in ['mask_contrasts.csv', 'mask_totals.csv', 'mask_reasons.csv']:
        verify(read(folder / name), 'models/land/' + name)
    shutil.copyfile(folder / 'mask_contrasts.csv', out / 'mask_effects.csv')
    verify(read(out / 'mask_effects.csv'), 'verification/mask_effects.csv')


def severity(out):
    source = ROOT / 'local_severity'
    folder = out / 'local_severity'
    subprocess.run([sys.executable, '-B', str(SOURCE / 'local_severity/summarize_checks.py'),
                    '--input', str(source / 'contributions'), '--out', str(folder)], check=True)
    for name in ['paired_summary.csv', 'paired_units.csv', 'pooled_groups.csv']:
        verify(read(folder / name), 'local_severity/results/' + name)
    shutil.copyfile(folder / 'paired_summary.csv', out / 'local_depth.csv')
    verify(read(out / 'local_depth.csv'), 'verification/local_depth.csv')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', required=True, type=Path, help='Numerical input ZIP or directory')
    p.add_argument('--out', type=Path, default=Path('runs/verify'))
    args = p.parse_args()
    dest = args.out.resolve()
    if dest == SOURCE or (dest.exists() and (not dest.is_dir() or any(dest.iterdir()))):
        p.error('Provide a new or empty output directory.')
    with TemporaryDirectory(prefix='verification_') as tmp:
        ROOT = data_root(args.input.resolve(), Path(tmp))
        dest.mkdir(exist_ok=True, parents=True)
        settings(dest)
        backgrounds(dest)
        land(dest)
        severity(dest)
        print('All numerical checks passed.')
