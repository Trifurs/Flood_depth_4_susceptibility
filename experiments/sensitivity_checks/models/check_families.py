"""Compare three saved draws and all 104 reference values with experiment outputs.

Supply RUN/next and the path to the reference coverage CSV after fitting the models.
"""
from pathlib import Path
import argparse
import numpy as np,pandas as pd
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('run', type=Path)
parser.add_argument('table', type=Path)
args = parser.parse_args()
n, table = args.run, args.table
c = n/'cache'
rows = pd.read_csv(table).to_numpy()
seeds = (17,43,71)
wet = pd.read_parquet(c/'train_500.parquet',columns=['ix']).ix.to_numpy()
for sd in seeds:
    ids = np.load(c/'families'/f'training_{sd}.npy')
    pos = np.random.default_rng(sd+427).choice(wet,40000,replace=False)
    bg = np.load(n/'models/500'/f'bg_{sd}.npy')[:40000]
    np.testing.assert_array_equal(np.r_[pos,bg],ids)
    assert len(np.intersect1d(bg,wet)) == 0
base = np.load(c/'ids_5000.npy')
gid = np.load(c/'ids_500.npy',mmap_mode='r')
offset = np.random.default_rng(871535).integers(0,100,size=len(base))
expected = (base//1240*10+offset//10)*12400+base%1240*10+offset%10
test = np.load(c/'families/support.npy')
np.testing.assert_array_equal(gid[test[:len(base)]],expected)
wet_test = np.unique(pd.read_parquet(c/'test_500.parquet',columns=['ix']).ix)
np.testing.assert_array_equal(test[len(base):],wet_test)
result = pd.read_csv(n/'results/benchmark/all.csv')
assert set(result.seed.unique()) == set(seeds)
ids = ['XGBoost','LightGBM','CatBoost','HistGBM','RandomForest','ExtraTrees','QuadHead-MTNet','ResNet','MLP','SplineGAM+Ridge','Nystroem-RBF','Logistic/Ridge','KNN-25']
assert len(rows) == len(ids)
for key,line in zip(ids,rows):
    sample = result[result.family==key].groupby(['scope','target','score'])['pooled']
    assert sample.size().eq(3).all()
    values = sample.mean()
    cols = [values['all','damage',k] for k in ['Binary','Rec','Bal']]
    cols += [values['unseen','cell',k] for k in ['Binary','Rec','Bal','Full']]
    cols += [cols[6] - cols[4]]
    assert line[0] == key
    np.testing.assert_allclose(line[1:].astype('f8'), cols, rtol=1.e-10, atol=1.e-10)
    for sd in seeds:
        pred = np.load(c/'families'/(key.replace('/','_')+'_'+str(sd)+'.npy'),mmap_mode='r')
        assert pred.shape == (4,len(test))
print('Matched all 3 training draws,',len(base),'reference cells,',len(wet_test),'wet test cells, 39 model outputs, 104 reference values.')
