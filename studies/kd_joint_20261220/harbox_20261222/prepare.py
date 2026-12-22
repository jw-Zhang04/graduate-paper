"""Use the shared HARBox files. No fitting or label-dependent scoring here."""
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SOURCE = ROOT / 'data/HARBox.zip'
CACHE = ROOT / 'data/harbox_20261222'
OUT = HERE / 'results'
CLASSES = ('Call', 'Hop', 'typing', 'Walk', 'Wave')


def prepare():
    rows, arrays, records = [], [], []
    with ZipFile(SOURCE) as z:
        files = sorted(f for f in z.namelist() if f.startswith('large_scale_HARBox/') and f.endswith('_train.txt'))
        assert len(files) == 591
        for f in files:
            user = int(f.split('/')[1])
            y = CLASSES.index(f.split('/')[-1].split('_')[0])
            with z.open(f) as file:
                a = pd.read_csv(file, header=None, sep=' ', dtype=float).to_numpy()
            assert a.shape[1] == 10 and not len(a) % 100
            blocks = a.reshape(-1, 100, 10)
            t = blocks[:, :, 0]
            dt = np.diff(t, axis=1)
            time_ok = ((dt.min(1) >= 0) & (dt.max(1) <= 150) & ((dt > 0).sum(1) >= 31)
                       & (np.ptp(t,axis=1) >= 1600) & (np.ptp(t,axis=1) <= 2400))
            signal = blocks[:, :, 1:7].astype(np.float32)
            def usable(x):
                return np.isfinite(x).all((1,2)) & (np.ptp(x,axis=1) > 0).any(1)
            acc, gyro = usable(signal[:,:,:3]), usable(signal[:,:,3:])
            keep = []
            for j in np.flatnonzero(acc & time_ok):
                if keep and t[j, 0] <= t[keep[-1], -1]:
                    continue
                keep.append(j)
                rows.append((user, y, j, t[j, 0], t[j, -1], gyro[j]))
                arrays.append(signal[j])
            records.append((user, y, len(t), (~time_ok).sum(), (~acc).sum(), (~gyro).sum(), len(keep), gyro[keep].sum()))
    OUT.mkdir(exist_ok=True)
    CACHE.mkdir(exist_ok=True)
    files = pd.DataFrame(records, columns='person y raw clock_fail flat_acc flat_gyro evaluation paired'.split())
    files.sort_values(['person','y']).to_csv(OUT/'inventory.csv',index=False)
    table = pd.DataFrame(rows,columns='person y block start end paired'.split())
    complete = files.loc[files.paired>0].groupby('person').y.nunique()
    people = complete[complete==len(CLASSES)].index.to_numpy()
    picked = table[table.person.isin(people)].sort_values(['person','y','block'])
    a = np.stack(arrays)[picked.index].copy()
    def groups(x):
        x = np.ascontiguousarray(x)
        x[x == 0] = 0  # Signed zero is the same observation.
        row = np.dtype(('V', x[0].nbytes))
        return np.unique(x.reshape(len(x),-1).view(row).ravel(),return_inverse=True)[1]

    # Distinct public ids can contain the same recordings. Keep neither side.
    d = picked.reset_index(drop=True)
    d['acc_id'] = groups(a[:,:,:3])
    d['six_id'] = groups(a)
    assert not d.duplicated(['person','acc_id']).any()
    links = d.merge(d,on='acc_id',suffixes=('','_b')).query('person < person_b').copy()
    links['dual_same'] = links.six_id == links.six_id_b
    links['clock_same'] = (links.start == links.start_b) & (links.end == links.end_b)
    assert (links.y==links.y_b).all()
    pairs = links.groupby(['person','person_b']).agg(
        windows=('acc_id','size'), classes=('y','nunique'), dual=('dual_same','sum'), times=('clock_same','sum'))
    pairs.to_csv(OUT/'shared.csv')
    blocked = set(links.person) | set(links.person_b)
    print('shared unique, pairs, implicated ids',links.acc_id.nunique(),len(pairs),len(blocked))
    print('excluded',sorted(blocked))
    d = d[~d.person.isin(blocked)]
    a = a[d.index].copy()
    d = d.reset_index(drop=True)
    people = np.sort(d.person.unique())
    assert len(people)==92 and len(d)==11426 and d.paired.all()
    folds = np.array_split(np.random.default_rng(20261222).permutation(people),4)
    d['fold'] = d.person.map({u:h for h,group in enumerate(folds) for u in group})
    d['id'] = np.arange(len(d))
    assert d.groupby('fold').person.nunique().eq(23).all()
    print('folds',d.groupby('fold').size().to_dict())
    assert d.acc_id.is_unique
    # Different alignments cannot conceal copied multi-sample signals.
    for n in (3,6):
        x = a[:,:,:n].reshape(-1,n)
        ids = groups(x)
        index = pd.DataFrame({'row':ids,'pid':np.repeat(d.person.to_numpy(),100)}).drop_duplicates()
        common = index[index.duplicated('row',keep=False)]
        print('shared individual readings',n,common.row.nunique())
        if n==6:
            assert common.empty
        else:
            repeated = np.isin(ids,common.row.unique()).reshape(-1,100)
            assert not (repeated[:,1:] & repeated[:,:-1]).any()
    clock = d.sort_values(['person','start','end'])
    assert (clock.start <= clock.groupby('person').end.shift()).sum()==0
    assert d.groupby('person').fold.nunique().max()==1
    assert d[d.paired].groupby('person').y.nunique().min()==len(CLASSES)
    assert np.isfinite(a[d.paired]).all()
    print('median sensor norms by action')
    for y in range(5):
        print(y,*(round(float(np.median(np.linalg.norm(a[(d.y==y)&d.paired,:,b:b+3],axis=2))),3) for b in (0,3)))
    d[['id','person','fold','y','block','paired']].to_csv(OUT/'windows.csv.gz',index=False)
    np.save(CACHE/'six.npy',a)


if __name__ == '__main__':
    prepare()
