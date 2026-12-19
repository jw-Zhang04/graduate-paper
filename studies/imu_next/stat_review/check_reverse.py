"""Check the new training contrast with published frames and a separate seed-101 implementation."""
from pathlib import Path
from itertools import product
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import f1_score

P=Path(__file__).resolve().parent
M=P.parent/'partial_choice_20261212'
root=M.parents[4]/'data'/'ExtraSensory_intake'/M.name
d=pd.read_csv(M/'records.csv').query("part=='dev'").set_index('record',verify_integrity=True)
rows=pd.read_csv(root/'manifest.csv').query("part=='dev' and qc=='ok'").set_index('record',verify_integrity=True).loc[d.index]
np.testing.assert_array_equal(d.person,rows.person)
z=np.load(root/'dev.npz')
old=np.load(P/'reverse.npz')
for src in (old,z):
    np.testing.assert_array_equal(src['record'],d.index)
assert old['seeds'][0]==101
audio=np.empty((len(d),8,52),np.float32)
for i,row in enumerate(rows.itertuples()):
    file=root/'raw'/f'{row.person:02}_{int(row.timestamp)}_audio.dat'
    a=pd.read_csv(file,header=None).dropna(axis=1,how='all').to_numpy()
    assert len(a)>=257 and a.shape[1]==13
    for j,start in enumerate([0,87,173,86,88,0,45,89]):
        block=a[start:start+(84 if j<5 else 168)]
        audio[i,j]=np.r_[block.mean(0),block.std(0),block.min(0),block.max(0)]
np.testing.assert_array_equal(audio[:,:3],z['natural'])
np.testing.assert_array_equal(audio[:,3:5],z['shifts'][:,3])
np.testing.assert_array_equal(audio[:,5:],np.load(root/'width/dev.npz')['audio'][1])

roles=pd.read_csv(M/'roles.csv').query('direction==0')
y=d.class_id.to_numpy()
def matrix(index,windows,sound,m):
    ix=np.repeat(index,len(windows))
    return np.column_stack((z['acc'][ix,m,np.tile(windows,len(index))],
                            sound.reshape(len(ix),52),z['latitude'][ix])).astype('float32')

saved=old['pred'][:,0]
out=np.full_like(saved,-1)
for _,frame in roles.groupby('round'):
    abc=[d.index.get_indexer(frame[c]) for c in 'ABC']
    assert np.array_equal(np.sort(np.concatenate(abc)),np.arange(len(d)))
    c=abc[2]
    for first,donor,m in product([0,5],[0,1],[0,1]):
        sound=audio[c,first:first+3].copy()
        sound[:,1]=audio[abc[donor],first+1]
        clf=ExtraTreesClassifier(n_estimators=128,criterion='entropy',max_features='sqrt',
                                 class_weight='balanced',random_state=101,n_jobs=1)
        clf.fit(matrix(c,[0,1,2],sound,m),y[c].repeat(3))
        for side,idx in enumerate(abc[:2]):
            for j in ([0,1] if first==0 else [2]):
                block=audio[idx][:,[[0,2],[3,4],[5,7]][j]]
                out[side,m,int(side==donor),j,idx]=clf.predict(matrix(idx,[0,2],block,m)).reshape(-1,2)
np.testing.assert_array_equal(out,saved)
u=np.array([100*f1_score(y.repeat(2),p.ravel(),average='macro',labels=range(15),zero_division=0)
            for p in out.reshape(-1,2*len(d))]).reshape(2,2,2,3).mean(0)
h=(u[0,1]-u[0,0])-(u[1,1]-u[1,0])
np.testing.assert_allclose(h,pd.read_csv(P/'reverse_seeds.csv',index_col=0).loc[101],atol=1e-9)
print(len(d),'recordings,',out.size,'decisions matched. H at seed 101:',h)
