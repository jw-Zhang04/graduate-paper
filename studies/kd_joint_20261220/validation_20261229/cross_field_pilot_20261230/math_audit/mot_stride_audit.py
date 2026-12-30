"""Source-only readout of MotionSense normalization layout; no fitting or GPU."""
from pathlib import Path
import sys,numpy as np,pandas as pd
HERE=Path(__file__).resolve().parent
IPF=HERE.parent/'ipf'
VAL=HERE.parents[1]
sys.path.insert(0,str(IPF))
from preflight import pr
from source_only import select_rows
pr.torch.set_num_threads(1)
home=VAL.parent
G=pr.tc.data.__globals__['inputs'].__globals__
folds=pd.read_csv(home/'mechanism_20261222/projection/boundary/matched/folds.csv')
mapping=folds.loc[(folds.ds=='MOT')&(folds.fold!=0)].set_index('person').fold
p=home/'selection/results/MOT'
(d,ix),(ev,jx)=(select_rows(p/(s+'.csv.gz'),mapping.index) for s in ['train','evaluation'])
for t in (d,ev): t['fold']=t.person.map(mapping)
g,six=G['pools'].trials('MOT',d,with_gyro=True)
pd.testing.assert_frame_equal(g,d[g.columns])
g3,a3=G['pools'].trials('MOT',d,with_gyro=False)
pd.testing.assert_frame_equal(g,g3)
np.testing.assert_array_equal(a3,six[:,:,:3])
idx=pd.MultiIndex.from_frame(g).get_indexer(pd.MultiIndex.from_frame(ev[g.columns]))
assert min(idx)>=0 and not d.fold.eq(0).any() and not ev.fold.eq(0).any()
def norm(df,a):return pr.vt.ce.worker_args(df.assign(eval=False),a,{})[0]
orig=norm(d,six)
new=norm(d,np.ascontiguousarray(six))
print('layout raw',six.shape,six.strides,'C',six.flags.c_contiguous,'F',six.flags.f_contiguous,'acc view',six[:,:,:3].strides)
print('normalized native w/o contig vs pilot contig:',abs(orig-new).max(),np.count_nonzero(orig!=new),new.size,np.count_nonzero((orig!=new).any((1,2))))
native_q=norm(ev,np.ascontiguousarray(a3)[idx])
pilot_q=norm(ev,np.ascontiguousarray(six[idx,:,:3]))
assert np.array_equal(native_q,pilot_q)
print('query exact:',np.array_equal(native_q,pilot_q),'raw 3 vs 6 exact')
for pair in [(1,2),(1,3),(2,3)]:
    flag=d.fold.isin(pair).to_numpy();t=d[flag].reset_index(drop=True);key=20+10*pair[0]+pair[1]
    tr=pr.torch.from_numpy(orig[flag]);pt=pr.torch.from_numpy(new[flag])
    print('pair',pair,'train native norm vs pilot',float((tr-pt).abs().max()))
    n=4;k=t.y.nunique();a=pr.vt.replay_inputs(tr,key,24101,n,k);b=pr.vt.replay_inputs(pt,key,24101,n,k)
    assert pr.torch.equal(a[0],b[0]) and all(pr.torch.equal(l,r) for l,r in zip(a[2],b[2]))
    print('schedule same',pr.torch.equal(a[0],b[0]),all(pr.torch.equal(l,r) for l,r in zip(a[2],b[2])),'view err',float((a[1]-b[1]).abs().max()))
