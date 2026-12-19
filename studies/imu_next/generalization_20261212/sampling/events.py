"""UTD-MHAD. Use original inertial files, no skeletons or data from example code."""
from io import BytesIO
from itertools import combinations, product
from pathlib import Path
import re
import sys
from zipfile import ZipFile
from scipy.io import loadmat

S=Path(__file__).resolve().parent
sys.path.insert(0,str(S.parent))
from intake import DATA,ROOT,freeze_table,np,pd
from usc.prepare_usc import features

def load_files():
    seq={}
    with ZipFile(DATA/'UTD_MHAD_cache'/'Inertial.zip') as a:
        for name in a.namelist():
            if name.endswith('/'): continue
            g=re.fullmatch(r'Inertial/a(\d+)_s(\d+)_t(\d+)_inertial.mat',name)
            label,p,t=map(int,g.groups())
            x=loadmat(BytesIO(a.read(name)))['d_iner']
            assert x.shape[1]==6 and np.isfinite(x).all() and np.ptp(x,axis=0).min()>0
            assert (p,label,t) not in seq
            seq[p,label,t]=x
    missing=set(product(range(1,9),range(1,28),range(1,5)))-seq.keys()
    assert len(seq)==861 and missing=={(1,8,4),(6,23,4),(8,27,4)}
    keys=sorted(seq)
    rows=[]; raw=[]
    for i,(p,c,t) in enumerate(keys):
        x=seq[p,c,t]
        rows.append([i,p,p-1,c-1,f'a{c}',t,'dev' if t<4 else 'test',len(x),(len(x)-105)//2,
                     'wrist' if c<=21 else 'thigh'])
        raw.append(x)
    d=pd.DataFrame(rows,columns='record person fold class_id label trial part samples start105 placement'.split())
    assert d.samples.min()//3==35
    freeze_table(S/'events.csv',d)
    return d,raw


def repeated_rows(d,raw):
    x=np.concatenate(raw)
    file=np.repeat(d.record.to_numpy(),d.samples.to_numpy())
    local=np.arange(len(x))-np.r_[0,np.cumsum(d.samples.to_numpy())[:-1]][file]
    order=np.lexsort(x.T)
    a=x[order]
    same=np.flatnonzero((a[1:]==a[:-1]).all(1))
    matches=set()
    for run in np.split(same,np.flatnonzero(np.diff(same)>1)+1):
        if len(run)==0: continue
        for j,k in combinations(np.sort(order[run[0]:run[-1]+2]),2):
            if file[j]!=file[k]:
                matches.add((file[j],file[k],local[j],local[k]))
    start=d.start105.to_numpy()
    out=[]
    for l,r,j,k in sorted(matches):
        assert d.person.iat[l]==d.person.iat[r]
        assert not (start[l]<=j<start[l]+105) and not (start[r]<=k<start[r]+105)
        if (l,r,j-1,k-1) in matches: continue
        n=1
        while (l,r,j+n,k+n) in matches: n+=1
        assert (j==0 and k+n==len(raw[r])) or (k==0 and j+n==len(raw[l]))
        out.append([l,r,d.person.iat[l],j,k,n,int(d.part.iat[l]!=d.part.iat[r]),int(d.class_id.iat[l]!=d.class_id.iat[r])])
    check=pd.DataFrame(out,columns='first second person left_start right_start samples spans_trial4 cross_label'.split())
    assert check.samples.sum()==len(matches)
    freeze_table(S/'repeated.csv',check)
    print('Rows',len(file),'overlaps',len(check),check.samples.sum(),'over split by trial alone',
          check.query('spans_trial4==1').samples.sum())


def extract(d,raw):
    x=np.empty((2,len(raw),3,64),np.float32)
    for i,(a,start) in enumerate(zip(raw,d.start105)):
        for v,y in enumerate([a,a[start:start+105]]):
            for u,block in enumerate(np.array_split(y,3)):
                x[v,i,u]=np.concatenate([features(block[:,:3]),features(block[:,3:])])
    assert np.isfinite(x).all()
    for view in x: assert len(np.unique(view.reshape(-1,64),axis=0))==3*len(raw)
    ROOT.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(ROOT/'utd_events.npz',x=x,record=d.record.to_numpy())
    print(x.shape)


if __name__=='__main__':
    d,raw=load_files()
    repeated_rows(d,raw)
    extract(d,raw)
