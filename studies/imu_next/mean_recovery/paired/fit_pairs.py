"""Paired leaf-5 rerun. Same data and roles as mechanism.py, no pure-leaf assumption."""
from pathlib import Path
import sys
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P.parent))
import mechanism as mech
import sham
from actions import np, pd, ProcessPoolExecutor
METHODS=['center','rms','direction','sham']

def fit(job):
    ds,k,m=job
    d,feat,r,sl,move,seeds=mech.data[ds]
    x=feat[k%4 if m=='sham' else m]
    y=d.class_id.to_numpy()
    n=x.shape[-1]
    motion=np.full((2,len(d),2),-1,np.int8)
    pred=np.full((2,2,2,len(d),2),-1,np.int8)
    for a,b,c in r.transpose(0,2,1):
        tr=x[c].copy()
        targets=np.stack([a,b])
        q=x[targets][:,:,::2].copy()
        shifted=q.copy()
        shifted[...,sl]=move[targets]
        query=np.stack([q,shifted]).reshape(-1,n)
        labels=y[c].repeat(3)
        clf=mech.prev.fit('leaf5',seeds[k],tr[...,:sl.start].reshape(-1,sl.start),labels)
        mot=clf.predict(q[...,:sl.start].reshape(-1,sl.start)).reshape(2,len(a),2)
        for j,donor in enumerate(targets):
            motion[j,donor]=mot[j]
            tr[:,1,sl]=x[donor,1,sl]
            model=mech.prev.fit('leaf5',seeds[k],tr.reshape(-1,n),labels)
            result=model.predict(query).reshape(2,2,len(a),2)
            for side,ix in enumerate(targets):
                pred[side,int(side==j)][:,ix]=result[:,side]
    assert motion.min()>=0 and pred.min()>=0
    return motion,pred

if __name__=='__main__':
    sham.init()
    with ProcessPoolExecutor(8,initializer=sham.init) as pool:
        for ds in sys.argv[1:] or ['phone','usc']:
            d,_,_,_,_,seeds=mech.data[ds]
            rows=[]
            for m in METHODS:
                rows.append(list(pool.map(fit,[(ds,k,m) for k in range(len(seeds))])))
                print(ds,m,len(seeds),flush=True)
            motion,pred=[np.array([[t[l] for t in block] for block in rows]).swapaxes(0,2) for l in range(2)]
            if ds=='phone':
                old=np.load(P.parent/'diag0.npz')['pred'][:,[2,1],1]
                np.testing.assert_array_equal(pred[:,:20,:2],old.transpose(2,0,1,3,4,5,6))
            np.savez_compressed(P/f'{ds}.npz',motion=motion,pred=pred,methods=METHODS,seeds=seeds,record=d.record)
            print(ds,pred.shape,flush=True)
