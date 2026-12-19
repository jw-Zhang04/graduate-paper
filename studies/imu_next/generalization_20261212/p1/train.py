"""P1 fixed paired comparison. Read P0 roles and prior signal caches only."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
import sys
import numpy as np
import pandas as pd

P=Path(__file__).resolve().parent
BASE=P.parent
PHONE=BASE/'p0'/'phone'
sys.path.insert(0,str(PHONE))
from phone_common import CACHE,PRIVATE,OLD,SEEDS,FINAL,forest
from design import meta,plan,layout

H=CACHE/BASE.name/'archive'


def split():
    d=meta('dev')
    t=meta('locked')
    h=pd.read_csv(BASE/'archive.csv')
    orig=pd.read_csv(PRIVATE/'manifest.csv')
    hist=pd.read_csv(H/'qc.csv').query("qc=='ok'").reset_index(drop=True)
    pd.testing.assert_frame_equal(hist[h.columns],h,check_dtype=False)
    dev=orig[orig.part=='dev'].reset_index(drop=True)
    pd.testing.assert_frame_equal(dev[d.columns],d,check_dtype=False)
    src=pd.concat([orig,hist.assign(part='history')],ignore_index=True)
    assert not src.duplicated(['uid','timestamp']).any()
    assert src.groupby('uid').fold.nunique().max()==1 and src[['person','uid']].drop_duplicates().shape[0]==src.uid.nunique()==src.person.nunique()
    prior=pd.read_csv(PHONE/'coverage_roles.csv')
    pd.testing.assert_frame_equal(prior[['part','record','fold','person']],src[['part','record','fold','person']],check_dtype=False)
    for f in range(5):
        train=src.part.ne('locked') & src.fold.ne(f)
        test=src.part.eq('locked') & src.fold.eq(f)
        np.testing.assert_array_equal(prior['o'+str(f)],np.select([train,test],['train','test'],default='unused'))
        assert set(src.uid[train]).isdisjoint(src.uid[test])
    key=lambda a: pd.MultiIndex.from_frame(a[['uid','bout']])
    assert not hist.bout.isna().any() and not dev.bout.isna().any()
    eligible=~key(hist).isin(key(dev))
    assert eligible.sum()==763
    h.assign(add_to_diagnostic=eligible).to_csv(P/'history_roles.csv',index=False)
    groups=plan(d)
    for (u,v),frame in pd.read_csv(OLD/'roles.csv').groupby(['direction','round']):
        np.testing.assert_array_equal(d.record.to_numpy()[groups[u,v]],frame[['A','B','C']])
        tr,a,b=layout(groups[u,v])
        assert set(tr//3).isdisjoint(b)
    return d,t,h,groups,eligible


def features(path,d):
    with np.load(path) as z:
        np.testing.assert_array_equal(z['record'],d.record)
        a=z['acc'][:,:2].transpose(1,0,2,3)
        sound=np.broadcast_to(z['natural'],(2,len(d),3,52))
        lat=np.broadcast_to(z['latitude'][None,:,None,None],(2,len(d),3,1))
        return np.concatenate([a,sound,lat],axis=-1)


def init(values):
    global X,Y,T,SH,G,USE,FOLD,TF,PERSON
    X,Y,T,SH,G,USE,FOLD,TF,PERSON=values


def work(job):
    stage,i,m,k=job
    if stage=='outer':
        a=FOLD!=i
        y=Y[a].copy()
        if m==1:
            rng=np.random.default_rng(73501+k)
            for person in np.unique(PERSON[a]):
                idx=np.flatnonzero(PERSON[a]==person)
                y[idx]=rng.permutation(y[idx])
        model=forest(FINAL[k],1).fit(X[m,a].reshape(-1,119),np.repeat(y,3))
        return job,model.predict(T[m,TF==i].reshape(-1,119)).reshape(-1,3),None
    u,v=divmod(i,3)
    tr,a,b=layout(G[u,v])
    tr=np.r_[tr,(3*USE[:,None]+np.arange(3)).ravel()]
    assert not np.intersect1d(tr//3,b).size and np.array_equal(tr[:4*len(a):4],3*a+1)
    x=X[m].reshape(-1,119)[tr]
    y=Y[tr//3]
    assert np.array_equal(Y[a],Y[b])
    model=forest(SEEDS[k],1).fit(x,y)
    q=np.broadcast_to(X[m,b][:,::2],(2,2,len(b),2,119)).copy()
    q[...,66:118]=np.stack([SH[a],SH[b]]).transpose(0,2,1,3,4)
    target=q.reshape(-1,119)
    # Each leaf is pure. With class weights constant within a pure leaf,
    # the paired row supplies 1/occupancy of its tree's vote.
    leaves=model.apply(np.vstack([x,target]))
    leaves+=np.arange(leaves.shape[1])*(leaves.max()+1)
    train,test=leaves[:len(x)],leaves[len(x):]
    labels=np.full(leaves.max()+1,-1,dtype=int)
    labels[train]=y[:,None]
    assert (labels[train]==y[:,None]).all()
    votes=labels[test]
    keys=votes+15*np.arange(len(test))[:,None]
    proba=np.bincount(keys.ravel(),minlength=len(test)*15).reshape(-1,15)/128
    np.testing.assert_array_equal(proba,model.predict_proba(target))
    idx=np.tile(np.repeat(np.arange(len(a))*4,2),4)
    count=np.bincount(train.ravel(),minlength=len(labels))
    weights=((test==train[idx])/count[test]).mean(1)
    shape=(2,2,len(a),2)
    return job,proba.argmax(1).reshape(shape),weights.reshape(shape).mean(-1)


def main():
    d,t,h,g,use=split()
    print('Frozen roles',len(d),len(t),use.sum(),flush=True)
    ext=pd.concat([d,h],ignore_index=True)
    x=np.concatenate([features(PRIVATE/'dev.npz',d),features(H/'features.npz',h)],axis=1)
    test=features(PRIVATE/'locked.npz',t)
    with np.load(PRIVATE/'dev.npz') as z:
        sh=z['shifts'][:,[0,3]]
        np.testing.assert_array_equal(sh[:,0],z['natural'][:,::2])
    args=(x,ext.class_id.to_numpy(),test,sh,g,np.flatnonzero(use)+len(d),
          ext.fold.to_numpy(),t.fold.to_numpy(),ext.person.to_numpy())
    pred=np.full((2,40,2,2,2,len(d),2),-1,np.int8)
    mid=np.zeros((2,40,2,2,2,len(d)))
    outer=np.full((2,40,len(t),3),-1,np.int8)
    jobs=list(product(['diag'],range(6),range(2),range(40)))+list(product(['outer'],range(5),range(2),range(40)))
    with ProcessPoolExecutor(max_workers=8,initializer=init,initargs=(args,)) as pool:
        for n,((stage,i,m,k),p,w) in enumerate(pool.map(work,jobs,chunksize=2),1):
            if stage=='diag':
                u,v=divmod(i,3)
                b=g[u,v,:,1]
                assert (pred[u,k,m][:,:,b]==-1).all()
                pred[u,k,m][:,:,b]=p
                mid[u,k,m][:,:,b]=w
            else:
                outer[m,k,t.fold==i]=p
            if n%80==0: print(n,'of',len(jobs),flush=True)
            if n==480:
                assert pred.min()>=0
                np.savez_compressed(P/'diagnostic.npz',pred=pred,mid=mid,record=d.record.to_numpy(),seeds=SEEDS)
    assert outer.min()>=0
    np.savez_compressed(P/'outer.npz',pred=outer,record=t.record.to_numpy(),seeds=FINAL,methods=['native','permuted_g'])


if __name__=='__main__':
    main()
