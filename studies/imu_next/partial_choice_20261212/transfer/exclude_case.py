"""Drop one flagged device user in the main and crossed fits, without changing the cohort."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from train import HERE, PRIVATE, SEEDS, NEW, meta, tests, forest, persist
import fit
from design import METHODS,LEVELS,layout,plan,macro,K
from select_model import best

DROP=50
CELLS=("AA","AB","BA","BB")
VIEWS=(0,83)
ORDER=np.array([1,2,0])


def init(folder):
    global LIMIT, DEV, X, EDGE, T, Y, ROLES
    LIMIT=threadpool_limits(limits=1)
    DEV=meta("dev")
    Y=DEV.class_id.to_numpy(np.int8)
    X,full=fit.features(folder,DEV,"dev")
    EDGE=np.take(full,[LEVELS.index(v) for v in VIEWS],axis=2)
    ROLES=plan(DEV)
    old=meta("locked")
    t=tests()
    original=fit.features(folder,old,"locked")
    with np.load(folder/"transfer"/"natural.npz") as z:
        np.testing.assert_array_equal(z["record"],t.record)
        fresh=np.empty((3,len(t),3,119),np.float32)
        fresh[...,:66]=z["acc"].transpose(1,0,2,3)
        fresh[...,66:118]=z["natural"]
        fresh[...,118]=z["latitude"][:,None]
    T=np.concatenate([original[:,old.person!=DROP],
                      fresh[:,(t.person!=DROP)&(t.status!="new_person")]],axis=1)


def work(task):
    turn,u,k=task
    keep=DEV.person.to_numpy()!=DROP
    if turn<6:
        block=ROLES[turn//3,turn%3]
        train,a,b=layout(block[keep[block[:,0]]])
        assert len(a)==len(b)==193 and len(train)==772 and keep[train//3].all()
        np.testing.assert_array_equal(Y[a],Y[b])
        cells=[]
        for m,s in ((a,a),(a,b),(b,a),(b,b)):
            v=EDGE[u,m].copy()
            v[...,66:118]=EDGE[u,s,:,:,66:118]
            cells.append(v)
        queries=np.stack(cells).reshape(-1,119)
        seeds=SEEDS
    else:
        train=(3*np.flatnonzero(keep)[:,None]+np.arange(3)).ravel()
        assert len(train)==3*579 and keep[train//3].all()
        queries=T[u].reshape(-1,119)
        seeds=NEW
    x=X[u].reshape(-1,119)[train]
    y=Y[train//3]
    assert len(np.unique(y))==K
    out=[forest(seed,1).fit(x,y).predict(queries) for seed in seeds[k:k+4]]
    return turn,u,k,np.array(out,np.int8)


def refit(cache,workers):
    dev=meta("dev")
    keep=dev.person.to_numpy()!=DROP
    ids=np.flatnonzero(keep)
    groups=plan(dev)
    old=meta("locked")
    t=tests()
    i=np.flatnonzero(old.person.to_numpy()!=DROP)
    j=np.flatnonzero((t.person.to_numpy()!=DROP)&(t.status.to_numpy()!="new_person"))
    inner=np.full((2,len(SEEDS),3,4,2,len(ids),2),-1,np.int8)
    outer=np.full((len(NEW),3,len(i)+len(j),3),-1,np.int8)
    jobs=product(range(7),range(3),range(0,len(SEEDS),4))
    stamp=time.monotonic()
    with ProcessPoolExecutor(max_workers=workers,initializer=init,initargs=(cache/PRIVATE,)) as pool:
        for turn,u,k,p in pool.map(work,jobs):
            if turn<6:
                d,r=divmod(turn,3)
                block=groups[d,r]
                _,a,b=layout(block[keep[block[:,0]]])
                cells=p.reshape(len(p),4,len(a),2,2)
                for c,idx in enumerate((a,a,b,b)):
                    pos=np.searchsorted(ids,idx)
                    np.testing.assert_array_equal(ids[pos],idx)
                    view=inner[d,k:k+len(p),u,c]
                    assert (view[:,:,pos,:]==-1).all()
                    view[:,:,pos,:]=cells[:,c].swapaxes(1,2)
            else:
                outer[k:k+len(p),u]=p.reshape(len(p),-1,3)
            if u==2 and k==36:
                print("Without",DROP,"task",turn+1,"of 7",round(time.monotonic()-stamp,1),"seconds",flush=True)
    assert inner.min()>=0 and outer.min()>=0
    persist(HERE/"excluded_person.npz",removed=DROP,methods=METHODS,cells=CELLS,levels=VIEWS,
            dev_ids=ids,old_ids=i,new_ids=j,inner=inner,outer=outer,seeds=SEEDS,final=NEW)


def inner_effect(t,p,rms,tag):
    y=np.repeat(t.class_id.to_numpy(),2)
    table=macro(y,p.reshape(*p.shape[:-2],-1)).mean(axis=0)
    dif=table[:,0]-table[:,1]
    movement=dif[:,:,1]-dif[:,:,0]
    d=movement.mean(axis=0)
    s=dif.mean(axis=0)
    row=dict(condition=tag,people=t.person.nunique(),records=len(t),start=s[0,0],end=s[0,1],
             A=d[0],B=d[3],excess=d[0]-d[3],cross_A=d[0]-d[1],cross_B=d[2]-d[3],
             positive_E=int((movement[:,0]>movement[:,3]).sum()),
             positive_crossed_B=int((movement[:,2]>movement[:,3]).sum()))
    for i,h in enumerate(VIEWS):
        for c,letter in ((0,"A"),(3,"B")):
            x=table[:,:2,c,i].mean(axis=0)
            third=macro(y,rms[:,:,c//3,i].reshape(2,len(SEEDS),-1)).mean()
            row[f"{letter}{h}"]=METHODS[ORDER[best(np.r_[x,third][ORDER])]]
    return row


def summarize():
    dev,old,t=meta("dev"),meta("locked"),tests()
    with np.load(HERE/"excluded_person.npz") as z:
        idx,i,j=z["dev_ids"],z["old_ids"],z["new_ids"]
        for k,v in (("seeds",SEEDS),("final",NEW),("removed",DROP),("levels",VIEWS),("methods",METHODS)):
            np.testing.assert_array_equal(z[k],v)
        p,out=z["inner"],z["outer"]
    np.testing.assert_array_equal(idx,np.flatnonzero(dev.person.to_numpy()!=DROP))
    np.testing.assert_array_equal(i,np.flatnonzero(old.person.to_numpy()!=DROP))
    np.testing.assert_array_equal(j,np.flatnonzero((t.person.to_numpy()!=DROP)&(t.status.to_numpy()!="new_person")))
    with np.load(HERE.parent/"diagnostics"/"crossed_trees128.npz") as c,np.load(fit.key("roles",-1)) as a:
        p0=np.take(c["pred"],[0,3],axis=4)
        rms=np.take(a["pred"][:,0,2],[0,3,5,8],axis=2).reshape(2,len(SEEDS),2,2,len(dev),2)
    rows=[inner_effect(dev,p0,rms,"original"),
          inner_effect(dev.iloc[idx],p0[...,idx,:],rms[...,idx,:],"score_only"),
          inner_effect(dev.iloc[idx],p[:,:,:2],np.take(p[:,:,2],[0,3],axis=2),"refitted")]
    with np.load(HERE/"bridge.npz") as a,np.load(HERE/"regular.npz") as b:
        orig=a["old_pred"][0][:,::-1]
        new=b["pred"][0][:,1::-1]
    results=[]
    for name,table,base,fit_pred,ids in (("original",old,orig,out[:,:,:len(i)],i),
                                         ("additional",t,new,out[:,:,len(i):],j)):
        y=np.repeat(table.class_id.to_numpy()[ids],3)
        for kind,x in (("score_only",base[:,:,ids]),("refitted",fit_pred)):
            s=macro(y,x.reshape(len(NEW),x.shape[1],-1))
            results.append(dict(batch=name,condition=kind,records=len(ids),native=s[:,0].mean(),
                                common_g=s[:,1].mean(),g_minus_native=(s[:,1]-s[:,0]).mean(),
                                rms=s[:,2].mean() if x.shape[1]==3 else np.nan))
    for table,name in ((rows,"excluded_inner"),(results,"excluded_outer")):
        df=pd.DataFrame(table)
        df.to_csv(HERE/(name+".csv"),index=False,float_format="%.12g")
        print(df.round(4).to_string(index=False))


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("cache",type=Path)
    parser.add_argument("--jobs",type=int,default=4)
    parser.add_argument("--replay",action="store_true")
    opts=parser.parse_args()
    if not opts.replay:
        refit(opts.cache,opts.jobs)
    summarize()
