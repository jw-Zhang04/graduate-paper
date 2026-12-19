"""Fresh seeds and minimum group support. Study capacity, confidence and time variation."""
import argparse
import time
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

from partitions import split_indices, head, loo, summary
from regroup import OUT, read_corrected
from source_audit import LOCAL, DATA, cached_features

REPEATS = "PQR"
SEEDS = tuple(range(13001,13007))
# arm -> width, target, renew eight time positions on each epoch
ARMS = dict(ce=(8,"ce",False),kd=(8,"kd",False),ls=(8,"ls",False),
            narrow_ce=(4,"ce",False),narrow_kd=(4,"kd",False),
            wide_ce=(16,"ce",False),wide_kd=(16,"kd",False),
            scaled=(8,"scaled",False),constant=(8,"constant",False),
            scaled_constant=(8,"scaled_constant",False),
            drop_ce=(8,"ce",False),drop_kd=(8,"kd",False),
            jitter_ce=(8,"ce",True),jitter_kd=(8,"kd",True))


def distribute(d,seed):
    rng = np.random.default_rng(seed)
    sizes = pd.crosstab(d.group,d.label)
    mixed = sizes[(sizes>0).all(axis=1)]
    assert len(mixed)==3
    places = rng.permutation(4)[:len(mixed)]
    assignment = dict(zip(mixed.index,places))
    for label,low,high,minimum in ((0,80,100,4),(1,130,160,6)):
        base = np.bincount(places,weights=mixed[label],minlength=4)
        count = np.bincount(places,minlength=4)
        pure = sizes.loc[sizes[1-label]==0,label]
        while True:
            choices = rng.integers(4,size=(1024,len(pure)))
            ok = np.ones(len(choices),dtype=bool)
            for k in range(4):
                is_k = choices==k
                n = base[k]+is_k@pure.to_numpy()
                ok &= (n>=low)&(n<=high)&(count[k]+is_k.sum(1)>=minimum)
            if ok.any():
                assignment.update(zip(pure.index,choices[np.flatnonzero(ok)[0]]))
                break
    assert len(assignment)==len(sizes)
    return d.group.map(assignment).to_numpy(int)


def designs(d):
    table = d[["clip","orig_group","group","label","index"]].copy()
    for j,s in enumerate(REPEATS):
        table[s]=distribute(d,7121208+j)
        assert table.groupby("group")[s].nunique().eq(1).all()
    return table


def targets(y,train,oof):
    sign = 2*y[:,None]-1
    goal = expit(sign*oof/2).mean()
    assert np.all(sign*train>0) and .5<goal<expit(sign*train/2).mean()
    alpha=brentq(lambda a: expit(sign*train*a/2).mean()-goal,0.,1.)
    scaled=alpha*train
    np.testing.assert_allclose(expit(sign*scaled/2).mean(),goal,rtol=0,atol=1e-11)
    def constant(m):
        p=expit(m/2)
        z=np.zeros_like(m)
        for c in (0,1):
            rows=y==c
            z[rows]=2*logit(p[rows].mean(0))
            np.testing.assert_allclose(expit(z[rows]/2).mean(0),p[rows].mean(0),atol=1e-13,rtol=0)
        return z
    return dict(kd=train,scaled=scaled,constant=constant(train),scaled_constant=constant(scaled)),alpha


def prepare():
    d,existing=read_corrected()
    x,y=cached_features(d),d.label.to_numpy()
    table=designs(d)
    ledgers,frames=[],[]
    previous=[existing[s].to_numpy() for s in "FGHIJ"]
    for s in REPEATS:
        values=table[s].to_numpy()
        for p in previous:
            assert not np.array_equal(values[:,None]==values, p[:,None]==p)
        previous.append(values)
        for f in range(4):
            tr,va=split_indices(d,table,s,f)
            n0,n1=np.bincount(y[va])
            g0,g1=[d.group.iloc[va[y[va]==k]].nunique() for k in (0,1)]
            assert 80<=n0<=100 and 130<=n1<=160 and g0>=4 and g1>=6
            with threadpool_limits(limits=20,user_api="blas"):
                z=head(x,y,tr,np.r_[tr,va])
            m=z[:len(tr)]
            oof=loo(d,x,tr)
            ts,alpha=targets(y[tr],m,oof)
            np.testing.assert_array_equal(np.argsort(m.ravel()),np.argsort(ts["scaled"].ravel()))
            frame=pd.DataFrame(dict(scheme=s,fold=f,inner=False,row=tr,raw=m[:,0],flip=m[:,1],
                                    loo_raw=oof[:,0],loo_flip=oof[:,1]))
            for name,vals in ts.items():
                if name!="kd":
                    frame[name+"_raw"],frame[name+"_flip"]=vals.T
            frames.append(frame)
            info=summary(y[va],z[len(tr):])
            ledgers.append(dict(scheme=s,fold=f,n0=n0,n1=n1,g0=g0,g1=g1,
                                train_n=len(tr),alpha=alpha,original_q=summary(y[tr],m)["mean_q"],
                                scaled_q=summary(y[tr],ts["scaled"])["mean_q"],
                                loo_q=summary(y[tr],oof)["mean_q"],**info))
            print(s,f,n0,n1,g0,g1,"scale",round(alpha,4),flush=True)
    table.to_csv(OUT/"stress_partitions.csv",index=False)
    pd.DataFrame(ledgers).to_csv(OUT/"stress_folds.csv",index=False)
    pd.concat(frames).to_csv(OUT/"stress_hints.csv.gz",index=False)


def read_design():
    d,_=read_corrected()
    table=pd.read_csv(OUT/"stress_partitions.csv")
    np.testing.assert_array_equal(designs(d),table)
    return d,table


def train():
    import torch
    from students import configure, fold_data, fit
    configure()
    d,table=read_design()
    hints=pd.read_csv(OUT/"stress_hints.csv.gz",float_precision="round_trip")
    pixels=np.load(DATA/"rlvs_full_rgb.npy",mmap_mode="r")
    np.testing.assert_array_equal(np.load(LOCAL/"offset_ids.npy"),d["index"])
    offset=np.load(LOCAL/"offset_frames.npy",mmap_mode="r")
    rows=[]
    for s in REPEATS:
        for f in range(4):
            data=fold_data(d,table,hints,pixels,s,f)
            data["hints"]["ls"]=None
            data["offsets"]=torch.from_numpy(offset[data["tr"]]).cuda()
            h=hints[(hints.scheme==s)&(hints.fold==f)]
            np.testing.assert_array_equal(h.row,data["tr"])
            for name in ("scaled","constant","scaled_constant"):
                u=h[[name+"_raw",name+"_flip"]].to_numpy()
                assert np.isfinite(u).all()
                a=torch.tensor(u,device="cuda",dtype=torch.float32)
                data["hints"][name]=torch.stack([-a/2,a/2],dim=-1)
            for seed in SEEDS:
                for arm,(width,target,jitter) in ARMS.items():
                    rec=fit("stress",s,f,seed,arm,seed,data,width=width,hint=target,jitter=jitter)
                    rows.append({**rec["config"],"seconds":rec["seconds"]})
                print("stress",s,f,seed,len(rows),time.ctime(),flush=True)
    pd.DataFrame(rows).to_csv(OUT/"runs_stress.csv",index=False)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("phase",choices=["prepare","train"])
    args=parser.parse_args()
    if args.phase=="prepare":
        with threadpool_limits(limits=1):
            prepare()
    else:
        train()
