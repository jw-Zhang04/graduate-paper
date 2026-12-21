"""Score locked width checkpoints on their training people and on disjoint test people."""
from concurrent.futures import ProcessPoolExecutor
import sys

import numpy as np
import pandas as pd
from scipy.special import log_softmax
import torch

from train_width import OUT,FIRST,WIDTHS,ARMS,ROUTES,ce,pools,load
from objective import kl,normalized,split_kl,optimum
import wisdm

KEY = "view fold person seed width arm stop".split()


def data(ds):
    if ds=="MOT":
        d,x = pools.build(ds,verify=True)
        last = d.groupby(["person","y","trial"]).score.transform("any")
        d["view"] = np.select([d.score,~last],["index","other"],default="excluded")
        return d,x,OUT,FIRST
    assert ds=="WISDM"
    d,x,info = wisdm.build()
    pd.testing.assert_frame_equal(d,pd.read_csv(wisdm.DEST/"index.csv.gz"))
    pd.testing.assert_frame_equal(info,pd.read_csv(wisdm.DEST/"recordings.csv"))
    return d.assign(view="external"),x,wisdm.DEST,wisdm.DEST


def lower_bound(q,y,w,arm):
    a = int(arm[1:])/100
    p,r,bound = optimum(q,y,a)
    bad = p.argmax(1)!=y
    if a==.25:
        assert not bad.any()
    stats = [len(y),bad.sum(),100*np.average(bad,weights=w),
             100*np.average(q.argmax(1)!=y,weights=w),np.average(bound,weights=w),
             np.average(kl(q,np.log(r)),weights=w)]
    return (a,p,r,bound),stats


def excess(log_p,log_s,y,q,opt):
    a,p,r,bound = opt
    gap = -(1-a)*log_p[np.arange(len(y)),y]+4*a*kl(q,log_s)-bound
    np.testing.assert_allclose(gap,(1-a)*kl(p,log_p)+4*a*kl(r,log_s),atol=2e-10,rtol=0)
    assert gap.min()>-1e-9
    return gap


def groups(d,h):
    for (v,u),g in d.assign(side=d.view.where(d.fold==h,"train")).groupby(["side","person"]):
        if v=="excluded":
            continue
        y = g.y.to_numpy()
        n = np.bincount(y)
        assert len(n)==d.y.nunique() and n.min()>0
        yield v,u,g.index.to_numpy(),y,1/(len(n)*n[y])


@torch.inference_mode()
def score(job):
    ds,d,dest,source,h,stops,mode,arms = job
    x,labels,people,fold,_,_ = ce.train.tensors
    fit = fold!=h
    y = labels.numpy()
    k = int(y.max())+1
    w = ce.weights(people[fit],y[fit],k)
    with np.load(source/"targets.npz") as saved:
        q = {a:normalized(saved[a+str(h)]) for a in "DHE"}
        ref = normalized(saved["reference"])
    ref[fit] = q["E"]
    targets = ref.argmax(1)
    partitions = list(groups(d,h))
    opt,limits,rows = {},[],[]
    for arm in (ARMS[1:] if mode=="main" else ()):
        opt[arm],stats = lower_bound(q[arm[0]],y[fit],w,arm)
        limits.append([h,arm,*stats])
    for seed in ce.SEEDS:
        path = dest/f"fold{h}_{seed}"
        predictions = {}
        for stop,step in stops.items():
            for width,conditions in arms.items():
                factor = WIDTHS[width]
                for arm in conditions:
                    net,meta = load(path/f"{width}_{arm}_{step}.pt")
                    assert (meta["ds"],meta["held"],meta["seed"],meta["condition"],meta["step"],
                            meta["width"],meta["n"])==(ds,[h],seed,arm,step,factor,fit.sum())
                    assert set(meta["people"])==set(people[fit]) and set(people[fit]).isdisjoint(people[~fit])
                    z = torch.cat([net(t) for t in x.split(768)]).numpy().astype(float)
                    assert np.isfinite(z).all()
                    log_p,log_s = log_softmax(z,axis=1),log_softmax(z/2,axis=1)
                    nll = -log_p[np.arange(len(y)),y]
                    pred = z.argmax(1)
                    predictions[f"{stop}_{width}_{arm}"] = pred[~fit].astype("uint8")
                    loss = np.full(len(y),np.nan)
                    if arm in opt:
                        loss[fit] = excess(log_p[fit],log_s[fit],y[fit],q[arm[0]],opt[arm])
                    diagnostics = np.stack([*split_kl(ref,log_s,y),100*(pred==targets),loss],axis=1)
                    for view,u,i,truth,weight in partitions:
                        p = pred[i]
                        cm = np.bincount(truth*k+p,minlength=k*k).reshape(k,k)
                        f1 = 200*(cm.diagonal()/(cm.sum(0)+cm.sum(1))).mean()
                        rows.append([view,h,u,seed,width,arm,stop,step,len(i),f1,nll[i].mean(),
                                     100*(p==truth).mean(),*(weight@diagnostics[i])])
        np.savez_compressed(path/("predictions.npz" if mode=="main" else mode+".npz"),**predictions)
        print(ds,h,seed,"evaluated",flush=True)
    return rows,limits


def verify_old(scores):
    match = dict(CE="CE",E50="6_raw_E",H50="6_raw_H",D50="D",E25="T2_25_E",H25="T2_25_H",D25="T2_25_D")
    old = pd.read_csv(FIRST.parent/"factors"/"results"/"scores.csv.gz")
    new = scores.query("view!='train' and width=='base' and stop=='common'").copy()
    new["arm"] = new.arm.map(match)
    both = new.merge(old,on=["view","fold","person","seed","arm"],validate="one_to_one")
    assert len(both)==len(new)==2*24*6*7
    for a in ("F1","NLL","acc"):
        np.testing.assert_allclose(both[a+"_x"],both[a+"_y"],atol=1e-6,rtol=0)


def evaluate(ds,mode="main"):
    d,raw,dest,source = data(ds)
    steps = pd.read_csv(dest/"steps.csv",index_col="fold").to_dict("index")
    inputs = ce.worker_args(d.assign(**{"eval":False}),raw,{})
    arms = {width:ARMS for width in WIDTHS}
    if mode!="main":
        steps = {h:{"common":stops["common"]} for h,stops in steps.items()}
        if mode=="routed":
            arms = {width:ROUTES for width in WIDTHS}
            arms["base"] += ("PSD",)
        else:
            assert mode=="recipe"
            from recipe import EXTRA
            arms = {"base":EXTRA}
    jobs = [(ds,d,dest,source,h,stops,mode,arms) for h,stops in steps.items()]
    with ProcessPoolExecutor(4,initializer=ce.init_workers,initargs=inputs) as executor:
        tables,limits = zip(*executor.map(score,jobs))
    cols = KEY+"step n F1 NLL acc KL binary residual agreement excess".split()
    scores = pd.DataFrame(sum(tables,[]),columns=cols)
    assert not scores.duplicated(KEY).any()
    assert scores.groupby("view").person.nunique().eq(d.person.nunique()).all()
    if mode!="main":
        assert scores.groupby(["view","fold","person"]).size().eq(len(ce.SEEDS)*sum(map(len,arms.values()))).all()
        scores.drop(columns="excess").to_csv(dest/(mode+".csv.gz"),index=False)
        print(ds,len(scores),mode,"rows verified")
        return
    assert scores.groupby(["view","fold","person"]).size().eq(len(ce.SEEDS)*len(WIDTHS)*len(ARMS)*2).all()
    if ds=="MOT":
        verify_old(scores)
    scores.to_csv(dest/"scores.csv.gz",index=False)
    scores.groupby(["view","stop","width","arm"])[cols[len(KEY)+2:]].mean().to_csv(dest/"levels.csv")
    cols = "fold arm n conflict conflict_pct teacher_error_pct bound KL_at_optimum".split()
    pd.DataFrame(sum(limits,[]),columns=cols).to_csv(dest/"optima.csv",index=False)
    print(ds,len(scores),"rows verified")


if __name__=="__main__":
    assert sys.argv[2:] in ([],["--routed"],["--recipe"])
    evaluate(sys.argv[1],sys.argv[2][2:] if sys.argv[2:] else "main")
