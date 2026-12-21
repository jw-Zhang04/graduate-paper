"""Cross frozen H/E encoders and re-fitted H/E heads on unaugmented training windows."""
from concurrent.futures import ProcessPoolExecutor
import sys

import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize
from scipy.special import log_softmax

from score_width import WIDTHS,ce,data,groups,load,normalized
from objective import kl

RIDGE = .001


def solve(x,y,w,q):
    k = q.shape[1]
    target = q+.5*np.eye(k)[y]
    def objective(theta):
        beta = theta.reshape(-1,k)
        z = x@beta
        z -= z.max(1,keepdims=True)
        s = np.exp(.5*z)
        p = s*s
        a,b = p.sum(1),s.sum(1)
        penalty = RIDGE*beta[:-1]
        loss = w@(.5*np.log(a)+2*np.log(b)-np.einsum("ij,ij->i",target,z))
        residual = .5*p/a[:,None]+s/b[:,None]-target
        grad = x.T@(w[:,None]*residual)
        grad[:-1] += penalty
        return loss+.5*(penalty*beta[:-1]).sum(),grad.ravel()
    result = minimize(objective,np.zeros(x.shape[1]*k),jac=True,method="L-BFGS-B",
                      options={"ftol":1e-13,"gtol":1e-8,"maxiter":1500,"maxcor":20})
    error = abs(result.jac).max()
    assert result.success and error<2e-6, (result.message,error)
    beta = result.x.reshape(-1,k)
    # Verify the fast objective against the two original cross-entropies.
    z = x@beta
    loss = -.5*log_softmax(z,axis=1)[np.arange(len(y)),y]-2*(q*log_softmax(z/2,axis=1)).sum(1)
    np.testing.assert_allclose(w@loss+.5*RIDGE*(beta[:-1]**2).sum(),result.fun,atol=1e-10,rtol=0)
    return beta,result.nit,error


@torch.inference_mode()
def features(net,x,fit,w):
    rows = []
    hook = net.head.register_forward_pre_hook(lambda layer,args: rows.append(args[0]))
    logits = torch.cat([net(chunk) for chunk in x.split(768)])
    hook.remove()
    raw = torch.cat(rows)
    torch.testing.assert_close(net.head(raw),logits,rtol=1e-5,atol=1e-5)
    a = raw.numpy().astype(float)
    a -= w@a[fit]
    a /= np.maximum(np.sqrt(w@(a[fit]**2)),1e-6)
    return np.c_[a,np.ones(len(a))]


def probe(job):
    d,dest,h,seed,step,width = job
    x,yt,people,fold,archive,_ = ce.train.tensors
    y = yt.numpy()
    fit = fold!=h
    w = ce.weights(people[fit],y[fit],d.y.nunique())
    w /= w.sum()
    q = {a:normalized(archive[a+str(h)]) for a in "HE"}
    ref = archive["reference"].copy()
    ref[fit] = q["E"]
    ref = normalized(ref)
    parts = list(groups(d,h))
    rows,checks = [],[]
    for encoder in "HE":
        net,info = load(dest/f"fold{h}_{seed}"/f"{width}_{encoder}50_{step}.pt")
        assert info["people"]==np.unique(people[fit]).tolist() and info["step"]==step
        design = features(net,x,fit,w)
        tr = design[fit]
        tilt = tr.T@(w[:,None]*(q["E"]-q["H"]))
        assert abs(tilt[-1]).max()<1e-7
        coeff = {}
        for head in "HE":
            beta,nit,error = solve(tr,y[fit],w,q[head])
            coeff[head] = beta
            z = design@beta
            teacher_gap = kl(ref,log_softmax(z/2,axis=1))
            for v,u,i,truth,weight in parts:
                f1,nll = ce.train.by_person(z[i],truth,people[i])
                rows.append((v,h,u,seed,width,encoder,head,f1,nll,weight@teacher_gap[i]))
            checks.append([h,seed,width,encoder,head,nit,error])
        shift = coeff["E"]-coeff["H"]
        gain = (tilt*shift).sum()
        direct = w@(((q["E"]-q["H"])*(tr@shift)).sum(1))
        np.testing.assert_allclose(gain,direct,atol=1e-12,rtol=0)
        assert gain>=RIDGE*(shift[:-1]**2).sum()-1e-5
        for row in checks[-2:]:
            row.extend([np.linalg.norm(tilt),gain])
    return rows,checks


def factorial(hh,he,eh,ee):
    effects = {"diagonal":ee-hh,"head":((he-hh)+(ee-eh))/2,"encoder":((eh-hh)+(ee-he))/2,
               "interaction":(ee-eh)-(he-hh)}
    np.testing.assert_allclose(effects["head"]+effects["encoder"],effects["diagonal"],atol=1e-11)
    return effects


def decompose(scores,dest):
    keys = ["view","fold","person","seed","width"]
    s = scores.pivot(index=keys,columns=["encoder","head"],values=["F1","NLL","KL"])
    hh,he,eh,ee = [s.xs((a,b),axis=1,level=(1,2)) for a in "HE" for b in "HE"]
    effects = factorial(hh,he,eh,ee)
    full = pd.read_csv(dest/"scores.csv.gz").query("stop=='common' and arm in ['H50','E50']")
    baseline = full.pivot(index=keys,columns="arm",values=["F1","NLL","KL"])
    effects["original"] = baseline.xs("E50",axis=1,level=1)-baseline.xs("H50",axis=1,level=1)
    assert effects["original"].index.equals(hh.index)
    summarize(effects,dest/"probe_effects.csv")


def summarize(effects,path):
    rows = []
    draws = {}
    for name,t in effects.items():
        assert np.isfinite(t.to_numpy()).all()
        for (view,width),g in t.groupby(["view","width"]):
            per = g.groupby("person").mean()
            if view!="train":
                n = len(per)
                if n not in draws:
                    draws[n] = np.random.default_rng(20261222).multinomial(n,np.full(n,1/n),size=20000)/n
                lo,hi = np.quantile(draws[n]@per.to_numpy(),[.025,.975],axis=0)
            else:
                lo,hi = np.full((2,len(per.columns)),np.nan)
            for j,col in enumerate(g):
                rows.append((view,width,name,col,per[col].mean(),lo[j],hi[j],(per[col]>1e-9).sum(),
                             (per[col]< -1e-9).sum(),(g.groupby("seed")[col].mean()>0).sum()))
    out = pd.DataFrame(rows,columns="view width term metric mean lo hi up down seeds_up".split())
    out.to_csv(path,index=False)
    print(out.query("view!='train' and metric=='F1'").pivot(index=["view","width"],columns="term",values="mean").round(4))


if __name__=="__main__":
    ds = sys.argv[1]
    d,raw,dest,source = data(ds)
    steps = pd.read_csv(dest/"steps.csv",index_col="fold").common
    with np.load(source/"targets.npz") as saved:
        archive = {a:saved[a] for a in ["reference"]+[name+str(h) for h in steps.index for name in "HE"]}
    args = ce.worker_args(d.assign(**{"eval":False}),raw,archive)
    jobs = [(d,dest,h,seed,step,width) for width in WIDTHS for seed in ce.SEEDS for h,step in steps.items()]
    tables,checks = [],[]
    with ProcessPoolExecutor(6,initializer=ce.init_workers,initargs=args) as pool:
        for r,a in pool.map(probe,jobs):
            tables.extend(r)
            checks.extend(a)
            if len(checks)%48==0:
                print(ds,len(checks),"heads fitted",flush=True)
    cols = "view fold person seed width encoder head F1 NLL KL".split()
    scores = pd.DataFrame(tables,columns=cols)
    assert not scores.duplicated(cols[:-3]).any() and len(checks)==4*len(jobs)
    scores.to_csv(dest/"probe.csv.gz",index=False)
    cols = "fold seed width encoder head iterations gradient_inf tilt_norm gain".split()
    pd.DataFrame(checks,columns=cols).to_csv(dest/"solver.csv",index=False)
    decompose(scores,dest)
