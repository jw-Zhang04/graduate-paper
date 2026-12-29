"""CPU-only Stage-3 contract regression tests; never fit models or read real outer logits."""
import argparse, itertools, json, os, sys, tempfile
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from sklearn.metrics import f1_score
HERE=Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:sys.path.insert(0,str(HERE.parent))
from validation_20261229 import perf3_run as r,perf3_targets as o
from capacity_review_20261229.train import labels as legacy

def target_check():
    rng=np.random.default_rng(61805)
    counts={}
    for k in (5,6):
        t=pd.DataFrame([(p,y) for p in range(8) for y in range(k) for _ in range(3)],columns=["person","y"])
        ids=np.resize(rng.permutation(len(t)),7*96).reshape(7,96)
        e={a:rng.dirichlet(np.arange(1,k+1)*.8,size=ids.size).astype("float32") for a in (3,6)}
        owner=((t.person+t.y)%8).to_numpy()
        pairs=[(a,v) for a,vs in o.GRIDS.items() if a not in o.KL_ARMS for v in vs]
        q=o.generalized_targets(t,ids,e,owner,pairs)
        old={a:legacy(t,ids,e[a],owner) for a in (3,6)}
        same={("CE",0.):old[6]["Hard"],("LS",.1):old[6]["LS10"],("Mass",0.):old[6]["Mass"]}
        for a in (3,6):
            for label in ("Prior","SFixed"):same[label+str(a),.1]=old[a][label]
        for key,ref in same.items():np.testing.assert_array_equal(q[key],ref)
        counts[k]=dict(targets=len(q),bitwise_fixed_anchors=len(same))
    return counts


def loss_check():
    rng=np.random.default_rng(776)
    k=6;n=31
    y=torch.arange(n)%k
    raw=rng.normal(size=(n,k)).astype("float64")
    t0=torch.softmax(torch.from_numpy(raw)/2,1);w=torch.from_numpy(rng.uniform(.2,2.,size=n))
    ids=torch.arange(n); wr=w/w.sum();beta=float(np.float32(.42))
    output=[]
    for a in o.KL_ARMS:
        for val in o.GRIDS[a]:
            z=torch.tensor(rng.normal(size=(n,k)),requires_grad=True)
            loss=o.kd_loss(val) if a in ("KD","LowKD") else o.criterion(a,val,beta,1200)
            got=loss("Q",z,ids,y,w,{"Q":t0})[0]
            hard=(wr*(-F.log_softmax(z,1)[ids,y])).sum()
            if a!="DIST":
                soft=(-(t0*F.log_softmax(z/2,1)).sum(1))
                if a=="DKD":
                    keep=~F.one_hot(y,k).bool(); tcond=t0[keep].view(n,k-1)
                    scale=tcond.sum(1)
                    cond=(-(tcond/scale[:,None])*F.log_softmax((z/2)[keep].view(n,k-1),1)).sum(1)
                    soft=soft+(beta-scale)*cond
                ref=(1-val)*hard+4*val*(wr*soft).sum()
            else:
                p=z.softmax(1);tn=torch.from_numpy(raw).softmax(1)
                def corr(a,b):
                    a=a-a.mean(1,keepdim=True);b=b-b.mean(1,keepdim=True)
                    return (a*b).sum(1)/((a*a).sum(1).sqrt()*(b*b).sum(1).sqrt()+1e-8)
                ref=hard+val*((1-corr(p,tn).mean())+(1-corr(p.T,tn.T).mean()))
            g1=torch.autograd.grad(got,z,retain_graph=True)[0];g2=torch.autograd.grad(ref,z)[0]
            np.testing.assert_allclose(got.detach(),ref.detach(),rtol=1e-10,atol=1e-10)
            np.testing.assert_allclose(g1,g2,rtol=1e-8,atol=1e-11)
            output.append([a,val])
    return len(output)


def cpu_solver_adapter():
    k=5;n=600
    t=pd.DataFrame([(i,j) for i in range(6) for j in range(k)],columns=["person","y"])
    ids=(torch.arange(n*96)%len(t)).reshape(n,96)
    native=np.broadcast_to(np.array([.09,.12,.18,.25,.36],np.float32),(n*96,k))
    alt=np.broadcast_to(np.array([.36,.25,.18,.12,.09],np.float32),(n*96,k))
    e={3:alt,6:alt}; baseline_e={3:native,6:alt}
    test=torch.zeros(71,1)
    seen=[];completed=[];labels=[]
    def mocksolve(train,t,held,key,seed,n_,q,*,presentations,width,criterion):
        assert held is test and all(v.shape==(n*96,k) for v in q.values())
        if criterion is o.base.soft_ce:seen.append("soft")
        else:np.testing.assert_array_equal(q["Q0"],native);seen.append("native")
        labels.extend(q.keys())
        return {},{a:np.full((len(held),k),len(seen),dtype=np.float32) for a in q},{},{}
    cases={"A":("CE",0.),"B":("KD",.1),"C":("LowKD",.1),"D":("LowKD",.025),"E":("DKD",.25),"F":("DIST",2.)}
    with patch.object(o.tc,"solve",mocksolve):
        z=o.solve_cases(None,t,test,2,24101,n,1,(None,[ids],None),e,t.person.to_numpy(),cases,
                        baseline_e=baseline_e,baseline_axis=3,on_complete=lambda d:completed.extend(d))
    assert z.keys()==cases.keys() and set(completed)==set(cases) and seen==["soft"]+["native"]*4
    assert "CE" not in labels and np.array_equal(z["B"],z["C"])
    return {"logical":len(cases),"physical_objective_groups":len(seen)}


def nesting_checks(tmp):
    ds="KU"; h=0;w=1;k=5;rng=np.random.default_rng(24001)
    ev=pd.DataFrame([(f,10*f+person,y) for f in r.FOLDS for person in range(f+1)
                     for y in range(k) for _ in range(1+f+(person%2))],columns=["fold","person","y"])
    st=r.Study.__new__(r.Study);st.ds=ds;st.stamp="synthetic-only";st.d=ev;st.ev=ev;st.k=k
    st.vtable={v:ev[ev.fold.eq(v)].reset_index(drop=True) for v in r.FOLDS}
    st.recipe=pd.DataFrame([dict(ds=ds,h=g,use_extra=1) for g in r.FOLDS]).set_index(["ds","h"])
    expected={}
    for seed in r.INNER:
        expected[seed]={}
        for pair,v in r.pairs_for(h):
            held=st.vtable[v];z=rng.normal(size=(len(held),k))
            pp=held.person.to_numpy();y=held.y.to_numpy()
            for p in set(pp):
                ix=pp==p;expected[seed][p]=100*f1_score(y[ix],z[ix].argmax(1),labels=np.arange(k),average="macro")
            path=r.inner_path(ds,pair,v,1,seed,w,1200,"LS",.1)
            r.atomic_npz(path,stamp=st.stamp,ds=ds,meta=np.array([*pair,v,1,seed,w,1200]),case=r.target_key("LS",.1),
                         person=pp,y=y,z=z)
    val=st.score(h,1,"LS",.1,1200)
    assert abs(val-pd.DataFrame(expected).mean(axis=1).mean())<1e-12
    file=r.inner_path(ds,(1,2),3,1,r.INNER[0],w,1200,"LS",.1)
    with np.load(file,allow_pickle=False) as f:
        try:r.check_file(f,"wrong",ds,(1,2),3,1,r.INNER[0],1,1200,"LS",.1,st.vtable[3],k)
        except ValueError:pass
        else:raise AssertionError("accepted stale signature")
    assert r.select({.1:85.00,.05:85.099,.2:84.},(.1,.05,.2))==.1
    assert r.select({.1:85.00,.05:85.10,.2:84.},(.1,.05,.2))==.05
    assert r.select({600:79.90,1200:79.901,2400:80.},r.LENGTHS)==1200
    assert r.select({600:79.899,1200:79.89,2400:80.},r.LENGTHS)==2400
    assert r.target_key("LowKD",.1)==r.target_key("KD",.1)
    assert r.target_key("LowKD",.025)!=r.target_key("LowKD",.05)
    for h in r.FOLDS:
        lanes=r.pairs_for(h)
        assert len(lanes)==3 and {v for _,v in lanes}==set(r.FOLDS)-{h}
        assert all(len(set((h,v,*pair)))==4 for pair,v in lanes)
    # Full 3+2 versus 1+2 gate at the decision layer; no real predictions.
    def fake_score(h,w,a,v,n):
        best=o.GRIDS[a][0]
        return 80+.1*(v==best)+.02*(n==2400)
    st.score=fake_score
    ss=st.strengths();ls=st.lengths(ss)
    assert len(ls)==4*2*len(o.GRIDS) and set(ls.steps)=={600}
    audits=pd.read_csv(r.ROOT/"selection"/f"{ds}_strength_candidates.csv")
    assert audits.groupby(["h","width","arm"]).selected.sum().eq(1).all()
    held=pd.read_csv(r.ROOT/"selection"/f"{ds}_calibration.csv")
    assert len(held)==9*len(ls) and not held.h.eq(held.inner_validation_fold).any()
    return {"nested_locks_per_library":len(ls),"source_manifest_rows_per_library":len(held),"strict_margin_checks":4}


def outer_resume():
    # Entire fixture is synthetic; GPU and real logits cannot be reached.
    ds="KU"; k=5; seed=9101; w=1; st=r.Study.__new__(r.Study);st.k=k;st.ds=ds;st.stamp="synthetic"
    st.ev=pd.DataFrame([(h,p+2*h,y) for h in r.FOLDS for p in range(2) for y in range(k)],
                       columns=["fold","person","y"])
    st.vtable={h:st.ev.loc[st.ev.fold.eq(h)].reset_index(drop=True) for h in r.FOLDS}
    st.recipe=pd.DataFrame([dict(ds=ds,h=h,use_extra=1) for h in r.FOLDS]).set_index(["ds","h"])
    st.query=torch.arange(len(st.ev))[:,None]
    ls=pd.DataFrame([dict(h=h,width=w,arm=a,value=o.GRIDS[a][0],steps=1200)
                     for h in r.FOLDS for a in o.GRIDS]).set_index(["h","width","arm"])
    pool_calls=[];fit_calls=[]
    def pool(pair,m,key):
        h=next(iter(set(r.FOLDS)-set(pair)));assert key==40+h and m==1
        t=st.ev.loc[st.ev.fold.isin(pair)].reset_index(drop=True);pool_calls.append(h)
        return t,torch.zeros(len(t),1),None,None,None,None
    st.training_pool=pool
    fixed=r.ROOT/"fixed_fake";fixed.mkdir()
    for h in r.FOLDS:
        held=st.vtable[h];z=np.zeros((len(held),k),np.float32)
        r.atomic_npz(fixed/f"{ds}_{h}_{seed}_1200_w1.npz",person=held.person.to_numpy(),y=held.y.to_numpy(),mixed=1,
                     **{b:z+1 for b in r.FIXED_KEYS.values()})
    def fake_stream(x,key,s,n,k2,**kw):
        return None,[torch.zeros(n,1) for _ in range(4)],None
    def fake_solve(x,t,test,key,s,n,w,sched,q,owner,cases,*,on_complete):
        assert s==seed and n==1200 and w==1 and set(cases)==set(o.KL_ARMS)
        assert set(t.person).isdisjoint(st.vtable[key].person)
        fit_calls.append(key)
        on_complete({a:np.full((len(test),k),5.,np.float32) for a in cases})
    with ExitStack() as stack:
        stack.enter_context(patch.object(r,"SEEDS",(seed,)));stack.enter_context(patch.object(r,"WIDTHS",(w,)))
        stack.enter_context(patch.object(torch.Tensor,"cuda",lambda self:self))
        stack.enter_context(patch.object(r.mech,"path",lambda ds,h,s,n,w:fixed/f"{ds}_{h}_{s}_{n}_w{w}.npz"))
        stack.enter_context(patch.object(r.tc,"streams",fake_stream))
        stack.enter_context(patch.object(r.mech,"score_stream",lambda *args:{3:np.empty((0,k)),6:np.empty((0,k))}))
        stack.enter_context(patch.object(r.obj,"solve_cases",fake_solve))
        st.outer(ls,True);st.outer(ls,True)
    assert pool_calls==list(r.FOLDS) and fit_calls==list(r.FOLDS)
    for h in r.FOLDS:
        with np.load(r.outer_path(ds,h,seed,w),allow_pickle=False) as f:
            assert set(f["completed"].tolist())==set(o.GRIDS)
            assert len([s for s in f["sources"] if str(s).startswith("fixed:")])==7
            assert np.all(f["KD"]==5) and np.all(f["Prior6"]==1)
    return {"outer_cells":len(r.FOLDS),"duplicate_fits_on_resume":0}



def physical_inner_resume():
    ds="AICOS"; k=5;seed=24101;st=r.Study.__new__(r.Study);st.ds=ds;st.stamp="synthetic2";st.k=k
    st.ev=pd.DataFrame([(f,100*f+p,y) for f in r.FOLDS for p in range(3) for y in range(k) for _ in range(f+1)],
                       columns=["fold","person","y"]);st.d=st.ev
    st.query=torch.arange(len(st.ev))[:,None]
    st.vtable={f:st.ev.loc[st.ev.fold.eq(f)].reset_index(drop=True) for f in r.FOLDS}
    st.recipe=pd.DataFrame([dict(ds=ds,h=h,use_extra=1) for h in r.FOLDS]).set_index(["ds","h"])
    seen=[];poolbuild=[]
    def pool(pair,m,key):
        assert key==20+10*pair[0]+pair[1] and m==1;poolbuild.append(pair)
        t=st.ev.loc[st.ev.fold.isin(pair)].reset_index(drop=True)
        return t,torch.zeros(len(t),1),None,None,None,None
    st.training_pool=pool
    def fake_stream(x,key,s,n,k2,**kw):
        return None,[torch.zeros(n,1) for _ in range(4)],None
    def fake_solve(x,t,test,key,s,n,w,sched,q,owner,cases,*,on_complete):
        assert len(cases)==1 and list(cases)==["KDv0100"] and s==seed and w==1 and n==1200
        seen.append(key)
        # The synthetic tensor's IDs certify exact evaluation fold and within-fold output ordering.
        z=np.broadcast_to(test.numpy().astype("float32"),(len(test),k)).copy()
        on_complete({next(iter(cases)):z})
    with ExitStack() as stack:
        stack.enter_context(patch.object(r,"INNER",(seed,)));stack.enter_context(patch.object(r,"WIDTHS",(1,)))
        stack.enter_context(patch.object(r,"GRIDS",{"KD":(.1,),"LowKD":(.1,)}))
        stack.enter_context(patch.object(torch.Tensor,"cuda",lambda self:self))
        stack.enter_context(patch.object(r.tc,"streams",fake_stream))
        stack.enter_context(patch.object(r.mech,"score_stream",lambda *args:{3:np.empty((0,k)),6:np.empty((0,k))}))
        stack.enter_context(patch.object(r.obj,"solve_cases",fake_solve))
        st.inner("strength");st.inner("strength")
    assert len(poolbuild)==len(seen)==6
    checked=0
    for h in r.FOLDS:
        for pair,v in r.pairs_for(h):
            held=st.vtable[v]
            with np.load(r.inner_path(ds,pair,v,1,seed,1,1200,"LowKD",.1),allow_pickle=False) as f:
                z=r.check_file(f,st.stamp,ds,pair,v,1,seed,1,1200,"LowKD",.1,held,k)
                np.testing.assert_array_equal(z[:,0],st.ev.index[st.ev.fold.eq(v)].to_numpy())
            checked+=1
    return {"physical_fits":len(seen),"distinct_held_files":checked,"duplicate_fits_on_resume":0}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tmp-parent",type=Path,default=None)
    ap.add_argument("--real-pools",action="store_true",help="also check frozen input rosters/IDs, without scoring")
    ap.add_argument("--receipt",action="store_true",help="write perf3_cpu_receipt.json beside this runner")
    args=ap.parse_args()
    torch.set_num_threads(1)
    checks={"fixed_target_regression":target_check(),"loss_and_gradient":loss_check(),
            "native_logit_adapter":cpu_solver_adapter()}
    with tempfile.TemporaryDirectory(dir=args.tmp_parent,prefix="perf3_test_") as d,patch.object(r,"ROOT",Path(d)),patch.object(r,"HERE",Path(d)):
        checks["selection"]=nesting_checks(Path(d));checks["resume"]=outer_resume();checks["inner_physical_reuse"]=physical_inner_resume()
    report={"status":"PASS","no_real_outer_scoring":True,"no_gpu":True,"checks":checks,"runner_id":r.code_id()}
    if args.real_pools:report["source_preflight"]=r.audit_inputs(r.DATA,r.load_recipe())
    if args.receipt:r.atomic_text(HERE/"perf3_cpu_receipt.json",json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))

if __name__=="__main__":main()