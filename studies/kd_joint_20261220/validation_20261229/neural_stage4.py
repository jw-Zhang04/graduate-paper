"""Frozen KU/MOT stage-4 fixed-budget execution. No outer metrics, selections or reports."""
import argparse, json, os, sys
from pathlib import Path
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
HERE=Path(__file__).resolve().parent; sys.path.insert(0,str(HERE.parent))
from validation_20261229 import teachers as vt
from validation_20261229 import perf3_targets as st3
from validation_20261229 import neural_oof as nf
from controlled import base, tc, SEEDS
import numpy as np
import torch
from itertools import combinations

OUT=HERE/"runs"/"neural"/"fixed"
LENGTHS=(1200,2400); WIDTHS=(1,2)
STRUCT={"CE":("CE",0.),"LS10":("LS",.10),**{a+str(k):(a+str(k),.10) for k in (3,6) for a in ("Prior","SFixed")}}
NATIVE={k:{a+str(k):(a,v) for a,v in (("KD",.25),("DKD",.25),("DIST",2.))} for k in (3,6)}
ARMS=tuple([*STRUCT,*NATIVE[3],*NATIVE[6]])

def configure(device):
    torch.set_num_threads(1)
    if device=="cuda":
        if not torch.cuda.is_available(): raise RuntimeError("CUDA required by the shared student solver")
        base.setup()
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    torch.use_deterministic_algorithms(True)

def freeze_shard(ds,h,s,n,w):
    return OUT/f"{ds}_{h}_{s}_{n}_w{w}.npz"

def spec(ds,t,raw,sub,device):
    return nf.prepare(ds,t,raw,sub,device)

def shard_digest(y):
    return nf.digest(*(y[k] for k in sorted(y)))

def verify_existing(p,ds,h,s,n,w,rows,v):
    m=p.with_suffix(".json")
    if not p.exists() and not m.exists(): return False
    if p.exists() and not m.exists():
        # Resuming after writing NPZ before metadata was committed: rerun the shard
        # from the hashed per-objective resume records, not an unvalidated partial.
        return False
    if not p.is_file(): raise ValueError(f"manifest without predictions: {m}")
    meta=json.loads(m.read_text(encoding="utf8"))
    if (meta["ds"],meta["h"],meta["seed"],meta["steps"],meta["width"])!=(ds,h,s,n,w): raise ValueError(p)
    if sorted(meta["arms"])!=sorted(ARMS): raise ValueError("incomplete arm manifest")
    if meta.get("runner_fingerprint")!=runner_fingerprint(): raise ValueError("student runner fingerprint mismatch")
    with np.load(p,allow_pickle=False) as z:
        if set(z.files)!={"row","person","y",*ARMS} or shard_digest(z)!=meta["output_digest"]: raise ValueError("bad shard digest")
        for k,x in (("y",v.y.to_numpy()),("person",v.person.to_numpy()),("row",rows)): np.testing.assert_array_equal(z[k],x)
        if any(z[a].shape!=(len(v),6) or not np.isfinite(z[a]).all() for a in ARMS): raise ValueError("bad prediction")
    return True

def cycle_schedule(full,n):
    net,items,rng=full
    rate=.003*(.55+.45*np.cos(np.pi*np.arange(n)/(n-1)))
    return net,[a[:n] for a in items[:3]]+[torch.tensor(rate,dtype=torch.float32,device=items[0].device)],rng

def runner_fingerprint():
    from inspect import getfile
    paths=[Path(__file__),Path(st3.__file__),Path(getfile(tc.solve)),Path(getfile(st3.criterion)),Path(getfile(st3.kd_loss)),
           Path(getfile(st3.controls)),Path(getfile(st3.balance_mass)),Path(getfile(nf.partition)),HERE/"NEURAL_STAGE4_PROTOCOL.md"]
    return nf.digest(*(p.read_bytes() for p in paths),nf.implementation())

def fit_cell(ds,t,x,v,query,rows,owner,h,s,n,w,full,cal,native,err,troot):
    p=freeze_shard(ds,h,s,n,w)
    if verify_existing(p,ds,h,s,n,w,rows,v): return
    sched=cycle_schedule(full,n)
    e={a:z[:n*96] for a,z in cal.items()}; raw={a:z[:n*96] for a,z in native.items()}
    src=json.loads((troot/"source.json").read_text(encoding="utf8"))
    identity=nf.digest(runner_fingerprint(),src["fingerprint"],ds,h,s,n,w,
                       *(e[a] for a in (3,6)),*(raw[a] for a in (3,6)),rows,t.y.to_numpy(),owner)
    folder=OUT.parent/"partial"/p.stem
    pred={}
    def group(tag,cases,axes):
        pp=folder/(tag+".npz")
        if pp.is_file():
            with np.load(pp,allow_pickle=False) as old:
                if str(old["identity"].item())!=identity or set(old.files)!={"identity","output_digest",*cases}:
                    raise ValueError(f"stale partial {pp}")
                z={a:old[a] for a in cases}
                if str(old["output_digest"].item())!=shard_digest(z): raise ValueError(f"partial checksum {pp}")
        else:
            z=st3.solve_cases(x,t,query,h,s,n,w,sched,e,owner,cases,baseline_e=raw,baseline_axis=axes)
            if set(z)!=set(cases): raise ValueError("missing result")
            nf.npz_write(pp,identity=np.array(identity),output_digest=np.array(shard_digest(z)),**z)
        if any(a.shape!=(len(v),6) or not np.isfinite(a).all() for a in z.values()): raise ValueError("incomplete student")
        pred.update(z)
    group("structured",STRUCT,6)
    for axis in (3,6):
        for a,xv in NATIVE[axis].items(): group(a,{a:xv},axis)
    if set(pred)!=set(ARMS): raise ValueError("incomplete cell")
    # Controls have their own independent fit. Compare, never substitute, if stage 2 exists.
    anchor=HERE/"runs"/"fixed"/p.name
    comparison={"source":"retrained_same_student","stage2_checked":False}
    if anchor.is_file():
        with np.load(anchor,allow_pickle=False) as a:
            for name,col in (("person",v.person.to_numpy()),("y",v.y.to_numpy())): np.testing.assert_array_equal(a[name],col)
            for name in ("CE","LS10"):
                np.testing.assert_array_equal(a[name],pred[name],err_msg="student anchor disagrees with Stage 2")
        comparison["stage2_checked"]=True
    frame=dict(row=rows,person=v.person.to_numpy(),y=v.y.to_numpy(),**pred)
    nf.npz_write(p,**frame)
    nf.json_write(p.with_suffix(".json"),dict(ds=ds,h=h,seed=s,steps=n,width=w,arms=list(ARMS),n=len(v),
        source_fingerprint=src["fingerprint"],runner_fingerprint=runner_fingerprint(),input_error_max=err,
        output_digest=shard_digest(frame),baseline_anchor=comparison,teacher_dir=troot.relative_to(HERE).as_posix()))
    if not verify_existing(p,ds,h,s,n,w,rows,v): raise ArithmeticError("saved shard failed verification")
    print("completed",p.name,"12 fits",flush=True)

def run(ds,hs,seeds,lengths,widths,device,operation):
    d,raw,x,ev,query=vt.load(ds)
    if operation=="teachers-inner":
        for folds in combinations(vt.FOLDS,2):
            keep=d.fold.isin(folds).to_numpy()
            t=d[keep].reset_index(drop=True); sub=vt.partition(ds,t)
            spec(ds,t,raw[keep],sub,device)
        return
    for h in hs:
        keep=d.fold.ne(h).to_numpy(); held=ev.fold.eq(h).to_numpy()
        rows=np.flatnonzero(held); v=ev[held].reset_index(drop=True)
        todo={s for s in seeds if not all(verify_existing(freeze_shard(ds,h,s,n,w),ds,h,s,n,w,rows,v)
                                         for n in lengths for w in widths)}
        if operation=="verify":
            if todo: raise FileNotFoundError(f"{ds} fold {h}: incomplete seeds {sorted(todo)}")
            continue
        if operation=="fixed" and not todo: continue
        t=d[keep].reset_index(drop=True); x0=x[keep]; raw0=raw[keep]
        if set(t.person)&set(v.person): raise ValueError("outer subject leakage")
        sub=vt.partition(ds,t)
        models,T,troot=spec(ds,t,raw0,sub,device)
        if operation=="teachers": continue
        owner=tc.groups(t.assign(fold=sub),vt.ce.train.teacher_features(raw0)[:,:32],vt.DATA.index(ds))["Signal"]
        qq=query[held].to(device)
        for s in sorted(todo):
            full=tc.streams(x0,h,s,max(lengths),6)
            cal,native,err=nf.stream_probabilities(raw0,sub,models,T,h,s,full,device)
            for w in widths:
                sw=full if w==1 else tc.streams(x0,h,s,max(lengths),6,width=w)
                if w!=1 and any(not torch.equal(sw[1][idx],full[1][idx]) for idx in (0,1)):
                    raise ArithmeticError("paired stream mismatch across student widths")
                for n in lengths: fit_cell(ds,t,x0,v,qq,rows,owner,h,s,n,w,sw,cal,native,err,troot)
                if w!=1: del sw
            del full,cal,native

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("operation",choices=["teachers","teachers-inner","fixed","verify"])
    ap.add_argument("--datasets",nargs="+",choices=["KU","MOT"],default=["KU","MOT"])
    ap.add_argument("--folds",type=int,nargs="+",choices=vt.FOLDS,default=list(vt.FOLDS))
    ap.add_argument("--seeds",type=int,nargs="+",choices=tuple(SEEDS),default=list(SEEDS))
    ap.add_argument("--steps",type=int,nargs="+",choices=LENGTHS,default=list(LENGTHS))
    ap.add_argument("--widths",type=int,nargs="+",choices=WIDTHS,default=list(WIDTHS))
    ap.add_argument("--device",choices=["cpu","cuda"],default="cuda")
    a=ap.parse_args()
    if a.operation=="fixed" and a.device!="cuda": ap.error("students require CUDA; CPU is only for tests/teacher preparation")
    if a.operation=="verify":
        for ds in a.datasets: run(ds,a.folds,a.seeds,a.steps,a.widths,"cpu","verify")
        print("all requested stage4 shards verified"); return
    configure(a.device)
    if a.device=="cuda":
        with torch.cuda.stream(torch.cuda.Stream()):
            for ds in a.datasets: run(ds,a.folds,a.seeds,a.steps,a.widths,a.device,a.operation)
        torch.cuda.synchronize()
    else:
        for ds in a.datasets: run(ds,a.folds,a.seeds,a.steps,a.widths,a.device,a.operation)

if __name__=="__main__": main()
