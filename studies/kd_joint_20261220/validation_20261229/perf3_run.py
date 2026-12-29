"""Stage 3: nested, source-person-only stepwise performance selection; raw outer logits only."""
import argparse, contextlib, hashlib, inspect, json, os, sys, uuid
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0,str(HERE.parent))
from validation_20261229 import teachers as vt, mechanism as mech, perf3_targets as obj
from controlled import tc, base, SEEDS, torch
from validation_20261229.perf3_targets import GRIDS, LENGTHS, WIDTHS
DATA,FOLDS,INNER = vt.DATA,vt.FOLDS,vt.INNER
ROOT = HERE/"runs"/"performance"
SHAPE_V = "perf3-20261229-1"
FIXED_KEYS = {"CE":"CE","LS":"LS10","Mass":"Mass","Prior3":"Prior3","Prior6":"Prior6",
              "SFixed3":"SFixed3","SFixed6":"SFixed6"}


def target_key(arm,value):
    # Identical names do not imply reusable training; all other cell coordinates are in the path.
    if arm=="LowKD" and value==.1: arm="KD"
    return f"{arm}v{round(value*1000):04d}"


def pairs_for(h):
    return [(tuple(p),next(iter(set(FOLDS)-{h,*p}))) for p in combinations([g for g in FOLDS if g!=h],2)]


def inner_path(ds,pair,v,mixed,seed,w,n,a,value):
    return ROOT/"inner"/ds/(f"T{pair[0]}{pair[1]}_V{v}_m{mixed}_s{seed}_w{w}_n{n}_"
                             f"{target_key(a,value)}.npz")


def outer_path(ds,h,s,w):
    return ROOT/"outer"/f"{ds}_{h}_{s}_w{w}.npz"


def load_recipe():
    f = pd.read_csv(HERE/"teacher_lock.csv").set_index(["ds","h"],verify_integrity=True)
    expected = {(ds,h) for ds in DATA for h in FOLDS}
    if set(f.index)!=expected or not np.array_equal(f.use_extra,(f.mixed_fit<f.raw_fit).astype(int)):
        raise RuntimeError("need all 16 correctly frozen stage-1 recipes before stage 3")
    if tuple(SEEDS)!=(9101,9102,9103,9201,9202,9203) or tuple(INNER)!=(24101,24102,24103):
        raise RuntimeError("seed contract changed")
    return f


def digest(paths):
    h=hashlib.sha256()
    for p in sorted(set(map(Path,paths)),key=lambda x:x.as_posix()):
        h.update(p.name.encode()); h.update(p.read_bytes())
    return h.hexdigest()


def code_id():
    import candidates, methods, controlled, targets, common, run_selection
    from capacity_review_20261229 import train as historical
    modules = [obj,vt,mech,tc,base,candidates,methods,controlled,targets,common,run_selection,historical,
               methods.old,vt.ce,vt.ce.train]
    return SHAPE_V+"-"+digest([Path(__file__),HERE/"teacher_lock.csv",HERE/"README.md"]+
                              [inspect.getsourcefile(m) for m in modules] + [inspect.getsourcefile(f) for f in
                              (tc.solve,tc.streams,tc.groups,tc.project,vt.transformed,vt.replay_inputs,
                               vt.fit_tree,vt.load,vt.ce.train.teacher_features,vt.Student,obj.rows)])


def data_id(ds,d,six,x,ev,query):
    h=hashlib.sha256(ds.encode())
    for f in (d,ev):
        h.update(str(tuple(f.columns)).encode()); h.update(pd.util.hash_pandas_object(f,index=False).values.tobytes())
    for arr in (six,x,query):
        a=np.ascontiguousarray(np.asarray(arr))
        h.update(str((a.shape,a.dtype)).encode());h.update(memoryview(a).cast("B"))
    return h.hexdigest()


def atomic_npz(dest,**arrays):
    dest.parent.mkdir(parents=True,exist_ok=True)
    tmp=dest.with_name(dest.name+"."+uuid.uuid4().hex+".pending.npz")
    try:
        np.savez_compressed(tmp,**arrays);os.replace(tmp,dest)
    finally:
        tmp.unlink(missing_ok=True)


def atomic_text(p,s):
    p.parent.mkdir(parents=True,exist_ok=True)
    q=p.with_name(p.name+"."+uuid.uuid4().hex+".pending")
    try:
        q.write_text(s,encoding="utf-8");os.replace(q,p)
    finally: q.unlink(missing_ok=True)


@contextlib.contextmanager
def lease():
    ROOT.mkdir(parents=True,exist_ok=True)
    p=ROOT/".stage3.writer"
    with open(p,"a+b") as f:
        if f.tell()==0: f.write(b"0");f.flush()
        f.seek(0)
        if os.name=="nt":
            import msvcrt
            msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
            try: yield
            finally: f.seek(0);msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)
        else:
            import fcntl
            fcntl.flock(f.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
            try: yield
            finally: fcntl.flock(f.fileno(),fcntl.LOCK_UN)


def register(ds,source,contract):
    path=ROOT/"contract"/f"{ds}.json"
    expected=dict(ds=ds,source_sha256=source,code_sha256=contract,version=SHAPE_V)
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8"))!=expected:
            raise RuntimeError(f"Refusing stale or changed inputs/code: {path}. Preserve this run separately.")
    else:
        if (ROOT/"inner"/ds).is_dir() or list((ROOT/"outer").glob(f"{ds}_*.npz")):
            raise RuntimeError("unregistered result directory; refusing to reuse it")
        atomic_text(path,json.dumps(expected,indent=2))
    return contract+"|"+source


def check_file(f,stamp,ds,pair,v,mixed,seed,w,n,a,val,held,k,read_logits=True):
    if str(f["stamp"].item())!=stamp or str(f["ds"].item())!=ds or \
       tuple(f["meta"].tolist())!=(*pair,v,mixed,seed,w,n) or str(f["case"].item())!=target_key(a,val):
        raise ValueError("inner file identity or input signature mismatch")
    np.testing.assert_array_equal(f["person"],held.person.to_numpy());np.testing.assert_array_equal(f["y"],held.y.to_numpy())
    if read_logits:
        z=f["z"]
        if z.shape!=(len(held),k) or not np.isfinite(z).all():raise ValueError("invalid logits")
        return z


def person_f1(y,z,person,k):
    people,inv=np.unique(np.asarray(person),return_inverse=True)
    y=np.asarray(y); pred=np.asarray(z).argmax(1)
    if len(y)!=len(pred) or np.min(y)<0 or np.max(y)>=k: raise ValueError("label alignment")
    m=np.bincount((inv*k+y)*k+pred,minlength=len(people)*k*k).reshape(-1,k,k)
    if np.any(m.sum(2)==0): raise ValueError("validation person is missing a registered class")
    vals=200*np.diagonal(m,axis1=1,axis2=2)/(m.sum(1)+m.sum(2))
    return pd.Series(vals.mean(1),index=people)


def select(scores,priority):
    """F1 is in percentage points. Exactly 0.1000 is NOT 'less than 0.1'."""
    if set(scores)!=set(priority) or not np.isfinite(list(scores.values())).all(): raise ValueError(scores)
    best=max(scores.values())
    return next(x for x in priority if best-scores[x] < .1-1e-12)


def schedule(full,n):
    net,items,rng=full
    lr=.003*(.55+.45*np.cos(np.pi*np.arange(n)/(n-1)))
    if len(items[0])<n: raise ValueError("short schedule")
    return net,[a[:n] for a in items[:3]]+[torch.tensor(lr,device=items[0].device,dtype=torch.float32)],rng


class Study:
    def __init__(self,ds,recipes,signature):
        self.ds=ds; self.recipe=recipes
        self.d,self.six,self.x,self.ev,self.query=vt.load(ds)
        self.k=self.d.y.nunique()
        self.stamp=register(ds,data_id(ds,self.d,self.six,self.x,self.ev,self.query),signature)
        self.vtable={v:self.ev.loc[self.ev.fold==v].reset_index(drop=True) for v in FOLDS}
        for h in FOLDS:
            assert self.d.loc[self.d.fold!=h,"person"].nunique()==int(recipes.loc[(ds,h),"n"])
        self.report=[]

    def modes(self,pair):
        r={}
        for h in set(FOLDS)-set(pair):
            v=next(iter(set(FOLDS)-{h,*pair}))
            r.setdefault(int(self.recipe.loc[(self.ds,h),"use_extra"]),[]).append((h,v))
        return r

    def training_pool(self,pair,mixed,key):
        take=self.d.fold.isin(pair).to_numpy()
        t=self.d[take].reset_index(drop=True);x=self.x[take];six=self.six[take]
        if set(t.fold)!=set(pair) or not set(t.person).isdisjoint(self.ev[~self.ev.fold.isin(pair)].person):
            raise ValueError("train/held person leak")
        sub=vt.partition(self.ds,t)
        feats=vt.ce.train.teacher_features(six)
        extra=vt.view(six,x,self.k,key,24800) if mixed else None
        owner=tc.groups(t.assign(fold=sub),feats[:,:32],DATA.index(self.ds))["Signal"]
        with ThreadPoolExecutor(4) as pool:
            jobs={(j,c):pool.submit(vt.fit_tree,t,sub,feats,extra,j,c) for j in FOLDS for c in (32,64)}
            models={a:j.result() for a,j in jobs.items()}
        for j in FOLDS:
            if not set(t.person[sub==j]).isdisjoint(t.person[sub!=j]): raise ValueError("OOF person leak")
            for c in (32,64): np.testing.assert_array_equal(models[j,c].classes_,np.arange(self.k))
        pp=ROOT/"pools"/(f"{self.ds}_T{''.join(map(str,pair))}_m{mixed}.csv")
        submap=pd.DataFrame(dict(person=t.person,source_fold=t.fold,teacher_sub=sub)).drop_duplicates()
        atomic_text(pp,submap.to_csv(index=False))
        return t,x,six,sub,owner,models

    def wanted(self,phase,h,w,strengths):
        if phase=="strength":
            return [(1200,a,v) for a,vs in GRIDS.items() for v in vs]
        return [(n,a,float(strengths.loc[(h,w,a),"value"])) for a in GRIDS for n in (600,2400)]

    def inner(self,phase,strengths=None):
        ds=self.ds
        for pair in combinations(FOLDS,2):
            key=20+10*pair[0]+pair[1]
            for mixed,lanes in self.modes(pair).items():
                assert all(h!=v and not ({h,v}&set(pair)) for h,v in lanes)
                pool=None
                for seed in INNER:
                    # Map physical objectives to explicitly held validation-fold output paths.
                    pending={}
                    for h,v in lanes:
                        for w in WIDTHS:
                            for n,a,val in self.wanted(phase,h,w,strengths):
                                p=inner_path(ds,pair,v,mixed,seed,w,n,a,val)
                                if p.exists(): continue   # fully audited again on lock creation
                                tag=target_key(a,val)
                                unit=pending.setdefault((w,n),{}).setdefault(tag,[(a,val),{}])
                                unit[1][v]=p
                    if not pending: continue
                    if pool is None:pool=self.training_pool(pair,mixed,key)
                    t,x,six,sub,owner,models=pool
                    maxn=max(n for w,n in pending)
                    full=tc.streams(x,key,seed,maxn,self.k)
                    e=mech.score_stream(t,sub,models,six,key,seed,full)
                    vs=sorted({v for todo in pending.values() for _,paths in todo.values() for v in paths})
                    # Independent lanes share fits only; the solver receives tensors only (NO validation labels).
                    ix=np.concatenate([np.flatnonzero(self.ev.fold.to_numpy()==v) for v in vs])
                    query=self.query[ix].cuda()
                    offsets=np.cumsum([0]+[len(self.vtable[v]) for v in vs])
                    ranges={v:slice(offsets[i],offsets[i+1]) for i,v in enumerate(vs)}
                    for w in WIDTHS:
                        if not any(ww==w for (ww,n) in pending):continue
                        wide=full if w==1 else tc.streams(x,key,seed,maxn,self.k,width=w)
                        assert all(torch.equal(full[1][i],wide[1][i]) for i in (0,1))
                        for n in LENGTHS:
                            if (w,n) not in pending:continue
                            todo=pending[w,n]; sched=schedule(wide,n)
                            q={axis:v[:n*96] for axis,v in e.items()}
                            def save(chunk):
                                for tag,z in chunk.items():
                                    (a,val),paths=todo[tag]
                                    for v,p in paths.items():
                                        held=self.vtable[v]
                                        atomic_npz(p,stamp=self.stamp,ds=ds,meta=np.array([*pair,v,mixed,seed,w,n]),
                                                   case=tag,person=held.person.to_numpy(),y=held.y.to_numpy(),z=z[ranges[v]])
                            obj.solve_cases(x,t,query,key,seed,n,w,sched,q,owner,
                                            {tag:spec for tag,(spec,paths) in todo.items()},on_complete=save)
                        if w!=1: del wide
                    del full,e,query
                    print(f"{phase} {ds} source folds {pair} mixed={mixed} seed={seed} committed",flush=True)


    def score(self,h,w,arm,val,n):
        # Never read a file whose validation fold equals outer h or whose teacher/student used h.
        scores={}; ds=self.ds; m=int(self.recipe.loc[(ds,h),"use_extra"])
        expected=set(self.d.loc[self.d.fold.ne(h),"person"])
        for seed in INNER:
            parts=[]
            for pair,v in pairs_for(h):
                if h in pair or v==h or h==v or v in pair: raise ValueError("outer exclusion")
                p=inner_path(ds,pair,v,m,seed,w,n,arm,val)
                held=self.vtable[v]
                with np.load(p,allow_pickle=False) as f:
                    z=check_file(f,self.stamp,ds,pair,v,m,seed,w,n,arm,val,held,self.k)
                    parts.append(person_f1(held.y.to_numpy(),z,held.person.to_numpy(),self.k))
            s=pd.concat(parts)
            if s.index.duplicated().any() or set(s.index)!=expected:raise ValueError("inner subject coverage")
            scores[seed]=s.sort_index()
        # Seeds are repetitions; no equal-fold weighting or pooled window weighting.
        return float(pd.DataFrame(scores).mean(axis=1).mean())

    def strengths(self):
        rows=[]; audit=[]
        for h in FOLDS:
            for w in WIDTHS:
                for a,vs in GRIDS.items():
                    scores={v:self.score(h,w,a,v,1200) for v in vs}
                    winner=select(scores,vs)
                    for v,score in scores.items():
                        audit.append(dict(ds=self.ds,h=h,width=w,arm=a,value=v,steps=1200,
                                          source_F1=score,selected=(v==winner)))
                    rows.append(dict(ds=self.ds,h=h,width=w,arm=a,value=winner,steps=1200))
        result=pd.DataFrame(rows)
        atomic_text(ROOT/"selection"/f"{self.ds}_strength_candidates.csv",pd.DataFrame(audit).to_csv(index=False))
        atomic_text(ROOT/"selection"/f"{self.ds}_strength.csv",result.to_csv(index=False))
        return result.set_index(["h","width","arm"],verify_integrity=True)


    def lengths(self,strengths):
        rows=[];audit=[];sources=[]
        for h in FOLDS:
            m=int(self.recipe.loc[(self.ds,h),"use_extra"])
            for w in WIDTHS:
                for a in GRIDS:
                    val=float(strengths.loc[(h,w,a),"value"])
                    scores={n:self.score(h,w,a,val,n) for n in LENGTHS}
                    n=int(select(scores,LENGTHS))
                    for length,score in scores.items():
                        audit.append(dict(ds=self.ds,h=h,width=w,arm=a,value=val,steps=length,
                                          source_F1=score,selected=length==n))
                    lock=dict(ds=self.ds,h=h,width=w,arm=a,value=val,steps=n)
                    rows.append(lock)
                    for pair,v in pairs_for(h):
                        for seed in INNER:
                            path=inner_path(self.ds,pair,v,m,seed,w,n,a,val)
                            sources.append(dict(**lock,inner_seed=seed,inner_validation_fold=v,
                                                file=path.relative_to(HERE).as_posix(),logit_key="z"))
        ls=pd.DataFrame(rows)
        atomic_text(ROOT/"selection"/f"{self.ds}_locks.csv",ls.to_csv(index=False))
        atomic_text(ROOT/"selection"/f"{self.ds}_length_candidates.csv",pd.DataFrame(audit).to_csv(index=False))
        atomic_text(ROOT/"selection"/f"{self.ds}_calibration.csv",pd.DataFrame(sources).to_csv(index=False))
        return ls.set_index(["h","width","arm"],verify_integrity=True)

    def outer(self,locks,reuse):
        ds=self.ds
        for h in FOLDS:
            pair=tuple(v for v in FOLDS if v!=h); key=h
            m=int(self.recipe.loc[(ds,h),"use_extra"])
            held=self.vtable[h]
            evalix=np.flatnonzero(self.ev.fold.to_numpy()==h)
            test=None;pool=None
            for seed in SEEDS:
                waiting={}
                for w in WIDTHS:
                    dest=outer_path(ds,h,seed,w)
                    tmp=ROOT/"outer_progress"/dest.name
                    subset=locks.loc[(h,w)]
                    steps=np.array([int(subset.loc[a,"steps"]) for a in GRIDS])
                    vals=np.array([float(subset.loc[a,"value"]) for a in GRIDS])
                    base_meta=dict(stamp=self.stamp,ds=ds,meta=np.array([h,m,seed,w]),
                                   mixed=m,person=held.person.to_numpy(),y=held.y.to_numpy(),
                                   lock_arms=np.array(tuple(GRIDS)),lock_steps=steps,lock_values=vals)
                    p=dest if dest.exists() else tmp
                    done={}; provenance={}
                    if p.exists():
                        with np.load(p,allow_pickle=False) as f:
                            for k,v in base_meta.items():np.testing.assert_array_equal(f[k],v)
                            provenance=dict(zip(f["completed"].tolist(),f["sources"].tolist()))
                            if len(provenance)!=len(f["completed"]):raise RuntimeError("duplicate outer case")
                            for a in provenance:
                                z=f[a]
                                if a not in GRIDS or z.shape!=(len(held),self.k) or not np.isfinite(z).all():
                                    raise ValueError("bad outer checkpoint")
                                done[a]=z
                        if p==dest and set(done)!=set(GRIDS):raise RuntimeError("incomplete published outer file")
                    if p==dest:continue
                    def flush(dest,tmp,meta,done,prov):
                        names=[a for a in GRIDS if a in done]
                        atomic_npz(tmp,**meta,completed=np.array(names),sources=np.array([prov[a] for a in names]),**done)
                        if set(names)==set(GRIDS):
                            dest.parent.mkdir(parents=True,exist_ok=True)
                            os.replace(tmp,dest)
                    if reuse:
                        # Opt in only when the coordinator confirmed these are the matching fresh Stage-2 artifacts.
                        for n in (1200,2400):
                            anchors=[a for a in GRIDS if a not in done and a in FIXED_KEYS and int(subset.loc[a,"steps"])==n
                                     and (a in ("CE","Mass") or float(subset.loc[a,"value"])==.1)]
                            if not anchors:continue
                            path=mech.path(ds,h,seed,n,w)
                            if not path.exists():continue
                            with np.load(path,allow_pickle=False) as fixed:
                                np.testing.assert_array_equal(fixed["person"],held.person.to_numpy())
                                np.testing.assert_array_equal(fixed["y"],held.y.to_numpy())
                                if int(fixed["mixed"].item())!=m:raise RuntimeError("wrong frozen tree recipe")
                                for a in anchors:
                                    z=fixed[FIXED_KEYS[a]]
                                    if z.shape!=(len(held),self.k) or not np.isfinite(z).all():
                                        raise RuntimeError("bad fixed anchor")
                                    done[a]=z;provenance[a]="fixed:"+path.name+":"+FIXED_KEYS[a]
                            flush(dest,tmp,base_meta,done,provenance)
                    if set(done)==set(GRIDS):
                        if not dest.exists():flush(dest,tmp,base_meta,done,provenance)
                        continue
                    waiting[w]=(dest,tmp,base_meta,done,provenance,subset)
                if not waiting:continue
                if pool is None:pool=self.training_pool(pair,m,40+h)
                if test is None:test=self.query[evalix].cuda()
                t,x,six,sub,owner,models=pool
                maxn=max(int(subset.loc[a,"steps"]) for _,_,_,done,_,subset in waiting.values()
                         for a in GRIDS if a not in done)
                full=tc.streams(x,key,seed,maxn,self.k)
                e=mech.score_stream(t,sub,models,six,key,seed,full)
                for w,(dest,tmp,meta,done,prov,subset) in waiting.items():
                    wide=full if w==1 else tc.streams(x,key,seed,maxn,self.k,width=w)
                    assert all(torch.equal(full[1][i],wide[1][i]) for i in (0,1))
                    for n in LENGTHS:
                        needed={a:(a,float(subset.loc[a,"value"])) for a in GRIDS if a not in done and int(subset.loc[a,"steps"])==n}
                        if not needed:continue
                        sched=schedule(wide,n);q={a:p[:n*96] for a,p in e.items()}
                        def save(chunk):
                            for a,z in chunk.items():done[a]=z;prov[a]="stage3:train"
                            flush(dest,tmp,meta,done,prov)
                        obj.solve_cases(x,t,test,key,seed,n,w,sched,q,owner,needed,on_complete=save)
                    if w!=1:del wide
                    if not dest.exists():raise RuntimeError("outer cell failed to commit")
                del full,e
                print(f"outer {ds} h={h} seed={seed}: raw files committed (no scoring)",flush=True)


def aggregate():
    # Never publish 'all' when one library is missing or has stale metadata.
    for suffix,out,n in [("locks","locks",len(DATA)*len(FOLDS)*len(WIDTHS)*len(GRIDS)),
                         ("calibration","calibration_sources",len(DATA)*len(FOLDS)*len(WIDTHS)*len(GRIDS)*9)]:
        paths=[ROOT/"selection"/f"{ds}_{suffix}.csv" for ds in DATA]
        if not all(p.exists() for p in paths):continue
        tables=[pd.read_csv(p) for p in paths]
        combined=pd.concat(tables,ignore_index=True)
        idx=["ds","h","width","arm"]+(["inner_seed","inner_validation_fold"] if suffix=="calibration" else [])
        if len(combined)!=n or combined.duplicated(idx).any():raise RuntimeError("bad all-library registry")
        atomic_text(ROOT/(out+".csv"),combined.to_csv(index=False))


def contract_text():
    return {"datasets":DATA,"outer_folds":FOLDS,"widths":WIDTHS,"inner_seeds":INNER,"outer_seeds":SEEDS,
            "grids":GRIDS,"lengths":LENGTHS,"strength_step":1200,"within_pp_strict":.1,
            "per_outer_group":{a:len(v)+2 for a,v in GRIDS.items()},
            "all_outer_cells":len(DATA)*len(FOLDS)*len(SEEDS)*len(WIDTHS),
            "all_outer_model_logits":len(DATA)*len(FOLDS)*len(SEEDS)*len(WIDTHS)*len(GRIDS),
            "all_nested_method_locks":len(DATA)*len(FOLDS)*len(WIDTHS)*len(GRIDS)}


def audit_inputs(datasets,recipe):
    # No CUDA, fits, outer scores, result writes, or external data. Check person membership only.
    report=[]
    for ds in datasets:
        d,six,x,ev,query=vt.load(ds)
        if not (len(d)==len(six)==len(x) and len(ev)==len(query)):raise ValueError("data alignment")
        k=d.y.nunique()
        for table in (d,ev):
            if not table.groupby("person").y.nunique().eq(k).all():
                raise ValueError("participant does not cover all registered classes")
        for h in FOLDS:
            checks=[]
            for pair,v in pairs_for(h):
                t=d[d.fold.isin(pair)].reset_index(drop=True)
                sub=vt.partition(ds,t); pp=set(t.person)
                for j in FOLDS:
                    if not set(t.person[sub==j]).isdisjoint(t.person[sub!=j]):raise ValueError("teacher leak")
                if pp & (set(ev.loc[ev.fold==v,"person"])|set(ev.loc[ev.fold==h,"person"])):raise ValueError("student leak")
                checks.append(v)
            if set(checks)!=set(FOLDS)-{h}:raise ValueError("held fold incomplete")
            if d.loc[d.fold.ne(h),"person"].nunique()!=int(recipe.loc[(ds,h),"n"]):raise ValueError("lock count")
        report.append(dict(ds=ds,development_people=d.person.nunique(),evaluation_rows=len(ev),
                           source_reg_sha256=data_id(ds,d,six,x,ev,query),nested_lanes=12))
    return report


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=["plan","audit-inputs","strength","length","outer","all"])
    p.add_argument("--ds",nargs="+",choices=DATA,default=DATA)
    p.add_argument("--execute-gpu",action="store_true",help="required for training; run only after coordinator releases GPU")
    p.add_argument("--reuse-fixed",action="store_true",help="only if Stage 2 used this same verified code/input/recipe freeze")
    args=p.parse_args(argv); recipes=load_recipe()
    if len(set(args.ds))!=len(args.ds):raise ValueError("duplicate dataset")
    if args.phase=="plan":print(json.dumps(contract_text(),indent=2)); return
    if args.phase=="audit-inputs":
        torch.set_num_threads(1)
        print(json.dumps(audit_inputs(args.ds,recipes),indent=2));return
    if not args.execute_gpu:p.error("training requires --execute-gpu; do not run concurrently with the fixed lane")
    with lease():
        base.setup(); signature=code_id()
        with torch.cuda.stream(torch.cuda.Stream()):
            for ds in args.ds:
                st=Study(ds,recipes,signature)
                if args.phase in ("strength","all"):st.inner("strength")
                ss=st.strengths()
                if args.phase=="strength":continue
                if args.phase in ("length","all"):st.inner("length",ss)
                ls=st.lengths(ss);aggregate()
                if args.phase in ("outer","all"):st.outer(ls,args.reuse_fixed)
                torch.cuda.synchronize()
        print(args.phase,"committed",flush=True)


if __name__=="__main__":
    main()