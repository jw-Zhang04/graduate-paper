"""Native deterministic equal-dose/changed-midpoint check. New folder only; no held cohort.
Run: <project>/.venv/Scripts/python.exe soft_anchor.py
See 01_共享中心验证约定.md, 02_方法交接.md. Each legacy cell is also recomputed and checked bitwise.
"""
from pathlib import Path
import sys, os, json, hashlib, time
HERE=Path(__file__).resolve().parent
K=HERE.parent.parent
MATCH=K/"journal_20261226"/"matched_cnn"
sys.path.insert(0,str(MATCH))
import matched as m
from matched import np, pd, torch
from contextlib import ExitStack
OUT=HERE/"shared_center_native_v1"
SEEDS=(9101,9102)
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def checkrows(z,t):
    for k in ("row","person","y"): np.testing.assert_array_equal(z[k],t[k].values)
def freeze_source():
    paths=[HERE/"01_共享中心验证约定.md",Path(__file__).resolve(),MATCH/"matched.py",MATCH/"bridge.py",K/"base_ce/model.py",K/"mechanism_20261222/projection/targets.py"]
    return dict(schema="shared_center_v1",steps=m.S,batch=m.B,seeds=SEEDS,folds=list(m.FOLDS),
                torch=str(torch.__version__),device=torch.cuda.get_device_name(),numpy=np.__version__,
                files={str(p.relative_to(K)):sha(p) for p in paths})
def locked_write_json(p,obj):
    raw=json.dumps(obj,ensure_ascii=False,indent=2,sort_keys=True)
    if p.exists():
        if p.read_text(encoding="utf8")!=raw: raise RuntimeError("Frozen source or settings changed: "+str(p))
    else:
        with p.open("x",encoding="utf8") as f: f.write(raw)
def cell(ds,d,x,ev,h,seed,teachers,runners,dest):
    tr=d.fold.values!=h; ix=ev[~tr[ev]]
    train=d[tr].reset_index(drop=True); held=d.iloc[ix].reset_index(drop=True)
    assert set(train.person).isdisjoint(held.person)
    orig=m.Stream(train,x[tr],h,seed)
    oe=(held,*orig.evaluation(x[ix]))
    _,sc,_=m.supervision(orig,oe,x[ix],h,teachers,None)
    q3,q6=[sc["oofcnn"+str(j)] for j in (3,6)]
    mid=(q3+q6)/2
    q={"ls":orig.ls}
    for j,qj in [(3,q3),(6,q6)]:
        q["pure"+str(j)]=qj.astype("f")
        q["soft50"+str(j)]=((mid+qj)*.5).astype("f")
        q["hard50"+str(j)]=((orig.one+qj)*.5).astype("f")
    for a in q.values():
        assert np.isfinite(a).all() and a.min()>=0
        np.testing.assert_allclose(a.sum(1),1,atol=2e-7)
    delta=q["soft506"]-q["soft503"]
    err=np.max(np.abs(delta-(q["hard506"]-q["hard503"])))
    err2=np.max(np.abs(delta-.5*(q6-q3)))
    assert max(err,err2)<1e-6
    a=x[:,:,:3]; alt=np.concatenate((a,np.diff(a,axis=1,prepend=a[:,:1])),2)
    tag=f"{seed}_{h}"
    source=[m.CACHE/(ds+"_"+suffix)/f"test_{tag}.npz" for suffix in ("body","mimic","capacity","cross")]
    diag={"seed":seed,"fold":h,"rows":len(ix),"presentations":len(orig.one),"max_delta_match_err":float(err),"max_delta_dose_err":float(err2),"ref_sha256":{p.parent.name:sha(p) for p in source}}
    diag["target_stream_sha256"]={k:hashlib.sha256(t.tobytes()).hexdigest() for k,t in q.items()}
    # A mass/entropy difference may explain a midpoint effect; record as descriptive manipulation checks.
    def stats(a):
        a=a.astype(float); w=orig.w; ids=np.arange(len(a))
        prob=a[ids,orig.y]
        return {"mean_correct":float(np.average(prob,weights=w)),"entropy_nats":float(np.average(-(a*np.log(a.clip(1e-20))).sum(1),weights=w))}
    diag["targets"]={k:stats(v) for k,v in q.items()}
    with ExitStack() as stack:
        body,mimic,cap,cross=[stack.enter_context(np.load(p,allow_pickle=False)) for p in source]
        for z in (body,mimic,cap,cross):checkrows(z,held)
        for key in ("Tcnn3","Tcnn6"): np.testing.assert_array_equal(sc[key],body[key])
        out={}; curves=[]; nf=0
        for typ,raw in (("s6",x),("sd",alt)):
            st=orig if typ=="s6" else m.Stream(train,raw[tr],h,seed)
            assert st.frame.equals(orig.frame) and torch.equal(st.mask,orig.mask) and torch.equal(st.x[:,:5],orig.x[:,:5]) and torch.equal(st.z[:,0],orig.z[:,0])
            te=(held,*st.evaluation(raw[ix])); tt=(train,*st.evaluation(raw[tr]))
            for name in ("ls","hard503","hard506","soft503","soft506","pure3","pure6"):
                ref=None
                if name=="ls": ref=body["direct"] if typ=="s6" else cap["sdls"]
                elif name.startswith("pure"): ref=(mimic if typ=="s6" else cap)[typ+"t"+name[-1]]
                elif name.startswith("hard50"): ref=cross[typ+"_mix"+name[-1]]
                z=runners[6].fit(st,q[name],tt,te,curves,typ+"_"+name)
                assert np.isfinite(z).all()
                if ref is not None: np.testing.assert_array_equal(z,ref); nf+=1
                out[typ+"_"+name]=z
        assert nf==10
    diag["old_student_logits_bitwise_matched"]=nf
    diag["old_held_teacher_prob_arrays_bitwise_matched"]=2
    out.update({k:held[k].values for k in ("person","row","y")})
    # All checks before considering this cell complete. Optional monitoring never changes the budget.
    flag=dest/f"cell_{tag}.npz"; temp=dest/f"cell_{tag}.partial.npz"
    if flag.exists(): raise FileExistsError(flag)
    with temp.open("wb") as f: np.savez_compressed(f,**out)
    with (dest/f"curve_{tag}.csv").open("w",newline="",encoding="utf8") as f: pd.DataFrame(curves).to_csv(f,index=False)
    locked_write_json(dest/f"audit_{tag}.json",diag);temp.replace(flag)
    print("complete",ds,seed,h,flush=True)
def run():
    torch.set_num_threads(1); torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
    assert (m.S,m.B)==(600,96) and not (set(SEEDS)-set(m.SEEDS))
    OUT.mkdir(exist_ok=True); locked_write_json(OUT/"contract.json",freeze_source())
    with torch.cuda.stream(torch.cuda.Stream()):
        for ds in ("UCI","MOT"):
            dest=OUT/ds;dest.mkdir(exist_ok=True)
            d,x,ev=m.dataset(ds,"body")
            runners={a:m.Runner(a,x.shape[1]) for a in (3,6)}
            for seed in SEEDS:
                need=[h for h in m.FOLDS if not (dest/f"cell_{seed}_{h}.npz").exists()]
                if not need: continue
                # Avoid overwriting any original teacher monitoring path; only this experimental folder.
                teachers=m.teacher_pairs(d,x,ev,seed,runners,dest)
                for h in need: cell(ds,d,x,ev,h,seed,teachers,runners,dest)
                del teachers
            del d,x,runners
    assert len(list(OUT.glob("*/cell_*.npz")))==16
    print("COMPLETE 16 cells, 48 teacher fits + 224 student fits; all 160 old student arrays and 32 held teacher arrays checked bitwise.",flush=True)
if __name__=="__main__":run()
