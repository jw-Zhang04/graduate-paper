"""Score complete frozen Stage 2/3/4 predictions on CPU. Never score a partial matrix."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from tempfile import mkdtemp
import zipfile

import numpy as np
import pandas as pd
from stage5_report import ensure, scores, report, ORDER
import stage5_integrity as integrity

HERE=Path(__file__).resolve().parent
STUDY=HERE.parent
RUN=HERE/"runs"
SEEDS=(9101,9102,9103,9201,9202,9203)
ISEEDS=(24101,24102,24103)
FOLDS=range(4)
WIDTHS=(1,2)
BUDGETS=(1200,2400)
DATA=ORDER
PEOPLE={"AICOS":22,"KU":18,"MOT":24,"WISDM":48}
K={"AICOS":6,"KU":6,"MOT":6,"WISDM":5}
TREEARMS=("CE","LS10","Mass","Prior3","Prior6","SFixed3","SFixed6")
PERF=("CE","LS","Mass","Prior3","Prior6","SFixed3","SFixed6","KD","LowKD","DKD","DIST")
NEURAL=("CE","LS10","Prior3","Prior6","SFixed3","SFixed6","KD3","KD6","DKD3","DKD6","DIST3","DIST6")
GRID={"LS":(.10,.05,.20),"Prior3":(.10,.05,.20),"Prior6":(.10,.05,.20),
      "SFixed3":(.10,.05,.20),"SFixed6":(.10,.05,.20),"KD":(.25,.10,.50),"LowKD":(.10,.05,.025),
      "DKD":(.25,.10,.50),"DIST":(2.,.5,.125)}


def hashfile(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for data in iter(lambda:f.read(1<<20),b""):h.update(data)
    return h.hexdigest()


def matrix(stage,run=RUN):
    libs=DATA if stage!="neural" else ("KU","MOT")
    for ds in libs:
        for fold in FOLDS:
            for seed in SEEDS:
                for width in WIDTHS:
                    for budget in (BUDGETS if stage!="performance" else ("selected",)):
                        if stage=="performance":
                            file=run/"performance"/"outer"/f"{ds}_{fold}_{seed}_w{width}.npz"
                        else:
                            pred=run/"fixed" if stage=="fixed" else run/"neural"/"fixed"
                            file=pred/f"{ds}_{fold}_{seed}_{budget}_w{width}.npz"
                        yield (ds,fold,seed,width,budget,file)


def expected_manifest():
    rec=[]
    for stage in ("fixed","performance","neural"):
        for ds,h,s,w,step,path in matrix(stage):
            arms=(*TREEARMS,*[f"Rot{i}" for i in range(1,K[ds]-1)]) if stage=="fixed" else (PERF if stage=="performance" else NEURAL)
            rec.append(dict(stage=stage,ds=ds,h=h,seed=s,width=w,budget=str(step),
                            native_K=K[ds],arm_count=len(arms),arms=";".join(arms),file=path.relative_to(HERE).as_posix()))
    return pd.DataFrame(rec)


def verify_frozen_matrix():
    frozen=HERE/"stage5_expected_matrix.csv"
    pd.testing.assert_frame_equal(pd.read_csv(frozen,dtype={"budget":str}),expected_manifest())
    return hashfile(frozen)


def completeness(entries):
    missing=[p for *_,p in entries if not p.is_file() or p.stat().st_size==0]
    if missing:
        raise ValueError(f"Unscored: missing {len(missing)}/{len(entries)} shards; first: {missing[0].name}")
    # Verify all archives are readable and complete before collecting metrics, not just the last shard.
    for *_,p in entries:
        with zipfile.ZipFile(p) as archive:
            bad=archive.testzip()
            ensure(bad is None,f"CRC failure {p.name}/{bad}")


def reference_paths(ds):
    loc=STUDY/"mechanism_20261222"/"projection"/"boundary"/"matched"/"folds.csv"
    eval_csv=(STUDY/"independent_20261222"/"results"/"evaluation.csv" if ds=="AICOS" else
              STUDY/"selection"/"results"/ds/"evaluation.csv.gz")
    return loc,eval_csv


def reference(ds):
    loc,eval_csv=reference_paths(ds)
    m=pd.read_csv(loc,usecols=["person","old","fold","ds"]).query("ds==@ds").set_index("person",verify_integrity=True)
    e=pd.read_csv(eval_csv,usecols=["person","fold","y"])
    ensure(set(e.person)==set(m.index) and len(m)==PEOPLE[ds],"subject manifest mismatch "+ds)
    np.testing.assert_array_equal(e.person.map(m.old),e.fold)
    e["fold"]=e.person.map(m.fold)
    ensure(set(e.fold)==set(FOLDS) and set(e.y)==set(range(K[ds])),"fold/label roster mismatch")
    ensure(e.groupby("person").y.nunique().eq(K[ds]).all(),"incomplete per-person native K class roster")
    return e


def check_locks(path):
    tab=pd.read_csv(path)
    k=["ds","h","width","arm"]
    ensure(set(k+["value","steps"])<=set(tab),"performance lock schema")
    tab=tab.set_index(k,verify_integrity=True).sort_index()
    exp={(d,h,w,a) for d in DATA for h in FOLDS for w in WIDTHS for a in PERF}
    ensure(set(tab.index)==exp,"incomplete/extra performance locks")
    for (ds,h,w,a),r in tab.iterrows():
        ensure(r.steps in (600,1200,2400),"unexpected locked steps")
        ensure(any(abs(r.value-v)<1e-9 for v in GRID.get(a,(0.,))),"unexpected locked strength")
    return tab


def calibrated(source,locks,refs,dst,tree):
    # Only stage3 locked INNER OOF student predictions may be used, never target or teacher T.
    from scipy.optimize import minimize_scalar
    tab=pd.read_csv(source)
    keys=["ds","h","width","arm","inner_validation_fold","inner_seed"]
    expect=set(keys+["steps","value","file","logit_key"])
    ensure(expect<=set(tab) and not tab.duplicated(keys).any(),"source calibration manifest schema/duplication")
    keys4=keys[:4]
    ensure(set(tab[keys4].itertuples(index=False,name=None))==set(locks.index),"source method/fold locks don't match")
    temps={};trainproof=[]
    for key,g in tab.groupby(keys4,sort=True):
        ds,h,width,arm=key
        missing=set((v,s) for v in FOLDS if v!=h for s in ISEEDS)
        ensure(set(zip(g.inner_validation_fold,g.inner_seed))==missing,"source calibration missing fold/seed")
        weights=[];zs=[];ys=[]
        locked=locks.loc[key]
        for row in g.itertuples():
            ensure(int(row.steps)==int(locked.steps) and
                   (arm not in GRID or np.isclose(row.value,locked.value,rtol=0,atol=1e-10)), "OOF lock does not match")
            path=(HERE/row.file).resolve()
            base=(RUN/"performance"/"inner").resolve()
            ensure(path.is_relative_to(base) and path.is_file(),"OOF files must be in runs/performance/inner")
            ev=refs[ds]; v=ev[ev.fold==row.inner_validation_fold]
            with np.load(path,allow_pickle=False) as d:
                ensure(row.logit_key=="z","student calibration requires the locked raw student logits")
                integrity.check_inner(d,RUN,ds,h,arm,float(row.value),width,row.steps,row.inner_validation_fold,
                                      row.inner_seed,int(tree.loc[(ds,h),"use_extra"]))
                np.testing.assert_array_equal(d["person"],v.person)
                np.testing.assert_array_equal(d["y"],v.y)
                z=d[row.logit_key].astype(float)
            ensure(z.shape==(len(v),K[ds]) and np.isfinite(z).all(),"invalid source OOF logits")
            zs.append(z);ys.append(v.y.to_numpy())
            counts=v.person.value_counts()
            weights.append(1./v.person.map(counts).to_numpy())
            trainproof.append(dict(ds=ds,h=h,width=width,arm=arm,inner_validation_fold=row.inner_validation_fold,
                                   inner_seed=row.inner_seed,steps=row.steps,value=row.value,file=row.file,logit_key=row.logit_key,
                                   logit_sha256=hashlib.sha256(np.ascontiguousarray(z,dtype="<f8").tobytes()).hexdigest()))
        z=np.concatenate(zs)
        y=np.concatenate(ys)
        wt=np.concatenate(weights)
        z=z-z.max(axis=1,keepdims=True)
        ztrue=z[np.arange(len(y)),y]
        loss=lambda s: np.average(np.log(np.exp(z*s).sum(axis=1))-ztrue*s,weights=wt)
        opt=minimize_scalar(loss,bounds=(.25,4.),method="bounded",options={"xatol":1e-9})
        ensure(opt.success and np.isfinite(opt.fun),"scalar source calibration failed")
        inv=min((1.,.25,4.,float(opt.x)),key=loss)
        temps[key]=1./inv
    pd.DataFrame([dict(ds=d,h=h,width=w,arm=a,T=t) for (d,h,w,a),t in temps.items()]).to_csv(
        dst/"source_temperatures.csv",index=False,float_format="%.14g")
    pd.DataFrame(trainproof).to_csv(dst/"source_provenance.csv.gz",index=False)
    return temps


def collect(stage, entries, refs, temps=None, locks=None, teacher_locks=None):
    rows=[]; cms={}; proof=[]
    for ds,fold,seed,width,budget,path in entries:
        ref=refs[ds]
        ev=ref[ref.fold.eq(fold)].reset_index(drop=True)
        meta={}
        armset=(*TREEARMS,*[f"Rot{i}" for i in range(1,K[ds]-1)]) if stage=="fixed" else (
          PERF if stage=="performance" else NEURAL)
        with np.load(path,allow_pickle=False) as data:
            ensure(set(armset).issubset(data.files),"missing arm in "+path.name)
            np.testing.assert_array_equal(data["person"],ev.person)
            np.testing.assert_array_equal(data["y"],ev.y)
            if "row" in data:np.testing.assert_array_equal(data["row"],ref.index[ref.fold.eq(fold)].to_numpy())
            if stage=="fixed":
                ensure(set(data.files)=={"person","y","mixed",*armset},"unexpected fixed arm/metadata; refusing silent omission")
                ensure(int(data["mixed"])==int(teacher_locks.loc[(ds,fold),"use_extra"]),"wrong tree recipe")
            if stage=="performance":
                meta=integrity.performance_shard(data,RUN,ds,fold,seed,width,armset,locks,
                    int(teacher_locks.loc[(ds,fold),"use_extra"]),path)
            if stage=="neural":
                ensure("row" in data,"neural native row ids missing")
                meta=integrity.neural_shard(data,HERE,RUN,ds,fold,seed,width,budget,armset,ev,
                    ref.loc[ref.fold.ne(fold),"person"].unique(),path)
            y=ev.y.to_numpy()
            for arm in armset:
                z=data[arm]
                ensure(z.shape==(len(ev),K[ds]) and np.issubdtype(z.dtype,np.floating)
                       and np.isfinite(z).all(),f"bad logits: {path.name} {arm}")
                T=temps[ds,fold,width,arm] if temps is not None else None
                for person,ix in ev.groupby("person",sort=True).indices.items():
                    m,cm=scores(y[ix],z[ix])
                    if T is not None:
                        m2,cm2=scores(y[ix],z[ix].astype(float)/T)
                        np.testing.assert_array_equal(cm,cm2)
                        for col in ("NLL","Brier","ECE10"):m[col+"_T"]=m2[col]
                    rows.append(dict(ds=ds,fold=fold,seed=seed,width=width,budget=budget,
                                     arm=arm,person=person,windows=len(ix),**m))
                    key=width,budget,ds,seed,arm
                    if key not in cms:cms[key]=np.zeros_like(cm)
                    cms[key]+=cm
        proof.append(dict(ds=ds,fold=fold,seed=seed,width=width,budget=budget,arms=len(armset),windows=len(ev),
                          file=str(path.relative_to(HERE)),sha256=hashfile(path),**meta))
    return pd.DataFrame(rows),cms,proof


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=["fixed","performance","neural"])
    p.add_argument("--inventory",action="store_true",help="count files only; do not open or score predictions")
    p.add_argument("--out",type=Path,help="new directory under runs/analysis, never overwrite")
    p.add_argument("--source-oof",type=Path,help="optional verified stage3 calibration manifest")
    args=p.parse_args()
    contract_hash=verify_frozen_matrix()
    entries=list(matrix(args.stage))
    if args.inventory:
        print(json.dumps(dict(stage=args.stage,present=sum(p.is_file() and p.stat().st_size>0 for *_,p in entries),
                              required=len(entries),scored=False)))
        return
    ensure(args.stage=="performance" or args.source_oof is None,"OOF calibration only for matched stage3 outputs")
    completeness(entries)
    if args.stage=="neural":
        ensure(all(p.with_suffix(".json").is_file() for *_,p in entries),"stage4 companion manifests missing; no scoring")
    libs=sorted({row[0] for row in entries})
    refs={ds:reference(ds) for ds in libs}
    if args.stage in ("fixed","performance"):ensure(sum(map(len,refs.values()))==38267,"window count changed")
    dst=(args.out if args.out is not None else RUN/"analysis"/args.stage).resolve()
    base=(RUN/"analysis").resolve()
    ensure(dst.is_relative_to(base) and dst!=base and not dst.exists(),"destination must be new under runs/analysis")
    dst.parent.mkdir(parents=True,exist_ok=True)
    wip=Path(mkdtemp(prefix=".pending-stage5-",dir=dst.parent))
    try:
        locks=check_locks(RUN/"performance"/"locks.csv") if args.stage=="performance" else None
        tree=(pd.read_csv(HERE/"teacher_lock.csv").set_index(["ds","h"],verify_integrity=True)
              if args.stage in ("fixed","performance") else None)
        if tree is not None:
            ensure(set(tree.index)=={(d,h) for d in DATA for h in FOLDS},"tree lock missing/extra")
            ensure(tree.use_extra.eq((tree.mixed_fit<tree.raw_fit).astype(int)).all(),"tree lock inconsistent with frozen rule")
            for (ds,h),r in tree.iterrows():
                ensure(int(r.n)==refs[ds][refs[ds].fold!=h].person.nunique(),"teacher training pool identity count mismatch")
        if args.stage=="performance":
            checked=integrity.validate_selected(RUN,locks,GRID)
            pd.DataFrame(checked).to_csv(wip/"selected_source_audit.csv",index=False)
        temps=calibrated(args.source_oof,locks,refs,wip,tree) if args.source_oof is not None else None
        rows,cms,proof=collect(args.stage,entries,refs,temps,locks=locks,teacher_locks=tree)
        if args.stage=="neural":
            ap=pd.DataFrame(proof)
            ensure(ap.neural_runner.nunique()==1 and ap.groupby(["ds","fold"]).neural_teacher_id.nunique().eq(1).all(),
                   "inconsistent neural code/teacher identities across outer cells")
        pd.DataFrame(proof).to_csv(wip/"input_manifest.csv",index=False)
        report(rows,cms,wip,args.stage,12000)
        info=dict(stage=args.stage,shards=len(entries),fits=int(sum(x["arms"] for x in proof)),
                  people=sum(PEOPLE[d] for d in libs),windows=sum(map(len,refs.values())),
                  matrix_sha256=contract_hash,
                  scorer_sha256={f:hashfile(HERE/f) for f in ("stage5_score.py","stage5_report.py","stage5_integrity.py")},
                  reference_sha256={f.relative_to(STUDY).as_posix():hashfile(f) for d in libs for f in reference_paths(d)},
                  widths=list(WIDTHS),seeds=list(SEEDS),source_oof_temperature=temps is not None,
                  bootstrap="12000 library-stratified paired participant draws, six seed-averages fixed; descriptive",
                  neural_controls=["CE","LS10"] if args.stage=="neural" else [],validated="person and y sequences align to native evaluation manifest",
                  source_manifest_sha256=hashfile(args.source_oof) if args.source_oof else None,
                  performance_lock_sha256=hashfile(RUN/"performance"/"locks.csv") if locks is not None else None,
                  tree_lock_sha256=hashfile(HERE/"teacher_lock.csv") if tree is not None else None,
                  pooled="sum confusion over folds per seed/library; seed then equal library mean")
        (wip/"audit.json").write_text(json.dumps(info,indent=2)+"\n",encoding="utf-8")
        ensure(not dst.exists(),"destination already exists")
        wip.rename(dst)
    finally:
        # Remove only an empty temporary directory; preserve failed audit artifacts for inspection.
        if wip.is_dir() and not any(wip.iterdir()):wip.rmdir()
    print(f"Complete: {len(entries)} prediction shards; score tables at {dst}")


if __name__=="__main__":
    main()
