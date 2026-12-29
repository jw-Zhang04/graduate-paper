"""Read-only, CPU-only provenance checks for the actual stage 3/4 producers."""
import hashlib
import json
from functools import lru_cache
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from stage5_report import ensure

FOLDS=tuple(range(4))
FIXED={"CE":"CE","LS":"LS10","Mass":"Mass","Prior3":"Prior3","Prior6":"Prior6","SFixed3":"SFixed3","SFixed6":"SFixed6"}


def archive_digest(data):
    # Independently reproduces neural_oof.digest for NPZ contents.
    d=hashlib.sha256()
    for k in sorted(data):
        x=np.ascontiguousarray(data[k])
        d.update(str((x.dtype.str,x.shape)).encode()); d.update(memoryview(x).cast("B")); d.update(b"\0")
    return d.hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


@lru_cache(maxsize=16)
def performance_signature(run,ds):
    x=read_json(run/"performance"/"contract"/(ds+".json"))
    ensure(x["ds"]==ds and x["code_sha256"].startswith(x["version"]+"-") and
           len(x["source_sha256"])==64 and len(x["code_sha256"].split("-")[-1])==64,"performance contract fingerprint")
    return x["code_sha256"]+"|"+x["source_sha256"]


def check_inner(d,run,ds,h,arm,val,w,steps,v,seed,mixed):
    # Merely proving person/y are OOF cannot show the student or teacher excluded both held folds.
    pair=tuple(i for i in FOLDS if i not in (h,v))
    checkarm="KD" if arm=="LowKD" and np.isclose(val,.1,rtol=0,atol=1e-10) else arm
    ident=f"{checkarm}v{round(val*1000):04d}"
    ensure(h!=v and len(pair)==2 and str(d["stamp"].item())==performance_signature(run,ds) and
           str(d["ds"].item())==ds and d["case"].item()==ident,"inner signature/target identity")
    np.testing.assert_array_equal(d["meta"],[*pair,v,mixed,seed,w,steps])


def performance_shard(d,run,ds,h,s,w,arms,locks,mixed,path):
    ensure(d["stamp"].item()==performance_signature(run,ds) and d["ds"].item()==ds and
           d["mixed"].item()==mixed,"outer performance identity")
    np.testing.assert_array_equal(d["meta"],[h,mixed,s,w])
    order=list(d["lock_arms"].astype(str))
    ensure(len(order)==len(arms) and set(order)==set(arms),"incorrect performance lock identities")
    subset=locks.xs((ds,h,w),level=("ds","h","width"))
    np.testing.assert_array_equal(d["lock_steps"],[subset.loc[a,"steps"] for a in order])
    np.testing.assert_allclose(d["lock_values"],[subset.loc[a,"value"] for a in order],rtol=0,atol=1e-10)
    done=list(d["completed"].astype(str)); sources=list(d["sources"].astype(str))
    ensure(len(done)==len(sources)==len(arms) and set(done)==set(arms),"not every method completed")
    reuse=0
    for arm,p in zip(done,sources):
        if p=="stage3:train":continue
        n=int(subset.loc[arm,"steps"]); val=float(subset.loc[arm,"value"])
        ensure(arm in FIXED and n in (1200,2400) and (arm in ("CE","Mass") or np.isclose(val,.1,atol=1e-10,rtol=0)),
               "ineligible reuse of fixed output")
        fname=f"{ds}_{h}_{s}_{n}_w{w}.npz"
        ensure(p==f"fixed:{fname}:{FIXED[arm]}","incorrect stage2 reuse source")
        with np.load(run/"fixed"/fname,allow_pickle=False) as ref:
            for a in ["person","y","mixed"]:np.testing.assert_array_equal(d[a],ref[a])
            np.testing.assert_array_equal(d[arm],ref[FIXED[arm]])
        reuse+=1
    return dict(reused_fixed_arms=reuse,trained_selected_arms=len(arms)-reuse)


def priority_score(tab,dimension,order):
    scores=tab.set_index(dimension,verify_integrity=True).source_F1
    ensure(set(scores.index)==set(order) and np.isfinite(scores).all(),"selected source candidate coverage")
    # Exactly .1 pp below the leading F1 is not a tie; smaller gaps use declared order.
    return next(x for x in order if float(scores.max()-scores.loc[x]) < .1-1e-12)


def validate_selected(run,locks,grids):
    answers=[]
    for ds in locks.index.get_level_values("ds").unique():
        dr=run/"performance"/"selection"
        S=pd.read_csv(dr/(ds+"_strength_candidates.csv")); L=pd.read_csv(dr/(ds+"_length_candidates.csv"))
        keys=["ds","h","width","arm"]
        expected=set(locks.loc[ds].index)
        for f in (S,L):
            ensure(set(f.ds)=={ds} and set(f[keys[1:]].itertuples(index=False,name=None))==expected,"source scores/lock coverage")
        smap={k:g for k,g in S.groupby(keys)};lmap={k:g for k,g in L.groupby(keys)}
        for key in ((ds,*k) for k in sorted(expected)):
            a=key[3]; st=smap[key];le=lmap[key];lock=locks.loc[key]
            ensure(st.steps.eq(1200).all(),"strength scored outside the frozen 1200 cycle")
            v=priority_score(st,"value",grids.get(a,(0.,)))
            n=priority_score(le,"steps",(600,1200,2400))
            ensure(st.selected.dtype==bool and le.selected.dtype==bool and
                   st.selected.eq(st.value==v).all() and le.selected.eq(le.steps==n).all(),"source winner labels invalid")
            ensure(le.value.eq(v).all() and np.isclose(lock.value,v,atol=1e-10,rtol=0) and lock.steps==n,
                   "source-only lock disagrees with rule")
            answers.append(dict(ds=ds,h=key[1],width=key[2],arm=a,value=v,steps=n,
                                strength_n=len(st),length_n=len(le)))
    return answers


@lru_cache(maxsize=16)
def neural_source(base,ds,h,expected_source):
    # Outer-label-free: check subject identities against the frozen roster, not any score.
    src=read_json(base/"source.json"); cal=read_json(base/"temperatures.json")
    ensure(src["ds"]==ds and set(src["folds"])==set(FOLDS)-{h} and set(src["people"])==set(expected_source)
           and len(src["people"])==len(expected_source),"neural source contains held-out or missing person/fold")
    ensure(cal["fingerprint"]==src["fingerprint"] and len(src["fingerprint"])==64,"neural source/temperature identity")
    groups=cal["subfolds"]
    ensure(set(groups)=={str(i) for i in FOLDS},"neural scored subsets incomplete")
    all_people=set(src["people"]);seen=set()
    for j in FOLDS:
        g=groups[str(j)]; held=set(g["scored_people"]);fit=set(g["fit_people"])
        ensure(held and not (seen&held) and fit==all_people-held and not fit&held,"neural calibration-person leakage")
        seen|=held
        ensure(all(.25<=float(g[str(a)]["T"])<=4. for a in (3,6)),"neural teacher T out of range")
    ensure(seen==all_people,"neural scoring partition incomplete")
    with np.load(base/"cal_oof.npz",allow_pickle=False) as oof:
        ensure(archive_digest(oof)==cal["oof_digest"],"neural source OOF digest")
        np.testing.assert_array_equal(oof["source_row"],np.arange(src["n"]))
        sub=oof["sub"]
        ensure(set(sub)==set(FOLDS) and len(oof["y"])==len(sub)==src["n"],"incomplete neural OOF labels/subfolds")
        for j,v in combinations(FOLDS,2):
            for held in (j,v):
                for a in (3,6):
                    z=oof[f"drop{j}{v}_v{held}_a{a}"]
                    ensure(z.shape==((sub==held).sum(),6) and np.isfinite(z).all(),"bad OOF teacher logits")
    for excl in [*(str(i) for i in FOLDS),*(f"{j}{v}" for j,v in combinations(FOLDS,2))]:
        p=base/("exclude_"+excl+".pt")
        ensure(p.is_file() and p.stat().st_size>0,"missing independent OOF teacher fit")
    return src["fingerprint"],cal["oof_digest"]


def neural_shard(data,here,run,ds,h,seed,width,steps,arms,ev,source_people,path):
    meta=read_json(path.with_suffix(".json"))
    ensure((meta["ds"],meta["h"],meta["seed"],meta["width"],meta["steps"],meta["n"])==(ds,h,seed,width,steps,len(ev)),
           "neural shard manifest identity")
    ensure(set(meta["arms"])==set(arms) and len(meta["arms"])==len(arms) and
           set(data.files)=={"row","person","y",*arms},"neural arm roster")
    ensure(0<=meta["input_error_max"]<2e-5 and len(meta["runner_fingerprint"])==64 and
           archive_digest(data)==meta["output_digest"],"neural prediction/augmentation hash check")
    src=(here/meta["teacher_dir"]).resolve()
    ensure(src.is_relative_to((run/"neural"/"teachers").resolve()),"neural teacher directory outside approved study")
    fingerprint,oof=neural_source(src,ds,h,tuple(sorted(map(str,source_people))))
    ensure(fingerprint==meta["source_fingerprint"],"neural shard has different teacher provenance")
    control=meta["baseline_anchor"]
    ensure(control["source"]=="retrained_same_student" and isinstance(control["stage2_checked"],bool),"invalid anchor provenance")
    anchor=(run/"fixed"/path.name)
    ensure(not control["stage2_checked"] or anchor.is_file(),"claimed checked anchor missing")
    exact=False
    if anchor.exists():
        with np.load(anchor,allow_pickle=False) as a:
            for k in ("person","y","CE","LS10"):np.testing.assert_array_equal(data[k],a[k])
        exact=True
    return dict(neural_teacher_id=fingerprint,neural_oof_digest=oof,neural_runner=meta["runner_fingerprint"],
                anchor_matched_now=exact,anchor_matched_at_fit=control["stage2_checked"])
