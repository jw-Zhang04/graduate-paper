"""Create disjoint candidate lists, extract new tests and reprocess historical training raw files."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from pathlib import Path
import re
import sys
from zipfile import ZipFile

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "partial_choice_20261212"
sys.path.insert(0, str(OLD))
from cohort import MAG, MFCC, PRIVATE, fetch, combinations, platform_map, members
from context_audit import label_context
import prepare

# Legacy feature scripts prepend other study directories, some with a score.py.
sys.path.insert(0, str(HERE))

DATA = HERE.parents[4] / "data"
CACHE = DATA / "ExtraSensory_intake"
PREV = CACHE / PRIVATE
ROOT = CACHE / HERE.name
K = 15


def freeze_table(path, table):
    if path.exists():
        pd.testing.assert_frame_equal(pd.read_csv(path),table.reset_index(drop=True),
                                      check_dtype=False,rtol=1e-11,atol=1e-11)
    else:
        table.to_csv(path,index=False)


def old_lists():
    frames = [pd.read_csv(path, usecols=["uid","timestamp"]) for path in
              (CACHE/"attoumi_sample.csv", PREV/"candidates.csv", PREV/"prospective"/"members.csv",
               PREV/"transfer"/"candidates.csv", PREV/"group_holdout"/"members.csv")]
    first = pd.read_csv(CACHE/"selected.csv")
    assert list(map(len,frames))+[len(first)] == [1036,1232,720,484,594,61]
    return pd.concat(frames), first


def choose(frame, rng, picked, used):
    chosen = []
    for label in frame.groupby("mapped").size().sort_values(kind="stable").index:
        sub = frame[frame.mapped == label]
        count=0
        for bout in rng.permutation(sub.bout.unique()):
            if bout in used:
                continue
            ts = sub.loc[sub.bout==bout, "timestamp"].to_numpy()
            if picked:
                ts = ts[np.abs(ts[:,None]-np.array(picked)).min(axis=1)>=600]
            if len(ts):
                when=int(rng.choice(ts))
                picked.append(when)
                chosen.append(when)
                used.add(bout)
                count+=1
                if count==3:
                    break
    return frame.set_index("timestamp").loc[sorted(chosen)].reset_index()


def select():
    prior, first = old_lists()
    main = pd.read_csv(PREV/"manifest.csv")
    dev = main[main.part == "dev"]
    legacy = pd.read_csv(CACHE/"attoumi_sample.csv")
    labels_to_id = dict(zip(dev.label,dev.class_id))
    assert set(labels_to_id.values())==set(range(K))
    mapping, platforms = combinations(CACHE), platform_map(CACHE)
    with ZipFile(CACHE/"partition.zip") as z:
        folds = {uid: int(re.search(r"fold_(\d+)", n)[1]) for n in z.namelist()
                 if "_test_" in n for uid in z.read(n).decode().split()}
    rng = np.random.default_rng(121216)
    history, chosen, flow, blocks = [], [], [], []
    with (ZipFile(CACHE/"original_labels.zip") as a, ZipFile(CACHE/"locations.zip") as b,
          ZipFile(CACHE/"features.zip") as c):
        labs, gps, files = map(members,(a,b,c))
        for person, uid in enumerate(sorted(files),1):
            signals = pd.read_csv(c.open(files[uid]),compression="gzip",usecols=["timestamp",MAG,MFCC])
            raw = pd.read_csv(a.open(labs[uid]),compression="gzip")
            raw.columns = raw.columns.str.removeprefix("original_label:")
            t = label_context(raw,mapping)[["timestamp","mapped","bout","multi_rule"]]
            blocked = np.unique(np.r_[signals.loc[first.loc[first.person_order==person,"feature_row"],"timestamp"],
                                      prior.loc[prior.uid==uid,"timestamp"]])
            old_bouts = t.set_index("timestamp").loc[blocked,"bout"]
            blocks.append(pd.DataFrame({"person":person,"timestamp":blocked,"bout":old_bouts.to_numpy()}))
            if uid not in gps:
                assert not (legacy.uid==uid).any()
                continue
            loc = pd.read_csv(b.open(gps[uid]),compression="gzip",usecols=["timestamp","latitude"])
            z = (t.merge(signals,on="timestamp",validate="1:1").merge(loc,on="timestamp",validate="1:1")
                 .dropna().sort_values("timestamp").assign(person=person,uid=uid,platform=platforms[uid],fold=folds[uid]))
            prev = legacy[legacy.uid==uid]
            if len(prev):
                h = z.set_index("timestamp").loc[prev.timestamp].reset_index()
                assert (prev.person==person).all() and (prev.platform==platforms[uid]).all()
                assert np.array_equal(prev.classe.to_numpy(),h.mapped.to_numpy())
                history.append(h)
            known = dev[dev.uid==uid]
            assert (known.person==person).all() and (known.fold==folds[uid]).all()
            assert (known.bout.to_numpy()==t.set_index("timestamp").loc[known.timestamp,"bout"].to_numpy()).all()
            stage = dict(person=person,eligible=len(z))
            if len(z):
                z["gap_prior"]=np.abs(z.timestamp.to_numpy()[:,None]-blocked).min(axis=1)
                z = z[z.gap_prior>=600].copy()
            stage["past_guard"]=len(z)
            if len(known):
                times=z.timestamp.to_numpy()
                z["gap_dev"]=np.abs(times[:,None]-known.timestamp.to_numpy()).min(axis=1)
                z=z[(z.gap_dev>=3600)&(~z.bout.isin(known.bout))].copy()
                z["forward"]=(z.timestamp >= known.timestamp.max()+3600).astype(int)
                z["status"]=np.where(z.mapped.isin(known.label),"seen","new_pair")
            else:
                z["forward"]=0
                z["gap_dev"]=np.nan
                z["status"]="new_person"
            z["clean_bout"]=(~z.bout.isin(old_bouts)).astype(int)
            z["main_bout_free"]=(~z.bout.isin(main.loc[main.uid==uid,"bout"])).astype(int)
            stage.update(clear=len(z),forward=int(z.forward.sum()))
            taken, used = [], set()
            for level in (1,0):
                rows=choose(z[z.forward==level],rng,taken,used)
                if len(rows):
                    chosen.append(rows)
                stage["drawn_forward" if level else "drawn_other"]=len(rows)
            flow.append(stage)
    blocked=pd.concat(blocks,ignore_index=True)
    assert len(blocked)==4126 and not blocked.duplicated(["person","timestamp"]).any()
    hist=pd.concat(history,ignore_index=True)
    assert len(hist)==1036
    fresh=pd.concat(chosen,ignore_index=True)
    assert fresh.gap_prior.min()>=600 and fresh.gap_dev.min()>=3600
    assert fresh.sort_values("timestamp").groupby("person").timestamp.diff().min()>=600
    assert not fresh.duplicated(["person","bout"]).any()
    assert fresh.groupby(["person","mapped","forward"]).size().max()<=3
    assert len(fresh.merge(dev,on=["person","bout"]))==0
    ROOT.mkdir(exist_ok=True)
    freeze_table(ROOT/"exclusions.csv",blocked)
    for name,frame in [("archive",hist),("fresh",fresh)]:
        folder=ROOT/name
        folder.mkdir(exist_ok=True)
        frame=frame.rename(columns={"mapped":"label"})
        frame["class_id"]=frame.label.map(labels_to_id)
        frame["record"]=np.arange(len(frame))
        assert frame.class_id.notna().all() and frame.groupby("person").fold.nunique().max()==1
        freeze_table(folder/"candidates.csv",frame)
        print(name,"rows people classes",len(frame),frame.person.nunique(),frame.label.nunique())
    d=pd.DataFrame(flow)
    freeze_table(HERE/"flow.csv",d)
    print(d.drop(columns="person").sum())
    print(fresh.groupby(["status","forward"]).agg(people=("person","nunique"),n=("person","size"),
                                                  classes=("mapped","nunique"),new_bout=("clean_bout","sum")))


class Archive:
    def __truediv__(self, name):
        assert name=="raw"
        return CACHE/"attoumi_raw"


def extract(name,jobs):
    folder=ROOT/name
    candidates=pd.read_csv(folder/"candidates.csv")
    source=folder if name=="fresh" else Archive()
    with ProcessPoolExecutor(max_workers=jobs,initializer=prepare.initialize,initargs=(CACHE,)) as pool:
        out=list(pool.map(prepare.process,repeat(CACHE),candidates.to_dict("records"),repeat(source),chunksize=4))
    candidates["qc"]=[v[0] for v in out]
    stats=pd.DataFrame([v[1] for v in out])
    freeze_table(folder/"qc.csv",pd.concat([candidates,stats],axis=1))
    qc=candidates.groupby(["platform","qc"]).size().rename("records").reset_index()
    freeze_table(HERE/f"{name}_qc.csv",qc)
    print(qc.to_string(index=False),flush=True)
    assert "join" not in set(candidates.qc)
    use=candidates[candidates.qc=="ok"].copy().reset_index(drop=True)
    acc,natural,_=[np.array(x,np.float32) for x in zip(*(out[i][2] for i in use.record))]
    assert np.isfinite(acc).all() and np.isfinite(natural).all()
    assert np.isfinite(use.latitude).all() and acc.shape==(len(use),3,3,66)
    cols=["record","person","platform","fold","class_id","label","multi_rule"]
    if name=="fresh":
        cols.extend(["forward","status","clean_bout","main_bout_free"])
    freeze_table(HERE/f"{name}.csv",use[cols])
    arrays=dict(acc=acc,natural=natural,record=use.record.to_numpy(),latitude=use.latitude.to_numpy(np.float32))
    path=folder/"features.npz"
    if path.exists():
        with np.load(path) as z:
            for k,v in arrays.items():
                np.testing.assert_array_equal(z[k],v)
    else:
        np.savez_compressed(path,**arrays)
    print("usable",len(use),use.person.nunique(),use.class_id.nunique(),
          "max join errors",stats[["diff_acc","diff_audio"]].max().to_list())
    if name=="fresh":
        print(use.groupby(["status","forward"]).agg(people=("person","nunique"),n=("person","size"),
                                                   classes=("label","nunique"),new_bout=("clean_bout","sum")))
    print(pd.crosstab(use.label,use.fold).to_string())


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=["select","fetch","fresh","archive"])
    p.add_argument("--jobs",type=int,default=5)
    args=p.parse_args()
    if args.action=="select":
        select()
    elif args.action=="fetch":
        fetch(CACHE,args.jobs,ROOT/"fresh")
    else:
        extract(args.action,args.jobs)
