"""Fixed additional natural tests outside all previous candidate lists and main bouts."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from pathlib import Path
from zipfile import ZipFile
import re
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from cohort import MAG, MFCC, PRIVATE, fetch, platform_map, combinations, members
from context_audit import label_context
import prepare


def choose(z, rng):
    selected = []
    for label in z.groupby("mapped").size().sort_values(kind="stable").index:
        sub = z[z.mapped == label]
        current = 0
        for group in rng.permutation(sub.bout.unique()):
            times = sub.loc[sub.bout == group, "timestamp"].to_numpy()
            if selected:
                times = times[(np.abs(times[:, None]-np.array(selected)).min(axis=1) >= 600)]
            if len(times):
                selected.append(int(rng.choice(times)))
                current += 1
                if current == 3:
                    break
    return z.set_index("timestamp").loc[sorted(selected)].reset_index()


def select(cache, root):
    base = cache/PRIVATE
    previous = [pd.read_csv(path)[["uid","timestamp"]] for path in
                (cache/"attoumi_sample.csv", base/"candidates.csv", base/"prospective"/"members.csv")]
    first = pd.read_csv(cache/"selected.csv")
    assert list(map(len, previous))+[len(first)] == [1036,1232,720,61]
    prior = pd.concat(previous)
    main = pd.read_csv(base/"manifest.csv")
    dev = main[main.part == "dev"]
    label_ids = dict(zip(dev.label,dev.class_id))
    mapping = combinations(cache)
    platforms = platform_map(cache)
    with ZipFile(cache/"partition.zip") as z:
        folds = {uid: int(re.search(r"fold_(\d+)", name)[1]) for name in z.namelist()
                 if "_test_" in name for uid in z.read(name).decode().split()}
    rng = np.random.default_rng(121204)
    chosen, flow = [], []
    with (ZipFile(cache/"original_labels.zip") as a, ZipFile(cache/"locations.zip") as b,
          ZipFile(cache/"features.zip") as c):
        labels, gps, files = map(members,(a,b,c))
        for person, uid in enumerate(sorted(files), 1):
            if uid not in gps:
                continue
            signals = pd.read_csv(c.open(files[uid]), compression="gzip", usecols=["timestamp",MAG,MFCC])
            raw = pd.read_csv(a.open(labels[uid]), compression="gzip")
            raw.columns = raw.columns.str.removeprefix("original_label:")
            t = label_context(raw, mapping)
            loc = pd.read_csv(b.open(gps[uid]), compression="gzip", usecols=["timestamp","latitude"])
            z = (t[["timestamp","mapped","bout","multi_rule"]]
                 .merge(signals, on="timestamp", validate="1:1")
                 .merge(loc, on="timestamp", validate="1:1").dropna().sort_values("timestamp"))
            if z.empty:
                continue
            known = dev[dev.uid == uid]
            fixed = first.loc[first.person_order == person, "feature_row"]
            blocked = np.unique(np.r_[signals.loc[fixed,"timestamp"],prior.loc[prior.uid == uid,"timestamp"]])
            z["gap_prior"] = np.abs(z.timestamp.to_numpy()[:,None]-blocked).min(axis=1)
            z["gap_dev"] = (np.abs(z.timestamp.to_numpy()[:,None]-known.timestamp.to_numpy()).min(axis=1)
                            if len(known) else np.nan)
            z["later_all"] = (z.timestamp > known.timestamp.max()).astype(int)
            z["status"] = np.where(z.mapped.isin(known.label),"seen","new_pair") if len(known) else "new_person"
            stage = dict(person=person,eligible=len(z))
            z = z[z.gap_prior >= 600]
            stage["past_guard"] = len(z)
            z = z[~z.bout.isin(main.loc[main.uid == uid,"bout"])]
            stage["other_bout"] = len(z)
            z = z[z.gap_dev.isna() | (z.gap_dev >= 3600)]
            stage["hour_guard"] = len(z)
            stage["combinations"] = z.mapped.nunique()
            selected = choose(z,rng)
            stage["sampled"] = len(selected)
            flow.append(stage)
            if len(selected):
                chosen.append(selected.assign(person=person,uid=uid,platform=platforms[uid],fold=folds[uid]))
    table = pd.concat(chosen,ignore_index=True).rename(columns={"mapped":"label"})
    table["class_id"] = table.label.map(label_ids)
    table["record"] = np.arange(len(table))
    assert table.class_id.notna().all()
    assert table.groupby(["person","label"]).size().max() <= 3
    assert table.gap_prior.min() >= 600 and table.gap_dev.min() >= 3600
    assert table.groupby("person").timestamp.diff().min() >= 600
    assert not table.duplicated(["person","bout"]).any()
    assert len(table[["person","bout"]].merge(main[["person","bout"]])) == 0
    assert table.person.is_monotonic_increasing
    path = root/"candidates.csv"
    if path.exists():
        pd.testing.assert_frame_equal(pd.read_csv(path),table,check_dtype=False,rtol=1e-12,atol=1e-12)
    else:
        table.to_csv(path,index=False)
    pd.DataFrame(flow).to_csv(HERE/"flow.csv",index=False)
    print("eligible and selected by stage",pd.DataFrame(flow).sum().drop("person").to_dict())
    print(table.groupby("status").agg(people=("person","nunique"),records=("uid","size"),
                                      classes=("label","nunique")).to_string(),flush=True)


def process(cache, root, jobs):
    cand = pd.read_csv(root/"candidates.csv")
    with ProcessPoolExecutor(max_workers=jobs, initializer=prepare.initialize, initargs=(cache,)) as pool:
        results = list(pool.map(prepare.process, repeat(cache), cand.to_dict("records"), repeat(root), chunksize=4))
    cand["qc"] = [s[0] for s in results]
    stats = pd.DataFrame([s[1] for s in results])
    pd.concat([cand,stats],axis=1).to_csv(root/"qc.csv",index=False)
    print("QC", cand.qc.value_counts().to_dict(), stats[["diff_acc","diff_audio"]].max().to_dict())
    assert "join" not in set(cand.qc)
    cand.groupby(["status","platform","qc"]).size().rename("records").reset_index().to_csv(HERE/"qc.csv",index=False)
    use = cand[cand.qc == "ok"].reset_index(drop=True)
    names = ["record","person","platform","fold","label","class_id","status","multi_rule","later_all"]
    public = use[names]
    path = HERE/"tests.csv"
    if path.exists():
        pd.testing.assert_frame_equal(pd.read_csv(path),public,check_dtype=False,check_exact=True)
    else:
        public.to_csv(path,index=False)
    acc, natural, _ = [np.array(x,dtype=np.float32) for x in zip(*(results[i][2] for i in use.record))]
    assert np.isfinite(acc).all() and np.isfinite(natural).all()
    matches = []
    for part in ("dev","locked"):
        with np.load(cache/PRIVATE/(part+".npz")) as x:
            cases = [(name,x["acc"][:,j],acc[:,j]) for j,name in enumerate(("native","common_g","rms"))]
            cases.append(("audio",x["natural"],natural))
            for field,base,fresh in cases:
                width = base.shape[-1]
                ref = base.reshape(-1,width)
                test = fresh.reshape(-1,width)
                idx = np.unique(np.vstack([ref,test]),axis=0,return_inverse=True)[1]
                equal = np.isin(idx[len(ref):],idx[:len(ref)])
                matches.append(dict(part=part,field=field,training_or_old=len(ref),fresh=len(test),
                                    exact_matches=int(equal.sum())))
    pd.DataFrame(matches).to_csv(HERE/"matches.csv",index=False)
    np.savez_compressed(root/"natural.npz",acc=acc,natural=natural,record=use.record.to_numpy(),
                        latitude=use.latitude.to_numpy(np.float32))
    print("Final support")
    print(use.groupby("status").agg(people=("person","nunique"),records=("uid","size"),classes=("label","nunique")))
    print(pd.crosstab(use.label,use.status))
    print("Time minima",use.gap_prior.min(),use.gap_dev.min(),use.groupby("person").timestamp.diff().min())


if __name__ == "__main__":
    parser=ArgumentParser()
    parser.add_argument("cache",type=Path)
    parser.add_argument("stage",choices=("select","fetch","extract"))
    parser.add_argument("--jobs",type=int,default=5)
    opts=parser.parse_args()
    dest=opts.cache/PRIVATE/"transfer"
    dest.mkdir(exist_ok=True)
    if opts.stage=="select":
        select(opts.cache,dest)
    elif opts.stage=="fetch":
        fetch(opts.cache,opts.jobs,dest)
    else:
        process(opts.cache,dest,opts.jobs)
