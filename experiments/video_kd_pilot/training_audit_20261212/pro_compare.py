"""Evaluate P1 and P2 against the corresponding fixed students."""
from itertools import product

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from partitions import T, OLD, SEEDS
from regroup import OUT, read_corrected, SCHEMES
from pro_controls import MAPS
from source_audit import RESULTS
from uncertainty import contrast, draw_weights, DRAWS, get, FIELDS


def historical(d):
    records = {}
    for file in (T/"predictions.csv.gz",T/"mean_target/predictions.csv.gz"):
        for part in pd.read_csv(file,chunksize=50000,float_precision="round_trip"):
            if "source" in part:
                part=part[part.source=="rlvs_dev"]
            for (f,k,method),z in part.groupby(["fold","seed","method"]):
                if method in ("ce","kd","mean") or method.startswith(("tier","shuffle")):
                    records.setdefault((int(f),int(k),method),[]).append(z)
    reference={}
    for (f,k,method),chunks in records.items():
        ids=np.flatnonzero(d.fold.to_numpy()==f)
        z=pd.concat(chunks).set_index("clip").loc[d["clip"].iloc[ids]]
        assert np.array_equal(z.label,d.label.iloc[ids]) and np.array_equal(z.group,d.orig_group.iloc[ids])
        reference[f,k,method]=(ids,z.margin.to_numpy())
        if method in ("kd","ce"):
            va,m=get(RESULTS,"replay","A",f,k,method,30)
            assert np.array_equal(ids,va) and np.array_equal(m,reference[f,k,method][1])
    return reference


def compare(root):
    d,_=read_corrected()
    new=root==OUT
    ref={} if new else historical(d)
    schemes=SCHEMES if new else "A"
    groups=np.unique(d.group,return_inverse=True)[1].ravel()
    weights=draw_weights(d.group.nunique(),DRAWS)
    records,details=[],[]
    for a,b in (("quarter","mean"),("kd","quarter"),("tier","matched"),("matched","shuffle"),("kd","matched")):
        seeds=SEEDS[:6] if new else (OLD if a=="quarter" or b=="quarter" else list(product(OLD,MAPS)))
        def getter(s,f,run):
            seed,key=run if isinstance(run,tuple) else (run,MAPS[(run-SEEDS[0])%3])
            def fetch(arm):
                if arm=="matched":
                    return get(root,"pro",s,f,seed,f"matched{key}",30)
                if arm=="quarter":
                    return get(root,"pro",s,f,seed,arm,30)
                if new:
                    return get(root,"primary" if arm=="kd" else "mechanism",s,f,seed,arm,30)
                name=arm+str(key) if arm in ("tier","shuffle") else arm
                return ref[f,seed,name]
            return fetch(a),fetch(b)
        rows,pairs=contrast(a+"-"+b,schemes,seeds,getter,groups,d.label.to_numpy(),weights,DRAWS)
        for r in pairs:
            if isinstance(r["seed"],tuple):
                r["seed"],r["mapping"]=r["seed"]
            elif "matched" in r["contrast"]:
                r["mapping"]=MAPS[(r["seed"]-SEEDS[0])%3]
        records.extend(rows)
        details.extend(pairs)
    pd.DataFrame(details).to_csv(root/"pairs_pro.csv.gz",index=False)
    summary=pd.DataFrame(records)
    summary.to_csv(root/"intervals_pro.csv",index=False)
    print(root.name,summary[summary.metric.isin(["auc","f1"])][["contrast","metric","estimate","group_low","group_high","n_seeds"]].round(5).to_string(index=False))


if __name__=="__main__":
    with threadpool_limits(limits=1):
        for root in (RESULTS,OUT):
            compare(root)
