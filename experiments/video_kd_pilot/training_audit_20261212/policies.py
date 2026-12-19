"""Out-of-fold uncertainty for training-only stopping and calibration policies."""
import argparse
from functools import lru_cache
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from collect import metrics
from source_audit import RESULTS
from regroup import OUT, SCHEMES, read_corrected
from partitions import SEEDS
from uncertainty import draw_weights, contrast, get, DRAWS, FIELDS


def evaluate(root):
    d,_=read_corrected()
    y=d.label.to_numpy()
    groups=np.unique(d.group,return_inverse=True)[1].ravel()
    weights=draw_weights(d.group.nunique(),DRAWS)
    schemes=SCHEMES if root==OUT else "ABCDE"
    choices=pd.read_csv(root/"nested.csv",float_precision="round_trip").set_index(["scheme","fold","seed","arm","rule"]).sort_index()
    assert choices.index.is_unique
    @lru_cache(maxsize=None)
    def chosen(s,f,seed,arm,rule,treatment):
        row=choices.loc[(s,f,seed,arm,rule)]
        ids,m=get(root,"primary",s,f,seed,arm,int(row.epoch))
        if treatment=="scale":
            m=m*row.multiplier
            q=metrics(y[ids],m[None,:])
            np.testing.assert_allclose([q["nll"][0],q["f1"][0],q["auc"][0]],
                                       [row.scaled_nll,row.f1,row.auc],atol=1.e-10,rtol=0)
        elif treatment=="threshold":
            m=m-row.threshold
            np.testing.assert_allclose(metrics(y[ids],m[None,:])["f1"][0],row.threshold_f1,atol=1e-10,rtol=0)
        else:
            assert treatment=="raw"
        return ids,m
    rows,cells=[],[]
    def compare(key,a,b,metrics_to_keep):
        def get_pair(s,f,seed):
            return chosen(s,f,seed,*a),chosen(s,f,seed,*b)
        r,c=contrast(key,schemes,SEEDS[:6],get_pair,groups,y,weights,DRAWS)
        rows.extend(v for v in r if v["metric"] in metrics_to_keep)
        cells.extend({k:val for k,val in v.items() if k not in FIELDS or k in metrics_to_keep} for v in c)
    for arm in ("ce","kd"):
        base=(arm,"fixed30","raw")
        compare(arm+"_scale30",(arm,"fixed30","scale"),base,["nll"])
        compare(arm+"_threshold30",(arm,"fixed30","threshold"),base,["f1","acc"])
        for rule in ("inner_nll","inner_f1"):
            compare(arm+"_"+rule+"-30",(arm,rule,"raw"),base,FIELDS)
    for rule,policy,keep in (("fixed30","scale",["nll"]),("fixed30","threshold",["f1","acc"]),
                             ("inner_nll","raw",FIELDS),("inner_f1","raw",FIELDS)):
        compare("kd-ce_"+rule+"_"+policy,("kd",rule,policy),("ce",rule,policy),keep)
    frame=pd.DataFrame(rows)
    frame.to_csv(root/"intervals_policies.csv",index=False)
    pd.DataFrame(cells).to_csv(root/"pairs_policies.csv.gz",index=False)
    print(frame[frame.metric.isin(("nll","f1"))][["contrast","metric","estimate","seed_t_low",
        "seed_t_high","group_low","group_high","positive_seeds"]].round(5).to_string(index=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--corrected",action="store_true")
    with threadpool_limits(limits=1):
        evaluate(OUT if parser.parse_args().corrected else RESULTS)
