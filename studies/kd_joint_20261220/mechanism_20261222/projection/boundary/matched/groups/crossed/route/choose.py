"""Train-person routing choice. This script reads no outer scores."""
from pathlib import Path
from itertools import combinations
import sys
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]))
from readouts import DATA, M, evaluation, f1

POINTS = (600,750,900,1050,1200)


def rates(y,p,anchor,k):
    ok = p==y
    return [f1(y,p,k).mean(),100*ok.mean(),100*(~anchor & ok).mean(),100*(anchor & ~ok).mean()]


def inside(ds):
    ev = evaluation(ds,True)
    k = ev.y.nunique()
    rows = []
    with np.load(HERE/f"inner_{ds}.npz") as archive:
        for a,b in combinations(range(4),2):
            val = ev[~ev.fold.isin([a,b])]
            for seed in (24101,24102):
                for step in POINTS:
                    stem = f"fold{20+10*a+b}_{seed}_"
                    z = {arm:archive[stem+arm+"_"+str(step)] for arm in "LBFHE"}
                    for person,ix in val.groupby("person").indices.items():
                        y = val.y.values[ix]
                        v, = np.unique(val.fold.values[ix])
                        h, = set(range(4))-{a,b,v}
                        ref = z["L"][ix]==y
                        for arm,p in z.items():
                            rows.append([ds,h,a,b,v,person,seed,step,arm,*rates(y,p[ix],ref,k)])
    out = pd.DataFrame(rows,columns="ds h a b v person seed steps arm F1 acc fix harm".split())
    key = ["ds","h","a","b","v","person","seed","steps"]
    old = pd.read_csv(M/"validation.csv.gz")
    expected = old[(old.ds==ds)&old.steps.isin([600,1200])].set_index(key).F1.sort_index()
    actual = out[(out.arm=="L")&out.steps.isin([600,1200])].set_index(key).F1.sort_index()
    pd.testing.assert_series_equal(actual,expected,rtol=0,atol=1e-8)
    assert not out.duplicated(["h","person","seed","steps","arm"]).any()
    assert len(out)==ev.person.nunique()*3*2*len(POINTS)*5
    return out


def choose(people):
    avg = people[people.steps>600].groupby(["ds","h","arm"])[["fix","harm","F1","acc"]].mean()
    gains = []
    for arm in ["H","E"]:
        diff = avg.xs(arm,level="arm")-avg.xs("F",level="arm")
        gains.append(diff.assign(arm=arm,worst=np.minimum(diff.fix,-diff.harm)).reset_index())
    out = pd.concat(gains,ignore_index=True)
    out["selected"] = out.groupby(["ds","h"]).worst.rank(ascending=False,method="first")==1
    assert out.selected.sum()==len(out)/2
    return out


if __name__=="__main__":
    people = pd.concat([inside(ds) for ds in DATA],ignore_index=True)
    plan = choose(people)
    people.to_csv(HERE/"inner_people.csv.gz",index=False,float_format="%.12g",compression={"method":"gzip","mtime":0})
    plan.to_csv(HERE/"choices.csv",index=False,float_format="%.12g")
    print(plan[plan.selected].round(4).to_string(index=False))
