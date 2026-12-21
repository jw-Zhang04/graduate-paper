"""Factorial contrasts at the person level. Reuse the pre-existing participants and scoring units."""
import sys
import torch
import numpy as np
import pandas as pd
from scipy.special import log_softmax

from train_views import FIRST, OUT, VIEWS, AXES, ce, pools
from model import load, predict
sys.path.insert(0,str(FIRST.parent/"cross_action"))
from replay import recording_pairs, votes, REL, WALK, UP

KEYS = ["view","fold","person","seed"]
METRICS = ["F1","NLL","acc","down_recall","walk_to_up","up_to_walk","relative"]


def evaluate():
    torch.set_num_threads(1)
    d, raw = pools.build("MOT",verify=True)
    _,count,rival = votes(d)
    groups = list(recording_pairs(d,count,rival))
    last = d.groupby(["person","y","trial"]).score.transform("any")
    rows, records = [], []
    steps = pd.read_csv(FIRST/"stops.csv",index_col="fold").CE
    for h,g in d.groupby("fold"):
        for seed in ce.SEEDS:
            path = OUT/f"fold{h}_{seed}"
            items = {}
            for f in ("predictions","loss","means","joint"):
                with np.load(path/(f+".npz")) as store:
                    items.update({a:store[a] for a in store.files})
            assert len(items)==30
            for arm in ("CE","D","LS"):
                root = REL if arm=="LS" else FIRST
                model, info = load(root/arm/f"{steps[h]}_fold{h}_{seed}.pt")
                assert set(info["people"])==set(d[d.fold!=h].person)
                items[arm]=predict(model,raw[g.index]).numpy()
            for file in ("fit.csv","loss.csv","means.csv","joint.csv"):
                records.append(pd.read_csv(path/file))
            z = np.stack(list(items.values())).astype(float)
            pred = z.argmax(-1)
            m = z[:,:,UP]-z[:,:,WALK]
            for view,keep in (("index",d.score),("other",~last)):
                for person, sub in g[keep.loc[g.index]].groupby("person"):
                    idx = g.index.get_indexer(sub.index)
                    y = sub.y.to_numpy()
                    t = np.eye(6)[y]
                    p = pred[:,idx]
                    one = np.eye(6)[p]
                    f1 = 100*(2*(t*one).sum(1)/(t+one).sum(1)).mean(1)
                    nll = -(t*log_softmax(z[:,idx],axis=2)).sum(2).mean(1)
                    parts = [m[:,g.index.get_indexer(i)]-m[:,g.index.get_indexer(j)].mean(1,keepdims=True)
                             for v,u,_,i,j in groups if (view,person)==(v,u)]
                    diff = np.concatenate(parts,axis=1).mean(1) if parts else np.full(len(items),np.nan)
                    measures = np.c_[f1,nll,100*(p==y).mean(1),100*(p[:,y==0]==0).mean(1),
                                     100*(p[:,y==WALK]==UP).mean(1),100*(p[:,y==UP]==WALK).mean(1),diff]
                    rows.extend((view,h,person,seed,a,*values) for a,values in zip(items,measures,strict=True))
    scores = pd.DataFrame(rows,columns=KEYS+["arm"]+METRICS)
    assert len(scores)==2*24*6*33 and not scores.duplicated(KEYS+["arm"]).any()
    fits = pd.concat(records,ignore_index=True)
    assert len(fits)==30*24 and not fits.duplicated(["fold","seed","arm"]).any()
    old = pd.read_csv(REL/"scores.csv.gz")
    anchors = scores[scores.arm.isin(["CE","D","6_raw_E","6_raw_H","LS"])].copy()
    anchors.arm = anchors.arm.str.replace("6_raw_","",regex=False)
    compare = anchors.merge(old,on=KEYS+["arm"],validate="one_to_one")
    assert len(compare)==len(anchors)
    for metric in ("F1","NLL","acc"):
        np.testing.assert_allclose(compare[metric+"_x"],compare[metric+"_y"],atol=1e-6)
    scores.to_csv(OUT/"scores.csv.gz",index=False)
    fits.to_csv(OUT/"training.csv",index=False)
    lev = scores.groupby(["view","arm"])[METRICS].mean()
    train = pd.concat([fits,old[old.arm.isin(["CE","D","LS"])].drop_duplicates(["fold","seed","arm"])])
    lev["train_f1"] = lev.index.get_level_values("arm").map(train.groupby("arm").train_f1.mean())
    lev["gap"] = lev.train_f1-lev.F1
    lev.to_csv(OUT/"levels.csv")
    return scores,old


def cube(levels, prefix, score):
    # Each main effect is averaged equally over the other two factors.
    from itertools import product, combinations
    results = {}
    for size in (1,2,3):
        for focus in combinations(range(3),size):
            contrast = 0
            for bits in product((0,1),repeat=3):
                sign = np.prod([2*bits[i]-1 for i in focus])
                entry = score(*(levels[i][j] for i,j in enumerate(bits)))
                contrast = contrast + sign*entry
            results[prefix+"."+"x".join("abc"[i] for i in focus)] = contrast/(2**(3-size))
    return results


def comparisons(s, old):
    by_arm = {a:g.set_index(KEYS)[METRICS].sort_index() for a,g in s.groupby("arm")}
    def obs(axes,v,arm):
        return by_arm[f"{axes}_{v}_{arm}"]
    def loss(temp,weight,arm):
        if (temp,weight)==(2,50):
            return by_arm["D"] if arm=="D" else obs(6,"raw",arm)
        return by_arm[f"T{temp}_{weight}_{arm}"]
    def joint(temp,weight,view):
        if view=="raw":
            return loss(temp,weight,"E")
        if (temp,weight)==(2,50):
            return obs(6,view,"E")
        return by_arm[f"J{temp}_{weight}_{view}"]
    diff = {}
    for other in ("raw","shift"):
        diff.update(cube([(1,2),(25,50),(other,"same")],"j_"+other,joint))
        for t in (1,2):
            for w in (25,50):
                diff[f"J{t}_{w}_same-{other}"] = joint(t,w,"same")-joint(t,w,other)
            diff[f"J{t}_weight_x_same-{other}"] = diff[f"J{t}_50_same-{other}"]-diff[f"J{t}_25_same-{other}"]
    for t in (1,2):
        for w in (25,50):
            for base in ["CE","LS"]:
                diff[f"T{t}_{w}_D-{base}"] = loss(t,w,"D")-by_arm[base]
                diff[f"J{t}_{w}_same-{base}"] = joint(t,w,"same")-by_arm[base]
            diff[f"J{t}_{w}_same-original"] = joint(t,w,"same")-obs(6,"raw","E")
    for v in VIEWS:
        diff[f"mean-{v}"] = by_arm["mean"]-obs(6,v,"E")
    for level in ("mean_p","mean_r"):
        diff[f"{level}-raw"] = by_arm[level]-obs(6,"raw","E")
        diff[f"mean-{level}"] = by_arm["mean"]-by_arm[level]
    diff["p_x_r"] = diff["mean-mean_p"]-diff["mean_r-raw"]
    for control in ("raw","shift"):
        diff.update(cube([(3,6),(control,"same"),("H","E")],"v_"+control,obs))
        for arm in ("E","H"):
            change = {a:obs(a,"same",arm)-obs(a,control,arm) for a in AXES}
            for a in AXES:
                diff[f"{a}_{arm}_same-{control}"] = change[a]
            diff[f"6-3_{arm}_same-{control}"] = change[6]-change[3]
    for a in AXES:
        for v in VIEWS:
            diff[f"{a}_{v}_E-H"] = obs(a,v,"E")-obs(a,v,"H")
            diff[f"{a}_{v}_E-CE"] = obs(a,v,"E")-by_arm["CE"]
    for v in VIEWS:
        diff[f"6-3_{v}_E"] = obs(6,v,"E")-obs(3,v,"E")
        diff[f"6-3_{v}_E-H"] = diff[f"6_{v}_E-H"]-diff[f"3_{v}_E-H"]
    for low,high in [("D","H"),("H","E")]:
        diff.update(cube([(1,2),(25,50),(low,high)],f"l_{high}-{low}",loss))
        for t in (1,2):
            for w in (25,50):
                diff[f"T{t}_{w}_{high}-{low}"] = loss(t,w,high)-loss(t,w,low)
    for arm in "DHE":
        for w in (25,50):
            diff[f"T2-1_{w}_{arm}"] = loss(2,w,arm)-loss(1,w,arm)
        diff[f"TxWeight_{arm}"] = diff[f"T2-1_50_{arm}"]-diff[f"T2-1_25_{arm}"]
        for t in (1,2):
            diff[f"T{t}_50-25_{arm}"] = loss(t,50,arm)-loss(t,25,arm)
    for t in (1,2):
        for w in (25,50):
            diff[f"T{t}_{w}_E-CE"] = loss(t,w,"E")-by_arm["CE"]
    for source,expr,name in [(old,"EWRG","correct_x_wrong"),
                              (pd.read_csv(FIRST.parent/"cross_action/results/scores.csv.gz"),"EABK","pair_x_others")]:
        a,b,c,d = [source[source.arm==arm].set_index(KEYS)[["F1","NLL","acc"]].sort_index() for arm in expr]
        diff[name] = a-b-c+d
    return diff

def summarize(diff):
    rows = []
    rng = np.random.default_rng(20261222)
    draws = {n:rng.integers(n,size=(20000,n)) for n in [3,21,24]}
    for name, table in diff.items():
        for view,g in table.groupby("view"):
            per = g.groupby("person").mean()
            for metric in per.columns:
                values = per[metric].dropna()
                avg = values.mean()
                low,high = np.quantile(values.to_numpy()[draws[len(values)]].mean(1),[.025,.975])
                by_seed = g[metric].groupby("seed").mean().dropna()
                by_fold = g[metric].groupby("fold").mean().dropna()
                rows.append((view,name,metric,len(values),avg,low,high,(values>1e-9).sum(),(values< -1e-9).sum(),
                             (by_seed>0).sum(),(by_fold>0).sum()))
    result = pd.DataFrame(rows,columns="view contrast metric n mean lo hi up down seeds_up folds_up".split())
    result.to_csv(OUT/"contrasts.csv",index=False)
    print(result.query("metric=='F1' and contrast in ['6_E_same-raw','6_E_same-shift','TxWeight_E','pair_x_others','correct_x_wrong']").round(4).to_string(index=False))


def trajectories():
    inner = pd.read_csv(FIRST/"inner.csv.gz")
    assert len(inner)==4*3*2*4*18 and (inner.h!=inner.v).all()
    curves = inner.groupby(["h","v","seed","step","arm"])[["f1","nll"]].mean().unstack()
    assert not curves.isna().any().any()
    means = curves.groupby("step").mean()
    table = pd.concat([means.f1.add_prefix("F1_"),means.nll.add_prefix("NLL_")],axis=1)
    for a,b in [("E","H"),("H","D"),("E","CE")]:
        table[a+"-"+b] = means.f1[a]-means.f1[b]
    table.to_csv(OUT/"progress.csv")


if __name__=="__main__":
    trajectories()
    summarize(comparisons(*evaluate()))
