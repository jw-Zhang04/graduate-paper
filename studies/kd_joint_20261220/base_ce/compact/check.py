"""Verify saved CNNs on raw accelerometer windows. Recreate matched test and train metrics."""
import sys

import numpy as np
import pandas as pd
import torch

from pools import HERE, OUT, SETS, build
from baseline import SEEDS, train
from model import load, predict
from retrain import pools


def verify_choices(d, path, best):
    raw = pd.read_csv(path/"inner.csv.gz")
    size = d.groupby("fold").person.nunique()
    checks = []
    for h,g in best.groupby("h"):
        v = raw if h==-1 else raw[raw.h==h]
        assert set(v.v)==set(size.index)-{h} and v.v.ne(v.h).all()
        avg = v.loc[v.index.repeat(v.v.map(size))].groupby(["pool","step"])[["val_nll","val_f1"]].mean()
        candidates = avg.reset_index()
        candidates = candidates[candidates.step*96>=len(d)]
        choice = candidates.loc[candidates.groupby("pool").val_nll.idxmin()]
        selected = choice[choice.pool!="restricted"].sort_values(
            ["val_f1","val_nll","pool"],ascending=[False,True,True]).pool.iloc[0]
        assert g[g.chosen].pool.tolist()==[selected]
        for r in g.itertuples():
            q = choice[choice.pool==r.pool].iloc[0]
            assert q.step==r.step
            np.testing.assert_allclose([q.val_nll,q.val_f1],[r.val_nll,r.val_f1],rtol=0,atol=1e-10)
            last = avg.loc[r.pool].iloc[-1]
            checks.append((h,r.pool,r.step,r.val_nll,last.val_nll,last.val_nll-r.val_nll,r.chosen))
    pd.DataFrame(checks,columns="h pool step val_nll final_nll rise chosen".split()).to_csv(
        path/"stopping.csv",index=False)


def run(ds):
    path = OUT/ds
    old = HERE.parent/"results"/ds
    d,x = build(ds,verify=True)
    masks = pools(d)
    best = pd.read_csv(path/"selection.csv")
    verify_choices(d,path,best)
    fits = pd.read_csv(path/"fit.csv").set_index(["h","seed","pool"])
    seeds = SEEDS[:3] if ds=="PAMAP2" else SEEDS
    previous = pd.read_csv(old/"scores.csv.gz").query("run=='chosen' and role=='new'").copy()
    assert set(previous.seed)==set(seeds) and previous.person.nunique()==d.person.nunique()
    previous["run"] = "archive"
    previous["h"] = previous.person.map(d.groupby("person").fold.first())
    rows,errors = [],[]
    with np.load(path/"logits.npz") as preds:
        for h,g in best.groupby("h"):
            test = d[d.score & (d.fold==h)].reset_index()
            common = d.restricted & (d.fold!=h)
            anchor = int(g[g.pool=="indexed"].step.iloc[0])
            for record in g.itertuples():
                pool,step = record.pool,record.step
                if h==-1 and pool=="restricted":
                    continue
                used = (d.fold!=h) & masks[pool]
                assert not set(d.loc[used,"person"]).intersection(test.person)
                people = sorted(d.loc[used,"person"].unique())
                for s in seeds if h!=-1 else SEEDS[:1]:
                    net,info = load(path/pool/("full.pt" if h==-1 else f"fold{h}_{s}.pt"))
                    assert (info["ds"],info["pool"],info["step"],info["seed"])==(ds,pool,step,s)
                    assert info["n"]==used.sum() and info["people"]==people
                    assert info["held"]==([] if h==-1 else [h])
                    if h==-1:
                        assert torch.isfinite(predict(net,x[used][:96])).all()
                        continue
                    z = preds[f"{h}_{s}_{pool}_{step}"]
                    raw = predict(net,x[test["index"]]).numpy()
                    errors.append(np.abs(raw-z).max())
                    np.testing.assert_allclose(raw,z,atol=1e-4,rtol=1e-5)
                    np.testing.assert_array_equal(raw.argmax(1),z.argmax(1))
                    train_z = predict(net,x[common]).numpy()
                    fit_f1,fit_nll = train.by_person(train_z,d.y[common].to_numpy(),d.person[common].to_numpy())
                    assert fits.at[(h,s,pool),"windows"]==used.sum()
                    if np.array_equal(used,common):
                        np.testing.assert_allclose(fit_f1,fits.at[(h,s,pool),"train_f1"],atol=1e-5)
                    for run,a in [(pool,z),("equal_"+pool,preds[f"{h}_{s}_{pool}_{anchor}"])]:
                        for p,group in test.groupby("person"):
                            y = group.y.to_numpy()
                            zz = a[group.index]
                            f1,nll = train.by_person(zz,y,group.person.to_numpy())
                            rows.append((run,p,s,h,f1,nll,100*(zz.argmax(1)==y).mean()))
                    fits.loc[(h,s,pool),["common_f1","common_nll"]] = [fit_f1,fit_nll]
    scores = pd.DataFrame(rows,columns="run person seed h f1 nll acc".split())
    selected = best[best.chosen].set_index("h").pool
    rule = scores[scores.run.eq(scores.h.map(selected))].assign(run="rule")
    scores = pd.concat([scores,rule,previous[scores.columns]],ignore_index=True)
    assert not scores.duplicated(["run","person","seed"]).any()
    assert scores.groupby("run").size().eq(d.person.nunique()*len(seeds)).all()
    assert np.isfinite(scores[["f1","nll","acc"]]).all().all()
    scores.to_csv(path/"scores.csv.gz",index=False)
    fits.to_csv(path/"training_check.csv")
    person = scores.groupby(["person","h","run"])[["f1","nll","acc"]].mean().reset_index()
    person.to_csv(path/"people.csv",index=False)
    summary = person.groupby("run")[["f1","nll","acc"]].mean()
    summary.to_csv(path/"summary.csv")
    print(ds,"weight checks",len(errors),"max score error",max(errors),"all-person choice",selected[-1])
    print(summary.round(4).to_string(),flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    for name in sys.argv[1:] or SETS:
        run(name)
