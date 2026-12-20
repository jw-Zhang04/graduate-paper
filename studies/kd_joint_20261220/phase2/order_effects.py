"""Compare both orders, using the same people and recordings in all four arms."""
import argparse

from reverse import OUT, FIRST, HERE, GRID, SEEDS
from mechanism import METRICS, metrics, read_models

import numpy as np
import pandas as pd

ARMS = ("D","H","E","Rb")
PAIRS = (("E","D"), ("H","D"), ("E","H"), ("Rb","D"), ("E","Rb"), ("H","Rb"))
END = ("30","per_arm")


def collect(ds,tag):
    old, new, path = FIRST/"results"/ds, HERE/"results"/ds, OUT/ds/tag
    d = pd.read_csv(old/"index.csv")
    test = d[d["eval"]].reset_index(drop=True)
    z,q = read_models(tag,old,new,test)
    val = pd.read_csv(path/"inner.csv.gz")
    curve = val.groupby(["h","epoch"])[["train_f1","val_f1","train_nll","val_nll"]].mean()
    pick = curve.val_nll.unstack().idxmin(axis=1)
    delta = curve.xs(30,level="epoch")-curve.xs(20,level="epoch")
    delta.assign(selected=pick,diverged=(delta.train_nll<0)&(delta.val_nll>0)).to_csv(path/"late.csv")
    with np.load(path/"predictions.npz") as f:
        np.testing.assert_array_equal(f["seeds"],SEEDS)
        np.testing.assert_array_equal(f["epochs"],pick)
        np.testing.assert_array_equal(f["endpoints"],END[::-1])
        rb = f["logits"][:,::-1]
    same = pick.to_numpy()[test.fold] == GRID[-1]
    np.testing.assert_array_equal(rb[:,0,same],rb[:,1,same])
    assert np.array_equal(z[:,:,0],z[:,:,1])
    z = np.concatenate((z[:,:,1:],rb[:,None]),axis=1)
    keys = pd.MultiIndex.from_product([SEEDS,ARMS,END],names=["seed","arm","endpoint"])
    parts = []
    for person,g in test.groupby("person"):
        ix = g.index
        m = metrics(z[...,ix,:].astype(float),q[ix],g.y.to_numpy())
        t = pd.DataFrame({k:v.ravel() for k,v in zip(METRICS,m)},index=keys)
        parts.append(t.reset_index().assign(person=person,h=g.fold.iat[0]))
    scores = pd.concat(parts,ignore_index=True)
    saved = pd.read_csv(new/"scores.csv.gz")
    ix = ["person","h","seed","arm","endpoint"]
    previous = saved[(saved.teacher==tag)&(saved.endpoint!="common")].set_index(ix)
    current = scores[scores.arm!="Rb"].set_index(ix)
    pd.testing.assert_frame_equal(current[METRICS].sort_index(),previous[METRICS].sort_index(),
                                  atol=1e-10,rtol=1e-10)
    assert np.isfinite(scores[METRICS]).all().all()
    scores.to_csv(path/"scores.csv.gz",index=False)
    return scores,z.argmax(-1),test.y.to_numpy()


def effects(ds,tag,scores,pred,y):
    n = scores.person.nunique()
    w = np.random.default_rng(20261220).multinomial(n,np.ones(n)/n,20000)/n
    for idx,ep in enumerate(END):
        by = scores[scores.endpoint==ep].set_index(["arm","person","seed"])[METRICS].sort_index()
        diff = {a+"-"+b:by.loc[a]-by.loc[b] for a,b in PAIRS}
        flips = {}
        for a,b in PAIRS:
            new,old = (pred[:,ARMS.index(c),idx] for c in (a,b))
            fixed = ((old!=y)&(new==y)).sum()
            lost = ((old==y)&(new!=y)).sum()
            assert fixed-lost == (new==y).sum()-(old==y).sum()
            flips[a+"-"+b] = dict(fixed=fixed,lost=lost,unchanged=(new==old).sum(),total=new.size)
        for step1,step2 in (("H-D","E-H"),("Rb-D","E-Rb")):
            np.testing.assert_allclose(diff[step1]+diff[step2],diff["E-D"],atol=1e-12)
        diff["interaction"] = diff["E-H"]-diff["Rb-D"]
        np.testing.assert_allclose(diff["interaction"],diff["E-Rb"]-diff["H-D"],atol=1e-12)
        # Equal weight to each restoration order. H-Rb is a descriptive follow-up.
        diff["truth_avg"] = (diff["H-D"]+diff["E-Rb"])/2
        diff["other_avg"] = (diff["Rb-D"]+diff["E-H"])/2
        np.testing.assert_allclose(diff["truth_avg"]-diff["other_avg"],diff["H-Rb"],atol=1e-12)
        people = pd.concat(diff,names=["contrast"]).groupby(["contrast","person"]).mean()
        people.to_csv(OUT/ds/tag/f"people_{ep}.csv")
        for contrast,delta in diff.items():
            per = people.loc[contrast]
            seeds = delta.f1.groupby(level="seed").mean()
            assert len(per)==n and len(delta)==n*len(SEEDS)
            lo,hi = np.quantile(w@per[["f1","cos"]].to_numpy(),[.025,.975],axis=0)
            yield dict(ds=ds,teacher=tag,endpoint=ep,contrast=contrast,**per.mean().to_dict(),
                       f1_low=lo[0],f1_high=hi[0],cos_low=lo[1],cos_high=hi[1],
                       n=n,up=(per.f1>1e-9).sum(),down=(per.f1< -1e-9).sum(),
                       closer=(per.cos>0).sum(),seeds_up=(seeds>1e-9).sum(),
                       **{f"s{s}":v for s,v in seeds.items()},**flips.get(contrast,{}))


def main(ds):
    rows = []
    for tag in ("tree","deep"):
        scores,pred,y = collect(ds,tag)
        scores.groupby(["endpoint","arm"])[METRICS].mean().to_csv(OUT/ds/tag/"levels.csv")
        rows.extend(effects(ds,tag,scores,pred,y))
    table = pd.DataFrame(rows)
    table.to_csv(OUT/ds/"effects.csv",index=False)
    print(ds,table[["teacher","endpoint","contrast","f1","f1_low","f1_high","cos","up","down",
                    "seeds_up","fixed","lost"]].round(4).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset",choices=["USC","MOT"])
    main(parser.parse_args().dataset)
