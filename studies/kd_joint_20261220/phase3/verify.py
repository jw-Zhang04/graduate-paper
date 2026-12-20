"""Independent recount from saved validation rows and outer logits. No training imports."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import log_softmax
from sklearn.metrics import f1_score

OUT = Path(__file__).resolve().parent/"results"


def check_stops(d):
    sizes = d.groupby("fold").person.nunique()

    def expand(path):
        v = pd.read_csv(path,dtype={"exclude":str})
        return v.loc[v.index.repeat(v.v.map(sizes))]

    folder = OUT/"deep"
    t = expand(folder/"teacher_inner.csv.gz")
    saved = pd.read_csv(folder/"teacher_stops.csv",dtype={"exclude":str},index_col="exclude")
    rows = []
    for key,g in t.groupby("exclude"):
        held = set(map(int,key.split("_")))
        assert set(g.v)==set(sizes.index)-held
        curve = g.groupby("epoch")[["train_nll","val_nll"]].mean()
        pick = curve.val_nll.idxmin()
        assert pick==saved.loc[key,"selected"]
        change = curve.loc[30]-curve.loc[20]
        rows.append(dict(exclude=key,size=len(held),selected=pick,**change.to_dict(),
                         diverged=change.train_nll<0 and change.val_nll>0))
    assert len(rows)==len(saved)==41
    pd.DataFrame(rows).to_csv(folder/"teacher_late.csv",index=False)
    for tag,count in [("tree",42),("deep",30)]:
        v = expand(OUT/tag/"inner.csv.gz")
        chosen = pd.read_csv(OUT/tag/"selection.csv")
        assert len(chosen)==count
        for row in chosen.itertuples():
            arms = v.arm.str.startswith("LS") if row.method=="LS" else v.arm.eq(row.method)
            g = v[arms & v.h.eq(row.h)]
            assert set(g.v)==set(sizes.index)-{row.h}
            loss = g.groupby(["epoch","arm"]).val_nll.mean()
            assert loss.idxmin()==(row.epoch,row.arm)


def main():
    d = pd.read_csv(OUT/"index.csv")
    check_stops(d)
    scores = pd.read_csv(OUT/"scores.csv.gz").set_index(["teacher","person","seed","method","endpoint"])
    assert scores.index.is_unique and len(scores)==2*17*6*7*2
    components = []
    with np.load(OUT/"tree"/"predictions.npz") as a, np.load(OUT/"deep"/"predictions.npz") as b:
        for k in a.files:
            if k.startswith("su_"):
                np.testing.assert_array_equal(a[k],b[k])
        for tag,archive in (("tree",a),("deep",b)):
            with np.load(OUT/tag/"teachers.npz") as teachers:
                ref = teachers["reference"]
            z = archive["logits"].astype(float)
            if tag=="deep":
                z = np.concatenate([z,a["logits"][:,-2:]],axis=1)
            for person,g in d.groupby("person"):
                y = g.y.to_numpy()
                hot = np.eye(33)[y]
                center = np.eye(len(y))-(hot@hot.T)/np.bincount(y)[y,None]
                q = (center@ref[g.index]).ravel()
                part = z[...,g.index,:].reshape(-1,len(y),33)
                p = (center@np.exp(log_softmax(part/2,axis=-1))).reshape(len(part),-1)
                cos = (p@q)/(np.linalg.norm(p,axis=1)*np.linalg.norm(q))
                nll = -log_softmax(part,axis=-1)[:,np.arange(len(y)),y].mean(1)
                f1 = [100*f1_score(y,pred,labels=np.arange(33),average="macro",zero_division=0)
                      for pred in part.argmax(-1)]
                idx = pd.MultiIndex.from_product([[tag],[person],a["seeds"],a["methods"],a["endpoints"]])
                np.testing.assert_allclose(scores.loc[idx,["f1","nll","cos"]],np.c_[f1,nll,cos],
                                           atol=1e-10,rtol=0)
                # Same centered predictions as cosine, before dividing by their norms.
                terms = pd.DataFrame(dict(student_sq=(p*p).sum(1)/len(y),
                                          teacher_sq=(q@q)/len(y),twice_dot=2*(p@q)/len(y)),index=idx)
                terms["mse"] = terms.student_sq+terms.teacher_sq-terms.twice_dot
                np.testing.assert_allclose(terms.mse,scores.loc[idx,"mse"],atol=1e-12,rtol=0)
                components.append(terms.xs("30",level=4).groupby(level=3).mean().assign(
                    teacher=tag,person=person))
    pd.concat(components).rename_axis("method").to_csv(OUT/"centered.csv")
    print("All 41 teacher and 72 student choices and",len(scores),"score rows agree.")


if __name__=="__main__":
    main()
