"""Post-training check. At which recording does the Q versus P effect disappear?"""
import numpy as np
import pandas as pd
from mechanisms import OUT, PREV, KEY, metadata
from train import by_person


def score(x,z,d):
    y,u = d.y.to_numpy(),d.person.to_numpy()
    h = x.argmax(1)==y
    j = z.argmax(1)==y
    f1,nll = np.subtract(by_person(z,y,u),by_person(x,y,u))
    return dict(n=len(y),F1=f1,NLL=nll,accuracy=100*(j.mean()-h.mean()),
                fixed=(j&~h).sum(),lost=(h&~j).sum())


def pairs(ds,tag):
    d = metadata(ds)
    dev,test = d[~d["eval"]],d[d["eval"]].reset_index(drop=True)
    assert len(test) and d.groupby(["person","y","trial"])["eval"].nunique().eq(1).all()
    with (np.load(PREV/ds/tag/"predictions.npz") as prev,
          np.load(OUT/ds/tag/"predictions.npz") as now):
        np.testing.assert_array_equal(prev["seeds"],now["seeds"])
        for h in sorted(dev.fold.unique()):
            tr = dev[dev.fold!=h].reset_index(drop=True)
            for seed in now["seeds"]:
                a = f"fit_{h}_{seed}"
                b = f"z_{h}_{seed}"
                pt,qt = prev[a][2],now[a][0]
                pe,qe = prev[b][2],now[b][0]
                for u,g in test.groupby("person"):
                    info = dict(dataset=ds,teacher=tag,seed=seed,h=h,person=u)
                    role = "unseen" if g.fold.iat[0]==h else "seen"
                    yield dict(**info,role=role,**score(pe[g.index],qe[g.index],g))
                    if role=="seen":
                        r = tr[tr.person==u]
                        yield dict(**info,role="train",**score(pt[r.index],qt[r.index],r))


if __name__=="__main__":
    a = pd.DataFrame(row for ds in ("USC","MOT") for tag in ("tree","deep") for row in pairs(ds,tag))
    index = KEY+["person","seed"]
    test = pd.read_csv(OUT/"paired.csv.gz",dtype={"endpoint":str})
    test = test[(test.contrast=="Q-P")&(test.endpoint=="30")&test.dataset.isin(["USC","MOT"])]
    cols = ["F1","NLL","accuracy","fixed","lost"]
    np.testing.assert_allclose(a.query("role=='unseen'").set_index(index)[cols].sort_index(),
        test.set_index(index)[cols].sort_index(),atol=1e-10,rtol=0)
    per = a.groupby(index+["role"])[["F1","NLL","accuracy"]].mean().reset_index()
    a.to_csv(OUT/"recordings.csv.gz",index=False)
    per.to_csv(OUT/"recording_means.csv",index=False)
    print(per.pivot_table(index=KEY,columns="role",values="F1").round(5))
    user = per.groupby(["dataset","person","role"]).F1.mean().unstack()
    print(user.agg(["mean","size"]),(user>0).sum())
