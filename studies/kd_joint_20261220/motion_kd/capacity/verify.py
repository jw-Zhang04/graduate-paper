"""Independent held-out accounting from saved predictions and checks of the two teacher ledgers."""
import numpy as np
import pandas as pd
import torch

from effects import OUT,wisdm,scoring_index,ce
from score_width import FIRST


def verify(ds,dest,source):
    d = scoring_index(ds,dest)
    k = d.y.nunique()
    assert d.groupby("person").fold.nunique().eq(1).all()
    assert set(d.y)==set(range(k)) and d.index.equals(pd.RangeIndex(len(d)))
    with np.load(source/"targets.npz") as z:
        for h in range(4):
            train = d[d.fold!=h]
            idx = (np.arange(len(train)),train.y.to_numpy())
            e,s,m = [z[a+str(h)] for a in "EHD"]
            np.testing.assert_array_equal(e[idx],s[idx])
            means = pd.DataFrame(e).groupby([train.person.to_numpy(),train.y.to_numpy()]).mean().groupby(level=1).mean()
            expected = means.to_numpy()[train.y]
            np.testing.assert_allclose(m,expected,atol=1e-7,rtol=0)
            other = expected*((1-e[idx])/(1-expected[idx]))[:,None]
            other[idx] = e[idx]
            np.testing.assert_allclose(s,other,atol=6e-7,rtol=0)
    ledger = pd.read_csv(source/"teachers.csv",dtype=str,keep_default_na=False)
    for row in ledger.itertuples():
        excluded = [int(i) for i in row.excluded.split("-") if i]
        held = int(row.scored_fold)
        assert held not in excluded
        people = d.loc[~d.fold.isin(excluded+[held]),"person"]
        assert set(people)==set(map(int,row.fit_people.split())) and len(people)==int(row.fit_windows)
    data = pd.concat([pd.read_csv(dest/(t+".csv.gz")) for t in ("scores","routed","recipe")])
    held = data.query("view!='train'").set_index(["view","person","seed","stop","width","arm"])
    assert held.index.is_unique
    checks,seen = 0,0
    steps = pd.read_csv(dest/"steps.csv",index_col="fold")
    for h,g in d.groupby("fold"):
        for seed in ce.SEEDS:
            path = dest/f"fold{h}_{seed}"
            arrays = {}
            for key in ("predictions","routed","recipe"):
                with np.load(path/(key+".npz")) as z:
                    assert set(arrays).isdisjoint(z.files)
                    arrays.update({name:z[name] for name in z.files})
            assert len(arrays)==60 and len(list(path.glob("*.pt")))==60
            preds = np.stack(list(arrays.values()))
            assert preds.shape==(60,len(g)) and preds.max()<k
            names = [name.split("_") for name in arrays]
            if ds=="MOT":
                for arm,old in (("SH50","6_same_H"),("SE50","6_same_E"),("SE25","J2_25_same")):
                    a = torch.load(path/f"base_{arm}_{steps.at[h,'common']}.pt",weights_only=True)
                    b = torch.load(FIRST.parent/"factors"/"results"/path.name/(old+".pt"),weights_only=True)
                    assert all(torch.equal(v,b["state"][name]) for name,v in a["state"].items())
                    checks += 1
            for (v,u),part in g.groupby(["view","person"]):
                if v=="excluded":
                    continue
                p = preds[:,g.index.get_indexer(part.index)]
                y = part.y.to_numpy()
                tp = np.stack([((p==a)&(y==a)).sum(1) for a in range(k)])
                den = np.stack([(p==a).sum(1)+(y==a).sum() for a in range(k)])
                wanted = [(v,u,seed,*name) for name in names]
                prev = held.loc[wanted]
                assert prev.n.eq(len(y)).all()
                np.testing.assert_allclose(prev.F1,200*(tp/den).mean(0),atol=1e-10,rtol=0)
                np.testing.assert_allclose(prev.acc,100*(p==y).mean(1),atol=1e-10,rtol=0)
                seen += len(prev)
    assert seen==len(held)
    raw = data.query("view!='train' and stop=='common' and arm in ['H50','E50']")
    pair = raw.groupby(["view","width","person","arm"])[["F1","KL","NLL"]].mean()
    delta = pair.xs("E50",level="arm")-pair.xs("H50",level="arm")
    delta["closer_and_worse"] = (delta.KL<0)&(delta.F1<0)
    delta["closer_and_better"] = (delta.KL<0)&(delta.F1>0)
    delta.to_csv(dest/"people.csv")
    print(ds,"test F1 and accuracy rows",seen,"old synchronized checkpoints matched",checks)
    print(delta.query("width=='base'").groupby("view")[["closer_and_worse","closer_and_better"]].sum())



if __name__=="__main__":
    for ds,dest,source in (("MOT",OUT,FIRST),("WISDM",wisdm.DEST,wisdm.DEST)):
        verify(ds,dest,source)
