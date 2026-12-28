"""Recompute metrics from window probabilities, with one subject per scoring unit."""
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RAW = HERE/"inner"/"supplement"
FOLDS = pd.read_csv(HERE.parent/"mechanism_20261222/projection/boundary/matched/folds.csv")
CELL = ["ds","steps","width","arm","quarter"]
PAIR = ["ds","steps","width","quarter","a","b","seed","person"]


def score(file):
    ds,ab,s = file.stem.split("_")
    a,b = map(int,ab)
    seed = int(s)
    fold = FOLDS.query("ds==@ds").set_index("person").fold
    data,losses,mats = [],[],{}
    with np.load(file,allow_pickle=False) as f:
        train = f["train_person"]
        val = f["val_person"]
        assert set(train)==set(fold[fold.isin([a,b])].index)
        assert set(val)==set(fold[~fold.isin([a,b])].index)
        np.testing.assert_array_equal(fold.loc[val],f["val_fold"])
        people = np.r_[train,val]
        y = np.r_[f["train_y"],f["val_y"]]
        groups = [(u,np.flatnonzero(people==u)) for u in sorted(fold.index)]
        mats["people"] = np.array([u for u,_ in groups])
        mats["folds"] = fold.loc[mats["people"]].values
        for name in f.files:
            if not name.endswith("_loss"):
                continue
            n,w,arm,_ = name.split("_")
            n = int(n)
            loss = f[name]
            assert len(loss)==n and np.isfinite(loss).all()
            for j,block in enumerate(np.split(loss,4),1):
                key = (ds,n,float(w),arm,j,a,b,seed)
                losses.append((*key,block.mean()))
                tag = name[:-4]+f"p{j}"
                p = f[tag]
                assert p.shape==(len(y),6) and p.min()>0 and np.max(abs(p.sum(1)-1))<1e-10
                z = p.argmax(1)
                nll = -np.log(p[np.arange(len(y)),y])
                br = ((p-np.eye(6)[y])**2).sum(1)
                cm = []
                for person,i in groups:
                    m = np.bincount(6*y[i]+z[i],minlength=36).reshape(6,6)
                    cm.append(m)
                    assert m.sum(1).min()>0
                    f1 = (200*m.diagonal()/(m.sum(1)+m.sum(0))).mean()
                    split = "train" if fold.loc[person] in (a,b) else "val"
                    data.append((*key,person,split,f1,nll[i].mean(),br[i].mean()))
                mats[tag] = np.stack(cm)
    assert len(losses)==72
    np.savez_compressed(RAW/(file.stem+"_cm.npz"),**mats)
    return data,losses


def report():
    data,losses = [],[]
    for ds in ("KU","AICOS"):
        for a,b in combinations(range(4),2):
            for seed in (24101,24102):
                x,y = score(RAW/f"{ds}_{a}{b}_{seed}.npz")
                data.extend(x)
                losses.extend(y)
    keys = CELL+["a","b","seed"]
    df = pd.DataFrame(data,columns=keys+["person","split","F1","NLL","Brier"])
    loss = pd.DataFrame(losses,columns=keys+["loss"])
    assert not loss.duplicated(keys).any() and len(loss)==432*4
    assert not df.duplicated(keys+["person"]).any()
    assert df.groupby(CELL+["split","person"]).size().eq(6).all()
    df.to_csv(RAW/"people.csv.gz",index=False)
    means = df.groupby(CELL+["split"])[["F1","NLL","Brier"]].mean().unstack()
    means.columns = [f"{s}_{m}" for m,s in means.columns]
    means["quarter_loss"] = loss.groupby(CELL).loss.mean()
    means.to_csv(HERE/"supplement_curves.csv",float_format="%.6f")
    end = means.xs(4,level="quarter").copy()
    end["loss"] = loss.groupby(CELL[:-1]).loss.mean()
    end["last_F1"] = end.val_F1-means.xs(3,level="quarter").val_F1
    end.to_csv(HERE/"supplement_end.csv",float_format="%.6f")
    v = df.query("split=='val' and quarter==4").pivot(index=PAIR,columns="arm",values="F1")
    diff = (v.Mass-v.LS10).unstack("width")
    diff.columns = ["small","base","wide"]
    diff["interaction"] = diff.wide-diff.small
    g = ["ds","steps"]
    by = diff.groupby(g).mean()
    by = by.join(diff.groupby(g+["seed"]).interaction.mean().unstack())
    z = diff.reset_index()
    for i in range(4):
        kept = z[(z.a!=i)&(z.b!=i)].groupby(g+["person"]).interaction
        assert set(kept.size()) == {2,6} and kept.ngroups == z.groupby(g+["person"]).ngroups
        by[f"exclude_train_{i}"] = kept.mean().groupby(g).mean()
    by.to_csv(HERE/"supplement_interaction.csv",float_format="%.6f")
    print(end[["train_F1","val_F1","val_NLL","loss","last_F1"]].round(4).to_string())
    print(by.round(4).to_string())


if __name__=="__main__":
    report()
