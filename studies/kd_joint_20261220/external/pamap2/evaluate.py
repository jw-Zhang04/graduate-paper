"""Score held-out PAMAP2 participants using the shared conditional-probability metrics."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
OUT = HERE/"results"
sys.path.insert(0,str(HERE.parents[1]/"review_9b2d8d0"))
from measure import measure

import numpy as np
import pandas as pd


def learning():
    val = pd.read_csv(OUT/"inner.csv.gz")
    curves = val.groupby(["h","arm","epoch"])[["train_nll","val_nll","train_f1","val_f1"]].mean()
    selected = pd.read_csv(OUT/"selection.csv",index_col="h")
    selected.columns.name = "arm"
    pd.testing.assert_frame_equal(selected,curves.val_nll.unstack().idxmin(axis=1).unstack())
    late = curves.xs(30,level="epoch")-curves.xs(20,level="epoch")
    late["nll_reversal"] = (late.train_nll<0)&(late.val_nll>0)
    late["selected"] = selected.stack()
    late.to_csv(OUT/"late.csv")
    print("20 to 30 NLL reversals",late.groupby("arm").nll_reversal.sum().to_dict())
    print(late.groupby("arm").mean().round(4).to_string())
    return selected


def main():
    selected = learning()
    d = pd.read_csv(OUT/"index.csv")
    with np.load(OUT/"teachers.npz") as t, np.load(OUT/"predictions.npz") as p:
        ref,z = 2*np.log(t["reference"]),p["logits"].astype(float)
        methods,seeds,ends = p["methods"],p["seeds"],p["endpoints"]
        np.testing.assert_array_equal(d.y,p["labels"])
        np.testing.assert_array_equal(d.person,p["person"])
    np.testing.assert_array_equal(methods,["CE","D","H","E"])
    np.testing.assert_array_equal(ends,["selected","30"])
    assert z.shape==(3,4,2,len(d),d.y.nunique()) and ref.shape==z.shape[-2:]
    rows,diff = [],[]
    for person,g in d.groupby("person"):
        fold,y,ix = g.fold.iat[0],g.y.to_numpy(),g.index
        teacher = measure(ref[None,None,ix],ref[ix],y,2)
        rows.append(dict(person=person,seed=7201,endpoint="tree",method="tree",
                         **{key:v.item() for key,v in teacher.items()}))
        for k,epoch in enumerate(ends):
            a = z[:,:,k][:,:,ix,:]
            scores = measure(a,ref[ix],y,2)
            correct = a.argmax(-1)==y
            for j,m in enumerate(methods):
                if selected.loc[fold,m]==30:
                    np.testing.assert_array_equal(a[:,j],z[:,j,1][:,ix])
                for i,seed in enumerate(seeds):
                    meta = dict(person=person,seed=seed,endpoint=epoch)
                    rows.append(dict(**meta,method=m,**{key:v[i,j] for key,v in scores.items()}))
                    if m=="E":
                        continue
                    e,b = correct[i,-1],correct[i,j]
                    fixed,lost = (e&~b).sum(),(~e&b).sum()
                    delta = {key:v[i,-1]-v[i,j] for key,v in scores.items()}
                    np.testing.assert_allclose(delta["accuracy"],100*(fixed-lost)/len(y),atol=1e-10)
                    diff.append(dict(**meta,contrast="E-"+m,windows=len(g),fixed=fixed,lost=lost,**delta))
    levels,pairs = pd.DataFrame(rows),pd.DataFrame(diff)
    assert len(levels)==150 and len(pairs)==108
    levels.to_csv(OUT/"levels.csv",index=False)
    pairs.to_csv(OUT/"pairs.csv",index=False)
    fields = ["F1","supported_F1","accuracy","NLL","matched_conditional_cos","rival_hit","matched_conditional_sq"]
    summary = pairs.groupby(["endpoint","contrast"])[fields].mean()
    summary[["fixed","lost"]] = pairs.groupby(["endpoint","contrast"])[["fixed","lost"]].sum()
    summary.to_csv(OUT/"summary.csv")
    print(levels.groupby(["endpoint","method"])[fields].mean().round(5).to_string())
    print(summary.round(5).to_string())
    primary = pairs[(pairs.contrast=="E-H")&(pairs.endpoint=="30")]
    for unit in ("person","seed"):
        print(primary.groupby(unit)[fields].mean().round(5).to_string())


if __name__=="__main__":
    main()
