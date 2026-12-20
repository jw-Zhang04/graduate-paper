"""Exploratory E-H decision check. Construct difficulty without using E, H, teacher or labels."""
import numpy as np
import pandas as pd

from audit import models,REAL,ROOT,OUT,SEEDS
from measure import image_predictions


def hard_students(ds,d):
    if ds=="REALDISP":
        with np.load(REAL/"tree/predictions.npz") as f:
            np.testing.assert_array_equal(f["seeds"],SEEDS)
            return f["logits"][:,list(f["methods"]).index("CE"),list(f["endpoints"]).index("30")]
    with np.load(ROOT/"phase1/results"/ds/"predictions.npz") as f:
        np.testing.assert_array_equal(f["seeds"],SEEDS)
        z = f["logits"][:,:,list(f["arms"]).index("CE"),list(f["endpoints"]).index("30")]
    ix = np.arange(len(d))
    return z[d.fold.to_numpy(),:,ix,:].transpose(1,0,2)


def split(ds,tag,unit,y,ce,z,ref):
    # Rank by the gap between the top two CE predictions, averaging all OTHER seeds.
    top2 = np.sort(ce.astype(float),axis=-1)[...,-2:]
    gap = top2[...,1]-top2[...,0]
    ranks = np.argsort(np.argsort(gap.sum(0)-gap,axis=1,kind="stable"),axis=1)
    low = ranks<len(y)//2
    false = np.eye(z.shape[-1],dtype=bool)[y]
    others = np.where(false,-np.inf,z)
    margin = (z*false).sum(-1)-others.max(-1)
    correct = z.argmax(-1)==y
    np.testing.assert_array_equal(correct,margin>0)
    rival = np.where(false,-np.inf,ref)
    ties = rival==rival.max(1,keepdims=True)
    winner = others==others.max(-1,keepdims=True)
    hit = ((winner/winner.sum(-1,keepdims=True))*(ties/ties.sum(-1,keepdims=True))).sum(-1)
    delta = lambda a:a[:,1]-a[:,0]
    for band,mask in (("near",low),("far",~low)):
        scores = correct.astype(float)
        h,e = correct[:,0],correct[:,1]
        fixed = (~h&e&mask).sum()
        lost = (h&~e&mask).sum()
        n = mask.sum()
        np.testing.assert_allclose(delta(scores)[mask].sum(),fixed-lost)
        yield dict(dataset=ds,teacher=tag,unit=unit,band=band,n=n,
                   H_accuracy=h[mask].mean()*100,accuracy_pp=(fixed-lost)*100/n,
                   margin_delta=delta(margin)[mask].mean(),rival_pp=delta(hit)[mask].mean()*100,
                   fixed=fixed,lost=lost)


def main():
    rows = []
    for ds in ["USC","MOT","REALDISP"]:
        for tag,d,z,q,_,_ in models(ds):
            ce = hard_students(ds,d)
            for person,g in d.groupby("person"):
                i = g.index
                rows.extend(split(ds,tag,person,g.y.to_numpy(),ce[:,i],z[:,1:,i,:],q[i]))
    for ds,_,z,ref,y,_,_ in image_predictions():
        rows.extend(split(ds,"network",0,y,z[:,0],z[:,2:],ref))
    detail = pd.DataFrame(rows)
    table = detail.groupby(["dataset","teacher","band"]).agg(
        {**dict.fromkeys(["H_accuracy","accuracy_pp","rival_pp","margin_delta"],"mean"),
         **dict.fromkeys(["n","fixed","lost"],"sum")})
    OUT.mkdir(exist_ok=True)
    detail.to_csv(OUT/"margin_units.csv",index=False)
    table.to_csv(OUT/"margin.csv")
    print(table.round(4).to_string())


if __name__=="__main__":
    main()
