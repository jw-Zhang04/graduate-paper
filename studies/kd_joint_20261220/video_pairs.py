"""Use the same E-D comparison for the RLVS decision counts and the headline table."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/"experiments/video_kd_pilot/training_audit_20261212"))
from collect import metrics, predictions
from decisions import pair_score
from partitions import GRID, SEEDS
from regroup import OUT, SCHEMES, read_corrected


def main():
    d,_ = read_corrected()
    exact = predictions(OUT,"primary")
    shared = predictions(OUT,"shared0")
    rows = []
    for (s,f,seed,order,arm),(idx,base) in shared.items():
        assert arm=="shared0" and seed==order
        ix,full = exact[s,f,seed,order,"kd"]
        np.testing.assert_array_equal(ix,idx)
        y = d.label.to_numpy()[idx]
        a,b = base[GRID.index(30)],full[GRID.index(30)]
        pos,neg = np.flatnonzero(y==1),np.flatnonzero(y==0)
        gain = pair_score(b,pos,neg)-pair_score(a,pos,neg)
        old,new = (a>0)==y,(b>0)==y
        kept = old==new
        both = kept[pos,None]&kept[None,neg]
        fixed,lost = (~old&new).sum(),(old&~new).sum()
        delta = {k:float(v[1]-v[0]) for k,v in metrics(y,np.stack([a,b])).items()
                 if k in ("f1","auc","acc","nll")}
        np.testing.assert_allclose([gain.mean(),(fixed-lost)/len(y)],[delta["auc"],delta["acc"]],atol=1e-12)
        rows.append(dict(scheme=s,fold=f,seed=seed,n=len(y),fixed=fixed,lost=lost,unchanged=kept.sum(),
                         auc_unchanged=gain[both].sum()/gain.size,auc_changed=gain[~both].sum()/gain.size,**delta))
    t = pd.DataFrame(rows)
    assert len(t)==len(SCHEMES)*4*len(SEEDS) and t.groupby(["scheme","seed"]).n.sum().eq(len(d)).all()
    saved = pd.read_csv(OUT/"shared_effects.csv")
    ref = saved.query("cohort=='all' and period=='30' and contrast=='kd-shared0'").set_index("metric").estimate
    np.testing.assert_allclose(t[ref.index].mean(),ref,rtol=0,atol=1e-10)
    t.to_csv(HERE/"video_pairs.csv",index=False)
    print(t[["n","fixed","lost","unchanged"]].sum())
    print(t[["f1","auc","auc_unchanged","auc_changed","nll"]].mean())


if __name__=="__main__":
    main()
