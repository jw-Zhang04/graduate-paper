"""Published window accuracy plus person-balanced diagnostics for the matched students."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
sys.path.insert(0,str(HERE.parents[1] / "review_9b2d8d0"))
from measure import measure


def main():
    with np.load(OUT/"predictions.npz") as a:
        z,ref = a["logits"].astype(float),a["teacher_logits"].astype(float)
        y,u = a["labels"],a["person"]
        seeds,methods = a["seeds"],a["methods"]
        np.testing.assert_array_equal(methods,["CE","D","H","E"])
        np.testing.assert_array_equal(seeds,[42,43,44])
        np.testing.assert_array_equal(np.unique(u),[2,4,9,10,12,13,18,20,24])
        assert a["temperature"]==1 and z.shape==(3,4,2947,6)
    levels,changes = [],[]
    for person in np.unique(u):
        idx = u==person
        assert np.unique(y[idx]).size==6
        data = np.concatenate([ref[None,idx],z[:,:,idx].reshape(-1,idx.sum(),6)])
        tags = [(42,"teacher")]+[(s,m) for s in seeds for m in methods]
        scores = measure(data,ref[idx],y[idx],1)
        for i,(seed,m) in enumerate(tags):
            f1 = f1_score(y[idx],data[i].argmax(1),average="macro")*100
            np.testing.assert_allclose(scores["F1"][i],f1,atol=1e-10,rtol=0)
            levels.append(dict(person=person,seed=seed,method=m,n=idx.sum(),
                               **{key:v[i] for key,v in scores.items()}))
        for i,(seed,m) in enumerate(tags):
            if m in ("teacher","E"):
                continue
            j = tags.index((seed,"E"))
            old,new = (data[i].argmax(1)==y[idx]),(data[j].argmax(1)==y[idx])
            fixed,lost = (~old&new).sum(),(old&~new).sum()
            delta = {key:v[j]-v[i] for key,v in scores.items()}
            np.testing.assert_allclose(delta["accuracy"],100*(fixed-lost)/idx.sum(),atol=1e-10)
            changes.append(dict(person=person,seed=seed,contrast="E-"+m,n=idx.sum(),
                                fixed=fixed,lost=lost,**delta))
    levels,changes = pd.DataFrame(levels),pd.DataFrame(changes)
    by_seed = levels.groupby(["method","seed"])[["F1","NLL","accuracy","matched_conditional_cos","rival_hit"]].mean()
    by_seed["window_accuracy"] = 100*(1-levels.groupby(["method","seed"]).errors.sum()/len(y))
    np.testing.assert_allclose(by_seed.loc["E"].window_accuracy.to_numpy(),
                               100*(z[:,-1].argmax(-1)==y).mean(1),atol=1e-10)
    assert len(levels)==9*13 and len(changes)==9*9
    levels.to_csv(OUT/"levels.csv",index=False)
    changes.to_csv(OUT/"pairs.csv",index=False)
    by_seed.to_csv(OUT/"scores.csv")
    print(by_seed.round(5).to_string())
    print(by_seed.groupby(level=0).mean().round(5).to_string())
    eh = changes[changes.contrast=="E-H"]
    print(eh.groupby("seed")[["fixed","lost"]].sum())
    print(eh.groupby("person")[["F1","matched_conditional_cos","rival_hit"]].mean().round(5))


if __name__=="__main__":
    main()
