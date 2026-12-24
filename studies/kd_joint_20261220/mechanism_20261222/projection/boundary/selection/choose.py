"""Select per outer fold using only its three training folds. Never read outer scores."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
KEY = ["ds","h","arm"]


def choose(ds):
    table = pd.read_csv(HERE / f"{ds}_validation.csv.gz")
    people = pd.read_csv(ROOT / ("independent_20261222/results/train.csv" if ds == "AICOS"
                                else f"selection/results/{ds}/train.csv.gz")).groupby("person").fold.first()
    assert (table.ds == ds).all() and table.F1.between(0,100).all()
    assert set(table.arm) == {"P2","C","RotP","LS10"} and set(table.steps) == {300,450,600,1200}
    assert set(table.seed) == {24101,24102}
    assert not table.duplicated(KEY+["person","seed","steps"]).any()
    assert (table.person.map(people) == table.v).all()
    assert (np.sort(table[["a","b","v","h"]],axis=1) == np.arange(4)).all()
    for h in range(4):
        subset = table[table.h==h]
        assert set(subset.person) == set(people.index[people!=h])
        assert len(subset) == (people!=h).sum()*4*2*4
    scores = table.pivot_table(index=KEY+["steps"],columns="seed",values="F1")
    scores["inner"] = scores.mean(axis=1)
    scores = scores.reset_index()
    chosen = []
    for names, rows in scores.groupby(KEY):
        opts = rows.set_index("steps").sort_index()
        n = opts.inner.idxmax()
        chosen.append((*names, n, opts.inner.max(), opts.inner.nlargest(2).diff().abs().iloc[-1],
                       opts[24101].idxmax(), opts[24102].idxmax()))
    out = pd.DataFrame(chosen,columns=KEY+["steps","inner","lead","seed1","seed2"])
    return out, scores


if __name__ == "__main__":
    for ds in sys.argv[1:] or ["KU","MOT","WISDM","AICOS"]:
        chosen, scores = choose(ds)
        scores.to_csv(HERE/f"{ds}_options.csv", index=False)
        chosen.to_csv(HERE/f"{ds}_chosen.csv",index=False)
        print(chosen.pivot(index="h",columns="arm",values="steps"))
        print(ds,"equal choices",sum(chosen.seed1==chosen.seed2),"/16")
