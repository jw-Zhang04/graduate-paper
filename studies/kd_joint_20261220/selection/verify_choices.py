"""Independent fold/seed coverage, rankings and budget check before any outer assessment."""
from itertools import combinations
from collections import Counter

import numpy as np
import pandas as pd

from cohorts import OUT, FOLDS, DS, SEEDS, steps, teacher_dir, verify_ledger
from menu import MENUS, INNER


def verify(ds):
    p = OUT/ds
    study = pd.read_csv(p/"train.csv.gz")
    test = pd.read_csv(p/"evaluation.csv.gz")
    verify_ledger(study, teacher_dir(ds))
    assert not set(SEEDS).intersection({9101,9102,9103,9201,9202,9203})
    selected = pd.read_csv(p/"choices.csv")
    t = pd.read_csv(p/"inner.csv.gz")
    used = pd.read_csv(p/"inner_cost.csv", dtype={"held": str})
    assert len(selected) == 4*len(MENUS) and not selected.duplicated(["h","policy"]).any()
    assert len(t) == test.person.nunique()*3*len(INNER)*len(SEEDS)
    assert not used.duplicated(["held","seed","arm"]).any()
    assert len(used)==6*len(SEEDS)*len(INNER)
    for a,b in combinations(FOLDS,2):
        cost = used[used.held == f"{a}{b}"]
        assert cost.steps.eq(max(steps(ds,a),steps(ds,b))).all()
        assert Counter(cost.arm) == dict.fromkeys(INNER,len(SEEDS)) and set(cost.seed)==set(SEEDS)
    times = []
    for h in FOLDS:
        # Independently average seeds first and then people. No external score file is read.
        tr = set(study.loc[study.fold!=h, "person"])
        tt = set(test.loc[test.fold==h, "person"])
        rows = t[t.h==h]
        assert set(rows.person)==tr and not set(rows.person)&tt
        for v in set(FOLDS)-{h}:
            part = rows[rows.v==v]
            assert set(part.person)==set(test[test.fold==v].person)
            assert part.groupby(["person","arm"]).size().eq(len(SEEDS)).all()
            assert part.step.eq(steps(ds,h)).all()
        by_person = rows.groupby(["person","arm"])[["F1","NLL"]].mean()
        assert by_person.shape[0] == len(tr)*len(INNER)
        mu = by_person.groupby("arm").mean()
        for name, menu in MENUS.items():
            choice = selected[(selected.h==h)&(selected.policy==name)].iloc[0]
            rank = sorted(menu, key=lambda a: (-mu.F1[a], mu.NLL[a], menu.index(a)))
            assert (choice.arm, choice.second)==tuple(rank[:2])
            np.testing.assert_allclose([choice.F1,choice.NLL,choice.lead],
                                       [mu.F1[rank[0]],mu.NLL[rank[0]],mu.F1[rank[0]]-mu.F1[rank[1]]],
                                       atol=1e-10, rtol=0)
        winners = selected[selected.h==h].set_index("policy").arm
        if winners.teacher not in ("E1","E2"):
            assert winners.teacher==winners.without_E
    for name,menu in MENUS.items():
        subset = used[used.arm.isin(menu)]
        times.append((ds,name,len(subset),int(subset.steps.sum()),subset.seconds.sum()))
    assert times[0][2:4]==times[1][2:4]==times[3][2:4]
    print(ds, "verified",len(t),"validation rows",len(used),"fits",flush=True)
    return selected.assign(ds=ds),times


if __name__ == "__main__":
    picked,cost = zip(*(verify(ds) for ds in DS))
    chosen = pd.concat(picked,ignore_index=True)
    chosen.to_csv(OUT/"selections.csv",index=False)
    pd.DataFrame(sum(cost,[]),columns="ds policy fits steps worker_seconds".split()).to_csv(
        OUT/"inner_budget.csv",index=False)
    print(chosen.pivot(index=["ds","h"],columns="policy",values="arm").to_string())
