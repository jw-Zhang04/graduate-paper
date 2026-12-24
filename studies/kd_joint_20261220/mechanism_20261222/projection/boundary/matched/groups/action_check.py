"""Native vs common-action scoring using saved logits for three historical protocols."""
from contextlib import ExitStack
from pathlib import Path
import sys
import numpy as np
import pandas as pd

# Load selection/choose before the older teacher-choice module with the same name.
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"selection"))
from outer_fit import original,frozen,extra_scores
from readouts import HERE, M, DATA, P, LABELS, SEEDS, INDEX, RATE, evaluation, metrics, describe, save

SELECTION = M.parent/"selection"
MODES = ("fixed","selected","new")


def replay(ds):
    records,details = [],[]
    names = LABELS[ds].split()
    choices = frozen(ds)
    with ExitStack() as stack:
        def load(path):
            return stack.enter_context(np.load(path))
        fixed = load(P/f"{ds}.npz")
        new = load(M/f"{ds}.npz")
        history = load(M.parent/f"{ds}.npz")
        path = SELECTION/f"{ds}_extra.npz"
        extra = load(path) if path.exists() else {}
        new_ref = load(M/"offline.npz")[ds+"_direct"]
        old_ref = load(M/"old_offline.npz")[ds+"_direct"]
        for mode in MODES:
            frame = evaluation(ds,mode=="new")
            ref = new_ref if mode=="new" else old_ref
            for h,t in frame.groupby("fold"):
                for seed in SEEDS:
                    for arm in ["LS10","P2"]:
                        key = f"fold{h}_{seed}_{arm}"
                        n = choices.loc[h,arm]
                        if mode=="new":
                            z = new[key]
                        elif mode=="fixed" or n==original(ds,h):
                            z = fixed[key]
                        elif n==1200 and original(ds,h)==600:
                            z = history["p200_"+key]
                        else:
                            z = extra_scores(ds,h,n,key,history,extra)
                        assert len(z)==len(t)
                        for p,ix in t.groupby("person").indices.items():
                            meta = dict(ds=ds,mode=mode,h=h,seed=seed,person=p,arm=arm)
                            row,actions = metrics(t.y.values[ix],z[ix].astype(float),
                                                  ref[t.index.values[ix]],names)
                            records.append(dict(**meta,**row))
                            for action,vals in actions.items():
                                details.append(dict(**meta,action=action,**dict(zip(RATE,vals))))
    print(ds,len(records),flush=True)
    return pd.DataFrame(records),pd.DataFrame(details)


def summarize(t,fields):
    diff = t[t.arm=="P2"].set_index(INDEX)[fields]-t[t.arm=="LS10"].set_index(INDEX)[fields]
    avg = describe(diff.reset_index(),fields)
    for arm in ["LS10","P2"]:
        avg[arm] = t[t.arm==arm].groupby("ds")[fields].mean().mean().values
    return avg


if __name__=="__main__":
    people,detail = (pd.concat(g,ignore_index=True) for g in zip(*(replay(ds) for ds in DATA)))
    assert len(people)==112*6*2*3 and len(detail)==(112*5+64*2)*6*2*3
    save(detail,"action_people")
    save(people,"utility_people")
    summary = pd.concat([summarize(t,RATE).assign(mode=mode,action=action)
                         for (mode,action),t in detail.groupby(["mode","action"])])
    report = pd.concat([summarize(t,["F1","acc","NLL","follow","AURC","excess"]).assign(mode=mode)
                        for mode,t in people.groupby("mode")])
    expected = report[report.metric=="F1"].set_index("mode").delta
    np.testing.assert_allclose(expected[list(MODES)],[-.23322,.14450,-.14271],atol=1e-5)
    report.to_csv(HERE/"utility.csv",index=False)
    summary.to_csv(HERE/"actions.csv",index=False)
    by_ds = detail.groupby(["mode","ds","action","arm"])[RATE].mean().unstack()
    (by_ds.xs("P2",level=1,axis=1)-by_ds.xs("LS10",level=1,axis=1)).to_csv(HERE/"action_deltas.csv")
    print(report.round(5).to_string(index=False))
    print(summary.pivot(index="action",columns=["metric","mode"],values="delta").round(4).to_string())
