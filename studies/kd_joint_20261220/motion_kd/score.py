"""Recompute paired, person-weighted outcomes from saved predictions alone."""
import sys
import numpy as np
import pandas as pd
from run import HERE, BASE, OUT, ARMS, ce
from inputs import MOT

sys.path.insert(0,str(HERE.parent/"review_9b2d8d0"))
from measure import measure

PAIRS = ["E-CE","H-CE","D-CE","H-D","E-H"]
METRICS = ["F1","accuracy","NLL","matched_conditional_cos"]


def score():
    d = pd.read_csv(BASE/"index.csv.gz")
    stops = pd.read_csv(OUT/"stops.csv",index_col="fold")
    samples, flips, actions = [], [], []
    with np.load(OUT/"targets.npz") as targets, np.load(OUT/"logits.npz") as saved:
        ref = targets["reference"]
        for h,g in d[d.score].groupby("fold"):
            for end in ("common","selected"):
                steps = [stops.at[h,"CE" if end=="common" else a] for a in ARMS]
                z = np.array([[saved[f"{h}_{s}_{a}_{t}"] for a,t in zip(ARMS,steps)]
                              for s in ce.SEEDS],dtype=float)
                assert z.shape==(6,4,len(g),6)
                for person,rows in g.groupby("person"):
                    y = rows.y.to_numpy()
                    x = z[:,:,g.person==person]
                    stats = measure(x,2*np.log(ref[rows.index]),y,2)
                    correct = x.argmax(-1)==y
                    # Post-hoc localization of E vs H changes. Retain every person and seed.
                    ph,pe = (x[:,ARMS.index(a)].argmax(-1) for a in ("H","E"))
                    j,i = np.where((ph==y)!=(pe==y))
                    actions.append(pd.DataFrame(dict(endpoint=end,fold=h,person=person,seed=np.array(ce.SEEDS)[j],
                        trial=rows.trial.to_numpy()[i],start=rows.start.to_numpy()[i],
                        truth=y[i],H=ph[j,i],E=pe[j,i],fixed=pe[j,i]==y[i])))
                    for j,a in enumerate(ARMS):
                        samples.append(pd.DataFrame({m:stats[m][:,j] for m in METRICS}).assign(
                            endpoint=end,h=h,person=person,seed=ce.SEEDS,arm=a,step=steps[j],windows=len(y)))
                    for pair in PAIRS:
                        a,b = (ARMS.index(i) for i in pair.split("-"))
                        fixed = (correct[:,a]&~correct[:,b]).sum(1)
                        lost = (~correct[:,a]&correct[:,b]).sum(1)
                        np.testing.assert_allclose((fixed-lost)*100/len(y),
                            stats["accuracy"][:,a]-stats["accuracy"][:,b],atol=1e-10)
                        flips.append(pd.DataFrame(dict(endpoint=end,h=h,person=person,seed=ce.SEEDS,
                            pair=pair,windows=len(y),fixed=fixed,lost=lost)))
    scores = pd.concat(samples,ignore_index=True)
    assert len(scores)==2*24*6*4
    original = pd.read_csv(BASE/"scores.csv.gz").query("run=='dense'").set_index(["person","seed"])
    replay = scores.query("arm=='CE' and endpoint=='common'").set_index(["person","seed"])
    np.testing.assert_allclose(replay[["F1","NLL","accuracy"]],
        original.loc[replay.index,["f1","nll","acc"]],atol=1e-9,rtol=0)
    actions = pd.concat(actions,ignore_index=True)
    for col in ["truth","H","E"]:
        actions[col] = actions[col].map(lambda c:MOT[c][0])
    return scores,pd.concat(flips,ignore_index=True),actions


def compare(scores,flips):
    people = scores.groupby(["endpoint","h","person","arm"])[METRICS].mean().reset_index()
    levels = people.groupby(["endpoint","arm"])[METRICS].mean()
    changes = []
    draws = np.random.default_rng(20261220).integers(24,size=(20000,24))
    wide = scores.set_index(["endpoint","h","person","seed","arm"])[METRICS].unstack("arm")
    for pair in PAIRS:
        a,b = pair.split("-")
        delta = wide.xs(a,level=1,axis=1)-wide.xs(b,level=1,axis=1)
        for end,frame in delta.groupby(level="endpoint"):
            p = frame.groupby(level="person").mean()
            assert len(p)==24
            low,high = np.quantile(p.F1.to_numpy()[draws].mean(1),[.025,.975])
            f = flips[(flips.pair==pair)&(flips.endpoint==end)]
            assert f.windows.sum()==1381*6
            changes.append(dict(endpoint=end,pair=pair,**p.mean().to_dict(),low=low,high=high,
                people_up=(p.F1>0).sum(),folds_up=(frame.F1.groupby(level="h").mean()>0).sum(),
                seeds_up=(frame.F1.groupby(level="seed").mean()>0).sum(),
                cos_up=(p.matched_conditional_cos>0).sum(),fixed=f.fixed.sum(),lost=f.lost.sum(),
                net=f.fixed.sum()-f.lost.sum(),windows=f.windows.sum()))
    return people,levels.reset_index(),pd.DataFrame(changes)


def gaps(scores):
    fits = pd.read_csv(OUT/"fit.csv")
    curve = pd.read_csv(OUT/"curves.csv")
    last = curve[curve.step==900][["h","arm","nll"]].rename(columns={"nll":"final_val_nll"})
    x = scores.groupby(["endpoint","arm","h","seed","step"],as_index=False)[["F1","NLL"]].mean()
    x = x.merge(fits,validate="many_to_one").merge(curve,validate="many_to_one").merge(last,validate="many_to_one")
    assert len(x)==2*4*4*6
    x["gap"] = x.train_f1-x.F1
    x["change_to_cap"] = x.final_val_nll-x.nll
    return x.rename(columns={"f1":"val_f1","nll":"val_nll","F1":"test_f1","NLL":"test_nll"})


if __name__=="__main__":
    scores,flips,actions = score()
    people,levels,changes = compare(scores,flips)
    for row in changes[changes.pair=="E-H"].itertuples():
        events = actions[actions.endpoint==row.endpoint]
        assert events.fixed.sum()==row.fixed and (~events.fixed).sum()==row.lost
    diagnostics = gaps(scores)
    for name,t in dict(scores=scores,people=people,corrections=flips,levels=levels,
                       comparisons=changes,overfit=diagnostics,action_changes=actions).items():
        t.to_csv(OUT/(name+".csv"),index=False)
    print(levels.round(5).to_string(index=False))
    print(changes.round(5).to_string(index=False))
    print(diagnostics.groupby(["endpoint","arm"])[["gap","train_nll","test_nll","change_to_cap"]].mean().round(4))
