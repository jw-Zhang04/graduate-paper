"""Post-hoc localization of the decision shift. Never a test-time decision rule."""
import numpy as np
import pandas as pd
from intervene import ce, pools, FIRST, OUT
from inputs import MOT

LABELS = [a for a,_ in MOT]


def macro(cm):
    return (200*np.diag(cm)/(cm.sum(0)+cm.sum(1))).mean()


def replay(d):
    rows = []
    stops = pd.read_csv(FIRST/"stops.csv",index_col="fold")
    reference = np.load(FIRST/"targets.npz")["reference"].argmax(1)
    with np.load(FIRST/"logits.npz") as archive, np.load(OUT/"other_recordings.npz") as other:
        for h,g in d[d.score].groupby("fold"):
            for u,r in g.groupby("person"):
                y = r.y.to_numpy()
                ix = np.arange(len(y))
                for s in ce.SEEDS:
                    for endpoint in ("common","selected"):
                        z = {}
                        for a in "HE":
                            t = stops.at[h,"CE" if endpoint=="common" else a]
                            z[a] = archive[f"{h}_{s}_{a}_{t}"][g.person==u].astype(float)
                        v = z["E"]-z["H"]
                        # Leave out the scored window when estimating its action's common shift.
                        m = np.empty_like(v)
                        for c in range(6):
                            j = y==c
                            assert j.sum()>1
                            m[j] = (v[j].sum(0)-v[j])/(j.sum()-1)
                        replayed = {"H":z["H"],"E":z["E"],"shared":z["H"]+m,"residual":z["E"]-m}
                        if u in (7,24) and endpoint=="common":
                            delta = np.stack([other[f"{u}_{c}_{s}_E"]-other[f"{u}_{c}_{s}_H"]
                                              for c in range(6)])
                            replayed["other_trial"] = z["H"]+delta[y]
                        rival = z["E"].argmax(1)
                        lost = (z["H"].argmax(1)==y)&(rival!=y)
                        teacher = reference[r.index]
                        for which,x in replayed.items():
                            pred = x.argmax(1)
                            cm = np.bincount(6*y+pred,minlength=36).reshape(6,6)
                            dz = x-z["H"]
                            rows.append(dict(endpoint=endpoint,person=u,seed=s,mode=which,F1=macro(cm),
                                lost=lost.sum(),repeated=((pred!=y)&lost).sum(),
                                ref_correct=((teacher==y)&lost).sum(),ref_matches_E=((teacher==rival)&lost).sum(),
                                same_error=((pred==rival)&lost).sum(),
                                margin_sum=(dz[ix,y]-dz[ix,rival])[lost].sum()))
    results = pd.DataFrame(rows)
    scores = pd.read_csv(OUT/"scores.csv").rename(columns={"arm":"mode"})
    ids = ["endpoint","person","seed","mode"]
    orig = scores[scores["mode"].isin(["E","H"])].set_index(ids).sort_index()
    np.testing.assert_allclose(results.set_index(ids).loc[orig.index,"F1"],orig.F1,atol=1e-10)
    results.to_csv(OUT/"decision.csv",index=False)
    print(results.query("person in [7,24]").groupby(["endpoint","person","mode"]).agg(
        F1=("F1","mean"),lost=("lost","sum"),repeated=("repeated","sum"),
        same_error=("same_error","sum")).round(3))


def input_effect():
    # Change just one hypothesized input feature per comparison, leave other rows untouched.
    f = pd.read_csv(OUT/"probe.csv")
    rows = []
    for (u,s,a),g in f.groupby(["person","seed","arm"]):
        def counts(condition):
            return g[g.condition==condition].set_index("action").loc[LABELS,LABELS].to_numpy()
        raw,probe = counts("original"),counts("probe")
        for which,idx in [("direction",[5]),("amplitude",[0,1,2,3])]:
            new = raw.copy()
            new[idx] = probe[idx]
            rows.append(dict(person=u,seed=s,arm=a,feature=which,F1=macro(raw),probe=macro(new)))
    tab = pd.DataFrame(rows)
    tab.to_csv(OUT/"input_effect.csv",index=False)
    print(tab.query("person in [7,24]").groupby(["person","feature","arm"])[["F1","probe"]].mean().round(3))


def training_mass(d):
    rows = []
    with np.load(FIRST/"targets.npz") as file:
        for h in range(4):
            tr = d[d.fold!=h]
            w = 1/tr.groupby(["person","y"]).y.transform("size").to_numpy()
            tv = np.abs(file[f"E{h}"].astype(float)-file[f"H{h}"]).sum(1)/2
            for c,label in enumerate(LABELS):
                j = tr.y.to_numpy()==c
                rows.append(dict(fold=h,action=label,mean_tv=np.average(tv[j],weights=w[j]),
                                 share=(w*tv)[j].sum()/(w*tv).sum()))
    pd.DataFrame(rows).to_csv(OUT/"training_mass.csv",index=False)


if __name__=="__main__":
    data = pd.read_csv(pools.OUT/"MOT/index.csv.gz")
    replay(data)
    input_effect()
    training_mass(data)
