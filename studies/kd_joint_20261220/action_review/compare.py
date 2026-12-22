"""Cross-dataset descriptors. Remap true AND predicted labels before counting."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

from all_actions import HERE, DEST, OUT, NAMES, ce
sys.path.insert(0,str(HERE.parent/"review_7d3a564"))
from by_dataset import ACTIONS, confusion

FAMILIES = ["walk","run","stairs","sit","stand"]
GROUP = {"jog":"run","down":"stairs","up":"stairs"}


def original(ds):
    d = pd.read_csv(OUT/ds/"evaluation.csv.gz")
    rank = pd.read_csv(OUT/ds/"choices.csv").set_index(["h","policy"]).arm
    arms = ["CE","baseline","teacher","PG2","E2","G2","U2"]
    for seed in ce.SEEDS:
        pred = {a:np.full(len(d),-1) for a in arms}
        for h,ix in d.groupby("fold").groups.items():
            with np.load(OUT/ds/f"fold{h}_{seed}/scores.npz") as z:
                for a in arms:
                    pred[a][ix] = z[rank.get((h,a),a)].argmax(1)
        for a,p in pred.items():
            assert p.min()>=0
            yield d,seed,a,p


def measure(ds,source,d,seed,arm,p,names):
    k = len(names)
    for u,idx in d.groupby("person").groups.items():
        y = d.y.to_numpy()[idx]
        mat = confusion(y,p[idx],k)
        assert mat.sum()==len(idx)
        count = mat.sum(1)
        for i in np.flatnonzero(count):
            rates = 100*mat[i]/count[i]
            assert abs(rates.sum()-100)<1e-7
            f = 200*mat[i,i]/(count[i]+mat[:,i].sum())
            yield (source,ds,arm,u,seed,names[i],count[i],f,rates[i]), [
                (source,ds,arm,u,seed,names[i],names[m],rates[m]) for m in range(k) if m!=i]


def main():
    rows,flows = [],[]
    def collect(*args):
        for row,edges in measure(*args):
            rows.append(row)
            flows.extend(edges)
    for ds in ACTIONS:
        labels = ACTIONS[ds].split()
        to_family = np.array([FAMILIES.index(GROUP.get(a,a)) for a in labels])
        for d,seed,arm,p in original(ds):
            collect(ds,"original",d,seed,arm,p,labels)
            mapped = d.assign(y=to_family[d.y])
            collect(ds,"common",mapped,seed,arm,to_family[p],FAMILIES)
    for ds in NAMES:
        raw = pd.read_csv(DEST/f"{ds}_predictions.csv.gz")
        for seed in ce.SEEDS:
            for arm in ["ce","mid"]:
                collect(ds,"full",raw,seed,arm.upper(),raw[f"{arm}_{seed}"].to_numpy(),NAMES[ds])
    keys = ["source","ds","arm","person","seed","activity"]
    t = pd.DataFrame(rows,columns=keys+["n","F1","recall"])
    e = pd.DataFrame(flows,columns=keys+["pred","error"])
    assert not t.duplicated(keys).any()
    # Validate every original per-person F1 against the archived results.
    keep = t[t.source=="original"]
    ix = ["ds","arm","person","seed"]
    saved = pd.read_csv(OUT/"per_person.csv.gz").drop(columns="arm").rename(columns={"name":"arm"})
    v = keep.groupby(ix).F1.mean()
    np.testing.assert_allclose(v,saved.set_index(ix).loc[v.index,"F1"],atol=1e-9,rtol=0)
    g = ["source","ds","arm","activity"]
    u = t.groupby(g+["person"])[["n","F1","recall"]].mean().reset_index()
    q = u.groupby(g).agg(people=("person","size"),windows=("n","sum"),recall=("recall","mean"),
                         median=("recall","median"),F1_present=("F1","mean"))
    q["seed_min"] = t.groupby(g+["seed"]).recall.mean().groupby(g).min()
    q["seed_max"] = t.groupby(g+["seed"]).recall.mean().groupby(g).max()
    per = e.groupby(g+["person","pred"],as_index=False).error.mean()
    highest = per.groupby(g+["person"]).error.transform("max")
    per["leading"] = (per.error>0) & np.isclose(per.error,highest,atol=1e-10,rtol=0)
    rates = per.groupby(g+["pred"],as_index=False).agg(error=("error","mean"),median_error=("error","median"),
        leading_people=("leading","sum"),affected=("error",lambda x:(x>0).sum()))
    np.testing.assert_allclose(q.recall,100-rates.groupby(g).error.sum(),atol=1e-10)
    worst = rates.sort_values("error",ascending=False).drop_duplicates(g).set_index(g)
    q = q.join(worst)
    q.to_csv(DEST/"recognition.csv")
    rates.to_csv(DEST/"mistakes.csv",index=False)
    u.to_csv(DEST/"people.csv.gz",index=False)
    edge = ["ds","activity","pred"]
    paired_rates = per[per.source=="common"].pivot(index=edge+["person"],columns="arm",values="error")
    changes = []
    for first,second in [("E2","PG2"),("U2","G2")]:
        delta = paired_rates[first]-paired_rates[second]
        assert delta.notna().all()
        stats = delta.groupby(level=edge).agg(["mean","median","size"])
        stats["more"] = (delta>1e-10).groupby(level=edge).sum()
        stats["less"] = (delta< -1e-10).groupby(level=edge).sum()
        changes.append(stats.assign(pair=first+"-"+second))
    pd.concat(changes).to_csv(DEST/"common_changes.csv")
    # Compare streams at the same person and activity, without assuming a common clock.
    sensors = u.query("source=='full' and arm=='CE' and ds in ['WISDM','Wrist']")
    paired = sensors.pivot(index=["person","activity"],columns="ds",values="recall").dropna()
    paired["gap"] = paired.Wrist-paired.WISDM
    paired["up"] = paired.gap>1e-10
    paired.groupby("activity").agg(people=("up","size"),phone=("WISDM","mean"),
        watch=("Wrist","mean"),delta=("gap","mean"),watch_better=("up","sum")).to_csv(DEST/"sensors.csv")
    # Calculate equal-dataset averages AFTER each participant and seed aggregation.
    common = q.loc["common"].groupby(["arm","activity"])[["recall","F1_present"]].mean()
    common.to_csv(DEST/"common.csv")
    pooled = rates[rates.source=="common"].groupby(["arm","activity","pred"]).error.mean()
    pooled.to_csv(DEST/"common_mistakes.csv")
    print(common.recall.unstack("arm").round(2))
    print(q.loc["common"].xs("CE",level="arm")[["recall","F1_present","pred","error"]].round(2))
    print(q.loc["full"].recall.groupby(["ds","arm"]).mean().unstack().round(2))


if __name__=="__main__":
    main()
