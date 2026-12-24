"""Paired native scores, five shared actions, directional stairs and error accounting."""
from pathlib import Path
import sys
import pandas as pd
import numpy as np
from scipy.special import log_softmax

HERE = Path(__file__).resolve().parent
G = HERE.parent
sys.path.insert(0,str(G))
from readouts import M, P, DATA, SEEDS, LABELS, evaluation, describe, INDEX, ACTIONS, f1

ALL = ["LS10","P2","Neutral","Residual","Signal","Fold","Restore","Shrink"]
FIELDS = ["F1","acc","NLL","fix","harm","move"]
COLUMNS = [*FIELDS,*ACTIONS]


def records(ds,mode):
    old,bridge = mode=="old",mode=="bridge"
    frame = evaluation(ds,not old)
    names = LABELS[ds].split()
    k = len(names)
    d = ("" if mode=="new" else mode+"_")+ds
    check = pd.read_csv(HERE/f"{d}_training.csv").set_index(["h","seed"])
    assert check.err.max()<1e-7 and check.index.is_unique
    actions = {a:([names.index("up"),names.index("down")] if a=="stairs" and a not in names
                  else [names.index(a)]) for a in ACTIONS if a in names or a=="stairs"}
    mapping = np.array([[int(i in actions[u]) for u in ACTIONS[:5]] for i in range(k)])
    assert (mapping.sum(1)==1).all()
    with np.load((P if old else M)/f"{ds}.npz") as base, np.load(G/f"{ds}.npz") as group, \
         np.load(HERE/f"{d}.npz") as bank:
        for h,t in frame.groupby("fold"):
            for seed in SEEDS:
                if bridge and (h,seed) not in check.index:
                    continue
                stem = f"fold{h}_{seed}_"
                z = {a:(bank if bridge else base)[stem+a] for a in ("LS10","P2","Fold")}
                for a in ("Neutral","Residual","Restore","Shrink","Match"):
                    z[a] = bank[stem+a]
                z["Signal"] = (bank[stem+"Signal"] if old or bridge else
                               group[stem+"SignalFull" if stem+"SignalFull" in group else stem+"Signal"])
                p_big = check.loc[(h,seed),"matched_P"]
                z["P_equal"] = z["Match" if p_big else "P2"]
                z["N_equal"] = z["Neutral" if p_big else "Match"]
                del z["Match"]
                for arm,logits in z.items():
                    assert logits.shape==(len(t),k) and np.isfinite(logits).all()
                    lp = log_softmax(logits.astype(float),axis=1)
                    for person,ix in t.groupby("person").indices.items():
                        y = t.y.values[ix]
                        pred = logits[ix].argmax(1)
                        start = z["LS10"][ix].argmax(1)
                        row = dict(ds=ds,h=h,person=person,seed=seed,arm=arm,
                                   F1=f1(y,pred,k).mean(),acc=100*(pred==y).mean(),
                                   NLL=-lp[ix,y].mean(),fix=100*((start!=y)&(pred==y)).mean(),
                                   harm=100*((start==y)&(pred!=y)).mean(),move=100*(start!=pred).mean())
                        cm = np.bincount(y*k+pred,minlength=k*k).reshape(k,k)
                        common = mapping.T@cm@mapping
                        rates = 100*common/common.sum(1,keepdims=True)
                        for a,entries in zip(ACTIONS[:5],rates):
                            row.update({a+"_to_"+j:p for j,p in zip(ACTIONS[:5],entries) if a!=j})
                        for a,j in actions.items():
                            tp = cm[np.ix_(j,j)].sum()
                            count,hit = cm[j].sum(), cm[:,j].sum()
                            assert count>0
                            row[a] = 200*tp/(count+hit)
                            row[a+"_tp"],row[a+"_fp"],row[a+"_d"] = tp,hit-tp,count+hit
                        assert abs(np.mean([row[a] for a in names])-row["F1"])<1e-10
                        yield row


def contrast(t):
    v = {a:x.set_index(INDEX).drop(columns="arm").sort_index() for a,x in t.groupby("arm")}
    p,n,r,s,f,b = [v[a] for a in ALL[1:7]]
    contrasts = {a+"-LS":v[a]-v["LS10"] for a in ALL[1:]}
    contrasts.update({"Signal-P2":s-p,"Neutral-P2":n-p,"Neutral-Signal":n-s,
                      "Neutral-P2_equal":v["N_equal"]-v["P_equal"],
                      "Residual-Shrink":r-v["Shrink"],"Residual-P2":r-p,
                      "Signal-Residual":s-r,"Fold-Residual":f-r,"Restore-Signal":b-s,
                      "Restore-Fold":b-f,"mean":((r-p)+(s-n))/2,
                      "pattern":((n-p)+(s-r))/2,"interaction":(s-n)-(r-p),
                      "full_mean":((f-r)+(b-s))/2})
    np.testing.assert_allclose(contrasts["mean"]+contrasts["pattern"],s-p,atol=1e-10)
    for a,diff in contrasts.items():
        np.testing.assert_allclose(diff.acc,diff.fix-diff.harm,atol=1e-10)
        yield a,diff[COLUMNS+[col for col in diff if "_to_" in col]].reset_index()


def decompose(t):
    # Exact midpoint identity for F1 = 200 TP / (truth + TP + FP).
    v = {a:x.set_index(INDEX).drop(columns="arm").sort_index() for a,x in t.groupby("arm")}
    for a,b in [("Signal","P2"),("Neutral","P2"),("Signal","LS10"),("Neutral","LS10"),
                ("Residual","P2"),("Signal","Neutral"),("Signal","Residual")]:
        x,y = v[a],v[b]
        for u in ACTIONS:
            d = (x[u+"_d"]+y[u+"_d"])/2
            f = (x[u]+y[u])/2
            hit = (200-f)*(x[u+"_tp"]-y[u+"_tp"])/d
            fp = -f*(x[u+"_fp"]-y[u+"_fp"])/d
            np.testing.assert_allclose(hit+fp,x[u]-y[u],atol=1e-10)
            yield pd.DataFrame(dict(hit=hit,false_alarm=fp,delta=x[u]-y[u])).groupby("ds").mean().dropna().reset_index().assign(pair=a+"-"+b,action=u)


def main(mode):
    t = pd.DataFrame(row for ds in DATA for row in records(ds,mode))
    if mode=="bridge":
        # Four folds have the same budget in both schedules.
        new = pd.read_csv(HERE/"new_people.csv.gz")
        keep = ~new.set_index(["ds","h"]).index.isin(t.set_index(["ds","h"]).index)
        assert new[keep][["ds","h"]].drop_duplicates().shape[0]==4
        t = pd.concat([t,new[keep]],ignore_index=True)
    assert len(t)==112*6*10 and not t.duplicated(INDEX+["arm"]).any()
    t.to_csv(HERE/f"{mode}_people.csv.gz",index=False,
             compression={"method":"gzip","mtime":0})
    summary,by_ds = [],[]
    for label,df in contrast(t):
        stats = pd.concat([describe(df,COLUMNS[:-2]),describe(df.dropna(),COLUMNS[-2:])])
        summary.append(stats.assign(pair=label))
        by_ds.append(df.drop(columns=INDEX[1:]).groupby("ds").mean().reset_index().assign(pair=label))
    results = pd.concat(summary)
    results.to_csv(HERE/f"{mode}_contrasts.csv",index=False,float_format="%.10g")
    pd.concat(by_ds).to_csv(HERE/f"{mode}_datasets.csv",index=False,float_format="%.10g")
    pd.concat(decompose(t)).to_csv(HERE/f"{mode}_errors.csv",index=False,float_format="%.10g")
    print(mode,results[results.metric=="F1"].round(3).to_string(index=False))


def budget():
    # Only the two schedules on the same split can share the fold bootstrap.
    def read(mode):
        return dict(contrast(pd.read_csv(HERE/f"{mode}_people.csv.gz")))
    a,b = read("new"),read("bridge")
    rows = []
    for key in a:
        d = (a[key].set_index(INDEX)-b[key].set_index(INDEX)).reset_index()
        assert len(d)==672 and not d.F1.isna().any()
        rows.append(describe(d,COLUMNS[:-2]).assign(pair=key))
    pd.concat(rows).to_csv(HERE/"budget.csv",index=False,float_format="%.10g")


if __name__=="__main__":
    for mode in sys.argv[1:] or ("new","old","bridge"):
        assert mode in ("new","old","bridge")
        main(mode)
        if mode=="bridge":
            budget()
