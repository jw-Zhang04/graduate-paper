"""Descriptive accounting of the width interaction on identical held-out windows."""
import sys
import pandas as pd
import numpy as np
from effects import OUT,NAMES,wisdm,ce,scoring_index


def credit(y,a,b,k):
    # Per-class F1 times its denominator equals 2 TP. Use the exact symmetric product difference.
    truth,old,new = [np.eye(k)[t] for t in (y,a,b)]
    m,n = (truth+old).sum(0),(truth+new).sum(0)
    fa = 2*(truth*old).sum(0)/m
    fb = 2*(truth*new).sum(0)/n
    value = (2*truth-.5*(fa+fb))*(new-old)/(.5*(m+n))
    np.testing.assert_allclose(value.sum(0),fb-fa,atol=1e-12)
    return 100*value.mean(1)


def ledger(ds):
    dest = OUT if ds=="MOT" else wisdm.DEST
    d = scoring_index(ds,dest)
    rows = []
    labels = ["both_wrong","only_wide_correct","only_base_correct","both_correct"]
    for h,g in d.groupby("fold"):
        for seed in ce.SEEDS:
            with np.load(dest/f"fold{h}_{seed}"/"predictions.npz") as saved:
                a,b,c,e = [saved[f"common_{w}_{arm}50"] for w in ("base","wide") for arm in "HE"]
            for (v,p),group in g.groupby(["view","person"]):
                if v=="excluded":
                    continue
                i = g.index.get_indexer(group.index)
                y = group.y.to_numpy()
                n,k = len(y),len(NAMES[ds])
                old = credit(y,a[i],b[i],k)
                new = credit(y,c[i],e[i],k)
                state = (a[i]==y)*2+(c[i]==y)
                for code,name in enumerate(labels):
                    t = state==code
                    u = i[t]
                    base = b[u]==y[t]
                    wide = e[u]==y[t]
                    rows.append([v,h,p,seed,name,t.sum(),n,
                                 int(base.sum()) if code<2 else 0,int(wide.sum()) if code%2==0 else 0,
                                 int((~base).sum()) if code>=2 else 0,int((~wide).sum()) if code%2 else 0,
                                 old[t].sum(),new[t].sum(),(new-old)[t].sum()])
    cols = "view fold person seed H_state n all_windows base_fix wide_fix base_harm wide_harm base_f1 wide_f1 change"
    t = pd.DataFrame(rows,columns=cols.split())
    t.to_csv(dest/"width_windows.csv.gz",index=False)
    keys = ["view","fold","person","seed"]
    s = pd.read_csv(dest/"scores.csv.gz").query("view!='train' and stop=='common' and arm in ['H50','E50']")
    f = s.pivot(index=keys,columns=["width","arm"],values="F1")
    for w in ("base","wide"):
        np.testing.assert_allclose(t.groupby(keys)[w+"_f1"].sum(),f[w,"E50"]-f[w,"H50"],atol=1e-10)
    t["share"] = 100*t.n/t.all_windows
    stats = {c:"sum" for c in ["n","base_fix","wide_fix","base_harm","wide_harm"]}
    stats.update({c:"mean" for c in ["share","base_f1","wide_f1","change"]})
    out = t.groupby(["view","H_state"]).agg(stats)
    out.to_csv(dest/"width_accounting.csv")
    print(out.round(4).to_string())


if __name__=="__main__":
    ledger(sys.argv[1])
