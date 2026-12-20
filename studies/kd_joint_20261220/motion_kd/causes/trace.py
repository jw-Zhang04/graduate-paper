"""Additive attribution of macro F1 and teacher alignment, per person and seed."""
import numpy as np
import pandas as pd
from scipy.special import softmax
from intervene import FIRST, OUT, ce, pools
from inputs import MOT


def residuals(prob,y):
    # Remove the true class, renormalize, then center within person and true activity.
    x = prob.copy()
    x[np.arange(len(y)),y] = 0
    x /= x.sum(1,keepdims=True)
    for c in range(6):
        x[y==c] -= x[y==c].mean(0)
    return x


def lengths(a,b):
    return np.linalg.norm(a)*np.linalg.norm(b)


def trace():
    d = pd.read_csv(pools.OUT/"MOT/index.csv.gz")
    steps = pd.read_csv(FIRST/"stops.csv",index_col="fold")
    ref = np.load(FIRST/"targets.npz")["reference"]
    rows,totals = [],[]
    with np.load(FIRST/"logits.npz") as old, np.load(OUT/"logits.npz") as new:
        for h,g in d[d.score].groupby("fold"):
            for u,r in g.groupby("person"):
                y = r.y.to_numpy()
                q = ref[r.index]
                b = residuals(q,y)
                for s in ce.SEEDS:
                    for endpoint,arms in [("common","HSME"),("selected","HE")]:
                        for arm in arms:
                            step = steps.loc[h,"CE" if endpoint=="common" else arm]
                            key = f"{h}_{s}_{arm}"
                            z = new[key] if arm in "SM" else old[key+f"_{step}"]
                            z = z[g.person==u].astype(float)
                            pred = z.argmax(1)
                            a = residuals(softmax(z/2,axis=1),y)
                            denom = lengths(a,b)
                            keep = y!=4
                            without = (a[keep]*b[keep]).sum()/lengths(a[keep],b[keep])
                            base = dict(endpoint=endpoint,person=u,fold=h,seed=s,arm=arm)
                            pieces = []
                            for c,(action,_) in enumerate(MOT):
                                j = y==c
                                tp = (pred[j]==c).sum()
                                fp = (pred[~j]==c).sum()
                                f1 = 200*tp/(tp+fp+j.sum())
                                margin = z[j,c]-np.delete(z[j],c,axis=1).max(1)
                                pieces.append(dict(**base,action=action,n=j.sum(),tp=tp,fp=fp,
                                    teacher_tp=(q[j].argmax(1)==c).sum(),other_mass=1-q[j,c].mean(),
                                    ref_energy=(b[j]**2).sum()/(b**2).sum(),margin=margin.mean(),
                                    class_f1=f1,f1_part=f1/6,cos_part=(a[j]*b[j]).sum()/denom))
                            rows.extend(pieces)
                            totals.append(dict(**base,F1=sum(p["f1_part"] for p in pieces),
                                cos=sum(p["cos_part"] for p in pieces),without_standing=without))
    scores = pd.DataFrame(totals)
    detail = pd.DataFrame(rows)
    keys = ["endpoint","person","seed","arm"]
    original = pd.read_csv(FIRST/"scores.csv").query("arm in ['H','E']").set_index(keys).sort_index()
    check = scores[scores.arm.isin(["E","H"])].set_index(keys).sort_index()
    assert check.index.equals(original.index)
    np.testing.assert_allclose(check[["F1","cos"]],original[["F1","matched_conditional_cos"]],atol=1e-10,rtol=0)
    detail.to_csv(OUT/"actions.csv.gz",index=False)
    scores.to_csv(OUT/"scores.csv",index=False)
    parts = detail.groupby(["endpoint","person","action","arm"]).mean(numeric_only=True)
    diff = parts.xs("E",level="arm")-parts.xs("H",level="arm")
    summary = parts.xs("H",level="arm")[["n","teacher_tp","other_mass","ref_energy"]].copy()
    for col in ["tp","fp","margin","class_f1","f1_part","cos_part"]:
        summary[col+"_delta"] = diff[col]
    summary.to_csv(OUT/"decomposition.csv")
    # Two possible insertion orders. Cross-difference measures path dependence.
    z = scores[scores.endpoint=="common"].pivot(index=["person","seed"],columns="arm",values="F1")
    z["S_first"],z["S_last"] = z.S-z.H,z.E-z.M
    z["M_first"],z["M_last"] = z.M-z.H,z.E-z.S
    z["interaction"] = z.S_last-z.S_first
    z.to_csv(OUT/"factorial.csv")
    print(z.groupby("person").mean().loc[[7,24]].round(3))
    print(z.mean().round(4))
    print(summary.loc[("common",[7,24],slice(None)),:].round(4).to_string())


if __name__=="__main__":
    trace()
