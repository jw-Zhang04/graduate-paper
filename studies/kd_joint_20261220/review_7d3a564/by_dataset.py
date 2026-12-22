"""Action F1, conditional errors and decision credits within each dataset, never pooled."""
import numpy as np
import pandas as pd
from scipy.special import log_softmax

from audit_mechanism import DEST, OUT, FOLDS, ce, teacher_dir, credit

ACTIONS = {"KU": "down up walk run stand sit", "MOT":"down up walk jog stand sit",
           "WISDM":"walk jog stairs sit stand"}
PAIRS = ["E2-PG2","U2-G2","teacher-baseline"]


def confusion(y, p, k):
    return np.bincount(k*y+p,minlength=k*k).reshape(k,k)


def describe(y, za, zb, ref, valid):
    k = za.shape[1]
    pa,pb = za.argmax(1),zb.argmax(1)
    a,b = confusion(y,pa,k),confusion(y,pb,k)
    n = a.sum(1)
    assert (n>0).all()
    def f1(c):
        return 200*c.diagonal()/(n+c.sum(0))
    # Exact class F1 change. Each false positive comes from one other true class.
    ta,tb = a.diagonal(),b.diagonal()
    sa,sb = n+a.sum(0),n+b.sum(0)
    cost = 100*(ta+tb)/(sa*sb)
    from_hits = (100*(1/sa+1/sb)-cost)*(ta-tb)
    from_fp = -cost*(a-b)
    np.fill_diagonal(from_fp,0)
    np.testing.assert_allclose(from_hits+from_fp.sum(0),f1(a)-f1(b),atol=1e-10)
    fixes = confusion(y[(pa==y)],pb[pa==y],k)
    harms = confusion(y[(pb==y)],pa[pb==y],k)
    points = credit(y,pa,pb,k)
    dl = log_softmax(za[valid]/2,axis=1)-log_softmax(zb[valid]/2,axis=1)
    v = y[valid]
    gain = (ref[valid]*dl).sum(1)
    means = np.bincount(v,weights=gain,minlength=k)/np.bincount(v,minlength=k)
    by_true = np.bincount(y,weights=points,minlength=k)
    np.testing.assert_allclose(by_true.sum(),(f1(a)-f1(b)).mean(),atol=1e-10)
    for i in range(k):
        yield (i,n[i],(v==i).sum(),f1(a)[i],f1(b)[i],f1(a)[i]-f1(b)[i],
               100*(a[i,i]-b[i,i])/n[i],means[i],by_true[i],from_hits[i],from_fp[:,i].sum()), [
            (i,j,100*b[i,j]/n[i],100*a[i,j]/n[i],fixes[i,j],harms[i,j],a[i,j]-b[i,j],from_fp[i,j])
            for j in range(k) if i!=j]


def dataset(ds):
    root = OUT/ds
    test = pd.read_csv(root/"evaluation.csv.gz")
    choices = pd.read_csv(root/"choices.csv").set_index(["h","policy"])
    if ds=="WISDM":
        with np.load(root/"ref_acc.npz") as z:
            ref,valid = z["reference"].astype(float),z["valid"]
    else:
        with np.load(teacher_dir(ds)/"targets.npz") as z:
            ref = z["reference"][test.paired_row].astype(float)
            valid = np.ones(len(test),bool)
    ref[valid] /= ref[valid].sum(1,keepdims=True)
    acts, flows = [],[]
    for h in FOLDS:
        mask = (test.fold==h).to_numpy()
        g = test[mask].reset_index(drop=True)
        q,ok = ref[mask], valid[mask]
        names = choices.loc[h].arm.to_dict()
        for seed in ce.SEEDS:
            with np.load(root/f"fold{h}_{seed}/scores.npz") as z:
                scores = {a:z[names.get(a,a)].astype(float) for pair in PAIRS for a in pair.split("-")}
            for person, group in g.groupby("person"):
                ix = group.index
                for pair in PAIRS:
                    a,b = pair.split("-")
                    for action,others in describe(group.y.to_numpy(),scores[a][ix],scores[b][ix],q[ix],ok[ix]):
                        key = (ds,h,person,seed,pair)
                        acts.append(key+action)
                        flows.extend(key+row for row in others)
    index = ["ds","h","person","seed","pair"]
    d = pd.DataFrame(acts,columns=index+"y n paired first second delta recall K credit hit_part fp_part".split())
    t = pd.DataFrame(flows,columns=index+"y pred before after fixes harms net fp_part".split())
    t["error_change"] = t.after-t.before
    np.testing.assert_allclose(t.groupby(index+["y"]).error_change.sum(),-d.set_index(index+["y"]).recall.sort_index(),atol=1e-10)
    ref_scores = pd.read_csv(OUT/"per_person.csv.gz")
    scores = ref_scores[ref_scores.ds==ds].pivot(index=index[:-1],columns="name",values=["F1","KL"])
    agg = d.groupby(index)[["delta","K"]].mean()
    for pair in PAIRS:
        a,b = pair.split("-")
        val = agg.xs(pair,level="pair")
        assert val.index.equals(scores.index)
        np.testing.assert_allclose(val.delta,scores.F1[a]-scores.F1[b],atol=1e-9,rtol=0)
        np.testing.assert_allclose(val.K,scores.KL[b]-scores.KL[a],atol=1e-9,rtol=0)
    return d,t


def main():
    d,t = [pd.concat(items,ignore_index=True) for items in zip(*(dataset(ds) for ds in ACTIONS))]
    labels = {(ds,i):a for ds,names in ACTIONS.items() for i,a in enumerate(names.split())}
    for data in (d,t):
        for col in ["y","pred"] if data is t else ["y"]:
            data[col] = [labels[k] for k in zip(data.ds,data[col])]
    key = ["ds","pair","y"]
    # Average seeds before counting people. Window counts are per evaluation set.
    people = d.groupby(key+["h","person"],sort=False).mean().drop(columns="seed").reset_index()
    people["loss"] = people.delta < -1e-10
    people["closer_loss"] = people.loss & (people.K>0)
    actions = people.groupby(key,sort=False).agg(windows=("n","sum"),paired=("paired","sum"),
        people=("person","size"),first=("first","mean"),second=("second","mean"),delta=("delta","mean"),
        recall=("recall","mean"),K=("K","mean"),loss=("loss","sum"),closer_loss=("closer_loss","sum"),
        credit=("credit","mean"),hit_part=("hit_part","mean"),fp_part=("fp_part","mean"))
    # Error rates are person-equal. Raw switches include six seeds and omit wrong-to-wrong transitions.
    by = key+["pred"]
    changes = t.groupby(by+["person"]).error_change.mean().reset_index()
    changes["more"] = changes.error_change>1e-10
    changes["less"] = changes.error_change< -1e-10
    rates = t.groupby(by).agg(before=("before","mean"),after=("after","mean"),delta=("error_change","mean"),
        net=("net","sum"),direct_fix=("fixes","sum"),direct_harm=("harms","sum"),fp_part=("fp_part","mean"))
    rates = rates.join(changes.groupby(by)[["more","less"]].sum())
    DEST.mkdir(exist_ok=True)
    actions.to_csv(DEST/"actions.csv")
    rates.to_csv(DEST/"confusions.csv")
    people.to_csv(DEST/"person_action.csv",index=False)
    print(actions.xs("E2-PG2",level="pair").round(4).to_string())


if __name__=="__main__":
    main()
