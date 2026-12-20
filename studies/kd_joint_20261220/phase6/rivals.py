"""From training-only changes in rival mass to paired margins and realized switches."""
from intervene import OUT, PREV, FIRST, SEEDS, shared
from fit import SECOND
import numpy as np
import pandas as pd


def changes(z,y):
    # Same symmetric endpoint identity as phase3/evaluate.py, retaining each window.
    k = z.shape[-1]
    a,b = z.argmax(-1).transpose(1,0,2)
    pred = np.eye(k)[z.argmax(-1)]
    truth = np.eye(k)[y]
    n = pred.sum(-2)+truth.sum(0)
    f = 2*(truth*pred).sum(-2)/np.maximum(1,n)
    avg = (2*truth-f.mean(1)[:,None,:])/np.maximum(.5,n.mean(1))[:,None,:]
    points = 100/k*((pred[:,1]-pred[:,0])*avg).sum(-1)
    np.testing.assert_allclose(points.sum(1),100*(f[:,1]-f[:,0]).mean(1),atol=1e-12)
    return a,b,points


def inputs(ds,tag):
    d = pd.read_csv(FIRST/"results"/ds/"index.csv")
    test = d[d["eval"]].reset_index(drop=True)
    source = (FIRST if tag=="tree" else SECOND)/"results"/ds
    diff = {}
    folds = range(d.fold.nunique())
    with np.load(source/("targets.npz" if tag=="tree" else "teachers.npz")) as f:
        for h in folds:
            fit = d[~d["eval"] & (d.fold!=h)].reset_index(drop=True)
            q = f[f"e_{h}"]
            hu,_ = shared(q,fit)
            hf,_ = shared(q,fit.assign(person=fit.fold))
            delta = (hu-hf)/(1-q[np.arange(len(q)),fit.y.to_numpy()])[:,None]
            for (p,c),group in fit.groupby(["person","y"]):
                value = delta[group.index].mean(0)
                assert np.abs(delta[group.index]-value).max()<1e-11
                diff[h,p,c] = np.where(abs(value)<1e-12,0.,value)
    with np.load(PREV/"results"/ds/tag/"predictions.npz") as a:
        assert list(a["arms"][:3])==["H","Hf","Hu"]
        z = np.stack([[a[f"z_{h}_{s}"][:3] for s in SEEDS] for h in folds])
    return test,diff,z


def collect(ds,t):
    test,diff,z = inputs(ds,t)
    for person,rows in test.groupby("person"):
        g,y = rows.fold.iat[0],rows.y.to_numpy()
        ix = np.arange(len(y))
        logits = z[:,:,:,rows.index,:].astype(float)
        baseline = logits[g,:,0].copy()
        baseline[:,ix,y] = -np.inf
        r = baseline.argmax(-1)
        for h in range(len(z)):
            if h==g:
                continue
            d = np.stack([diff[h,person,c] for c in y])
            dr = d[ix,r]
            for role,model in [("seen",h),("unseen",g)]:
                pair = logits[model,:,1:3]
                delta = pair[:,1]-pair[:,0]
                margin = delta[:,ix,y]-delta[np.arange(len(SEEDS))[:,None],ix,r]
                a,b,points = changes(pair,y)
                fixed,lost = (a!=y)&(b==y),(a==y)&(b!=y)
                movement = d[ix,np.where(fixed,a,b)]
                result = {"both_wrong":(points*((a!=y)&(b!=y))).sum(1)}
                for key,sign in [("up",1),("down",-1),("flat",0)]:
                    use = np.sign(dr)==sign
                    result["n_"+key] = use.sum(1)
                    result["margin_"+key] = (margin*use).sum(1)
                    use = np.sign(movement)==sign
                    result["fixed_"+key] = (points*use*fixed).sum(1)
                    result["lost_"+key] = (points*use*lost).sum(1)
                    result["net_"+key] = result["fixed_"+key]+result["lost_"+key]
                yield pd.DataFrame(result).assign(dataset=ds,teacher=t,role=role,person=person,h=h,seed=SEEDS)


if __name__=="__main__":
    raw = pd.concat([f for d in ("USC","MOT") for t in ("tree","deep") for f in collect(d,t)])
    raw.to_csv(OUT/"rivals.csv.gz",index=False)
    keys = ["dataset","teacher","role","person","seed"]
    x = raw.drop(columns="h").groupby(keys).mean()
    ref = pd.read_csv(PREV/"results"/"pairs.csv.gz",dtype={"endpoint":str})
    ref = ref[(ref.endpoint=="30")&(ref.contrast=="Hu-Hf")&(ref.role!="transfer")].set_index(keys).sort_index()
    pd.testing.assert_index_equal(x.index,ref.index)
    np.testing.assert_allclose(x.net_up+x.net_down+x.net_flat+x.both_wrong,ref.F1,atol=1e-11)
    people = x.groupby(level=keys[:4]).mean()
    for label in ["up","down"]:
        people["margin_"+label] /= people["n_"+label].replace(0,np.nan)
    people = people.drop(columns="margin_flat")
    people["gap"] = people.margin_up-people.margin_down
    people["tighter"] = people.gap.lt(0)
    people["paired"] = people.gap.notna()
    people.to_csv(OUT/"rival_people.csv")
    group = people.groupby(level=keys[:3])
    summary = group.mean()
    summary[["tighter","paired"]] = group[["tighter","paired"]].sum()
    summary.to_csv(OUT/"rival_summary.csv")
    print(summary[["gap","tighter","paired","net_up","net_down","net_flat","both_wrong"]].round(4).to_string())
