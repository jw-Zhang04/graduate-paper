"""Recompute the four target contrasts, objective reference and KL identities from local artifacts."""
import sys
import numpy as np
import pandas as pd
from group_test import ROOT, OUT, SETS, kl, project, make_targets, target_path, permute
from evidence import share_by_group, COS, groups
sys.path.insert(0,str(ROOT/"phase8"))
from mechanisms import metadata, read_pilot, protect


def factorial():
    key = ["endpoint","dataset","teacher","person","seed"]
    four = pd.read_csv(ROOT/"phase4/results/pairs.csv").query("endpoint!='common'").set_index(key+["contrast"])
    seven = pd.read_csv(ROOT/"phase7/results/scores.csv.gz").query("arm!='CE'").set_index(key+["arm"])
    results = []
    for metric in ("F1",COS,"NLL","accuracy"):
        a,b = four[metric].unstack(),seven[metric].unstack()
        assert len(a)==1356 and a.index.equals(b.index)
        np.testing.assert_allclose(b.E-b.H,a["E-H"],atol=1e-10,rtol=0)
        hu = b.H+a["Hu-H"]
        fixed = ((hu-b.H)+(b.E-b.P))/2
        detail = ((b.P-b.H)+(b.E-hu))/2
        np.testing.assert_allclose(detail-fixed,b.P-hu,atol=1e-12)
        results.append(pd.DataFrame({"A":fixed,"B":detail,"I":b.E-b.P-hu+b.H,
                                     "P-Hu":b.P-hu,"E-H":b.E-b.H,"metric":metric}))
    data = pd.concat(results).reset_index()
    people = data.groupby(["endpoint","metric","dataset","person"]).mean(numeric_only=True).drop(columns="seed")
    people.to_csv(OUT/"factor_people.csv")
    data.groupby(["endpoint","metric","dataset","teacher"])[people.columns].mean().to_csv(OUT/"factor_settings.csv")
    print(people.groupby(level=[0,1]).mean())
    print(people.loc["30"].gt(0).groupby(level=0).sum())


def expectation(tr,d,z):
    # Expected sum of n_g * mean(d)_g dot mean(z)_g for random groups of fixed sizes.
    total = np.zeros(len(z))
    for ix in tr.groupby(["fold","y"]).indices.values():
        n = len(ix)
        count = tr.person.to_numpy()[ix]
        raw = (d[ix]*z[:,ix]).sum((1,2))
        common = (d[ix].mean(0)*z[:,ix].sum(1)).sum(1)
        total += common + (len(np.unique(count))-1)*(raw-common)/max(1,n-1)
    return total/len(tr)


def check_pool(ds,tag,tr,h,pilots,e,models):
    y,u,g = (tr[k].to_numpy() for k in ["y","person","fold"])
    base = make_targets(y,u,e,np.random.default_rng(0))[0]["H"]
    hu,_ = share_by_group(e,tr)
    hf,_ = share_by_group(e,tr.assign(person=g))
    f,p = project(e,y,g),project(e,y,u)
    q = protect(e,base,y,u,pilots[h,])
    if ds=="PAMAP2":
        assert tr.groupby("fold").person.nunique().eq(1).all()
        for seed in models["seeds"]:
            np.testing.assert_array_equal(u,permute(u,y,g,ds,h,seed))
        np.testing.assert_array_equal(f,p)
    terms = dict(EH=kl(e,base),Eu=kl(e,hu),uf=kl(hu,hf),fH=kl(hf,base),
                 HE=kl(base,e),PE=kl(p,e),QP=kl(q,p),HQ=kl(base,q),PF=kl(p,f),FE=kl(f,e))
    err = max(abs(terms[x]-sum(terms[k] for k in parts)) for x,parts in
              [("EH",["Eu","uf","fH"]),("HE",["PE","QP","HQ"]),("PE",["PF","FE"])])
    assert err<1e-10
    z = np.stack([models[f"fit_{h}_{s}"] for s in models["seeds"]]).astype(float)
    dz = z[:,1]-z[:,0]
    obs = (groups(y,u,e-base)*dz).sum((1,2))/len(y)
    null = expectation(tr,e-base,dz)
    details = pd.DataFrame(dict(dataset=ds,teacher=tag,h=h,seed=models["seeds"],observed=obs,null=null))
    return dict(dataset=ds,teacher=tag,h=h,n=len(y),error=err,**terms),details


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    factorial()
    shifts,objectives = [],[]
    for ds in SETS:
        d = metadata(ds)
        pilots,_ = read_pilot(ds,d)
        for tag in (["tree"] if ds=="PAMAP2" else ["tree","deep"]):
            with (np.load(target_path(ds,tag)) as saved,
                  np.load(ROOT/"phase7/results"/ds/tag/"predictions.npz") as models):
                for h in sorted(d.fold.unique()):
                    tr = d[~d["eval"] & (d.fold!=h)]
                    row,detail = check_pool(ds,tag,tr,h,pilots,saved[f"e_{h}"],models)
                    shifts.append(row)
                    objectives.append(detail)
    costs = pd.DataFrame(shifts)
    assert len(costs)==44 and costs.n.sum()==46300
    costs.to_csv(OUT/"costs.csv",index=False)
    print("Maximum residual",costs.error.max())
    for rows in (costs,costs[costs.dataset!="PAMAP2"]):
        print(rows.iloc[:,5:].mul(rows.n,axis=0).sum()/rows.n.sum())
    old = pd.read_csv(ROOT/"phase7/results/objectives.csv").query("student=='E'")
    ids = ["dataset","teacher","h","seed"]
    merged = pd.concat(objectives).merge(old[ids+["between","E_gain","P_gain"]],on=ids,validate="1:1")
    assert len(merged)==246 and merged.E_gain.gt(0).all()
    np.testing.assert_allclose(merged.observed,merged.between,rtol=0,atol=1e-12)
    merged["excess"] = merged.observed-merged.null
    merged.to_csv(OUT/"frozen.csv",index=False)
    print("Reversals",sum(merged.observed>merged.E_gain),sum(merged.P_gain<0),
          sum(merged.excess>merged.E_gain),"above null",sum(merged.excess>1e-10))
