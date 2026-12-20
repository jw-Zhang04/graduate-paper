"""Score the grouping experiment. Use phase 7 for the unchanged arms."""
import numpy as np
import pandas as pd
from group_test import ROOT, OUT, SETS, SEEDS, target_path, permute
from evidence import baseline, measure, share_by_group, COS

ID = ["dataset","teacher","person","seed"]
ARMS = ["H","E","P","F","R","T"]
FIELDS = ["F1","accuracy","NLL",COS]
PAIRS = ["P-R","P-T","P-F","R-F","F-E","P-E","H-E","P-H"]


def score(ds,tag,test,seeds,ref,original):
    dest = OUT/ds/tag
    delta = pd.read_csv(dest/"changes.csv").set_index(["h","seed"])
    # Every randomized projection here cost less. T is therefore R moved towards H.
    assert delta.matched.eq("R").all() and (delta.KL_P>delta.KL_R).all()
    np.testing.assert_allclose(delta.KL_T,delta.KL_P,atol=1e-10,rtol=0)
    multi = ds!="REALDISP"
    meta = pd.read_csv(ROOT/"phase1/results"/ds/"index.csv") if multi else test.assign(eval=False)
    scores,profiles = [],[]
    all_z = {}
    directions = {}
    with (np.load(ROOT/"phase7/results"/ds/tag/"predictions.npz") as old,
          np.load(dest/"predictions.npz") as new, np.load(target_path(ds,tag)) as targets):
        assert list(old["arms"])+list(new["arms"])==ARMS
        np.testing.assert_array_equal(new["seeds"],seeds)
        for h,held in test.groupby("fold"):
            tr = meta[~meta["eval"] & (meta.fold!=h)]
            u,y,g = (tr[k].to_numpy() for k in ["person","y","fold"])
            for s in seeds:
                v = permute(u,y,g,ds,h,s)
                np.testing.assert_array_equal(v,new[f"group_{h}_{s}"])
                assert (u!=v).sum()==delta.at[(h,s),"changed"]
            z = np.stack([np.concatenate([a[f"z_{h}_{s}"] for a in (old,new)]) for s in seeds]).astype(float)
            if multi:
                e = targets[f"e_{h}"]
                hf,_ = share_by_group(e,tr.assign(person=g))
                directions[h] = pd.DataFrame(e-hf).groupby([u,y]).mean()
                all_z[h] = z
                z = z[:,:,held.index]
            # Phase 7 reports the original H/E endpoints rather than their float32 replays.
            np.testing.assert_allclose(z[:,:2],original[:,:,held.index],rtol=0,atol=1e-5)
            z[:,:2] = original[:,:,held.index]
            for person,rows in held.reset_index(drop=True).groupby("person"):
                m = measure(z[:,:,rows.index],ref[held.index[rows.index]],rows.y.to_numpy(),2)
                for j,arm in enumerate(ARMS):
                    scores.append(pd.DataFrame({k:m[k][:,j] for k in FIELDS}).assign(
                        seed=seeds,person=person,arm=arm,h=h))
    for h,direction in directions.items():
        for person,rows in test[test.fold!=h].groupby("person"):
            # Same fit-only direction and recording for both roles. The unseen readout is post hoc.
            for role,model in (("seen",h),("unseen",rows.fold.iat[0])):
                response = []
                for c,r in rows.groupby("y"):
                    mean = all_z[model][:,:,r.index].mean(2)
                    response.append((mean-mean[:,[0]])@direction.loc[(person,c)].to_numpy())
                profiles.append(pd.DataFrame(np.mean(response,axis=0),columns=ARMS).assign(
                    person=person,seed=seeds,h=h,role=role))
    return [pd.concat(a).assign(dataset=ds,teacher=tag) if a else None for a in (scores,profiles)]


def report(wide,name):
    # Keep teacher, fold and seed pairings intact. Draw seeds jointly across datasets.
    effects = pd.DataFrame({p:wide[p[0]]-wide[p[2]] for p in PAIRS})
    by = effects.groupby(level=ID[:2]).mean()
    users = effects.groupby(level=["dataset","person"]).mean()
    seeds = effects.groupby(level="seed").mean()
    assert len(users)==(55 if name=="f1" else 38)
    rng = np.random.default_rng(251220)
    draws = 20000
    boot = np.zeros((draws,len(PAIRS)))
    sw = rng.multinomial(6,[1/6]*6,draws)/6
    for _,frame in effects.groupby(level="dataset"):
        a = frame.groupby(level=["person","seed"]).mean()
        assert set(a.index.get_level_values("seed"))==set(SEEDS)
        x = a.to_numpy().reshape(-1,6,len(PAIRS))
        n = len(x)
        w = rng.multinomial(n,[1/n]*n,draws)
        for j in range(6):
            boot += (w@x[:,j])*sw[:,j:j+1]
    lo,hi = np.quantile(boot/len(users),[.025,.975],axis=0)
    result = pd.DataFrame(dict(mean=users.mean(),low=lo,high=hi,positive_users=users.gt(0).sum(),
                          positive_settings=by.gt(0).sum(),positive_seeds=seeds.gt(0).sum()))
    result.to_csv(OUT/f"{name}.csv",index_label="contrast")
    by.to_csv(OUT/f"{name}_settings.csv")
    print(name,result.round(6).to_string(),by.round(6).to_string(),sep="\n")


if __name__=="__main__":
    values,resp = [],[]
    for ds in SETS[:3]:
        for tag,test,seeds,ref,t,endpoints in baseline(ds):
            assert t==2
            s,r = score(ds,tag,test,seeds,ref,dict(endpoints)["30"])
            values.append(s)
            resp.append(r)
    scores = pd.concat(values).set_index(ID+["arm"]).sort_index()
    old = pd.read_csv(ROOT/"phase7/results/scores.csv.gz").query(
        "endpoint=='30' and dataset!='PAMAP2' and arm!='CE'").set_index(ID+["arm"]).sort_index()
    np.testing.assert_allclose(scores.loc[old.index,FIELDS],old[FIELDS],atol=1e-10,rtol=0)
    scores.to_csv(OUT/"scores.csv.gz")
    profiles = pd.concat(resp).groupby(["role"]+ID)[ARMS].mean()
    profiles.to_csv(OUT/"profiles.csv.gz")
    report(scores.F1.unstack(),"f1")
    report(profiles.loc["seen"],"response")
    report(profiles.loc["unseen"],"unseen")
    report(profiles.loc["seen"]-profiles.loc["unseen"],"paired")
