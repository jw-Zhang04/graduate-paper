"""Account for the objective on frozen endpoints; score all matched students on unseen users."""
import sys
from fit_projected import (ROOT, FIRST, OUT, PAM, REAL, SETS, SEEDS, ARMS,
                           make_targets, target_path, project, select)
sys.path.insert(0,str(ROOT/"phase4"))
from evaluate import baseline, measure, COS, FIELDS, summary
from train import by_person
from train_hu import shared as share_by_group
import pandas as pd
import numpy as np
from scipy.special import log_softmax

KEY = ["dataset","teacher"]


def groups(y,u,delta):
    _,g = np.unique(np.column_stack([u,y]),axis=0,return_inverse=True)
    x = np.zeros((g.max()+1,delta.shape[1]))
    np.add.at(x,g,delta)
    return (x/np.bincount(g)[:,None])[g]


def account(z,y,u,e,h,p,hf):
    """Each row has the same weight in this frozen whole-pool loss."""
    ce = -log_softmax(z,axis=-1)[:,np.arange(len(y)),y].mean(1)
    soft = log_softmax(z/2,axis=-1)
    def objective(q):
        return .5*ce-2*(q*soft).sum(2).mean(1)
    jh,je,jp = [objective(q) for q in (h,e,p)]
    b = groups(y,u,e-h)
    same_scorer = groups(y,u,e-hf)
    assert np.max(abs(groups(y,u,p-h)))<1e-10
    for i in (1,2):
        dz = z[i]-z[0]
        between = (b*dz).sum(1).mean()
        personal = (same_scorer*dz).sum(1).mean()
        within = ((e-h-b)*dz).sum(1).mean()
        cost = jh[i]-jh[0]
        gain = je[0]-je[i]
        no_offset = within-cost
        proj_gain = jp[0]-jp[i]
        np.testing.assert_allclose(between+within-cost,gain,atol=1e-12,rtol=0)
        np.testing.assert_allclose(((p-h)*dz).sum(1).mean()-cost,proj_gain,atol=1e-12,rtol=0)
        # At an unconstrained per-window optimum the order equals that of q + 0.5 onehot(y).
        q = e if i==1 else p
        effective = q.copy()
        effective[np.arange(len(y)),y] += .5
        opposes = effective.argmax(1)!=y
        error = z[i].argmax(1)!=y
        yield dict(student=ARMS[i],CE_change=ce[i]-ce[0],shared_cost=cost,
                   same_scorer=personal,scorer_pool=between-personal,
                   windows=len(y),teacher_wrong=(e.argmax(1)!=y).sum(),ideal_wrong=opposes.sum(),
                   train_wrong=error.sum(),overlap=(opposes&error).sum(),
                   between=between,within=within,E_gain=gain,without_between=no_offset,
                   flipped=(gain>0 and no_offset<0),P_gain=proj_gain)


def generalization(test,fit,qdiff,all_z,seeds):
    """Measure behavior with the same original E-H directions for E and P, including held trials."""
    for user,rows in test.groupby("person"):
        g = rows.fold.iat[0]
        y = rows.y.to_numpy()
        for h,b in qdiff.items():
            if h==g:
                continue
            train = fit[fit.fold!=h]
            ix = train.person.to_numpy()==user
            profile = pd.DataFrame(b[ix]).groupby(train.y.to_numpy()[ix]).mean()
            for role,k in [("seen",h),("unseen",g)]:
                v = all_z[k][:,:,rows.index,:].astype(float)
                a = v[:,1:]-v[:,[0]]
                dot = np.stack([a[:,:,y==c].mean(2)@profile.loc[c].to_numpy() for c in np.unique(y)]).mean(0)
                yield pd.DataFrame(dict(seed=seeds,person=user,h=h,role=role,
                                        response_E=dot[:,0],response_P=dot[:,1]))


def load_ce(ds,test):
    if ds in ("USC","MOT"):
        with np.load(FIRST/"results"/ds/"predictions.npz") as a:
            z = a["logits"][:,:,list(a["arms"]).index("CE"),list(a["endpoints"]).index("30")]
            out = np.empty_like(z[0])
            for h,rows in test.groupby("fold"):
                out[:,rows.index] = z[h][:,rows.index]
            return out
    path = REAL/"tree" if ds=="REALDISP" else PAM/"results"
    with np.load(path/"predictions.npz") as a:
        return a["logits"][:,list(a["methods"]).index("CE"),list(a["endpoints"]).index("30")]


def levels(test,seeds,ref,z,endpoint):
    for u,rows in test.groupby("person"):
        y = rows.y.to_numpy()
        part = z[:,:,rows.index].astype(float)
        metrics = measure(part,ref[rows.index],y,2)
        pred = part.argmax(-1)
        keys = list(ARMS)+(["CE"] if endpoint=="30" else [])
        for i,k in enumerate(keys):
            info = dict(person=u,fold=rows.fold.iat[0],seed=seeds,arm=k,n=len(y),endpoint=endpoint)
            yield pd.DataFrame(dict(**info,**{c:metrics[c][:,i] for c in FIELDS},
                                    fixed=((pred[:,2]==y)&(pred[:,i]!=y)).sum(1),
                                    lost=((pred[:,2]!=y)&(pred[:,i]==y)).sum(1)))


def score_group(ds,tag,test,seeds,ref,t,endpoints):
    assert t==2
    path = OUT/ds/tag
    whole = ds in ("REALDISP","PAMAP2")
    fit = test if whole else pd.read_csv(FIRST/"results"/ds/"index.csv").query("not eval")
    train_log = pd.read_csv(path/"fit.csv.gz")
    val = pd.read_csv(path/"inner.csv.gz")
    curve,best = select(val,fit.groupby("fold").person.nunique())
    pick = best.set_index("h").epoch
    j = curve.set_index(["h","epoch"])[["train_f1","train_nll","val_f1","val_nll"]]
    late = (j.xs(30,level=1)-j.xs(20,level=1)).reset_index()
    late["selected"] = late.h.map(pick)
    late["reversal"] = (late.train_nll<0)&(late.val_nll>0)
    single = val.set_index(["h","v","seed","epoch"])[["train_nll","val_nll"]]
    change = single.xs(30,level="epoch")-single.xs(20,level="epoch")
    bad = (change.train_nll<0)&(change.val_nll>0)
    late["runs"] = late.h.map(bad.groupby("h").size())
    late["run_reversals"] = late.h.map(bad.groupby("h").sum())
    prior = dict(endpoints)
    final = np.empty_like(prior["30"][:,0])
    early = np.empty_like(final)
    records,all_z,qdiff = [],{},{}
    max_logit_diff = 0.
    with np.load(path/"predictions.npz") as a, np.load(target_path(ds,tag)) as targets:
        np.testing.assert_array_equal(a["seeds"],seeds)
        np.testing.assert_array_equal(a["arms"],ARMS)
        np.testing.assert_array_equal(a["epochs"],pick)
        for h,rows in test.groupby("fold"):
            tr = fit[fit.fold!=h]
            y,u = tr.y.to_numpy(),tr.person.to_numpy()
            e = targets[f"e_{h}"]
            p = project(e,y,u)
            shared = make_targets(y,u,e,np.random.default_rng(0))[0]["H"]
            hf,_ = share_by_group(e,tr.assign(person=tr.fold))
            qdiff[h] = e-shared
            all_z[h] = np.stack([a[f"z_{h}_{s}"] for s in seeds])
            use = all_z[h] if whole else all_z[h][:,:,rows.index]
            gap = np.max(abs(use[:,:2]-prior["30"][:,:,rows.index]))
            max_logit_diff = max(max_logit_diff,gap)
            np.testing.assert_allclose(use[:,:2],prior["30"][:,:,rows.index],rtol=0,atol=1e-5)
            final[:,rows.index] = use[:,2]
            if pick[h]==30:
                early[:,rows.index] = use[:,2]
            else:
                z = np.stack([a[f"early_{h}_{s}"] for s in seeds])
                early[:,rows.index] = z if whole else z[:,rows.index]
            for seed in seeds:
                z = a[f"fit_{h}_{seed}"].astype(float)
                stored = train_log[(train_log.h==h)&(train_log.seed==seed)&(train_log.epoch==30)]
                for zi,k in zip(z,ARMS,strict=True):
                    original = stored[stored.arm==k][["train_f1","train_nll"]].iloc[0]
                    np.testing.assert_allclose(by_person(zi,y,u),original,rtol=0,atol=1e-5)
                for record in account(z,y,u,e,shared,p,hf):
                    records.append(dict(h=h,seed=seed,**record))
    late["max_replay_difference"] = max_logit_diff
    gen = pd.DataFrame() if whole else pd.concat(generalization(test,fit,qdiff,all_z,seeds))
    fixed = np.concatenate([prior["30"],final[:,None],load_ce(ds,test)[:,None]],axis=1)
    selected = np.concatenate([prior["selected"],early[:,None]],axis=1)
    vals = pd.concat([*levels(test,seeds,ref,fixed,"30"),*levels(test,seeds,ref,selected,"selected")])
    return [pd.DataFrame(records),gen,vals,late]


def compare(values):
    keys = KEY+["endpoint","person","seed"]
    a = values.set_index(keys+["arm"],verify_integrity=True).sort_index()
    blocks = []
    for base in ("E","H","CE"):
        b = a.xs(base,level="arm")
        diff = a.xs("P",level="arm").loc[b.index,FIELDS]-b[FIELDS]
        np.testing.assert_allclose(diff.accuracy,100*(b.fixed-b.lost)/b.n,atol=1e-10)
        blocks.append(diff.join(b[["n","fixed","lost"]]).assign(contrast="P-"+base).reset_index())
    return pd.concat(blocks,ignore_index=True)


def main():
    records = [[] for _ in range(4)]
    for ds in SETS:
        for args in baseline(ds):
            tag = args[0]
            frames = score_group(ds,*args)
            for result,df in zip(records,frames,strict=True):
                if len(df):
                    result.append(df.assign(dataset=ds,teacher=tag))
            print(ds,tag,"verified",flush=True)
    train,r,vals,late = [pd.concat(x,ignore_index=True) for x in records]
    train.to_csv(OUT/"objectives.csv",index=False)
    train.drop(columns=["h","seed"]).groupby(KEY+["student"]).mean().to_csv(OUT/"objective_means.csv")
    r = r.groupby(KEY+["role","person","seed"])[["response_E","response_P"]].mean().reset_index()
    r["difference"] = r.response_P-r.response_E
    r.to_csv(OUT/"responses.csv",index=False)
    r.drop(columns=["person","seed"]).groupby(KEY+["role"]).mean().to_csv(OUT/"response_means.csv")
    late.to_csv(OUT/"late.csv",index=False)
    vals.to_csv(OUT/"scores.csv.gz",index=False)
    pairs = compare(vals)
    pairs.to_csv(OUT/"paired.csv.gz",index=False)
    keys = KEY+["endpoint","contrast"]
    pairs.groupby(keys+["seed"])[FIELDS].mean().to_csv(OUT/"seeds.csv")
    pairs.groupby(["dataset","endpoint","contrast","person"])[FIELDS].mean().to_csv(OUT/"people.csv")
    vals.groupby(KEY+["endpoint","arm"])[FIELDS].mean().to_csv(OUT/"levels.csv")
    rows = []
    for index,g in pairs.groupby(keys):
        record = summary(g)
        record["up"] = (g.groupby("person").F1.mean()>0).sum()
        record["seeds_up"] = (g.groupby("seed").F1.mean()>0).sum()
        rows.append(dict(zip(keys,index))|record)
    table = pd.DataFrame(rows)
    table.to_csv(OUT/"summary.csv",index=False)
    print(table.loc[table.endpoint.eq("30"),keys+["F1","F1_lo","F1_hi","up","seeds_up",COS]].round(5).to_string(index=False))


if __name__=="__main__":
    main()
