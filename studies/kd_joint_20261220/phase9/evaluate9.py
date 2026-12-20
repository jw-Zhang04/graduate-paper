"""Score all arms on the same trials. Preserve person, seed and model pairings."""
from replicate import ROOT, OUT, ARMS, SEEDS, shared
from evidence import measure
import sys
import numpy as np
import pandas as pd

KEY = ["person","seed"]
COS = "matched_conditional_cos"
PAIRS = ["H-E","H-CE","H-D","P-Hu","P-E","P-H","P-R","Pm-Rm"]
RESPONSE = ["P-R","Pm-Rm","P-E"]


def old_cnn(test):
    # Phase 4 kept only unseen Hu. Never construct a seen response for Hu.
    old = ROOT/"review_b25eccd/results/MOT/tree"
    assert pd.read_csv(old/"changes.csv").matched.eq("R").all()
    with (np.load(ROOT/"phase1/results/MOT/predictions.npz") as base,
          np.load(ROOT/"phase4/results/MOT/tree/predictions.npz") as user,
          np.load(ROOT/"phase7/results/MOT/tree/predictions.npz") as real,
          np.load(old/"predictions.npz") as random):
        for src in (base,user,real,random):
            np.testing.assert_array_equal(src["seeds"],SEEDS)
        np.testing.assert_array_equal(base["arms"][:4],ARMS[:4])
        np.testing.assert_array_equal(real["arms"],["H","E","P"])
        np.testing.assert_array_equal(random["arms"],["F","R","T"])
        assert base["endpoints"][1]==user["endpoints"][1]=="30"
        x = base["logits"][:,:,:4,1]
        z = np.full((*x.shape[:2],len(ARMS),*x.shape[-2:]),np.nan)
        z[:,:,:4] = x
        hu = user["logits"][:,1]
        for h,rows in test.groupby("fold"):
            z[h,:,4][:,rows.index] = hu[:,rows.index]
            for j,s in enumerate(SEEDS):
                p = real[f"z_{h}_{s}"][2]
                r,t = random[f"z_{h}_{s}"][1:]
                z[h,j,5:] = p,r,p,t
        return z


def paired(frame,contrasts):
    x = pd.DataFrame({p:frame[a]-frame[b] for p in contrasts for a,b in [p.split("-")]})
    if "Hu" in frame:
        x["A"] = (frame.Hu-frame.H+frame.E-frame.P)/2
        x["B"] = (frame.P-frame.H+frame.E-frame.Hu)/2
        np.testing.assert_allclose(x.B-x.A,x["P-Hu"],atol=1e-12)
    people = x.groupby(level="person").mean()
    seeds = x.groupby(level="seed").mean()
    n = len(people)
    assert len(x)==n*6 and tuple(seeds.index)==SEEDS and x.index.is_unique
    a = x.sort_index().to_numpy().reshape(n,6,-1)
    rng = np.random.default_rng(251220)
    sw = rng.multinomial(6,[1/6]*6,20000)/6
    pw = rng.multinomial(n,[1/n]*n,20000)/n
    draws = sum((pw@a[:,j])*sw[:,[j]] for j in range(6))
    low,high = np.quantile(draws,[.025,.975],axis=0)
    return pd.DataFrame(dict(mean=people.mean(),low=low,high=high,people=n,
        up=people.gt(0).sum(),down=people.lt(0).sum(),seeds_up=seeds.gt(0).sum(),
        seeds_down=seeds.lt(0).sum())).rename_axis("contrast")


def score(test,z,ref):
    metrics,flips = [],[]
    for u,r in test.groupby("person"):
        h = r.fold.iat[0]
        y = r.y.to_numpy()
        x = z[h][:,:,r.index].astype(float)
        m = measure(x,2*np.log(ref[r.index]),y,2)
        hits = x.argmax(-1)==y
        for j,arm in enumerate(ARMS):
            metrics.append(pd.DataFrame({k:m[k][:,j] for k in ["F1","NLL","accuracy",COS]}).assign(
                arm=arm,person=u,seed=SEEDS,n=len(y),h=h))
        for name in PAIRS:
            i,j = [ARMS.index(a) for a in name.split("-")]
            fixed = (hits[:,i]&~hits[:,j]).sum(1)
            lost = (hits[:,j]&~hits[:,i]).sum(1)
            np.testing.assert_allclose(m["accuracy"][:,i]-m["accuracy"][:,j],100*(fixed-lost)/len(y),atol=1e-10)
            flips.append(pd.DataFrame(dict(contrast=name,person=u,seed=SEEDS,n=len(y),fixed=fixed,lost=lost)))
    scores = pd.concat(metrics,ignore_index=True)
    counts = pd.concat(flips).groupby("contrast")[["fixed","lost","n"]].sum()
    summary = []
    for metric in ["F1","NLL","accuracy",COS]:
        p = paired(scores.pivot(index=KEY,columns="arm",values=metric),PAIRS)
        if metric=="F1":
            p = p.join(counts)
        summary.append(p.assign(metric=metric))
    return scores,pd.concat(summary)


def response(test,z,d,targets):
    # Offline profiles only. A user's profile is always computed on their fit trials.
    arms = ["H","E","P","R","Pm","Rm"]
    records = []
    means = {}
    for (u,c),rows in test.groupby(["person","y"]):
        a = z[:,:,:,rows.index].astype(float).mean(3)[:,:,[ARMS.index(x) for x in arms]]
        means[u,c] = a-a[:,:,[0]]
    for h in sorted(test.fold.unique()):
        tr = d[~d["eval"] & (d.fold!=h)]
        e = targets[f"e_{h}"]
        hf = shared(e,tr.assign(person=tr.fold))[0]
        direction = pd.DataFrame(e-hf).groupby([tr.person.to_numpy(),tr.y.to_numpy()]).mean()
        for u,rows in test[test.fold!=h].groupby("person"):
            val = np.mean([means[u,c]@direction.loc[(u,c)].to_numpy() for c in rows.y.unique()],axis=0)
            for role,i in (("seen",h),("unseen",rows.fold.iat[0])):
                records.append(pd.DataFrame(val[i],columns=arms).assign(role=role,person=u,seed=SEEDS))
    profiles = pd.concat(records).groupby(["role"]+KEY)[arms].mean()
    assert np.isfinite(profiles).all().all()
    parts = {"seen":profiles.loc["seen"],"unseen":profiles.loc["unseen"]}
    parts["seen-unseen"] = parts["seen"]-parts["unseen"]
    result = [paired(frame,RESPONSE).assign(metric=role) for role,frame in parts.items()]
    return profiles.reset_index(),pd.concat(result)


def evaluate(ds,arch):
    src = OUT/ds
    dest = src/arch
    dest.mkdir(exist_ok=True)
    d = pd.read_csv(src/"index.csv")
    test = d[d["eval"]].reset_index(drop=True)
    endpoints = {}
    if (ds,arch)==("MOT","CNN"):
        endpoints["30"] = old_cnn(test)
    else:
        with np.load(dest/"predictions.npz") as a:
            np.testing.assert_array_equal(a["seeds"],SEEDS)
            np.testing.assert_array_equal(a["arms"],ARMS)
            z = a["logits"]
            for h,i in zip(*np.where(a["epochs"]==int(a["endpoints"][-1]))):
                np.testing.assert_array_equal(z[h,:,i,0],z[h,:,i,1])
            endpoints = dict(zip(a["endpoints"],z.transpose(3,0,1,2,4,5),strict=True))
    summaries,profiles,all_scores = [],[],[]
    with np.load(src/"targets.npz") as targets:
        ref = targets["reference"]
        for name,z in endpoints.items():
            s,changes = score(test,z,ref)
            p,res = response(test,z,d,targets)
            all_scores.append(s.assign(endpoint=name))
            profiles.append(p.assign(endpoint=name))
            summaries.append(pd.concat([changes,res]).assign(endpoint=name))
    scores = pd.concat(all_scores)
    scores.to_csv(dest/"scores.csv.gz",index=False)
    pd.concat(profiles).to_csv(dest/"profiles.csv.gz",index=False)
    table = pd.concat(summaries)
    table.to_csv(dest/"summary.csv")
    levels = scores.groupby(["endpoint","arm"])[["F1","accuracy","NLL",COS]].mean()
    levels.to_csv(dest/"levels.csv")
    report = "30" if "30" in endpoints else "selected"
    print(ds,arch,report,levels.loc[report].round(4).to_string(),sep="\n")
    print(table[(table.endpoint==report)&((table.metric=="F1")|
                ((table.index=="Pm-Rm")&table.metric.isin(["seen","unseen","seen-unseen"])))].round(5).to_string())


if __name__=="__main__":
    for path in sys.argv[1:] or ["UTD/CNN","UTD/GRU","MOT/CNN","MOT/GRU"]:
        evaluate(*path.split("/"))
