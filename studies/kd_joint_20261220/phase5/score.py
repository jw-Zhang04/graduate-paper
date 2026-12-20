"""Test teacher profiles and classification gains on identical, separately recorded trials."""
import sys

from fit import OUT,ROOT,FIRST,SECOND,ARMS,SEEDS,GRID
sys.path.insert(0,str(ROOT/"review_9b2d8d0"))
from measure import measure
import numpy as np
import pandas as pd
from scipy.special import softmax

COS = "matched_conditional_cos"
BASE = ["F1","accuracy","NLL",COS,"rival_hit"]
PROFILE = ["own","other","match"]
FIELDS = BASE+PROFILE
PAIRS = ["Hu-H","E-Hu","E-H","Hf-H","Hu-Hf"]
INDEX = ["dataset","teacher","endpoint","person","seed"]


def ratio(p):
    """Normalize after adding the non-target mass of all windows for a person and class."""
    x = p.sum(axis=-2)
    return x/x.sum(axis=-1,keepdims=True)


def distances(x,own,other):
    a = np.square(x-own).sum(-1)
    b = np.square(x[...,None,:]-other).sum(-1).mean(-1)
    return np.stack((a,b,b-a),axis=-1)


def references(ds,tag,d):
    old,new = FIRST/"results"/ds,SECOND/"results"/ds
    train = d[~d["eval"]]
    test = d[d["eval"]].reset_index(drop=True)
    with np.load(old/"predictions.npz" if tag=="tree" else new/"teachers.npz") as f:
        ref = f["reference"]
    profiles = {}
    with np.load(old/"targets.npz" if tag=="tree" else new/"teachers.npz") as f:
        for h in sorted(d.fold.unique()):
            fit = train[train.fold!=h].reset_index(drop=True)
            q = f[f"e_{h}"]
            assert q.shape==(len(fit),d.y.nunique())
            for (person,y),v in fit.groupby(["person","y"]):
                profiles[h,person,y] = ratio(np.delete(q[v.index],y,axis=1))
    return test,ref,profiles


def scores(ds,tag,ep,test,z,ref,profiles,arms=ARMS):
    """Pair each seen model h with the unseen model g using the same training profiles from h."""
    folds = np.arange(len(z))
    counts = 0
    for person,v in test.groupby("person"):
        g = v.fold.iat[0]
        seen = folds[folds!=g]
        y = v.y.to_numpy()
        idx = v.index.to_numpy()
        logits = z[...,idx,:].astype(float)
        values = measure(logits,2*np.log(ref[idx]),y,2)
        prob = softmax(logits/2,axis=-1)
        teacher,student = [],[]
        for c in np.unique(y):
            peers = sorted(set(test.person[(test.fold==g)&(test.y==c)])-{person})
            if not peers:
                continue
            counts += 1
            p = ratio(np.delete(prob[...,y==c,:],c,axis=-1))
            q = ratio(np.delete(ref[idx[y==c]],c,axis=-1))
            t,s = [],[]
            for h in seen:
                own = profiles[h,person,c]
                other = np.stack([profiles[h,u,c] for u in peers])
                t.append(distances(q,own,other))
                s.append(distances(p[[h,g]],own,other))
            teacher.append(np.mean(t,axis=0))
            student.append(np.mean(s,axis=0))
        teach = np.mean(teacher,axis=0)
        profile = np.mean(student,axis=0)
        for role,j in (("seen",0),("unseen",1)):
            cols = {k:(values[k][seen].mean(0) if j==0 else values[k][g]).ravel() for k in BASE}
            cols.update({key:profile[j,...,i].ravel() for i,key in enumerate(PROFILE)})
            yield pd.DataFrame(dict(dataset=ds,teacher=tag,endpoint=ep,person=person,group=g,
                windows=len(y),classes_used=len(student),seed=np.repeat(np.int64(SEEDS),len(arms)),
                arm=np.tile(arms,len(SEEDS)),role=role,**cols,
                **{"teacher_"+k:v for k,v in zip(PROFILE,teach)}))
    assert counts=={"USC":162,"MOT":144}[ds]


def collect(ds,tag):
    path = OUT/ds/tag
    d = pd.read_csv(FIRST/"results"/ds/"index.csv")
    test,ref,profiles = references(ds,tag,d)
    base = (FIRST if tag=="tree" else SECOND)/"results"/ds
    original = pd.read_csv(base/"inner.csv.gz")
    curves = pd.concat([original[original.arm.isin(["H","E"])],
                        pd.read_csv(ROOT/"phase4/results"/ds/tag/"inner.csv.gz"),
                        pd.read_csv(path/"inner.csv.gz")])
    assert not curves.duplicated(["h","v","seed","arm","epoch"]).any()
    means = curves.groupby(["h","arm","epoch"])[["train_nll","val_nll","val_f1"]].mean()
    choice = means.val_nll.unstack().idxmin(axis=1)
    late = means.xs(30,level="epoch")-means.xs(20,level="epoch")
    late = late.assign(epoch=choice,reversal=(late.train_nll<0)&(late.val_nll>0),
                       dataset=ds,teacher=tag).reset_index()
    pick = pd.read_csv(path/"selection.csv",index_col="h")
    np.testing.assert_array_equal(pick,choice.unstack()[list(ARMS)])
    with np.load(path/"predictions.npz") as f:
        np.testing.assert_array_equal(f["arms"],ARMS)
        np.testing.assert_array_equal(f["seeds"],SEEDS)
        np.testing.assert_array_equal(f["epochs"],pick)
        z = np.stack([[f[f"z_{h}_{s}"] for s in SEEDS] for h in pick.index])
        frames = list(scores(ds,tag,"30",test,z,ref,profiles))
        for h in pick.index:
            for a,arm in enumerate(ARMS):
                if pick.loc[h,arm]!=GRID[-1]:
                    for i,seed in enumerate(SEEDS):
                        z[h,i,a] = f[f"early_{h}_{seed}_{arm}"]
        frames.extend(scores(ds,tag,"selected",test,z,ref,profiles))
    levels = pd.concat(frames,ignore_index=True)
    assert np.isfinite(levels[FIELDS]).all().all()
    return levels,late


def paired(levels):
    m = levels.set_index(INDEX+["role","arm"],verify_integrity=True)[FIELDS].sort_index()
    rows = []
    for contrast in PAIRS:
        a,b = contrast.split("-")
        diff = m.xs(a,level="arm")-m.xs(b,level="arm")
        seen,unseen = [diff.xs(role,level="role") for role in ("seen","unseen")]
        for role,part in [("seen",seen),("unseen",unseen),("transfer",unseen-seen)]:
            rows.append(part.reset_index().assign(role=role,contrast=contrast))
    pairs = pd.concat(rows,ignore_index=True)
    parts = {name:g.set_index(INDEX+["role"])[FIELDS].sort_index() for name,g in pairs.groupby("contrast")}
    for a,b,total in [("Hf-H","Hu-Hf","Hu-H"),("Hu-H","E-Hu","E-H")]:
        np.testing.assert_allclose(parts[a]+parts[b],parts[total],atol=1e-11,rtol=0)
    old = pd.read_csv(ROOT/"phase4/results/pairs.csv",dtype={"endpoint":str})
    old = old.merge(levels[["dataset","teacher"]].drop_duplicates(),validate="many_to_one")
    for name,g in old.groupby("contrast"):
        prev = g.set_index(INDEX)[BASE].sort_index()
        now = parts[name].xs("unseen",level="role")[BASE]
        pd.testing.assert_index_equal(now.index,prev.index)
        np.testing.assert_allclose(now,prev,rtol=0,atol=1e-10)
    return pairs


def summarize(g):
    per = g.groupby("person")[FIELDS].mean()
    seed = g.groupby("seed")[FIELDS].mean()
    n,m = len(per),len(seed)
    rng = np.random.default_rng(1357)
    people = rng.multinomial(n,np.full(n,1/n),20000)/n
    weights = rng.multinomial(m,np.full(m,1/m),20000)/m
    row = dict(**per.mean(),n=n,F1_down=(per.F1<0).sum(),seeds_down=(seed.F1<0).sum(),
               match_up=(per.match>0).sum(),both=(per.match.gt(0)&per.F1.lt(0)).sum())
    for key in ("F1","match"):
        a = g.pivot(index="person",columns="seed",values=key).to_numpy()
        dist = ((people@a)*weights).sum(1)
        row[key+"_lo"],row[key+"_hi"] = np.quantile(dist,[.025,.975])
    return row


def main():
    frames,curves = zip(*(collect(ds,t) for ds in ("USC","MOT") for t in ("tree","deep")))
    levels = pd.concat(frames,ignore_index=True)
    pairs = paired(levels)
    refs = levels[["dataset","teacher","person","group","classes_used",
                   "teacher_own","teacher_other","teacher_match"]].drop_duplicates()
    assert len(refs)==76 and len(levels)==76*6*2*2*4
    keys = ["dataset","teacher","endpoint","role","contrast"]
    summary = pd.DataFrame([{**dict(zip(keys,k)),**summarize(g)} for k,g in pairs.groupby(keys)])
    refs.to_csv(OUT/"teacher_profiles.csv",index=False)
    # All folds have equal numbers of people. Each person occurs equally often in fits.
    fits = []
    for (ds,tag),g in levels.query("endpoint=='30'").groupby(["dataset","teacher"]):
        fit = pd.read_csv(OUT/ds/tag/"fit.csv.gz")
        train = fit[fit.epoch==30].groupby("arm")[["train_f1","train_nll"]].mean()
        values = g.groupby(["arm","role"])[["F1","NLL",COS,*PROFILE]].mean().unstack()
        values.columns = [role+"_"+key for key,role in values.columns]
        fits.append(train.join(values).assign(dataset=ds,teacher=tag).reset_index())
    pd.concat(fits).to_csv(OUT/"stages.csv",index=False)
    levels.to_csv(OUT/"levels.csv.gz",index=False)
    pairs.to_csv(OUT/"pairs.csv.gz",index=False)
    pd.concat(curves).to_csv(OUT/"late.csv",index=False)
    summary.to_csv(OUT/"summary.csv",index=False)
    pairs.groupby(keys+["person"])[FIELDS].mean().to_csv(OUT/"people.csv")
    pairs.groupby(["dataset","endpoint","person","role","contrast"])[FIELDS].mean().to_csv(
        OUT/"people_teacher_mean.csv")
    pairs.groupby(keys+["seed"])[FIELDS].mean().to_csv(OUT/"seeds.csv")
    main = summary[summary.endpoint.eq("30")&summary.contrast.eq("Hu-H")]
    print(main[keys+["F1","F1_lo","F1_hi","match","match_up","F1_down"]].round(5).to_string(index=False))


if __name__=="__main__":
    main()
