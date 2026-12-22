"""Person-level assessment and algebraic checks of the synchronized allocation experiment."""
import json
import sys
from allocation import (FOLDS, SEEDS, PANELS, VIEWS, OUT, ce, np, pd, tables, total,
                        appearances, steps, balanced)
from response import contrast, paired, prob
from design import scores
from score_assignment import INDEX, describe
from scipy.special import log_softmax

METRICS = ["F1", "NLL", "accuracy", "stairs", "stairs_run", "stairs_walk"]
PAIRS = ["E-P", "E-V", "V-R", "R-A", "A-P", "V-P", "R-P", "R-Z", "Z-A"]


def get_cell(panel, h, s, root=OUT):
    key = root / panel / f"fold{h}_{s}"
    rec = json.loads(key.with_suffix(".json").read_text())
    n = steps(PANELS[panel], h)
    assert (rec["panel"], rec["h"], rec["seed"], rec["step"]) == (panel, h, s, n)
    assert key.with_suffix(".pt").is_file() and rec["replayed"]
    if h == 0 and s == SEEDS[0]:
        assert rec["matches_eager"] and rec["relative_grad_error"] < 1e-3
    with np.load(VIEWS / panel / (key.name+".npz")) as old, np.load(key.with_suffix(".npz")) as new:
        ids = old["ids"]
        assert len(ids) == n*96
        def fetch(prefix):
            a = {name: new[prefix+name] for name in rec["new"]}
            if root==OUT:
                a.update(P=old[prefix+"syncPG"], E=old[prefix+"syncE"])
            else:
                np.testing.assert_array_equal(ids, new["ids"])
                assert "E" in a and "P" in a
            return a
        return ids, fetch("q_"), fetch("train_"), fetch(""), pd.read_csv(key.with_suffix(".csv")), rec


def audit(t,g,w,q,scales,h,s):
    # Reconstruct the intended donor for each recipient with the original, fixed assignment schedule.
    groups = t[["person","fold","y"]].groupby(g).first()
    b = {a: total(v.astype(float)-q["P"], g, w) for a,v in q.items()}
    rs = [a for a in q if a.startswith("R")]
    np.testing.assert_allclose(b["A"], 0, atol=2e-7, rtol=0)
    np.testing.assert_allclose(np.mean([q[a] for a in rs],0,dtype=float), q["A"], atol=4e-8, rtol=0)
    for v, block in groups.groupby("fold"):
        m = block.person.nunique()
        maps = balanced(m,len(rs),h,v,s)
        for y, part in block.groupby("y"):
            idx = part.index
            scale = scales[(scales.v==v)&(scales.y==y)].scale.item()
            np.testing.assert_allclose(b["V"][idx], b["E"][idx]*scale, atol=3e-7, rtol=0)
            np.testing.assert_allclose([b[a][idx] for a in rs], b["V"][idx][maps], atol=3e-7, rtol=0)
    y = t.y.to_numpy()
    ix = np.arange(len(y)), y
    max_log = 0
    # Non-target log ratios differ only by row and group-column offsets.
    for a in ["P","V",*rs]:
        np.testing.assert_array_equal(q[a][ix], q["E"][ix])
        assert q[a].min() > 0 and abs(q[a].sum(1,dtype=float)-1).max() < 2e-7
        l = np.log(q[a].astype(float) / q["E"])
        l -= l.sum(1,keepdims=True)/(l.shape[1]-1)
        l[ix] = 0
        max_log = max(max_log, abs(l-total(l,g,w)[g]).max())
    assert max_log < 1e-6
    norm = w/w.sum()
    p,a0 = prob(q["P"]),prob(q["A"])
    def kl(a,b):
        return norm @ (a*np.log(a/b)).sum(1)
    e = prob(q["E"])
    drift = kl(a0,p)
    # A and P have the same margins. Check both projection and mixture identities.
    assert abs(kl(a0,e)-drift-kl(p,e)) < 1e-7
    scatter = [kl(prob(q[a]),p)-kl(prob(q[a]),a0) for a in rs]
    assert abs(np.mean(scatter)-drift) < 1e-7
    return dict(retained=np.sqrt(scales.kept.sum()/scales.energy.sum()), odds_error=max_log,
                drift_kl=drift, drift_rms=np.sqrt(norm@((a0-p)**2).sum(1)))


def classify(panel,held,z):
    who, y = held.person.to_numpy(), held.y.to_numpy()
    act = np.arange(5) if PANELS[panel] == "WISDM" else np.array([2,2,0,1,4,3])
    shuffled = [a for a in z if a.startswith("R")]
    center = np.mean([z[a] for a in shuffled],axis=0,dtype=float)
    cz = log_softmax(center,1)
    nll = np.arange(len(y)), y
    k = []
    for a in shuffled:
        p = log_softmax(z[a].astype(float),1)
        k.append((np.exp(cz)*(cz-p)).sum(1))
    dispersion = np.mean(k,axis=0)
    assert dispersion.min() > -1e-12
    np.testing.assert_allclose(dispersion,cz[nll]-np.mean(
        [log_softmax(z[a].astype(float),1)[nll] for a in shuffled],axis=0), atol=1e-12)
    rows, change, correct = [], [], {}
    for a,p in {**z,"Z":center}.items():
        assert p.shape == (len(y),len(act)) and np.isfinite(p).all()
        pred = p.argmax(1)
        correct[a] = pred == y
        for u,n,f,loss,acc in scores(p,y,who):
            stairs = act[pred[(who==u)&(act[y]==2)]]
            rows.append([a,u,n,f,loss,acc,100*(stairs==2).mean(),100*(stairs==1).mean(),
                         100*(stairs==0).mean()])
    for pair in PAIRS:
        a,b = pair.split("-")
        for r in (shuffled if "R" in pair else [""]):
            x,y0 = correct[r if a=="R" else a], correct[r if b=="R" else b]
            change.append([pair,r,len(y),int((x&~y0).sum()),int((~x&y0).sum())])
    return rows, change


def panel_data(panel,root=OUT,groups=None):
    d,test = tables(panel)
    by, changes, objectives, checks, scales_all = [], [], [], [], []
    for h in FOLDS:
        train = d[d.fold!=h].reset_index(drop=True)
        if groups is not None:
            train["fold"] = train.person.map(groups[groups.h==h].set_index("person").v)
            assert not train.fold.isna().any() and h not in train.fold.to_numpy()
        valid = test[test.fold==h]
        assert set(train.person).isdisjoint(valid.person)
        for s in SEEDS:
            ids,q,seen,z,scales,rec = get_cell(panel,h,s,root)
            tag = dict(panel=panel,h=h,seed=s)
            t,g,w = appearances(train,ids)
            checks.append(dict(**tag,step=rec["step"],new=len(rec["new"]),error=rec["column_error"],
                               **audit(t,g,w,q,scales,h,s)))
            scales_all.append(scales.assign(**tag))
            wt = ce.weights(train.person.to_numpy(),train.y.to_numpy(),train.y.nunique())[ids].reshape(-1,96)
            wt = (wt/wt.sum(1)[:,None]).ravel()/len(wt)
            for item in contrast(t.y.to_numpy(),g,w,q,seen,"P",**tag):
                a = item["arm"]
                diff = prob(q[a])-prob(q["P"])
                dz = seen[a].astype(float)-seen["P"]
                bg = total(diff,g,wt)/np.bincount(g,wt)[:,None]
                item.update(batch_B=wt@((bg[g]*dz).sum(1)), batch_b2=np.mean((bg*bg).sum(1)))
                objectives.append(item)
            rows,events = classify(panel,valid,z)
            by.extend((panel,h,s,*r) for r in rows)
            changes.extend((panel,h,s,*r) for r in events)
    scores_all = pd.DataFrame(by,columns=["panel","h","seed","arm","person","n",*METRICS])
    events = pd.DataFrame(changes,columns="panel h seed pair draw n fixed harmed".split())
    assert not scores_all.duplicated([*INDEX,"arm"]).any()
    obj = pd.DataFrame(objectives)
    assert obj[np.logical_not(obj.arm=="A")].pure_W.abs().max()<1e-7
    v,r,diff = paired(obj)
    assert diff.b2.abs().max()<1e-7
    assert len(diff)==24 and len(events.h.unique())==4
    scores_all["branch"] = scores_all.arm.str.replace(r"^R\d+$","R",regex=True)
    cells = scores_all.groupby(["branch", *INDEX])[METRICS].mean()
    contrasts, people, deltas = [], [], {}
    for pair in PAIRS:
        a,b = pair.split("-")
        values = cells.loc[a]-cells.loc[b]
        assert len(values)==test.person.nunique()*len(SEEDS)
        deltas[pair] = values
        for metric in METRICS:
            contrasts.append(describe(values[metric],panel=panel,pair=pair,metric=metric))
        people.append(values.groupby("person").mean().reset_index().assign(panel=panel,pair=pair))
    np.testing.assert_allclose(sum(deltas[p] for p in PAIRS[1:5]),deltas["E-P"],atol=1e-10)
    np.testing.assert_allclose(deltas["R-Z"]+deltas["Z-A"],deltas["R-A"],atol=1e-10)
    if root==OUT:
        old = pd.read_csv(VIEWS/panel/"people.csv").query("pair == 'syncE-syncPG'").set_index("person")
        np.testing.assert_allclose(deltas["E-P"].F1.groupby("person").mean().sort_index(),
                                   old.F1.sort_index(),atol=1e-10)
    stats = events.groupby(["panel","pair","h","seed"])[["n","fixed","harmed"]].mean()
    stats["net"] = stats.fixed-stats.harmed
    perf = deltas["V-R"].groupby(["h","seed"]).mean().reset_index().assign(panel=panel)
    joint = diff.reset_index().merge(perf,on=["panel","h","seed"],validate="1:1")
    joint = joint.merge(stats.xs("V-R",level="pair").reset_index(),on=["panel","h","seed"],validate="1:1")
    for frame,key in [(scores_all,"scores.csv.gz"), (events,"events.csv"), (obj,"response.csv"),
                      (pd.DataFrame(contrasts),"contrasts.csv"), (pd.concat(people),"people.csv"),
                      (joint,"joint.csv"), (stats.reset_index(),"changes.csv"),
                      (pd.DataFrame(checks),"checks.csv"),(pd.concat(scales_all),"scales.csv"),
                      (cells.groupby("branch").mean().reset_index().assign(panel=panel),"levels.csv")]:
        frame.to_csv(root/panel/key,index=False)
    print(panel, "checked", len(checks), "cells", flush=True)


def combine(root, panels):
    if all((root/panel/"joint.csv").exists() for panel in panels):
        for file in ("checks","changes","contrasts","people","joint","levels","response","scales"):
            all_data = pd.concat([pd.read_csv(root/panel/(file+".csv")) for panel in panels])
            all_data.to_csv(root/(file+".csv"),index=False)


if __name__ == "__main__":
    for panel in sys.argv[1:] or PANELS:
        panel_data(panel)
    combine(OUT, PANELS)
