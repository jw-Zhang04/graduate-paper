"""Redraw only the scoring groups inside each fixed outer fold; re-fit all tree scores."""
from pathlib import Path
from time import perf_counter
import json
import sys

DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(DIR.parent))
from allocation import (FOLDS, SEEDS, VIEWS, ce, np, pd, torch, inputs, steps, streams, solve,
                        appearances, allocate)
from train_pairs import transformed, projection
from fit_allocation import setup
from measure import panel_data, combine

PANELS = ("KU","MOT","WISDM")
DEST = DIR / "results"


def redraw(t,h):
    people = t.groupby("person").fold.first().rename("old").reset_index()
    rng = np.random.default_rng([20261222,194,h,len(people)])
    old = people.old.to_numpy()
    for _ in range(100000):
        new = rng.permutation(old)
        if all(np.ptp([((old==v)&(new==j)).sum() for j in np.unique(old)]) <= 1
               for v in np.unique(old)):
            assert np.array_equal(np.sort(old),np.sort(new))
            return people.assign(h=h,v=new)
    raise ArithmeticError("did not obtain a balanced table")


def forests(t,six,held):
    features = ce.train.teacher_features(six)
    assert set(t.person).isdisjoint(held.person)
    models,records = {},[]
    for v,part in t.groupby("fold"):
        fit = t.fold != v
        people = set(t.person[fit])
        assert people.isdisjoint(part.person)
        clf = ce.train.ExtraTreesClassifier(n_estimators=128,min_samples_leaf=5,criterion="entropy",
                         max_features="sqrt",class_weight="balanced",random_state=7201)
        models[v] = clf.fit(features[fit],t.y.to_numpy()[fit])
        np.testing.assert_array_equal(clf.classes_,np.arange(t.y.nunique()))
        def ids(u):
            return " ".join(map(str,sorted(set(u))))
        records.append(dict(h=held.fold.iloc[0],v=v,teacher=ids(people),score=ids(part.person),
                            outer=ids(held.person),n=int(fit.sum())))
    return models,records


def labels(models,views,t,w):
    q = np.full((len(t),t.y.nunique()),np.nan,dtype="float32")
    for v,block in t.groupby("fold"):
        p = models[v].predict_proba(ce.train.teacher_features(views[block.index]))
        q[block.index] = ce.train.soften(p.astype("float32"))
    assert np.isfinite(q).all() and q.min()>0
    p,err = projection(t,q,w)
    return q,p,err


def execute(panel,phase):
    root = DEST/panel
    root.mkdir(exist_ok=True,parents=True)
    if phase=="measure":
        panel_data(panel,DEST,pd.read_csv(root/"groups.csv"))
        return
    start = perf_counter()
    d,x,raw,test,ev,_ = inputs(panel)
    def tensor(df,a):
        return torch.from_numpy(ce.worker_args(df.assign(**{"eval":False}),a,{})[0])
    signal,evaluation = tensor(d,x),tensor(test,ev)
    groups,ledger,checks = [],[],[]
    for h in FOLDS:
        i,j = d.fold.to_numpy()!=h,test.fold.to_numpy()==h
        train = d[i].reset_index(drop=True)
        plan = redraw(train,h)
        groups.append(plan)
        t = train.assign(fold=train.person.map(plan.set_index("person").v))
        if phase=="prepare":
            forest,records = forests(t,raw[i],test[j])
            ledger.extend(records)
            if h==0:
                old_forest,_ = forests(train,raw[i],test[j])
        else:
            saved = pd.read_csv(root/"groups.csv")
            pd.testing.assert_frame_equal(plan,saved[saved.h==h].reset_index(drop=True),check_dtype=False)
        ref,query = signal[i],evaluation[j].cuda()
        n = steps(panel,h)
        for s in SEEDS:
            key = root/f"fold{h}_{s}"
            marker = key.with_suffix(".json")
            cache = key.with_suffix(".targets.npz")
            first = h==0 and s==SEEDS[0]
            if phase=="train" and marker.exists():
                assert all(key.with_suffix(ext).is_file() for ext in (".pt",".npz",".csv"))
                continue
            schedule = streams(ref,h,s,n,t.y.nunique())
            rows = schedule[1][0].cpu().numpy().ravel()
            present,g,w = appearances(t,rows)
            with np.load(VIEWS/panel/(key.name+".npz")) as old:
                np.testing.assert_array_equal(rows,old["ids"])
                if phase=="prepare":
                    ids,aug,view_error = transformed(raw[i],h,s,schedule)
                    np.testing.assert_array_equal(ids,rows)
                    if first:
                        q0,p0,_ = labels(old_forest,aug,train.iloc[rows].reset_index(drop=True),w)
                        np.testing.assert_array_equal(q0,old["q_syncE"])
                        np.testing.assert_array_equal(p0,old["q_syncPG"])
                    e,p,err = labels(forest,aug,present,w)
                    checks.append(dict(h=h,seed=s,view_error=view_error,column_error=err,recheck=first))
                    np.savez(cache,ids=rows,E=e,P=p)
                else:
                    with np.load(cache) as f:
                        np.testing.assert_array_equal(rows,f["ids"])
                        q,scales,err = allocate(present,g,w,f["E"],f["P"],h,s)
                    states,z,seen,audit = solve(ref,t,query,h,s,n,{"oldP":old["q_syncPG"],**q},
                                                first,presentations=schedule)
                    np.testing.assert_array_equal(z["oldP"],old["syncPG"])
                    np.testing.assert_array_equal(seen["oldP"],old["train_syncPG"])
                    scales.to_csv(key.with_suffix(".csv"),index=False)
                    torch.save({a:states[a] for a in q},key.with_suffix(".pt"))
                    np.savez(key.with_suffix(".npz"),ids=rows,**{a:z[a] for a in q},
                            **{"train_"+a:seen[a] for a in q},**{"q_"+a:q[a] for a in q})
                    rec = dict(panel=panel,h=h,seed=s,step=n,new=list(q),replayed=True,column_error=err,
                               gpu=torch.cuda.get_device_name(),torch=torch.__version__,cuda=torch.version.cuda,
                               **audit)
                    marker.write_text(json.dumps(rec,indent=2)+"\n")
            print(phase,panel,h,s,round(perf_counter()-start,1),flush=True)
    if phase=="prepare":
        pd.concat(groups).to_csv(root/"groups.csv",index=False)
        pd.DataFrame(ledger).to_csv(root/"teachers.csv",index=False)
        pd.DataFrame(checks).to_csv(root/"projection.csv",index=False)


if __name__=="__main__":
    phase = sys.argv[1]
    assert phase in ("prepare","train","measure")
    if phase=="measure":
        for panel in sys.argv[2:] or PANELS:
            execute(panel,phase)
        combine(DEST,PANELS)
    else:
        setup()
        with torch.cuda.stream(torch.cuda.Stream()):
            for panel in sys.argv[2:] or PANELS:
                execute(panel,phase)
        torch.cuda.synchronize()
