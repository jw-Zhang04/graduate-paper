"""Nested subject validation, deterministic selection, then paired external fits."""
from itertools import combinations
from time import perf_counter
import sys
from common import HERE, M
from common import np, pd, torch, base, tc, ce, forest, load, SEEDS_IN, SEEDS, FOLDS, DS, STEPS
from methods import CONFIG, GRID, fit_cell

VAL, OUT = HERE/"validation", HERE/"outer"
INDEX = ["ds","h","a","b","v","person","seed","steps"]


def macro(y,p,k):
    mat = np.bincount(k*y+p,minlength=k*k).reshape(k,k)
    d = mat.sum(0)+mat.sum(1)
    assert (mat.sum(1)>0).all()
    return (200*mat.diagonal()/d).mean()


def inner(ds):
    tic = perf_counter()
    d,raw,x,ev,test = load(ds)
    features = ce.train.teacher_features(raw)
    teachers = {v:forest(d[d.fold==v],features[d.fold==v]) for v in FOLDS}
    k = d.y.nunique()
    for a,b in combinations(FOLDS,2):
        path = VAL/f"{ds}_{a}{b}.csv.gz"
        if path.exists() and (VAL/f"{ds}_{a}{b}_audit.csv").exists():
            continue
        key = 20+10*a+b
        keep = d.fold.isin([a,b]).to_numpy()
        t = d[keep].reset_index(drop=True)
        sel = ~ev.fold.isin([a,b]).to_numpy()
        v = ev[sel].reset_index(drop=True)
        assert set(t.person).isdisjoint(v.person)
        # eval() is pointwise. Training cases are only scored for diagnostics.
        train = x[keep]
        query = torch.cat((test[sel],train)).cuda()
        owner = tc.groups(t,features[keep,:32],DS.index(ds))["Signal"]
        vi = [(p,ix,v.fold.iat[ix[0]]) for p,ix in v.groupby("person").indices.items()]
        ti = list(t.groupby("person").indices.values())
        vy,ty = v.y.to_numpy(),t.y.to_numpy()
        rows,checks = [],[]
        for seed in SEEDS_IN:
            sched = tc.streams(train,key,seed,600,k)
            e = tc.supervise(t,raw[keep],{a:teachers[b],b:teachers[a]},key,seed,sched)
            wanted = {c:set(STEPS) for c in CONFIG}
            done = set()
            def save(c,n,z):
                assert (c,n) not in done and n in wanted[c]
                done.add((c,n))
                pred = z.argmax(1)
                pv,pt = pred[:len(v)],pred[len(v):]
                fit = np.mean([macro(ty[ix],pt[ix],k) for ix in ti])
                for p,ix,fold in vi:
                    h, = set(FOLDS)-{a,b,fold}
                    rows.append((ds,h,a,b,fold,p,seed,n,c,macro(vy[ix],pv[ix],k),fit))
            audit = fit_cell(train,t,query,key,seed,owner,sched,e,wanted,save,
                             check=(a,b,seed)==(0,1,SEEDS_IN[0]))
            assert len(done)==len(CONFIG)*len(STEPS)
            checks.extend(dict(ds=ds,a=a,b=b,seed=seed,**u) for u in audit)
            print("inner",ds,a,b,seed,len(done),round(perf_counter()-tic,1),flush=True)
        table = pd.DataFrame(rows,columns=INDEX+["config","F1","train_F1"])
        table.to_csv(path,index=False,compression={"method":"gzip","mtime":0})
        pd.DataFrame(checks).to_csv(VAL/f"{ds}_{a}{b}_audit.csv",index=False)


def choose(ds):
    src = pd.concat([pd.read_csv(VAL/f"{ds}_{a}{b}.csv.gz")
                     for a,b in combinations(FOLDS,2)],ignore_index=True)
    persons = pd.read_csv(M/"folds.csv").query("ds==@ds").set_index("person")
    assert len(src)==len(persons)*3*len(SEEDS_IN)*len(STEPS)*len(CONFIG)
    assert not src.duplicated(INDEX+["config"]).any()
    assert src.person.map(persons.fold).eq(src.v).all()
    assert (np.sort(src[["a","b","v","h"]],axis=1)==np.arange(4)).all()
    assert src.F1.between(0,100).all() and src.train_F1.between(0,100).all()
    # Independent reproduction of the former LS-only scheduler on the new inner runs.
    orig = pd.read_csv(M/"validation.csv.gz").query("ds==@ds").set_index(INDEX).sort_index()
    replay = src[src.config=="LS10_0"].set_index(INDEX).sort_index()
    pd.testing.assert_index_equal(orig.index,replay.index)
    np.testing.assert_allclose(replay.F1,orig.F1,rtol=0,atol=1e-7)
    stats = src.groupby(["h","config","steps"],as_index=False)[["F1","train_F1"]].mean()
    stats["ds"] = ds
    stats["arm"] = stats.config.map(lambda c:CONFIG[c][0])
    stats["value"] = stats.config.map(lambda c:CONFIG[c][1])
    stats["rank"] = stats.config.map(lambda c:GRID[CONFIG[c][0]].index(CONFIG[c][1]))
    stats = stats.sort_values(["h","arm","F1","steps","rank"],ascending=[True,True,False,True,True])
    assert len(stats)==len(FOLDS)*len(CONFIG)*len(STEPS)
    selected = pd.concat([s.drop_duplicates(["h","arm"]).assign(mode=name)
                          for name,s in (("tuned",stats),("step",stats[stats["rank"]==0]))])
    assert len(selected)==2*len(GRID)*len(FOLDS)
    ls = selected.query("mode=='tuned' and arm=='LS10'").sort_values("h")
    frozen = pd.read_csv(M/"steps.csv").query("ds==@ds").sort_values("h")
    np.testing.assert_array_equal(ls.steps,frozen.steps)
    stats.to_csv(VAL/f"{ds}_candidates.csv",index=False)
    selected.to_csv(VAL/f"{ds}_locked.csv",index=False)
    print("locked",ds,len(selected),flush=True)
    return selected


def ident(h,seed,c,n):
    return f"fold{h}_{seed}_{c}_{n}"


def outer(ds):
    tic = perf_counter()
    plan = pd.read_csv(VAL/f"{ds}_locked.csv")
    d,raw,x,ev,test = load(ds)
    features = ce.train.teacher_features(raw)[:,:32]
    models = tc.teachers(d,raw)
    k = d.y.nunique()
    for h in FOLDS:
        path = OUT/f"{ds}_{h}.npz"
        audit_path = OUT/f"{ds}_{h}.csv"
        if path.exists() and audit_path.exists():
            continue
        keep,held = (d.fold!=h).to_numpy(),(ev.fold==h).to_numpy()
        t = d[keep].reset_index(drop=True)
        assert set(t.person).isdisjoint(ev.person[held])
        pool = {v:models[h,v] for v in FOLDS if v!=h}
        owner = tc.groups(t,features[keep],DS.index(ds))["Signal"]
        query,train = test[held].cuda(),x[keep]
        req = plan[plan.h==h].groupby("config").steps.agg(set).to_dict()
        scores,checks = {},[]
        for seed in SEEDS:
            sched = tc.streams(train,h,seed,600,k)
            e = tc.supervise(t,raw[keep],pool,h,seed,sched)
            def save(c,n,z):
                key = ident(h,seed,c,n)
                assert key not in scores and n in req[c] and z.shape==(held.sum(),k)
                scores[key] = z
            audit = fit_cell(train,t,query,h,seed,owner,sched,e,req,save)
            checks.extend(dict(ds=ds,h=h,seed=seed,**u) for u in audit)
            print("outer",ds,h,seed,round(perf_counter()-tic,1),flush=True)
        assert len(scores)==len(SEEDS)*sum(map(len,req.values()))
        np.savez_compressed(path,**scores)
        pd.DataFrame(checks).to_csv(audit_path,index=False)


if __name__=="__main__":
    mode = sys.argv[1]
    assert mode in ("inner","choose","outer","both")
    datasets = sys.argv[2:] or DS
    VAL.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)
    base.setup()
    print(torch.__version__,torch.cuda.get_device_name(),len(CONFIG),flush=True)
    with torch.cuda.stream(torch.cuda.Stream()):
        if mode in ("inner","both","choose"):
            for dataset in datasets:
                if mode!="choose":
                    inner(dataset)
                choose(dataset)
        if mode in ("outer","both"):
            for dataset in datasets:
                outer(dataset)
    torch.cuda.synchronize()
