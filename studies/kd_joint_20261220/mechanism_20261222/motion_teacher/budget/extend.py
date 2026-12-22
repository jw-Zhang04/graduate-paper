"""Extend the original MotionSense student trajectories. Run with project Python -B."""
from pathlib import Path
from subprocess import run
from tempfile import TemporaryDirectory
from time import perf_counter
import sys

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "choice"
ROOT = HERE.parents[4]
ARCHIVE = ROOT / "archives/HAR_20261222_local/experiment_data/mechanism_motion_teacher_slim.tar.zst"
sys.path.insert(0, str(OLD))
from inner import FOLDS, INNER, SEEDS, POINTS, res, inputs, torch, pd, np, ce, combinations
from choose import locked
from choice.train import quarter
from allocation import streams, appearances, solve
from train_pairs import transformed, projection
from fit import Student, predict, loss
from quality import metric

ARMS = ["CE", "deepE25", "deepP25", "deepE50", "deepP50"]
LATE = (900, 1200)
KEY = ["h", "arm", "step"]
torch.set_num_threads(1)


def old_scores(part):
    d = pd.read_csv(OLD / part / "scores.csv.gz", float_precision="round_trip")
    return d[d.arm.isin(ARMS)]


def read(part):
    a = old_scores(part)
    b = pd.read_csv(HERE/part/"scores.csv.gz", float_precision="round_trip")
    assert set(b.step) == set(LATE) and set(b.arm) == set(ARMS)
    d = pd.concat([a, b], ignore_index=True)
    units = [*KEY,"person","seed"]
    assert not d.duplicated(units).any()
    sizes = d.groupby([*KEY,"split"]).size().unstack()
    expected = {"fit":108, "test":36} if part == "outer" else {"validation":54}
    assert len(sizes)==4*len(ARMS)*6 and sizes.eq(pd.Series(expected)).all().all()
    assert np.isfinite(d[["F1","NLL"]]).all().all()
    return d


def select(val):
    assert set(val.split)=={"validation"} and (val.h!=val.v).all()
    curve = val.groupby(KEY,as_index=False)[["F1","NLL"]].mean()
    return curve.sort_values(["F1","NLL","step"],ascending=[False,True,True]).drop_duplicates(
        ["h","arm"]).set_index(["h","arm"]).step.sort_index()


def lock(save=False):
    val = read("inner")
    assert val.groupby(KEY).person.nunique().eq(18).all()
    previous = locked()
    old = select(val[val.step<=600])
    pd.testing.assert_series_equal(old,previous.loc[old.index])
    win = select(val)
    name = HERE/"selected.csv"
    if save:
        val.groupby(KEY)[["F1","NLL"]].mean().to_csv(HERE/"validation.csv")
        if not name.exists():
            win.to_csv(name)
        print(win.unstack().to_string(), flush=True)
    pd.testing.assert_series_equal(win, pd.read_csv(name).set_index(["h","arm"]).step)
    return win


def extend(t,raw,nets,tag,s,schedule,archive):
    ids,six,err = transformed(raw,tag,s,schedule)
    pivot = 600*96
    e = np.full((len(ids),6),np.nan,dtype="float32")
    np.testing.assert_array_equal(ids[:pivot],archive["ids"])
    e[:pivot] = archive["deep"]
    score_fold = t.fold.to_numpy()[ids]
    with torch.backends.cudnn.flags(enabled=True,deterministic=True,allow_tf32=True):
        for v,models in nets.items():
            ix = pivot + np.flatnonzero(score_fold[pivot:]==v)
            x = res.tensor(six[ix])
            e[ix] = res.soften([res.predict(m,x) for m in models])
    assert e.min()>0 and abs(e.sum(1,dtype=float)-1).max()<2e-7
    return ids,e,err


def train_cell(t,ref,query,raw,nets,tag,s,archive,first):
    schedule = streams(ref,tag,s,1200,6)
    init,items,rng = schedule
    # Preserve the original prefix and avoid cycling the cosine schedule back up.
    items[-1][600:] = .0003
    ids,e,err = extend(t,raw,nets,tag,s,schedule,archive)
    mid,states,z,checks = {},{},{},[]
    for n in (600,*LATE):
        use = slice(0,n*96)
        pres,_,w = appearances(t,ids[use])
        p,gap = projection(pres,e[use],w)
        if n==600:
            original = p
            if not first:
                continue
        shift = abs(p[:len(original)]-original).sum(1,dtype=float)*.5
        checks.append(dict(step=n,view_error=err,column_error=gap,TV_mean=shift.mean(),
                           TV_max=shift.max(),changed=(shift>0).sum(),passes=n*96/len(t)))
        sub = init,[v[:n] for v in items],rng
        for weight,criterion in [("",loss),("25",quarter),("50",loss)]:
            if n==600 and not weight:
                continue
            labels = {"CE":None} if not weight else {"deepE"+weight:e[use],"deepP"+weight:p}
            if n==600:
                del labels["deepE"+weight]
            a,b,_,_ = solve(ref,t,query,tag,s,n,labels,presentations=sub,
                            midpoint=mid if n==1200 else None,criterion=criterion)
            for arm in labels:
                if n==600:
                    np.testing.assert_array_equal(b[arm],archive[arm+"_600"])
                else:
                    states[arm,n],z[arm,n] = a[arm],b[arm]
    net = Student("motion",6).cuda()
    for arm in ("CE","deepE25","deepE50"):
        net.load_state_dict(mid[arm])
        np.testing.assert_array_equal(predict(net,query),archive[arm+"_600"])
    return states,z,pd.DataFrame(checks)


def collect(part,stage):
    out = HERE/part
    cells = sorted(stage.glob("fold*.csv.gz"))
    assert len(cells)==(24 if part=="outer" else 18)
    stems = [f.name.removesuffix(".csv.gz") for f in cells]
    checks = [pd.read_csv(stage/(s+".checks.csv"),dtype={"held":str},float_precision="round_trip") for s in stems]
    pd.concat(checks).to_csv(out/"checks.csv",index=False)
    if part=="outer":
        decisions = {}
        for stem in stems:
            with np.load(stage/(stem+".npz")) as z:
                decisions.update({stem+"_"+k:z[k] for k in z.files})
        np.savez_compressed(out/"decisions.npz",**decisions)
    pd.concat([pd.read_csv(f,float_precision="round_trip") for f in cells]).to_csv(out/"scores.csv.gz",index=False)


def fit(part,temp):
    start = perf_counter()
    outer = part=="outer"
    out = HERE/part
    out.mkdir(exist_ok=True)
    if (out/"scores.csv.gz").exists():
        return
    stage = Path(temp)/"cells"
    stage.mkdir()
    seeds = SEEDS if outer else INNER
    d,x,six,test,ev,_ = inputs("MOT")
    def norm(t,x):
        return torch.from_numpy(ce.worker_args(t.assign(**{"eval":False}),x,{})[0])
    signals,queries = norm(d,x),norm(test,ev)
    run(["tar","-xf",str(ARCHIVE),"-C",temp,"--strip-components=6",
         (OLD.relative_to(ROOT)/part/"*.npz").as_posix()],check=True)
    for held in combinations(FOLDS,1 if outer else 2):
        tag = held[0] if outer else 10+10*held[0]+held[1]
        name = "".join(map(str,held))
        mask = ~d.fold.isin(held).to_numpy()
        val = test.fold.isin(held).to_numpy()
        t = d[mask].reset_index(drop=True)
        ref,query = signals[mask],queries[val].cuda()
        assert set(t.person)==set(test[~val].person) and set(t.person).isdisjoint(test[val].person)
        nets = {v:res.ensemble(d,tuple(sorted((*held,v)))) for v in FOLDS if v not in held}
        if outer:
            seen = queries[~val].cuda()
            net = Student("motion",6).cuda()
        for s in seeds:
            stem = f"fold{name}_{s}"
            file = stage/(stem+".csv.gz")
            first = s==seeds[0] and held==((0,) if outer else (0,1))
            with np.load(Path(temp)/(stem+".npz")) as archive:
                states,z,checks = train_cell(t,ref,query,six[mask],nets,tag,s,archive,first)
            rows = []
            for (arm,n),logits in z.items():
                for h in held:
                    v = h if outer else next(i for i in held if i!=h)
                    keep = test[val].fold==v
                    for row in metric(test[val][keep],logits[keep],h,v,arm):
                        rows.append(dict(**row,seed=s,step=n,split="test" if outer else "validation"))
                if outer:
                    net.load_state_dict(states[arm,n])
                    for row in metric(test[~val],predict(net,seen),held[0],-1,arm):
                        rows.append(dict(**row,seed=s,step=n,split="fit"))
            if outer:
                np.savez_compressed(stage/(stem+".npz"),**{f"{a}_{n}":v.argmax(1).astype("uint8") for (a,n),v in z.items()})
            checks.assign(held=name,seed=s).to_csv(stage/(stem+".checks.csv"),index=False)
            pd.DataFrame(rows).to_csv(file,index=False)
            print(part,stem,round(perf_counter()-start,1),flush=True)
    collect(part,stage)


if __name__=="__main__":
    res.setup()
    print(torch.__version__,torch.cuda.get_device_name(),flush=True)
    with torch.cuda.stream(torch.cuda.Stream()):
        for part in ("inner","outer"):
            with TemporaryDirectory(dir=HERE) as temp:
                fit(part,temp)
            if part=="inner":
                lock(save=True)
    torch.cuda.synchronize()
