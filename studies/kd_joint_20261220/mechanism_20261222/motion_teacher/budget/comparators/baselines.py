"""Uniform label smoothing and coefficient-matched DKD on the paired training streams."""
import sys
from pathlib import Path
from time import perf_counter
from tempfile import TemporaryDirectory
from subprocess import run

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from extend import (ARCHIVE, OLD, ROOT, FOLDS, INNER, SEEDS, POINTS, LATE, KEY, inputs, ce, res,
                    extend, streams, solve, predict, Student, metric, select, loss, quarter, combinations,
                    pd, np, torch)
from torch.nn import functional as F

ARMS = ["LS10","DKD25","DKD50"]
STEPS = POINTS+LATE


def smooth(tag,z,i,y,w,q):
    return loss("LS10",z,i,y,w,q)


def objective(lam,beta):
    def criterion(tag,z,i,y,w,q):
        target,labels = q[tag][i],y[i]
        mask = labels[:,None]==torch.arange(z.shape[1],device=z.device)
        other = target.masked_fill(mask,0)
        r = other.sum(1)
        kd = -(target*F.log_softmax(z/2,1)).sum(1)
        conditional = -(other*F.log_softmax((z/2).masked_fill(mask,-1000),1)).sum(1)/r
        # The ordinary KD term already includes r times the conditional loss.
        soft = kd + (beta-r)*conditional
        value = (1-lam)*F.cross_entropy(z,labels,reduction="none")+4*lam*soft
        return (w[i]*value).sum()/w[i].sum(),None
    return criterion


def check(k=6):
    rng = torch.Generator().manual_seed(2230)
    for dtype,atol in [(torch.float64,1e-12),(torch.float32,2e-6)]:
        rand = lambda *dims:torch.randn(dims,generator=rng,dtype=dtype)
        z = rand(96,k).requires_grad_()
        y = torch.arange(96)%k
        q = (2*rand(96,k)).softmax(1)
        w = rand(96).exp()
        i = torch.arange(96)
        mask = y[:,None]==torch.arange(k)
        p = (z/2).softmax(1)
        def binary(t):
            return torch.stack((t[mask],t[~mask].reshape(96,k-1).sum(1)),1)
        tq = binary(q)
        r = tq[:,1]
        A = F.kl_div(binary(p).log(),tq,reduction="none").sum(1)
        B = F.kl_div((z[~mask].reshape(96,k-1)/2).log_softmax(1),
                     q[~mask].reshape(96,k-1)/r[:,None],reduction="none").sum(1)
        hard = F.cross_entropy(z,y,reduction="none")
        avg = lambda a:(w*a).sum()/w.sum()
        grad = lambda obj:torch.autograd.grad(obj,z,retain_graph=True)[0]
        same = lambda x,v:torch.testing.assert_close(grad(x),grad(v),rtol=0,atol=atol)
        for lam in (.25,.50):
            full = avg((1-lam)*hard+4*lam*F.kl_div(p.log(),q,reduction="none").sum(1))
            raw = avg((1-lam)*hard+4*lam*(A+r*B))
            same(full,raw)
            production = quarter if lam==.25 else loss
            same(raw,production("G2",z,i,y,w,{"G2":q})[0])
            same(full,objective(lam,r)("test",z,i,y,w,{"test":q})[0])
            beta = float(avg(r))
            decoupled = avg((1-lam)*hard+4*lam*(A+beta*B))
            same(decoupled,objective(lam,beta)("test",z,i,y,w,{"test":q})[0])
            assert (grad(decoupled)-grad(full)).norm()>1e-4
        ls = F.cross_entropy(z,.9*mask.to(dtype)+.1/k,reduction="none")
        same(avg(ls),smooth("CE",z,i,y,w,{})[0])
    print(k,"classes: LS and both DKD weights agree with independent KL/CE gradients",flush=True)


def coefficient(t,ids,e):
    y = t.y.to_numpy()
    r = np.where(y[ids,None]==np.arange(e.shape[1]),0.,e).sum(1,dtype=float)
    assert r.min()>0
    w = ce.weights(t.person.to_numpy(),y,e.shape[1])[ids].reshape(-1,96)
    mass = (w*r.reshape(-1,96)).sum(1)/w.sum(1)
    beta = float(np.float32(mass.mean()))
    means = np.array([mass[:n].mean() for n in STEPS])
    assert abs(means[-1]-beta)<1e-7
    return beta,pd.DataFrame(dict(step=STEPS,beta=beta,prefix_mean=means,delta=beta-means))


def cell(t,ref,query,raw,nets,tag,s,archive,first):
    schedule = streams(ref,tag,s,1200,6)
    schedule[1][-1][600:] = .0003
    ids,e,err = extend(t,raw,nets,tag,s,schedule,archive)
    output,summary = train_controls(t,ref,query,tag,s,schedule,ids,e,first)
    return output,summary.assign(view_error=err)


def train_controls(t,ref,query,tag,s,schedule,ids,e,first):
    initial,items,state = schedule
    beta,summary = coefficient(t,ids,e)
    net = Student("motion",e.shape[1]).cuda()
    output = {}
    for n in (300,900,1200):
        sub = initial,[v[:n] for v in items],state
        for arm in ARMS:
            mid = {}
            ls = arm=="LS10"
            objective_fn = smooth if ls else objective(int(arm[-2:])/100,beta)
            label = "CE" if ls else arm
            labels = {label:None if ls else e[:n*96]}
            verify = first and n==300
            weights,pred,_,audit = solve(ref,t,query,tag,s,n,labels,verify,presentations=sub,
                                         midpoint=mid,criterion=objective_fn)
            if verify:
                assert audit["matches_eager"]
                summary.loc[summary.step==n,arm+"_gradient"] = audit["relative_grad_error"]
            net.load_state_dict(mid[label])
            assert net.conv[1].num_batches_tracked.item()==n//2
            output[arm,n//2] = predict(net,query)
            output[arm,n] = pred[label]
    return output,summary


def results(part):
    df = pd.read_csv(HERE/(part+".csv.gz"),float_precision="round_trip")
    per = 54 if part=="inner" else 36
    assert len(df)==4*len(ARMS)*len(STEPS)*per
    assert set(df.arm)==set(ARMS) and set(df.step)==set(STEPS)
    assert not df.duplicated([*KEY,"person","seed"]).any()
    assert df.groupby(KEY).size().eq(per).all()
    assert set(df.seed)==set(INNER if part=="inner" else SEEDS)
    assert np.isfinite(df[["F1","NLL"]]).all().all()
    return df


def lock(save=False):
    val = results("inner")
    assert val.groupby(KEY).person.nunique().eq(18).all()
    win = select(val)
    file = HERE/"selected.csv"
    if save:
        val.groupby(KEY)[["F1","NLL"]].mean().to_csv(HERE/"validation.csv")
        if not file.exists():
            win.to_csv(file)
        print(win.unstack(),flush=True)
    pd.testing.assert_series_equal(win,pd.read_csv(file).set_index(["h","arm"]).step)
    return win


def fit(part,data):
    start = perf_counter()
    outer = part=="outer"
    seeds = SEEDS if outer else INNER
    d,signals,six,test,queries = data
    rows,checks,decisions = [],[],{}
    with TemporaryDirectory(dir=HERE) as temp:
        run(["tar","-xf",str(ARCHIVE),"-C",temp,"--strip-components=6",
             (OLD.relative_to(ROOT)/part/"*.npz").as_posix()],check=True)
        for held in combinations(FOLDS,1 if outer else 2):
            tag = held[0] if outer else 10+10*held[0]+held[1]
            name = "".join(map(str,held))
            mask = ~d.fold.isin(held).to_numpy()
            val = test.fold.isin(held).to_numpy()
            t = d[mask].reset_index(drop=True)
            ref,query = signals[mask],queries[val].cuda()
            heldout = test[val].reset_index(drop=True)
            assert set(t.person)==set(test[~val].person) and set(t.person).isdisjoint(heldout.person)
            nets = {v:res.ensemble(d,tuple(sorted((*held,v)))) for v in FOLDS if v not in held}
            for s in seeds:
                stem = f"fold{name}_{s}"
                with np.load(Path(temp)/(stem+".npz")) as archive:
                    z,audit = cell(t,ref,query,six[mask],nets,tag,s,archive,not checks)
                checks.append(audit.assign(held=name,seed=s))
                for (arm,n),logits in z.items():
                    for h in held:
                        v = h if outer else next(i for i in held if i!=h)
                        keep = heldout.fold==v
                        for row in metric(heldout[keep],logits[keep],h,v,arm):
                            rows.append(dict(**row,seed=s,step=n,split="test" if outer else "validation"))
                    if outer:
                        decisions[f"{stem}_{arm}_{n}"] = logits.argmax(1).astype("uint8")
                print(part,stem,round(perf_counter()-start,1),flush=True)
    if outer:
        np.savez_compressed(HERE/"decisions.npz",**decisions)
    pd.concat(checks).to_csv(HERE/(part+"_checks.csv"),index=False)
    pd.DataFrame(rows).to_csv(HERE/(part+".csv.gz"),index=False)


if __name__=="__main__":
    check()
    if sys.argv[1:]==["check"]:
        sys.exit(0)
    assert not sys.argv[1:]
    res.setup()
    d,x,six,test,ev,_ = inputs("MOT")
    def norm(t,x):
        return torch.from_numpy(ce.worker_args(t.assign(**{"eval":False}),x,{})[0])
    data = d,norm(d,x),six,test,norm(test,ev)
    with torch.cuda.stream(torch.cuda.Stream()):
        for part in ("inner","outer"):
            if not (HERE/(part+".csv.gz")).exists():
                fit(part,data)
            if part=="inner":
                lock(save=True)
    torch.cuda.synchronize()
