"""Check teacher provenance, loss gradients and archived models independently of fitting the students."""
from tempfile import TemporaryDirectory
from pathlib import Path
from replay_training import (OUT, DEST, FOLDS, ce, Student, inputs, steps, teacher_dir, logits, scores,
                             objective, supervision, np, pd, torch, F)
from verify_choices import verify
from cohorts import DS, build_targets
from model import load
import wisdm_reference
from sklearn.metrics import f1_score

ARMS = ("CE","E2","PG2","G2","U2")


def check_loss():
    torch.manual_seed(9101)
    net = Student("motion",6)
    x = torch.randn(96,3,100)
    assert net.drop.p==.15 and not torch.equal(net(x),net(x))
    stats = [b.clone() for b in net.buffers()]
    np.testing.assert_array_equal(logits(net,x),logits(net,x))
    assert net.training and all(torch.equal(a,b) for a,b in zip(stats,net.buffers()))
    # Compare against the analytical gradient, independent of the training cross entropy.
    p = torch.rand(96,6,dtype=torch.double)
    p /= p.sum(1,keepdim=True)
    q = {"E1":p,"E2":torch.softmax(p.log()/2,1)}
    np.testing.assert_allclose(ce.train.soften(p.numpy()),q["E2"],atol=1e-12,rtol=0)
    z = torch.randn_like(p,requires_grad=True)
    i,y,w = torch.randperm(96),torch.randint(6,(96,)),torch.rand(96)
    for tag,t,a in [("E1",1,.25),("E2",2,.5),("T1a50",1,.5),("T2a25",2,.25)]:
        target = q["E"+str(t)][i]
        val = objective(tag,z,i,y,w,q)
        grad = torch.autograd.grad(val,z)[0]
        hard = z.softmax(1)-F.one_hot(y[i],6)
        soft = t*((z/t).softmax(1)-target)
        torch.testing.assert_close(grad,((1-a)*hard+a*soft)*(w[i]/w[i].sum())[:,None],
                                   atol=1e-9,rtol=0)
    print("Dropout, BN and four analytical gradients matched",flush=True)


def metric(d,pred):
    return np.mean([100*f1_score(g.y,pred[g.index],average="macro")
                    for _,g in d.reset_index(drop=True).groupby("person")])


def motion_stops(d,test,arr):
    old = OUT.parents[1]/"motion_kd/results"
    val = pd.read_csv(old/"inner.csv.gz")
    assert val.h.ne(val.v).all()
    curve = val.groupby(["h","arm","step"],as_index=False).nll.mean()
    best = curve[curve.step*96>=len(d)].sort_values(["nll","step"]).drop_duplicates(["h","arm"])
    stop = best.pivot(index="h",columns="arm",values="step")
    np.testing.assert_array_equal(stop,pd.read_csv(old/"stops.csv",index_col="fold"))
    rows = []
    for h,g in test.groupby("fold"):
        batch = torch.from_numpy(arr[g.index])
        for seed in ce.SEEDS:
            with np.load(OUT/"MOT"/f"fold{h}_{seed}/scores.npz") as f:
                for arm,t in [("CE",stop.CE[h]),("E",stop.CE[h]),("E",stop.E[h])]:
                    net,info = load(old/arm/f"{t}_fold{h}_{seed}.pt")
                    assert set(info["people"])==set(d[d.fold!=h].person)
                    pred = logits(net,batch)
                    if t==stop.CE[h]:
                        np.testing.assert_array_equal(pred,f["CE" if arm=="CE" else "E2"])
                    for p,n,f1,nll,acc in scores(pred,g.y.to_numpy(),g.person.to_numpy()):
                        rows.append((h,p,seed,arm,t,t==stop.CE[h],n,f1,nll))
    details = pd.DataFrame(rows,columns="h person seed arm step anchor n F1 NLL".split())
    past = pd.read_csv(OUT.parents[1]/"review_64d687d/by_person.csv")
    prior = past[past.view=="other"].set_index(["endpoint","person"]).E
    matched = details[details.arm=="E"].assign(endpoint=lambda x:np.where(x.anchor,"common","selected"))
    actual = matched.groupby(["endpoint","person"]).F1.mean()
    np.testing.assert_allclose(actual,prior.loc[actual.index],atol=1e-7,rtol=0)
    details.to_csv(DEST/"motion_stops.csv.gz",index=False)


def audit(ds):
    verify(ds)
    d,x,six,test,acc,ref = inputs(ds)
    assert six.shape==(len(d),100,6)
    np.testing.assert_array_equal(x[:,:,:3],six[:,:,:3])
    # Exact window matches may recur within one subject's train/eval pool, never across subjects.
    signals = np.concatenate([x[:,:,:3],acc])
    _,g = np.unique(signals.reshape(len(signals),-1),axis=0,return_inverse=True)
    assert pd.concat([d.person,test.person]).groupby(g).nunique().max()==1
    dup = d[pd.Series(g[:len(d)]).duplicated(keep=False)]
    assert not pd.Series(g[len(d):]).duplicated().any()
    if len(dup):
        print(ds,"within-person duplicate groups",dup.groupby(["person","y"]).size(),flush=True)
    root = teacher_dir(ds)
    with TemporaryDirectory(dir=DEST) as tmp, np.load(root/"targets.npz") as saved:
        regenerated = build_targets(d.assign(**{"eval":False}),six,Path(tmp))
        assert set(regenerated)==set(saved.files)
        for key in saved.files:
            np.testing.assert_array_equal(regenerated[key],saved[key])
        pd.testing.assert_frame_equal(pd.read_csv(root/"teachers.csv"),pd.read_csv(Path(tmp)/"teachers.csv"))
        hints = {1:[],2:[]}
        for key in saved.files:
            if not key.startswith("E"):
                continue
            held = tuple(map(int,key[1:]))
            sub = d[~d.fold.isin(held)].reset_index(drop=True)
            p = saved[key]
            hints[len(held)].extend([100*f1_score(group.y,p[group.index].argmax(1),average="macro")
                                     for _,group in sub.groupby("person")])
            if len(held)==1:
                q = supervision(sub,saved,held)
                np.testing.assert_array_equal(q["E2"],p)
                np.testing.assert_allclose(ce.train.soften(q["E1"]),p,rtol=0,atol=1e-7)
                idx = np.arange(len(sub)),sub.y
                for tag in ("U2","G2","PG2"):
                    np.testing.assert_array_equal(q[tag][idx],p[idx])
        if ds=="WISDM":
            with np.load(OUT/ds/"ref_acc.npz") as a:
                reference,valid = a["reference"],a["valid"]
            aligned,mask,_ = wisdm_reference.align(test,acc)
            np.testing.assert_array_equal(mask,valid)
            models = wisdm_reference.refit(d,six,saved["reference"])
            for h,clf in models.items():
                ix = valid & (test.fold.to_numpy()==h)
                features = wisdm_reference.teacher_features(aligned[ix])
                np.testing.assert_array_equal(wisdm_reference.probabilities(clf,features),reference[ix])
        else:
            assert min(ref)>=0
            reference,valid = saved["reference"][ref],np.ones(len(test),bool)
    assert np.isfinite(reference[valid]).all() and np.isnan(reference[~valid]).all()
    ref_score = metric(test[valid],reference[valid].argmax(1))
    base = pd.read_csv(OUT/"teachers.csv").query("ds==@ds")
    np.testing.assert_allclose(ref_score,base.ref_F1.mean(),atol=1e-9,rtol=0)
    arr = ce.worker_args(test.assign(**{"eval":False}),acc,{})[0]
    if ds=="MOT":
        motion_stops(d,test,arr)
    outer = pd.read_csv(OUT/ds/"outer.csv.gz")
    expected = outer[outer.v>=0].set_index(["h","seed","arm","person"]).F1
    pred = {}
    for seed in ce.SEEDS:
        hard = np.full(len(test),-1)
        for h in FOLDS:
            ix = test.fold.to_numpy()==h
            batch = torch.from_numpy(arr[ix])
            folder = OUT/ds/f"fold{h}_{seed}"
            train = d[d.fold!=h]
            with np.load(folder/"scores.npz") as archive:
                for arm in ARMS:
                    net,info = load(folder/(arm+".pt"))
                    assert info["held"]==[h] and info["condition"]==arm and info["step"]==steps(ds,h)
                    assert info["seed"]==seed and info["n"]==len(train) and info["ds"]==ds
                    assert set(info["people"])==set(train.person) and not set(info["people"])&set(test.person[ix])
                    z = logits(net,batch)
                    np.testing.assert_array_equal(z,archive[arm])
                    if arm=="CE":
                        hard[ix] = z.argmax(1)
                    for person,group in test[ix].reset_index(drop=True).groupby("person"):
                        score = 100*f1_score(group.y,z[group.index].argmax(1),average="macro")
                        assert abs(score-expected[h,seed,arm,person])<1e-9
        assert hard.min()>=0
        pred[seed] = metric(test[valid],hard[valid])
    return dict(ds=ds,fit_pool=len(d),repeat_rows=len(dup)-len(np.unique(g[dup.index])),
                windows=len(test),paired=int(valid.sum()),models=len(ARMS)*len(FOLDS)*len(ce.SEEDS),
                hint_inner_F1=np.mean(hints[2]),hint_outer_F1=np.mean(hints[1]),
                ref_F1=ref_score,CE_paired_F1=np.mean(list(pred.values())))


if __name__=="__main__":
    DEST.mkdir(exist_ok=True)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    check_loss()
    rows = []
    for ds in DS:
        rows.append(audit(ds))
        print(rows[-1],flush=True)
    pd.DataFrame(rows).to_csv(DEST/"checks.csv",index=False)
