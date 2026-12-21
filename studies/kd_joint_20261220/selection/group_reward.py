"""At frozen endpoints, which component of the training signal rewards a changed model?"""
import numpy as np
import pandas as pd
import torch
from scipy.special import log_softmax

from cohorts import DS, FOLDS, OUT, ce, inputs, teacher_dir
from menu import ROUTES, supervision
from objective import normalized
from train_width import load


def account(y, people, e, pg, z0, z1, direction):
    # Extend phase7/evidence.py to equal person/action weight and a same-fold projection.
    w = ce.weights(people, y, e.shape[1])
    w /= w.sum()
    d = e-pg
    _, grp, n = np.unique(people*e.shape[1]+y, return_inverse=True, return_counts=True)
    means = np.zeros((len(n),d.shape[1]))
    np.add.at(means, grp, d)
    b = (means/n[:,None])[grp]
    dz = z1-z0
    B = w @ (b*dz).sum(1)
    W = w @ ((d-b)*dz).sum(1)
    ce0, ce1 = [-log_softmax(z,axis=1)[np.arange(len(y)), y] for z in (z0,z1)]
    soft = log_softmax(z1/2,axis=1)-log_softmax(z0/2,axis=1)
    cost = w @ (.5*(ce1-ce0)-2*(pg*soft).sum(1))
    gain = w @ (.5*(ce0-ce1)+2*(e*soft).sum(1))
    np.testing.assert_allclose(B+W-cost,gain,atol=1e-11,rtol=0)
    pooled = w @ (direction*dz).sum(1)
    np.testing.assert_allclose(pooled,2*(w @ (direction*soft).sum(1)),atol=1e-11,rtol=0)
    return B,W,cost,gain,W-cost,int(gain>0 and W-cost<0),w@(ce1-ce0),pooled,gain-pooled


@torch.inference_mode()
def diagnose(ds, conflicts):
    d, x, _, test, a, _ = inputs(ds)
    acc = torch.from_numpy(ce.worker_args(d.assign(**{"eval":False}),x,{})[0])
    eval_x = torch.from_numpy(ce.worker_args(test.assign(**{"eval":False}),a,{})[0])
    for h in FOLDS:
        train = d[d.fold!=h].reset_index(drop=True)
        with np.load(teacher_dir(ds)/"targets.npz") as saved:
            q = supervision(train,saved,(h,))
        e, pg = normalized(q["E2"]), normalized(q["PG2"])
        u, g = normalized(q["U2"]), normalized(q["G2"])
        y = train.y.to_numpy()
        people = train.person.to_numpy()
        weights = ce.weights(people, y, e.shape[1])
        direction = u-g
        for (_, label), part in train.groupby(["person","y"]):
            i = part.index
            assert abs((e[i]-pg[i]-direction[i]).mean(0)).max()<2e-7
            for target in (u,g):
                others = np.delete(target[i],label,axis=1)
                assert np.ptp(others/others.sum(1,keepdims=True),axis=0).max()<2e-7
        # At T=2 and alpha=1/2, a non-target needs >0.5 more probability to win on its own.
        for name, target in (("E2",e),("PG2",pg)):
            margin = target.max(1)-target[np.arange(len(y)),y]
            metrics = [np.average(condition,weights=weights) for condition in
                       (target.argmax(1)!=y, margin>.5, margin==.5)]
            conflicts.append((ds,h,name,len(y),*metrics))
        fit = acc[d.fold.to_numpy()!=h]
        check = eval_x[test.fold.to_numpy()==h]
        for seed in ce.SEEDS:
            for source, base, arms in ((e,pg,("PG2","E2","E_PG","PG_E")),(u,g,("G2","U2",*ROUTES))):
                for arm in arms:
                    directory = OUT/ds/"route" if arm in ROUTES else OUT/ds
                    folder = directory/f"fold{h}_{seed}"
                    net, meta = load(folder/(arm+".pt"))
                    assert meta["condition"]==arm and meta["seed"]==seed and meta["held"]==[h]
                    assert set(meta["people"]) == set(train.person)
                    z = torch.cat([net(v) for v in fit.split(512)]).numpy().astype(float)
                    pred = torch.cat([net(v) for v in check.split(512)]).numpy()
                    with np.load(folder/"scores.npz") as held:
                        np.testing.assert_array_equal(pred,held[arm])
                    if arm==arms[0]:
                        anchor = z
                        continue
                    result = account(y,people,source,base,anchor,z,direction)
                    yield (ds,h,seed,arm,*result)


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cols = "ds h seed arm between within cost gain without_between flipped true_CE_change pooled without_pooled".split()
    conflicts = []
    rows = pd.DataFrame([row for ds in DS for row in diagnose(ds,conflicts)],columns=cols)
    assert len(rows)==6*len(DS)*len(FOLDS)*len(ce.SEEDS)
    rows.to_csv(OUT/"objective.csv",index=False)
    pd.DataFrame(conflicts, columns="ds h arm n target_error ideal_conflict tie".split()).to_csv(
        OUT/"conflicts.csv",index=False)
    print(rows.groupby(["ds","arm"])[cols[4:]].mean().round(6).to_string())
