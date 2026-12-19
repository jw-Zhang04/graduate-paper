"""Independently reconstruct epoch 16's first training loss for each supervision arm."""
import json
import numpy as np
import pandas as pd
from scipy.special import expit, xlogy
import torch

from collect import KEY
from partitions import SEEDS, split_indices
from pro_controls import MAPS, read
from regroup import OUT, SCHEMES
from source_audit import DATA
from students import configure, Model, path_for

STUDENTS = SEEDS[:6]
MAPPED = ("shuffle", "tier", "matched")


def active(seed):
    return MAPS[(seed-STUDENTS[0]) % len(MAPS)]


def targets(y, grp, membership, hints, plan):
    """Compute probabilities directly from class ranks and donor indices, without coded_targets."""
    np.testing.assert_array_equal(membership, hints.row)
    np.testing.assert_array_equal(membership, plan.row)
    margins = hints[["raw","flip"]].to_numpy()
    q = expit(margins/2)
    t = np.where(y[:,None]==1, q, 1-q).mean(1)
    ranks = pd.Series(t).groupby(y).rank(method="first").to_numpy()
    totals = np.bincount(y)[y]
    bins, quarter = (ranks > totals//2).astype(int), (ranks > totals//4).astype(int)
    np.testing.assert_array_equal(bins, plan.tier)
    np.testing.assert_array_equal(quarter, plan.quarter)

    def means(b):
        groups = pd.DataFrame(q).groupby(2*y+b)
        return (groups.transform("sum").to_numpy()-q)/(groups.transform("count").to_numpy()-1)
    m = means(bins)
    u = means(quarter)
    np.testing.assert_allclose(u,expit(plan[["q25_raw","q25_flip"]].to_numpy()/2),rtol=0,atol=1e-12)
    raw = dict(kd=q,hard=np.tile(y[:,None],(1,2)),mean=m,quarter=u,
               loo=expit(hints[["loo_raw","loo_flip"]].to_numpy()/2),
               high=np.where(bins[:,None],q,m),low=np.where(bins[:,None],m,q))
    for key in MAPS:
        source = {}
        for name,classes in (("shuffle",y),("tier",2*y+bins)):
            rng = np.random.default_rng(key)
            lookup = np.empty(len(y),int)
            for label in sorted(set(classes)):
                order = np.where(classes==label)[0]
                rng.shuffle(order)
                lookup[order[1:]] = order[:-1]
                lookup[order[0]] = order[-1]
            source[name] = lookup
        source["matched"] = pd.Index(membership).get_indexer(plan[str(key)])
        for name,lookup in source.items():
            np.testing.assert_array_equal(np.sort(lookup),np.arange(len(y)))
            np.testing.assert_array_equal(y[lookup],y)
            assert (lookup != np.arange(len(y))).all()
            raw[f"{name}{key}"] = q[lookup]
        np.testing.assert_array_equal(grp == grp[source["matched"]],grp == grp[source["tier"]])
        for label in (0,1):
            mask = y==label
            def crosses(new):
                return ((bins != bins[source[new]]) & mask).sum()
            assert crosses("tier")==0 and crosses("shuffle")==crosses("matched")
            def dose(new):
                diff = (q-q[source[new]])[mask]
                return abs(diff).mean(),np.sqrt(np.mean(diff**2))
            np.testing.assert_allclose(dose("matched"),dose("tier"),rtol=0,atol=1e-5)
    return raw


def draw(seed, n):
    state = np.random.default_rng(seed+10000)
    for _ in range(16):
        seq = state.permutation(n)
        flip = state.random(n)<.5
    return seq[:32],flip[seq[:32]]


def expected(m,y,q):
    ce = np.logaddexp(0,m*(1-2*y))
    if q is None:
        return ce.mean()
    d = np.logaddexp(0,m/2)-q*m/2+xlogy(q,q)+xlogy(1-q,1-q)
    return (.5*ce+2*d).mean()


def check(net, rec, batch, labels, probs, idx, flips, tr, va):
    s, f, seed, arm, stage = rec.scheme, rec.fold, rec.seed, rec.arm, rec.stage
    name = f"{arm}{active(seed)}" if arm in MAPPED else arm
    assert rec.order==seed and name==rec.target and rec.bf16 and not rec.dropout
    folder = path_for(stage,s,f,seed,arm,seed)
    config = json.loads((folder/"record.json").read_text(encoding="utf-8"))["config"]
    assert all(getattr(rec,key)==config[key] for key in (*KEY,"target"))
    with np.load(folder/"outputs.npz") as z:
        np.testing.assert_array_equal(z["tr"],tr)
        np.testing.assert_array_equal(z["va"],va)
        saved = float(z["loss"][15,0])
    net.load_state_dict(torch.load(folder/"states.pt", map_location="cpu", weights_only=True)[15])
    net.train()
    with torch.autocast("cuda",dtype=torch.bfloat16):
        logits = net(batch).detach().double().cpu().numpy()
    margin = logits[:,1]-logits[:,0]
    target = None if name=="ce" else probs[name][idx,flips.astype(int)]
    error = abs(expected(margin,labels,target)-saved)
    assert error < 2.e-5, (folder,error)
    return dict(**{k:getattr(rec,k) for k in KEY},target=name,
                observed=saved,absolute_error=error,
                error_with_exact=abs(expected(margin,labels,probs["kd"][idx,flips.astype(int)])-saved))


def main():
    configure()
    d,table,hints = read(OUT)
    plan = pd.read_csv(OUT/"pro_targets.csv.gz",float_precision="round_trip")
    pixels = np.load(DATA/"rlvs_full_rgb.npy",mmap_mode="r")
    runs = pd.concat([pd.read_csv(OUT/f"runs_{k}.csv") for k in
                      ("primary","mechanism","hybrid","pro")],ignore_index=True)
    runs = runs[runs.seed.isin(STUDENTS)]
    assert len(runs)==1320 and not runs.duplicated(KEY).any()
    net = Model(8).to(device="cuda",memory_format=torch.channels_last_3d)
    rows = []
    for s in SCHEMES:
        for f in range(4):
            tr,va = split_indices(d,table,s,f)
            part = d.iloc[tr]
            h = hints[(hints.scheme==s)&(hints.fold==f)&~hints.inner]
            b = plan[(plan.scheme==s)&(plan.fold==f)]
            y = part.label.to_numpy()
            probs = targets(y,part.group.to_numpy(),tr,h,b)
            for seed in STUDENTS:
                idx,flips = draw(seed,len(tr))
                frames = pixels[part["index"].to_numpy()[idx]]
                frames[flips] = frames[flips,:,:,::-1,:]
                batch = torch.from_numpy(frames).cuda()
                subset = runs[(runs.scheme==s)&(runs.fold==f)&(runs.seed==seed)]
                expected_names = ["ce","kd","hard","mean","quarter","loo","low","high",
                                  *(f"{name}{active(seed)}" for name in MAPPED)]
                assert sorted(subset.target)==sorted(expected_names)
                for rec in subset.itertuples():
                    rows.append(check(net,rec,batch,y[idx],probs,idx,flips,tr,va))
            print("checked",s,f,len(rows),flush=True)
    results = pd.DataFrame(rows)
    results.to_csv(OUT/"first_batch_epoch16.csv.gz",index=False)
    print(results.groupby("stage").absolute_error.agg(["size","max"]))


if __name__=="__main__":
    main()
