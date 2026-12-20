"""Offline, label-dependent probes of the two sensor patterns. No model selection."""
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation
from intervene import OUT, FIRST, pools, ce
from inputs import MOT
from model import load, predict
import torch


def direction(x):
    v = x.mean(axis=(0,1),dtype=float)
    return v/np.linalg.norm(v)


def magnitude(x):
    return np.sqrt(((x-x.mean(1,keepdims=True))**2).sum(2).mean(1)).mean()


def rotate(a,v,target):
    axis = np.cross(v,target)
    angle = np.arccos(np.clip(target@v,-1,1))
    rot = Rotation.from_rotvec(axis*angle/np.linalg.norm(axis)).as_matrix()
    return a@rot.T


def one_gain(d,x):
    # Estimate one scale per person without any scored trial or per-action statistic.
    calib = d[~d.trial.isin(d.trial[d.score])]
    assert calib.person.nunique()==24 and not calib.score.any()
    energy = {}
    for u,g in calib.groupby("person"):
        a = x[g.index].astype(float)
        energy[u] = np.sqrt(((a-a.mean(1,keepdims=True))**2).sum(2).mean())
    gain = {}
    for u,g in d.groupby("person"):
        people = d.loc[d.fold!=g.fold.iat[0],"person"].unique()
        assert len(people)==18 and u not in people
        gain[u] = np.median([energy[p] for p in people])/energy[u]
    return gain


def transform(d,x):
    raw = x.astype(float)
    rec = []
    for (u,c,t),r in d.groupby(["person","y","trial"]):
        a = raw[r.index]
        rec.append((u,c,t,r.fold.iat[0],*direction(a),magnitude(a)))
    full = pd.DataFrame(rec,columns="person y trial fold x1 x2 x3 rms".split())
    full.to_csv(OUT/"recordings.csv",index=False)
    new,changes = raw.copy(),[]
    for (u,c),g in d[d.score].groupby(["person","y"]):
        train = full[(full.fold!=g.fold.iat[0]) & (full.y==c)]
        assert train.person.nunique()==18 and u not in set(train.person)
        a = raw[g.index]
        v = direction(a)
        candidates = train[["x1","x2","x3"]].to_numpy()
        idx = (candidates@v).argmax()
        angle = np.arccos(np.clip(candidates[idx]@v,-1,1))
        amps = train.groupby("person").rms.mean()
        scale = amps.median()/magnitude(a)
        if c==5:
            new[g.index] = rotate(a,v,candidates[idx])
            np.testing.assert_allclose(direction(new[g.index]),candidates[idx],atol=1e-9)
            np.testing.assert_allclose(magnitude(new[g.index]),magnitude(a),atol=1e-10)
        elif c<4:
            center = a.mean(1,keepdims=True)
            new[g.index] = center+scale*(a-center)
            np.testing.assert_allclose(new[g.index].mean(1,keepdims=True),center,atol=1e-9)
            np.testing.assert_allclose(magnitude(new[g.index]),amps.median(),atol=1e-9)
        changes.append(dict(person=u,action=MOT[c][0],degrees=np.degrees(angle),
            nearest_person=train.person.iloc[idx],nearest_trial=train.trial.iloc[idx],
            rms=magnitude(a),median=amps.median(),train_max=amps.max(),ratio=scale))
    pd.DataFrame(changes).to_csv(OUT/"inputs.csv",index=False)
    return new.astype("float32")


def outcome(z,c):
    p = z.argmax(1)
    margin = z[:,c]-np.delete(z,c,axis=1).max(1)
    return dict(correct=(p==c).sum(),accuracy=100*(p==c).mean(),margin=margin.mean(),
                **{lab:(p==j).sum() for j,(lab,_) in enumerate(MOT)})


def run():
    torch.set_num_threads(1)
    d,x = pools.build("MOT",verify=True)
    modified = transform(d,x)
    stops = pd.read_csv(FIRST/"stops.csv",index_col="fold").CE
    rows,other,alternate = [],[],{}
    gains,uniform,oriented = one_gain(d,x),[],[]
    with np.load(FIRST/"logits.npz") as old, np.load(OUT/"logits.npz") as hybrid:
        for h,g in d[d.score].groupby("fold"):
            t = stops[h]
            more = d[(d.fold==h)&d.person.isin([7,24])]
            for s in ce.SEEDS:
                for arm in "HSME":
                    original = arm in ("H","E")
                    path = (FIRST if original else OUT)/arm/f"{t}_fold{h}_{s}.pt"
                    net,info = load(path)
                    assert info["held"]==[h] and set(info["people"])==set(d.person[d.fold!=h])
                    key = f"{h}_{s}_{arm}"
                    z = old[key+f"_{t}"] if original else hybrid[key]
                    replay = predict(net,x[g.index]).numpy()
                    np.testing.assert_allclose(replay,z,rtol=1e-5,atol=1e-4)
                    np.testing.assert_array_equal(replay.argmax(1),z.argmax(1))
                    base = dict(seed=s,arm=arm)
                    if not original:
                        continue
                    change = predict(net,modified[g.index]).numpy()
                    center = x[g.index].mean(1,keepdims=True,dtype=float)
                    scales = g.person.map(gains).to_numpy()[:,None,None]
                    scaled = predict(net,(center+scales*(x[g.index]-center)).astype("float32")).numpy()
                    for u,r in g.groupby("person"):
                        ix = g.index.get_indexer(r.index)
                        for kind,zp in [("original",replay),("one_gain",scaled)]:
                            f1,nll = ce.train.by_person(zp[ix],r.y.to_numpy(),r.person.to_numpy())
                            uniform.append(dict(**base,person=u,condition=kind,gain=gains[u],F1=f1,NLL=nll))
                    for (u,c),r in g.groupby(["person","y"]):
                        ix = g.index.get_indexer(r.index)
                        for name,a in [("original",replay),("probe",change)]:
                            rows.append(dict(**base,person=u,action=MOT[c][0],condition=name,
                                             n=len(r),**outcome(a[ix],c)))
                    if len(more):
                        all_z = predict(net,x[more.index]).numpy()
                        for (u,c),r in more.groupby(["person","y"]):
                            unseen = r[~r.trial.isin(r.trial[r.score])]
                            assert len(unseen) and not unseen.score.any()
                            # Give each *other* recording one vote, never the scored recording.
                            by_trial = [all_z[more.index.get_indexer(group.index)].astype(float).mean(0)
                                        for _,group in unseen.groupby("trial")]
                            alternate[f"{u}_{c}_{s}_{arm}"] = np.mean(by_trial,axis=0)
                        for (u,c,j),r in more.groupby(["person","y","trial"]):
                            other.append(dict(**base,person=u,action=MOT[c][0],trial=j,n=len(r),
                                scored=r.score.any(),**outcome(all_z[more.index.get_indexer(r.index)],c)))
                            if u==7 and c==5:
                                dest = more[(more.person==7)&(more.y==5)&(more.trial!=j)]
                                source = x[r.index].astype(float)
                                turn = rotate(source,direction(source),direction(x[dest.index]))
                                np.testing.assert_allclose(direction(turn),direction(x[dest.index]),atol=1e-9)
                                oriented.append(dict(**base,trial=j,n=len(r),**outcome(predict(net,turn).numpy(),c)))
    f = pd.DataFrame(rows)
    f.to_csv(OUT/"probe.csv",index=False)
    pd.DataFrame(other).to_csv(OUT/"trials.csv",index=False)
    pd.DataFrame(uniform).to_csv(OUT/"gain.csv",index=False)
    pd.DataFrame(oriented).to_csv(OUT/"swap.csv",index=False)
    np.savez_compressed(OUT/"other_recordings.npz",**alternate)
    print(f[f.person.isin([7,24])].groupby(["person","action","condition","arm"])[
        ["accuracy","margin"]].mean().unstack("arm").round(3))


if __name__=="__main__":
    run()
