"""Trace a prespecified competitor through targets, training and top-1 decisions."""
import sys
import numpy as np
import pandas as pd
from rivals import HERE, OUT, SETS, read_pilot, competitors
from fit_projected import FIRST, REAL, PAM, make_targets, target_path, project
from protect import protect

PREV = HERE.parent/"phase7"/"results"
KEY = ["dataset","teacher"]


def metadata(ds):
    path = {"REALDISP":REAL,"PAMAP2":PAM/"results"}.get(ds,FIRST/"results"/ds)
    d = pd.read_csv(path/"index.csv")
    if "eval" not in d:
        d["eval"] = False
    return d


def decisions(z,y,r):
    """Comparing to r and winning overall differ by a nonnegative competitor gap."""
    i = np.arange(len(y))
    other = z.copy()
    other[...,i,y] = -np.inf
    direct = z[...,i,y]-z[...,i,r]
    gap = other.max(-1)-z[...,i,r]
    actual = z[...,i,y]-other.max(-1)
    np.testing.assert_allclose(direct-gap,actual,atol=1e-12,rtol=0)
    hits = z.argmax(-1)==y
    beat = (direct>0)|((direct==0)&(y<r))
    blocked = beat&~hits
    assert np.array_equal(beat.astype(int)-blocked,hits)
    return dict(direct=direct,gap=gap,actual=actual,beat=beat,blocked=blocked,hits=hits,
                matched=other.argmax(-1)==r)


def changes(obs,i,j,mask):
    delta = {}
    for field,x in obs.items():
        a,b = x[...,i,mask],x[...,j,mask]
        if a.dtype==bool:
            delta[field] = a.sum(-1)-b.sum(-1)
        else:
            delta[field] = (a-b).mean(-1)
    hits = obs["hits"]
    delta["fixed"] = (hits[...,i,mask]&~hits[...,j,mask]).sum(-1)
    delta["lost"] = (~hits[...,i,mask]&hits[...,j,mask]).sum(-1)
    np.testing.assert_array_equal(delta["hits"],delta["fixed"]-delta["lost"])
    np.testing.assert_array_equal(delta["hits"],delta["beat"]-delta["blocked"])
    return delta


def mechanism(ds,tag,d,pilots):
    dest = OUT/ds/tag
    train = d[~d["eval"]]
    stats,slopes,records,transfer = [],[],[],[]
    with (np.load(target_path(ds,tag)) as src,
          np.load(PREV/ds/tag/"predictions.npz") as prior,
          np.load(dest/"predictions.npz") as new):
        seeds = new["seeds"]
        np.testing.assert_array_equal(seeds,prior["seeds"])
        np.testing.assert_array_equal(prior["arms"],["H","E","P"])
        np.testing.assert_array_equal(new["arms"],["Q","M"])
        for h in range(d.fold.nunique()):
            tr = train[train.fold!=h]
            u,y = tr.person.to_numpy(),tr.y.to_numpy()
            i,r = np.arange(len(tr)),pilots[h,]
            e = src[f"e_{h}"]
            a = make_targets(y,u,e,np.random.default_rng(0))[0]["H"]
            p = project(e,y,u)
            q = protect(e,a,y,u,r)
            dp,dq = (p-a)[i,r],(q-a)[i,r]
            plus = dp>1e-10
            _,first,g = np.unique(np.column_stack([u,y]),axis=0,return_index=True,return_inverse=True)
            same = np.bincount(g,weights=r!=r[first[g]])==0
            assert dq.max()<=0 and (dq[same[g]]==0).all()
            stats.append(dict(h=h,n=len(y),groups=len(first),constant_groups=same.sum(),
                              constant_rows=same[g].sum(),plus=plus.sum(),minus=(dp< -1e-10).sum(),
                              raised_mass=dp[plus].sum(),cut=(dq< -1e-10).sum(),cut_mass=-dq.sum(),
                              tv_P=abs(p-a).sum()/2,tv_Q=abs(q-a).sum()/2))
            z = np.stack([np.concatenate([prior[f"fit_{h}_{s}"],new[f"fit_{h}_{s}"]]) for s in seeds])
            obs = decisions(z.astype(float),y,r)
            # The pilot and the fitted H student can disagree on the strongest competitor.
            actual = np.stack([competitors(y,b) for b in z[:,0]])
            freq = np.zeros((len(first),e.shape[1]))
            np.add.at(freq,(g,r),1.)
            freq /= np.bincount(g)[:,None]
            for label,diff in [("P-H",a-p),("Q-H",a-q),("Q-P",p-q)]:
                pilot_gain = diff[i,r]
                fitted_gain = diff[i,actual]
                aligned = np.where(actual==r,fitted_gain,0.)
                np.testing.assert_allclose((diff*freq[g]).sum(),0.,atol=1e-7)
                transfer.append(pd.DataFrame(dict(h=h,seed=seeds,contrast=label,n=len(y),
                    same=(actual==r).sum(1),pilot_sum=pilot_gain.sum(),
                    chance=freq[g,actual].sum(1),aligned_sum=aligned.sum(1),
                    fitted_sum=fitted_gain.sum(1),harm=(fitted_gain< -1e-10).sum(1),
                    benefit=(fitted_gain>1e-10).sum(1))))
            # Regress on the same P-H target perturbation even after Q is trained.
            dx = dp-(np.bincount(g,weights=dp)/np.bincount(g))[g]
            assert abs(np.bincount(g,weights=dx)).max()<1e-10 and dx@dx>0
            for j,arm in [(2,"P"),(3,"Q")]:
                diff = obs["direct"][:,j]-obs["direct"][:,0]
                slopes.append(pd.DataFrame(dict(h=h,seed=seeds,arm=arm,
                    slope=(diff@dx)/(dx@dx),numerator=diff@dx,denominator=dx@dx)))
            for take,label in [(plus,"raised"),(~plus,"other"),(i>=0,"all")]:
                for j,k,method in [(2,0,"P-H"),(3,2,"Q-P"),(3,0,"Q-H")]:
                    delta = changes(obs,j,k,take)
                    records.append(pd.DataFrame(dict(h=h,seed=seeds,subset=label,
                        contrast=method,n=take.sum(),**delta)))
    return pd.DataFrame(stats),pd.concat(slopes),pd.concat(records),pd.concat(transfer)


def main(datasets):
    data = [[],[],[],[]]
    for ds in datasets:
        d = metadata(ds)
        pools,_ = read_pilot(ds,d)
        for tag in ("tree","deep") if ds!="PAMAP2" else ("tree",):
            if not (OUT/ds/tag/"predictions.npz").exists() and datasets!=SETS:
                continue
            for frames,x in zip(data,mechanism(ds,tag,d,pools),strict=True):
                frames.append(x.assign(dataset=ds,teacher=tag))
    t,s,f,b = [pd.concat(a,ignore_index=True) for a in data]
    if datasets==SETS:
        t.to_csv(OUT/"training_targets.csv",index=False)
        s.to_csv(OUT/"slopes.csv",index=False)
        f.to_csv(OUT/"training_changes.csv",index=False)
        b.to_csv(OUT/"competitors.csv",index=False)
    print(b.groupby("contrast")[["n","same","pilot_sum","fitted_sum","harm","benefit"]].sum())
    print(t.groupby(KEY).sum().drop(columns="h").round(4).to_string())
    print(s.groupby(KEY+["arm"]).slope.agg(["mean","min","max"]).round(4))
    a = f.query("subset=='raised' and contrast=='Q-P'")
    print(a.groupby(KEY)[["direct","gap","actual","hits","fixed","lost"]].mean().round(5))


if __name__=="__main__":
    main(tuple(sys.argv[1:]) or SETS)
