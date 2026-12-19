"""Contrast nominal dose matching against the views students actually receive."""
import numpy as np
import pandas as pd
from scipy.special import expit
from threadpoolctl import threadpool_limits
from source_audit import RESULTS
from regroup import OUT, SCHEMES
from partitions import SEEDS, OLD, split_indices, coded_targets
from pro_controls import read, MAPS


def stats(a,b,w):
    assert a.shape==b.shape==w.shape
    def avg(x):
        return np.average(x,weights=w)
    return dict(average_gap=avg(a)-avg(b),rms_gap=np.sqrt(avg(a*a))-np.sqrt(avg(b*b)),
                mismatch=avg(abs(a-b)),tier_mean=avg(a),matched_mean=avg(b),
                tier_rms=np.sqrt(avg(a*a)),matched_rms=np.sqrt(avg(b*b)))


def audit(root):
    d,tab,hints=read(root)
    plan=pd.read_csv(root/"pro_targets.csv.gz",float_precision="round_trip")
    rows=[]
    for s in (SCHEMES if root==OUT else "A"):
        for f in range(4):
            tr,_=split_indices(d,tab,s,f)
            h=hints[(hints.scheme==s)&(hints.fold==f)&~hints.inner]
            v=plan[(plan.scheme==s)&(plan.fold==f)]
            np.testing.assert_array_equal(h.row,tr)
            np.testing.assert_array_equal(v.row,tr)
            m=h[["raw","flip"]].to_numpy()
            y=d.label.to_numpy()[tr]
            group=d.group.to_numpy()[tr]
            base=coded_targets(s,f,d.iloc[tr],m)
            ordinal=v.tier.to_numpy()
            # Check the unequal tier sizes and the per-view leave-one-out means directly.
            q=expit(m/2)
            small=v.quarter.to_numpy()
            target=expit(v[["q25_raw","q25_flip"]].to_numpy()/2)
            for label in (0,1):
                use=y==label
                assert np.count_nonzero(use&(small==0))==int(use.sum())//4
                for b in (0,1):
                    ix=use&(small==b)
                    np.testing.assert_allclose(target[ix]*(ix.sum()-1)+q[ix],q[ix].sum(0)[None,:].repeat(ix.sum(),axis=0),
                                               rtol=0,atol=1.e-10)
            for seed in (SEEDS[:6] if root==OUT else OLD):
                rng=np.random.default_rng(seed+10000)
                wt=np.zeros_like(q)
                for _ in range(30):
                    rng.permutation(len(tr))
                    view=(rng.random(len(tr))<.5).astype(int)
                    wt[np.arange(len(tr)),view]+=1
                assert (wt.sum(1)==30).all()
                for key in ([MAPS[(seed-SEEDS[0])%3]] if root==OUT else MAPS):
                    pos=pd.Index(tr).get_indexer(v[str(key)])
                    assert np.array_equal(np.sort(pos),np.arange(len(tr))) and np.all(pos!=np.arange(len(tr)))
                    np.testing.assert_array_equal(y[pos],y)
                    within=base[f"tier{key}"]
                    # Nominal verification uses double precision, actual training feeds float32 logits.
                    for mode,weights in (("both",np.ones_like(q)),("drawn",wt)):
                        def prob(x):
                            if mode=="drawn":
                                x=x.astype("f4").astype("f8")
                            return expit(x/2)
                        a=abs(prob(within)-prob(m))
                        b=abs(prob(m[pos])-prob(m))
                        for label in (0,1):
                            ix=y==label
                            info=stats(a[ix],b[ix],weights[ix])
                            if mode=="both":
                                assert max(abs(info["average_gap"]),abs(info["rms_gap"]))<1e-5
                            rows.append(dict(scheme=s,fold=f,seed=seed,mapping=key,label=label,
                                             views=mode,count=int(weights[ix].sum()),
                                             crossing=np.mean(ordinal[ix]!=ordinal[pos[ix]]),
                                             same_group=np.mean(group[ix]==group[pos[ix]]),**info))
    table=pd.DataFrame(rows)
    assert len(table)==(480 if root==OUT else 144)
    table.to_csv(root/"matched_views.csv",index=False)
    print(root.name)
    for method,x in table.groupby("views"):
        a=x[["average_gap","rms_gap"]].abs()
        print(method,"n",x["count"].sum(),"gap mean",a.mean().to_numpy(),"max",a.max().to_numpy(),
              "weighted mismatch",np.average(x.mismatch,weights=x["count"]),
              "tier",np.average(x.tier_mean,weights=x["count"]),
              "matched",np.average(x.matched_mean,weights=x["count"]))


if __name__=="__main__":
    with threadpool_limits(limits=1):
        for root in (RESULTS,OUT):
            audit(root)
