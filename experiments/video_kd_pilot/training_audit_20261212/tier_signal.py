"""Trace target modifications to clips, folds and actual views (no validation labels)."""
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits

from partitions import SEEDS, OLD, coded_targets, split_indices
from pro_controls import read
from source_audit import RESULTS
from regroup import OUT, SCHEMES


def cumulative(x):
    z=np.sort(np.asarray(x))[::-1]
    total=z.sum()
    return int(np.searchsorted(np.cumsum(z),.5*total)+1)


def study(root):
    d,table,hints=read(root)
    plan=pd.read_csv(root/"pro_targets.csv.gz",float_precision="round_trip")
    rows,orders=[],[]
    for s in (SCHEMES if root==OUT else "A"):
        for f in range(4):
            tr,_=split_indices(d,table,s,f)
            h=hints[(hints.scheme==s)&(hints.fold==f)&~hints.inner]
            meta=plan[(plan.scheme==s)&(plan.fold==f)]
            np.testing.assert_array_equal(h.row,tr)
            np.testing.assert_array_equal(meta.row,tr)
            y=d.label.to_numpy()[tr]
            m=h[["raw","flip"]].to_numpy()
            loo=h[["loo_raw","loo_flip"]].to_numpy()
            exact=coded_targets(s,f,d.iloc[tr],m)
            q=expit(m/2)
            mean=expit(exact["mean"]/2)
            low=meta.tier.to_numpy()==0
            np.testing.assert_array_equal(exact["low"][low],m[low])
            np.testing.assert_array_equal(exact["high"][low],exact["mean"][low])
            trueq=expit((2*y[:,None]-1)*m/2).mean(1)
            other=expit((2*y[:,None]-1)*loo/2).mean(1)
            acc=np.zeros_like(q,dtype=int)
            for seed in (SEEDS if root==OUT else OLD):
                r=np.random.default_rng(seed+10000)
                counts=np.zeros_like(acc)
                for _ in range(30):
                    r.permutation(len(tr))
                    flip=r.random(len(tr))<.5
                    counts[np.arange(len(tr)),flip.astype(int)]+=1
                assert (counts.sum(1)==30).all()
                acc+=counts
                diff=(np.square(q-mean)*counts).sum(1)
                orders.append(dict(scheme=s,fold=f,seed=seed,n=counts.sum(),
                                   total=diff.sum(),low=diff[low].sum(),fraction=diff[low].sum()/diff.sum()))
            q25=expit(meta[["q25_raw","q25_flip"]].to_numpy()/2)
            delta=np.abs(q-mean)
            frame=pd.DataFrame(dict(scheme=s,fold=f,row=tr,label=y,group=d.group.to_numpy()[tr],
                                    low=low,confidence=trueq,loo_confidence=other,
                                    sse=np.square(delta).sum(1),absolute=delta.sum(1),
                                    drawn_sse=(np.square(delta)*acc).sum(1),
                                    quarter_sse=np.square(q-q25).sum(1)))
            rows.append(frame)
    a=pd.concat(rows,ignore_index=True)
    assert a.groupby(["scheme","row"]).size().eq(3).all()
    sums=pd.read_csv(root/"quarter_sse.csv").set_index(["scheme","fold"])
    check=a.groupby(["scheme","fold"])[["sse","quarter_sse"]].sum()
    np.testing.assert_allclose(check,sums.loc[check.index,["sse_half","sse_quarter"]],rtol=0,atol=1e-11)
    a.to_csv(root/"tier_change.csv.gz",index=False)
    pd.DataFrame(orders).to_csv(root/"tier_draws.csv",index=False)
    clip=a.groupby("row").agg(low_share=("low","mean"),sse=("sse","sum"),drawn_sse=("drawn_sse","sum"),
                              confidence=("confidence","mean"),loo_confidence=("loo_confidence","mean"))
    clip=clip.join(d[["clip","group","label"]])
    clip.to_csv(root/"tier_clips.csv")
    by=[]
    for key,part in [("all",a),*a.groupby("scheme")]:
        low=part[part.low]
        un=part.groupby("row").sse.sum()
        cnt=part.groupby("row").low.mean()
        by.append(dict(scheme=key,n=len(part),low=len(low),low_q=low.confidence.mean(),
            high_q=part[~part.low].confidence.mean(),low_abs=low.absolute.sum()/part.absolute.sum(),
            low_sse=low.sse.sum()/part.sse.sum(),actual_low_sse=low.drawn_sse.sum()/part.drawn_sse.sum(),
            clips_for_half=cumulative(un),changed_tier=((cnt>0)&(cnt<1)).sum(),
            quarter_reduction=1-part.quarter_sse.sum()/part.sse.sum(),
            low_loo_q=low.loo_confidence.mean(),high_loo_q=part[~part.low].loo_confidence.mean()))
    summary=pd.DataFrame(by)
    summary.to_csv(root/"tier_change_summary.csv",index=False)
    rho=[]
    for (s,f,c),part in a.groupby(["scheme","fold","label"]):
        rho.append(dict(scheme=s,fold=f,label=c,n=len(part),
                        spearman=spearmanr(part.confidence,part.loo_confidence).statistic))
    correlations=pd.DataFrame(rho)
    correlations.to_csv(root/"tier_loo_rank.csv",index=False)
    print(root.name,summary.round(6).to_string(index=False))
    print("views",pd.DataFrame(orders).n.sum(),"rank association",correlations.spearman.mean(),flush=True)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        for root in (RESULTS,OUT):
            study(root)
