"""AUC and log loss decompositions, alternate CE references, and group balance."""
import numpy as np
import pandas as pd
from scipy.special import expit
from threadpoolctl import threadpool_limits

from regroup import OUT, SCHEMES, read_corrected
from partitions import SEEDS, GRID
from collect import metrics, predictions
from uncertainty import evaluate_pair


def pair_score(m,positive,negative):
    return .5+.5*np.sign(m[positive,None]-m[None,negative])


def main():
    d,_=read_corrected()
    y=d.label.to_numpy()
    g=np.unique(d.group,return_inverse=True)[1].ravel()
    groups=np.bincount(g)
    weights=np.vstack([np.ones(len(groups)),1./groups])
    primary=predictions(OUT,"primary")
    teachers=pd.read_csv(OUT/"teacher_validation.csv.gz")
    ranks,losses,reliability,refs,balanced=[],[],[],[],[]
    for s in SCHEMES:
        for f in range(4):
            t=teachers[(teachers.scheme==s)&(teachers.fold==f)]
            va=t.row.to_numpy()
            truth=y[va]
            p,n=np.flatnonzero(truth==1),np.flatnonzero(truth==0)
            teacher_right=t.teacher_correct.to_numpy()
            assert np.array_equal((t.teacher_margin.to_numpy()>0)==truth,teacher_right)
            for epoch in (15,30):
                arrays={}
                for method in ("ce","kd"):
                    pack=[primary[s,f,seed,seed,method] for seed in SEEDS]
                    assert all(np.array_equal(ids,va) for ids,data in pack)
                    arrays[method]=np.stack([data[GRID.index(epoch)] for ids,data in pack])
                estimates,_=evaluate_pair(truth,g[va],arrays["kd"],arrays["ce"],weights)
                for j,rule in enumerate(("per_clip","per_component")):
                    balanced.append(dict(scheme=s,fold=f,epoch=epoch,rule=rule,
                        **dict(zip(("f1","auc","acc","nll"),estimates[j]))))
                for ix,seed in enumerate(SEEDS):
                    key=dict(scheme=s,fold=f,seed=seed,epoch=epoch)
                    a,b=arrays["ce"][ix],arrays["kd"][ix]
                    order1=pair_score(a,p,n)
                    order2=pair_score(b,p,n)
                    gain=order2-order1
                    changed=(a>0)!=(b>0)
                    num_changed=changed[p,None].astype(int)+changed[None,n].astype(int)
                    is_correct=((a>0)==truth).astype(int)*2+((b>0)==truth).astype(int)
                    phi_a=np.logaddexp(0,a*(1-2*truth))
                    phi_b=np.logaddexp(0,b*(1-2*truth))
                    check=metrics(truth,np.stack([a,b]))
                    assert abs(gain.mean()-np.diff(check["auc"])[0])<1e-12
                    for changes in (0,1,2):
                        r=gain[num_changed==changes]
                        ranks.append(dict(**key,changed=changes,n=len(r),pairs=gain.size,
                            gained=r[r>0].sum()/gain.size,lost=-r[r<0].sum()/gain.size,net=r.sum()/gain.size))
                    for value,name in enumerate(("both_wrong","rescue","lost","both_right")):
                        mask=is_correct==value
                        losses.append(dict(**key,status=name,n=mask.sum(),total=len(truth),
                            ce=phi_a[mask].sum()/len(truth),kd=phi_b[mask].sum()/len(truth),
                            delta=(phi_b[mask]-phi_a[mask]).sum()/len(truth)))
                    for arm,m in (("ce",a),("kd",b)):
                        conf=expit(abs(m))
                        right=(m>0)==truth
                        for lower,upper in zip((.5,.6,.7,.8,.9,.95,.99),(.6,.7,.8,.9,.95,.99,1.01)):
                            mask=(conf>=lower)&(conf<upper)
                            reliability.append(dict(**key,method=arm,lower=lower,n=mask.sum(),
                                correct=right[mask].sum(),confidence=conf[mask].sum()))
                    # Each paired comparison is judged against every other seed, never itself.
                    for j,other in enumerate(SEEDS):
                        if ix==j:
                            continue
                        opportunity=teacher_right & ((arrays["ce"][j]>0)!=truth)
                        refs.append(dict(**key,reference=other,opportunities=opportunity.sum(),
                            ce=int((is_correct[opportunity]>=2).sum()),kd=int((is_correct[opportunity]%2).sum())))
    r=pd.DataFrame(ranks)
    z=pd.DataFrame(losses)
    v=pd.DataFrame(reliability)
    b=pd.DataFrame(balanced)
    t=pd.DataFrame(refs)
    for name,frame in (("ranking",r),("loss_contribution",z),("confidence",v),("reference_all",t)):
        frame.to_csv(OUT/f"{name}_cells.csv.gz",index=False)
    a=r.groupby(["epoch","changed"])[["gained","lost","net"]].mean()
    l=z.groupby(["epoch","status"])[["ce","kd","delta"]].mean()
    c=v.groupby(["epoch","method","lower"])[["n","correct","confidence"]].sum()
    assert c.n.groupby(level=[0,1]).sum().eq(len(SEEDS)*len(SCHEMES)*len(d)).all()
    c["observed"]=c.correct/c.n
    c["predicted"]=c.confidence/c.n
    c["gap"]=c.predicted-c.observed
    b=b.groupby(["epoch","rule"])[["f1","auc","acc","nll"]].mean()
    totals=t.groupby(["epoch","reference"])[["opportunities","ce","kd"]].sum()
    totals["diff"]=(totals.kd-totals.ce)/totals.opportunities
    totals.to_csv(OUT/"reference_all.csv")
    assert totals.opportunities.groupby(level=0).sum().loc[30]==8790*(len(SEEDS)-1)
    np.testing.assert_allclose(b.xs("per_clip",level=1).auc,a.net.groupby(level=0).sum(),rtol=0,atol=1e-12)
    np.testing.assert_allclose(b.xs("per_clip",level=1).nll,l.delta.groupby(level=0).sum(),rtol=0,atol=1e-12)
    for name,frame in (("ranking",a),("loss_contribution",l),("confidence",c),("group_weighted",b)):
        frame.to_csv(OUT/f"{name}.csv")
        print(name,frame.loc[30].round(6).to_string())
    print(totals.loc[30].sum().drop("diff"))


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
