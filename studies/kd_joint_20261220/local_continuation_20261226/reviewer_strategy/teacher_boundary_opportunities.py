"""Label-free descriptive geometry on EXISTING held-person teacher probability ensembles.
Uses no truth, labels, learned student decisions, new target or external data.
"""
from pathlib import Path
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parent
K=ROOT.parent.parent
CACHE=K.parents[1]/"archives/HAR_20261226/matched_cnn"
SEEDS=(9101,9102,9103,9201,9202,9203)
def inspect():
    out=ROOT/"teacher_boundary_opportunities_v1"
    if out.exists():raise FileExistsError(out)
    results=[]
    for ds in ("UCI","MOT"):
        seen={}
        for h in range(4):
            for seed in SEEDS:
                with np.load(CACHE/(ds+"_body")/f"test_{seed}_{h}.npz",allow_pickle=False) as z:
                    q3,q6,person,row=(z[k] for k in ("Tcnn3","Tcnn6","person","row"))
                assert q3.shape==q6.shape==(len(row),6) and len(row)==len(np.unique(row))
                for q in (q3,q6):
                    assert q.min()>=0 and np.isfinite(q).all()
                    np.testing.assert_allclose(q.sum(1),1,atol=2e-7)
                if h in seen:
                    np.testing.assert_array_equal(seen[h][0],person)
                    np.testing.assert_array_equal(seen[h][1],row)
                else:seen[h]=(person.copy(),row.copy())
                q3=q3.astype("float64");q6=q6.astype("float64")
                m=(q3+q6)/2;d=q6-q3;k=m.argmax(1);ix=np.arange(len(k));pc=m[ix,k]
                # For every competing class l, center-leading class k stays dominant iff
                # (m_k-m_l) >= alpha*(±delta_l ∓delta_k). Equality depends on tie-breaking.
                # Positive first crossing radius. No event asserted at exact tie.
                thresholds=[]
                for sign in (-1,1):
                    denom=sign*(d-d[ix,k,None]);num=pc[:,None]-m
                    cand=np.full_like(d,np.inf)
                    np.divide(num,denom,out=cand,where=denom>0)
                    rho=cand.min(1)
                    for alpha in (.25,.5):
                        pred=(m+sign*alpha*d).argmax(1); near=np.isclose(rho,alpha,atol=1e-10,rtol=0)
                        # Midpoint ties can be handled by actual argmax, threshold only as non-tie verification.
                        assert np.array_equal((pred!=k)[~near],(rho<alpha)[~near])
                    thresholds.append(rho)
                lo_p=(m-.5*d).argmax(1);hi_p=(m+.5*d).argmax(1);lo_s=(m-.25*d).argmax(1);hi_s=(m+.25*d).argmax(1)
                full=lo_p!=hi_p;half=lo_s!=hi_s
                assert not np.any(half & ~full)
                rho=np.minimum(*thresholds)
                for alpha,event in ((.25,half),(.5,full)):
                    near=np.isclose(rho,alpha,atol=1e-10,rtol=0)
                    assert np.array_equal(event[~near],(rho<alpha)[~near])
                for who in np.unique(person):
                    take=person==who
                    results.append((ds,h,seed,who,int(take.sum()),np.mean(full[take]),np.mean(half[take]),np.mean((full&~half)[take]),np.mean((rho[take]<.25))))
        n,nw=(17,5902) if ds=="UCI" else (24,10709)
        assert len(np.unique(np.concatenate([t[0] for t in seen.values()])))==n
        assert len(np.unique(np.concatenate([t[1] for t in seen.values()])))==nw
    r=pd.DataFrame(results,columns=["dataset","fold","seed","person","windows","pure_endpoints_different","half_endpoints_different","difference_removed","threshold_lt_quarter"])
    out.mkdir()
    r.to_csv(out/"by_person_seed.csv",index=False,float_format="%.10f")
    mean=(r.groupby(["dataset","person"])[["pure_endpoints_different","half_endpoints_different","difference_removed","threshold_lt_quarter"]].mean().groupby(level="dataset").mean()*100)
    mean["removed_of_full_disagreement_percent"]=100*mean.difference_removed/mean.pure_endpoints_different
    mean.to_csv(out/"summary_pct.csv",float_format="%.8f")
    print(mean.to_string(index=True))
if __name__=="__main__":inspect()
