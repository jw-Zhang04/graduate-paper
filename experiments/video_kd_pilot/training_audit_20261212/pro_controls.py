"""Fit the two additional supervision controls from the review, with new group constraints."""
import argparse
import sys
import numpy as np
import pandas as pd
from scipy.special import expit,logit
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits

from partitions import T, SEEDS, OLD, coded_targets, split_indices
from source_audit import RESULTS, DATA, development
from regroup import OUT, read_corrected, SCHEMES

MATCHED=T/"review_dec12/matched"
sys.path.insert(0,str(MATCHED))
from matched_donor import initial_crossing,refine

MAPS=(11231,11232,11233)


def match_moments(q,g,tier,donor,target_distance,seed):
    """Additional constrained search when single within-tier swaps stall.

    A swap preserves the total crossing count when either the recipients
    or the two donors share a tier. Pair two disjoint swaps to refine both
    moments together. No validation data enter the objective.
    """
    n=len(g)
    ii=np.arange(n)
    u,v=np.triu_indices(n,1)
    same=g==g[donor]
    distance=np.abs(q[:,None,:]-q[None,:,:])
    moments=np.stack((distance.mean(2),np.square(distance).mean(2)),axis=-1)
    goal=np.array([target_distance.mean(),np.mean(target_distance**2)])
    scale=np.array([1.,.5/np.sqrt(goal[1])])
    cost=moments*scale/n
    rng=np.random.default_rng(seed)
    for it in range(120):
        current=moments[ii,donor].mean(0)
        gap=np.array([current[0]-goal[0],np.sqrt(current[1])-np.sqrt(goal[1])])
        if np.max(abs(gap))<1e-5:
            return donor
        err=(current-goal)*scale
        ok=((tier[u]==tier[v])|(tier[donor[u]]==tier[donor[v]]))
        ok &= (donor[u]!=v)&(donor[v]!=u)
        ok &= ((g[u]==g[donor[v]])==same[u])&((g[v]==g[donor[u]])==same[v])
        a,b=u[ok],v[ok]
        da,db=donor[a],donor[b]
        change=cost[a,db]+cost[b,da]-cost[a,da]-cost[b,db]
        norms=np.sum((change+err)**2,axis=1)
        k=norms.argmin()
        swaps=[k]
        if norms[k] >= err@err-1.e-20 or np.max(abs(gap))<.0001:
            # Nearest complementary changes give a two-swap move.
            tree=cKDTree(change)
            sample=rng.choice(len(change),min(4000,len(change)),replace=False)
            dst,j=tree.query(-err-change[sample],k=4)
            i=np.broadcast_to(sample[:,None],j.shape)
            independent=(a[i]!=a[j])&(a[i]!=b[j])&(b[i]!=a[j])&(b[i]!=b[j])
            dst[~independent]=np.inf
            best=np.unravel_index(dst.argmin(),dst.shape)
            if dst[best]**2 < min(norms[k], err@err):
                swaps=[i[best],j[best]]
            elif norms[k]>=err@err-1.e-20:
                swaps=[rng.integers(len(a))]
        for choice in swaps:
            l,r=a[choice],b[choice]
            donor[l],donor[r]=donor[r],donor[l]
    raise RuntimeError(f"Unmatched moments after constrained search: {gap}")


def indices(groups,truth,margin,key):
    q=expit(margin/2)
    confidence=expit((2*truth[:,None]-1)*margin/2).mean(1)
    tier=np.ones(len(q),dtype=int)
    quarter=np.ones(len(q),dtype=int)
    for label in (0,1):
        ix=np.flatnonzero(truth==label)
        order=ix[np.argsort(confidence[ix],kind="stable")]
        tier[order[:len(ix)//2]]=0
        quarter[order[:len(ix)//4]]=0
    def shuffle(tag):
        rng=np.random.default_rng(key)
        donor=np.empty(len(tag),dtype=int)
        for value in np.unique(tag):
            ix=rng.permutation(np.flatnonzero(tag==value))
            donor[ix]=np.roll(ix,1)
        return donor
    return q,tier,quarter,shuffle(truth),shuffle(truth*2+tier)


def mean_prob(q,y,tier):
    bins=2*y+tier
    out=np.empty_like(q)
    for tag in np.unique(bins):
        ix=np.flatnonzero(bins==tag)
        out[ix]=(q[ix].sum(0)-q[ix])/(len(ix)-1)
    return out


def controls(s,f,part,m,rows):
    groups=part.group.to_numpy()
    truth=part.label.to_numpy()
    clips=pd.Index(part["clip"])
    if s=="A":
        old=pd.read_csv(MATCHED/"results"/f"candidate_fold{f}.csv").set_index("clip").loc[clips]
    refs=coded_targets(s,f,part,m)
    donors={}
    for key in MAPS:
        q,tier,quarter,whole,within=indices(groups,truth,m,key)
        assert np.array_equal(refs["shuffle"+str(key)],m[whole])
        assert np.array_equal(refs["tier"+str(key)],m[within])
        output=np.empty(len(m),dtype=int)
        for label in (0,1):
            ix=np.flatnonzero(truth==label)
            prob,band,g=q[ix],tier[ix],groups[ix]
            tier_perm=pd.Index(ix).get_indexer(within[ix])
            assert np.array_equal(np.sort(tier_perm),np.arange(len(ix)))
            target=abs(prob-prob[tier_perm])
            n_cross=int((tier[whole[ix]]!=band).sum())
            assert n_cross%2==0
            if s=="A":
                new=pd.Index(clips[ix]).get_indexer(old[str(key)].iloc[ix])
                attempt=0
            else:
                init=initial_crossing(prob,g,band,tier_perm,n_cross//2)
                for attempt in range(1,6):
                    try:
                        algorithm=refine if attempt==1 else match_moments
                        new=algorithm(prob,g,band,init.copy(),target,
                                      20261212+f*6+label*3+key+(attempt-1)*10000)
                        break
                    except RuntimeError as problem:
                        print("retry",s,f,label,key,attempt,problem,flush=True)
                        if attempt==5:
                            raise
            assert np.array_equal(np.sort(new),np.arange(len(ix)))
            assert (new!=np.arange(len(ix))).all()
            assert np.array_equal(g==g[new],g==g[tier_perm])
            assert (band!=band[new]).sum()==n_cross
            dist=abs(prob-prob[new])
            gap1=abs(target.mean()-dist.mean())
            gap2=abs(np.sqrt(np.mean(target**2))-np.sqrt(np.mean(dist**2)))
            assert gap1<1e-5 and gap2<1e-5
            output[ix]=ix[new]
            rows.append(dict(scheme=s,fold=f,label=label,mapping=key,n=len(ix),cross_tier=n_cross,
                             same_group=int((g==g[new]).sum()),attempts=attempt,abs_gap=gap1,rms_gap=gap2,
                             avg_target_dose=target.mean(),avg_matched_dose=dist.mean(),
                             rms_target_dose=np.sqrt(np.mean(target**2)),rms_matched_dose=np.sqrt(np.mean(dist**2)),
                             avg_per_view_mismatch=abs(dist-target).mean()))
        donors[str(key)]=part.index.to_numpy()[output]
    mean=mean_prob(q,truth,tier)
    q25=mean_prob(q,truth,quarter)
    np.testing.assert_allclose(mean,expit(refs["mean"]/2),atol=1.e-13,rtol=0)
    frame=pd.DataFrame(dict(scheme=s,fold=f,row=part.index.to_numpy(),tier=tier,quarter=quarter,
                            q25_raw=2*logit(q25[:,0]),q25_flip=2*logit(q25[:,1]),**donors))
    return frame,dict(scheme=s,fold=f,n=len(part),sse_half=np.square(mean-q).sum(),sse_quarter=np.square(q25-q).sum())


def read(root):
    if root==OUT:
        d,table=read_corrected()
    else:
        d=development()
        table=pd.read_csv(root/"partitions.csv")
    return d,table,pd.read_csv(root/"hints.csv.gz", float_precision="round_trip")


def prepare(root):
    d,table,hints=read(root)
    stats,frames,summary=[],[],[]
    for s in (SCHEMES if root==OUT else "A"):
        for f in range(4):
            tr,_=split_indices(d,table,s,f)
            sub=hints[(hints.scheme==s)&(hints.fold==f)&~hints.inner]
            assert np.array_equal(sub.row,tr)
            a,row=controls(s,f,d.iloc[tr],sub[["raw","flip"]].to_numpy(),stats)
            frames.append(a)
            summary.append(row)
        print("checked",s,flush=True)
    design=pd.DataFrame(stats)
    design.to_csv(root/"matched_checks.csv", index=False)
    pd.concat(frames).to_csv(root/"pro_targets.csv.gz", index=False)
    df=pd.DataFrame(summary)
    df.to_csv(root/"quarter_sse.csv",index=False)
    print("assignments",design.n.sum(),"max gaps",design.abs_gap.max(),design.rms_gap.max(),
          "SSE reduction",1-df.sse_quarter.sum()/df.sse_half.sum(),flush=True)


def train(root):
    from students import configure, fit, fold_data
    import torch
    configure()
    d,table,hints=read(root)
    plan=pd.read_csv(root/"pro_targets.csv.gz",float_precision="round_trip")
    rgb=np.load(DATA/"rlvs_full_rgb.npy",mmap_mode="r")
    receipts=[]
    for s in (SCHEMES if root==OUT else "A"):
        for f in range(4):
            data=fold_data(d,table,hints,rgb,s,f)
            sub=plan[(plan.scheme==s)&(plan.fold==f)]
            assert np.array_equal(sub.row,data["tr"])
            m=torch.tensor(sub[["q25_raw","q25_flip"]].to_numpy(),dtype=torch.float32,device="cuda")
            data["hints"]["quarter"]=torch.stack([-m/2,m/2],dim=-1)
            for key in MAPS:
                ids=pd.Index(sub.row).get_indexer(sub[str(key)])
                assert np.array_equal(np.sort(ids),np.arange(len(sub)))
                data["hints"][f"matched{key}"]=data["hints"]["kd"][ids]
            for seed in (SEEDS[:6] if root==OUT else OLD):
                keys=[MAPS[(seed-SEEDS[0])%3]] if root==OUT else MAPS
                for arm in ("quarter",*(f"matched{k}" for k in keys)):
                    result=fit("pro",s,f,seed,arm,seed,data)
                    receipts.append({**result["config"],"seconds":result["seconds"]})
            print("review controls",s,f,len(receipts),flush=True)
    pd.DataFrame(receipts).to_csv(root/"runs_pro.csv",index=False)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=["prepare","train"])
    args=parser.parse_args()
    for root in (RESULTS,OUT):
        if args.stage=="prepare":
            with threadpool_limits(limits=1):
                prepare(root)
        else:
            train(root)
