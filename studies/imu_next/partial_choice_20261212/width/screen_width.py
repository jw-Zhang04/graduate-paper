"""Compare feature-only screens against the correct recording-group partition, with fixed fits."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from train_width import HERE, WIDTHS, METHODS, SEEDS, PRIVATE, PANELS, index_by_turn, tables, meta, macro
from choose_width import read, by_seed, best, write
from audit_extrema import audit
from outer import route_one

RULES=("all","exact","extrema","other_record")
ORDER=np.array([1,2,0])


def row_key(x):
    assert x.dtype==np.float32 and x.shape[1]==52 and np.isfinite(x).all()
    compact=np.ascontiguousarray(x.copy())
    compact[compact==0]=0.
    return compact.view(np.dtype("V"+str(52*4))).ravel()


def flags(dev,idx,audio,f):
    # Dimensions are width, screening rule, direction, A/B, recording, and endpoint.
    mask=np.zeros((3,len(RULES),2,2,len(idx),2),bool)
    visited=np.zeros_like(mask[:,0])
    winner=np.zeros_like(visited)
    mask[:,3,:,0]=True
    for turn in range(6):
        tr,a,b=index_by_turn(dev,f,turn)
        assert np.array_equal(tr[::4],3*a+1)
        query=np.r_[a,b]
        d=turn//3
        for h in range(3):
            x=audio[h].reshape(-1,52)[tr]
            v=audio[h,query][:,[0,2]].reshape(-1,52)
            exact=np.isin(row_key(v),row_key(x)).reshape(2,len(a),2)
            assert not exact[1].any() and (exact[0]==(h==2)).all()
            info=audit(x[:,26:],v[:,26:])
            check=info.flag.to_numpy().reshape(2,len(a),2).astype(bool)
            found=info.reference_row.to_numpy().reshape(2,len(a),2)
            same=found[0]==4*np.arange(len(a))[:,None]
            for side,ids in enumerate([a,b]):
                pos=np.searchsorted(idx,ids)
                np.testing.assert_array_equal(ids,idx[pos])
                assert not visited[h,d,side,pos].any()
                visited[h,d,side,pos]=True
                mask[h,1,d,side,pos]=exact[side]
                mask[h,2,d,side,pos]=check[side]
                if side==0:
                    winner[h,d,side,pos]=same
    assert visited.all()
    return mask,winner


def panel(dev,f,audio):
    t,p,fit=read(dev,f)
    unfiltered=by_seed(t,p)
    mask,winner=flags(dev,t.index.to_numpy(),audio,f)
    truth=np.tile(np.repeat(t.class_id.to_numpy(),2),2)
    checks=[]
    choices=np.empty((3,len(RULES)),np.int8)
    for h,width in enumerate(WIDTHS):
        for j,rule in enumerate(RULES):
            both=mask[h,j]
            scores=[]
            ncls=[]
            for d in (0,1):
                keep=~both[d].ravel()
                test=p[h,d].reshape(3,len(SEEDS),-1)[:,:,keep]
                y=truth[keep]
                s=macro(y,test)
                scores.append(s)
                ncls.append(len(np.unique(y)))
                assert keep.any()
            s=np.mean(scores,axis=0)
            if rule=="other_record":
                np.testing.assert_allclose(s.T,unfiltered[h,:,:,1],atol=1e-9)
            mean=s.mean(axis=1)
            choices[h,j]=ORDER[best(mean[ORDER])]
            diff=s[0]-s[1]
            checks.append(dict(panel=f,width=width,screen=rule,
                queries_A=both[:,0].size,queries_B=both[:,1].size,excluded_A=both[:,0].sum(),
                excluded_B=both[:,1].sum(),located_A=winner[h,:,0].sum() if j==2 else np.nan,
                shared_A=int((h>0)*both[:,0].size),kept=(~both).sum(),min_classes=min(ncls),
                first20=diff[:20].mean(),last20=diff[20:].mean(),gap=diff.mean(),
                native=mean[0],common_g=mean[1],rms=mean[2],selected=METHODS[choices[h,j]],
                positive_seeds=(diff>1e-9).sum(),negative_seeds=(diff< -1e-9).sum()))
    return checks,choices


def choose(cache):
    d=meta("dev")
    with np.load(cache/PRIVATE/"width"/"dev.npz") as a:
        np.testing.assert_array_equal(a["record"],d.record)
        np.testing.assert_array_equal(a["lengths"],WIDTHS)
        x=a["audio"]
    rows,decisions=[],[]
    for f in PANELS:
        result,c=panel(d,f,x)
        rows.extend(result)
        decisions.append(c)
    joint=np.stack(decisions)
    with np.load(HERE/"selection.npz") as z:
        np.testing.assert_array_equal(z["panels"],PANELS)
        assert z["rules"][1]=="all_B"
        np.testing.assert_array_equal(joint[:,:,3],z["chosen"][:,:,0,1])
    write("screen",rows)
    np.savez_compressed(HERE/"screen.npz",chosen=joint,panels=PANELS,rules=RULES,widths=WIDTHS,methods=METHODS)
    print(pd.DataFrame(rows).query("panel==-1")[
        ["width","screen","excluded_A","excluded_B","located_A","kept","gap","selected"]].round(4).to_string(index=False))


def score():
    from evaluate_width import read as outer_read
    with np.load(HERE/"screen.npz") as z:
        for k,v in (("panels",PANELS),("rules",RULES),("widths",WIDTHS),("methods",METHODS)):
            np.testing.assert_array_equal(z[k],v)
        chosen=z["chosen"]
    frozen=pd.read_csv(HERE/"screen.csv").selected.to_numpy().reshape(chosen.shape)
    np.testing.assert_array_equal(frozen,np.array(METHODS)[chosen])
    t=tables()[-1]
    output=outer_read(t)
    ref=pd.read_csv(HERE/"outer_scores.csv").query("rule=='all_B'").set_index(["regime","batch","width"])
    rows=[]
    for r,regime in enumerate(("known","held_person")):
        for h,length in enumerate(WIDTHS):
            routes=chosen[:1,h] if r==0 else chosen[1:,h]
            for batch in ("original","additional"):
                use=t.batch.to_numpy()==batch
                subset=t[use].reset_index(drop=True)
                p=output[r,h][:,:,use]
                pred=route_one(subset,p,routes)
                byseed=macro(np.repeat(subset.class_id.to_numpy(),3),pred.reshape(len(RULES),p.shape[1],-1))
                s=byseed.mean(axis=1)
                np.testing.assert_allclose(s[3],ref.loc[(regime,batch,length),"score"],atol=1e-7)
                for j,name in enumerate(RULES):
                    rows.append(dict(regime=regime,width=length,batch=batch,screen=name,
                                     same_chosen_panels=(routes[:,j]==routes[:,3]).sum(),
                                     panels=len(routes),score=s[j],minus_all=s[j]-s[0],minus_other=s[j]-s[3]))
    write("screen_outer",rows)
    print(pd.DataFrame(rows).query("screen=='extrema'").round(4).to_string(index=False))


if __name__=="__main__":
    ap=ArgumentParser()
    ap.add_argument("cache",type=Path)
    ap.add_argument("stage",choices=("inner","outer"))
    args=ap.parse_args()
    with threadpool_limits(limits=1):
        choose(args.cache) if args.stage=="inner" else score()
