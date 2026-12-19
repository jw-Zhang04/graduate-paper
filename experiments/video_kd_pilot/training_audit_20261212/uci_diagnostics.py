"""Audit UCI HAR numerical scoring and identify the classes behind subject-level changes."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logsumexp, softmax
from sklearn.metrics import log_loss, f1_score
from threadpoolctl import threadpool_limits
from source_audit import RESULTS, LOCAL

OUT = RESULTS/"uci"
CACHE = LOCAL/"uci"
CLASSES = ["walking","upstairs","downstairs","sitting","standing","laying"]


def audit(complete):
    rows, classes = [], []
    for file in sorted(CACHE.glob("*/scores.csv")):
        scores = pd.read_csv(file).query("part=='val'")
        people = pd.read_csv(file.parent/"subjects.csv")
        with np.load(file.parent/"predictions.npz") as z:
            y, ids = z["y"],z["people"]
            for task in scores.itertuples():
                m=z[str(task.epoch)].astype(float)
                prob=softmax(m,axis=1)
                loss=logsumexp(m,axis=1)-m[np.arange(len(y)),y]
                pred=m.argmax(1)
                assert np.isfinite(loss).all() and np.isfinite(prob).all()
                assert abs(loss.mean()-task.nll) < 2e-6
                for who in [-1,*np.unique(ids)]:
                    select = ids==who if who>=0 else np.ones(len(y),bool)
                    idx = np.flatnonzero(select)
                    info=dict(fold=task.fold,method=task.method,seed=task.seed,epoch=task.epoch,person=who)
                    p=prob[idx]
                    subset=y[idx]
                    actual=loss[idx]
                    original=task.nll if who<0 else people[(people.epoch==task.epoch)&(people.person==who)].nll.item()
                    clipped=log_loss(subset,p)
                    sat=np.finfo(p.dtype).eps
                    pc=np.clip(p,sat,1.-sat)
                    pc /= pc.sum(axis=1,keepdims=True)
                    reproduced=-np.log(pc[np.arange(len(pc)),subset]).mean()
                    assert abs(reproduced-clipped)<1e-10
                    assert abs(original-actual.mean())<2e-6
                    rows.append(dict(**info,n=len(idx),max_loss=actual.max(),
                              under_eps=int((p[np.arange(len(p)),subset]<sat).sum()),
                              recompute_error=abs(original-actual.mean()),nll=actual.mean(),
                              log_loss_clipped=clipped,clipping_bias=actual.mean()-clipped,
                              f1=f1_score(subset,pred[idx],average="macro"),
                              confident_misses=int(((p.max(1)>=.9)&(pred[idx]!=subset)).sum())))
                    if who < 0:
                        continue
                    for label,name in enumerate(CLASSES):
                        ix=idx[subset==label]
                        counts=np.bincount(pred[ix],minlength=6)
                        classes.append(dict(**info,label=name,n=len(ix),recall=counts[label]/len(ix),
                                       nll=loss[ix].mean(),**dict(zip(CLASSES,counts))))
    df=pd.DataFrame(rows)
    c=pd.DataFrame(classes)
    if complete:
        assert len(df)==(21+5)*(3+2*6*5)
        df.to_csv(OUT/"numeric_check.csv.gz",index=False)
        c.to_csv(OUT/"confusions.csv.gz",index=False)
        means=c.groupby(["method","epoch","person","label"])[["recall","nll"]].mean()
        means.to_csv(OUT/"subject_classes.csv")
    print("checked",len(df),"above clipping limit",(df.under_eps>0).sum(),
          "max absolute error vs cross-entropy",df.recompute_error.max())
    print(df.nlargest(4,"clipping_bias")[["fold","method","seed","epoch","person","under_eps","max_loss","nll","clipping_bias"]].round(5).to_string(index=False))
    print(c.query("fold==1 and epoch==160").groupby(["person","label"]).recall.mean().unstack().round(3))
    return df


def signals():
    from uci_check import read_split
    x,y,person=read_split("train")
    y=y.numpy()
    # Check raw duplicate half-windows exactly. This does not establish independence.
    same=person[1:]==person[:-1]
    aligned=(x[1:,:,:64]==x[:-1,:,64:]).all((1,2))
    print("exact consecutive half-window matches",int((same&aligned).sum()),int((~same&aligned).sum()))
    halves=np.ascontiguousarray(np.concatenate((x[:,:,:64],x[:,:,64:]),axis=0))
    raw=halves.reshape(len(halves),-1).view(np.dtype((np.void,9*64*halves.itemsize))).ravel()
    ids=np.unique(raw,return_inverse=True)[1].ravel()
    half=pd.DataFrame(dict(id=ids,person=np.tile(person,2)))
    cross=int(half.groupby("id").person.nunique().gt(1).sum())
    pd.DataFrame([dict(windows=len(x),subjects=len(np.unique(person)),
        within_consecutive_exact_half=int((aligned&same).sum()),
        between_consecutive_exact_half=int((aligned&~same).sum()),
        distinct_half_patterns=len(np.unique(ids)),shared_by_multiple_people=cross)
        ]).to_csv(OUT/"window_check.csv",index=False)
    rows=[]
    for who in np.unique(person):
        for label,name in enumerate(CLASSES):
            m=(person==who)&(y==label)
            gravity=x[m,6:9].astype(float)-x[m,:3]
            xyz=gravity.mean(axis=(0,2))
            dist=np.linalg.norm(gravity.mean(2),axis=1)
            rows.append(dict(person=who,label=name,n=int(m.sum()),mean_g=dist.mean(),
                         gx=xyz[0],gy=xyz[1],gz=xyz[2],body_rms=np.sqrt(np.square(x[m,:3]).mean()),
                         gyro_rms=np.sqrt(np.square(x[m,3:6]).mean())))
    frame=pd.DataFrame(rows)
    frame.to_csv(OUT/"sensor_summary.csv",index=False)
    print(frame.query("label=='standing'")[["person","gx","gy","gz"]].round(3).to_string(index=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--partial",action="store_true")
    parser.add_argument("--signals",action="store_true")
    args=parser.parse_args()
    with threadpool_limits(limits=1):
        audit(not args.partial)
        if args.signals:
            signals()
