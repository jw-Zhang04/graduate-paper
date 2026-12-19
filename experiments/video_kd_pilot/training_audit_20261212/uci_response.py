"""Six prescribed input rotations. These sensitivity scores never replace original scores."""
import numpy as np
import pandas as pd
import torch
from scipy.spatial.transform import Rotation
from scipy.special import logsumexp
from threadpoolctl import threadpool_limits

from uci_check import LOCAL, OUT, read_split, split, ConvHAR, predict, normalized
from uci_diagnostics import CLASSES


def windows(raw,scaler):
    yield "identity",normalized(raw,scaler)
    x=raw.reshape(len(raw),3,3,128)
    for i,axis in enumerate("XYZ"):
        for angle in (-15,15):
            R=Rotation.from_rotvec(np.eye(3)[i]*np.deg2rad(angle)).as_matrix().astype("f4")
            rotated=R@x
            np.testing.assert_allclose(np.linalg.norm(rotated,axis=2),np.linalg.norm(x,axis=2),
                                       rtol=1e-5,atol=1e-6)
            yield f"{axis}{angle:+d}",normalized(rotated.reshape(raw.shape),scaler)


def metrics(logits,truth,people,ref):
    z=logits.numpy().astype(float)
    y=truth.numpy()
    pred=z.argmax(1)
    loss=logsumexp(z,axis=1)-z[np.arange(len(y)),y]
    cm=np.bincount(y*6+pred,minlength=36).reshape(6,6)
    data=dict(f1=(2*cm.diagonal()/(cm.sum(0)+cm.sum(1))).mean(),acc=(pred==y).mean(),
              change=(ref!=pred).mean(),nll=loss.mean())
    classes=[]
    for who in np.unique(people):
        for label,name in enumerate(CLASSES):
            use=(people==who)&(y==label)
            n=use.sum()
            if not n:
                raise ValueError((who,label))
            counts=np.bincount(pred[use],minlength=6)
            classes.append(dict(person=who,label=name,n=n,nll=loss[use].mean(),recall=counts[label]/n,
                changed=int((pred[use]!=ref[use]).sum()),**dict(zip(CLASSES,counts))))
    return data,classes


def response():
    x,y,people=read_split("train")
    scores,detail=[],[]
    for design,k in (("A",1121212),("B",1121221)):
        groups=np.array_split(np.random.default_rng(k).permutation(np.unique(people)),5)
        for f,ids in enumerate(groups):
            _,va,_,vx,scaler=split(x,people,ids)
            test=list(windows(x[va],scaler))
            assert torch.equal(vx,test[0][1])
            for method in ("ce","kd","kd20","rotate"):
                if method=="kd20":
                    base=LOCAL/f"uci_early_{design}"
                elif method=="rotate" or design=="B":
                    base=LOCAL/f"uci_{design}"
                else:
                    base=LOCAL/"uci"
                for seed in range(12001,12004):
                    root=base/f"{f}_{method}_{seed}"
                    model=ConvHAR(8)
                    model.load_state_dict(torch.load(root/"states.pt",weights_only=True)[160])
                    with np.load(root/"predictions.npz") as z:
                        ref=z["160"]
                        np.testing.assert_array_equal(z["people"],people[va])
                        np.testing.assert_array_equal(z["y"],y[va].numpy())
                    for direction,inputs in test:
                        logits=predict(model,inputs)
                        if direction=="identity":
                            np.testing.assert_array_equal(logits.numpy(),ref)
                        r,c=metrics(logits,y[va],people[va],ref.argmax(1))
                        key=dict(design=design,fold=f,seed=seed,method=method,rotation=direction)
                        scores.append(dict(**key,**r))
                        detail.extend(dict(**key,**v) for v in c)
            print(design,f,len(scores),flush=True)
    scores=pd.DataFrame(scores)
    classes=pd.DataFrame(detail)
    assert len(scores)==2*5*3*4*7 and len(classes)==2*21*3*4*7*6
    scores.to_csv(OUT/"rotation_scores.csv",index=False)
    classes.to_csv(OUT/"rotation_classes.csv.gz",index=False)
    select=classes[(classes.person==14)&(classes.label=="walking")]
    counts=select.groupby(["design","method","rotation"])[["n","changed",*CLASSES]].sum()
    counts.to_csv(OUT/"walking14.csv")
    means=scores.groupby(["design","method","rotation"])[["f1","acc","change","nll"]].mean()
    means.to_csv(OUT/"rotation_means.csv")
    print(counts.loc[(slice(None),"ce"),:].to_string())
    print(means.drop("identity",level="rotation").groupby(level=[0,1]).mean().round(4))


def participants():
    # Prespecified equal-person scores. Every person contributes one out-of-fold score per seed.
    main=pd.read_csv(OUT/"early_subjects.csv")
    extra=pd.read_csv(OUT/"replication_subjects.csv").query("method=='rotate'")
    df=pd.concat([main,extra])
    assert len(df)==2*21*3*4*5 and not df.duplicated(["design","seed","method","person","epoch"]).any()
    by_person=df.groupby(["design","epoch","method","person"])[["f1","acc","nll"]].mean()
    by_person.to_csv(OUT/"all_person_means.csv")
    by_person.groupby(level=["design","epoch","method"]).mean().to_csv(OUT/"people_equal.csv")
    weights=np.random.default_rng(7121220).multinomial(21,np.full(21,1./21),size=20000)/21
    rows=[]
    for design,sub in [("A",by_person.loc["A"]),("B",by_person.loc["B"]),
                       ("both",by_person.groupby(level=["epoch","method","person"]).mean())]:
        for metric in ("f1","nll"):
            wide=sub[metric].unstack("person").sort_index(axis=1)
            assert wide.shape==(20,21) and not wide.isna().any().any()
            def record(title,u):
                delta=u.to_numpy()
                a,b=np.quantile(weights@delta,[.025,.975])
                rows.append(dict(design=design,metric=metric,contrast=title,estimate=delta.mean(),
                                 median=np.median(delta),positive=(delta>0).sum(),low=a,high=b))
            for arm in ("ce","kd","kd20","rotate"):
                record(f"{arm}_160-40",wide.loc[(160,arm),:]-wide.loc[(40,arm),:])
            for e in (40,160):
                for arm,base in (("kd","ce"),("kd20","kd"),("kd20","ce"),("rotate","ce")):
                    record(f"{arm}-{base}_{e}",wide.loc[(e,arm),:]-wide.loc[(e,base),:])
    out=pd.DataFrame(rows)
    out.to_csv(OUT/"person_intervals.csv",index=False)
    print(out.query("design=='both'").round(5).to_string(index=False))


if __name__=="__main__":
    torch.set_num_interop_threads(1)
    with threadpool_limits(limits=1):
        # Match original two-thread CPU reductions for float32 validation outputs.
        torch.set_num_threads(2)
        participants()
        response()
