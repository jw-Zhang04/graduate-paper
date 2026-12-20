"""Matched scores for one held-out person, or a whole image test set without person IDs."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import log_softmax, softmax

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE/"results"


def center(v, y):
    out = v.copy()
    for label in np.unique(y):
        take = y == label
        out[...,take,:] -= v[...,take,:].mean(-2,keepdims=True)
    return out


def conditional(logits, y, temperature):
    # Softmax without the true class avoids subtracting an almost-unit probability.
    mask = np.eye(logits.shape[-1],dtype=bool)[y]
    other = np.where(mask,-np.inf,logits/temperature)
    wins = other==other.max(-1,keepdims=True)
    return center(softmax(other,axis=-1),y),wins/wins.sum(-1,keepdims=True)


def cos(a,b):
    axes = (-2,-1)
    return (a*b).sum(axes)/(np.linalg.norm(a,axis=axes)*np.linalg.norm(b))


def measure(z,teacher,y,t,alternate=None):
    """z has axes seed, method, sample, class. Teacher arrays contain logits."""
    student,rival = conditional(z,y,t)
    ref,choice = conditional(teacher,y,t)
    idx = np.arange(len(y))
    pred = z.argmax(-1)
    tp = np.eye(z.shape[-1])[pred]
    gold = np.eye(z.shape[-1])[y]
    f = 200*(tp*gold).sum(-2)/np.maximum(1,tp.sum(-2)+gold.sum(0))
    result = dict(F1=f.mean(-1),supported_F1=f[...,np.unique(y)].mean(-1),
                  NLL=-log_softmax(z,axis=-1)[...,idx,y].mean(-1),
                  accuracy=100*(pred==y).mean(-1),errors=(pred!=y).sum(-1),
                  matched_conditional_cos=cos(student,ref),
                  matched_conditional_sq=((student-ref)**2).sum(-1).mean(-1),
                  rival_hit=100*(rival*choice).sum(-1).mean(-1),
                  rival_excess_hit=100*(rival*center(choice,y)).sum(-1).mean(-1))
    if alternate is not None:
        result["other_conditional_cos"] = cos(student,conditional(alternate,y,t)[0])
    assert all(np.isfinite(a).all() for a in result.values())
    return result


def paired_accuracy(changes):
    # Keep the entire vector of seed-specific changes together when resampling images.
    rng = np.random.default_rng(20261220)
    m,n = changes.shape
    vectors,counts = np.unique(changes.T,axis=0,return_counts=True)
    by_seed = rng.multinomial(n,counts/n,20000)@vectors/n
    w = rng.multinomial(m,np.ones(m)/m,20000)/m
    return np.quantile(100*(by_seed*w).sum(1),[.025,.975])


def image_predictions():
    for ds,t in [("mnist",20),("cifar10",2),("mnist_matched",2)]:
        name,_,suffix = ds.partition("_")
        archive = "predictions_matched.npz" if suffix else "predictions.npz"
        with np.load(ROOT/"external"/name/"results"/archive) as f:
            z,ref,y = f["logits"].astype(float),f["teacher_logits"].astype(float),f["labels"]
            seeds,methods = f["seeds"],f["methods"]
            if "temperature" in f:
                assert t==f["temperature"]
        np.testing.assert_array_equal(seeds,[42,43,44])
        np.testing.assert_array_equal(methods,["CE","D","H","E"])
        assert z.shape==(3,4,10000,10) and ref.shape==z.shape[2:] and len(y)==10000
        yield ds,t,z,ref,y,seeds,methods


def images():
    levels,contrasts,ranges = [],[],[]
    for ds,t,z,ref,y,seeds,methods in image_predictions():
        scores = measure(z,ref,y,t)
        correct = z.argmax(-1)==y
        teacher = measure(ref[None,None],ref,y,t)
        levels.append(dict(dataset=ds,seed=42,method="teacher",
                           **{k:v.item() for k,v in teacher.items()}))
        for j,m in enumerate(methods[:-1]):
            delta = correct[:,-1].astype(int)-correct[:,j]
            low,high = paired_accuracy(delta)
            ranges.append(dict(dataset=ds,contrast="E-"+m,accuracy=100*delta.mean(),
                               accuracy_low=low,accuracy_high=high,seeds_up=(delta.mean(1)>0).sum()))
        for i,seed in enumerate(seeds):
            for j,method in enumerate(methods):
                levels.append(dict(dataset=ds,seed=seed,method=method,
                                   **{k:a[i,j] for k,a in scores.items()}))
                if method=="E":
                    continue
                e,b = correct[i,-1],correct[i,j]
                fixed,lost = (e&~b).sum(),(~e&b).sum()
                delta = {k:a[i,-1]-a[i,j] for k,a in scores.items()}
                np.testing.assert_allclose(delta["accuracy"],(fixed-lost)/100,atol=1e-10)
                contrasts.append(dict(dataset=ds,seed=seed,contrast="E-"+method,fixed=fixed,lost=lost,
                                      unchanged=(z[i,-1].argmax(1)==z[i,j].argmax(1)).sum(),**delta))
    OUT.mkdir(exist_ok=True)
    levels,contrasts = pd.DataFrame(levels),pd.DataFrame(contrasts)
    levels.to_csv(OUT/"image_levels.csv",index=False)
    contrasts.to_csv(OUT/"image_pairs.csv",index=False)
    pd.DataFrame(ranges).to_csv(OUT/"image_accuracy.csv",index=False)
    print(levels.groupby(["dataset","method"])[["accuracy","errors","NLL","F1"]].mean().round(5))
    print(contrasts.groupby(["dataset","contrast"]).mean().round(5).to_string())


if __name__=="__main__":
    images()
