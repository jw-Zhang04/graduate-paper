"""Paired intervals by seed and by shared evaluation component, keeping all fits fixed."""
import argparse
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t
from threadpoolctl import threadpool_limits

from collect import metrics, predictions, read_scores
from partitions import GRID, SEEDS
from regroup import OUT, SCHEMES, read_corrected
from source_audit import RESULTS

FIELDS = ["f1","auc","acc","nll"]
DRAWS = 20000


@lru_cache(maxsize=8)
def packed(root, stage):
    return predictions(root, stage)


def get(root, stage, s, f, seed, arm, epoch):
    # Unaffected folds keep their existing fit and prediction vectors.
    if stage == "tail" and (s,f,seed,seed,arm) not in packed(root,stage):
        stage = "primary"
    return packed(root,stage)[s,f,seed,seed,arm][0], packed(root,stage)[s,f,seed,seed,arm][1][GRID.index(epoch)]


def prepare(y,g,m):
    """Aggregate per-model confusion contributions and group-pair concordances."""
    a,b = np.flatnonzero(y==1), np.flatnonzero(y==0)
    assert len(a) and len(b)
    n = int(g.max()+1)
    group = np.eye(n)[g]
    tp = (m[:,a]>0) @ group[a]
    tn = (m[:,b]<=0) @ group[b]
    nll = np.logaddexp(0,m*(1-2*y)).mean(0) @ group
    differences = m[:,a,None] - m[:,None,b]
    wins = np.mean(.5 + .5*np.sign(differences),axis=0,dtype=np.float64)
    units = (n*g[a,None] + g[None,b]).ravel()
    auc = np.bincount(units, wins.ravel(), minlength=n*n).reshape(n,n)
    return tp.T, tn.T, nll, auc


def evaluate_pair(y, label, left, right, weights):
    # weights are a common draw across all folds, seeds, arms, epochs and schemes.
    present, g = np.unique(label, return_inverse=True)
    g = g.ravel()
    w = np.ascontiguousarray(weights[:,present])
    p = w @ np.bincount(g, weights=y, minlength=len(present))
    n = w @ np.bincount(g, weights=1-y, minlength=len(present))
    valid = (p>0)&(n>0)
    total = p+n
    def count(tp,tn):
        a = w@tp
        b = w@tn
        wrong = total[:,None]-a-b
        # Marginal sensitivity permits a missing class. Its F1 is then zero.
        f1 = (np.divide(a,2*a+wrong,out=np.zeros_like(a),where=(2*a+wrong)>0) +
              np.divide(b,2*b+wrong,out=np.zeros_like(b),where=(2*b+wrong)>0)).mean(axis=1)
        return f1,(a+b).mean(axis=1)/total
    la,lb,loss1,auc1 = prepare(y,g,left)
    ra,rb,loss2,auc2 = prepare(y,g,right)
    with np.errstate(divide="ignore", invalid="ignore"):
        f1,acc1 = count(la,lb)
        f2,acc2 = count(ra,rb)
        auc = np.einsum("ij,ij->i", w @ (auc1-auc2), w)/(p*n)
        nll = (w @ (loss1-loss2))/total
    result = np.column_stack([f1-f2,auc,acc1-acc2,nll])
    result[~valid,1] = np.nan
    result[total==0] = np.nan
    # Unit weights must match direct per-model scoring, including tied margins.
    x,z = metrics(y,left), metrics(y,right)
    seed = np.stack([x[c]-z[c] for c in FIELDS],axis=1)
    np.testing.assert_allclose(result[0], seed.mean(0), atol=1e-12, rtol=0)
    return result, seed


def draw_weights(k, draws):
    rng = np.random.default_rng(1121213)
    return np.vstack([np.ones((1,k)), 1.-np.eye(k),
                      rng.multinomial(k,np.full(k,1./k),size=draws),
                      rng.exponential(size=(draws,k))])


def summarize_seed(diff):
    avg = diff.mean()
    se = diff.std(ddof=1)/np.sqrt(len(diff))
    err = t.ppf(.975, len(diff)-1)*se
    return dict(estimate=avg, seed_sd=diff.std(ddof=1), seed_t_low=avg-err, seed_t_high=avg+err,
                positive_seeds=int((diff>0).sum()), n_seeds=len(diff), min_seed=diff.min(), max_seed=diff.max())


def contrast(name, schemes, seeds, getter, corrected_groups, y, weights, draws):
    effects, paired, parts = [], [], []
    for s in schemes:
        for f in range(4):
            left, right = [], []
            va = None
            for seed in seeds:
                (a,l),(b,r) = getter(s,f,seed)
                if va is None:
                    va = a
                assert np.array_equal(a,b) and np.array_equal(va,a)
                left.append(l)
                right.append(r)
            values, seed_effects = evaluate_pair(y[va],corrected_groups[va],np.stack(left),np.stack(right),weights)
            effects.append(values)
            paired.append(seed_effects)
            parts.extend([dict(contrast=name,scheme=s,fold=f,seed=seed,**dict(zip(FIELDS,row)))
                          for seed,row in zip(seeds,seed_effects)])
    values = np.mean(effects,axis=0)
    paired = np.stack(paired).reshape(len(schemes),4,len(seeds),len(FIELDS))
    k = weights.shape[1]
    drop, bootstrap, exp = values[1:k+1], values[k+1:k+1+draws], values[k+1+draws:]
    assert np.isfinite(exp).all() and np.isfinite(drop).all()
    valid = np.isfinite(bootstrap).all(axis=1)
    assert valid.sum()>draws/4
    biggest=int(np.bincount(corrected_groups).argmax())
    rows = []
    for j, field in enumerate(FIELDS):
        seed = paired[:,:,:,j].mean((0,1))
        if isinstance(seeds[0],tuple):
            # In the historical P2 design, repeat each seed across three maps.
            seed=pd.Series(seed).groupby([k[0] for k in seeds]).mean().to_numpy()
        scheme = paired[:,:,:,j].mean((1,2))
        np.testing.assert_allclose(seed.mean(),values[0,j],atol=1e-12,rtol=0)
        lo,hi = np.quantile(bootstrap[valid,j],[.025,.975])
        elo,ehi = np.quantile(exp[:,j],[.025,.975])
        usable = np.isfinite(bootstrap[:,j])
        ulo,uhi = np.quantile(bootstrap[usable,j],[.025,.975])
        rows.append(dict(contrast=name, metric=field, **summarize_seed(seed), positive_schemes=int((scheme>0).sum()),
                         n_schemes=len(scheme), min_scheme=scheme.min(), max_scheme=scheme.max(),
                         group_low=lo,group_high=hi,valid=int(valid.sum()),draws=draws,
                         metric_low=ulo,metric_high=uhi,metric_valid=int(usable.sum()),
                         exponential_low=elo,exponential_high=ehi,
                         omit_min=drop[:,j].min(),omit_max=drop[:,j].max(),omit_biggest=drop[biggest,j],
                         positive_folds=int((paired[:,:,:,j].mean(2)>0).sum()),
                         positive_cells=int((paired[:,:,:,j]>0).sum())))
    return rows,parts


def comparisons(root, stage):
    schemes = SCHEMES if root==OUT else "ABCDE"
    p = "primary"
    def arm(s1,a,epoch,s2,b,epoch2=None):
        return lambda s,f,seed: (get(root,s1,s,f,seed,a,epoch), get(root,s2,s,f,seed,b,epoch2 or epoch))
    if stage == "primary":
        for e in (15,30):
            yield f"kd-ce_{e}",schemes,SEEDS,arm(p,"kd",e,p,"ce")
        for method in ("ce","kd"):
            yield f"{method}_30-15",schemes,SEEDS,arm(p,method,30,p,method,15)
        yield "kd30-ce15",schemes,SEEDS,arm(p,"kd",30,p,"ce",15)
    if stage == "strong":
        for e in (15,30):
            yield f"strong_kd-ce_{e}","MNO",SEEDS[:6],arm(stage,"kd",e,stage,"ce")
    if stage == "aligned":
        for e in (15,30):
            for method in ("same_input","scale_match"):
                for ref in ("kd","ce"):
                    yield f"{method}-{ref}_{e}",schemes,SEEDS[:6],arm(stage,method,e,p,ref)
            yield f"same_input-scale_match_{e}",schemes,SEEDS[:6],arm(stage,"same_input",e,stage,"scale_match")
    if stage == "mechanism":
        m = "mechanism"
        for e in (15,30):
            for a,b in (("kd","tier"),("tier","shuffle"),("kd","shuffle"),("kd","mean"),
                        ("kd","hard"),("loo","kd"),("loo","ce"),("hard","ce")):
                yield f"{a}-{b}_{e}",schemes,SEEDS[:6],arm(p if a in ("kd","ce") else m,a,e,
                                                          p if b in ("kd","ce") else m,b)
    if stage == "hybrid":
        for e in (15,30):
            yield f"low-high_{e}",schemes,SEEDS[:6],arm(stage,"low",e,stage,"high")
    if stage in ("tail","drop","strict","precision","fixed_time","jitter","repeat16","dense16"):
        if stage=="strict":
            schemes="F"
        if stage=="precision":
            schemes="A"
        for e in (15,30):
            for method in ("kd","ce"):
                yield f"{stage}-original_{method}_{e}",schemes,SEEDS[:6],arm(stage,method,e,p,method)
                if stage=="jitter":
                    yield f"jitter-fixed_time_{method}_{e}",schemes,SEEDS[:6],arm(stage,method,e,"fixed_time",method)
                if stage=="dense16":
                    yield f"dense16-repeat16_{method}_{e}",schemes,SEEDS[:6],arm(stage,method,e,"repeat16",method)
            yield f"{stage}_kd-ce_{e}",schemes,SEEDS[:6],arm(stage,"kd",e,stage,"ce")
    if stage == "purge":
        for e in (15,30):
            for method in ("kd","ce"):
                def cmp(a,b,e,method):
                    return lambda s,f,seed: (
                        get(OUT,"purge",a,f,seed,method,e),
                        get(OUT if b!="A" else RESULTS, "purge" if b!="A" else p,b,f,seed,method,e))
                for a,b in (("K","L"),("K","A"),("L","A")):
                    yield f"{a}-{b}_{method}_{e}","A",SEEDS[:6],cmp(a,b,e,method)
            for s in ("K","L"):
                yield f"{s}_kd-ce_{e}",s,SEEDS[:6],arm("purge","kd",e,"purge","ce")


def analyze(root,stage,draws):
    d,_ = read_corrected()
    groups = np.unique(d.group,return_inverse=True)[1].ravel()
    w = draw_weights(d.group.nunique(),draws)
    rows, cells = [], []
    for name,schemes,seeds,getter in comparisons(root,stage):
        stats,pairs = contrast(name,schemes,seeds,getter,groups,d.label.to_numpy(),w,draws)
        rows.extend(stats)
        cells.extend(pairs)
    summary = pd.DataFrame(rows)
    detail = pd.DataFrame(cells)
    assert len(summary) and not detail.duplicated(["contrast","scheme","fold","seed"]).any()
    summary.to_csv(root/f"intervals_{stage}.csv",index=False,float_format="%.10g")
    detail.to_csv(root/f"pairs_{stage}.csv.gz",index=False,float_format="%.10g")
    detail.groupby(["contrast","scheme"])[FIELDS].mean().to_csv(root/f"by_scheme_{stage}.csv")
    detail.groupby(["contrast","seed"])[FIELDS].mean().to_csv(root/f"by_seed_{stage}.csv")
    print(summary[summary.metric.isin(["f1","auc"])][["contrast","metric","estimate","seed_t_low","seed_t_high",
          "group_low","group_high","valid","positive_seeds"]].round(5).to_string(index=False),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stages",nargs="+")
    parser.add_argument("--draws",type=int,default=DRAWS)
    parser.add_argument("--corrected",action="store_true")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        for stage in args.stages:
            analyze(OUT if args.corrected else RESULTS,stage,args.draws)
