"""Shared scoring, aggregation and fold/seed resampling on the frozen splits."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.special import log_softmax
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
M = HERE.parent
sys.path.insert(0,str(M))
from matched_score import DATA, P, SEEDS, LABELS, manifest, align, f1
from shift import components,direction

INDEX = ["ds","h","person","seed"]
ACTIONS = ("walk","run","sit","stand","stairs","up","down")
RATE = ["F1","recall","nll","follow","false_alarm","binary_nll","binary_brier","auc","neg_nll"]


def evaluation(ds,new):
    t = manifest(ds)
    if new:
        plan = pd.read_csv(M/"folds.csv")
        t["fold"] = t.person.map(plan[plan.ds==ds].set_index("person").fold)
    assert t.fold.notna().all()
    return t


def metrics(y,z,r,names):
    lp = log_softmax(z,axis=1)
    pred = z.argmax(1)
    ok = np.isfinite(r).all(1)
    right = pred==y
    assert np.isnan(r[~ok]).all() and len(np.unique(y[ok]))==z.shape[1]
    native = f1(y,pred,len(names))
    order = np.argsort(-lp.max(1),kind="stable")
    ranks = np.arange(1,len(y)+1)
    def area(err):
        return 100*np.mean(np.cumsum(err)/ranks)
    aurc = area(~right[order])
    summary = dict(F1=native.mean(),acc=100*right.mean(),NLL=-lp[np.arange(len(y)),y].mean(),
                   follow=align(z[ok],y[ok],r[ok])["cosine"],AURC=aurc,
                   excess=aurc-area(np.sort(~right)))
    by_action = {}
    for name in ACTIONS:
        if name not in names and name!="stairs":
            continue
        if name=="stairs" and "stairs" not in names:
            i,j = names.index("up"),names.index("down")
            take = (y==i)|(y==j)
            hit = (pred==i)|(pred==j)
            positive = np.logaddexp(lp[:,i],lp[:,j])
            others = np.delete(lp,[i,j],axis=1)
        else:
            i = names.index(name)
            take,hit = y==i,pred==i
            positive = lp[:,i]
            others = np.delete(lp,i,axis=1)
        loss = -positive[take].mean()
        neg = -np.logaddexp.reduce(others[~take],axis=1).mean()
        binary = loss*take.mean()+neg*(~take).mean()
        brier = np.square(np.exp(positive)-take).mean()
        auc = (rankdata(positive)[take].mean()-(take.sum()+1)/2)/(~take).sum()
        yes = np.sum(take&hit)
        ix = ok&take
        assert take.sum()>0 and ix.sum()>1
        by_action[name] = [200*yes/(take.sum()+hit.sum()),100*yes/take.sum(),loss,
                           align(z[ix],y[ix],r[ix])["cosine"],100*hit[~take].mean(),binary,brier,100*auc,neg]
    return summary,by_action


def weights(ds, counts, draws=12000):
    # Shared resampled folds and seeds for every arm. Weight folds by their person counts.
    rng = np.random.default_rng([20261224,22,DATA.index(ds)])
    folds = rng.multinomial(4,[.25]*4,size=draws)*np.asarray(counts)
    seeds = rng.multinomial(6,[1/6]*6,size=draws)
    return ((folds/folds.sum(1,keepdims=True))[:,:,None]*(seeds/6)[:,None,:]).reshape(draws,24)


def describe(df,fields):
    # df is a signed per-person, per-seed contrast, without duplicate split/arm rows.
    assert not df.duplicated(INDEX).any()
    dsrows,draws = [],[]
    for ds,t in df.groupby("ds"):
        counts = t.groupby("h").person.nunique().values
        values = t.groupby(["h","seed"])[fields].mean().sort_index().to_numpy()
        assert len(values)==24 and np.isfinite(values).all()
        draws.append(weights(ds,counts)@values)
        dsrows.append(t[fields].mean().values)
    low,high = np.quantile(np.mean(draws,axis=0),[.025,.975],axis=0)
    u = df.groupby(["ds","person"])[fields].mean().to_numpy()
    folds = df.groupby(["ds","h"])[fields].mean().to_numpy()
    return pd.DataFrame(dict(metric=fields,delta=np.mean(dsrows,axis=0),low=low,high=high,
                             n=len(u),up=(u>1e-9).sum(0),down=(u< -1e-9).sum(0),
                             folds_up=(folds>1e-9).sum(0),folds_down=(folds< -1e-9).sum(0),
                             datasets_up=(np.array(dsrows)>1e-9).sum(0)))


def save(df,name):
    df.to_csv(HERE/(name+".csv.gz"),index=False,float_format="%.11g",
              compression={"method":"gzip","mtime":0})
