"""Post hoc readout: jogging recall, workload and ranking on the frozen 600-step outputs."""
import numpy as np
import pandas as pd
from scipy.special import log_softmax
from scipy.stats import rankdata
from direction_results import ACTIONS,PAIRS,ARMS,BASE,JOBS,PRED,DEST,KEY,summarize


def choose(score, k):
    order = np.argsort(-score,kind="stable")
    if 0<k<len(score):
        assert score[order[k-1]]!=score[order[k]]
    take = np.zeros(len(score),bool)
    take[order[:k]] = True
    return take


def account(y, u, za, zb, by_person):
    # Keep each model's own ordering. Swap the numbers of jogging calls without using true labels.
    def margins(z):
        return z[:,1]-np.delete(z,1,axis=1).max(1)
    a,b = margins(za), margins(zb)
    aa,bb = za.argmax(1)==1, zb.argmax(1)==1
    assert np.array_equal(aa,a>0) and np.array_equal(bb,b>0)
    ab,ba = aa.copy(),bb.copy()
    for group in (np.unique(u) if by_person else (None,)):
        i = np.flatnonzero(u==group) if by_person else np.arange(len(u))
        ab[i] = choose(a[i],bb[i].sum())
        ba[i] = choose(b[i],aa[i].sum())
    assert ab.sum()==bb.sum() and ba.sum()==aa.sum()
    for person in np.unique(u):
        i = u==person
        truth = y[i]==1
        def evaluate(mask):
            count = mask[i].sum()
            tp = (mask[i]&truth).sum()
            return np.array([count,tp,count-tp,100*tp/truth.sum(),200*tp/(truth.sum()+count)])
        vaa,vab,vba,vbb = map(evaluate,(aa,ab,ba,bb))
        rank = ((vaa-vba)+(vab-vbb))/2
        number = ((vaa-vab)+(vba-vbb))/2
        np.testing.assert_allclose(vaa-vbb,rank+number,atol=1e-10)
        for key,v in (("total",vaa-vbb),("rank",rank),("number",number),
                      ("rank_at_first_count",vaa-vba),("rank_at_second_count",vab-vbb)):
            yield person,key,*v


def main():
    test = pd.read_csv(BASE/"evaluation.csv.gz")
    with np.load(BASE/"ref_acc.npz") as offline:
        valid = offline["valid"]
        ref = offline["reference"].astype(float)
    assert valid.sum()==21268
    ref[valid] /= ref[valid].sum(1,keepdims=True)
    rows, metrics = [], []
    for h,seed in JOBS:
        fold = test.fold==h
        part = test[fold].reset_index(drop=True)
        with np.load(PRED/f"fold{h}_{seed}.npz") as pred:
            z = {a:pred[a+"_600"].astype(float) for a in ARMS}
        for a,b in PAIRS:
            pair = a+"-"+b
            for level in ("fold","person"):
                rows.extend((h,p,seed,pair,level,tag,*v) for p,tag,*v in
                            account(part.y.to_numpy(),part.person.to_numpy(),z[a],z[b],level=="person"))
        for person,g in part.groupby("person"):
            ix = g.index
            y = g.y.to_numpy()
            mask = valid[fold][ix]
            q = ref[fold][ix][mask]
            for a,v in z.items():
                scores = v[ix]
                p = scores.argmax(1)
                gap = scores[:,1]-np.delete(scores,1,axis=1).max(1)
                pos = (y==1).sum()
                auc = (rankdata(gap)[y==1].sum()-pos*(pos+1)/2)/(pos*(len(y)-pos))
                kl = (q*(np.log(q)-log_softmax(scores[mask]/2,axis=1))).sum(1)
                means = [kl[y[mask]==k].mean() for k in range(5)]
                calls = [100*(p[y==k]==1).mean() for k in range(5)]
                metrics.append([h,person,seed,a,100*auc,np.mean(means),*calls])
    counts = pd.DataFrame(rows,columns=KEY+"pair group component calls tp fp recall jog_f1".split())
    counts.to_csv(DEST/"jog_by_person.csv.gz",index=False)
    ledger = counts.groupby(["pair","group","component"]).agg(
        {"calls":"sum","tp":"sum","fp":"sum","recall":"mean","jog_f1":"mean"})
    assert ledger.xs("rank",level="component").calls.eq(0).all()
    ledger.to_csv(DEST/"jog_counts.csv")
    table = pd.DataFrame(metrics,columns=KEY+["arm","AUC","KL",*ACTIONS])
    table.to_csv(DEST/"jog_metrics.csv.gz",index=False)
    print(table.groupby("arm")[list(table.columns[4:])].mean().round(5))
    print(ledger.loc["Plus_G-Minus_G"].round(4))
    s = []
    for a,b in PAIRS:
        mat = table.set_index(KEY+["arm"])
        d = mat.xs(a,level="arm")-mat.xs(b,level="arm")
        d["KL_gain"] = -d.pop("KL")
        part = counts[counts.pair==a+"-"+b]
        for (group,c),f in part.groupby(["group","component"]):
            if c=="rank":
                d["recall_rank_"+group] = f.set_index(KEY).recall
        for row in summarize("WISDM",d.reset_index().assign(ds="WISDM")):
            x = d[row["metric"]]
            s.append(dict(pair=a+"-"+b,**row,folds_up=(x.groupby("h").mean()>0).sum(),
                          seeds_up=(x.groupby("seed").mean()>0).sum()))
    ci = pd.DataFrame(s)
    ci.to_csv(DEST/"jog_contrasts.csv",index=False)
    print(ci.iloc[:9].round(5).to_string(index=False))


if __name__=="__main__":
    main()
