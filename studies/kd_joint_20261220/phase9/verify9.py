"""Cross-check indexing, the two endpoints, selection and raw response directions."""
from contextlib import nullcontext
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import log_softmax
from sklearn.metrics import f1_score

OUT = Path(__file__).resolve().parent/"results"


def split_change(a,y):
    """Exact symmetric split of the Pm-Rm change into logit direction and scale."""
    keep = np.arange(a.shape[-1])!=y[:,None]
    b = (a-(a*keep).sum(-1,keepdims=True)/(a.shape[-1]-1))*keep
    length = np.linalg.norm(b,axis=-1,keepdims=True)
    assert length.min()>0
    unit = b/length
    direction = length.mean(0)*(unit[0]-unit[1])
    scale = (length[0]-length[1])*unit.mean(0)
    np.testing.assert_allclose(direction+scale,b[0]-b[1],rtol=0,atol=1e-12)
    return np.stack([a[0]-a[1],direction,scale])


def check_selection(path):
    val = pd.read_csv(path/"inner.csv.gz")
    # Both study designs have equal numbers of people per fold.
    curves = val.groupby(["h","arm","epoch"]).val_nll.mean().unstack()
    pick = pd.read_csv(path/"selection.csv",index_col=0)
    np.testing.assert_array_equal(curves.idxmin(axis=1).unstack()[pick.columns],pick)
    train = pd.read_csv(path/"fit.csv.gz")
    assert np.isfinite(train[["train_nll","train_f1"]]).all().all()
    pairs = pd.read_csv(path/"matches.csv")
    np.testing.assert_allclose(pairs.KL_Pm,pairs.KL_Rm,atol=1e-10,rtol=0)
    assert (pairs.swapped>0).all() and pairs.alpha.between(0,1).all()
    assert val.h.ne(val.v).all()
    keys = ["h","v","seed","arm","epoch"]
    assert not val.duplicated(keys).any()
    v = val.set_index(keys)
    delta = v.xs(30,level="epoch")-v.xs(20,level="epoch")
    reverse = ((delta.train_nll<0)&(delta.val_nll>0)).groupby("arm").sum()
    fields = ["train_nll","val_nll","train_f1","val_f1"]
    rates = val.groupby(["arm","epoch"])[fields].mean()
    result = []
    for a in pick:
        rows = rates.loc[a]
        sel = val[val.arm==a]
        sel = sel[sel.epoch==sel.h.map(pick[a])]
        result.append(dict(arm=a,earliest=pick[a].min(),latest=pick[a].max(),
            cap=pick[a].eq(rows.index.max()).sum(),reversals=reverse[a],runs=len(sel),
            nll20=rows.at[20,"val_nll"],nll30=rows.at[30,"val_nll"],
            final_nll=rows.iloc[-1].val_nll,selected_nll=sel.val_nll.mean(),
            selected_train_f1=sel.train_f1.mean(),selected_val_f1=sel.val_f1.mean(),
            gap=sel.train_f1.mean()-sel.val_f1.mean()))
    return pd.DataFrame(result)


def verify(path):
    d = pd.read_csv(path.parent/"index.csv")
    tr,ev = d[~d["eval"]],d[d["eval"]].reset_index(drop=True)
    assert d.groupby(["person","y","trial"])["eval"].nunique().eq(1).all()
    assert d.groupby("person").fold.nunique().eq(1).all()
    assert tr.groupby("fold").person.nunique().nunique()==1
    scores = pd.read_csv(path/"scores.csv.gz",dtype={"endpoint":str}).set_index(["endpoint","person","seed","arm"])
    profiles = pd.read_csv(path/"profiles.csv.gz",dtype={"endpoint":str}).set_index(["endpoint","role","person","seed"])
    errs,resp,parts = [],[],[]
    archived = path==OUT/"MOT/CNN"
    if archived:
        from evaluate9 import old_cnn, SEEDS, ARMS
        pred = nullcontext(dict(logits=old_cnn(ev)[:,:,:,None],arms=ARMS,seeds=SEEDS,endpoints=["30"]))
    else:
        pred = np.load(path/"predictions.npz")
    with pred as file, np.load(path.parent/"targets.npz") as targets:
        z = file["logits"]
        assert z.shape[4:]==(len(ev),d.y.nunique())
        arms = list(file["arms"])
        idx = [arms.index(a) for a in ("Pm","Rm")]
        if not archived:
            np.testing.assert_array_equal(file["epochs"],pd.read_csv(path/"selection.csv",index_col=0)[arms])
        # Independently compute the fold-adjusted direction from raw sums of teacher probabilities.
        for person,r in ev.groupby("person"):
            g = r.fold.iat[0]
            y = r.y.to_numpy()
            directions = []
            for h in sorted(set(tr.fold)-{g}):
                fit = tr[tr.fold!=h]
                e = targets[f"e_{h}"]
                means = []
                for c in np.unique(y):
                    group = ((fit.y==c)&(fit.fold==g)).to_numpy()
                    own = group&(fit.person==person).to_numpy()
                    share = e[group].sum(0)
                    share[c] = 0.
                    m = e[own].mean(0)
                    m[c] = 0.
                    means.append(m-m.sum()*share/share.sum())
                directions.append((h,np.array(means)))
            for k,endpoint in enumerate(file["endpoints"]):
                for j,s in enumerate(file["seeds"]):
                    block = z[g,j,:,k][:,r.index].astype(float)
                    for a,x in zip(arms,block,strict=True):
                        rec = scores.loc[endpoint,person,s,a]
                        pred = x.argmax(1)
                        f1 = 100*f1_score(y,pred,average="macro",labels=np.arange(x.shape[1]),zero_division=0)
                        nll = -log_softmax(x,axis=1)[np.arange(len(y)),y].mean()
                        errs.append([rec.F1-f1,rec.NLL-nll,rec.accuracy-100*(pred==y).mean()])
                    for role in ["seen","unseen"]:
                        values = []
                        for h,b in directions:
                            fold = h if role=="seen" else g
                            a = z[fold,j,idx,k][:,r.index].astype(float)
                            gap = split_change(a,y)
                            values.append(np.mean([gap[:,y==c].mean(1)@v
                                          for c,v in zip(np.unique(y),b,strict=True)],axis=0))
                        row = profiles.loc[endpoint,role,person,s]
                        total,direction,scale = np.mean(values,axis=0)
                        assert abs(total-direction-scale)<1e-12
                        parts.append((endpoint,role,person,s,total,direction,scale))
                        resp.append(row.Pm-row.Rm-total)
    assert len(errs)==len(scores) and len(resp)==len(profiles)
    assert np.max(np.abs(errs))<1e-10 and np.max(np.abs(resp))<1e-10
    print(path.parent.name,path.name,"measurements",len(errs),np.abs(errs).max(0),
          "responses",len(resp),np.abs(resp).max())
    pd.DataFrame(parts,columns="endpoint role person seed total direction scale".split()).to_csv(
        path/"geometry.csv",index=False)
    if not archived:
        return check_selection(path).assign(dataset=path.parent.name,student=path.name)


if __name__=="__main__":
    paths = sorted(p.parent for p in OUT.glob("*/*/scores.csv.gz"))
    tables = [verify(p) for p in paths]
    pd.concat(tables).to_csv(OUT/"training.csv",index=False)
