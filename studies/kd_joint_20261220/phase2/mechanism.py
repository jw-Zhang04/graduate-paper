"""Paired unseen evaluation. Attribute E minus H to score changes and top-1 decisions."""
import argparse

from students import ARMS, FIRST, GRID, HERE, SEEDS, stops
from analyze import METRICS, metrics
from train import by_person

import numpy as np
import pandas as pd
from scipy.special import softmax

ENDPOINTS = ("common", "30", "per_arm")
CURVE = ["train_f1","train_nll","val_f1","val_nll"]


def curves(old, new):
    frames = []
    for tag, src in (("tree",old), ("deep",new)):
        inner = pd.read_csv(src/"inner.csv.gz")
        pick = stops(inner)
        if tag == "tree":
            assert (pick == 30).all().all()
            ce = inner[inner.arm=="CE"]
            early = ce.groupby(["h","epoch"]).val_nll.mean().unstack().idxmin(axis=1)
            np.testing.assert_array_equal(early, pd.read_csv(old/"per_arm.csv").CE)
            frames.append(ce.assign(teacher="none", selected=ce.h.map(early)))
        else:
            pd.testing.assert_frame_equal(pick.rename_axis(columns=None), pd.read_csv(new/"selection.csv", index_col="h"))
        kd = inner[inner.arm.isin(ARMS)]
        frames.append(kd.assign(teacher=tag, selected=kd.h.map(pick.common)))
    v = pd.read_csv(new/"teacher_inner.csv.gz", dtype={"exclude": str})
    selected = v.groupby(["exclude","epoch"]).val_nll.mean().unstack().idxmin(axis=1)
    saved = pd.read_csv(new/"teacher_stops.csv", dtype={"exclude": str}, index_col="exclude")
    np.testing.assert_array_equal(selected, saved.selected)
    size = v.exclude.str.count("_")+1
    frames.append(v.assign(teacher="deep", arm="teacher_"+size.astype(str),
                           h=v.exclude, selected=v.exclude.map(selected)))
    data = pd.concat(frames, ignore_index=True)
    group = ["teacher","arm"]
    key = group+["h","epoch"]
    by = data.groupby(key)[CURVE].mean()
    late = by.xs(30,level="epoch")-by.xs(20,level="epoch")
    late["diverged"] = (late.train_nll < 0) & (late.val_nll > 0)
    late["f1_diverged"] = (late.train_f1 > 0) & (late.val_f1 < 0)
    late["selected"] = data.groupby(key[:-1]).selected.first()
    late.to_csv(new/"late.csv")
    # Keep validation groups visible when their trajectories cancel in the outer-fold mean.
    single = data.set_index(group+["h","v","seed","epoch"])[CURVE]
    paired = single.xs(30,level="epoch")-single.xs(20,level="epoch")
    paired["reversal"] = (paired.train_nll < 0) & (paired.val_nll > 0)
    by_v = paired.groupby(group+["v"])
    by_v[CURVE].mean().join(by_v.reversal.agg(["sum","size"])).rename(
        columns={"sum":"reversals","size":"pairs"}).to_csv(new/"validation_groups.csv")
    grid = data.groupby(group+["epoch"])[CURVE].mean().reset_index()
    keep = data[data.epoch == data.selected]
    assert len(keep)*len(GRID) == len(data)
    choice = keep.groupby(group)[CURVE].mean().reset_index().assign(epoch="selected")
    pd.concat([grid,choice]).to_csv(new/"learning.csv",index=False)


def read_models(tag, old, new, test):
    # Phase one has an extra model-fold axis. Each person belongs to exactly one unseen fold.
    if tag == "tree":
        with np.load(old/"predictions.npz") as f:
            q, full = f["reference"], f["logits"]
            np.testing.assert_array_equal(f["arms"][:4], ["CE",*ARMS])
            np.testing.assert_array_equal(f["seeds"], SEEDS)
            assert f["endpoints"][1] == "30"
        z = np.full((len(SEEDS),len(ARMS),len(test),q.shape[1]), np.nan, dtype=full.dtype)
        for h, rows in test.groupby("fold"):
            ix = rows.index
            z[...,ix,:] = full[h][:,1:4,1][:,:,ix,:]
        z = np.repeat(z[:,:,None],len(ENDPOINTS),axis=2)
    else:
        with np.load(new/"teachers.npz") as f:
            q = f["reference"]
        with np.load(new/"predictions.npz") as f:
            np.testing.assert_array_equal(f["arms"], ARMS)
            np.testing.assert_array_equal(f["seeds"], SEEDS)
            np.testing.assert_array_equal(f["endpoints"], ENDPOINTS)
            z = f["logits"]
    np.testing.assert_allclose(q.sum(1), 1, atol=1e-12)
    assert np.isfinite(z).all() and z.shape == (len(SEEDS),len(ARMS),len(ENDPOINTS),*q.shape)
    return z, q

def decisions(z, q, y, cos):
    """One person, all seeds, arms H then E. Components share the full cosine denominator."""
    truth = np.eye(q.shape[1],dtype=bool)[y]
    p = softmax(z/2, axis=-1)
    ref = q.copy()
    for label in np.unique(y):
        ix = y == label
        p[...,ix,:] -= p[...,ix,:].mean(-2,keepdims=True)
        ref[ix] -= ref[ix].mean(0)
    den = np.linalg.norm(p,axis=(-2,-1))[...,None]*np.linalg.norm(ref)
    parts = (p*ref).sum(-1)/den
    np.testing.assert_allclose(parts.sum(-1),cos,atol=1e-12)

    # Projection onto the true-class axis in the zero-sum subspace, and its complement.
    k = q.shape[1]
    def split(a):
        own = (truth*a).sum(-1)
        residual = np.where(truth,0,a+own[...,None]/(k-1))
        return own, residual
    a, b = split(p)
    c, d = split(ref)
    signal = (a*c)*(k/(k-1))/den
    other = (b*d).sum(-1)/den
    np.testing.assert_allclose(signal+other,parts,atol=1e-12)

    prob = softmax(z,axis=-1)
    own = (prob*truth).sum(-1)
    rival = np.where(truth,0,prob).max(-1)
    margin = own-rival
    h, e = z.argmax(-1).transpose(1,0,2)
    np.testing.assert_array_equal(margin>0,z.argmax(-1)==y)
    groups = {"unchanged":h==e, "fixed":(h!=y)&(e==y), "lost":(h==y)&(e!=y),
              "other_error":(h!=y)&(e!=y)&(h!=e)}
    assert (sum(groups.values())==1).all()
    delta = {"cos":parts, "truth_cos":signal, "other_cos":other,
             "p_true":own, "p_rival":rival, "margin":margin}
    tables = []
    for label, mask in groups.items():
        out = pd.DataFrame(dict(seed=SEEDS, change=label, n=mask.sum(-1), rate=mask.mean(-1),
                                teacher_correct=(mask&(q.argmax(-1)==y)).sum(-1),
                                e_matches_teacher=(mask&(e==q.argmax(-1))).sum(-1)))
        out["sum_h_margin"] = (mask*margin[:,0]).sum(-1)
        out["sum_e_margin"] = (mask*margin[:,1]).sum(-1)
        for key,x in delta.items():
            out["sum_"+key] = ((x[:,1]-x[:,0])*mask).sum(-1)
        tables.append(out)
    frame = pd.concat(tables)
    np.testing.assert_allclose(frame.groupby("seed").sum_cos.sum(),cos[:,1]-cos[:,0],atol=1e-12)
    return frame


def score(tag, old, new, test):
    z, q = read_models(tag, old, new, test)
    reference = by_person(2*np.log(q),test.y.to_numpy(),test.person.to_numpy())
    scores, moves = [], []
    keys = pd.MultiIndex.from_product([SEEDS,ARMS,ENDPOINTS], names=["seed","arm","endpoint"])
    for person, rows in test.groupby("person"):
        ix, y, h = rows.index, rows.y.to_numpy(), rows.fold.iat[0]
        logits = z[...,ix,:].astype(float)
        values = metrics(logits,q[ix],y)
        table = pd.DataFrame({k:v.ravel() for k,v in zip(METRICS,values)},index=keys)
        scores.append(table.reset_index().assign(person=person, h=h))
        move = decisions(logits[:,1:,0],q[ix],y,values[2][:,1:,0])
        moves.append(move.assign(person=person,h=h))
    return pd.concat(scores).assign(teacher=tag), pd.concat(moves).assign(teacher=tag), reference

def compare(scores):
    rows = []
    for (tag,ep), part in scores.groupby(["teacher","endpoint"]):
        paired = part.set_index(["arm","person","h","seed"])[METRICS].sort_index()
        n = part.person.nunique()
        w = np.random.default_rng(20261220).multinomial(n,np.ones(n)/n,20000)/n
        for a,b in (("E","H"),("H","D"),("E","D")):
            diff = paired.loc[a]-paired.loc[b]
            people = diff.groupby("person").mean()
            folds = diff.groupby("h").mean()
            seeds = diff.groupby("seed").mean()
            assert len(people)==n and len(diff)==n*len(SEEDS)
            lo,hi = np.quantile(w @ people.to_numpy(),[.025,.975],axis=0)
            row = dict(teacher=tag,endpoint=ep,contrast=a+"-"+b,**people.mean().to_dict())
            for key,l,r in zip(METRICS,lo,hi):
                row[key+"_low"], row[key+"_high"] = l,r
            up, down, closer = people.f1>1e-9, people.f1< -1e-9, people.cos>0
            rows.append(dict(**row,up=up.sum(),down=down.sum(),tie=n-up.sum()-down.sum(),
                             closer=closer.sum(),closer_down=(closer&down).sum(),
                             lower_mse=(people.mse<0).sum(),folds_closer=(folds.cos>0).sum(),
                             folds_down=(folds.f1<0).sum(),seeds_closer=(seeds.cos>0).sum(),
                             first=seeds.f1.iloc[:3].mean(),second=seeds.f1.iloc[3:].mean(),
                             **{f"s{s}":v for s,v in seeds.f1.items()}))
    return pd.DataFrame(rows)


def main(ds):
    old, new = FIRST/"results"/ds, HERE/"results"/ds
    d = pd.read_csv(old/"index.csv")
    test = d[d["eval"]].reset_index(drop=True)
    curves(old,new)
    archive = pd.read_csv(old/"scores.csv.gz").query("role=='unseen'")
    scores, moves, refs = [], [], []
    for tag in ("tree","deep"):
        table, move, (f1,nll) = score(tag,old,new,test)
        scores.append(table)
        moves.append(move)
        refs.append(dict(teacher=tag,arm="reference",endpoint="selected",f1=f1,nll=nll))
    keys = ["h","person","seed","arm"]
    check = archive.query("endpoint=='30' and arm in @ARMS").set_index(keys)
    current = scores[0].query("endpoint=='common'").set_index(keys)
    pd.testing.assert_frame_equal(current[METRICS].sort_index(),check[METRICS].sort_index(),
                                  atol=1e-10,rtol=1e-10)
    scores = pd.concat(scores,ignore_index=True)
    assert np.isfinite(scores[METRICS]).all().all()
    scores.to_csv(new/"scores.csv.gz",index=False)
    levels = scores.groupby(["teacher","arm","endpoint"])[METRICS].mean().reset_index()
    ce = archive.query("arm=='CE' and endpoint!='selected'").groupby(
        ["arm","endpoint"])[["f1","nll"]].mean().reset_index().assign(teacher="none")
    pd.concat([levels,ce,pd.DataFrame(refs)]).to_csv(new/"levels.csv",index=False)
    effects = compare(scores)
    effects.to_csv(new/"effects.csv",index=False)

    moves = pd.concat(moves,ignore_index=True)
    moves.to_csv(new/"decisions.csv.gz",index=False)
    detail = moves.groupby(["teacher","person","seed"]).sum(numeric_only=True)
    personal = detail[["sum_cos","sum_truth_cos","sum_other_cos"]].copy()
    for key in ["p_true","p_rival","margin"]:
        personal[key] = detail["sum_"+key]/detail.n
    paired = scores.query("endpoint=='common'").set_index(["arm","teacher","person","seed"])[METRICS]
    delta = paired.loc["E"] - paired.loc["H"]
    np.testing.assert_allclose(personal.sum_cos,delta.sort_index().cos,atol=1e-12)
    personal.join(delta).groupby(["teacher","person"]).mean().to_csv(new/"people.csv")
    buckets = moves.groupby(["teacher","change"])
    means = buckets[["rate","sum_cos","sum_truth_cos","sum_other_cos"]].mean()
    totals = buckets[["n","teacher_correct","e_matches_teacher"]].sum()
    assert (totals.n.groupby("teacher").sum() == len(test)*len(SEEDS)).all()
    for k in ["h_margin","e_margin","p_true","p_rival","margin"]:
        totals[k] = buckets["sum_"+k].sum()/totals.n
    main = effects.query("endpoint=='common' and contrast=='E-H'").set_index("teacher")
    np.testing.assert_allclose(means.sum_cos.groupby("teacher").sum(),main.sort_index().cos,atol=1e-12)
    means.join(totals).to_csv(new/"changes.csv")
    print(ds,main.round(4).T.to_string())
    print(means.join(totals).round(5).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=["USC","MOT"])
    main(parser.parse_args().dataset)
