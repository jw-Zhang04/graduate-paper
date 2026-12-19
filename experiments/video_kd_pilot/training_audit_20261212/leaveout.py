"""Check group-held-out teacher targets, extend the seeds, and compare with scale controls."""
import argparse
import json

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import LeaveOneGroupOut
from threadpoolctl import threadpool_limits

import stress
from collect import read_scores,score_stage
from joint import fixed
from partitions import SEEDS,split_indices
from pro_controls import MAPS
from regroup import OUT,SCHEMES,read_corrected
from source_audit import DATA,LOCAL,cached_features
from uncertainty import get,summarize_seed,FIELDS

MAIN = (("loo","kd"),("loo","ce"))
TEST = MAIN + (("loo","scaled"),("loo","scaled_constant"),("loo","loo_shuffle"))
SHUFFLES = [f"loo_shuffle{i}" for i in MAPS]


def design(stage):
    if stage=="loo_more":
        d,q = read_corrected()
        groups,seeds,file = SCHEMES,SEEDS[6:],"hints.csv.gz"
    else:
        assert stage=="loo_test"
        d,q = stress.read_design()
        groups,seeds,file = stress.REPEATS,stress.SEEDS,"stress_hints.csv.gz"
    h = pd.read_csv(OUT/file,float_precision="round_trip")
    h = h[~h.inner & h.scheme.isin(list(groups))]
    return d,q,seeds,h


def targets(y,h,add_shuffle):
    z = h[["loo_raw","loo_flip"]].to_numpy()
    arrays = {"loo":z}
    if add_shuffle:
        for key in MAPS:
            perm = np.arange(len(y))
            rng = np.random.default_rng(key)
            for c in (0,1):
                ids = rng.permutation(np.flatnonzero(y==c))
                perm[ids] = np.roll(ids,1)
            assert (perm!=np.arange(len(y))).all()
            np.testing.assert_array_equal(np.sort(perm),np.arange(len(y)))
            np.testing.assert_array_equal(y[perm],y)
            arrays[f"loo_shuffle{key}"] = z[perm]
    return arrays


def audit():
    # Refit from features using sklearn's split generator and reconstruct positive scores.
    rows = []
    for stage in ("loo_more","loo_test"):
        d,q,_,h = design(stage)
        all_x = cached_features(d)
        for (s,f),part in h.groupby(["scheme","fold"]):
            tr,va = split_indices(d,q,s,f)
            np.testing.assert_array_equal(tr,part.row)
            by_group = d.group.to_numpy()[tr]
            y = d.label.to_numpy()[tr]
            x = all_x[tr]
            seen = np.zeros(len(tr),int)
            ref = part[["loo_raw","loo_flip"]].to_numpy()
            for i,j in LeaveOneGroupOut().split(x,y,by_group):
                assert not np.isin(tr[i],va).any()
                assert not np.isin(by_group[j],by_group[i]).any()
                assert len(np.unique(by_group[j]))==1
                seen[j] += 1
                model = LogisticRegression(C=1,max_iter=2000)
                model.fit(x[i].reshape(-1,512),np.repeat(y[i],2))
                assert model.n_iter_.max()<2000
                val = (x[j].reshape(-1,512)@model.coef_.T+model.intercept_).reshape(-1,2)
                err = np.abs(val-ref[j]).max()
                assert err<1e-9,(stage,s,f,by_group[j][0],err)
                signed = (2*y[j,None]-1)*ref[j]
                rows.append(dict(scheme=s,fold=f,group=by_group[j][0],n_train=len(i),n_score=len(j),
                    val_size=len(va),max_error=err,true_q=expit(signed/2).mean(),wrong_views=int((signed<=0).sum())))
            assert np.all(seen==1)
            print("leave-one-group-out",s,f,len(rows),flush=True)
    z = pd.DataFrame(rows)
    assert not z.duplicated(["scheme","fold","group"]).any()
    assert z.groupby("scheme").n_score.sum().eq(3*924).all() and z.n_score.sum()==8*3*924
    z.to_csv(OUT/"loo_teacher_audit.csv",index=False)
    print(len(z),int(z.n_score.sum()),"training records","max error",z.max_error.max())


def train(stages):
    import torch
    from students import fit,fold_data,configure
    configure()
    frames = np.load(DATA/"rlvs_full_rgb.npy",mmap_mode="r")
    for stage in stages:
        d,q,seeds,h = design(stage)
        rows = []
        for (s,f),sub in h.groupby(["scheme","fold"]):
            data = fold_data(d,q,h,frames,s,int(f))
            np.testing.assert_array_equal(sub.row,data["tr"])
            y = d.label.to_numpy()[data["tr"]]
            codes = targets(y,sub,stage=="loo_test")
            for arm,v in codes.items():
                z = torch.tensor(v,device="cuda",dtype=torch.float32)
                hint = torch.stack([-z/2,z/2],dim=-1)
                if arm=="loo":
                    assert torch.equal(data["hints"][arm],hint)
                data["hints"][arm] = hint
            for seed in seeds:
                for arm in codes:
                    rec = fit(stage,s,int(f),seed,arm,seed,data)
                    rows.append({**rec["config"],"seconds":rec["seconds"]})
            print(stage,s,f,len(rows),flush=True)
        pd.DataFrame(rows).to_csv(OUT/f"runs_{stage}.csv",index=False)


def check_losses(stage):
    from dynamics import per_run
    d,q,seeds,h = design(stage)
    y = d.label.to_numpy()
    rows = []
    for (s,f),sub in h.groupby(["scheme","fold"]):
        tr,_ = split_indices(d,q,s,f)
        codes = targets(y[tr],sub,stage=="loo_test")
        for arm,v in codes.items():
            soft = sub.assign(raw=v[:,0],flip=v[:,1])
            for seed in seeds:
                folder = LOCAL/"fits"/stage/f"{s}{f}"/f"{arm}_{seed}_{seed}"
                cfg = json.loads((folder/"record.json").read_text(encoding="utf-8"))["config"]
                assert cfg["target"]==cfg["arm"]==arm and cfg["seed"]==cfg["order"]==seed
                check,_ = per_run(folder,dict(config=dict(cfg,arm="kd")),y,soft)
                rows.append(dict(check,arm=arm))
    result = pd.DataFrame(rows)
    assert len(result)==(120 if stage=="loo_more" else 288)
    result.to_csv(OUT/f"loss_{stage}.csv",index=False)
    print(stage,int(result.batches.sum()),"batches","max",result.max_abs_loss_error.max(),flush=True)


def retrieve(root,s,f,seed,arm):
    if s in SCHEMES:
        stage = ("mechanism" if seed in SEEDS[:6] else "loo_more") if arm=="loo" else "primary"
    else:
        if arm=="loo_shuffle":
            return [get(root,"loo_test",s,f,seed,k,30) for k in SHUFFLES]
        stage = "loo_test" if arm=="loo" else "stress"
    return [get(root,stage,s,f,seed,arm,30)]


def summarize(stage):
    from analyze_runs import check_ledger
    extended = stage=="loo_more"
    frame = score_stage(stage,True)
    check_ledger(OUT,stage,frame)
    check_losses(stage)
    if extended:
        original = read_scores(OUT,"mechanism")
        data = pd.concat([read_scores(OUT,"primary"),original[original.arm=="loo"],frame])
        assert not data.duplicated(["scheme","fold","seed","arm","epoch"]).any()
        comparisons,schemes,seeds = MAIN,SCHEMES,SEEDS
    else:
        ref = read_scores(OUT,"stress")
        data = pd.concat([ref[ref.arm.isin(("kd","ce","scaled","scaled_constant"))],frame])
        comparisons,schemes,seeds = TEST,stress.REPEATS,stress.SEEDS
    idx = ["scheme","fold","seed","arm"]
    cols = ["train_f1","train_nll",*FIELDS]
    use = data[data.epoch.isin([15,30])]
    a,b = [use[use.epoch==e].set_index(idx)[cols] for e in (15,30)]
    z = b-a
    z["nll_diverges"] = (z.train_nll<0)&(z.nll>0)
    z["f1_diverges"] = (z.train_f1>0)&(z.f1<0)
    z = z.reset_index()
    z.loc[z.arm.isin(SHUFFLES),"arm"]="loo_shuffle"
    z.groupby("arm")[[*cols,"nll_diverges","f1_diverges"]].mean().to_csv(OUT/f"changes_{stage}.csv")
    data.loc[data.arm.isin(SHUFFLES),"arm"]="loo_shuffle"
    values = data.groupby([*idx,"epoch"])[cols].mean().reset_index()
    assert values.groupby(["arm","epoch"]).size().eq(len(schemes)*4*len(seeds)).all()
    blocks = [("all",seeds)]
    if extended:
        blocks.extend((("first",SEEDS[:6]),("second",SEEDS[6:])))
    summary,contrasts = [],[]
    for tag,keys in blocks:
        block = values[values.seed.isin(keys)]
        summary.append(block.groupby(["arm","epoch"])[cols].mean().reset_index().assign(subset=tag))
        m = block[block.epoch==30].groupby(["seed","arm"])[FIELDS].mean()
        for p,r in comparisons:
            diff = m.xs(p,level="arm")-m.xs(r,level="arm")
            for metric in FIELDS:
                contrasts.append(dict(subset=tag,metric=metric,contrast=p+"-"+r,**summarize_seed(diff[metric])))
    pd.concat(summary).to_csv(OUT/f"summary_{stage}.csv",index=False)
    contrasts = pd.DataFrame(contrasts)
    contrasts.to_csv(OUT/f"seeds_{stage}.csv",index=False)
    fixed(OUT,schemes,seeds,comparisons,stage,fetch=retrieve,fields=tuple(FIELDS))
    intervals = pd.read_csv(OUT/f"joint_{stage}.csv")
    ix = ["contrast","metric"]
    a = contrasts[contrasts.subset=="all"].set_index(ix).sort_index()
    b = intervals[intervals.rule=="groups_seeds"].set_index(ix).sort_index()
    np.testing.assert_allclose(a.estimate,b.estimate,rtol=0,atol=1e-11)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action",choices=("audit","train","loo_more","loo_test"))
    parser.add_argument("--only",choices=("loo_more","loo_test"),default="loo_more")
    args = parser.parse_args()
    act = args.action
    if act=="train":
        train([args.only])
    else:
        with threadpool_limits(limits=1):
            audit() if act=="audit" else summarize(act)
