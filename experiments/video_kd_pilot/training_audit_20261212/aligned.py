"""Test the existing teacher on the student's actual eight frames and match target scale."""
import argparse
import json
import sys
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit
from threadpoolctl import threadpool_limits

from partitions import SEEDS, head, summary, split_indices
from regroup import OUT, SCHEMES, read_corrected
from source_audit import DATA, P, LOCAL

ARMS = ("same_input","scale_match")


def encode():
    sys.path.insert(0,str(P/"pretrained_teacher"))
    import teacher
    import torch
    torch.set_num_threads(2)
    d,_ = read_corrected()
    pixels = np.load(DATA/"rlvs_full_rgb.npy", mmap_mode="r")
    offset = np.load(LOCAL/"offset_frames.npy", mmap_mode="r")
    np.testing.assert_array_equal(np.load(LOCAL/"offset_ids.npy"),d["index"])
    assert offset.shape == (len(d),16,64,64,3)
    assert pixels.shape[1:] == (8,64,64,3)
    for name,images,rows in (("same_input",pixels,d),("full16",offset,d.assign(index=np.arange(len(d))))):
        print("extracting",name,flush=True)
        x = teacher.features(rows,pixels=images)
        assert x.shape == (len(d),2,512) and np.isfinite(x).all()
        np.savez(LOCAL/f"teacher_{name}.npz",ids=d["index"].to_numpy(),x=x)


def matched(train, labels, goal):
    signed = (2*labels[:,None]-1)*train
    assert np.all(signed>0) and .5<goal<1
    scale = brentq(lambda k:expit(k*signed/2).mean()-goal,0.,100.)
    np.testing.assert_allclose(expit(scale*signed/2).mean(),goal,rtol=0,atol=1e-11)
    assert np.array_equal(np.argsort(train.ravel()),np.argsort((scale*train).ravel()))
    return scale


def prepare():
    d,table = read_corrected()
    y = d.label.to_numpy()
    original = pd.read_csv(OUT/"hints.csv.gz",float_precision="round_trip")
    teacher_val = pd.read_csv(OUT/"teacher_validation.csv.gz",float_precision="round_trip")
    rows,hints,points = [],[],[]
    features = {}
    for name in ("same_input","full16"):
        with np.load(LOCAL/f"teacher_{name}.npz") as z:
            np.testing.assert_array_equal(z["ids"],d["index"])
            features[name] = z["x"]
    for s in SCHEMES:
        for f in range(4):
            tr,va = split_indices(d,table,s,f)
            base = original[(original.scheme==s)&(original.fold==f)&~original.inner]
            reference = teacher_val[(teacher_val.scheme==s)&(teacher_val.fold==f)]
            np.testing.assert_array_equal(base.row,tr)
            np.testing.assert_array_equal(reference.row,va)
            start = base[["raw","flip"]].to_numpy()
            m = reference.teacher_margin.to_numpy()
            training,validation = {"original":start},{"original":m}
            for name,x in features.items():
                with threadpool_limits(limits=20,user_api="blas"):
                    z = head(x,y,tr,np.r_[tr,va])
                training[name] = z[:len(tr)]
                validation[name] = z[len(tr):,0]
            goal = summary(y[tr],training["same_input"])["mean_q"]
            scale = matched(start,y[tr],goal)
            training["scale_match"] = start*scale
            validation["scale_match"] = m*scale
            labels = y[va]
            frame = pd.DataFrame(dict(scheme=s,fold=f,row=tr))
            for name,h in training.items():
                fit = summary(y[tr],h)
                info = summary(labels,validation[name][:,None])
                stats = dict(scheme=s,fold=f,teacher=name,scale=scale if name=="scale_match" else 1.,
                             train_n=len(tr),n=len(va),f1=info["f1"],auc=info["auc"],
                             acc=info["correct_views"],val_q=info["mean_q"],
                             train_q=fit["mean_q"],train_both_acc=fit["correct_views"],
                             train_original_f1=fit["f1"],disagreements=int(((m>0)!=(validation[name]>0)).sum()),
                             delta_hint=np.mean(np.abs(expit(h/2)-expit(start/2))))
                rows.append(stats)
                if name in ARMS:
                    frame[name+"_raw"],frame[name+"_flip"] = h.T
            points.append(pd.DataFrame(dict(scheme=s,fold=f,row=va,**validation)))
            hints.append(frame)
            print(s,f,"goal",round(goal,4),"alpha",round(scale,5),flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(OUT/"aligned_teachers.csv",index=False)
    pd.concat(points).to_csv(OUT/"aligned_validation.csv.gz",index=False)
    pd.concat(hints).to_csv(OUT/"aligned_hints.csv.gz",index=False)
    print(table.groupby("teacher")[["train_q","train_both_acc","f1","auc","acc","scale","delta_hint"]].mean().round(5).to_string())


def teacher_effects():
    from uncertainty import evaluate_pair,draw_weights,DRAWS,FIELDS
    d,table = read_corrected()
    groups = np.unique(d.group,return_inverse=True)[1].ravel()
    w = draw_weights(d.group.nunique(),DRAWS)
    scores = pd.read_csv(OUT/"aligned_validation.csv.gz",float_precision="round_trip")
    summary_rows = []
    original = pd.read_csv(OUT/"teachers.csv")
    for left,right in (("same_input","original"),("full16","original"),("same_input","full16")):
        estimates = []
        for (s,f),part in scores.groupby(["scheme","fold"]):
            tr,va = split_indices(d,table,s,f)
            np.testing.assert_array_equal(part.row,va)
            label = d.label.to_numpy()[va]
            old = original.query("scheme==@s and fold==@f and not inner and subset=='val'").iloc[0]
            info = summary(label,part.original.to_numpy()[:,None])
            for key in ("f1","auc"):
                np.testing.assert_allclose(info[key],old[key],rtol=0,atol=1e-12)
            m = [part[name].to_numpy()[None,:] for name in (left,right)]
            values,_ = evaluate_pair(label,groups[va],*m,w)
            estimates.append(values)
        assert len(estimates)==20
        result = np.stack(estimates)
        value = result.mean(0)
        sims = value[-DRAWS:]
        assert np.isfinite(sims).all()
        for k,field in enumerate(FIELDS):
            lo,hi = np.quantile(sims[:,k],[.025,.975])
            summary_rows.append(dict(contrast=left+"-"+right,metric=field,
                estimate=value[0,k],exp_low=lo,exp_high=hi,n_positive_folds=(result[:,0,k]>0).sum()))
    contrasts = pd.DataFrame(summary_rows)
    contrasts.to_csv(OUT/"aligned_teacher_effects.csv",index=False)
    print(contrasts[contrasts.metric.isin(["f1","auc"])].round(5).to_string(index=False))


def training():
    from students import configure, fit, fold_data
    import torch
    configure()
    d,table = read_corrected()
    base = pd.read_csv(OUT/"hints.csv.gz",float_precision="round_trip")
    hints = pd.read_csv(OUT/"aligned_hints.csv.gz",float_precision="round_trip")
    pixels = np.load(DATA/"rlvs_full_rgb.npy", mmap_mode="r")
    runs = []
    for s in SCHEMES:
        for f in range(4):
            data = fold_data(d,table,base,pixels,s,f)
            sub = hints[(hints.scheme==s)&(hints.fold==f)]
            np.testing.assert_array_equal(sub.row,data["tr"])
            for arm in ARMS:
                x = sub[[arm+"_raw",arm+"_flip"]].to_numpy()
                assert np.isfinite(x).all()
                m = torch.tensor(x,dtype=torch.float32,device="cuda")
                data["hints"][arm] = torch.stack([-m/2,m/2],dim=-1)
            for seed in SEEDS[:6]:
                for arm in ARMS:
                    result = fit("aligned",s,f,seed,arm,seed,data)
                    runs.append({**result["config"],"seconds":result["seconds"]})
            print("aligned",s,f,len(runs),flush=True)
    pd.DataFrame(runs).to_csv(OUT/"runs_aligned.csv",index=False)


def analyze():
    from analyze_runs import check_ledger
    from collect import score_stage,read_scores
    from dynamics import per_run
    import uncertainty
    y = read_corrected()[0].label.to_numpy()
    hints = pd.read_csv(OUT/"aligned_hints.csv.gz",float_precision="round_trip")
    scores = score_stage("aligned",True)
    check_ledger(OUT,"aligned",scores)
    checks = []
    for (s,f),h in hints.groupby(["scheme","fold"]):
        for arm in ARMS:
            soft = h.assign(raw=h[arm+"_raw"].to_numpy(),flip=h[arm+"_flip"].to_numpy())
            for seed in SEEDS[:6]:
                folder = LOCAL/"fits"/"aligned"/f"{s}{f}"/f"{arm}_{seed}_{seed}"
                cfg = json.loads((folder/"record.json").read_text(encoding="utf-8"))["config"]
                assert cfg["arm"]==cfg["target"]==arm and cfg["seed"]==cfg["order"]==seed
                row,_ = per_run(folder,dict(config=dict(cfg,arm="kd")),y,soft)
                checks.append(dict(row,arm=arm))
    check = pd.DataFrame(checks)
    assert len(check)==240
    check.to_csv(OUT/"loss_aligned.csv",index=False)
    main = read_scores(OUT,"primary")
    score = pd.concat([scores,main[main.seed.isin(SEEDS[:6])]])
    means = score.groupby(["arm","epoch"])[["train_f1","train_nll","f1","auc","acc","nll"]].mean()
    means.to_csv(OUT/"aligned_means.csv")
    print(means.xs(30,level="epoch").round(5))
    uncertainty.analyze(OUT,"aligned",uncertainty.DRAWS)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action",choices=("encode","prepare","train","analyze"))
    mode = parser.parse_args().action
    if mode=="encode":
        encode()
    elif mode=="train":
        training()
    else:
        with threadpool_limits(limits=1):
            if mode=="prepare":
                prepare()
                teacher_effects()
            else:
                analyze()
