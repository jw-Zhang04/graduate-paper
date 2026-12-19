"""Rebuild sample order, view, binary objective and logit derivatives without model code."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, xlogy
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits

from source_audit import P, LOCAL, RESULTS, development
from partitions import GRID


def per_run(folder, record, labels, targets):
    params = record["config"]
    key = {k:params[k] for k in ("stage","scheme","fold","seed","arm")}
    arm = params["arm"]
    with np.load(folder/"outputs.npz") as z:
        pos, vpos = z["tr"], z["va"]
        m = z["trace"]
        observed = z["loss"]
        val, raw = z["val"], z["raw"]
    assert np.array_equal(targets.row, pos)
    y = labels[pos]
    teacher = targets[["loo_raw","loo_flip"] if arm == "loo" else ["raw","flip"]].to_numpy().astype("f4")
    rng = np.random.default_rng(params["order"] + 10000)
    n = len(y)
    ids, flips = [], []
    for epoch in range(len(m)):
        ids.append(rng.permutation(n))
        flips.append((rng.random(n) < .5)[ids[-1]].astype(int))
    ids, flips = np.stack(ids), np.stack(flips)
    y = y[ids]
    q = expit(teacher[ids,flips].astype(float)/2)
    wrong_q = expit(teacher[ids,1-flips].astype(float)/2)
    sizes = np.asarray(params["batches"])
    starts = np.cumsum(sizes) - sizes
    ce = np.logaddexp(0, m*(1-2*y))
    def objective(t):
        kl = np.logaddexp(0, m/2) - t*m/2 + xlogy(t,t) + xlogy(1-t,1-t)
        return .5*ce + 2*kl
    def sums(a):
        return np.add.reduceat(a, starts, axis=1)
    supervised = arm in ("ce","ls")
    if arm == "ls":
        expected = sums(np.logaddexp(0,m) - (.9*y+.05)*m)/sizes
    else:
        expected = sums(ce if arm == "ce" else objective(q)) / sizes
    diff = np.abs(observed - expected)
    swapped = np.abs(observed - sums(objective(wrong_q)) / sizes)
    check = dict(**key, batches=observed.size, max_abs_loss_error=diff.max(),
                 swapped_error_over_1e5=int((swapped > 1.e-5).sum()) if not supervised else 0,
                 swapped_error_median=np.median(swapped) if not supervised else np.nan)
    assert diff.max() < 2.e-5, check
    if arm=="ls":
        return check,[]
    if params["stage"] == "replay":
        root = "pretrained_teacher" if arm == "kd" else "epoch_threshold_review"
        ref = P/root/"fits"/str(params["fold"])/f"{arm}_{params['seed']}"
        errors = []
        for file, scores in (("curves", raw), ("development", val)):
            old = pd.read_csv(ref/f"{file}.csv").set_index("epoch").loc[list(GRID)]
            truth = labels[vpos]
            nll = np.logaddexp(0., scores*(1-2*truth)).mean(axis=1)
            f1 = [f1_score(truth, z>0, average="macro") for z in scores]
            errors.append([np.max(np.abs(nll-old.val_nll)), np.max(np.abs(f1-old.val_f1))])
        check["max_nll_error"], check["max_f1_error"] = np.max(errors, axis=0)
        assert check["max_nll_error"] < 1.e-6 and check["max_f1_error"] < 1.e-12

    # For a fixed student logit difference m, compute dL/d(logit_1) before reduction.
    # The coefficient multiplying (p_T - q_T) equals lambda*T = 1.
    g0 = expit(m) - y
    gt = .5*g0 + expit(m/2) - q
    gh = .5*g0 + expit(m/2) - y
    def lengths(x):
        return np.sqrt(sums(x**2))
    def cosine(x, z):
        return sums(x*z)/np.maximum(lengths(x)*lengths(z), 1.e-30)
    cos = cosine(g0, gt)
    stats = []
    for left,right in ((1,5),(6,10),(11,15),(16,20),(21,25),(26,30)):
        ix = slice(left-1,right)
        # Concatenate the output coordinates of all mean-reduced minibatch losses.
        def dot(a,b):
            return float((sums(a*b)[ix] / sizes**2).sum())
        ss0, sst, ssh = dot(g0,g0), dot(gt,gt), dot(gh,gh)
        ss = sums(gt**2)[ix]/sizes**2
        stats.append(dict(**key, start=left, end=right,
            logit_cosine=dot(g0,gt)/np.sqrt(ss0*sst),
            hard_kd_cosine=dot(gh,gt)/np.sqrt(ssh*sst),
            batch_median_cosine=np.median(cos[ix]),
            opposite_signs=np.mean(g0[ix]*gt[ix]<0),
            kd_over_ce_norm=np.sqrt(sst/ss0),
            soft_minus_hard_over_kd=np.sqrt(dot(gt-gh,gt-gh)/sst),
            last_batch_samples=sizes[-1], last_batch_energy=ss[:,-1].sum()/ss.sum(),
            last_batch_expected_samples=sizes[-1]/n,
            n_exposures=int(m[ix].size)))
    return check, stats


def collect(root, stages, out):
    hints = pd.read_csv(root/"hints.csv.gz", float_precision="round_trip")
    groups = {(s,int(f)):a for (s,f),a in hints[~hints.inner].groupby(["scheme","fold"])}
    y = development().label.to_numpy()
    checks, stats = [], []
    for stage in stages:
        path = root/f"runs_{stage}.csv"
        runs = pd.read_csv(path)
        for run in runs.itertuples():
            if run.arm not in ("kd","ce","loo"):
                continue
            folder = LOCAL/"fits"/stage/f"{run.scheme}{run.fold}"/f"{run.arm}_{run.seed}_{run.order}"
            record = json.loads((folder/"record.json").read_text(encoding="utf-8"))
            check, rows = per_run(folder, record, y, groups[run.scheme,run.fold])
            checks.append(check)
            stats.extend(rows)
    df = pd.DataFrame(checks)
    series = pd.DataFrame(stats)
    df.to_csv(root/f"loss_{out}.csv", index=False)
    series.to_csv(root/f"dynamics_{out}.csv.gz", index=False)
    print(df.groupby("arm").agg({"batches":"sum","max_abs_loss_error":"max","swapped_error_over_1e5":"sum"}))
    cols = ["logit_cosine","batch_median_cosine","opposite_signs","kd_over_ce_norm","soft_minus_hard_over_kd"]
    means = series.groupby(["stage","arm","end"])[cols].mean()
    means.to_csv(root/f"gradients_{out}.csv")
    print(means.round(4).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stages", nargs="+")
    parser.add_argument("--out", required=True)
    parser.add_argument("--corrected", action="store_true")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        collect(RESULTS/"corrected" if args.corrected else RESULTS, args.stages, args.out)
