"""Training-only selection of epoch, logit scale and decision threshold."""
import argparse
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import expit
from threadpoolctl import threadpool_limits

from collect import predictions, metrics, METRICS
from source_audit import RESULTS, development
from partitions import GRID, SEEDS
from regroup import OUT


def scale(y,m):
    def cost(s):
        return np.logaddexp(0, m*s*(1-2*y)).mean()
    result = minimize_scalar(cost,method="bounded",bounds=(.05,5.),options={"xatol":1e-8})
    assert result.success and result.fun <= cost(1.)+1.e-7
    return result.x


def threshold(y,m):
    values = np.unique(m)
    candidates = np.unique(np.r_[np.nextafter(values[0],-np.inf), (values[1:]+values[:-1])/2, values[-1], 0.])
    f1 = metrics(y,m[None,:]-candidates[:,None])["f1"]
    ix = np.lexsort((candidates, np.abs(candidates), -f1))[0]
    assert f1[ix] >= f1[candidates==0][0]
    return candidates[ix]


def choose(m, y):
    inner = metrics(y,m)
    nll_ix = int(inner["nll"].argmin())
    f1_ix = int(np.lexsort((GRID,inner["nll"],-inner["f1"]))[0])
    for rule,ix in (("inner_nll",nll_ix),("inner_f1",f1_ix),("fixed15",2),("fixed30",4)):
        yield dict(rule=rule, ix=ix, epoch=GRID[ix], multiplier=scale(y,m[ix]),
                   threshold=threshold(y,m[ix]), inner_nll=inner["nll"][ix], inner_f1=inner["f1"][ix])


def main(corrected):
    root = OUT if corrected else RESULTS
    d = development()
    if corrected:
        d["group"] = pd.read_csv(OUT/"partitions.csv").group
    y = d.label.to_numpy()
    outer = predictions(root,"primary")
    inner = predictions(root,"inner")
    rows = []
    for key,(va,z) in inner.items():
        s,f,seed,order,arm=key
        test,logits = outer[key]
        assert seed in SEEDS[:6] and seed==order
        assert not set(d.group.iloc[va]).intersection(d.group.iloc[test])
        # Decide every policy before using the labels of the outer fold.
        policies = list(choose(z,y[va]))
        for policy in policies:
            m = logits[[policy["ix"]]]
            raw = metrics(y[test],m)
            calibrated = metrics(y[test],policy["multiplier"]*m)
            shifted = metrics(y[test],m-policy["threshold"])
            assert raw["auc"]==calibrated["auc"] and raw["f1"]==calibrated["f1"]
            rows.append(dict(scheme=s,fold=f,seed=seed,arm=arm,**policy,
                **{k:v[0] for k,v in raw.items()}, scaled_nll=calibrated["nll"][0],
                scaled_brier=calibrated["brier"][0], threshold_f1=shifted["f1"][0],
                threshold_acc=shifted["acc"][0], threshold_p=expit(policy["threshold"])))
    frame = pd.DataFrame(rows)
    assert len(frame)==5*4*6*2*4
    frame.to_csv(root/"nested.csv", index=False,float_format="%.17g")
    cols = ["epoch",*METRICS,"multiplier","scaled_nll","scaled_brier","threshold_p","threshold_f1","threshold_acc"]
    means = frame.groupby(["rule","arm"])[cols].mean()
    means.to_csv(root/"nested_means.csv")
    frame.groupby(["rule","arm","epoch"]).size().rename("n").to_csv(root/"nested_epochs.csv")
    print(means[["epoch","f1","auc","nll","multiplier","scaled_nll","threshold_f1"]].round(4))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--corrected", action="store_true")
    with threadpool_limits(limits=1):
        main(parser.parse_args().corrected)
