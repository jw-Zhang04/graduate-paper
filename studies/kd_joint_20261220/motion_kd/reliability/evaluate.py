"""Replay held-out predictions and trace the same cross-fitted teachers as used in training."""
import numpy as np
import pandas as pd
from scipy.special import log_softmax, softmax
import torch

from fit import ARMS, FIRST, OUT, ce, pools
from run import votes
from model import load, predict
from score import measure

BASE = ("CE", "D", "H", "E")
NAMES = BASE + ARMS + ("LS", "K")


def paired_windows(part, z, count, rival):
    """Within recording compare the same competing action c with all-teachers-correct windows."""
    y = part.y.to_numpy()
    votes_here, c = count[part.index], rival[part.index]
    masked = np.where(np.eye(6, dtype=bool)[y], -np.inf, z/2)
    conditional = softmax(masked, axis=2)
    change = np.zeros((len(z), 2))
    n = 0
    for _, pos in part.groupby("trial").indices.items():
        assert len(np.unique(y[pos])) == 1
        anchor = pos[votes_here[pos] == 0]
        conflict = pos[votes_here[pos] >= 2]
        if not len(anchor) or not len(conflict):
            continue
        for label in np.unique(c[conflict]):
            use = conflict[c[conflict] == label]
            margin = z[:, :, label] - z[:, :, y[pos[0]]]
            for j, value in enumerate((conditional[:, :, label], margin)):
                change[:, j] += value[:, use].sum(1) - len(use)*value[:, anchor].mean(1)
            n += len(use)
    return n, change / n if n else np.full_like(change, np.nan)


def replay(d, x):
    route = pd.read_csv(OUT/"routes.csv").set_index(["fold", "arm"]).source
    steps = pd.read_csv(FIRST/"stops.csv", index_col="fold").CE
    fit = pd.concat([pd.read_csv(OUT/f) for f in ("fit.csv", "runner_fit.csv")])
    fit = fit.set_index(["fold", "seed", "arm"], verify_integrity=True)
    old = pd.read_csv(FIRST/"overfit.csv").query("endpoint=='common'").set_index(["h", "seed", "arm"])
    assert len(fit) == len(list(OUT.glob("*/*.pt")))
    decisions = np.empty((len(ce.SEEDS), len(NAMES), len(d)), np.uint8)
    rows = []
    last = d.groupby(["person", "y", "trial"]).score.transform("any")
    assert (d.score.sum(), (~last).sum()) == (1381, 10709)
    ref, count, rival = votes(d)
    with np.load(FIRST/"logits.npz") as archive:
        for h, g in d.groupby("fold"):
            people = set(d.person[d.fold != h])
            assert people.isdisjoint(g.person)
            t = steps[h]
            for i, seed in enumerate(ce.SEEDS):
                cache, training = {}, {}
                for arm in NAMES:
                    source = arm if arm in BASE or arm == "K" else route[h, arm]
                    if source not in cache:
                        root = FIRST if source in BASE else OUT
                        net, info = load(root/source/f"{t}_fold{h}_{seed}.pt")
                        assert (info["seed"], info["held"], info["step"]) == (seed, [h], t)
                        assert set(info["people"]) == people and info["n"] == len(d)-len(g)
                        z = predict(net, x[g.index]).numpy()
                        assert np.isfinite(z).all()
                        if source in BASE:
                            saved = archive[f"{h}_{seed}_{arm}_{t}"]
                            np.testing.assert_array_equal(z[g.score].argmax(1), saved.argmax(1))
                        cache[source] = z
                    cache[arm] = cache[source]
                    training[arm] = (old if source in BASE else fit).at[(h, seed, source), "train_f1"]
                z = np.stack([cache[arm] for arm in NAMES]).astype(float)
                decisions[i][:, g.index] = z.argmax(2)
                for view, keep in (("index", d.score), ("other", ~last)):
                    for person, part in g[keep.loc[g.index]].groupby("person"):
                        y = part.y.to_numpy()
                        idx = part.index
                        pred = z[:, g.index.get_indexer(idx)]
                        metrics = measure(pred[None], 2*np.log(ref[idx]), y, 2)
                        # Temperature-2 KL on alternatives, weighted by their teacher probability mass.
                        omit = ~np.eye(6, dtype=bool)[y]
                        q = ref[idx][omit].reshape(-1, 5)
                        lp = log_softmax(pred[:, omit].reshape(len(NAMES), -1, 5)/2, axis=-1)
                        kl = (q * (np.log(q/q.sum(1, keepdims=True)) - lp)).sum(2).mean(1)
                        n, paired = paired_windows(part, pred, count, rival)
                        for j, arm in enumerate(NAMES):
                            rows.append((view, h, person, seed, arm, metrics["F1"][0, j],
                                         metrics["accuracy"][0, j], metrics["NLL"][0, j],
                                         metrics["matched_conditional_cos"][0, j], kl[j], training[arm],
                                         n, *paired[j]))
            print("verified fold", h, flush=True)
    columns = "view fold person seed arm F1 acc NLL cos mKL train_f1 n_paired rival_prob rival_margin"
    scores = pd.DataFrame(rows, columns=columns.split())
    scores["gap"] = scores.train_f1 - scores.F1
    assert len(scores) == 2*24*6*len(NAMES)
    scores.to_csv(OUT/"scores.csv.gz", index=False)
    np.savez_compressed(OUT/"decisions.npz", pred=decisions, arms=NAMES, seeds=ce.SEEDS)
    return scores, decisions, ref.argmax(1), count, rival


def trace(d, pred, teacher, count, rival):
    """Split macro-F1 exactly by window. Keep counts separate from equal-person means."""
    models = dict(zip(NAMES, pred.transpose(1, 0, 2)))
    last = d.groupby(["person", "y", "trial"]).score.transform("any")
    rows = []
    for view, g in (("index", d[d.score]), ("other", d[~last])):
        for person, part in g.groupby("person"):
            ix, y = part.index, part.y.to_numpy()
            true = np.eye(6)[y]
            ref = teacher[ix]
            groups = {"ref_right": ref == y, "ref_wrong": ref != y}
            groups.update({f"votes{v}": count[ix] == v for v in range(4)})
            groups.update({f"y{c}": y == c for c in range(6)})
            for key in ("E-H", "W-E", "Wm-Rm", "R-E", "G-H", "R-G", "W-G", "K-R", "E-K"):
                new, old = (models[name][:, ix] for name in key.split("-"))
                a, b = np.eye(6)[old], np.eye(6)[new]
                def f1(p):
                    return (2*true*p).sum(1)/(true+p).sum(1)
                fa, fb = f1(a), f1(b)
                share = (b-a)*(2*true-(fa+fb)[:, None]/2)/(true+(a+b)/2).sum(1)[:, None]
                np.testing.assert_allclose(share.sum(1), fb-fa, atol=1e-12)
                change = 100*share.mean(2).mean(0)
                fixed, lost = (old != y) & (new == y), (old == y) & (new != y)
                for label, take in groups.items():
                    wrong = rival[ix] if label.startswith("votes") else ref
                    same = (count[ix] >= 2) if label.startswith("votes") else (ref != y)
                    rows.append((view, part.fold.iloc[0], person, key, label, take.sum(), change[take].sum(),
                                 (fixed & take).sum(), (lost & take).sum(),
                                 (fixed & take & same & (old == wrong)).sum(),
                                 (lost & take & same & (new == wrong)).sum()))
    parts = pd.DataFrame(rows, columns="view fold person pair group windows f1_part fixed lost fixed_same lost_same".split())
    parts.to_csv(OUT/"parts.csv.gz", index=False)
    return parts


def summarize(scores, parts):
    levels = scores.groupby(["view", "arm"])[["F1", "acc", "NLL", "cos", "mKL", "train_f1", "gap"]].mean()
    levels.to_csv(OUT/"levels.csv")
    rows = []
    for view, g in scores.groupby("view"):
        f = g.pivot(index=["person", "fold", "seed"], columns="arm", values="F1")
        delta = {}
        for k in ("W-E", "Wm-Rm", "W-H", "W-CE", "W-LS", "R-E", "G-H", "E-H",
                  "H-CE", "D-LS", "LS-CE", "E-CE", "R-G", "W-G", "K-R", "E-K"):
            x, y = k.split("-")
            delta[k] = f[x] - f[y]
        # Two orders of restoring within-group information, averaged with equal weight.
        delta["wrong_detail"] = (delta["R-G"]-delta["W-E"])/2
        delta["right_detail"] = (delta["W-G"]-delta["R-E"])/2
        np.testing.assert_allclose(delta["G-H"]+delta["wrong_detail"]+delta["right_detail"], delta["E-H"])
        pw = np.random.default_rng(20261221).multinomial(24, [1/24]*24, 20000)/24
        for key, values in delta.items():
            person = values.groupby("person").mean()
            lo, hi = np.quantile(pw @ person.to_numpy(), [.025, .975])
            detail = parts[(parts.pair == key) & (parts.view == view)]
            for prefix in ("ref_", "votes", "y") if len(detail) else ():
                total = detail[detail.group.str.startswith(prefix)].groupby("person").f1_part.sum()
                np.testing.assert_allclose(total, person, atol=1e-10)
            folds = values.groupby("fold").mean()
            rows.append((view, key, person.mean(), lo, hi, (person > 1e-9).sum(), (person < -1e-9).sum(),
                         (values.groupby("seed").mean() > 1e-9).sum(), *folds))
    pairs = pd.DataFrame(rows, columns="view pair mean lo hi up down up_seeds fold0 fold1 fold2 fold3".split())
    pairs.to_csv(OUT/"pairs.csv", index=False)
    print(levels.round(4).to_string())
    print(pairs.round(3).to_string(index=False))


if __name__ == "__main__":
    torch.set_num_threads(1)
    data, raw = pools.build("MOT", verify=True)
    scores, predictions, ref, count, rival = replay(data, raw)
    summarize(scores, trace(data, predictions, ref, count, rival))
