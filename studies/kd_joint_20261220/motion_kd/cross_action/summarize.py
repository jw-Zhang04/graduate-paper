"""Paired person means, changes of side and six-way decisions. Runs from saved logits."""
import numpy as np
import pandas as pd
from scipy.special import log_softmax
from replay import ARMS, PAIRS, OUT, REL, UP, WALK, votes, ce, recording_pairs, FIRST
from train_cross import MOT

UNIT = ["view", "person", "fold", "seed"]
CONTRASTS = (*PAIRS, "interaction")


def contrasts(table):
    v = table.unstack("arm")
    arms = {key: v.xs(key, axis=1, level="arm") for key in ARMS}
    effects = {}
    for key in PAIRS:
        a, b = key.split("-")
        effects[key] = arms[a]-arms[b]
    effects["interaction"] = effects["E-A"]-effects["B-K"]
    np.testing.assert_allclose(effects["interaction"], effects["E-B"]-effects["A-K"], atol=1e-10)
    return pd.concat(effects, names=["pair"]).reorder_levels(UNIT+["pair"]).sort_index()


def weighted(path, key, fields):
    table = pd.read_csv(OUT/path)
    keys = UNIT+[key]
    vals = table[fields].mul(table.n_bad, axis=0).groupby([table[k] for k in keys]).sum()
    return vals.div(table.groupby(keys).n_bad.sum(), axis=0)


def summarize(effects):
    rng = np.random.default_rng(20261221)
    rows = []
    for (view, pair), g in effects.groupby(["view", "pair"]):
        people = g.groupby("person").mean()
        draws = rng.integers(len(people), size=(20000, len(people)))
        for metric in g.columns:
            col = people[metric].to_numpy()
            lo, hi = np.quantile(col[draws].mean(1), [.025, .975])
            rows.append((view, pair, metric, len(col), col.mean(), lo, hi, (col>0).sum(), (col<0).sum(),
                         (g[metric].groupby("seed").mean()>0).sum(), (g[metric].groupby("fold").mean()>0).sum()))
    return pd.DataFrame(rows, columns="view pair metric people mean lo hi up down seeds_up folds_up".split())


def margins():
    per = weighted("margins.csv", "arm", ["conflict", "anchor", "relative", "distance"])
    parts = weighted("components.csv", "pair", ["feature", "head", "feature_old_head", "feature_new_head"])
    delta = contrasts(per)
    np.testing.assert_allclose(delta.loc[parts.index, "relative"], parts.feature+parts["head"], atol=5e-6)
    assert delta.loc[("other", slice(None), slice(None), slice(None), "B-K"), :].shape[0]==21*6
    n = pd.read_csv(OUT/"margins.csv").query("arm == 'K' and seed == @ce.SEEDS[0]")
    count = n.groupby(["view", "person"])[["n_bad","n_ref"]].sum()
    people = delta.groupby(["view", "pair", "person"]).mean().join(count)
    people.to_csv(OUT/"people.csv")
    sizes = people.groupby(["view","pair"]).n_bad.sum()
    (people.relative*people.n_bad).groupby(["view","pair"]).sum().div(sizes).rename(
        "pooled_relative").to_csv(OUT/"pooled.csv")
    summary = pd.concat([summarize(delta), summarize(parts)])
    print(summary.query("view=='other' and (metric=='relative' or pair=='B-K')").round(5).to_string(index=False))
    return summary


def evaluate():
    d = pd.read_csv(FIRST.parents[1]/"base_ce/compact/results/MOT/index.csv.gz")
    _, count, rival = votes(d)
    last = d.groupby(["person", "y", "trial"]).score.transform("any")
    paired = np.zeros(len(d), bool)
    for _, _, _, bad, _ in recording_pairs(d, count, rival):
        paired[bad] = True
    with np.load(OUT/"logits.npz") as archive:
        z = np.stack([archive[a] for a in ARMS]).astype(float)
        np.testing.assert_array_equal(archive["seeds"], ce.SEEDS)
    pred = z.argmax(-1)
    margin = z[..., UP]-z[..., WALK]
    rows, changes, classes, transitions = [], [], [], []
    for view, mask in (("index", d.score), ("other", ~last)):
        for person, g in d[mask].groupby("person"):
            h = g.fold.iloc[0]
            ix, y = g.index.to_numpy(), g.y.to_numpy()
            true = np.eye(6)[y]
            p = pred[:, :, ix]
            m = margin[:, :, ix]
            onehot = np.eye(6)[p]
            class_f1 = 100*(2*true*onehot).sum(2)/(true+onehot).sum(2)
            f1 = class_f1.mean(-1)
            nll = -(true*log_softmax(z[:, :, ix], axis=-1)).sum(-1).mean(-1)
            walk, up = y==WALK, y==UP
            clash = walk & (count[ix]>=2)
            to_up = clash & (rival[ix]==UP)
            freq = np.zeros(len(y))
            for trial in np.unique(g.trial[clash]):
                take = clash & (g.trial.to_numpy()==trial)
                freq[take] = to_up[take].mean()
            for j, arm in enumerate(ARMS):
                for s, seed in enumerate(ce.SEEDS):
                    a = p[j, s]
                    rows.append((view, person, h, seed, arm, f1[j,s], 100*(a==y).mean(), nll[j,s],
                                 100*(a[walk]==UP).mean(), 100*(a[up]==WALK).mean(),
                                 m[j,s,walk].mean(), m[j,s,up].mean()))
            for pair in PAIRS:
                j, l = map(ARMS.index, pair.split("-"))
                new, old = p[j], p[l]
                fix, loss = (old!=y)&(new==y), (old==y)&(new!=y)
                enter, leave = (old==WALK)&(new==UP), (old==UP)&(new==WALK)
                toward = (new==UP).astype(int)-(old==UP)
                both = (old!=y)&(new!=y)
                right, left = (m[j]>0)&(m[l]<=0), (m[j]<=0)&(m[l]>0)
                for label, (name, _) in enumerate(MOT):
                    take = y==label
                    gain = int(fix[:,take].sum())-int(loss[:,take].sum())
                    classes.append((view,person,h,pair,name,take.sum(),gain,100*gain/(len(new)*take.sum()),
                                    (class_f1[j,:,label]-class_f1[l,:,label]).mean()))
                    if label in (0,UP,WALK):
                        matrix = np.bincount((6*old[:,take]+new[:,take]).ravel(), minlength=36).reshape(6,6)
                        assert matrix.sum()==len(new)*take.sum()
                        for before, after in zip(*np.nonzero(matrix)):
                            transitions.append((view,person,pair,name,MOT[before][0],MOT[after][0],matrix[before,after]))
                for group, take in (("all", np.ones(len(y),bool)), ("walk",walk), ("up",up),
                                    ("walk_conflict",clash), ("walk_to_up",to_up), ("paired", paired[ix])):
                    if not take.any():
                        continue
                    counts = [arr[:, take].sum() for arr in (fix,loss,right,left,enter,leave)]
                    if group=="walk_conflict":
                        values = []
                        for eligible in (~both, both):
                            net = (eligible*toward).sum(0)
                            values.extend([net @ to_up, net @ freq])
                        assert values[0] == enter[:,to_up].sum()-leave[:,to_up].sum()
                    else:
                        values = [np.nan]*4
                    changes.append((view, person, h, pair, group, take.sum(), *counts, *values))
    scores = pd.DataFrame(rows, columns=UNIT+["arm","F1","acc","NLL","walk_err_up","up_err_walk","walk_margin","up_margin"])
    assert len(scores)==2*24*6*4
    scores.to_csv(OUT/"scores.csv.gz", index=False)
    scores = scores.set_index(UNIT+["arm"])
    old = pd.read_csv(REL/"scores.csv.gz").query("arm in ['K','E']").set_index(UNIT+["arm"])
    np.testing.assert_allclose(scores.loc[old.index, ["F1","NLL"]],old[["F1","NLL"]],atol=1e-6)
    effects = contrasts(scores)
    levels = scores.groupby(["view", "arm"]).mean()
    levels.to_csv(OUT/"levels.csv")
    print(levels.round(5))
    counts = pd.DataFrame(changes, columns="view person fold pair group windows fix loss to_up_side to_walk_side walk_up up_walk observed expected wrong_obs wrong_exp".split())
    counts.to_csv(OUT/"changes.csv", index=False)
    combined = counts.groupby(["view","pair","group"]).sum(min_count=1).drop(columns=["person","fold"])
    combined.to_csv(OUT/"totals.csv")
    cls = pd.DataFrame(classes, columns="view person fold pair label windows net recall_delta f1_delta".split())
    split = cls.groupby(["view","person","fold","pair"]).f1_delta.mean()
    by_person = effects.groupby(["view","person","fold","pair"]).F1.mean()
    np.testing.assert_allclose(split, by_person.loc[split.index], atol=1e-10)
    cls.to_csv(OUT/"classes.csv", index=False)
    pd.DataFrame(transitions, columns="view person pair truth before after count".split()).to_csv(
        OUT/"transitions.csv", index=False)
    print(combined.loc[("other", "B-K")].round(3).to_string())
    return summarize(effects)


if __name__ == "__main__":
    pd.concat([margins(), evaluate()]).to_csv(OUT/"summary.csv", index=False)
