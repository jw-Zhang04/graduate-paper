"""Group-disjoint repeated four-fold designs and train-only teacher heads."""
import argparse
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from threadpoolctl import threadpool_limits

from source_audit import P, RESULTS, development, cached_features

SCHEMES = "ABCDE"
SEEDS = tuple(range(12001, 12013))
OLD = (20261121, 20261122, 20261123)
GRID = (5, 10, 15, 20, 30)
T = P / "confidence_tiers"


def assign(d, seed, balanced=True):
    rng = np.random.default_rng(seed)
    out = {}
    mixed = d.groupby("group").label.nunique()
    mixed = mixed[mixed > 1].index
    load = np.zeros((4, 2), dtype=int)
    for g in rng.permutation(mixed):
        counts = np.bincount(d.label[d.group == g], minlength=2)
        cost = load @ counts
        k = int(rng.choice(np.flatnonzero(cost == cost.min())))
        out[g] = k
        load[k] += counts
    for label, label_rows in d[~d.group.isin(mixed)].groupby("label"):
        size = label_rows.groupby("group").size()
        ids = rng.permutation(size.index).tolist()
        if balanced:
            ids.sort(key=lambda g: -size[g])
        total = load[:, label]
        for j, group in enumerate(ids):
            k = int(rng.choice(np.flatnonzero(total == total.min()))) if balanced else j % 4
            out[group] = k
            total[k] += size[group]
    return d.group.map(out).to_numpy(int)


def partitions(d):
    df = d[["clip", "group", "label", "index"]].copy()
    df["A"] = d.fold
    for k, s in enumerate(SCHEMES[1:]):
        df[s] = assign(d, 1121208 + k, s != "E")
    assert df.groupby("group")[list(SCHEMES)].nunique().eq(1).all().all()
    return df


def split_indices(d, table, scheme, fold, inner=False):
    if scheme in ("K", "L"):
        assert not inner
        flag = table[f"{scheme}{fold}"].to_numpy()
        tr, va = np.flatnonzero(flag == 0), np.flatnonzero(flag == 1)
        group = d.orig_group if scheme == "L" else d.group
        assert set(group.iloc[tr]).isdisjoint(group.iloc[va])
        return tr, va
    tr = np.flatnonzero(table[scheme].to_numpy() != fold)
    va = np.flatnonzero(table[scheme].to_numpy() == fold)
    if inner:
        k = "ABCDEFGHIJ".index(scheme)
        flag = assign(d.iloc[tr], 2121208 + k * 4 + fold) == 0
        tr, va = tr[~flag], tr[flag]
        assert (table[scheme].iloc[np.r_[tr, va]] != fold).all()
    assert set(d.group.iloc[tr]).isdisjoint(d.group.iloc[va])
    for ix in (tr, va):
        assert d.label.iloc[ix].nunique() == 2
    return tr, va


def head(x, y, tr, score):
    model = LogisticRegression(C=1, max_iter=2000)
    model.fit(x[tr].reshape(-1, 512), np.repeat(y[tr], 2))
    assert model.n_iter_.max() < 2000
    return model.decision_function(x[score].reshape(-1, 512)).reshape(-1, 2)


def loo(d, x, tr):
    y = d.label.to_numpy()
    groups = d.group.to_numpy()[tr]
    out = np.full((len(tr), 2), np.nan)
    for group in np.unique(groups):
        test = groups == group
        out[test] = head(x, y, tr[~test], tr[test])
    assert np.isfinite(out).all()
    return out


def coded_targets(s, fold, part, margins):
    y = part.label.to_numpy()
    q = expit(margins / 2)
    low = np.zeros(len(y), dtype=bool)
    mean = np.zeros_like(q)
    for label in (0, 1):
        ix = np.flatnonzero(y == label)
        order = ix[np.argsort((2*label - 1) * q[ix].mean(1), kind="stable")]
        low[order[:len(order)//2]] = True
        for flag in (True, False):
            rows = ix[low[ix] == flag]
            mean[rows] = (q[rows].sum(0) - q[rows]) / (len(rows) - 1)
    mean_m = 2 * logit(mean)
    targets = dict(kd=margins, hard=np.repeat((2*y[:, None]-1)*200., 2, axis=1),
                   mean=mean_m, low=np.where(low[:, None], margins, mean_m),
                   high=np.where(low[:, None], mean_m, margins))
    idx = pd.Index(part["clip"])
    for mode in ("shuffle", "tier"):
        if s == "A":
            path = P / "grouped_v2/rlvs_full" / str(fold) / "donors.csv" if mode == "shuffle" else T / "mappings" / f"fold{fold}.csv"
            archived = pd.read_csv(path).set_index("clip").loc[idx]
            if mode == "tier":
                assert np.array_equal(archived.tier == 0, low)
                old = pd.read_csv(T/"mean_target"/f"targets_fold{fold}.csv").set_index("clip").loc[idx]
                np.testing.assert_allclose(mean, old[["raw_p_T2", "flip_p_T2"]], atol=1e-13, rtol=0)
        for seed in (11231, 11232, 11233):
            rng = np.random.default_rng(seed)
            donors = np.empty(len(y), dtype=int)
            tag = y if mode == "shuffle" else 2*y+(~low)
            for z in np.unique(tag):
                perm = rng.permutation(np.flatnonzero(tag == z))
                donors[perm] = np.roll(perm, 1)
            if s == "A":
                assert np.array_equal(donors, idx.get_indexer(archived[str(seed)]))
            ids = np.arange(len(y))
            assert np.array_equal(np.sort(donors), ids) and (donors != ids).all()
            assert np.array_equal(y[donors], y)
            if mode == "tier":
                assert np.array_equal(low[donors], low)
            targets[mode+str(seed)] = margins[donors]
    return targets


def summary(y, m):
    prob = expit((2*y[:, None]-1)*m/2)
    return dict(f1=f1_score(y, m[:, 0] > 0, average="macro"),
                auc=roc_auc_score(y, m[:, 0]), correct_views=np.mean((m > 0) == y[:, None]),
                min_q=prob.min(), median_q=np.median(prob), mean_q=prob.mean(),
                views_below_90=(prob < .9).mean())


def create(include_loo):
    d = development()
    x = cached_features(d)
    y = d.label.to_numpy()
    splits = partitions(d)
    RESULTS.mkdir(exist_ok=True)
    splits.to_csv(RESULTS/"partitions.csv", index=False)
    old = pd.read_csv(P/"pretrained_teacher/teacher_logits.csv.gz")
    rows, scores, training = [], [], []
    for s in SCHEMES:
        for fold in range(4):
            for inner in (False, True):
                tr, va = split_indices(d, splits, s, fold, inner)
                ids = np.r_[tr, va]
                # Match the archived OpenBLAS reductions for every outer teacher.
                with threadpool_limits(limits=20 if not inner else 1, user_api="blas"):
                    logits = head(x, y, tr, ids)
                a, b = logits[:len(tr)], logits[len(tr):]
                diff = None
                if s == "A" and not inner:
                    ref = old[old.fold == fold].set_index("clip").loc[d["clip"].iloc[ids]]
                    assert np.array_equal(ref[["group", "label", "clip_fold"]], d.iloc[ids][["group", "label", "fold"]])
                    z = ref[["raw", "flip"]].to_numpy()
                    diff = np.max(abs(z - logits))
                    print("teacher reproduction", fold, diff, flush=True)
                    assert np.array_equal(z.astype("f4"), logits.astype("f4"))
                    a, b = z[:len(tr)], z[len(tr):]
                    coded_targets(s, fold, d.iloc[tr], a)
                key = dict(scheme=s, fold=fold, inner=inner)
                rows.append(dict(**key, train_n=len(tr), val_n=len(va), train_groups=d.group.iloc[tr].nunique(),
                                 val_groups=d.group.iloc[va].nunique(), train_pos=y[tr].sum(), val_pos=y[va].sum(),
                                 tail=len(tr) % 32 or 32, max_abs_margin_diff=diff))
                for subset, ix, z in (("train", tr, a), ("val", va, b)):
                    scores.append(dict(**key, subset=subset, **summary(y[ix], z)))
                out = pd.DataFrame(dict(**key, row=tr, raw=a[:, 0], flip=a[:, 1]))
                if include_loo and not inner:
                    c = loo(d, x, tr)
                    scores.append(dict(**key, subset="loo", **summary(y[tr], c)))
                    out["loo_raw"], out["loo_flip"] = c.T
                training.append(out)
        print("finished", s, flush=True)
    pd.DataFrame(rows).to_csv(RESULTS/"folds.csv", index=False)
    pd.DataFrame(scores).to_csv(RESULTS/"teachers.csv", index=False)
    pd.concat(training).to_csv(RESULTS/"hints.csv.gz", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--loo", action=argparse.BooleanOptionalAction, default=True)
    with threadpool_limits(limits=1):
        create(parser.parse_args().loo)
