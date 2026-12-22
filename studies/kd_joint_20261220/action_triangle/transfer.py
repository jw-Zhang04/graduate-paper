"""Run each fixed five-label student on both other cohorts, without adapting to them."""
from common import ROOT, DS, OUT, RESULT, np, pd, torch, classes, ce, inputs, FOLDS, SEEDS, directory
from learning import CURVES, LABELS, record, FIELDS, WIS, logits, Student
from decisions import describe, rank_probability
from time import perf_counter
from train_width import load


def model(ds, h, s, people):
    if ds == "WISDM":
        net, info = load(directory(ds, h, s) / "CE.pt")
    else:
        info = torch.load(CURVES / ds / f"fold{h}_{s}.pt", map_location="cpu", weights_only=True)
        net = Student("motion", 5)
        net.load_state_dict(info["state"])
        assert info["h"] == h
    assert info["seed"] == s and info["step"] == 600 and set(info["people"]) == people
    return net.eval()


def order_scores(z, y, u):
    # Same fitted function for both sides of every comparison, across as well as within people.
    def compare(i, j):
        score = z[:, j] - z[:, i]
        ids = np.unique(u)
        neg = [np.sort(score[(u == p) & (y == i)]) for p in ids]
        pos = [score[(u == p) & (y == j)] for p in ids]

        def prob(a, b):
            return 50 * (np.searchsorted(b, a, "left") + np.searchsorted(b, a, "right")).mean() / len(b)

        matrix = np.array([[prob(a, b) for b in neg] for a in pos])
        same = np.diag(matrix)
        assert len(same) > 1 and min(map(len, neg)) > 0 and min(map(len, pos)) > 0
        check = rank_probability(score, (u == ids[0]) & (y == j), (u == ids[0]) & (y == i))
        np.testing.assert_allclose(check, same[0], atol=1e-10)
        across = (matrix.sum(1) - same) / (len(same) - 1)
        return same, across

    ws = compare(0, 2)
    sr = compare(2, 1)
    return zip(np.unique(u), *ws, *sr)


def main():
    torch.set_num_threads(2)
    t0 = perf_counter()
    pools = {}
    for ds in DS:
        d, _, _, test, acc, _ = inputs(ds)
        x = ce.worker_args(test.assign(**{"eval": False}), acc, {})[0]
        pools[ds] = (d, test, torch.from_numpy(x))
    stats, rank, shift = [], [], []
    adjusted = {}
    for target, (_, _, x) in pools.items():
        # Subtract the mean and normalize again. The first scalar RMS cancels.
        v = x - x.mean(2, keepdim=True)
        scale = v.square().mean((1, 2), keepdim=True).sqrt()
        constant = x.amax(2).eq(x.amin(2)).all(1)
        v[constant] = 0
        adjusted[target] = v / scale.masked_fill(constant[:, None, None], 1.0)
        assert torch.isfinite(adjusted[target]).all()
        print("constant windows", target, int(constant.sum()), flush=True)
    for source in DS:
        train = pools[source][0]
        for h in FOLDS:
            people = set(train.loc[train.fold != h, "person"])
            for s in SEEDS:
                net = model(source, h, s, people)
                for target, (d, t, x) in pools.items():
                    idx = (t.fold.to_numpy() == h) if source == target else np.ones(len(t), bool)
                    y = classes(target)[t.y.to_numpy()[idx]]
                    u = t.person.to_numpy()[idx]
                    z = logits(net, x[idx])
                    tag = source, target, h, s
                    stats.extend([(*tag, *v) for v in record(z, WIS[y], u, WIS)])
                    if source == "KU":
                        centered = logits(net, adjusted[target][idx])
                        shift.extend([(*tag, *v) for v in record(centered, WIS[y], u, WIS)])
                    if source == target:
                        rank.extend([(*tag, *v) for v in order_scores(z[:, WIS], y, u)])
            print(source, h, round(perf_counter() - t0, 1), flush=True)
    ix = ["source", "target", "h", "seed"]
    pd.DataFrame(rank, columns=ix + ["person", "WS_same", "WS_other", "SR_same", "SR_other"]).to_csv(
        RESULT / "pair_order.csv.gz", index=False
    )
    raw = pd.DataFrame(stats, columns=ix + FIELDS)
    assert not raw.duplicated(ix + ["person", "action"]).any()
    raw.to_csv(RESULT / "transfer_people.csv.gz", index=False)
    changed = pd.DataFrame(shift, columns=ix + FIELDS)
    changed.to_csv(RESULT / "centered_people.csv.gz", index=False)
    summary(raw)
    paired(raw[raw.source == "KU"], changed)


def summary(t):
    ix = ["source", "target", "action"]
    metrics = ["recall", "precision", "F1", "NLL", *["to_" + a for a in LABELS]]
    p = t.groupby(ix + ["person", "seed"])[metrics].mean()
    base = pd.read_csv(RESULT / "actions.csv").query("arm=='five'").set_index(["ds", "action"])
    rows = []
    for (source, target, a), g in p.groupby(level=ix):
        d = g.droplevel(ix)
        ref = p.loc[(target, target, a)]
        if source == target:
            assert abs(d.recall.mean() - base.loc[(source, a), "mean"]) < 1e-9
        other = d[["to_" + b for b in LABELS if b != a]].mean()
        row = describe(d.recall - ref.recall, source=source, target=target, action=a)
        rows.append(
            dict(
                **row,
                recall=d.recall.mean(),
                F1=d.F1.mean(),
                precision=d.precision.mean(),
                mistake=other.idxmax()[3:],
                rate=other.max(),
            )
        )
    t = pd.DataFrame(rows)
    t.to_csv(RESULT / "transfer.csv", index=False)
    print(t.pivot(index=["source", "target"], columns="action", values="recall").round(2))
    print(
        pd.read_csv(RESULT / "pair_order.csv.gz")
        .groupby("source")[["WS_same", "WS_other", "SR_same", "SR_other"]]
        .mean()
        .round(3)
    )


def paired(before, after):
    key = ["target", "action", "person", "seed"]
    metrics = ["recall", "F1", "precision", *["to_" + a for a in LABELS]]
    x, y = [d.groupby(key)[metrics].mean() for d in (before, after)]
    assert x.index.equals(y.index)
    rows = []
    for (ds, a), t in y.groupby(level=["target", "action"]):
        u = t.droplevel(["target", "action"])
        v = x.loc[(ds, a)]
        other = u[["to_" + b for b in LABELS if b != a]].mean()
        for metric in ("recall", "F1", "precision"):
            c = describe(u[metric] - v[metric], target=ds, action=a, metric=metric)
            rows.append(
                dict(
                    **c,
                    original=v[metric].mean(),
                    centered=u[metric].mean(),
                    mistake=other.idxmax()[3:],
                    rate=other.max(),
                )
            )
    d = pd.DataFrame(rows)
    d.to_csv(RESULT / "centered.csv", index=False)
    print(
        d.query("metric=='F1'")[["target", "action", "original", "centered", "mean", "low", "high"]].round(
            2
        )
    )


if __name__ == "__main__":
    main()
