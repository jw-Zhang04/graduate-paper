"""Local training signal by source, with a fixed encoder and a common starting head."""
import numpy as np
import pandas as pd
import torch
from replay import OUT, REL, FIRST, votes, recording_pairs, ce, pools, UP, WALK, load, predict
from train_cross import targets, MOT


def main():
    torch.set_num_threads(1)
    d, raw = pools.build("MOT", verify=True)
    _, count, rival = votes(d)
    groups = list(recording_pairs(d, count, rival))
    steps = pd.read_csv(FIRST/"stops.csv", index_col="fold").CE
    rows = []
    with np.load(FIRST/"targets.npz") as source:
        for h, test in d.groupby("fold"):
            train = d[d.fold != h]
            y = train.y.to_numpy()
            w = ce.weights(train.person.to_numpy(), y, 6)
            w /= w.sum()
            v, _ = targets(train, source[f"E{h}"], h)
            diff = v["B"].astype(float)-v["K"]
            assert not np.any(diff[np.isin(y, [WALK, UP])])
            matched = [g for g in groups if g[1] in set(test.person)]
            for seed in ce.SEEDS:
                for root, arm in ((FIRST, "CE"), (REL, "K"), (OUT, "B")):
                    net, meta = load(root/arm/f"{steps[h]}_fold{h}_{seed}.pt")
                    assert set(meta["people"]) == set(train.person)
                    theta = np.c_[net.head.weight.detach().numpy(), net.head.bias.detach().numpy()].T
                    net.head = torch.nn.Identity()
                    features = np.concatenate([predict(net, chunk).numpy() for chunk in np.array_split(raw, 24)])
                    features = np.c_[features, np.ones(len(d))]
                    x = features[train.index]
                    prob = torch.softmax(torch.as_tensor(x @ theta / 2), 1).numpy()
                    # Preserve the float32 target row-sum residual in the gradient.
                    grad = w[:, None]*(diff-prob*diff.sum(1, keepdims=True))
                    for label in (0, 3, 4, 5):
                        sub = y == label
                        step = x[sub].T @ grad[sub][:, [UP, WALK]]
                        for view, person, trial, bad, good in matched:
                            high, ref = features[bad].mean(0) @ step, features[good].mean(0) @ step
                            rel = high-ref
                            rows.append((view, h, seed, person, trial, len(bad), arm, MOT[label][0], rel[0],
                                         -rel[1], rel[0]-rel[1], high[0]-high[1], ref[0]-ref[1]))
            print("verified", h, flush=True)
    keys = ["view","fold","seed","person"]
    fields = ["up_term","neg_walk_term","relative","conflict","anchor"]
    table = pd.DataFrame(rows, columns=keys+["trial","n_bad","encoder","source"]+fields)
    dims = keys+["encoder","source"]
    s = table[fields].mul(table.n_bad, axis=0).groupby([table[c] for c in dims]).sum()
    s = s.div(table.groupby(dims).n_bad.sum(), axis=0)
    prior = pd.read_csv(FIRST.parents[1]/"review_blind/sources_by_pair.csv")
    prior = prior[(prior.y==WALK) & (prior.rival==UP)].set_index(keys).sort_index()
    actual = s.xs("CE", level="encoder").groupby(keys).relative.sum()
    assert actual.index.equals(prior.index)
    np.testing.assert_allclose(actual, prior.remaining_four, atol=1e-9, rtol=0)
    s.to_csv(OUT/"sources.csv")
    other = s.loc["other"].groupby(["encoder", "source", "person"]).mean()
    summary = other.groupby(["encoder", "source"]).mean()
    summary["positive"] = (other.relative>0).groupby(["encoder","source"]).sum()
    print(summary.round(7).to_string())


if __name__ == "__main__":
    main()
