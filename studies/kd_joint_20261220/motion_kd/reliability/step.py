"""Diagnostic only. Difference of two full-batch linear head steps at the same frozen CE features."""
import numpy as np
import pandas as pd
import torch

from evaluate import votes, paired_windows
from fit import FIRST, OUT, ce, pools, targets
from runner_up import runner
from model import load, predict

PAIRS = ("E-H", "E-R", "E-W", "K-R", "E-K")


def main():
    torch.set_num_threads(1)
    d, raw = pools.build("MOT", verify=True)
    last = d.groupby(["person", "y", "trial"]).score.transform("any")
    _, count, rival = votes(d)
    steps = pd.read_csv(FIRST/"stops.csv", index_col="fold").CE
    rows = []
    with np.load(FIRST/"targets.npz") as archive:
        for h, g in d.groupby("fold"):
            train = d[d.fold != h]
            w = ce.weights(train.person.to_numpy(), train.y.to_numpy(), 6)
            w /= w.sum()
            v, _ = targets(train, archive[f"E{h}"], h)
            v.update(E=archive[f"E{h}"], H=archive[f"H{h}"])
            v["K"], _ = runner(train, v["E"], h)
            # Cross-entropy accepts probabilities in float32. Include the tiny sum residual.
            for seed in ce.SEEDS:
                net, info = load(FIRST/"CE"/f"{steps[h]}_fold{h}_{seed}.pt")
                assert set(info["people"]) == set(train.person)
                W = np.c_[net.head.weight.detach().numpy(), net.head.bias.detach().numpy()].T
                net.head = torch.nn.Identity()
                x = np.concatenate([predict(net, batch).numpy() for batch in np.array_split(raw, 24)])
                x = np.c_[x, np.ones(len(d))]
                X = x[train.index]
                prob = torch.softmax(torch.from_numpy(X@W)/2, 1).numpy()
                directions = []
                for k in PAIRS:
                    a, b = k.split("-")
                    delta = v[a].astype(float)-v[b]
                    residual = delta-prob*delta.sum(1, keepdims=True)
                    direction = X.T @ (w[:, None]*residual)
                    if seed == ce.SEEDS[0]:
                        theta = torch.tensor(W, dtype=torch.float64, requires_grad=True)
                        lp = torch.log_softmax(torch.as_tensor(X)@theta/2, 1)
                        diff = -2*(torch.as_tensor(w[:, None]*delta)*lp).sum()
                        grad, = torch.autograd.grad(diff, theta)
                        np.testing.assert_allclose(direction, -grad.numpy(), atol=1e-12)
                    directions.append(direction)
                z = x[g.index] @ np.stack(directions)
                for view, keep in (("index", d.score), ("other", ~last)):
                    for person, part in g[keep.loc[g.index]].groupby("person"):
                        pos = g.index.get_indexer(part.index)
                        n, diffs = paired_windows(part, z[:, pos], count, rival)
                        if n:
                            rows.extend((view, h, seed, person, k, n, m)
                                        for k, m in zip(PAIRS, diffs[:, 1]))
    table = pd.DataFrame(rows, columns="view fold seed person pair n_paired head_step".split())
    scores = pd.read_csv(OUT/"scores.csv.gz").query("n_paired>0")
    keys = ["view", "fold", "seed", "person", "n_paired"]
    values = scores.pivot(index=keys, columns="arm", values="rival_margin")
    for k in PAIRS:
        a, b = k.split("-")
        values[k] = values[a]-values[b]
    long = values[list(PAIRS)].reset_index().melt(id_vars=keys, var_name="pair", value_name="trained")
    result = table.merge(long, on=keys+["pair"], validate="one_to_one")
    assert len(result) == len(table) == len(long)
    result.to_csv(OUT/"step.csv", index=False)
    avg = result.groupby(["view", "pair", "person"])[["head_step", "trained"]].mean()
    avg["same_sign"] = avg.head_step*avg.trained > 0
    print(avg.groupby(["view", "pair"]).agg(
        people=("head_step", "size"), mean=("head_step", "mean"), actual=("trained", "mean"),
        head_up=("head_step", lambda x: (x>0).sum()), trained_up=("trained", lambda x: (x>0).sum()),
        same_sign=("same_sign", "sum")).to_string())


if __name__ == "__main__":
    main()
