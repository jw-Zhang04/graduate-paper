"""Recover held-out logits and split an observed margin change into head and feature terms."""
import numpy as np
import pandas as pd
import torch

import sys
from train_cross import FIRST, REL, OUT, UP, WALK, ce, pools
sys.path.insert(0, str(REL.parent))
from evaluate import votes
from model import load, predict

ARMS = "KABE"
PAIRS = ("B-K", "E-A", "A-K", "E-B", "E-K")


def recording_pairs(d, count, rival):
    original = d.groupby(["person", "y", "trial"]).score.transform("any")
    for view, use in (("index", d.score), ("other", ~original)):
        for (person, trial), g in d[use & (d.y == WALK)].groupby(["person", "trial"]):
            ix = g.index.to_numpy()
            good = ix[count[ix] == 0]
            bad = ix[(count[ix] >= 2) & (rival[ix] == UP)]
            if len(bad) and len(good):
                yield view, person, trial, bad, good


def main():
    torch.set_num_threads(1)
    d, raw = pools.build("MOT", verify=True)
    _, count, rival = votes(d)
    groups = list(recording_pairs(d, count, rival))
    steps = pd.read_csv(FIRST/"stops.csv", index_col="fold").CE
    z = {a: np.full((6, len(d), 6), np.nan, dtype=np.float32) for a in ARMS}
    rows, parts = [], []
    for h, test in d.groupby("fold"):
        people = set(d[d.fold != h].person)
        ix = test.index
        matched = [g for g in groups if g[1] in set(test.person)]
        for s, seed in enumerate(ce.SEEDS):
            f, w, b, margin = {}, {}, {}, {}
            for a in ARMS:
                root = {"E": FIRST, "K": REL}.get(a, OUT)
                net, meta = load(root/a/f"{steps[h]}_fold{h}_{seed}.pt")
                assert (meta["step"], meta["seed"], meta["held"]) == (steps[h], seed, [h])
                assert set(meta["people"]) == people and meta["n"] == len(d)-len(ix)
                head = net.head
                net.head = torch.nn.Identity()
                x = predict(net, raw[ix])
                with torch.inference_mode():
                    pred = head(x).numpy()
                z[a][s, ix] = pred
                f[a] = x.numpy().astype(float)
                w[a] = head.weight.detach().numpy().astype(float)[UP]-head.weight.detach().numpy()[WALK]
                b[a] = float((head.bias[UP]-head.bias[WALK]).detach())
                margin[a] = pred[:, UP].astype(float)-pred[:, WALK]
                np.testing.assert_allclose(f[a] @ w[a]+b[a], margin[a], atol=1e-5)
            for view, person, trial, bad, good in matched:
                i, j = ix.get_indexer(bad), ix.get_indexer(good)
                delta = {a: f[a][i].mean(0)-f[a][j].mean(0) for a in ARMS}
                keys = (view, h, person, seed, trial, len(i), len(j))
                for a in ARMS:
                    high, ref = margin[a][i].mean(), margin[a][j].mean()
                    rows.append((*keys, a, high, ref, high-ref, (high-ref)/np.linalg.norm(w[a])))
                for pair in PAIRS:
                    a, c = pair.split("-")
                    change = delta[a]-delta[c]
                    feat = change @ ((w[a]+w[c])/2)
                    head = ((delta[a]+delta[c])/2) @ (w[a]-w[c])
                    np.testing.assert_allclose(feat+head, delta[a]@w[a]-delta[c]@w[c], atol=1e-12)
                    parts.append((*keys, pair, feat, head, change@w[c], change@w[a]))
        print("verified", h, flush=True)
    with np.load(REL/"decisions.npz") as old:
        np.testing.assert_array_equal(old["seeds"], ce.SEEDS)
        for a in ARMS:
            assert np.isfinite(z[a]).all()
            if a in ("K", "E"):
                np.testing.assert_array_equal(z[a].argmax(-1), old["pred"][:, list(old["arms"]).index(a)])
    base = "view fold person seed trial n_bad n_ref "
    table = pd.DataFrame(rows, columns=(base+"arm conflict anchor relative distance").split())
    detail = pd.DataFrame(parts, columns=(base+"pair feature head feature_old_head feature_new_head").split())
    unit = ["view", "fold", "person", "seed"]
    v = table.assign(total=table.n_bad*table.relative).groupby(unit+["arm"])[["total", "n_bad"]].sum()
    avg = (v.total/v.n_bad).unstack()
    prior = pd.read_csv(FIRST.parents[1]/"review_blind/sources_by_pair.csv")
    prior = prior[(prior.y==WALK) & (prior.rival==UP)].set_index(unit).sort_index()
    assert avg.index.equals(prior.index)
    np.testing.assert_allclose(avg.E-avg.K, prior.replayed, atol=1e-6)
    table.to_csv(OUT/"margins.csv", index=False)
    detail.to_csv(OUT/"components.csv", index=False)
    np.savez_compressed(OUT/"logits.npz", **z, seeds=ce.SEEDS)
    person = avg.groupby(["view", "person"]).mean()
    for pair in PAIRS:
        a, c = pair.split("-")
        change = person.loc["other", a]-person.loc["other", c]
        print(pair, change.mean(), (change > 0).sum(), "/", len(change))


if __name__ == "__main__":
    main()
