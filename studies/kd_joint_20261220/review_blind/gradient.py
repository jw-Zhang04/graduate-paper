"""Recompute the archived fixed-head E-K change by the true activity of each training source."""
import sys
import numpy as np
import pandas as pd
import torch

from recount import HERE, MOT, REL
sys.path.insert(0, str(MOT/"reliability"))
from evaluate import votes
from fit import ce, pools
from model import load, predict
from runner_up import runner


def decompose():
    torch.set_num_threads(1)
    d, raw = pools.build("MOT", verify=True)
    _, count, rival = votes(d)
    steps = pd.read_csv(MOT/"results/stops.csv", index_col="fold").CE
    last = d.groupby(["person", "y", "trial"]).score.transform("any")
    rows, by_pair = [], []
    with np.load(MOT/"results/targets.npz") as store:
        for h, test in d.groupby("fold"):
            train = d[d.fold != h]
            y = train.y.to_numpy()
            weights = ce.weights(train.person.to_numpy(), y, 6)
            weights /= weights.sum()
            original = store[f"E{h}"]
            reduced, _ = runner(train, original, h)
            delta = original.astype(float)-reduced
            for seed in ce.SEEDS:
                net, info = load(MOT/"results/CE"/f"{steps[h]}_fold{h}_{seed}.pt")
                assert set(info["people"]) == set(train.person)
                theta = np.c_[net.head.weight.detach().numpy(), net.head.bias.detach().numpy()].T
                net.head = torch.nn.Identity()
                feat = np.concatenate([predict(net, x).numpy() for x in np.array_split(raw, 24)])
                feat = np.c_[feat, np.ones(len(d))]
                x = feat[train.index]
                prob = torch.softmax(torch.as_tensor(x @ theta / 2), 1).numpy()
                diff = weights[:, None]*(delta-prob*delta.sum(1, keepdims=True))
                by_label = np.stack([x[y == j].T @ diff[y == j] for j in range(6)])
                np.testing.assert_allclose(by_label.sum(0), x.T @ diff, atol=1e-12)
                z = {}
                for arm, root in (("E", MOT/"results"), ("K", REL)):
                    model, meta = load(root/arm/f"{steps[h]}_fold{h}_{seed}.pt")
                    assert (meta["seed"], meta["held"], set(meta["people"])) == (seed, [h], set(train.person))
                    z[arm] = predict(model, raw[test.index]).numpy().astype(float)
                trained = z["E"]-z["K"]
                for view, mask in (("index", d.score), ("other", ~last)):
                    sample = test[mask.loc[test.index]]
                    for person, group in sample.groupby("person"):
                        contributions = []
                        for (true, _), g in group.groupby(["y", "trial"]):
                            good = g.index[count[g.index] == 0]
                            bad = g.index[count[g.index] >= 2]
                            if len(good) == 0 or len(bad) == 0:
                                continue
                            shift = (feat[bad]-feat[good].mean(0)) @ by_label
                            full = trained[test.index.get_indexer(bad)]-trained[test.index.get_indexer(good)].mean(0)
                            c = rival[bad]
                            margins = shift[:, np.arange(len(bad)), c]-shift[:, :, true]
                            for i, alt in enumerate(c):
                                v = margins[:, i]
                                change = (v[true], v[alt], v.sum()-v[true]-v[alt], full[i, alt]-full[i, true])
                                contributions.append(change)
                                by_pair.append((view, h, seed, person, true, alt, *change))
                        if contributions:
                            rows.append((view, h, seed, person, len(contributions), *np.mean(contributions, axis=0)))
    keys = ["view", "fold", "seed", "person", "n_paired"]
    fields = ["same_y", "same_rival", "remaining_four", "replayed"]
    df = pd.DataFrame(rows, columns=keys+fields)
    saved = pd.read_csv(REL/"step.csv").query("pair=='E-K'")
    df = df.merge(saved, on=keys, validate="one_to_one")
    assert len(df) == len(saved) == 258
    np.testing.assert_allclose(df.same_y+df.same_rival+df.remaining_four, df.head_step, atol=1e-9, rtol=0)
    np.testing.assert_allclose(df.pop("replayed"), df.trained, atol=1e-6, rtol=0)
    pairs = keys[:-1]+["y", "rival"]
    details = pd.DataFrame(by_pair, columns=pairs+fields).groupby(pairs)
    details[fields].mean().assign(n_paired=details.size()).to_csv(HERE/"sources_by_pair.csv")
    df.to_csv(HERE/"sources.csv", index=False)
    print(df.groupby("view")[["same_y", "same_rival", "remaining_four", "head_step"]].mean())


def prediction():
    s = pd.read_csv(REL/"step.csv")
    avg = s.groupby(["pair", "person", "view"])[["head_step", "trained"]].mean().unstack().dropna()
    rows = []
    for key, data in avg.groupby(level="pair"):
        for src in ("index", "other"):
            for dst in ("index", "other"):
                x, y = data["head_step", src], data["trained", dst]
                rows.append((key, src, dst, len(y), (x*y > 0).sum(), (y > 0).sum(), x.corr(y, method="spearman")))
    result = pd.DataFrame(rows, columns="pair from_view to_view people same_sign always_positive spearman".split())
    result.to_csv(HERE/"across.csv", index=False)
    print(result.query("pair=='E-K'").round(3).to_string(index=False))


if __name__ == "__main__":
    prediction()
    decompose()
