"""Check saved weights, original 30-epoch replay and person-level scores."""
import sys

import numpy as np
import pandas as pd
import torch

from baseline import ROOT, OUT, LIMIT, SEEDS, data, train
from model import load, predict

SOURCES = {"USC": "phase1/results/USC", "MOT": "phase1/results/MOT",
           "UTD": "phase9/results/UTD/CNN", "PAMAP2": "external/pamap2/results",
           "REALDISP": "phase3/results/tree"}


def score(ds):
    dest = OUT / ds
    d, raw = data(ds)
    fit = pd.read_csv(dest/"fit.csv").set_index(["h","seed","arm","epoch"])
    picks = pd.read_csv(dest/"selection.csv").set_index("h")
    separate = d["eval"].any()
    with np.load(ROOT/SOURCES[ds]/"predictions.npz") as old:
        a = old["arms" if separate else "methods"].tolist().index("CE")
        e = old["endpoints"].tolist().index("30")
        ref = old["logits"][..., a, e, :, :]
        seeds = old["seeds"].tolist()
    rows, training = [], []
    errors = []
    with np.load(dest/"logits.npz") as archive:
        for h, pick in picks.iterrows():
            tr = ~d["eval"] if h == -1 else ~d["eval"] & (d.fold != h)
            mask = d["eval"] if separate else d.fold == h
            people = sorted(d.loc[tr, "person"].unique())
            test = d[mask].reset_index(drop=True)
            for i, s in enumerate(seeds if h != -1 else SEEDS[:1]):
                net, info = load(dest/("full.pt" if h == -1 else f"fold{h}_{s}.pt"))
                assert (info["ds"], info["arm"], info["epoch"], info["seed"]) == (ds, pick.arm, pick.epoch, s)
                assert info["people"] == people and info["held"] == ([] if h == -1 else [h])
                if h == -1:
                    assert torch.isfinite(predict(net, raw[tr, :, :3])).all()
                    params = sum(p.numel() for p in net.parameters())
                    continue
                assert set(test[test.fold == h].person).isdisjoint(people)
                for run, arm, ep in [("old30", "plain", 30), ("tuned", "plain", pick.plain_epoch),
                                     ("chosen", pick.arm, pick.epoch)]:
                    z = archive[f"{h}_{s}_{arm}_{ep}"]
                    if run == "old30":
                        target = ref[h,i] if separate else ref[i, mask]
                        np.testing.assert_array_equal(z, target)
                    if run == "chosen":
                        out = predict(net, raw[mask, :, :3]).numpy()
                        errors.append(np.abs(out-z).max())
                        np.testing.assert_allclose(out, z, atol=1e-4, rtol=1e-5)
                        np.testing.assert_array_equal(out.argmax(1), z.argmax(1))
                    training.append((run, h, s, *fit.loc[(h,s,arm,ep)].tolist()))
                    for p, g in test.groupby("person"):
                        role = "new" if g.fold.iat[0] == h else "seen"
                        y, zz = g.y.to_numpy(), z[g.index]
                        f1, nll = train.by_person(zz, y, g.person.to_numpy())
                        rows.append((run, role, h, s, p, f1, nll, 100*(zz.argmax(1)==y).mean()))
    scores = pd.DataFrame(rows, columns="run role h seed person f1 nll acc".split())
    unseen = scores[scores.role=="new"]
    assert unseen.groupby(["run","person"]).size().eq(len(seeds)).all()
    assert len(unseen) == 3*len(seeds)*d.person.nunique()
    scores.to_csv(dest/"scores.csv.gz", index=False)
    by = scores.groupby(["run","role","person"])[["f1","nll","acc"]].mean()
    by.to_csv(dest/"people.csv")
    people = by.xs("new", level="role").f1.unstack("run")
    runs = unseen.groupby(["run","seed"]).f1.mean().unstack("run")
    report = pd.DataFrame(training, columns="run h seed train_f1 train_nll".split())
    summary = report.groupby("run")[["train_f1","train_nll"]].mean()
    if separate:
        summary["seen"] = by.xs("seen", level="role").groupby("run").f1.mean()
    summary = summary.join(by.xs("new", level="role").groupby("run").mean())
    summary["people_up"] = people.gt(people.old30, axis=0).sum()
    summary["seeds_up"] = runs.gt(runs.old30, axis=0).sum()
    summary = summary.loc[["old30","tuned","chosen"]]
    summary.to_csv(dest/"summary.csv")
    print(ds, "full params", params, "checked", len(errors), "max logit diff", max(errors))
    print(summary.round(4).to_string(), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    for name in sys.argv[1:] or LIMIT:
        score(name)
