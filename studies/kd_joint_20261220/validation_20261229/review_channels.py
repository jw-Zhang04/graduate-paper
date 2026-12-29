"""Post-hoc paired SFixed6 - Prior6 diagnostics. Run after stage5_score fixed and neural."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import log_softmax

from stage5_report import boot_weights, macro

HERE = Path(__file__).resolve().parent
KEY = ["ds", "width", "budget", "person", "seed"]


def measure(row):
    with np.load(HERE / row.file, allow_pickle=False) as z:
        p, s = z["Prior6"].astype(float), z["SFixed6"].astype(float)
        y, who = z["y"].astype(int), z["person"]
        ce_correct = z["CE"].argmax(1) == y
    pi, si = p.argmax(1), s.argmax(1)
    pc, sc = pi == y, si == y
    delta = (log_softmax(p, axis=1) - log_softmax(s, axis=1))[np.arange(len(y)), y]
    k = row.native_K
    for person in np.unique(who):
        idx = who == person

        def f1(pred):
            cm = np.bincount(k * y[idx] + pred[idx], minlength=k*k)
            return macro(cm.reshape(k, k))

        # Whole-person denominator keeps the two NLL contributions additive.
        yield dict(ds=row.ds, width=row.width, budget=int(row.budget), person=person, seed=row.seed,
                   F1=f1(si) - f1(pi), NLL=delta[idx].mean(),
                   corrected=100 * (sc & ~pc)[idx].mean(), broken=100 * (pc & ~sc)[idx].mean(),
                   ce_right=(delta * ce_correct)[idx].mean(), ce_wrong=(delta * ~ce_correct)[idx].mean())


def paired(stage, manifest):
    files = manifest[manifest.stage == stage]
    data = pd.DataFrame(r for row in files.itertuples() for r in measure(row))
    data = data.set_index(KEY, verify_integrity=True).sort_index()
    assert len(data) == (112 if stage == "fixed" else 42) * 6 * 4
    data["acc"] = data.corrected - data.broken
    np.testing.assert_allclose(data.NLL, data.ce_right + data.ce_wrong, atol=1e-12)
    scores = pd.read_csv(HERE / "runs" / "analysis" / stage / "scores_person_seed.csv.gz")
    for metric in ("F1", "NLL", "acc"):
        ref = scores.pivot(index=KEY, columns="arm", values=metric)
        pd.testing.assert_index_equal(ref.index, data.index, exact=False)
        np.testing.assert_allclose(data[metric], ref.SFixed6 - ref.Prior6, atol=1e-8, rtol=0)
    return data.groupby(level=KEY[:-1]).mean()


def summarize(panel, data):
    names = {ds: g.index.get_level_values("person").unique().sort_values()
             for ds, g in data.groupby(level="ds")}
    weights = boot_weights(names, 12000)
    for (width, steps), block in data.groupby(level=["width", "budget"]):
        groups = {ds: g.droplevel(["ds", "width", "budget"]).loc[names[ds]]
                  for ds, g in block.groupby(level="ds")}
        samples = {ds: weights[ds] @ g.to_numpy() for ds, g in groups.items()}
        means = {ds: g.mean() for ds, g in groups.items()}
        means["All"] = pd.DataFrame(means).mean(axis=1)
        samples["All"] = np.mean(list(samples.values()), axis=0)
        for ds, avg in means.items():
            row = dict(panel=panel, ds=ds, width=width, budget=steps, **avg.to_dict())
            for metric in ("F1", "NLL", "ce_wrong"):
                draws = samples[ds][:, data.columns.get_loc(metric)]
                row[metric+"_lo"], row[metric+"_hi"] = np.quantile(draws, [.025, .975])
            yield row


if __name__ == "__main__":
    manifest = pd.read_csv(HERE / "stage5_expected_matrix.csv")
    tree = paired("fixed", manifest)
    cnn = paired("neural", manifest)
    matched = tree.loc[cnn.index]
    panels = {"Tree4": tree, "Tree2": matched, "CNN2": cnn, "CNN2-Tree2": cnn - matched}
    table = pd.DataFrame(row for name, df in panels.items() for row in summarize(name, df))
    table.to_csv(HERE / "review_channels.csv", index=False, float_format="%.9g")
