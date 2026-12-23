"""Recompute person-level effects with LS10 as the reference for all error changes."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
P = HERE.parent
sys.path.insert(0, str(P.parent))
from projection.analyze import ref, TREE, DEEP, SEEDS, read_logits, contrasts

PAIRS = ["Select-" + a for a in ("LS10", "P2", "Dose", "Shuffle", "Free", "CE")] + [
    "Free-LS10",
    "Shuffle-LS10",
    "Dose-LS10",
]


def scores(panel):
    ds = {"strong": "MOT", "deep": "WISDM"}.get(panel, panel)
    if ds == "AICOS":
        df = pd.read_csv(P.parents[1] / "independent_20261222/results/evaluation.csv")
        z = read_logits(P.parent / "correction/AICOS.npz", ["CE"], df)
    else:
        df = ref.windows(ds)
        z = {"CE": ref.predictions(df, panel)["CE"]}
    z.update(read_logits(P / (ds + ".npz"), ["LS10"], df))
    z.update(read_logits(P / (panel + ".npz"), ["P2"], df))
    z.update(read_logits(HERE / (ds + ".npz"), ["Free"], df))
    z.update(read_logits(HERE / (panel + ".npz"), ["Select", "Dose", "Shuffle"], df))
    return measure(panel, df, z)


def measure(panel, df, z):
    y = df.y.to_numpy()
    k = df.y.nunique()
    base = z["LS10"].argmax(2) == y
    prior = z["P2"].argmax(2) == y
    start = z["LS10"]
    normalizer = np.logaddexp.reduce(start, axis=2)
    p0 = np.exp(start - normalizer[:, :, None])
    raw = start[:, np.arange(len(df)), y]
    rows = []
    for arm, a in z.items():
        assert np.isfinite(a).all()
        pred = a.argmax(2)
        logsum = np.logaddexp.reduce(a, axis=2)
        true = a[:, np.arange(len(df)), y]
        nll = logsum - true
        # Exact held-out loss split along the change in trained logits from LS10.
        expected = (p0 * (a - start)).sum(2)
        gain = true - raw - expected
        kl = logsum - normalizer - expected
        assert kl.min() > -1e-10
        np.testing.assert_allclose(nll - (normalizer - raw), kl - gain, rtol=0, atol=1e-10)
        for u, ix in df.groupby("person").indices.items():
            assert df.fold.iloc[ix].nunique() == 1 and len(np.unique(y[ix])) == k
            h = df.fold.iloc[ix[0]]
            for i, seed in enumerate(SEEDS):
                cm = np.bincount(k * y[ix] + pred[i, ix], minlength=k * k).reshape(k, k)
                right = pred[i, ix] == y[ix]
                fixed = (~base[i, ix] & right).mean() * 100
                harmed = (base[i, ix] & ~right).mean() * 100
                kept = (~base[i, ix] & prior[i, ix] & right).mean() * 100
                remaining = (base[i, ix] & ~prior[i, ix] & ~right).mean() * 100
                assert abs(100 * (right.mean() - base[i, ix].mean()) - fixed + harmed) < 1e-8
                rows.append(
                    dict(
                        panel=panel,
                        h=h,
                        person=u,
                        seed=seed,
                        arm=arm,
                        F1=200 * np.mean(cm.diagonal() / (cm.sum(0) + cm.sum(1))),
                        accuracy=100 * right.mean(),
                        NLL=nll[i, ix].mean(),
                        gain=gain[i, ix].mean(),
                        kl=kl[i, ix].mean(),
                        fixed=fixed,
                        harmed=harmed,
                        kept=kept,
                        remaining=remaining,
                    )
                )
    people = pd.DataFrame(rows)
    # Did P2 already change correctness relative to LS10 on this evaluation window?
    people["prior_net"] = people.kept - people.remaining
    people["other_net"] = people.fixed - people.harmed - people.prior_net
    return people


def main():
    log = pd.read_csv(HERE / "training.csv")
    keys = ["panel", "h", "seed"]
    expect = pd.MultiIndex.from_product([TREE + DEEP, range(4), SEEDS], names=keys)
    log = log.set_index(keys).loc[expect]
    assert len(log) == 144 and log.replayed.all() and log.groupby("panel").eager.sum().eq(1).all()
    assert log.mean_error.max() < 1e-7
    people = pd.concat([scores(p) for p in TREE + DEEP])
    index = keys + ["person", "arm"]
    old = pd.read_csv(P / "people.csv.gz").query("arm in ('LS10','P2','CE')").set_index(index)
    cols = ["F1", "accuracy", "NLL"]
    np.testing.assert_allclose(people.set_index(index).loc[old.index, cols], old[cols], atol=1e-7, rtol=0)
    for name, field in [("Select", "held_end"), ("LS10", "ls_held_end")]:
        check = people[people.arm == name].groupby(keys).accuracy.mean()
        np.testing.assert_allclose(log[field], check.loc[log.index], atol=1e-8, rtol=0)
    levels = people.groupby(["panel", "arm"])[
        cols + ["gain", "kl", "fixed", "harmed", "kept", "remaining", "prior_net", "other_net"]
    ].mean()
    for group, panels in [("tree4", TREE), ("deep2", DEEP)]:
        average = levels.loc[list(panels)].groupby(level="arm").mean()
        levels = pd.concat([levels, pd.concat({group: average}, names=["panel"])])
    # Relative to all P2 corrections or harms in that panel, after person and dataset averaging.
    base = levels.xs("P2", level="arm")
    levels["kept_pct"] = 100 * levels.kept / base.fixed
    levels["remaining_pct"] = 100 * levels.remaining / base.harmed
    np.testing.assert_allclose(levels.xs("P2", level="arm")[["kept_pct", "remaining_pct"]], 100.0)
    events = ["Select-LS10", "Select-Dose", "Select-Shuffle", "Select-Free"]
    effect = pd.concat(
        [contrasts(people, "F1", PAIRS)]
        + [
            contrasts(people, metric, ["Select-LS10", "Select-P2"])
            for metric in ["fixed", "harmed", "accuracy"]
        ]
        + [contrasts(people, metric, events) for metric in ("prior_net", "other_net")]
    )
    people.to_csv(HERE / "people.csv.gz", float_format="%.12g", index=False)
    levels.to_csv(HERE / "levels.csv")
    effect.to_csv(HERE / "effects.csv", index=False)
    print(levels.F1.unstack().round(4).to_string())
    print(effect.query("panel in ['tree4','deep2']").round(4).to_string(index=False))


if __name__ == "__main__":
    main()
