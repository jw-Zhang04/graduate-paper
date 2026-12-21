"""Independent accounting from archived decisions and targets. No retraining."""
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from evaluate import NAMES, votes
from fit import FIRST, OUT, ce, targets
from run import BASE
from runner_up import runner


def audit_targets(d):
    rows = []
    with np.load(FIRST/"targets.npz") as archive:
        for h in range(4):
            train = d[d.fold != h]
            y = train.y.to_numpy()
            w = ce.weights(train.person.to_numpy(), y, 6)
            w /= w.sum()
            raw = archive[f"E{h}"]
            v, _ = targets(train, raw, h)
            v["K"], _ = runner(train, raw, h)
            def top_other(t):
                val = t.copy()
                val[np.arange(len(y)), y] = 0.
                return val == val.max(1, keepdims=True)
            np.testing.assert_array_equal(top_other(raw), top_other(v["K"]))
            ok = raw.argmax(1) == y
            for name, z in v.items():
                changed = z.argmax(1) != y
                rows.append((h, name, w @ (np.abs(z-raw).sum(1)/2),
                             w @ (changed & ok), w @ (~changed & ~ok)))
    pd.DataFrame(rows, columns="fold arm tv new_wrong new_right".split()).to_csv(
        OUT/"target_audit.csv", index=False)


def summarize():
    d = pd.read_csv(BASE/"index.csv.gz")
    audit_targets(d)
    _, n, c = votes(d)
    scores = pd.read_csv(OUT/"scores.csv.gz")
    pairs = pd.read_csv(OUT/"parts.csv.gz")
    with np.load(OUT/"decisions.npz") as z:
        np.testing.assert_array_equal(z["arms"], NAMES)
        np.testing.assert_array_equal(z["seeds"], ce.SEEDS)
        pred = dict(zip(NAMES, z["pred"].transpose(1, 0, 2)))
    last = d.groupby(["person", "y", "trial"]).score.transform("any")
    y = d.y.to_numpy()
    events, effects = [], []
    for name, mask in (("index", d.score), ("other", ~last)):
        sub = scores[scores.view == name]
        table = sub.pivot(index=["person", "seed"], columns="arm", values="F1")
        for person, g in d[mask].groupby("person"):
            for arm in NAMES:
                vals = [100*f1_score(g.y, pp[g.index], average="macro") for pp in pred[arm]]
                np.testing.assert_allclose(vals, table.loc[person, arm], atol=1e-8, rtol=0)
        for key in pairs.pair.unique():
            new, old = (pred[arm] for arm in key.split("-"))
            for t in range(4):
                take = (n == t) & mask.to_numpy()
                a, b = old[:, take], new[:, take]
                right_a, right_b = a == y[take], b == y[take]
                same = c[take]
                fixed = (~right_a & right_b).sum()
                lost = (right_a & ~right_b).sum()
                part = pairs[(pairs.view == name) & (pairs.pair == key) & (pairs.group == f"votes{t}")]
                assert (part.windows.sum(), part.fixed.sum(), part.lost.sum()) == (take.sum(), fixed, lost)
                assert fixed-lost == right_b.sum()-right_a.sum()
                # A single vote may be tied. Only attribute same-error switches for a majority.
                both_wrong = ~right_a & ~right_b
                toward = (both_wrong & (a != same) & (b == same)).sum() if t >= 2 else None
                away = (both_wrong & (a == same) & (b != same)).sum() if t >= 2 else None
                events.append((name, key, t, take.sum(), 100*right_a.mean(), 100*right_b.mean(),
                               fixed, lost, part.fixed_same.sum(), part.lost_same.sum(), toward,
                               away, part.f1_part.mean()))
            a, b = key.split("-")
            paired = sub[sub.n_paired > 0]
            for metric in ("rival_prob", "rival_margin"):
                avg = paired.groupby(["arm", "person"])[metric].mean()
                diff = avg.loc[a]-avg.loc[b]
                size = len(diff)
                draws = np.random.default_rng(20261221).multinomial(size, [1/size]*size, 20000)
                lo, hi = np.quantile(draws @ diff.to_numpy()/size, [.025, .975])
                coverage = paired.groupby("person").n_paired.first().sum()
                effects.append((name, key, metric, size, coverage, diff.mean(), lo, hi, (diff > 0).sum()))
    columns = "view pair votes windows before_acc after_acc fixed lost fixed_same lost_same toward away f1_part"
    pd.DataFrame(events, columns=columns.split()).to_csv(OUT/"votes.csv", index=False)
    columns = "view pair metric people windows mean lo hi positive"
    pd.DataFrame(effects, columns=columns.split()).to_csv(OUT/"within_recording.csv", index=False)
    print("verified", len(scores), "F1 scores and", len(events), "event totals")


if __name__ == "__main__":
    summarize()
