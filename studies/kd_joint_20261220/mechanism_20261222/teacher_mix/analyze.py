"""MotionSense crossed teachers: replay-free CPU scoring of all four arms."""
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.special import log_softmax
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
M = HERE.parent
sys.path.insert(0, str(M.parent / "review_48511f8"))
import check as ref

ARMS = ("TT", "DT", "TD", "DD")
PAIRS = ("DT-TT", "DD-TD", "TD-TT", "DD-DT", "DD-TT", "DT-TD")
SOURCES = ("original", "25", "50")
W = ref.windows("MOT")
Y = W.y.to_numpy()
FOLDS = W.groupby("person").fold.first()
PEOPLE = FOLDS.index
K = 6


def load(regime, projected=False):
    kind, folder = ("P", "projected") if projected else ("E", "results")
    z = {
        arm: ref.predictions(W, panel, regime)[kind] for arm, panel in zip(["TT", "DD"], ["MOT", "strong"])
    }
    for arm in ("DT", "TD"):
        z[arm] = np.full_like(z["TT"], np.nan)
    rows = []
    for h in range(4):
        src = "original" if regime == "50" and h == 1 else regime
        for j, s in enumerate(ref.SEEDS):
            with np.load(HERE / folder / f"{src}_fold{h}_{s}.npz") as f:
                info = json.loads(str(f["audit"]))
                assert (info["h"], info["seed"], info["regime"]) == (h, s, src)
                assert info["replay"]
                if projected:
                    assert info["projection_error"] < 2e-7
                else:
                    assert info["ratio_error"] < 1e-7
                assert (
                    info["step"]
                    == ((400, 600, 350, 300) if regime == "original" else (450, 600, 450, 600))[h]
                )
                for arm in ("TD", "DT"):
                    z[arm][j, W.fold == h] = f[arm]
                row = dict(regime=regime, h=h, seed=s, reused=src != regime)
                for arm, terms in info.pop("train", {}).items():
                    row.update({arm + "_" + key: value for key, value in terms.items()})
                for edge, terms in info.pop("parts").items():
                    row[edge + "_B"] = terms["B"]
                    row[edge + "_response"] = terms["B"] + terms["W"]
                    row[edge + "_gain"] = terms["gain"]
                info.pop("regime")
                rows.append({**row, **info})
    assert all(np.isfinite(x).all() for x in z.values())
    return z, rows


def metrics(logits, base, x):
    yhat = logits.argmax(2)
    ids = np.arange(len(Y))
    out = {
        "accuracy": 100 * ref.group(W, yhat == Y),
        "NLL": ref.group(W, -log_softmax(logits, 2)[:, ids, Y]),
        "index": ref.index(W, x, base, yhat),
    }
    for name, src, dst in [
        ("walk_down", 2, 0),
        ("walk_up", 2, 1),
        ("down_walk", 0, 2),
        ("up_walk", 1, 2),
        ("walk", 2, 2),
        ("down", 0, 0),
        ("up", 1, 1),
        ("run", 3, 3),
        ("stand", 4, 4),
        ("sit", 5, 5),
    ]:
        mask = Y == src
        out[name] = 100 * ref.group(W[mask], yhat[:, mask] == dst)
    for trial in (7, 8):
        mask = (Y == 2) & (W.trial.values == trial)
        out[f"walk_down_{trial}"] = 100 * ref.group(W[mask], yhat[:, mask] == 0)
    f1, auc = [], []
    for ix in W.groupby("person").indices.values():
        yy = Y[ix]
        cm = np.bincount(
            (K * yy + yhat[:, ix] + np.arange(6)[:, None] * K * K).ravel(), minlength=6 * K * K
        ).reshape(6, K, K)
        f1.append(200 * (cm.diagonal(axis1=1, axis2=2) / (cm.sum(1) + cm.sum(2))).mean(1))
        # Secondary check: within-person ranking of walk vs down, independent of the zero threshold.
        i = ix[(yy == 2) | (yy == 0)]
        rank = rankdata(logits[:, i, 2] - logits[:, i, 0], axis=1)
        y = Y[i] == 2
        n = y.sum()
        auc.append(100 * (rank[:, y].sum(1) - n * (n + 1) / 2) / (n * (len(y) - n)))
    out.update(F1=np.stack(f1), auc=np.stack(auc))
    return out


def contrasts(z):
    out = {name: z[a] - z[b] for name in PAIRS for a, b in [name.split("-")]}
    out["confidence"] = (out["DT-TT"] + out["DD-TD"]) / 2
    out["ratio"] = (out["TD-TT"] + out["DD-DT"]) / 2
    out["interaction"] = out["DD-TD"] - out["DT-TT"]
    np.testing.assert_allclose(out["confidence"] + out["ratio"], out["DD-TT"], atol=1e-10)
    np.testing.assert_allclose(out["confidence"] - out["ratio"], out["DT-TD"], atol=1e-10)
    return out


def events(regime, preds, pairs=PAIRS, arm=None):
    for pair in pairs:
        b, a = (preds[key] for key in pair.split("-"))
        for name, mask in [
            ("all", np.ones(len(Y), bool)),
            ("walk", Y == 2),
            ("down", Y == 0),
            ("up", Y == 1),
        ]:
            y = Y[mask]
            src, dst = a[:, mask], b[:, mask]
            right0, right1 = src == y, dst == y
            fixed = (~right0 & right1).sum()
            harmed = (right0 & ~right1).sum()
            swap = (~right0 & ~right1 & (src != dst)).sum()
            assert fixed + harmed + swap == (src != dst).sum()
            rows = dict(
                regime=regime,
                pair=pair,
                truth=name,
                windows=mask.sum(),
                fixed=fixed,
                harmed=harmed,
                net=fixed - harmed,
                swap=swap,
            )
            if arm:
                rows["arm"] = arm
            if name == "walk":
                for j, label in [(0, "down"), (1, "up")]:
                    rows[label + "_new"] = (right0 & (dst == j)).sum()
                    rows[label + "_fixed"] = ((src == j) & right1).sum()
                    rows[label + "_net"] = (dst == j).sum() - (src == j).sum()
            if name in ("down", "up"):
                rows["walk_new"] = (right0 & (dst == 2)).sum()
                rows["walk_fixed"] = ((src == 2) & right1).sum()
                rows["walk_net"] = (dst == 2).sum() - (src == 2).sum()
            yield rows


def main(projected=False):
    probs = []
    for panel in ("MOT", "strong"):
        a, v = ref.teacher("MOT", W, panel)
        assert v.all()
        probs.append(np.eye(K)[a.argmax(2)].mean(1))
    x = ref.project(W, probs[1] - probs[0])
    rng = np.random.default_rng(20261223)

    def draw(n):
        return rng.multinomial(n, np.ones(n) / n, size=25000) / n

    users, seeds = draw(24), draw(6)
    rows, stats, changes, records = [], [], [], []

    def summarize(r, key, label, arr):
        assert arr.shape == (24, 6)
        boot = ((users @ arr) * seeds).sum(1)
        lo, hi = np.quantile(boot, [0.025, 0.975])
        avg = arr.mean(1)
        folds = pd.Series(avg, index=PEOPLE).groupby(FOLDS).mean()
        stats.append(
            dict(
                regime=r,
                metric=key,
                contrast=label,
                mean=avg.mean(),
                median=np.median(avg),
                omit_one_min=(avg.sum() - avg.max()) / (len(avg) - 1),
                omit_one_max=(avg.sum() - avg.min()) / (len(avg) - 1),
                lo=lo,
                hi=hi,
                up=(avg > 1e-9).sum(),
                down=(avg < -1e-9).sum(),
                folds_up=(folds > 1e-9).sum(),
                folds_down=(folds < -1e-9).sum(),
                seeds_up=(arr.mean(0) > 1e-9).sum(),
                seeds_down=(arr.mean(0) < -1e-9).sum(),
            )
        )

    all_stats = {}
    original = pd.read_csv(M / "factorial/results/scores.csv.gz")
    for regime in SOURCES:
        z, fit = load(regime)
        pred = {a: p.argmax(2) for a, p in z.items()}
        scores = {a: metrics(p, pred["TT"], x) for a, p in z.items()}
        if projected:
            projected_z, fit = load(regime, True)
            for arm, logits in projected_z.items():
                other = metrics(logits, pred["TT"], x)
                for metric in other:
                    scores[arm][metric] -= other[metric]
                # Show which side moved when the E-P gap changed.
                for key in ("F1", "walk_down", "index"):
                    scores[arm]["P_" + key] = other[key]
                before = logits.argmax(2)
                changes.extend(events(regime, {"E": pred[arm], "P": before}, ("E-P",), arm))
        else:
            changes.extend(events(regime, pred))
        rows.extend(fit)
        for arm, panel in [("TT", "MOT"), ("DD", "strong")]:
            data = original[(original.panel == panel) & (original.regime == regime)]
            for key in ["F1", "accuracy", "NLL", "walk"]:
                target = data[data.arm == "E"].pivot(index="person", columns="seed", values=key)
                if projected:
                    target -= data[data.arm == "P"].pivot(index="person", columns="seed", values=key)
                np.testing.assert_allclose(scores[arm][key], target.loc[PEOPLE, ref.SEEDS], atol=1e-7)
        for a, values in scores.items():
            records.append(
                pd.DataFrame(
                    dict(
                        regime=regime,
                        arm=a,
                        person=np.repeat(PEOPLE, 6),
                        h=np.repeat(FOLDS.values, 6),
                        seed=np.tile(ref.SEEDS, 24),
                        **{k: v.ravel() for k, v in values.items()},
                    )
                )
            )
        all_stats[regime] = {}
        for key in scores["TT"]:
            levels = {a: scores[a][key] for a in ARMS}
            comparisons = {**levels, **contrasts(levels)}
            all_stats[regime][key] = comparisons
            for label, arr in comparisons.items():
                summarize(regime, key, label, arr)
    for key, comparisons in all_stats["50"].items():
        for label, arr in comparisons.items():
            summarize("50-25", key, label, arr - all_stats["25"][key][label])
    prefix = "ep_" if projected else ""
    pd.concat(records).to_csv(HERE / (prefix + "people.csv.gz"), index=False)
    pd.DataFrame(rows).to_csv(HERE / (prefix + "training.csv"), index=False)
    pd.DataFrame(changes).to_csv(HERE / (prefix + "events.csv"), index=False)
    df = pd.DataFrame(stats)
    df.to_csv(HERE / (prefix + "estimates.csv"), index=False)
    primary = "index" if projected else "walk_down"
    print(df.query("regime=='original' and metric==@primary").round(4).to_string(index=False))


if __name__ == "__main__":
    main("--project" in sys.argv)
