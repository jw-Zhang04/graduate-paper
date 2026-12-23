"""Fixed held-person comparisons, including conditional losses on baseline decisions."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.special import logsumexp
from risk_gate import HERE, K, PANELS, REPEAT

P = HERE.parents[1]
sys.path[:0] = [str(P.parent), str(K)]
from projection.analyze import read_logits, contrasts, SEEDS
from projection.relations.paths.analyze_paths import manifest, LABELS

ARMS = ["Guard", "Full", "Dose", "Scale"]
REF = ["LS10", "P2"]
PAIRS = ["Guard-" + m for m in REF + ARMS[1:]] + [m + "-LS10" for m in ARMS[1:] + ["P2"]]
INDEX = ["panel", "h", "person", "seed", "arm"]
METRICS = [
    "F1",
    "accuracy",
    "fixed",
    "harmed",
    "NLL",
    "ok_loss",
    "err_loss",
    "err_gap",
    "deepen",
    "strengthen",
    "walk_stairs",
    "stand_sit",
]


def ceiling(z, frame):
    # Outer predictions are read for a bound only. No coefficient is chosen on test people.
    from risk_gate import incidence

    k = frame.y.nunique()
    b = incidence(k)
    anchor = z["LS10"]
    proposal = z["Full"]
    w = anchor.argmax(2)
    top = np.take_along_axis(anchor, w[:, :, None], axis=2)
    parts = ((proposal - anchor) @ b.T) / k
    onehot = w[:, :, None] == np.arange(k)
    can = np.zeros_like(anchor, dtype=bool)
    for j in range(k):
        gain = parts * (b.T[j] - b.T[w])
        can[:, :, j] = anchor[:, :, j] + np.maximum(gain, 0).sum(-1) >= top[:, :, 0] - 4e-5
    assert np.all(can[onehot])
    for m in ("Guard", "Dose", "Full"):
        assert np.take_along_axis(can, z[m].argmax(2)[:, :, None], axis=2).all()
    can[onehot] = False
    fixed = ~can.any(2)
    out = []
    for u, I in frame.groupby("person").indices.items():
        y = frame.y.values[I]
        correct = w[:, I] == y
        repair = np.take_along_axis(can[:, I], np.broadcast_to(y, (len(anchor), len(y)))[:, :, None], axis=2)[
            :, :, 0
        ]
        hit = correct | repair
        tp = hit @ (y[:, None] == np.arange(k)).astype(int)
        fp = ((~correct & fixed[:, I])[:, :, None] & onehot[:, I]).sum(1)
        max_f1 = 200 * tp / (np.bincount(y) + tp + fp)
        out.append(
            [u, 100 * (~correct).mean(), 100 * repair.mean(), 100 * (~fixed[:, I]).mean(), max_f1.mean()]
        )
    return pd.DataFrame(out, columns=["person", "errors", "correctable_cap", "flip_cap", "macro_cap"])


def sensitivity(ds, z, frame):
    """Post-hoc controls. Fit the relative scale on inner predictions only."""
    from risk_gate import mixer, validation

    gates = pd.read_csv(HERE / "gates.csv").query("panel == @ds")
    anchor = z["LS10"]
    k = anchor.shape[2]
    ratio = np.zeros(len(frame))
    low = np.empty_like(anchor)
    for h, ix in frame.groupby("fold").indices.items():
        x, d, _, w = validation(ds, h)
        g = gates[gates.h == h]
        guard = mixer(g.g.values, k)
        scale = mixer((g.slope * g.scale).values, k)
        energy_scale = w @ np.square(x @ scale).sum(1)
        energy_guard = w @ np.square(d @ guard).sum(1)
        assert 0 <= energy_scale <= energy_guard and energy_guard > 0
        ratio[ix] = np.sqrt(energy_scale / energy_guard)
        low[:, ix] = anchor[:, ix] + ratio[ix, None] * ((z["Full"][:, ix] - anchor[:, ix]) @ guard)

    base, chosen, proposal = [z[key].argmax(2) for key in ("LS10", "Guard", "Full")]
    ok, guard, full = [pred == frame.y.values for pred in (base, chosen, proposal)]
    revisit = (chosen == base) & (proposal != base)
    pred = low.argmax(2)
    rows = []
    for u, ix in frame.groupby("person").indices.items():
        y = frame.y.values[ix]
        guess = pred[:, ix]
        tp = (guess == y) @ (y[:, None] == np.arange(k)).astype(int)
        count = np.stack([np.bincount(g, minlength=k) for g in guess])
        rows.append(dict(
            person=u, matched_ratio=ratio[ix[0]],
            matched_F1=200 * (tp / (np.bincount(y, minlength=k) + count)).mean(),
            matched_fixed=100 * (~ok[:, ix] & (guess == y)).mean(),
            matched_harmed=100 * (ok[:, ix] & (guess != y)).mean(),
            guard_only_fix=100 * (~ok[:, ix] & guard[:, ix] & ~full[:, ix]).mean(),
            full_only_fix=100 * (~ok[:, ix] & full[:, ix] & ~guard[:, ix]).mean(),
            revisit=100 * revisit[:, ix].mean(),
            revisit_fix=100 * (revisit[:, ix] & full[:, ix]).mean(),
            revisit_harm=100 * (revisit[:, ix] & ok[:, ix]).mean(),
        ))
    return pd.DataFrame(rows)


def score(ds, repeat=False):
    frame = manifest(ds)
    seeds = REPEAT if repeat else SEEDS
    if repeat:
        z = read_logits(HERE / f"{ds}_repeat.npz", ["LS10"] + ARMS, frame, seeds)
    else:
        z = read_logits(P / f"{ds}.npz", REF, frame)
        z.update(read_logits(HERE / f"{ds}.npz", ARMS, frame))
    assert all(np.isfinite(a).all() for a in z.values())
    names = LABELS[ds].split()
    y = frame.y.values
    k = len(names)
    ix = np.arange(len(y)), y

    def margins(a):
        rivals = a.copy()
        rivals[:, ix[0], y] = -np.inf
        return a[:, ix[0], y] - rivals.max(2)

    base = margins(z["LS10"])
    assert (base != 0).all()
    ok = base > 0
    details, actions = [], []
    stairs = [names.index("stairs")] if "stairs" in names else [names.index("up"), names.index("down")]
    for arm, a in z.items():
        pred = a.argmax(2)
        loss = logsumexp(a, axis=2) - a[:, ix[0], y]
        margin = margins(a)
        for u, I in frame.groupby("person").indices.items():
            h = frame.fold.iloc[I[0]]
            target = y[I]
            for i, s in enumerate(seeds):
                row = [ds, h, u, s, arm]
                good = ok[i, I]
                val = loss[i, I]
                delta = margin[i, I] - base[i, I]
                residual = pred[i, I]
                cm = np.bincount(k * target + residual, minlength=k * k).reshape(k, k)
                walk = names.index("walk")
                stand = names.index("stand")
                right = residual == target
                f1 = 200 * (cm.diagonal() / (cm.sum(1) + cm.sum(0))).mean()
                details.append(
                    (
                        *row,
                        f1,
                        100 * right.mean(),
                        100 * (right & ~good).mean(),
                        100 * (good & ~right).mean(),
                        val.mean(),
                        good.mean(),
                        (good * val).mean(),
                        ((~good) * val).mean(),
                        (-margin[i, I] * (~good)).mean(),
                        (np.maximum(-delta, 0) * (~good)).mean(),
                        (np.maximum(delta, 0) * good).mean(),
                        100 * cm[walk, stairs].sum() / cm[walk].sum(),
                        100 * cm[stand, names.index("sit")] / cm[stand].sum(),
                    )
                )
                for j, name in enumerate(names):
                    actions.append(
                        (
                            *row,
                            name,
                            200 * cm[j, j] / (cm[j].sum() + cm[:, j].sum()),
                            100 * cm[j, j] / cm[j].sum(),
                        )
                    )
    data = pd.DataFrame(details, columns=INDEX + METRICS[:5] + ["ok_fraction"] + METRICS[5:])
    np.testing.assert_allclose(data.accuracy - 100 * data.ok_fraction, data.fixed - data.harmed, atol=1e-10)
    np.testing.assert_allclose(data.NLL, data.ok_loss + data.err_loss, atol=1e-10)
    acts = pd.DataFrame(actions, columns=INDEX + ["action", "F1", "recall"])
    np.testing.assert_allclose(
        acts.groupby(INDEX).F1.mean(), data.set_index(INDEX).sort_index().F1, atol=1e-10
    )
    limits = ceiling(z, frame).merge(sensitivity(ds, z, frame), on="person", validate="one_to_one")
    fixes = data.groupby(["person", "arm"]).fixed.mean().unstack()
    np.testing.assert_allclose(
        limits.guard_only_fix - limits.full_only_fix, (fixes.Guard - fixes.Full).loc[limits.person], atol=1e-10
    )
    return data, acts, limits.assign(panel=ds)


def condition(data, keys):
    t = data.groupby(keys)[METRICS + ["ok_fraction"]].mean()
    for key in ["ok_loss", "strengthen"]:
        t[key] /= t.ok_fraction
    for key in ["err_loss", "err_gap", "deepen"]:
        t[key] /= 1 - t.ok_fraction
    return t


def summarize(stage, data, acts):
    groups = {**{ds: (ds,) for ds in PANELS}, "tree4": PANELS}
    seeds = sorted(data.seed.unique())
    pairs = [pair for pair in PAIRS if "P2" not in pair or stage == "original"]
    effects = pd.concat(
        [contrasts(data, m, pairs, groups=groups, seed_ids=seeds) for m in METRICS[:5] + METRICS[-2:]],
        ignore_index=True,
    )
    by = condition(data, ["panel", "arm"])
    avg = by.groupby(level="arm").mean()
    levels = pd.concat([by, pd.concat({"tree4": avg}, names=["panel"])]).reset_index()
    actions = acts.groupby(["panel", "action", "arm"], as_index=False)[["F1", "recall"]].mean()
    folds = condition(data, ["panel", "h", "arm"])
    delta = folds.xs("Guard", level="arm") - folds.xs("LS10", level="arm")
    sel = pd.read_csv(HERE / "choice.csv").set_index(["panel", "h"])
    transfer = sel.join(delta[["ok_loss", "err_loss", "F1", "accuracy", "deepen"]]).reset_index()
    print(stage)
    print(levels.pivot(index="panel", columns="arm", values="F1").round(6))
    print(
        effects.query("metric=='F1' and comparison=='Guard-LS10' and panel=='tree4'")
        .round(6)
        .to_string(index=False)
    )
    return {
        name: table.assign(batch=stage)
        for name, table in zip(
            ("levels", "effects", "actions", "transfer"), (levels, effects, actions, transfer)
        )
    }


def main():
    inner = pd.read_csv(HERE / "inner.csv")
    assert len(inner) == 48 and inner.eager.sum() == 4 and inner.alignment.max() < 2e-5
    assert inner.p2_mean_error.max() < 1e-7 and inner.p2_min_y.min() >= 0.5
    runs = {}
    caps = []
    for stage, tag in (("original", ""), ("repeat", "_repeat")):
        repeat = bool(tag)
        outer = pd.read_csv(HERE / ("repeat_training.csv" if repeat else "training.csv"))
        assert len(outer) == (48 if repeat else 96) and outer.eager.sum() == 4
        assert outer.p2_mean_error.max() < 1e-7 and outer.p2_min_y.min() >= 0.5
        assert outer.filter(like="_merge").max().max() < 2e-5
        if repeat:
            assert outer.alignment.max() < 2e-5
        results, acts, limits = zip(*(score(ds, repeat) for ds in PANELS))
        people = pd.concat(results)
        assert len(people) == 112 * (3 * 5 if repeat else 6 * 6) and not people.duplicated(INDEX).any()
        if not repeat:
            saved = pd.read_csv(P / "people.csv.gz")
            saved = saved[saved.panel.isin(PANELS) & saved.arm.isin(REF)].set_index(INDEX)
            np.testing.assert_allclose(people.set_index(INDEX).loc[saved.index, "F1"], saved.F1, atol=1e-9)
        anchor = people.query("arm=='LS10'").groupby(["panel", "h", "seed"]).accuracy.mean()
        np.testing.assert_allclose(
            outer.held_end, anchor.loc[outer.set_index(["panel", "h", "seed"]).index], atol=1e-8
        )
        runs[stage] = (people, pd.concat(acts))
        caps.append(pd.concat(limits).assign(batch=stage))
    both, acts = (pd.concat(tables) for tables in zip(*runs.values()))
    assert not both.duplicated(INDEX).any()
    runs["combined"] = (both[both.arm != "P2"], acts[acts.arm != "P2"])
    outputs = [summarize(stage, *tables) for stage, tables in runs.items()]
    for key in outputs[0]:
        pd.concat(o[key] for o in outputs).to_csv(HERE / f"{key}.csv", index=False)
    pd.concat(caps).to_csv(HERE / "ceiling.csv", index=False)
    both.to_csv(HERE / "people.csv.gz", index=False)


if __name__ == "__main__":
    main()
