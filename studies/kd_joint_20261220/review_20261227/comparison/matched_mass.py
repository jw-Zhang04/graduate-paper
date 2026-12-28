"""Post-hoc controls for locked Shared and Signal. Never ranks new configurations or changes the main comparison."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DEST = HERE / "matched_mass"


def settings(ds):
    plan = pd.read_csv(HERE / "locks" / f"{ds}_locked.csv")
    return plan[plan["mode"] == "tuned"].set_index(["h", "arm"])


def fields(ds, h, arm, a):
    path = DEST / (("" if arm == "Shared" else "Signal_") + f"{ds}_{h}.npz")
    control = {"Mass": "Mass_0"}
    if arm == "Signal":
        control["P2"] = a.config.replace("Signal", "P2")
    return path, control


def fit(ds, h, arm):
    from reference import base, FOLDS, DS
    from common import tc, load, rows, teacher_parts, ce, forest, controls, order, SEEDS
    from candidates import shared

    choice = settings(ds).loc[(h, arm)]
    n = int(choice.steps)
    path, control = fields(ds, h, arm, choice)
    if path.exists():
        return
    with np.load(HERE / "outer" / f"{ds}_{h}.npz", allow_pickle=False) as old:
        if all(f"fold{h}_{s}_{v}_{n}" in old.files for s in SEEDS for v in control.values()):
            return
    d, raw, x, ev, test = load(ds)
    keep = (d.fold != h).to_numpy()
    t = d[keep].reset_index(drop=True)
    held = (ev.fold == h).to_numpy()
    assert set(t.person).isdisjoint(ev.person[held])
    features = ce.train.teacher_features(raw)
    if arm == "Signal":
        from methods import structured

        owner = tc.groups(t, features[keep, :32], DS.index(ds))["Signal"]
    teachers = {}
    for fold in FOLDS:
        if fold != h:
            mask = keep & (d.fold != fold).to_numpy()
            teachers[fold] = forest(d[mask], features[mask])
    train = x[keep]
    query = test[held].cuda()
    scores = {}
    for seed in SEEDS:
        # Generate exactly the same 600 batches as the main run, then take the required prefix.
        sched = tc.streams(train, h, seed, 600, t.y.nunique())
        q = tc.supervise(t, raw[keep], teachers, h, seed, sched)
        m = min(n, 600)
        sched = (sched[0], [v[:m] for v in sched[1]], sched[2])
        ids = sched[1][0].cpu().numpy()
        q = q[: ids.size]
        fr, w, one, beta = rows(t, ids, q)
        plain, _, _ = controls(q, one, w, beta)
        targets = {"Mass": plain["Mass"]}
        if arm == "Shared":
            targets[arm], _ = shared(teacher_parts(q, fr), fr, w, float(choice.value))
        else:
            bank, _ = structured(q, fr, w, owner[ids.ravel()], float(choice.value))
            targets.update(Signal=bank["Signal"], P2=bank["P2"])
        sched, ix = tc.extend(sched, n, h, seed)
        targets = {k: order(v, ix, m) for k, v in targets.items()}
        _, z, _, _ = tc.solve(
            train, t, query, h, seed, n, targets, presentations=sched, criterion=base.soft_ce
        )
        scores.update({f"{seed}_{name}": y for name, y in z.items()})
        print("Matched", arm, ds, h, n, seed, flush=True)
    np.savez_compressed(path, **scores)


def check(arm):
    from choose import manifest, LABELS
    from score import metrics, weights, SEEDS

    results = []
    for ds in LABELS:
        plan = settings(ds)
        for h, held in manifest(ds).groupby("h"):
            a, b = plan.loc[(h, arm)], plan.loc[(h, "Mass")]
            path, control = fields(ds, h, arm, a)
            with np.load(HERE / "outer" / f"{ds}_{h}.npz", allow_pickle=False) as bank:
                for seed in SEEDS:
                    prefix = f"fold{h}_{seed}_"
                    actual = bank[prefix + f"{a.config}_{a.steps}"]
                    original = bank[prefix + f"{b.config}_{b.steps}"]
                    matched = {}
                    for name, cfg in control.items():
                        key = prefix + f"{cfg}_{a.steps}"
                        if key in bank.files:
                            matched[name] = bank[key]
                    if path.exists():
                        with np.load(path, allow_pickle=False) as new:
                            np.testing.assert_array_equal(new[f"{seed}_{arm}"], actual)
                            for name in control:
                                z = new[f"{seed}_{name}"]
                                if name in matched:
                                    np.testing.assert_array_equal(matched[name], z)
                                matched[name] = z
                    for person, idx in held.groupby("person").indices.items():
                        y = held.y.values[idx]

                        def f(z):
                            pred = z[idx].argmax(1)
                            return metrics(y, z[idx], pred, pred, LABELS[ds].split())["F1"]

                        results.append(
                            [
                                ds,
                                h,
                                seed,
                                person,
                                a.steps,
                                b.steps,
                                f(actual),
                                f(original),
                                *(f(matched[k]) for k in control),
                            ]
                        )
    d = pd.DataFrame(
        results,
        columns=[
            "ds",
            "h",
            "seed",
            "person",
            arm.lower() + "_steps",
            "mass_steps",
            arm,
            "Mass",
            *[k + "Match" for k in control],
        ],
    )
    assert len(d) == 112 * 6 and not d.duplicated(["ds", "h", "seed", "person"]).any()
    d["structural"] = d[arm] - d.MassMatch
    d["step"] = d.MassMatch - d.Mass
    d["total"] = d[arm] - d.Mass
    np.testing.assert_allclose(d.structural + d.step, d.total, atol=1e-12)
    effects = ["structural", "step", "total"]
    if arm == "Signal":
        d["grouping"] = d.Signal - d.P2Match
        effects.append("grouping")
    d.to_csv(DEST / ("people.csv" if arm == "Shared" else "signal_people.csv"), index=False)
    print(arm)
    per = d.groupby("ds")[effects].mean()
    draws = []
    for ds, g in d.groupby("ds"):
        counts = g.groupby("h").person.nunique().to_numpy()
        draws.append(weights(ds, counts) @ g.groupby(["h", "seed"])[effects].mean().to_numpy())
    print(
        per.to_string(),
        per.mean().to_string(),
        np.quantile(np.mean(draws, axis=0), [0.025, 0.975], axis=0),
        sep="\n",
    )
    print(
        "People, folds and seeds improved",
        (d.groupby(["ds", "person"]).structural.mean() > 1e-9).sum(),
        (d.groupby(["ds", "h"]).structural.mean() > 1e-9).sum(),
        (d.groupby(["ds", "seed"]).structural.mean().groupby("seed").mean() > 1e-9).sum(),
    )

    return per.T.rename_axis("effect").assign(arm=arm, mean=per.mean()).reset_index()


if __name__ == "__main__":
    if sys.argv[1] == "fit":
        from reference import torch, base, DS, FOLDS

        DEST.mkdir(exist_ok=True)
        base.setup()
        with torch.cuda.stream(torch.cuda.Stream()):
            for ds in DS:
                for h in FOLDS:
                    for arm in ("Shared", "Signal"):
                        fit(ds, h, arm)
        torch.cuda.synchronize()
    elif sys.argv[1] == "check":
        summary = pd.concat([check(arm) for arm in ("Shared", "Signal")])
        assert len(summary) == 7
        summary.to_csv(HERE / "results/matched.csv", index=False)
    else:
        raise ValueError("fit or check")
