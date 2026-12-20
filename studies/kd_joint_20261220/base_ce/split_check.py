"""Retrospective UTD split diagnostic. Hold network, seed and epoch fixed across groupings."""
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from baseline import data, fit, init_workers, train, worker_args, SEEDS

HERE = Path(__file__).resolve().parent
OUT = HERE / "split_check"
PEOPLE = tuple(range(1, 9))
ORIGINAL = ((1,5), (2,6), (3,7), (4,8))
EVEN = (2,4,6,8)


def partitions(people):
    if not people:
        yield ()
        return
    for b in people[1:]:
        pair = people[0], b
        for rest in partitions(tuple(p for p in people if p not in pair)):
            yield (pair,) + rest


def setup(*args):
    global source
    init_workers(*args)
    source = train.tensors


def experiment(job):
    held, all_trials, seed = job
    acc, y, person, trial, _, _ = source
    pool = (trial <= 2) | all_trials
    excluded = np.isin(person, held)
    # A common fold number keeps the initialization and minibatch permutation seed fixed.
    fold = (~excluded[pool]).astype(int)
    train.tensors = acc[pool], y[pool], person[pool], fold, None, acc
    assert not set(person[pool & ~excluded]).intersection(held)
    epochs = (55, 95) if all_trials and len(held)==2 else (95,)
    _, predictions = fit(("UTD", (0,), seed, "motion", 95, dict.fromkeys(epochs)))
    rows = []
    for epoch, z in predictions.items():
        for u in PEOPLE:
            if u not in held and all_trials:
                continue
            for block in (["early","late","all"] if u in held else ["late"]):
                mask = (person==u) & {"early": trial<=2, "late": trial>=3, "all": True}[block]
                assert not (pool & ~excluded & mask).any()
                y0 = y.numpy()[mask]
                f1, nll = train.by_person(z[mask], y0, person[mask])
                hits = (z[mask].argmax(1)==y0).sum()
                rows.append(("".join(map(str,held)), all_trials, epoch, seed, u, u in held, block,
                             int((pool & ~excluded).sum()), len(y0), hits, f1, nll))
    return rows


def report(frame):
    main = frame[frame.held.str.len().eq(2) & ~frame.all_trials & frame.block.eq("late")]
    pairs = main.groupby(["held","new"]).f1.mean().unstack()
    assert pairs.shape == (28, 2) and not pairs.isna().any().any()
    # Fold zero is the same fit as in the earlier nested experiment.
    prior = pd.read_csv(HERE/"results/UTD/scores.csv.gz").query("run=='chosen' and h==0")
    keys = ["person","seed"]
    pd.testing.assert_series_equal(prior.set_index(keys).f1.sort_index(),
        main[main.held=="15"].set_index(keys).f1.sort_index(), atol=1e-10, rtol=0)
    out = []
    for grouping in partitions(PEOPLE):
        ids = ["".join(map(str,p)) for p in grouping]
        subset = pairs.loc[ids]
        out.append((" ".join(ids), subset[True].mean(), subset[False].mean()))
    scores = pd.DataFrame(out, columns=["pairs","f1","seen"])
    scores["gap"] = scores.seen - scores.f1
    assert len(scores)==105 and scores.pairs.is_unique
    scores.to_csv(OUT/"partitions.csv", index=False)
    print(scores.describe().round(4), scores.loc[scores.pairs=="15 26 37 48"])
    print("Same test people and trials, averaged over all pairs", main.groupby("new").f1.mean())
    subset = frame[frame.held.isin(["15","26","37","48","2468"]) & frame.new].copy()
    subset["split"] = np.where(subset.held=="2468","odd_train","original")
    summary = subset.groupby(["split","all_trials","epoch","block"]).agg(
        fit_min=("ntrain","min"),fit_max=("ntrain","max"), f1=("f1","mean"),
        nll=("nll","mean"),hits=("hits","sum"),n=("n","sum"))
    summary["acc"] = 100*summary.hits/summary.n
    summary.to_csv(OUT/"summary.csv")
    print(summary.round(4).to_string())


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["--report"]:
        report(pd.read_csv(OUT/"scores.csv", dtype={"held":str}))
        raise SystemExit
    d, x = data("UTD")
    assert tuple(tuple(g.person.unique()) for _,g in d.groupby("fold")) == ORIGINAL
    assert not d.duplicated(["person","y","trial"]).any()
    args = worker_args(d.assign(fold=d.trial, **{"eval":False}), x, None)
    OUT.mkdir(exist_ok=True)
    jobs = [(pair, full, s) for full in [False, True]
            for pair in [*(ORIGINAL if full else combinations(PEOPLE, 2)), EVEN] for s in SEEDS]
    records = []
    with ProcessPoolExecutor(8, initializer=setup, initargs=args) as pool:
        for i, rows in enumerate(pool.map(experiment, jobs), 1):
            records.extend(rows)
            if i % 30 == 0:
                print(i, len(jobs), flush=True)
    fields = "held all_trials epoch seed person new block ntrain n hits f1 nll".split()
    table = pd.DataFrame(records, columns=fields)
    assert not table.duplicated(fields[:7]).any()
    table.to_csv(OUT/"scores.csv", index=False)
    report(table)
