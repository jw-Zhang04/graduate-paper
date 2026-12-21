"""Post-hoc MotionSense audit. Replay local weights without the external review package."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.special import log_softmax

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "motion_kd"))
from run import ARMS, OUT, ce, pools
from motion_kd.check import check_targets
from motion_kd.score import measure
from model import load, predict


def training_shift(d, archive):
    """Per-fold target changes using the original person-by-action weights."""
    rows = []
    for fold in sorted(d.fold.unique()):
        fit = d[d.fold != fold]
        w = 1 / fit.groupby(["person", "y"]).y.transform("size").to_numpy()
        y = fit.y.to_numpy()
        h, e = (archive[f"{arm}{fold}"].astype(float) for arm in ("H", "E"))
        wrong = e.argmax(1) != y
        mass = 1 - e[np.arange(len(y)), y]
        tv = np.abs(e - h).sum(1) / 2
        assert (mass > 0).all() and (tv <= mass + 1e-7).all()
        row = dict(fold=fold, wrong_weight=np.average(wrong, weights=w),
                   wrong_shift=np.average(wrong, weights=w*tv))
        for name, values in (("mass", mass), ("tv", tv), ("conditional_tv", tv/mass)):
            for tag, take in (("right", ~wrong), ("wrong", wrong)):
                row[f"{name}_{tag}"] = np.average(values[take], weights=w[take])
        rows.append(row)
    return pd.DataFrame(rows).set_index("fold")


def split_scores(y, ref, logits):
    """Partition each class F1 difference using the exact midpoint product identity."""
    h, e = logits["H"], logits["E"]
    target = ref.argmax(1)
    a, b = h.argmax(1), e.argmax(1)
    truth, ph, pe, pt = np.eye(6)[[y, a, b, target]]

    def f1(pred):
        return 2 * (truth * pred).sum(0) / (truth + pred).sum(0)

    fh, fe = f1(ph), f1(pe)
    # F * (true count + predicted count) = 2 TP. Use full-person denominators.
    change = (pe - ph) * (2 * truth - (fe + fh) / 2)
    contribution = change / (truth + (pe + ph) / 2).sum(0)
    np.testing.assert_allclose(contribution.sum(0), fe - fh, atol=1e-12)
    fix, lost = (a != y) & (b == y), (a == y) & (b != y)
    other = ~truth.astype(bool)
    q = ref[other].reshape(-1, 5)
    mass = q.sum(1)
    q = q / mass[:, None]
    lh, le = (log_softmax(z[other].reshape(-1, 5) / 2, axis=1) for z in (h, e))
    dkl = (q * (lh - le)).sum(1)
    stats = measure(np.stack([logits[a] for a in ARMS])[None], 2*np.log(ref), y, 2)
    out = dict(zip(ARMS, stats["F1"][0]))
    cos = dict(zip(ARMS, stats["matched_conditional_cos"][0]))
    out.update(ref_f1=100*f1(pt).mean(), delta=out["E"]-out["H"], dcos=cos["E"]-cos["H"],
               dkl=dkl.mean(), weighted_dkl=mass @ dkl / len(y))
    np.testing.assert_allclose(out["delta"], 100*contribution.sum(0).mean(), atol=1e-10)
    for tag, take in (("right", target == y), ("wrong", target != y)):
        out["f1_" + tag] = 100 * contribution[take].sum(0).mean()
        for name, event in (("fix", fix), ("lost", lost)):
            out[name + "_" + tag] = (event & take).sum()
            out[name + "_closer_" + tag] = (event & take & (dkl < 0)).sum()
    out["fix_same_error"] = (fix & (a == target)).sum()
    out["lost_same_error"] = (lost & (b == target)).sum()
    return out


def main():
    torch.set_num_threads(1)
    d, raw = pools.build("MOT", verify=True)
    check_targets(d)
    stops = pd.read_csv(OUT / "stops.csv", index_col="fold")
    with np.load(OUT / "targets.npz") as archive:
        ref = archive["reference"].astype(float)
        shifts = training_shift(d, archive)
    shifts.to_csv(HERE / "train_shift.csv", float_format="%.10g")
    print(shifts.mean().to_string())
    original = d.groupby(["person", "y", "trial"]).score.transform("any")
    assert d.score.sum() == 1381 and (~original).sum() == 10709
    rows = []
    with np.load(OUT / "logits.npz") as saved:
        for fold, group in d.groupby("fold"):
            fit = set(d.person[d.fold != fold])
            assert fit.isdisjoint(group.person)
            for seed in ce.SEEDS:
                z = {}
                for end in ("common", "selected"):
                    for arm in ARMS:
                        if end == "selected" and stops.at[fold, arm] == stops.at[fold, "CE"]:
                            continue
                        step = stops.at[fold, "CE" if end == "common" else arm]
                        net, info = load(OUT / arm / f"{step}_fold{fold}_{seed}.pt")
                        assert set(info["people"]) == fit and info["held"] == [fold]
                        assert info["seed"] == seed and info["step"] == step
                        logits = predict(net, raw[group.index]).numpy().astype(float)
                        key = f"{fold}_{seed}_{arm}_{step}"
                        np.testing.assert_array_equal(logits[group.score].argmax(1), saved[key].argmax(1))
                        z[arm] = logits
                    for view, keep in (("index", d.score), ("other", ~original)):
                        for person, g in group[keep.loc[group.index]].groupby("person"):
                            pos = group.index.get_indexer(g.index)
                            scores = split_scores(g.y.to_numpy(), ref[g.index], {a: z[a][pos] for a in ARMS})
                            misses = (ref[g.index].argmax(1) != g.y.to_numpy()).sum()
                            rows.append(dict(view=view, endpoint=end, fold=fold, person=person,
                                             seed=seed, windows=len(g), ref_wrong=misses, **scores))
    scores = pd.DataFrame(rows)
    group = scores.groupby(["view", "endpoint", "fold", "person"])
    assert len(group) == 96 and group.seed.nunique().eq(6).all()
    events = [c for c in scores if c.startswith(("fix", "lost"))]
    metrics = [*ARMS, "ref_f1", "delta", "f1_right", "f1_wrong", "dcos", "dkl", "weighted_dkl"]
    counts = group[["windows", "ref_wrong"]].first()
    by_person = counts.join(group[metrics].mean()).join(group[events].sum())
    by_person.to_csv(HERE / "by_person.csv", float_format="%.10g")
    summary = by_person.groupby(level=["view", "endpoint"])
    print(summary[metrics].mean().to_string())
    print(summary[["windows", "ref_wrong", *events]].sum().to_string())


if __name__ == "__main__":
    main()
