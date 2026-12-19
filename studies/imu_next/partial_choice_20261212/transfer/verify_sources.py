"""Independently reconstruct crossed training records. Run with the ExtraSensory cache root."""
import argparse
from pathlib import Path

# This module contains only the independent replay utilities, no production imports.
from verify import HERE, METHODS, SEEDS, donor_replay, model, read_inputs, windows
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits


def paired_plans(dev, test, times):
    """Replay all donor draws before looking at which participants have predictions."""
    choices = donor_replay(dev, times)
    groups = {p: g for p, g in test.groupby("person") if set(g.status) == {"seen", "new_pair"}}
    assert len(groups) == 31
    sample = test[test.person.isin(groups)]
    print("Participants", len(groups), "recordings", sample.status.value_counts().to_dict(), flush=True)
    person, label, platform, rank = (dev[c].to_numpy() for c in ("person", "class_id", "platform", "rank"))
    plans = {}
    for who, target in groups.items():
        old = np.where(person != who)[0]
        own = np.where(person == who)[0]
        known = np.unique(label[own])
        np.testing.assert_array_equal(np.isin(target.class_id, known), target.status.eq("seen"))
        swapped = np.stack([[choices[who, seed].get(i, i) for i in old] for seed in SEEDS])
        changed = swapped != old
        np.testing.assert_array_equal(np.sort(swapped[changed].reshape(len(SEEDS), -1), axis=1),
                                      np.tile(own, (len(SEEDS), 1)))
        for col in (label, platform, rank):
            assert np.all(col[swapped] == col[old])
        # For any activity absent from this person's training, even the row IDs are unchanged.
        assert not changed[:, ~np.isin(label[old], known)].any()
        plans[who] = (target, old, swapped, known)
    return plans


def replay(dev, x, t, who, plan):
    target, old, swapped, known = plan
    train_labels = np.repeat(dev.class_id.to_numpy()[old], 3)
    truth = np.repeat(target.class_id.to_numpy(), 3)
    observed = np.isin(truth, known)
    ref_path = HERE / "hybrid" / f"person_{who:02}.npz"
    rows = []
    with np.load(ref_path) as src:
        for key, expected in [("without", old), ("with_person", swapped), ("seeds", SEEDS),
                              ("branches", METHODS), ("cells", ["01", "10"]), ("record", target.record)]:
            np.testing.assert_array_equal(src[key], expected)
        hard, mass, score = (src[k] for k in ("pred", "history_probability", "truth_probability"))
    assert hard.shape == mass.shape == score.shape == (40, 2, 2, len(target), 3)
    for k in (0, len(SEEDS)-1):
        donor, personal = windows(old), windows(swapped[k])
        for j, method in enumerate(METHODS):
            query = t[method][windows(target.index)]
            # Construct each feature block from its source, without editing a baseline matrix.
            for h, (cell, movement, audio) in enumerate([("01", donor, personal), ("10", personal, donor)]):
                combined = np.column_stack((x[method][movement, :66], x["native"][audio, 66:118],
                                             x["native"][movement, 118]))
                same = donor == personal
                np.testing.assert_array_equal(combined[same], x[method][donor[same]])
                fit = model(SEEDS[k]).fit(combined, train_labels)
                np.testing.assert_array_equal(fit.classes_, np.arange(15))
                predicted = fit.predict(query)
                proba = fit.predict_proba(query)
                prior = 100 * (1 - proba[:, ~np.isin(fit.classes_, known)].sum(axis=1))
                actual = 100 * np.take_along_axis(proba, truth[:, None], axis=1).ravel()
                ref, prior_ref, true_ref = (v[k, j, h].ravel() for v in (hard, mass, score))
                np.testing.assert_array_equal(predicted, ref)
                np.testing.assert_allclose(prior, prior_ref, rtol=0, atol=1e-5)
                np.testing.assert_allclose(actual, true_ref, rtol=0, atol=1e-5)
                for name, take in [("seen", observed), ("new_pair", ~observed)]:
                    rows.append(dict(person=who, seed=SEEDS[k], method=method, cell=cell, subset=name,
                                     train_records=len(old), replaced_records=int((~same).sum()//3),
                                     windows=int(take.sum()), mismatches=int((predicted[take] != ref[take]).sum()),
                                     accuracy=100*(predicted[take] == truth[take]).mean(),
                                     prior_choice=100*np.isin(predicted[take], known).mean(),
                                     prior_probability=prior[take].mean(), true_probability=actual[take].mean(),
                                     prior_max_error=np.max(abs(prior[take]-prior_ref[take])),
                                     true_max_error=np.max(abs(actual[take]-true_ref[take]))))
    return rows


def run(cache):
    dev, test, x, t, times = read_inputs(cache)
    plans = paired_plans(dev, test, times)
    ready = [who for who in sorted(plans) if (HERE / "hybrid" / f"person_{who:02}.npz").is_file()]
    assert ready, "No completed hybrid predictions yet."
    out = pd.DataFrame([row for who in ready[:2] for row in replay(dev, x, t, who, plans[who])])
    out.to_csv(HERE / "verification_sources.csv", index=False, float_format="%.12g")
    print("Fits", len(out)//2, "window predictions", int(out.windows.sum()), "mismatches",
          int(out.mismatches.sum()), "maximum probability error",
          float(out[["prior_max_error","true_max_error"]].to_numpy().max()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cache", type=Path)
    with threadpool_limits(limits=1):
        run(parser.parse_args().cache)
