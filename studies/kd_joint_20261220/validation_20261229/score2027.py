"""Pair outer-seed 2027 with each of its own baselines, leaving the six-seed tables untouched."""
from collection_check import HERE, OUT, SEEDS, LABELS, ARMS, evaluation, predictions, score
import numpy as np
import pandas as pd

KEY = ['ds', 'width', 'seed', 'person']


def extra():
    src = HERE / 'runs/seed2027/outer'
    locks = pd.read_csv(HERE / 'results/performance/locks.csv').set_index(['ds','h','width','arm']).sort_index()
    rows = []
    for ds, labels in LABELS.items():
        ev = evaluation(ds)
        for w in (1, 2):
            for h in range(4):
                with np.load(src / f'{ds}_{h}_2027_w{w}.npz') as z:
                    assert set(z['completed']) == set(ARMS)
                    expected = locks.loc[(ds, h, w)].loc[z['lock_arms']]
                    np.testing.assert_array_equal(z['lock_steps'], expected.steps)
                    np.testing.assert_array_equal(z['lock_values'], expected.value)
            pred = predictions(ds, ev, w, 2027, src, ARMS)
            block = pd.DataFrame({a:score(ev, z, len(labels))[0] for a,z in pred.items()})
            rows.append(block.rename_axis('person').reset_index().assign(ds=ds, width=w, seed=2027))
    frame = pd.concat(rows).set_index(KEY, verify_integrity=True)
    assert len(frame) == 224
    return frame


def audit():
    old = pd.read_csv(HERE / 'results/performance/scores_person_seed.csv.gz')
    original = old.pivot(index=KEY, columns='arm', values='F1')[ARMS]
    assert sorted(old.seed.unique()) == SEEDS and not original.isna().any().any()
    new = extra()
    pd.testing.assert_index_equal(original.xs(SEEDS[0],level='seed').sort_index().index,
                                  new.droplevel('seed').sort_index().index)
    all_data = pd.concat([original,new], verify_integrity=True)
    by_ds = all_data.groupby(level=['ds','width','seed']).mean()
    overall = by_ds.groupby(level=['width','seed']).mean()
    with_all = pd.concat([by_ds.reset_index(),overall.reset_index().assign(ds='All')])
    out = []
    for (ds,w), g in with_all.groupby(['ds','width']):
        g = g.set_index('seed')
        for arm in ['Prior3','Prior6','SFixed6']:
            for ref in ['CE','KD','LowKD']:
                diff = g[arm] - g[ref]
                six = diff.loc[SEEDS]
                leave_out = (six.sum()-six)/5
                out.append(dict(ds=ds,width=w,arm=arm,baseline=ref,
                                orig_mean=six.mean(),orig_sd=six.std(),orig_wins=int((six>0).sum()),
                                orig_min=six.min(),orig_max=six.max(),omit_min=leave_out.min(),
                                omit_max=leave_out.max(),seed2027=diff.at[2027],mean7=diff.mean()))
    OUT.mkdir(exist_ok=True)
    with_all.to_csv(OUT/'seed_levels.csv', index=False, float_format='%.8f')
    pd.DataFrame(out).to_csv(OUT/'seed_deltas.csv', index=False, float_format='%.8f')
    new.reset_index().to_csv(OUT/'people2027.csv', index=False, float_format='%.8f')


if __name__ == '__main__':
    audit()
