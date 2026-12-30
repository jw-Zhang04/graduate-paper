"""Exploratory data checks for the original six seeds. No model selection."""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / 'student_check'
AICOS = HERE.parent / 'independent_20261222/results'
LABELS = {
    'AICOS': ['walk', 'run', 'up', 'down', 'sit', 'stand'],
    'MOT': ['down', 'up', 'walk', 'run', 'stand', 'sit'],
    'KU': ['down', 'up', 'walk', 'run', 'stand', 'sit'],
    'WISDM': ['walk', 'run', 'stairs', 'sit', 'stand'],
}
ARMS = ['CE', 'KD', 'LowKD', 'Prior3', 'Prior6', 'SFixed6']
SEEDS = [9101, 9102, 9103, 9201, 9202, 9203]


def evaluation(ds):
    folds = pd.read_csv(HERE.parent / 'mechanism_20261222/projection/boundary/matched/folds.csv')
    path = AICOS / 'evaluation.csv' if ds == 'AICOS' else HERE.parent / 'selection/results' / ds / 'evaluation.csv.gz'
    ev = pd.read_csv(path)
    f = folds[folds.ds == ds].set_index('person')
    np.testing.assert_array_equal(ev.fold, ev.person.map(f.old))
    ev['fold'] = ev.person.map(f.fold)
    if ds == 'AICOS':
        cohort = pd.read_csv(AICOS / 'cohort.csv').query('retain')
        ev = ev.join(cohort.set_index('name')[['device', 'position','trial']], on='name', validate='many_to_one')
        assert ev.device.notna().all()
        ev['pocket'] = np.where(ev.position.str.contains('BackPocket'), 'back', 'other')
        ev['seen_device'] = ev.groupby('device').fold.transform('nunique') > 1
        ev['device_count'] = ev.groupby('person').device.transform('nunique').clip(upper=2)
        ev['paired'] = ev.paired.astype(bool)
    return ev


def predictions(ds, ev, width, seed, root, arms):
    y = ev.y.to_numpy()
    guess = {a: np.full(len(y), -1, int) for a in arms}
    for h in range(4):
        take = ev.fold == h
        with np.load(root / f'{ds}_{h}_{seed}_w{width}.npz') as z:
            np.testing.assert_array_equal(z['person'], ev.person[take])
            np.testing.assert_array_equal(z['y'], y[take])
            np.testing.assert_array_equal(z['meta'], [h, 1, seed, width])
            for arm in arms:
                assert z[arm].shape == (take.sum(), len(LABELS[ds])) and np.isfinite(z[arm]).all()
                guess[arm][take] = z[arm].argmax(1)
    assert all((v >= 0).all() for v in guess.values())
    return guess


def score(ev, pred, k):
    people, idx = np.unique(ev.person, return_inverse=True)
    counts = np.bincount((idx*k+ev.y.to_numpy())*k+pred, minlength=len(people)*k*k).reshape(-1,k,k)
    n = counts.sum(2)
    assert (n > 0).all()
    f1 = 200 * np.diagonal(counts, axis1=1, axis2=2) / (n + counts.sum(1))
    recall = 100 * counts / n[:, :, None]
    return pd.Series(f1.mean(1), index=people), f1.mean(0), recall.mean(0)


def diagnose():
    original = pd.read_csv(HERE / 'results/performance/scores_person_seed.csv.gz')
    truth = original.set_index(['ds','width','seed','arm','person']).F1.sort_index()
    action, strata, paired = [], [], []
    for ds, labels in LABELS.items():
        ev = evaluation(ds)
        for width in (1, 2):
            for seed in SEEDS:
                guesses = predictions(ds, ev, width, seed, HERE/'runs/performance/outer', ARMS)
                for arm, pred in guesses.items():
                    person, f1, recall = score(ev, pred, len(labels))
                    key = (ds, width, seed, arm)
                    pd.testing.assert_series_equal(person, truth.loc[key], check_names=False, atol=1e-8, rtol=0)
                    for j, y in enumerate(labels):
                        action.append(dict(ds=ds, width=width, arm=arm, activity=y, F1=f1[j],
                                           **dict(zip(labels, recall[j]))))
                    if ds == 'AICOS':
                        correct = 100. * (ev.y == pred)
                        # Match trial IDs, not individual times. Phones can differ across pockets.
                        keys = ['person', 'trial', 'pocket']
                        records = ev.assign(hit=correct).groupby(keys + ['device']).hit.mean()
                        trials = records.groupby(level=keys).mean().unstack().dropna()
                        matched = trials.groupby(level='person').mean()
                        assert len(trials) == 25 and len(matched) == 5
                        both = ev.paired
                        paired.append(dict(width=width, arm=arm, people=len(matched), trials=len(trials),
                                           back_acc=matched.back.mean(), other_acc=matched.other.mean(),
                                           full_F1=person.mean(), dual_F1=score(ev[both], pred[both], 6)[0].mean()))
                        for col in ['pocket', 'seen_device', 'device_count', 'paired']:
                            for level, part in ev.groupby(col):
                                hit = correct.loc[part.index].groupby(part.person).mean()
                                strata.append(dict(width=width, arm=arm, group=col, level=str(level),
                                                   people=len(hit), windows=len(part), acc=hit.mean()))
    OUT.mkdir(exist_ok=True)
    per_class = pd.DataFrame(action).groupby(['ds','width','arm','activity']).mean()
    per_class.to_csv(OUT/'actions.csv', float_format='%.6f')
    by_group = pd.DataFrame(strata).groupby(['width','arm','group','level']).mean()
    by_group.to_csv(OUT/'aicos.csv', float_format='%.6f')
    pd.DataFrame(paired).groupby(['width','arm']).mean().to_csv(OUT/'aicos_matched.csv', float_format='%.6f')
    w = pd.read_csv(HERE.parent/'motion_kd/capacity/results/WISDM/recordings.csv').query('eligible')
    periods = w.pivot(index='person', columns='act', values='acc_ms').round()
    people = original.query("ds == 'WISDM' and arm in @ARMS").groupby(['width','person','arm']).F1.mean().unstack()
    assert periods.shape == (48, 5) and not periods.isna().any().any()
    people = people.join(periods.astype(int).add_suffix('_ms'), on='person')
    assert len(people) == 96 and not people.isna().any().any()
    people.to_csv(OUT/'wisdm_timing.csv', float_format='%.6f')


def sensor_summary():
    from perf3_run import vt as teachers
    rows = []
    for ds, names in LABELS.items():
        _, _, _, ev, x = teachers.load(ds)
        table = evaluation(ds)
        for col in ['person', 'y', 'fold']:
            np.testing.assert_array_equal(table[col], ev[col])
        a = x.numpy().astype(float)
        assert a.shape == (len(ev), 3, 100)
        # Ratio of energy in the window mean to total energy, invariant to scalar RMS normalization.
        fraction = (a.mean(axis=2)**2).sum(axis=1) / (a*a).sum(axis=1).mean(axis=1)
        assert np.all((fraction >= 0) & (fraction <= 1.000001))
        groups = table.assign(dc=fraction).groupby(['person','y']).dc.agg(['size','median']).reset_index()
        for y, group in groups.groupby('y'):
            rows.append(dict(ds=ds, activity=names[y], people=len(group), windows=group['size'].sum(),
                             min_windows=group['size'].min(), median_windows=group['size'].median(),
                             median_dc=group['median'].median()))
    pd.DataFrame(rows).to_csv(OUT/'signals.csv', index=False, float_format='%.6f')


if __name__ == '__main__':
    diagnose()
    sensor_summary()
