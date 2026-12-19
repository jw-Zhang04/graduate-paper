"""Development-only natural-width SVM check. No tuning or outer test access."""
import os
import sys
from pathlib import Path

for var in ('MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[var] = '1'

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVC

HERE = Path(__file__).resolve().parent
OLD = HERE.parents[2] / 'partial_choice_20261212'
sys.path.insert(0, str(OLD))
from design import plan, meta, layout
from prepare import summarize, window_values, feature_function, G

WIDTHS = [84, 168]
METHODS = ['native', 'common_g']


def assign():
    d = meta('dev')[['record', 'person', 'fold', 'class_id', 'group', 'platform']].copy()
    assert len(d) == d.record.nunique() == 582 and d.person.nunique() == 50
    assert set(d.fold) == set(range(5)) and d.groupby('person').fold.nunique().max() == 1
    assert d.groupby('group')[['person', 'class_id']].nunique().max().max() == 1
    slots = plan(d)
    previous = pd.read_csv(OLD / 'roles.csv')
    for direction, r in np.ndindex(2, 3):
        roles = slots[direction, r]
        old = previous[(previous.direction == direction) & (previous['round'] == r)]
        np.testing.assert_array_equal(old[['A', 'B', 'C']], d.record.to_numpy()[roles])
        d[f'roles_{direction}_{r}'] = np.array(list('ABC'))[np.argsort(roles.ravel()) % 3]
    # Fold f is the sole held-person evaluation fold for every recording of a user.
    # Save folded ownership and controlled diagnostic roles before reading sensors.
    dst = HERE / 'assignments.csv'
    if not dst.exists():
        d.to_csv(dst, index=False)
    pd.testing.assert_frame_equal(pd.read_csv(dst), d)
    return d, slots


def extract(cache, d):
    folder = cache / OLD.name
    m = pd.read_csv(folder / 'manifest.csv')
    m = m[m.part == 'dev'].reset_index(drop=True)
    pd.testing.assert_frame_equal(m[d.columns[:6]], d.iloc[:, :6])
    assert m.groupby('person').uid.nunique().max() == m.groupby('uid').person.nunique().max() == 1
    assert m.sort_values('timestamp').groupby('person').timestamp.diff().min() >= 600
    feats = feature_function(cache)
    acc = np.empty((582, 2, 3, 66), np.float32)
    audio = np.empty((2, 582, 3, 52), np.float32)
    for i, row in enumerate(m.itertuples()):
        stem = folder / 'raw' / f'{row.person:02}_{int(row.timestamp)}'
        raw = np.loadtxt(str(stem) + '_acc.dat')
        a = pd.read_csv(str(stem) + '_audio.dat', header=None).dropna(axis=1, how='all').to_numpy()
        assert len(a) >= 257 and a.shape[1] == 13 and raw.shape[1] == 4
        for slot in range(3):
            f = pd.DataFrame(window_values(raw, slot), columns=['X', 'Y', 'Z'])
            acc[i, 0, slot] = feats(f, 0, 80).iloc[0]
            acc[i, 1, slot] = feats(f / G, 0, 80).iloc[0] if row.platform == 'android' else acc[i, 0, slot]
            for j, start in enumerate(((0, 87, 173)[slot], (0, 45, 89)[slot])):
                audio[j, i, slot] = summarize(a[start:start+WIDTHS[j]])
    with np.load(folder / 'dev.npz') as z, np.load(folder / 'width' / 'dev.npz') as w:
        for data in (z, w):
            np.testing.assert_array_equal(data['record'], d.record)
        np.testing.assert_array_equal(w['lengths'][:2], WIDTHS)
        np.testing.assert_array_equal(z['acc'][:, :2], acc)
        np.testing.assert_array_equal(w['audio'][:2], audio)
        np.testing.assert_array_equal(z['latitude'], m.latitude.to_numpy(np.float32))
    x = np.empty((2, 2, 582, 3, 119), np.float32)
    x[..., :66] = acc.transpose(1, 0, 2, 3)
    x[..., 66:118] = audio[:, None]
    x[..., -1] = m.latitude.to_numpy()[:, None]
    assert np.isfinite(x).all()
    print('Development features re-extracted and matched.', flush=True)
    return x.reshape(2, 2, -1, 119)


def run(cache):
    d, roles = assign()
    x = extract(cache, d)
    y = np.repeat(d.class_id.to_numpy(), 3)
    who = np.repeat(d.person.to_numpy(), 3)
    log = []

    def fit(mode, k, train, test):
        assert not np.intersect1d(train, test).size
        overlap = len(np.intersect1d(train//3, test//3))
        common = len(np.intersect1d(who[train], who[test]))
        if mode == 'held':
            assert common == overlap == 0
        else:
            assert overlap == 194 and common == 50
            assert not np.intersect1d(train//3, test[len(test)//2:]//3).size
        out = np.empty((2, 2, len(test)), np.int8)
        for i, j in np.ndindex(2, 2):
            pipeline = make_pipeline(StandardScaler(), SVC(C=1., gamma='scale', class_weight='balanced'))
            data = x[i, j]
            pipeline.fit(data[train], y[train])
            assert pipeline[-1].fit_status_ == 0 and pipeline[0].n_samples_seen_ == len(train)
            np.testing.assert_allclose(pipeline[0].mean_, data[train].mean(axis=0, dtype=np.float64))
            out[i, j] = pipeline.predict(data[test])
            log.append([mode, k, WIDTHS[i], METHODS[j], len(train), len(test), common, overlap,
                        len(set(y[train])), len(set(y[test])-set(y[train])), len(pipeline[-1].support_)])
        return out

    held = np.full((2, 2, len(y)), -1, np.int8)
    fold = np.repeat(d.fold.to_numpy(), 3)
    for f in range(5):
        train = np.flatnonzero(fold != f)
        test = np.flatnonzero(fold == f)
        held[:, :, test] = fit('held', f, train, test)
    diag = np.full((2, 2, 2, 2, len(d), 2), -1, np.int8)
    for k, (direction, r) in enumerate(np.ndindex(2, 3)):
        train, a, b = layout(roles[direction, r])
        test = (3*np.r_[a, b][:, None] + [0, 2]).ravel()
        p = fit('diagnostic', k, train, test).reshape(2, 2, 2, -1, 2)
        for side, rows in enumerate((a, b)):
            dest = diag[side, direction]
            assert np.all(dest[:, :, rows] == -1)
            dest[:, :, rows] = p[:, :, side]
    assert held.min() >= 0 and diag.min() >= 0
    frame = pd.DataFrame(log, columns=['mode', 'turn', 'width', 'method', 'train_windows', 'test_windows',
                                        'shared_people', 'shared_recordings', 'train_classes',
                                        'test_classes_unseen', 'support_vectors'])
    frame.to_csv(HERE / 'fit_audit.csv', index=False)
    arrays = dict(held=held.reshape(2, 2, -1, 3), diagnostic=diag, record=d.record.to_numpy(),
                  widths=WIDTHS, methods=METHODS)
    path = HERE / 'predictions.npz'
    if path.exists():
        with np.load(path) as z:
            for key, v in arrays.items():
                np.testing.assert_array_equal(z[key], v)
    else:
        np.savez_compressed(path, **arrays)
    print('Model fits:', len(frame))


if __name__ == '__main__':
    run(Path(sys.argv[1]))
