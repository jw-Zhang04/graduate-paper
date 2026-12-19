"""Only the missing wide-window cells, plus a first-seed replay of the stored reference."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import sys
import numpy as np
import sklearn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'reviewer_followup'))
import train

METHODS = ['rms', 'center']


def run(pool, ds):
    ref = np.load(HERE.parent / 'paired' / (ds + '.npz'))
    seeds = np.arange(101, 141) if ds == 'phone' else np.arange(7201, 7231)
    np.testing.assert_array_equal(ref['seeds'], seeds)
    np.testing.assert_array_equal(ref['methods'][:2], METHODS[::-1])
    if ds == 'usc':
        np.testing.assert_array_equal(train.us_seeds, seeds)
    for j, method in enumerate(METHODS):
        d, x, roles, sl, _ = train.design(ds, method, 1)
        old = train.design(ds, method, 0)[1]
        np.testing.assert_array_equal(d.record, ref['record'])
        np.testing.assert_array_equal(x[..., :sl.start], old[..., :sl.start])
        if ds == 'phone':
            np.testing.assert_array_equal(x[..., 118], old[..., 118])
        assert np.isfinite(x).all() and np.any(x[..., sl] != old[..., sl], axis=-1).all()
        for col in range(3):
            np.testing.assert_array_equal(np.sort(roles[:, :, col].ravel()), np.arange(len(d)))
        _, replay = train.intervene((ds, 'leaf5', method, 0, 0))
        np.testing.assert_array_equal(replay, ref['pred'][:, 0, 1-j])
    print(ds, 'reference replay and roles OK', flush=True)
    jobs = [(ds, 'leaf5', m, k, 1) for k in range(len(seeds)) for m in METHODS]
    out = np.full((2, len(seeds), 2, 2, len(d), 2), -1, np.int8)
    for i, ((_, _, method, k, _), block) in enumerate(pool.map(train.intervene, jobs), 1):
        out[:, k, METHODS.index(method)] = block[:, :, 0]
        if i % 20 == 0:
            print(ds, i, '/', len(jobs), flush=True)
    assert out.min() >= 0 and out.max() < d.class_id.nunique()
    np.savez_compressed(HERE / (ds + '.npz'), record=d.record, seeds=seeds, methods=METHODS,
                        pred=out, sklearn=sklearn.__version__, roles=roles)


if __name__ == '__main__':
    train.setup()
    with ProcessPoolExecutor(6, initializer=train.setup) as pool:
        for ds in ['phone', 'usc']:
            run(pool, ds)
