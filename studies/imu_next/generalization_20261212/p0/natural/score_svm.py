"""Paired participant resampling of the archived natural-width predictions."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / 'partial_choice_20261212'))
from design import weights


def scores(d, pred, ids, w):
    # direction, width, method, recording, slot. Each direction pooled, then averaged.
    slots = pred.shape[-1]
    y = np.repeat(d.class_id.to_numpy(), slots)
    owner = np.searchsorted(ids, np.repeat(d.person.to_numpy(), slots))
    truth = np.bincount(owner*15+y, minlength=len(ids)*15).reshape(len(ids), 15)
    counts = w @ truth
    s = np.zeros((*pred.shape[:3], len(w)))
    accuracy = np.zeros(pred.shape[:3])
    for ix in np.ndindex(*pred.shape[:3]):
        p = pred[ix].ravel().astype(int)
        ok = y == p
        tp = np.bincount((owner*15+y)[ok], minlength=truth.size).reshape(truth.shape)
        guessed = np.bincount(owner*15+p, minlength=truth.size).reshape(truth.shape)
        s[ix] = (200*(w @ tp) / np.maximum(1, counts + w @ guessed)).mean(1)
        accuracy[ix] = ok.mean()*100
        for sample in [0, 1]:
            gold = 100*f1_score(y, p, average='macro', labels=np.arange(15), zero_division=0,
                                sample_weight=w[sample, owner])
            np.testing.assert_allclose(s[ix][sample], gold, atol=1.e-10)
    return s.mean(axis=0), accuracy.mean(axis=0), int(np.any(counts == 0, axis=1).sum())


def main():
    d = pd.read_csv(HERE / 'assignments.csv')
    ids, boot = weights(d)
    w = np.vstack((np.ones(len(ids), dtype=int), boot))
    with np.load(HERE / 'predictions.npz') as z:
        np.testing.assert_array_equal(z['record'], d.record)
        np.testing.assert_array_equal(z['widths'], [84, 168])
        np.testing.assert_array_equal(z['methods'], ['native', 'common_g'])
        held = z['held'][None]
        a, b = z['diagnostic']
    table, estimates = [], {}
    for view, pred in [('held_all', held), ('held_ends', held[..., [0, 2]]), ('same', a), ('other', b)]:
        f, acc, missing = scores(d, pred, ids, w)
        gaps = f[:, 0] - f[:, 1]
        for i, width in enumerate([84, 168]):
            table.append([view, width, 582*pred.shape[-1], f[i, 0, 0], f[i, 1, 0], gaps[i, 0],
                          acc[i, 0], acc[i, 1], missing])
        estimates[view] = gaps[1]-gaps[0]
    estimates['same_minus_other'] = estimates['same'] - estimates['other']
    res = pd.DataFrame(estimates)
    critical = np.quantile((res.iloc[1:] - res.iloc[0]).abs().max(axis=1), .95)
    effect = pd.DataFrame(dict(delta=res.iloc[0], simultaneous_low=res.iloc[0]-critical,
                               simultaneous_high=res.iloc[0]+critical))
    table = pd.DataFrame(table, columns=['view', 'width', 'windows_per_direction', 'native_f1', 'g_f1',
                                         'gap', 'native_accuracy', 'g_accuracy', 'boot_missing_class'])
    table.to_csv(HERE / 'scores.csv', index=False, float_format='%.10g')
    effect.to_csv(HERE / 'effects.csv', index_label='view', float_format='%.10g')
    print(table.round(4).to_string(index=False))
    print(effect.round(4).to_string())


if __name__ == '__main__':
    with threadpool_limits(1):
        main()
