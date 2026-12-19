"""Independently replay FiHi score routing, then check a small set of actual refits."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import f1_score

F = Path(__file__).resolve().parent
CACHE = F.parents[5] / 'data' / 'FiHi_v2'
METHODS = ['raw', 'center']
CRITERIA = ['A0', 'A299', 'B0', 'B299', 'D']
D = pd.read_csv(F/'records.csv')
Y = D.class_id.to_numpy()
PERSON = D.person.to_numpy()
TRIAL = D.trial.to_numpy()
KEYS = D[['person', 'class_id', 'trial']].to_numpy()
np.testing.assert_array_equal(KEYS, [(u,c,t) for u in range(1,16) for c in range(20) for t in (1,2)])


def predictions(name, seeds):
    with np.load(F/(name+'.npz')) as z:
        np.testing.assert_array_equal(z['seeds'], list(seeds))
        np.testing.assert_array_equal(z['record'], D.record)
        if name == 'movement':
            np.testing.assert_array_equal(z['donor'], np.arange(600) ^ 1)
            np.testing.assert_array_equal(z['roles'], ['AA', 'BB', 'BA'])
        else:
            np.testing.assert_array_equal(z['methods'], METHODS)
            np.testing.assert_array_equal(z['fold'], PERSON-1)
        if name == 'inner':
            np.testing.assert_array_equal(z['criteria'], CRITERIA)
        return z['pred']


def mean_f1(y, p):
    rows = p.reshape(len(p), -1)
    return 100*np.mean([f1_score(y, a, average='macro', labels=range(20),
                                 zero_division=0) for a in rows])


def check_movement(p):
    # Each participant contributes exactly four true windows per class.
    weights = np.vstack([np.ones(15), np.random.default_rng(14459).multinomial(
        15, np.ones(15)/15, 2000)])
    deltas = []
    for role in p:
        gaps = []
        for j in (0, 1):
            scores = []
            for model in role:
                pred = model[j].reshape(30, 15, 80)
                true = np.repeat(np.arange(20), 4)
                by_class = []
                for c in range(20):
                    called = (pred == c)
                    found = called[:, :, true == c].sum(2)
                    by_class.append(200*(weights @ found.T)/(60 + weights @ called.sum(2).T))
                scores.append(np.mean(by_class, axis=(0,2)))
            gaps.append(scores[0]-scores[1])
        deltas.append(gaps[1]-gaps[0])
    aa, bb, ba = deltas
    values = np.column_stack([aa, aa-bb, ba-bb])
    margin = np.quantile(abs(values[1:]-values[0]).max(1), .95)
    results = pd.read_csv(F/'move_effects.csv').query("metric == 'macro_f1'").set_index('contrast')
    for name, point in zip(['AA_move', 'net', 'fixed_B'], values[0]):
        actual = results.loc[name, ['change','simultaneous_lo','simultaneous_hi']].to_numpy(float)
        np.testing.assert_allclose(actual, [point, point-margin, point+margin], atol=1e-7, rtol=0)
        print(name, np.round([point, point-margin, point+margin], 4))


def check_choices(inner, outer):
    chosen = pd.read_csv(F/'choices.csv').set_index(['criterion','outer'])
    assert len(chosen) == 75 and chosen.index.is_unique
    final = pd.read_csv(F/'choice_scores.csv').set_index('criterion')
    routed = {}
    for i, rule in enumerate(CRITERIA):
        calls = np.full_like(outer[0], -1)
        for f in range(15):
            test = PERSON == f+1
            p = inner[i, :, f]
            assert np.all(p[:,:,test] == -1) and p[:,:,~test].min() >= 0
            scores = [mean_f1(np.repeat(Y[~test], 2), a[:,~test]) for a in p]
            row = chosen.loc[rule, f+1]
            np.testing.assert_allclose(scores, [row.raw_f1, row.center_f1], atol=1e-8, rtol=0)
            m = int(np.argmax(scores))
            assert row.selected == METHODS[m]
            calls[:,test] = outer[m][:,test]
        assert calls.min() >= 0
        routed[rule] = calls
    routed.update(zip(METHODS, outer))
    y = np.repeat(Y, 3)
    for rule, calls in routed.items():
        score = mean_f1(y, calls)
        accuracy = 100*np.mean(calls.reshape(30,-1) == y)
        np.testing.assert_allclose([score,accuracy], final.loc[rule,['macro_f1','accuracy']].to_numpy(float),
                                   atol=1e-7, rtol=0)
    print('75 inner choices and seven sets of outer scores verified')
    print('A0 and A299 different predictions:', np.count_nonzero(routed['A0'] != routed['A299']))


def replay(move, inner, outer):
    # First seed in each stage. Use explicit trial pairs and independent model calls.
    count = 0
    def train(seed, x, y):
        return ExtraTreesClassifier(n_estimators=128, criterion='entropy', class_weight='balanced',
                                    max_features='sqrt', random_state=seed, n_jobs=1).fit(x,y)
    with np.load(CACHE/'features.npz') as features:
        np.testing.assert_array_equal(features['keys'], KEYS)
        audio = features['sound']
        shifted = features['shift']
        for m, method in enumerate(METHODS):
            motion = features[method]
            x = np.concatenate([motion, audio], axis=-1)
            for trial in (1, 2):
                a = np.flatnonzero(TRIAL == trial)
                b = np.flatnonzero(TRIAL != trial)
                np.testing.assert_array_equal(KEYS[a,:2], KEYS[b,:2])
                clf = train(9701, x[a,1], Y[a])
                for r, (target, source) in enumerate([(a,a), (b,b), (b,a)]):
                    for j, context in enumerate([audio[source][:,::2], shifted[source]]):
                        inp = np.concatenate([motion[target][:,::2],context], axis=2)
                        pred = clf.predict(inp.reshape(-1,336)).reshape(-1,2)
                        np.testing.assert_array_equal(pred, move[r,m,j,0][target])
                        count += pred.size
                # Outer person 1, D validation person 2. Unseen trial in D is opposite.
                for held in (1,2):
                    rows = a[PERSON[a] > held]
                    assert len(rows) == (280 if held==1 else 260)
                    clf = train(9801, x[rows,1], Y[rows])
                    targets = [a[PERSON[a]>1],b[PERSON[b]>1]] if held==1 else [b[PERSON[b]==2]]
                    for q, target in enumerate(targets):
                        contexts = [audio[target][:,::2]]
                        if held == 1:
                            contexts.append(shifted[target])
                        for j, context in enumerate(contexts):
                            i = 2*q+j if held==1 else 4
                            inp = np.concatenate([motion[target][:,::2], context], axis=2)
                            pred = clf.predict(inp.reshape(-1,336)).reshape(-1,2)
                            np.testing.assert_array_equal(pred, inner[i,m,0,0][target])
                            count += pred.size
            train_rows = PERSON != 1
            clf = train(9901, x[train_rows].reshape(1680,336), np.repeat(Y[train_rows],3))
            pred = clf.predict(x[~train_rows].reshape(120,336))
            np.testing.assert_array_equal(pred, outer[m,0][~train_rows].ravel())
            count += pred.size
    print('14 first-seed fits reproduced, matching window predictions:', count)


if __name__ == '__main__':
    move = predictions('movement', range(9701,9731))
    check_movement(move)
    inner = predictions('inner', range(9801,9813))
    outer = predictions('outer', range(9901,9931))
    check_choices(inner, outer)
    replay(move, inner, outer)
