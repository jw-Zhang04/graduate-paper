"""Post-hoc trace of the locked FiHi movement forests. No choice or outer data."""
from pathlib import Path

import numpy as np
import pandas as pd
from fit import CHECK, estimator, load

F = Path(__file__).resolve().parent
ROLES = ['AA', 'BB', 'BA']
METHODS = ['raw', 'center']


def trace(clf, train, labels, test, reference):
    # One A middle window per person and class. Both trial orders are identical
    # in person and class; each target has exactly one paired training row.
    n = len(train)
    assert np.all(np.bincount(labels) == 15) and n == 300 and not clf.bootstrap
    assert clf.class_weight == 'balanced'  # All 300 examples have equal weight.
    data = test.reshape(-1, train.shape[-1])
    target = np.tile(np.repeat(np.arange(n), 2), 6)
    leaves = clf.apply(np.concatenate([train, data]))
    # Give each tree its own block of leaf identifiers.
    k = leaves.shape[1]
    leaves += np.arange(k)*(leaves.max()+1)
    t, q = leaves[:n], leaves[n:]
    size = np.bincount(t.ravel(), minlength=leaves.max()+1)
    label = np.full(len(size), -1, dtype=int)
    label[t] = labels[:,None]
    assert (label[t] == labels[:,None]).all() and (size[q] > 0).all()
    # Pure leaves let us reproduce every class probability with integer votes.
    votes = label[q]
    keys = votes + 20*np.arange(len(data))[:,None]
    proba = np.bincount(keys.ravel(), minlength=len(data)*20).reshape(-1,20)/k
    np.testing.assert_array_equal(proba, clf.predict_proba(data))
    np.testing.assert_array_equal(proba.argmax(1), reference.ravel())
    truth = proba[np.arange(len(target)), labels[target]]
    same = (q == t[target])
    paired = (same/size[q]).mean(1)
    alone = (same & (size[q] == 1)).mean(1)
    assert (paired <= truth+1e-12).all() and (alone <= paired).all()
    # Only the paired A middle window can support the correct label from
    # this person. The other correct-label training rows are from other people.
    return np.stack([truth,paired,alone,truth-paired],axis=1).reshape(3,2,300,2,4)


def summarize(person, p, y, numeric):
    # Axes: person, source, method, position, component. All people have
    # all 20 classes in equal numbers. These are linear means, not F1.
    x = person.mean(axis=0)
    gap = x[:,0]-x[:,1]
    changes = gap[:,1]-gap[:,0]
    contrast = person[:,:,:,1]-person[:,:,:,0]
    contrast = contrast[:,:,0]-contrast[:,:,1]
    s = contrast[:,2]-contrast[:,1]
    np.testing.assert_allclose(s.mean(0), changes[2]-changes[1])
    np.testing.assert_allclose(s[:,0], s[:,1]+s[:,3])
    # Use both endpoints of each saved hard prediction, retaining trial pairing.
    hit = p == y[:,None]
    flip = []
    for a,b in [(~hit[:,:,0],hit[:,:,1]),(hit[:,:,0],~hit[:,:,1])]:
        v = (a & b).reshape(3,2,30,15,80).mean(axis=(2,4))*100
        flip.append((v[2,0]-v[2,1])-(v[1,0]-v[1,1]))
    s = np.column_stack([s,*flip,flip[0]-flip[1]])
    measures = numeric + ['wrong_to_right','right_to_wrong','recall']
    check = pd.read_csv(F/'move_effects.csv').query("contrast=='fixed_B' and metric=='accuracy'")
    np.testing.assert_allclose(s[:,-1].mean(), check.change.iloc[0], atol=1e-7)
    rows = pd.DataFrame(s, columns=measures)
    rows.insert(0,'person',np.arange(1,16))
    rows.to_csv(F/'trace_people.csv',index=False,float_format='%.12g')
    weights = np.random.default_rng(14459).multinomial(15,np.ones(15)/15,2000)
    lo,hi = np.quantile(weights@s/15, [.025,.975],axis=0)
    table = pd.DataFrame(dict(metric=measures,estimate=s.mean(0),p025=lo,p975=hi,
                              positive_people=(s>1e-10).sum(0),negative_people=(s<-1e-10).sum(0)))
    table.to_csv(F/'trace_contrasts.csv',index=False,float_format='%.12g')
    print(table.round(4).to_string(index=False))


def main():
    d, x, moved = load()
    keys = d[['person','class_id']].to_numpy()
    y = d.class_id.to_numpy()
    with np.load(F/'movement.npz') as z:
        for key, value in [('seeds',CHECK),('record',d.record),('trial',d.trial),
                           ('roles',ROLES),('representations',METHODS),
                           ('positions',['original','moved'])]:
            np.testing.assert_array_equal(z[key], value)
        p, donor = z['pred'], z['donor']
    parts = []
    person = np.zeros((15,3,2,2,4))
    total = 0
    for trial in (1,2):
        a,b = [np.flatnonzero(d.trial.to_numpy()==j) for j in (trial,3-trial)]
        np.testing.assert_array_equal(keys[a], keys[b])
        np.testing.assert_array_equal(donor[b], d.record.to_numpy()[a])
        assert len(np.unique(keys[a],axis=0)) == 300
        np.testing.assert_array_equal(keys[a],[(i,j) for i in range(1,16) for j in range(20)])
        for m, method in enumerate(METHODS):
            train = x[m,a,1]
            natural = x[m][:,::2]
            xx = np.stack([natural,moved[m]])
            cross = np.concatenate([xx[:,b,:,:32], xx[:,a,:,32:]],axis=-1)
            test = np.stack([xx[:,a],xx[:,b],cross])
            for s,seed in enumerate(CHECK):
                clf = estimator('leaf1',seed).fit(train,y[a])
                ref = np.stack([p[j,m,:,s][:,rows] for j,rows in enumerate([a,b,b])])
                vals = trace(clf,train,y[a],test,ref)
                total += ref.size
                means = 100*vals.mean(axis=(2,3))
                by_person = vals.reshape(3,2,15,20,2,4).mean(axis=(3,4))
                person[:,:,m] += by_person.transpose(2,0,1,3)*100/(2*len(CHECK))
                for r,role in enumerate(ROLES):
                    for h,pos in enumerate([0,299]):
                        parts.append([trial,method,seed,role,pos,*means[r,h]])
            print('trial',trial,method,'verified',total,flush=True)
    assert total == 432000
    numeric = ['truth','paired_middle','middle_alone','other_people']
    result = pd.DataFrame(parts,columns=['train_trial','method','seed','role','move']+numeric)
    avg = result.groupby(['role','move','method'])[numeric].mean()
    for r,role in enumerate(ROLES):
        for m,method in enumerate(METHODS):
            for j,pos in enumerate([0,299]):
                np.testing.assert_allclose(person[:,r,m,j].mean(0),avg.loc[(role,pos,method)])
    summarize(person,p,y,numeric)
    print(avg.round(4).to_string())
    for name,table in [('trace_seeds',result),('trace_means',avg.reset_index())]:
        path = F/(name+'.csv')
        if path.exists():
            pd.testing.assert_frame_equal(pd.read_csv(path),table,check_dtype=False,rtol=1e-10,atol=1e-10)
        else:
            table.to_csv(path,index=False,float_format='%.12g')


if __name__ == '__main__':
    main()
