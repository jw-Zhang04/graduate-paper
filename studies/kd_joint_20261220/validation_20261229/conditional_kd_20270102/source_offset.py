"""Transfer one running-logit offset from inner held people, without reading outer logits."""
from source_trees import (D, OUT, DATA, N, vt, LABELS, INNER, inner_path, pairs_for, load_recipe, np, pd)


def offset(z, run, target):
    if (z.argmax(1)==run).sum()==target:
        return 0.
    margins = np.sort(np.delete(z,run,axis=1).max(1) - z[:,run])
    assert 0 < target < len(z) and margins[target-1] < margins[target]
    b = margins[target-1:target+1].mean()
    test = z.copy()
    test[:,run] += b
    assert (test.argmax(1)==run).sum()==target
    return b


def fit(ds,h,m):
    ev = pd.read_csv(OUT/f'{ds}_ev.csv.gz')
    run = LABELS[ds].index('run')
    l,p,y = [],[],[]
    people = set()
    for pair,fold in pairs_for(h):
        assert set((*pair,fold,h))==set(vt.FOLDS)
        v = ev[ev.fold==fold]
        assert people.isdisjoint(v.person)
        people.update(v.person)
        for seed in INNER:
            for label,records in [('LS',l),('Prior6',p)]:
                with np.load(inner_path(ds,pair,fold,m,seed,1,N,label,.1)) as f:
                    np.testing.assert_array_equal(f['meta'],[*pair,fold,m,seed,1,N])
                    np.testing.assert_array_equal(f['y'],v.y)
                    np.testing.assert_array_equal(f['person'],v.person)
                    records.append(f['z'].astype(float))
            y.append(v.y.values)
    assert people.isdisjoint(ev[ev.fold==h].person)
    assert people==set(ev[ev.fold!=h].person)
    z = np.concatenate(l)
    a,b,c = (int((x==run).sum()) for x in (z.argmax(1),np.concatenate(p).argmax(1),np.concatenate(y)))
    return [ds,h,len(people),len(z),a,b,c,offset(z,run,b),offset(z,run,c)]


if __name__=='__main__':
    lock = load_recipe()
    tab = pd.DataFrame([fit(ds,h,int(lock.loc[(ds,h),'use_extra'])) for ds in DATA for h in vt.FOLDS],
                       columns=['ds','fold','people','predictions','LS10','P6','truth','MatchP6','MatchTruth'])
    tab.to_csv(D/'offset_train.csv',index=False)
    print(tab.round(4).to_string(index=False))
