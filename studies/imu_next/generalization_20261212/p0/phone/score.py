"""Read-only wrt forecasts. Recompute P0 scores and paired reselection intervals."""
from phone_common import HERE, OLD, METHODS, SEEDS, FINAL, FOLDS, choose, np, pd
from sklearn.metrics import f1_score
from design import meta, DRAWS
from bootstrap import draws, score_weighted
from outer import grouped


def f1(truth, p, w=None):
    return 100*f1_score(truth,p,labels=range(15),average='macro',zero_division=0,sample_weight=w)


def main():
    dev,test = meta('dev'),meta('locked')
    people,w = draws(dev)
    w = w[:DRAWS+1]
    choices = pd.read_csv(HERE/'choices.csv').set_index('outer')
    with np.load(HERE/'inner.npz') as z:
        for name,values in [('record',dev.record),('methods',METHODS),('seeds',SEEDS)]:
            np.testing.assert_array_equal(z[name],values)
        pred = z['pred']
    route = np.zeros((5,len(w),4),int)
    route[:,:,1:] = np.arange(3)
    stability = []
    for f in FOLDS:
        valid = dev.fold.ne(f).to_numpy()
        y = np.repeat(dev.class_id.to_numpy()[valid],3)
        pi = np.repeat(np.searchsorted(people,dev.person[valid]),3)
        p = pred[f][:,:,valid].reshape(3,len(SEEDS),-1)
        assert p.min()>=0 and (pred[f][:,:,~valid]==-1).all()
        # Historical D predicted edges only. The new inner fits must reproduce all of them.
        for g in FOLDS:
            if f==g:
                continue
            a,b = sorted((f,g))
            with np.load(OLD/'predictions'/f'subject_{a}_{b}.npz') as old:
                ix = old['idx']
                keep = dev.fold.to_numpy()[ix]==g
                np.testing.assert_array_equal(ix[keep],np.flatnonzero(dev.fold==g))
                np.testing.assert_array_equal(old['seeds'],SEEDS)
                np.testing.assert_array_equal(old['pred'][0][:,:,keep],pred[f][:,:,ix[keep],::2])
        scores,missing = score_weighted(y,pi,w,p)
        for i in [0,1]:
            for j in range(3):
                np.testing.assert_allclose(scores[i,j],[f1(y,r,w[i,pi]) for r in p[j]],atol=1e-9)
        means = scores.mean(2)
        np.testing.assert_allclose(means[0],choices.loc[f,list(METHODS)].astype(float))
        picked = np.array([choose(row) for row in means])
        route[f,:,0] = picked
        assert METHODS[picked[0]]==choices.loc[f,'winner']
        freq = np.bincount(picked[1:],minlength=3)
        stability.append(dict(outer=f,selected=METHODS[picked[0]],same=int(freq[picked[0]]),
                              **dict(zip(METHODS,freq)),missing_classes_draws=(missing[1:]>0).sum()))
    pd.DataFrame(stability).to_csv(HERE/'stability.csv',index=False)
    with np.load(HERE/'outer.npz') as z:
        for name,values in [('record',test.record),('methods',METHODS),('seeds',FINAL)]:
            np.testing.assert_array_equal(z[name],values)
        outer,sel = z['pred'],z['selected']
    missing = np.zeros(len(test),bool)
    for f in FOLDS:
        mask = test.fold.to_numpy()==f
        missing[mask] = ~test.class_id[mask].isin(dev.class_id[dev.fold!=f])
        np.testing.assert_array_equal(sel[:,mask],outer[route[f,0,0]][:,mask])
    truth = test.class_id.to_numpy()
    assert (sel[:,missing] != truth[missing,None]).all()
    print('Unsupported',test.person[missing].nunique(),'people',missing.sum(),'records')
    scores,absent = grouped(test,outer,people,w,route)
    boot = scores[1]
    y = np.repeat(truth,3)
    pi = np.repeat(np.searchsorted(people,test.person),3)
    for i in (1,2,19):
        pred_i = np.stack([outer[route[f,i,0],:,j] for j,f in enumerate(test.fold)],axis=1)
        np.testing.assert_allclose(boot[i,0],np.mean([f1(y,r.ravel(),w[i,pi]) for r in pred_i]))
    rows, per_seed, per_user = [],[],[]
    for k,(key,p) in enumerate(zip(('nested',*METHODS),[sel,*outer])):
        by_s = np.array([f1(y,r.ravel()) for r in p])
        np.testing.assert_allclose(by_s.mean(),boot[0,k],atol=1e-9)
        hits = (p==truth[:,None])
        lo,hi = np.percentile(boot[1:,k],[2.5,97.5])
        rows.append(dict(method=key,macro_f1=by_s.mean(),seed_sd=by_s.std(ddof=1),
                         accuracy=100*hits.mean(),p025=lo,p975=hi,draws_missing=(absent[1:]>0).sum()))
        for seed,s,h in zip(FINAL,by_s,hits):
            per_seed.append(dict(method=key,seed=seed,macro_f1=s,accuracy=100*h.mean()))
        for person,group in test.groupby('person'):
            ix = group.index.to_numpy()
            per_user.append(dict(method=key,person=person,fold=group.fold.iloc[0],records=len(ix),
                                 unsupported=3*missing[ix].sum(),accuracy=100*hits[:,ix].mean()))
    for name,data in [('scores',rows),('seeds',per_seed),('people',per_user)]:
        pd.DataFrame(data).to_csv(HERE/(name+'.csv'),index=False)
    print(pd.DataFrame(rows).round(4).to_string(index=False))
    # Descriptive comparisons only. Link both selection procedures on the same person draws.
    with np.load(OLD/'resampling.npz') as z:
        np.testing.assert_array_equal(z['weights'][:len(w)],w)
        np.testing.assert_array_equal(z['people'],people)
        np.testing.assert_array_equal(z['panels'][1:],FOLDS)
        np.testing.assert_array_equal(z['methods'],METHODS)
        names = ['trees128/all/'+v for v in ['A0','A83','D']]
        refs = z['selected'][1:,:len(w)][:,:,[z['policies'].tolist().index(n) for n in names]]
        assert refs.min()>=0 and refs.max()<3
    ref_scores = grouped(test,outer,people,w,refs)[0][1]
    old = pd.read_csv(OLD/'outer_scores.csv').query("regime=='unseen'").set_index('policy')
    pairs = []
    for i,name in enumerate(names):
        delta = boot[:,0]-ref_scores[:,i]
        lo,hi = np.percentile(delta[1:],[2.5,97.5])
        np.testing.assert_allclose([ref_scores[0,i],*np.percentile(ref_scores[1:,i],[2.5,97.5])],
                                   old.loc[name,['f1','reselect_p025','reselect_p975']].astype(float))
        pairs.append(dict(reference=name,reference_f1=ref_scores[0,i],nested_minus_ref=delta[0],
                          p025=lo,p975=hi,changed_folds=(refs[:,0,i]!=route[:,0,0]).sum()))
    pd.DataFrame(pairs).to_csv(HERE/'paired.csv',index=False)
    print(pd.DataFrame(pairs).round(4).to_string(index=False))


if __name__=='__main__':
    main()
