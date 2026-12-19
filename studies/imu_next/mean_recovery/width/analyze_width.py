"""Paired H estimates for natural width expansion. No access to raw sensor caches."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / 'paired'
sys.path.insert(0, str(HERE.parent))
from explain import weights, score, person, dev, G, together, COLUMNS, interval
from mathcheck import counts


def signs(v):
    v = np.round(v, 9)
    return [(v < 0).sum(), (v == 0).sum(), (v > 0).sum()]


def matched(ds, d, z, w):
    """Post-hoc. Pair A with B within person, class, seed and side, for both methods."""
    y = d.class_id.to_numpy()[:, None]
    motion = z['motion'] == y
    miss = ~motion[:, :, 0]
    a, b = miss & motion[:, :, 2], miss & ~motion[:, :, 2]
    blocks = np.stack(list(d.groupby(['person', 'class_id']).indices.values()))
    assert blocks.shape == (len(d)//3, 3)
    owners = person(d)[blocks[:, 0]]

    def total(x):
        return x[:, :, blocks, :].sum((-1, -2))

    def by_user(x):
        return np.bincount(owners, weights=x.sum((0, 1)), minlength=w.shape[1])

    na, nb = total(a), total(b)
    pairs = by_user(na*nb)
    assert (w @ pairs).min() > 0
    keep = pairs > 0
    active = (na*nb) > 0
    hit = (z['pred'][:, :, :2] == y).astype(int)
    orig = pd.read_csv(OLD/'matched.csv').query('dataset==@ds').set_index('view')
    effects = {}
    for j, view in enumerate(['natural', 'shift']):
        delta = hit[:, :, :, 1, j] - hit[:, :, :, 0, j]
        gc, gr = [by_user(total(v*a)*nb - total(v*b)*na) for v in delta.transpose(2,0,1,3,4)]
        estimates = 100 * (w @ (gc-gr)) / (w @ pairs)
        effects[view] = estimates
        center, rms = 100*np.array([gc.sum(), gr.sum()])/pairs.sum()
        np.testing.assert_allclose(center, orig.loc[view, 'delta'])
        np.testing.assert_allclose(estimates[0], center-rms)
        support = [na[active].sum(), a.sum(), nb[active].sum(), b.sum()]
        np.testing.assert_array_equal(support, orig.loc[view, ['A_used','A_total','B_used','B_total']].to_numpy(float))
        v = delta[:, :, 0] - delta[:, :, 1]
        raw = 100*(v[a].mean()-v[b].mean())
        subset = 100*(total(v*a)[active].sum()/support[0]-total(v*b)[active].sum()/support[2])
        matches.append([ds,view,*support,int(pairs.sum()),raw,subset,center,rms,estimates[0],*signs((gc-gr)[keep])])
    effects['change'] = effects['shift'] - effects['natural']
    match_tests.extend(together(ds, effects))


def analyze(ds):
    phone = ds == 'phone'
    d = dev if phone else pd.read_csv(G/'usc/files.csv').query("include==1 and part=='dev'").drop(columns='fold').reset_index(drop=True)
    z = np.load(OLD/(ds+'.npz'))
    wide = np.load(HERE/(ds+'.npz'))
    for data in [z, wide]:
        np.testing.assert_array_equal(data['record'], d.record)
        np.testing.assert_array_equal(data['seeds'], np.arange(101,141) if phone else np.arange(7201,7231))
    np.testing.assert_array_equal(z['methods'][:3], ['center','rms','direction'])
    np.testing.assert_array_equal(wide['methods'], ['rms','center'])
    k = d.class_id.nunique()
    w = weights(d, 2718 if phone else 14459)
    ids = np.unique(d.person)
    users = person(d)
    y = d.class_id.to_numpy()[:,None]
    ref = pd.read_csv(OLD/'levels.csv').query('dataset==@ds and leaf==5').set_index(['view','method'])
    p = z['pred']
    results = {}
    for view, pred in [('natural',p[:,:,:2,:,0][:,:,::-1]), ('wide',wide['pred']), ('shift',p[:,:,:2,:,1][:,:,::-1])]:
        assert pred.shape == (2,len(z['seeds']),2,2,len(d),2)
        f = score(d,pred,w,k).mean((1,2))
        D = f[:,:,1]-f[:,:,0]
        h = D[:,0]-D[:,1]
        if view == 'shift':
            rms_high = D[:,0]
        for j,m in enumerate(['rms','center']):
            levels.append([ds,view,m,*f[0,j],D[0,j]])
            if view != 'wide':
                np.testing.assert_allclose(ref.loc[(view,m),'D'], D[0,j])
        cm = counts(d,pred,k)
        pooled = cm.sum(0)
        per_class = 200*pooled[...,0]/np.maximum(pooled[...,1],1)
        by_seed = (per_class[:,:,0,1]-per_class[:,:,0,0]-per_class[:,:,1,1]+per_class[:,:,1,0]).mean(0)
        np.testing.assert_allclose(by_seed.mean(),h[0],atol=1e-9)
        assert (pred == y).sum() == pooled[...,0].sum()
        acc = 100*cm[...,0].sum(-1)/np.bincount(users)[:,None,None,None,None]/2
        a = (acc[:,:,:,0,1]-acc[:,:,:,0,0]-acc[:,:,:,1,1]+acc[:,:,:,1,0]).mean(1)
        loo = []
        for block in cm:
            c = pooled-block
            v = (200*c[...,0]/np.maximum(c[...,1],1)).mean((0,1,4))
            loo.append(v[0,1]-v[0,0]-v[1,1]+v[1,0])
        results[view] = (h,a,by_seed,np.array(loo))
    results['wide_minus_natural'] = tuple(x-y for x,y in zip(results['wide'],results['natural']))
    primary = together(ds,{key:results[key][0] for key in ['wide','wide_minus_natural']})
    tests.extend(primary)
    for view,(h,a,b,loo) in results.items():
        first,last = [half.mean(1) for half in np.split(a,2,axis=1)]
        avg = a.mean(1)
        same = (np.sign(first.round(9))==np.sign(avg.round(9))) & (np.sign(last.round(9))==np.sign(avg.round(9)))
        summary.append([ds,view,h[0],*signs(avg),*signs(b.mean(0)),*signs(b.mean(1)),loo.min(),loo.max(),
                        int(((avg>1e-9)&same).sum()),int(((avg< -1e-9)&same).sum())])
        people.extend([ds,view,*row] for row in zip(ids,avg,first,last,loo))
        classes.extend([ds,view,i,m,m/k] for i,m in enumerate(b.mean(0)))
        seeds.extend([ds,view,s,v] for s,v in zip(z['seeds'],b.mean(1)))
    fr = score(d,p[:,:,2,:,1],w,k).mean((1,2))
    delta = fr[:,1]-fr[:,0]-rms_high
    residual.append([ds,delta[0],*interval(delta)])
    matched(ds,d,z,w)


if __name__ == '__main__':
    levels,tests,summary,people,classes,seeds = [],[],[],[],[],[]
    matches,match_tests,residual = [],[],[]
    for ds in ['phone','usc']:
        analyze(ds)
    for name,values,cols in [
        ('levels',levels,'dataset view method other own D'),
        ('tests',tests,COLUMNS), ('matched_tests',match_tests,COLUMNS),
        ('summary',summary,'dataset view H p_neg p_tie p_pos c_neg c_tie c_pos seed_neg seed_tie seed_pos omit_min omit_max stable_pos stable_neg'),
        ('people',people,'dataset view person H first last omit_H'),
        ('classes',classes,'dataset view class_id H contribution'),
        ('seeds',seeds,'dataset view seed H'),
        ('matched',matches,'dataset view A_used A_total B_used B_total pairs raw subset center rms interaction p_neg p_tie p_pos'),
        ('residual',residual,'dataset D_direction_minus_rms lo hi')]:
        df = pd.DataFrame(values, columns=cols.split() if isinstance(cols,str) else cols)
        if name in ['levels','summary','tests','matched_tests','matched','residual']:
            print(df.round(3).to_string(index=False))
        df.to_csv(HERE/(name+'.csv'),index=False)
