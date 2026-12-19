"""Score archived predictions independently and locate participant reversals. No fitting."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

W = Path(__file__).resolve().parent
sys.path.insert(0, str(W.parents[1]/'evidence_review'))
from checks import rescored, dev, us

details, stress = [], []
for ds, d, k, drop in [('phone',dev,15,[9,13]), ('usc',us,12,[7,8])]:
    z = np.load(W/(ds+'.npz'))
    old = np.load(W.parent/'paired'/(ds+'.npz'))
    assert set(z['methods']) == {'center','rms'}
    np.testing.assert_array_equal(z['record'], d.record)
    for block in z['roles']:
        np.testing.assert_array_equal(np.sort(block.ravel()),np.arange(len(d)))
        for field in ['person','class_id']:
            assert (np.ptp(d[field].to_numpy()[block],axis=1)==0).all()
    wide = z['pred']
    base = old['pred'][:,:,:2,:,0][:,:,::-1]
    u = d.person.to_numpy()
    if ds=='phone':
        saved = np.load(W.parent/'paired/routes.npz')
        np.testing.assert_array_equal(saved['people'],np.unique(u))
        w = saved['weights']
    else:
        w = np.vstack([np.ones(14),np.random.default_rng(14459).multinomial(14,[1/14]*14,2000)])
    expected = pd.read_csv(W/'tests.csv').query('group==@ds')
    def contrast(f):
        return f[...,0,1]-f[...,0,0]-f[...,1,1]+f[...,1,0]
    h, h0 = [contrast(rescored(d,p,k,w)[0].mean((1,2))) for p in (wide,base)]
    effects = np.stack([h,h-h0],axis=1)
    radius = np.quantile(abs(effects[1:]-effects[0]).max(1),.95)
    np.testing.assert_allclose(expected[['estimate','joint_lo','joint_hi']],
                               np.stack([effects[0],effects[0]-radius,effects[0]+radius],axis=1))
    y = d.class_id.to_numpy()[:,None]
    actual = 100*contrast((wide==y).astype(float).mean((0,1)).transpose(2,3,0,1))
    personal = pd.read_csv(W/'people.csv').query("dataset==@ds and view=='wide'").set_index('person')
    np.testing.assert_allclose(personal.H,pd.Series(actual.mean(1)).groupby(u).mean(),atol=1e-9)
    labels = pd.read_csv(W.parent/'paired/classes.csv').query('dataset==@ds').set_index('class_id').label
    for (who,c),ix in d.groupby(['person','class_id']).indices.items():
        details.append([ds,who,labels[c],len(ix),actual[ix].mean(),actual[ix].sum()/(2*(u==who).sum())])
    ref = pd.read_csv(W/'classes.csv').query("dataset==@ds and view=='wide'")
    for omit in [[],drop]:
        keep = ~np.isin(y[:,0],omit)
        classes = np.setdiff1d(np.arange(k),omit)
        truth = y[keep].repeat(2)
        pieces = [100*f1_score(truth,q,labels=classes,average=None,zero_division=0)
                  for q in wide[...,keep,:].reshape(-1,len(truth))]
        f = np.array(pieces).reshape(2,len(z['seeds']),2,2,-1).mean((0,1))
        by_class = contrast(f.transpose(2,0,1))
        if not omit:
            np.testing.assert_allclose(ref.H,by_class,atol=1e-8)
        individual = pd.Series(actual[keep].mean(1)).groupby(u[keep]).mean().round(9)
        stress.append([ds,' + '.join(labels.loc[omit]) or 'none',len(individual),by_class.mean(),
                       (individual<0).sum(),(individual==0).sum(),(individual>0).sum()])
    print(ds, 'paired resampling, class F1, per-person accuracy and roles agree')
pd.DataFrame(details,columns='dataset person activity recordings H contribution'.split()).to_csv(W/'person_activity.csv',index=False)
out = pd.DataFrame(stress,columns='dataset omitted people H neg tie pos'.split())
print(out.to_string(index=False))
out.to_csv(W/'stress.csv',index=False)
