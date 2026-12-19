"""Referee's post-hoc check. Same windows and motion groups across all fusion methods."""
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
P = HERE.parents[1] / 'mean_recovery/paired'


def check(ds):
    mobile = ds == 'phone'
    d = (pd.read_csv(HERE.parents[1]/'partial_choice_20261212/records.csv').query("part=='dev'")
         if mobile else pd.read_csv(HERE.parents[1]/'generalization_20261212/usc/files.csv').query("part=='dev' and include==1"))
    z = np.load(P/(ds+'.npz'))
    np.testing.assert_array_equal(z['record'], d.record)
    np.testing.assert_array_equal(z['methods'][:3], ['center','rms','direction'])
    y = d.class_id.to_numpy()[:,None]
    motion = z['motion']==y
    masks = [~motion[:,:,0] & (motion[:,:,2]==valid) for valid in [True,False]]
    correct = z['pred'][:,:,:3]==y
    delta = correct[:,:,:,1].astype(float)-correct[:,:,:,0]
    people = d.groupby('person').indices
    fold = d.groupby('person').fold.first().to_numpy() if mobile else np.zeros(len(people))
    rng = np.random.default_rng(2718 if mobile else 14459)
    weights = np.ones((2001,len(people)))
    for f in np.unique(fold):
        n = sum(fold==f)
        weights[1:,fold==f] = rng.multinomial(n,np.ones(n)/n,2000)
    # Test how much of the observed A-B gap remains after subtracting the control A-B.
    ref = pd.read_csv(P/'tests.csv').set_index('group').loc[[ds+'_leaf5']].set_index('contrast')
    n = np.array([[m[:,:,ix].sum() for m in masks] for ix in people.values()])
    assert (weights@n).min()>0
    gains = np.stack([(delta*m[:,:,None,None]).sum((0,1,5)) for m in masks])
    vals = np.stack([gains[...,ix].sum(-1) for ix in people.values()])
    boot = np.einsum('bi,igmv->bgmv',weights,vals)*100/(weights@n)[:,:,None,None]
    gap = boot[:,0]-boot[:,1]
    same = (n>0).all(axis=1)
    individual = vals[same]*100/n[same,:,None,None]
    per = individual[:,0]-individual[:,1]
    out = []
    gap = np.concatenate([gap, np.diff(gap,axis=-1)],axis=-1)
    per = np.concatenate([per, np.diff(per,axis=-1)],axis=-1)
    for view,key in enumerate(['natural','shift','change']):
        np.testing.assert_allclose(gap[0,0,view],ref.loc['net_'+key,'estimate'])
        for m,control in enumerate(['rms','direction'], start=1):
            effect = gap[:,0,view]-gap[:,m,view]
            sign = per[:,0,view]-per[:,m,view]
            out.append([ds,key,control,gap[0,0,view],gap[0,m,view],(sign>1e-8).sum(),(sign<-1e-8).sum(),
                        same.sum(),np.median(sign),effect])
    # Four view-specific tests, then include direct high-minus-natural tests as a sensitivity check.
    t = np.column_stack([row[-1] for row in out])
    dev = np.abs(t[1:]-t[0])
    h = np.quantile(dev[:,:4].max(axis=1),.95)
    h6 = np.quantile(dev.max(axis=1),.95)
    return [r[:-1]+[v]+([v-h,v+h] if i<4 else [np.nan,np.nan])+[v-h6,v+h6]
            for i,(r,v) in enumerate(zip(out,t[0]))]


if __name__=='__main__':
    a = pd.DataFrame(check('phone')+check('usc'),
        columns='dataset view control center_AB control_AB positive negative comparable median interaction joint_lo joint_hi six_lo six_hi'.split())
    print(a.round(3).to_string(index=False))
    a.to_csv(HERE/'specificity.csv',index=False)
