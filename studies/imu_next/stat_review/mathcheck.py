"""Recompute from hard votes. No imports of experiment scoring functions."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

P=Path(__file__).resolve().parent
M=P.parent/'partial_choice_20261212'
G=P.parent/'generalization_20261212'
F=G/'fihi'
A=G/'p1'
B=G/'p0'
records=pd.read_csv(M/'records.csv')
dev,test=[records.query('part==@s').reset_index(drop=True) for s in ('dev','locked')]
fi=pd.read_csv(F/'records.csv')
reports=[]


def weights(d,seed):
    rng=np.random.default_rng(seed)
    people=d.groupby('person',sort=True).size()
    folds=d.groupby('person').fold.first().to_numpy() if 'fold' in d else np.zeros(len(people))
    w=np.zeros((2001,len(people)))
    w[0]=1
    for k in np.unique(folds):
        mask=folds==k
        n=mask.sum()
        w[1:,mask]=rng.multinomial(n,np.ones(n)/n,2000)
    assert np.all(w.sum(1)==len(people))
    return w


def person(d):
    return np.unique(d.person,return_inverse=True)[1].reshape(-1)


def counts(d,p,k):
    assert p.shape[-2]==len(d) and p.min()>=0 and p.max()<k
    # TP, denominator (true + predicted). Pool within person, never average fold F1.
    y=np.repeat(d.class_id.to_numpy(),p.shape[-1])
    ix=np.repeat(person(d),p.shape[-1])
    hist=[]
    for v in p.reshape(-1,len(y)):
        cm=np.bincount(ix*k*k+y*k+v,minlength=d.person.nunique()*k*k).reshape(-1,k,k)
        hist.append(np.stack([cm.diagonal(axis1=1,axis2=2),cm.sum(1)+cm.sum(2)],axis=-1))
    h=np.array(hist).transpose(1,0,2,3)
    return h.reshape((len(h),)+p.shape[:-2]+(k,2))


def metric(h):
    return (200*h[...,0]/np.maximum(h[...,1],1)).mean(-1)


def pool(h,w):
    return (w@h.reshape(len(h),-1)).reshape((len(w),)+h.shape[1:])


def score(d,p,w,k=15):
    h=counts(d,p,k)
    parts=[metric(pool(h,ww)) for ww in np.array_split(w,20)]
    f=np.concatenate(parts)
    y=np.repeat(d.class_id.to_numpy(),p.shape[-1])
    for i in [0,len(w)-1]:
        first=p.reshape(-1,len(y))[0]
        ref=100*f1_score(y,first,labels=range(k),average='macro',zero_division=0,
                         sample_weight=np.repeat(w[i,person(d)],p.shape[-1]))
        np.testing.assert_allclose(f[i].flat[0],ref,atol=1e-9)
    return f


def interval(y):
    return np.percentile(y[1:],[2.5,97.5],axis=0)


def family(names,values,ref=None,scaled=False):
    v=np.column_stack(values)
    dif=v[1:]-v[0]
    sd=dif.std(0,ddof=1)
    scale=sd if scaled else np.ones(v.shape[1])
    radius=np.quantile((np.abs(dif)/scale).max(1),.95)*scale
    mat=np.column_stack([v[0],interval(v).T,v[0]-radius,v[0]+radius])
    if ref is not None:
        np.testing.assert_allclose(mat,ref,rtol=0,atol=1e-6)
    for name,row,s in zip(names,mat,sd):
        reports.append([name,*row,s,ref is not None])
    print(names,np.round(mat,3).tolist(),flush=True)
    return mat


def load(path,d):
    with np.load(path) as z:
        if 'record' in z: np.testing.assert_array_equal(d.record,z['record'])
        return z['pred']


def headroom(key,f):
    # f [draw, method, BA/BB, pre/post], ratios of pooled mean scores.
    h=100-f[:,:,:,0]
    r=(f[:,:,:,1]-f[:,:,:,0])/h
    assert np.all(h>0)
    pieces=[]
    for i,name in enumerate(['BA','BB']):
        a=(h[:,0,i]-h[:,1,i])*r[:,:,i].mean(1)
        b=(r[:,0,i]-r[:,1,i])*h[:,:,i].mean(1)
        g=f[:,0,i]-f[:,1,i]
        np.testing.assert_allclose(a+b,g[:,1]-g[:,0],atol=1e-10)
        pieces.append(np.stack([a,b,a+b],axis=1))
        detail.append([key,name,*h[0,:,i],*(100*r[0,:,i]),a[0],b[0],a[0]+b[0]])
    net=pieces[0]-pieces[1]
    for i,label in enumerate(['initial','fraction','S']):
        parts.append([key,label,net[0,i],*interval(net[:,i])])
    return net[:,2]


def diagnose(w,wf):
    z=np.load(M/'diagnostics'/'crossed_trees128.npz')
    np.testing.assert_array_equal(z['cells'],['AA','AB','BA','BB'])
    np.testing.assert_array_equal(z['levels'][[0,3]],[0,83])
    p=z['pred'][:,:,:,:,[0,3]]
    ph=score(dev,p,w).mean((1,2))
    gap=ph[:,0]-ph[:,1]
    aa,ab,ba,bb=(gap[:,:,1]-gap[:,:,0]).T
    g=pd.read_csv(M/'gap_changes.csv').query("mode=='trees128' and unit=='native' and ref=='common_g' and h==83").set_index('contrast')
    cols=['p025','p975','simultaneous_low','simultaneous_high']
    family(['phone_A','phone_E'],[aa,aa-bb],g.loc[['A','excess'],['difference']+cols].values)
    c=pd.read_csv(M/'diagnostics'/'crossed_contrasts.csv').query("mode=='trees128' and metric=='macro_f1'").set_index('contrast')
    family(['phone_S','phone_SA','phone_interaction'],[ba-bb,aa-ab,aa-ab-ba+bb],
           c.loc[['B_motion','A_motion','interaction'],['estimate']+cols].values)
    s=headroom('phone',ph[:,:,2:])
    zf=np.load(F/'movement.npz')
    np.testing.assert_array_equal(zf['roles'],['AA','BB','BA'])
    fm=score(fi,zf['pred'].transpose(1,0,2,3,4,5),wf,20).mean(-1)
    g=fm[:,0]-fm[:,1]
    a,b,c=(g[:,:,1]-g[:,:,0]).T
    fref=pd.read_csv(F/'move_effects.csv').query("metric=='macro_f1'").set_index('contrast')
    family(['FiHi_A','FiHi_E','FiHi_S'],[a,a-b,c-b],fref.loc[['AA_move','net','fixed_B'],
            ['change','lo','hi','simultaneous_lo','simultaneous_hi']].values)
    sf=headroom('FiHi',fm[:,:,[2,1]])
    refs=pd.read_csv(B/'cross/results.csv').set_index('dataset')
    paired=[]
    for name,d,wt,k in [('phone',dev,w,15),('fihi',fi,wf,20)]:
        svc=load(B/'cross'/(name+'.npz'),d)
        x=headroom(name+'_SVC',score(d,svc,wt,k).mean(1))
        np.testing.assert_allclose([x[0],*interval(x)],refs.loc[name,['S','p025','p975']].values,atol=1e-7)
        diff=(s if name=='phone' else sf)-x
        np.testing.assert_allclose(diff[0],refs.loc[name,'forest_replayed']-refs.loc[name,'S'],atol=1e-7)
        paired.append([name,diff[0],*interval(diff)])
    pd.DataFrame(paired,columns='dataset trees_minus_SVC lo hi'.split()).to_csv(P/'model_difference.csv',index=False)
    return s,np.take(z['sources'][:,2:,:,:,1],[0,3],axis=2)


def contribution(mid,w):
    avg=0
    for k in range(15):
        keep=dev.class_id.to_numpy()==k
        weights_k=w[:,person(dev)[keep]]
        avg=avg+np.einsum('sn,ijhn->sijh',weights_k,mid[...,keep])/np.maximum(1,weights_k.sum(1))[:,None,None,None]/15
    return np.diff(avg[:,:,0],axis=2)[:,:,0]-np.diff(avg[:,:,1],axis=2)[:,:,0]


def expanded(w,s,center):
    z=np.load(A/'diagnostic.npz')
    np.testing.assert_array_equal(z['record'],dev.record)
    pred=z['pred']
    sx=headroom('expanded',score(dev,pred,w).mean((1,2)))
    t=contribution(100*z['mid'].mean((0,1)),w)-contribution(center,w)
    q=load(A/'outer.npz',test)
    base=load(B/'phone/outer.npz',test)
    ext=load(B/'phone/coverage.npz',test)
    p=np.stack([q[0],ext,base[0],base[1],q[1]])
    f=score(test,p,w).mean(-1)
    names=['gain_native','gain_g','real_minus_permuted_g','change_S','change_T_native','change_T_g']
    v=[f[:,0]-f[:,2],f[:,1]-f[:,3],f[:,1]-f[:,4],sx-s,*t.T]
    ref=pd.read_csv(A/'results.csv').set_index('name').loc[names,['value','lo','hi','sim_lo','sim_hi']]
    family(names,v,ref.values)
    family(['scaled_'+n for n in names],v,scaled=True)
    for tag,d in [('dev',dev),('test',test)]:
        support=w@pd.crosstab(d.person,d.class_id).to_numpy()
        missing=(support==0).any(1)
        print(tag,'missing',missing.sum(),(support==0).sum(0))
        for name,col in zip(names,v):
            if (tag=='dev')==(name.startswith('change')):
                missing_rows.append([tag,name,col[0],col[1:][missing[1:]].mean(),col[1:][~missing[1:]].mean()])


def reverse(w):
    z=load(P/'reverse.npz',dev)
    f=score(dev,z,w)
    u=f.mean((1,2))
    h=(u[:,0,1]-u[:,1,1])-(u[:,0,0]-u[:,1,0])
    summaries=counts(dev,z,15)
    totals=summaries.sum(0)
    def contrast(values):
        a=values.mean((0,1))
        return (a[0,1]-a[1,1])-(a[0,0]-a[1,0])
    contributions=contrast(200*totals[...,0]/np.maximum(1,totals[...,1]))
    np.testing.assert_allclose(contributions.mean(-1),h[0],atol=1e-9)
    loo=np.stack([contrast(metric(totals-x)) for x in summaries])
    labels=dev.groupby('class_id').label.first()
    names=['natural84','shift83','natural168']
    pd.DataFrame(contributions.T,index=labels,columns=names).to_csv(P/'reverse_classes.csv')
    pd.DataFrame(loo,index=np.unique(dev.person),columns=names).rename_axis('omit').to_csv(P/'reverse_omit.csv')
    seed=f.mean(1)
    hs=seed[:,:,0,1]-seed[:,:,1,1]-seed[:,:,0,0]+seed[:,:,1,0]
    np.testing.assert_allclose(hs.mean(1),h,atol=1e-9)
    rows=[]
    for j,n in enumerate(names):
        rows.append([n,*u[0,:,0,j],*u[0,:,1,j],h[0,j],*interval(h[:,j])])
    pd.DataFrame(rows,columns='condition other_native other_g own_native own_g H lo hi'.split()).to_csv(P/'reverse_cells.csv',index=False)
    family(['shift_minus_84','wide_minus_84'],[h[:,1]-h[:,0],h[:,2]-h[:,0]])
    pd.DataFrame(hs[0],index=np.arange(101,141),columns=['natural84','shift83','natural168']).to_csv(P/'reverse_seeds.csv')


if __name__=='__main__':
    detail,parts,missing_rows=[],[],[]
    w=weights(dev,2718)
    np.testing.assert_array_equal(w,weights(test,2718))
    s,center=diagnose(w,weights(fi,14459))
    expanded(w,s,center)
    reverse(w)
    for name,rows,cols in [
        ('intervals',reports,'contrast value lo hi joint_lo joint_hi sd matched_archive'),
        ('headroom',detail,'analysis source first_room second_room first_closed_pct second_closed_pct initial fraction total'),
        ('components',parts,'analysis term estimate lo hi'),
        ('missing',missing_rows,'set metric original mean_missing mean_complete')]:
        pd.DataFrame(rows,columns=cols.split()).to_csv(P/(name+'.csv'),index=False)
