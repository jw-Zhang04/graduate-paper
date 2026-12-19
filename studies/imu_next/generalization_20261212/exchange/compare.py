"""Verify symmetric swaps and compare identical target windows across the two candidate fits."""
from pathlib import Path
from itertools import combinations
import numpy as np
import pandas as pd

Q=Path(__file__).resolve().parent
P=Q.parent
DRAWS=2000
ROLES=['provided','missing','provided_minus_missing']
ITEMS=['other_correct','own_correct','accuracy_change','lose_correct','gain_correct',
       'other_wrong_slot','own_wrong_slot','wrong_slot_change','remaining_errors_change']


def source(name):
    if name=='usc':
        d=pd.read_csv(P/'usc'/'files.csv').query('include==1')
    elif name=='utd':
        d=pd.read_csv(P/'sampling'/'events.csv')
    else:
        d=pd.read_csv(P/'fihi'/'records.csv')
        assert d.eligible.eq(1).all()
        return d
    return pd.concat([d[d.part=='dev'],d[d.part=='test']],ignore_index=True)


def audit(name):
    d=source(name)
    k=d.class_id.nunique()
    trial=d.trial.to_numpy()
    who=d.person.to_numpy()
    label=d.class_id.to_numpy()
    ntr=2 if name=='fihi' else 3
    users=np.unique(who[trial<=ntr],return_counts=True)
    eligible=users[0][users[1]==k*ntr]
    expected=np.array(list(combinations(eligible,2)))
    assert len(expected)=={'usc':55,'utd':28,'fihi':105}[name]
    assert not d.duplicated(['person','class_id','trial']).any()
    with np.load(Q/(name+'_plan.npz')) as z:
        np.testing.assert_array_equal(z['pairs'],expected)
        np.testing.assert_array_equal(z['seeds'],np.arange(10101,10125).reshape(12,2))
        np.testing.assert_array_equal(z['record'],d.record)
        tr,te,common,slot=[z[i] for i in ['train','test','common','slots']]
    assert (tr>=0).all() and tr.shape==(len(expected),12,2,2,k,3)
    assert slot.shape==(len(expected),12,2,k) and slot.dtype==np.bool_
    assert (slot[:,:,0]!=slot[:,:,1]).all()
    assert (label[tr]==np.arange(k)[None,None,None,None,:,None]).all()
    assert (trial[tr]==(np.arange(12)%ntr+1)[None,:,None,None,None,None]).all()
    assert (tr[:,:,:,0,:,:2]==tr[:,:,:,1,:,:2]).all()
    assert (np.sum(tr[:,:,:,0]!=tr[:,:,:,1],axis=-1)==slot).all()
    assert np.all(np.isin(common,eligible))
    assert (np.diff(np.sort(common,axis=-1),axis=-1)>0).all()
    assert (common[:,:,:,None]!=expected[:,None,None,:]).all()
    # Reconstruct both sides of the training and target lookup without reusing the fitter.
    valid=te>=0
    assert te.shape==(len(expected),12,2,k,2 if name=='usc' else 1)
    assert (valid[:,:,0]==valid[:,:,1]).all()
    assert (valid==valid[:,:1]).all()
    for side in range(2):
        other=1-side
        v=tr[:,:,:,side]
        present=who[v]
        assert (np.diff(np.sort(present,axis=-1),axis=-1)>0).all()
        assert not (present==expected[:,other,None,None,None,None]).any()
        assert ((present==expected[:,side,None,None,None,None]).any(-1)==slot).all()
        all_users=np.concatenate([common, np.broadcast_to(expected[:,None,side,None],common.shape[:2]+(1,))],axis=2)
        assert (np.sort(present.transpose(0,1,3,2,4).reshape(len(v),12,k,6),axis=-1)==
                np.sort(all_users,axis=-1)[:,:,None,:]).all()
        n=(present[:,:,:,:,:,None]==all_users[:,:,None,None,None,:]).sum((3,4))
        assert np.ptp(n,axis=-1).max()<=1
        if name=='utd':
            for part in [present[:,:,:,:21],present[:,:,:,21:]]:
                n=(part[...,None]==all_users[:,:,None,None,None,:]).sum((3,4))
                assert np.ptp(n,axis=-1).max()<=1
        x=te[:,:,side]
        mask=valid[:,:,side]
        assert (who[x][mask]==np.broadcast_to(expected[:,side,None,None,None],x.shape)[mask]).all()
        assert (label[x][mask]==np.broadcast_to(np.arange(k)[None,None,:,None],x.shape)[mask]).all()
        after=np.array([4,5] if name=='usc' else [4])
        if name=='fihi': after=(2-np.arange(12)%2)[None,:,None,None]
        assert (trial[x][mask]==np.broadcast_to(after,x.shape)[mask]).all()
    # For every participant pair only real common classes of the target trial are used.
    for j,(a,b) in enumerate(expected):
        if name=='utd':
            shared=np.intersect1d(label[(trial==4)&(who==a)],label[(trial==4)&(who==b)])
            np.testing.assert_array_equal(np.flatnonzero(valid[j,0,0,:,0]),shared)
        else: assert valid[j].all()
    with np.load(Q/(name+'_pred.npz')) as z:
        np.testing.assert_array_equal(z['pairs'],expected)
        np.testing.assert_array_equal(z['record'],d.record)
        np.testing.assert_array_equal(z['seeds'],np.arange(10101,10125).reshape(12,2))
        p=z['pred']
    assert p.shape==te.shape[:2]+(2,2)+te.shape[2:]+(3,)
    assert (p>=-1).all() and (p<k).all() and ((p>=0)==valid[:,:,None,None,:,:,:,None]).all()
    return eligible,expected,slot,valid,p,ntr


def summarize(name,pairs,slot,valid,p):
    out=[]
    k=slot.shape[-1]
    truth=np.arange(k)[None,None,None,:,None,None]
    for side in range(2):
        own=p[:,:,:,side,side]
        other=p[:,:,:,1-side,side]
        a=own==truth
        b=other==truth
        voted=[np.take_along_axis(slot[:,:,:,:,None,None],z,axis=3)&(z!=truth) for z in [own,other]]
        for j,flag in enumerate((True,False)):
            mask=(slot==flag)[:,:,:,:,None,None]&valid[:,:,side,None,:,:,None]
            assert np.array_equal(mask.sum(2),valid[:,:,side,:,:,None].astype(int))
            denom=3*mask.sum(axis=(2,3,4,5))
            def rate(y): return 100*(mask&y).sum(axis=(2,3,4,5))/denom
            gain,loss=rate(a&~b),rate(b&~a)
            x,y=rate(b),rate(a)
            np.testing.assert_allclose(y-x,gain-loss,atol=1e-10)
            h,g=rate(voted[1]),rate(voted[0])
            rest=rate(~a&~voted[0])-rate(~b&~voted[1])
            np.testing.assert_allclose(y-x+g-h+rest,0,atol=1e-10)
            values=np.stack([x,y,y-x,loss,gain,h,g,g-h,rest],axis=2)
            for i,pair in enumerate(pairs):
                for r in range(12):
                    out.append([name,pair[side],pair[1-side],r,ROLES[j],denom[i,r],*values[i,r]])
    return pd.DataFrame(out,columns=['source','target','donor','rotation','role','windows']+ITEMS)


def edges(weights):
    n=weights.shape[1]
    assert (weights.sum(1)==n).all() and weights.max()<n
    w=weights[:,:,None]*weights[:,None,:]/(n*(n-weights[:,:,None]))
    w[:,np.arange(n),np.arange(n)]=0.
    np.testing.assert_allclose(w.sum(axis=2),weights/n)
    return w.reshape(len(w),n*n)


def compare(name,tables):
    users,pairs,slot,valid,p,ntr=audit(name)
    frame=summarize(name,pairs,slot,valid,p)
    n=len(users)
    tables['rotations'].append(frame)
    by_user=frame.groupby(['source','target','role'])[ITEMS].mean().reset_index()
    tables['people'].append(by_user)
    summary=by_user.groupby(['source','role'])[ITEMS].mean().reset_index()
    tables['scores'].append(summary)
    means=by_user.pivot(index='target',columns='role',values='accuracy_change')[ROLES[:2]].to_numpy()
    per_person=np.column_stack([means,means[:,0]-means[:,1]])
    values=np.zeros((n,n,12,3))
    for j,role in enumerate(ROLES[:2]):
        g=frame[frame.role==role]
        assert not g.duplicated(['target','donor','rotation']).any() and len(g)==n*(n-1)*12
        values[np.searchsorted(users,g.target),np.searchsorted(users,g.donor),g.rotation,j]=g.accuracy_change
    values[:,:,:,2]=values[:,:,:,0]-values[:,:,:,1]
    np.testing.assert_allclose(values.sum((1,2))/((n-1)*12),per_person,atol=1e-10)
    point=per_person.mean(0)
    rng=np.random.default_rng([14472,n])
    w=edges(rng.multinomial(n,np.ones(n)/n,DRAWS))
    turns=np.zeros((DRAWS,12))
    for t in range(ntr):
        ix=np.arange(t,12,ntr)
        turns[:,ix]=rng.multinomial(len(ix),np.ones(len(ix))/len(ix),DRAWS)/12
    np.testing.assert_allclose(turns.sum(1),1)
    draw=(w@values.reshape(n*n,-1)).reshape(DRAWS,12,3)
    dist=(draw*turns[:,:,None]).sum(1)
    allbut=np.ones((n,n))-np.eye(n)
    toss=(allbut[:,:,None]*allbut[:,None,:])*(1-np.eye(n))[None]
    omitted=toss.reshape(n,-1)@values.mean(2).reshape(n*n,3)/((n-1)*(n-2))
    return point,dist,per_person,omitted


def main():
    tables={k:[] for k in ['rotations','people','scores']}
    results={name:compare(name,tables) for name in ('usc','utd','fihi')}
    e=np.concatenate([np.abs(dist-point) for point,dist,_,_ in results.values()],axis=1)
    assert e.shape==(DRAWS,9)
    margin=np.quantile(e.max(1),.95)
    effects=[]
    for name,(point,dist,people,omit) in results.items():
        lo,hi=np.quantile(dist,[.025,.975],axis=0)
        for j,role in enumerate(ROLES):
            v=point[j]
            effects.append([name,role,len(people),v,lo[j],hi[j],v-margin,v+margin,
                            (people[:,j]>1e-10).sum(),(people[:,j]<-1e-10).sum(),
                            omit[:,j].min(),omit[:,j].max()])
    columns='source contrast actors change lo hi simultaneous_lo simultaneous_hi positive negative delete_min delete_max'
    tables['effects']=[pd.DataFrame(effects,columns=columns.split())]
    for name,parts in tables.items():
        df=pd.concat(parts,ignore_index=True)
        df.to_csv(Q/(name+'.csv'),index=False,float_format='%.10g')
        if name in ('effects','scores'): print(df.round(3).to_string(index=False))


if __name__=='__main__': main()
