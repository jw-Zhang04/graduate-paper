"""Rebuild each selected outer score from inner hard predictions and fold-specific counts."""
from mathcheck import P,M,F,B,np,pd,dev,test,fi,weights,person,counts,pool,metric,score,load,interval

stability=[]
summaries=[]


def compare(name,v,ref):
    values=np.r_[v[0],interval(v)]
    np.testing.assert_allclose(values,np.asarray(ref,float),rtol=0,atol=1e-6)
    summaries.append([name,*values,(v[1:]>1e-10).sum(),(v[1:]< -1e-10).sum()])


def route(d,w,p,fold,choices):
    h=counts(d,p,15 if len(d)==512 else 20)
    total=np.zeros((len(w),*h.shape[2:]))
    for i,choice in enumerate(choices):
        mask=fold==i
        by_person=np.unique(person(d)[mask])
        assert mask.sum()==np.isin(person(d),by_person).sum()
        for m in range(p.shape[0]):
            take=choice==m
            if take.any():
                total[take]+=pool(h[by_person,m],w[take][:,by_person])
    return metric(total).mean(-1)


def choose(name,i,values,order):
    rank=values[:,order]
    if name.startswith('phone_A'):
        rank=rank.round(10)
    chosen=np.array(order)[rank.argmax(1)]
    margin=np.diff(np.sort(values[0])[-2:]).item()
    stability.append([name,i,chosen[0],margin,(chosen[1:]==chosen[0]).sum()])
    return chosen


def phone():
    w=weights(dev,2718)
    old=pd.read_csv(M/'outer_contrasts.csv')
    other=pd.read_csv(B/'phone/paired.csv').set_index('reference')
    p0=load(B/'phone/inner.npz',dev)
    for regime in ['known','unseen']:
        out=np.full((3,40,len(test),3),-1,np.int8)
        paths=[[],[],[]]
        for i in ([-1] if regime=='known' else range(5)):
            keep=dev.fold.to_numpy()!=i
            sub=dev[keep]
            wt=w[:,np.unique(person(dev)[keep])]
            with np.load(M/'predictions'/f'roles_{i}.npz') as z:
                np.testing.assert_array_equal(z['idx'],np.flatnonzero(keep))
                np.testing.assert_array_equal(z['seeds'],np.arange(101,141))
                inner=np.take(z['pred'][:,0],[0,3],axis=3)
            vals=score(sub,inner,wt).mean((1,3))
            for j,h in enumerate([0,83]):
                paths[j].append(choose('phone_A'+str(h),i,vals[:,:,j],[1,2,0]))
            if i>=0:
                assert (p0[i][:,:,~keep]==-1).all()
                z0=score(sub,p0[i][:,:,keep],wt).mean(2)
                paths[2].append(choose('phone_nested',i,z0,[1,2,0]))
            mask=np.ones(len(test),bool) if i<0 else test.fold.to_numpy()==i
            with np.load(M/'predictions'/f'outer_{i}.npz') as z:
                np.testing.assert_array_equal(z['idx'],np.flatnonzero(mask))
                np.testing.assert_array_equal(z['seeds'],np.arange(1101,1141))
                out[:,:,mask]=z['pred'][0]
        folds=np.zeros(len(test),int) if regime=='known' else test.fold.to_numpy()
        vals=[route(test,w,out,folds,r) for r in paths if r]
        ref=old.query("regime==@regime and a=='trees128/all/A0' and b=='trees128/all/A83'").iloc[0]
        compare(regime+'_A0-A83',vals[0]-vals[1],ref[['difference','reselect_p025','reselect_p975']])
        if regime=='unseen':
            for j,k in enumerate(['A0','A83']):
                compare('nested-'+k,vals[2]-vals[j],other.loc['trees128/all/'+k,['nested_minus_ref','p025','p975']])
            compare('phone_nested',vals[2],pd.read_csv(B/'phone/scores.csv').iloc[0][['macro_f1','p025','p975']])


def fihi():
    w=weights(fi,14460)
    old=load(F/'inner.npz',fi)
    nested=load(B/'fihi/inner.npz',fi)
    p=load(F/'outer.npz',fi)
    folds=fi.person.to_numpy()-1
    paths=[[],[],[]]
    for i in range(15):
        keep=folds!=i
        wt=np.delete(w,i,axis=1)
        for j,q in enumerate([old[0,:,i],old[1,:,i],nested[i]]):
            assert (q[:,:,~keep]==-1).all()
            vals=score(fi[keep],q[:,:,keep],wt,20).mean(-1)
            paths[j].append(choose(['fi_A0','fi_A299','fi_nested'][j],i+1,vals,[0,1]))
    vals=[route(fi,w,p,folds,q) for q in paths]
    compare('fi_A0-A299',vals[0]-vals[1],[0,0,0])
    ref=pd.read_csv(B/'fihi/scores.csv').query("metric=='macro_f1'").set_index('method')
    for name,v in [('nested',vals[2]),('nested-raw',vals[2]-vals[0])]:
        compare('fi_'+name,v,ref.loc[name,['score','lo','hi']])


if __name__=='__main__':
    phone()
    fihi()
    pd.DataFrame(stability,columns='rule fold winner margin retained'.split()).to_csv(P/'reselection.csv',index=False)
    results=pd.DataFrame(summaries,columns='contrast value lo hi positive negative'.split())
    results.to_csv(P/'selection.csv',index=False)
    print(results.round(4).to_string(index=False))
