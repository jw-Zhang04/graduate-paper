"""Assess whether six users per class beat practical random sampling, with the same raw pool."""
from report import O,P,np,pd,SEEDS,DRAWS,counts,estimate,f1_score,threadpool_limits

ARMS=['mixed_pairs','four','stratified','quota_random','all_six']
PRIMARY=[('all_six','stratified'),('all_six','quota_random'),('all_six','four'),('four','mixed_pairs')]
OTHER=[('all_six','mixed_pairs'),('stratified','mixed_pairs'),('quota_random','stratified')]


def load(name,rows):
    if name=='usc':
        data=pd.read_csv(P/'usc'/'files.csv').query("include==1").copy()
        data['placement']='same'
    else: data=pd.read_csv(P/'sampling'/'events.csv')
    d=data.query("part=='dev'").reset_index(drop=True)
    t=data.query("part=='test'").reset_index(drop=True)
    k=d.class_id.nunique()
    with np.load(O/(name+'_rows.npz')) as z:
        np.testing.assert_array_equal(z['record'],d.record)
        np.testing.assert_array_equal(z['methods'][2:],[ARMS[0],ARMS[-1]])
        ref=z['rows'][:,2:]
    with np.load(O/(name+'_pred.npz')) as z:
        np.testing.assert_array_equal(z['record'][len(d):],t.record)
        prev=z['pred'][2:,:,len(d):]
    with np.load(O/(name+'_random.npz')) as z:
        np.testing.assert_array_equal(z['train_record'],d.record)
        np.testing.assert_array_equal(z['test_record'],t.record)
        np.testing.assert_array_equal(z['seeds'],SEEDS)
        np.testing.assert_array_equal(z['methods'],['stratified','quota_random','four'])
        plans=np.concatenate([ref[:,:1],z['rows'][:,[2,0,1]],ref[:,1:]],axis=1)
        pred=np.concatenate([prev[:1],z['pred'][[2,0,1]],prev[1:]],axis=0)
    assert pred.shape==(5,42,len(t),3) and 0<=pred.min() and pred.max()<k
    for f,plan in enumerate(plans):
        every=np.sort(plan.reshape(5,14,-1),axis=2)
        assert (np.diff(every,axis=2)>0).all() and (every==every[0]).all()
        actor=d.person.to_numpy()[plan//3]
        trial=d.trial.to_numpy()[plan//3]
        label=d.class_id.to_numpy()[plan//3]
        wrist=(d.placement.to_numpy()[plan//3]=='wrist').astype(int)
        assert np.all(label==np.repeat(np.arange(k),18))
        assert np.all(trial==np.tile(np.repeat([1,2,3],6),k))
        assert np.all(plan%3==np.arange(k*18)%3)
        assert (np.diff(np.sort(plan,axis=2),axis=2)>0).all()
        assert not np.isin(actor,t.person[t.fold==f]).any()
        code=np.sort(10*actor+2*trial+wrist,axis=2)
        assert np.all(code[[0,1,3,4]]==code[-1])
        for i,method in enumerate(ARMS):
            for j,s in enumerate(SEEDS):
                who=actor[i,j,::3]
                a,b=np.unique(who,return_counts=True)
                z=who.reshape(k,6)
                assert np.all(np.diff(np.sort(z.reshape(k,3,2),axis=2),axis=2)>0)
                n=1+(np.diff(np.sort(z,axis=1),axis=1)>0).sum(1)
                if method=='four':
                    for q in z:
                        assert sorted(np.unique(q,return_counts=True)[1])==[1,1,2,2]
                rows.append([name,f,s,method,len(a),3*b.min(),3*b.max(),n.mean(),*np.bincount(n,minlength=7)[2:]])
    return t,pred,k


def run(name,store):
    d,p,k=load(name,store['audit'])
    n=d.person.nunique()
    rng=np.random.default_rng(14443 if name=='usc' else 14444)
    w=rng.multinomial(n,np.ones(n)/n,DRAWS)
    reps=np.repeat(rng.multinomial(14,np.ones(14)/14,DRAWS)/42,3,axis=1)
    scores={}
    for j,method in enumerate(ARMS):
        _,t,b=counts(d,p[j],k)
        v=estimate(t.sum(0),b.sum(0))
        y=np.repeat(d.class_id.to_numpy(),3)
        pred=p[j].reshape(42,-1)
        np.testing.assert_allclose(v[:,1],100*(pred==y).mean(1),atol=1e-10)
        np.testing.assert_allclose(v[:,0],100*np.array([f1_score(y,h,labels=np.arange(k),average='macro')
                                                        for h in pred]),atol=1e-10)
        vals=[(w@z.reshape(n,-1)).reshape(DRAWS,42,k) for z in (t,b)]
        scores[method]=v,(estimate(*vals)*reps[:,:,None]).sum(1),estimate(t,b)[:,:,1].mean(1)
        store['scores'].append([name,method,*v.mean(0)])
    return {(name,l,r):tuple(a-b for a,b in zip(scores[l],scores[r])) for l,r in PRIMARY+OTHER}


def main():
    tables={'scores':[],'audit':[],'effects':[],'people':[]}
    val=run('usc',tables)|run('utd',tables)
    errors=np.stack([abs(b-v.mean(0)) for (_,l,r),(v,b,_) in val.items() if (l,r) in PRIMARY],axis=1)
    assert errors.shape==(DRAWS,8,2)
    margin=np.quantile(errors.max(axis=(1,2)),.95)
    for (name,l,r),(pt,boot,ind) in val.items():
        actors=pd.read_csv(P/('usc/files.csv' if name=='usc' else 'sampling/events.csv')).person.unique()
        assert len(actors)==len(ind)
        for u,change in zip(sorted(actors),ind): tables['people'].append([name,l,r,u,change])
        lo,hi=np.quantile(boot,[.025,.975],axis=0)
        m=margin if (l,r) in PRIMARY else np.nan
        for j,label in enumerate(['macro_f1','accuracy']):
            x=pt[:,j]
            tables['effects'].append([name,l,r,label,x.mean(),lo[j],hi[j],x.mean()-m,x.mean()+m,
                                      (x>1e-10).sum(),(x.reshape(14,3).mean(1)>1e-10).sum()])
    columns={'scores':'source method macro_f1 accuracy',
             'audit':'source fold seed method n_people min_windows max_windows mean_actors n2 n3 n4 n5 n6',
             'effects':'source lhs rhs metric change lo hi simultaneous_lo simultaneous_hi positive_seeds positive_rounds',
             'people':'source lhs rhs person acc_change'}
    for key,col in columns.items():
        df=pd.DataFrame(tables[key],columns=col.split())
        df.to_csv(O/('random_'+key+'.csv'),index=False,float_format='%.10g')
        if key=='effects': print(df[df.simultaneous_lo.notna()].round(3).to_string(index=False))


if __name__=='__main__':
    with threadpool_limits(1): main()
