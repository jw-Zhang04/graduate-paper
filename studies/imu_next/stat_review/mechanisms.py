"""Check decision changes, vote shares and class coverage without fitting."""
from mathcheck import np,pd,P,M,A,B,F,dev,test,fi,counts,load


def recall(name,d,p):
    correct=p==d.class_id.to_numpy()[:,None]
    a,b=correct[:,:,0],correct[:,:,1]
    count=d.class_id.map(d.class_id.value_counts()).to_numpy()
    def mean(x):
        v=x.mean(axis=(2,4))
        return 100*np.average(v,axis=-1,weights=1/count)
    e=100-mean(a)
    r=mean(~a & b)/e
    lost=mean(a & ~b)
    np.testing.assert_allclose(e*r-lost,mean(b)-mean(a),atol=1e-10)
    terms=np.stack([(e[0]-e[1])*r.mean(0),(r[0]-r[1])*e.mean(0),lost[1]-lost[0]])
    ref=pd.read_csv(F/'trace_recall.csv').query("data==@name and cell=='BA-BB'").iloc[0,2:].to_numpy(float)
    delta=terms[:,0]-terms[:,1]
    np.testing.assert_allclose(np.r_[delta,delta.sum()],ref,rtol=0,atol=2e-7)
    return delta.sum()


def gap(x):
    motion=x[0]-x[1]
    return (motion[0,1]-motion[0,0])-(motion[1,1]-motion[1,0])


def votes():
    z=np.load(M/'diagnostics/crossed_trees128.npz')
    pred=np.take(z['pred'][:,:,:,2:], [0,3],axis=4)
    pred=pred.reshape(80,2,2,2,len(dev),2).transpose(1,2,3,0,4,5)
    ph=recall('ExtraSensory',dev,pred)
    f=np.load(F/'movement.npz')['pred'][[2,1]].swapaxes(0,1)
    fh=recall('FiHi',fi,f)
    src=np.take(z['sources'][:,2:], [0,3],axis=2)
    np.testing.assert_allclose(src[...,0],src[...,1:].sum(-1),atol=1e-8)
    weights=1/dev.class_id.map(dev.class_id.value_counts())
    phone=gap(np.average(src,axis=3,weights=weights))[:2]
    table=pd.read_csv(F/'trace_seeds.csv')
    keys=pd.MultiIndex.from_product([['raw','center'],['BA','BB'],[0,299]])
    groups=table.groupby(['method','role','move'])
    assert groups.size().loc[keys].eq(60).all()
    trial=groups[['truth','paired_middle','other_people']].mean().loc[keys].values.reshape(2,2,2,3)
    np.testing.assert_allclose(trial[...,0],trial[...,1:].sum(-1),atol=1e-8)
    fihi=gap(trial)[:2]
    p_ref=pd.read_csv(M/'diagnostics/crossed_contrasts.csv').query("mode=='trees128' and contrast=='B_motion'")
    np.testing.assert_allclose(phone,p_ref.set_index('metric').loc[['truth','center'],'estimate'],atol=1e-7)
    f_ref=pd.read_csv(F/'trace_contrasts.csv').set_index('metric')
    np.testing.assert_allclose(fihi,f_ref.loc[['truth','paired_middle'],'estimate'],atol=1e-7)
    out=pd.DataFrame([['ExtraSensory',ph,*phone],['FiHi',fh,*fihi]],columns=['dataset','recall','truth','paired'])
    out['ratio']=out.paired/out.truth
    out.to_csv(P/'votes.csv',index=False)
    print(out.to_string(index=False))


def coverage():
    roles=pd.read_csv(B/'phone/roles.csv')
    audit=pd.read_csv(B/'phone/audit.csv')
    assert len(audit)==25 and not audit.filter(regex='^shared_').to_numpy().any()
    for row in audit.itertuples():
        col=roles[f'o{row.outer}_i{row.inner}']
        train=roles[col=='train']
        target=roles[col=='score']
        assert not set(train.person)&set(target.person) and not set(train.record)&set(target.record)
        train_labels=dev[dev.record.isin(train.record)].class_id
        source=test if row.inner==-1 else dev
        y=source[source.record.isin(target.record)].class_id
        assert len(train_labels)==len(train) and len(y)==len(target)
        assert 3*(~y.isin(train_labels)).sum()==row.unsupported_windows
    isolation=pd.read_csv(B/'fihi/isolation.csv')
    assert len(isolation)==225 and not isolation.filter(regex='overlap$').to_numpy().any()
    base=load(B/'phone/outer.npz',test)[:2]
    extended=np.stack([load(A/'outer.npz',test)[0],load(B/'phone/coverage.npz',test)])
    total=counts(test,np.stack([base,extended]),15).sum(0)
    f=(200*total[...,0]/np.maximum(total[...,1],1)).mean(2)
    gains=f[1]-f[0]
    ref=pd.read_csv(A/'results.csv').set_index('name')
    np.testing.assert_allclose(gains.mean(1),ref.loc[['gain_native','gain_g'],'value'],atol=1e-8)
    df=test.groupby('class_id').agg(label=('label','first'),people=('person','nunique'))
    for j,name in enumerate(['native','g']):
        df[name+'_base']=f[0,j]
        df[name+'_expanded']=f[1,j]
        df[name+'_contribution']=gains[j]/15
    df.to_csv(P/'generalization_classes.csv')
    print(df.round(3).to_string())


if __name__=='__main__':
    votes()
    coverage()
