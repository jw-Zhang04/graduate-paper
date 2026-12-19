"""Direct split audit, original-scale contrasts and both waves jointly resampled."""
import sys
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits
from design_phone import Q,P,SEEDS,NAMES,UNITS,CONTEXT,frames,np,pd
sys.path.insert(0,str(P))
from paired import counts,estimate,DRAWS

METRICS=['macro_f1','accuracy']
MAIN=['breadth_g','vs_random_g','change_gap']
COMPS={
    'breadth_g':{'broad_g':1,'concentrated_g':-1},
    'vs_random_g':{'broad_g':1,'random_g':-1},
    'change_gap':{'broad_native':1,'broad_g':-1,'concentrated_native':-1,'concentrated_g':1},
    'breadth_native':{'broad_native':1,'concentrated_native':-1},
    **{key+'_gap':{key+'_native':1,key+'_g':-1} for key in NAMES}
}


def audit(parts):
    a,b,d=frames()
    person=d.person.to_numpy()
    label=d.class_id.to_numpy()
    cell=2*label+(d.platform.to_numpy()=='iphone')
    pair=person*15+label
    lines=[]
    with np.load(Q/'plan.npz') as z:
        np.testing.assert_array_equal(z['seeds'],SEEDS)
        for f in range(5):
            test=pd.concat([s[s.fold==f] for s in parts])
            tr=np.flatnonzero(d.fold.to_numpy()!=f)
            m=z[f'matched_{f}']
            aug=z[f'background_{f}']
            assert m.max()<len(a)
            assert (aug[:,:,:m.shape[2]]==m).all()
            for rotation in range(10):
                s=slice(3*rotation,3*rotation+3)
                full=m[:,s].reshape(3,-1)
                assert (np.sort(full,axis=1)==np.sort(full[0])).all()
                assert len(np.unique(full[0]))==full.shape[1]
                assert (np.unique(pair[full[0]],return_counts=True)[1]==3).all()
                fixed=np.setdiff1d(tr,full[0])
                assert (np.sort(aug[:,s,m.shape[2]:],axis=2)==fixed).all()
            for i,arr in enumerate([m,aug]):
                assert np.isin(arr,tr).all() and not np.isin(person[arr],test.person).any()
                assert (np.diff(np.sort(arr,axis=2),axis=2)>0).all()
                # Only the three turns in a block have the same selected graph.
                cells=cell[arr].reshape(3,10,3,-1)
                users=np.sort(person[arr[:2]],axis=2).reshape(2,10,3,-1)
                assert (cells==cells[0,:,0][None,:,None,:]).all()
                assert (users==users[0,:,0][None,:,None,:]).all()
                for j in range(len(SEEDS)):
                    for n,method in enumerate(NAMES):
                        r=arr[n,j]
                        nrep=np.unique(pair[r],return_counts=True)[1]
                        if i==0 and n<2:
                            assert (nrep==[3,1][n]).all()
                        assert len(np.unique(label[r]))==15
                        lines.append([f,CONTEXT[i],SEEDS[j],method,len(r),len(np.unique(person[r])),len(nrep),
                                      np.bincount(label[r]).min(),len(np.unique(cell[r]))])
    v=pd.DataFrame(lines,columns='fold context seed method records people pairs min_class_records class_platform'.split())
    q=pd.read_csv(Q/'support.csv').sort_values(['fold','context','seed','method']).reset_index(drop=True)
    v=v.sort_values(['fold','context','seed','method']).reset_index(drop=True)
    pd.testing.assert_frame_equal(q[v.columns.drop('min_class_records')],v.drop(columns='min_class_records'),check_dtype=False)
    v.to_csv(Q/'audit.csv',index=False)


def resample(parts):
    who=[np.unique(x.person) for x in parts]
    assert set(who[1])<=set(who[0]) and list(map(len,who))==[49,44]
    field=pd.concat(parts).groupby('person').fold
    assert field.nunique().eq(1).all()
    fold=field.first().loc[who[0]].to_numpy()
    present=np.isin(who[0],who[1])
    strata=2*fold+present
    rng=np.random.default_rng(14451)
    w=np.zeros((DRAWS,len(fold)))
    for layer in np.unique(strata):
        pos=np.where(strata==layer)[0]
        w[:,pos]=rng.multinomial(len(pos),np.ones(len(pos))/len(pos),DRAWS)
    assert (w.sum(1)==49).all() and (w[:,present].sum(1)==44).all()
    np.testing.assert_array_equal(who[0][present],who[1])
    rot=np.repeat(rng.multinomial(10,np.ones(10)/10,DRAWS)/30,3,axis=1)
    return (w,w[:,present]),rot


def analyze(context,wave,d,pred,w,rot,tables):
    vals={}
    target=np.repeat(d.class_id.to_numpy(),3)
    for i,name in enumerate(NAMES):
        for j,unit in enumerate(UNITS):
            key=name+'_'+unit
            p=pred[i,j]
            _,tp,den=counts(d,p,15)
            pt=estimate(tp.sum(0),den.sum(0))
            class_scores=200*tp.sum(0)/np.maximum(1,den.sum(0))
            raw=p.reshape(len(p),-1)
            other=np.array([f1_score(target,x,labels=np.arange(15),average=None,zero_division=0) for x in raw])
            np.testing.assert_allclose(other*100,class_scores,atol=1e-10)
            np.testing.assert_allclose((raw==target).mean(1)*100,pt[:,1],atol=1e-10)
            ind=estimate(tp,den)[:,:,1].mean(1)
            t=(w@tp.reshape(len(tp),-1)).reshape(DRAWS,len(p),15)
            b=(w@den.reshape(len(tp),-1)).reshape(DRAWS,len(p),15)
            boot=(estimate(t,b)*rot[:,:,None]).sum(1)
            vals[key]=(pt,boot,ind,class_scores.mean(0))
            tables['scores'].append([context,wave,key,len(d),len(ind),*pt.mean(0),ind.mean(),*pt.std(0,ddof=1)])
            for seed,x in zip(SEEDS,pt): tables['seeds'].append([context,wave,key,seed,*x])
    results={}
    for comparison,terms in COMPS.items():
        shift,sim,users,cs=[sum(wt*vals[key][slot] for key,wt in terms.items()) for slot in range(4)]
        results[context,wave,comparison]=(shift,sim)
        np.testing.assert_allclose(cs.mean(),shift[:,0].mean(),atol=1e-10)
        for u,x in zip(np.unique(d.person),users):
            tables['people'].append([context,wave,comparison,u,x])
        for k,x in enumerate(cs): tables['classes'].append([context,wave,comparison,k,x,x/15])
    return results


def run(parts,weights,rot,prefix):
    t=pd.concat(parts,ignore_index=True)
    with np.load(Q/(prefix+'predictions.npz')) as z:
        for key,value in [('record',t.record),('fold',t.fold),('people',t.person),('units',UNITS),
                          ('methods',NAMES),('seeds',SEEDS),('context',CONTEXT)]:
            np.testing.assert_array_equal(z[key],value)
        p=z['pred']
    assert p.shape==(2,3,2,30,len(t),3) and p.min()>=0 and p.max()<15
    fields={'scores':'context wave model records people macro_f1 accuracy equal_people_accuracy sd_f1 sd_accuracy',
            'seeds':'context wave model seed macro_f1 accuracy','classes':'context wave comparison class_id f1_change contribution',
            'people':'context wave comparison person accuracy_change',
            'effects':'context wave comparison metric change lo hi family_lo family_hi positive negative positive_rotations negative_rotations'}
    tables={tag:[] for tag in fields}
    results={}
    for i,ctx in enumerate(CONTEXT):
        start=0
        for wave,(d,w) in enumerate(zip(parts,weights),1):
            results.update(analyze(ctx,wave,d,p[i,:,:,:,start:start+len(d)],w,rot,tables))
            start+=len(d)
    primary=[key for key in results if key[0]=='matched' and key[2] in MAIN]
    errors=np.stack([np.abs(results[key][1]-results[key][0].mean(0)) for key in primary],axis=1)
    assert errors.shape==(DRAWS,6,2)
    critical=np.quantile(errors.max(axis=(1,2)),.95)
    for key,(s,v) in results.items():
        lo,hi=np.quantile(v,[.025,.975],axis=0)
        width=critical if key in primary else np.nan
        block=s.reshape(10,3,2).mean(1)
        for j,m in enumerate(METRICS):
            point=s[:,j].mean()
            tables['effects'].append([*key,m,point,lo[j],hi[j],point-width,point+width,
                (s[:,j]>1e-10).sum(),(s[:,j]<-1e-10).sum(),(block[:,j]>1e-10).sum(),(block[:,j]<-1e-10).sum()])
    for key,cols in fields.items():
        df=pd.DataFrame(tables[key],columns=cols.split())
        df.to_csv(Q/(prefix+key+'.csv'),index=False,float_format='%.10g')
        if key=='effects':
            print(prefix or 'balanced',df[(df.context=='matched')&df.comparison.isin(MAIN)][
                ['wave','comparison','metric','change','family_lo','family_hi']].round(3).to_string(index=False))
    return results


def main():
    parts=[pd.read_csv(P/'fresh.csv'),pd.read_csv(P/'followup'/'test.csv')]
    audit(parts)
    weights,rot=resample(parts)
    original=run(parts,weights,rot,'')
    uniform=run(parts,weights,rot,'uniform_')
    differences=[]
    for key,(s,v) in original.items():
        d=uniform[key][0]-s
        boot=uniform[key][1]-v
        lo,hi=np.quantile(boot,[.025,.975],axis=0)
        for j,metric in enumerate(METRICS):
            differences.append([*key,metric,d[:,j].mean(),lo[j],hi[j]])
    pd.DataFrame(differences,columns='context wave comparison metric uniform_minus_original lo hi'.split()).to_csv(
        Q/'weight_sensitivity.csv',index=False,float_format='%.10g')


if __name__=='__main__':
    with threadpool_limits(1): main()
