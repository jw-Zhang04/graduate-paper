"""Compare waves at equal weight per shared participant/class. Resample matched people together."""
from intake import HERE, K
from models import np,pd,FINAL,threadpool_limits,scores
from paired import counts,draws,draw_weights
from score import predictions


def waves():
    d1=pd.read_csv(HERE/'fresh.csv')
    d2=pd.read_csv(HERE/'followup'/'test.csv')
    px=predictions(d1,'unseen')
    px['extra_leaf1']=predictions(d1,'expanded')['leaf1']
    with np.load(HERE/'followup'/'repeat.npz') as z:
        np.testing.assert_array_equal(z['record'],d2.record)
        np.testing.assert_array_equal(z['seeds'],FINAL)
        py=dict(zip(z['methods'].tolist(),z['pred']))
    return (d1,{key:px[key] for key in py}),(d2,py)


def standardized():
    a,b=waves()
    cols=['person','class_id']
    pairs=a[0].groupby(cols).size().rename('first').to_frame().join(
        b[0].groupby(cols).size().rename('second'),how='inner').reset_index()
    assert len(pairs)==96
    pairs.to_csv(HERE/'common.csv',index=False)
    groups=pd.MultiIndex.from_frame(pairs[cols])
    contrasts={'diversity':('spread','single'),'capacity':('tuned','leaf1'),
               'more_data':('extra_leaf1','leaf1'),'labels':('leaf1','shuffle')}
    summary=[];effects=[];boot=[]
    for wave,(frame,methods) in enumerate([a,b],1):
        ix=pd.MultiIndex.from_frame(frame[cols]).isin(groups)
        selected=frame[ix].reset_index(drop=True)
        fold=selected.groupby('person').fold.first()
        w=draw_weights(selected)
        if wave==1:
            reference=fold
        else:
            pd.testing.assert_series_equal(reference,fold)
        nm=selected.groupby(cols).record.transform('size').to_numpy()
        assert np.isclose((1/nm).sum(),len(groups))
        assert selected.label.nunique()==pairs.class_id.nunique()
        obs={}
        for name,p in methods.items():
            # Combine TP and denominators per pair. Divide by its recording count
            # so that each participant-class receives equal total weight.
            d=selected.copy()
            d['person']=pd.MultiIndex.from_frame(d[cols]).map(dict(zip(groups,range(len(groups)))))
            _,tp,den=counts(d,p[:,ix],K)
            membership=(pairs.person.to_numpy()[None,:]==fold.index.to_numpy()[:,None]).astype(float)
            equal=membership/pairs['first' if wave==1 else 'second'].to_numpy()[None,:]
            sim=draws(tp,den,np.vstack([equal.sum(0),w@equal]))
            obs[name]=sim
            summary.append([wave,name,len(selected),selected.person.nunique(),len(pairs),selected.label.nunique(),*sim[0]])
        change={key:obs[l]-obs[r] for key,(l,r) in contrasts.items()}
        boot.append(change)
    boot.append({name:boot[1][name]-boot[0][name] for name in contrasts})
    for wave,changes in zip(['first','second','second_minus_first'],boot):
        for key,values in changes.items():
            for i,metric in enumerate(['macro_f1','accuracy']):
                effects.append([wave,key,metric,values[0,i],*np.quantile(values[1:,i],[.025,.975])])
    s=pd.DataFrame(summary,columns='wave model records people pairs classes macro_f1 accuracy'.split())
    s.to_csv(HERE/'common_scores.csv',index=False,float_format='%.10g')
    e=pd.DataFrame(effects,columns='wave comparison metric change lo hi'.split())
    e.to_csv(HERE/'common_effects.csv',index=False,float_format='%.10g')
    print(s[s.model=='leaf1'].round(3).to_string(index=False))
    print(e.round(3).to_string(index=False))


def blocked():
    from models import FINAL
    from paired import estimate
    from usc.prepare_usc import read
    tr,_,te,_,_=read()
    with np.load(HERE/'usc'/'main_predictions.npz') as f:
        nm=f['methods'].tolist()
        usc={name:f['pred'][1,nm.index(name)] for name in ['single','spread']}
        np.testing.assert_array_equal(f['record'],te.record)
    data=[*waves(),(te,usc)]
    out=[]
    for key,(frame,methods),k in zip(['first','second','usc'],data,[K,K,12]):
        w=draw_weights(frame,stratified=(key!='usc'))
        rng=np.random.default_rng(14429)
        block=rng.multinomial(10,[.1]*10,size=len(w))/10
        estimates=[]
        for name in ['single','spread']:
            _,tp,den=counts(frame,methods[name],k)
            flat=lambda a: (w@a.reshape(len(w[0]),-1)).reshape(len(w),len(FINAL),k)
            sample=estimate(flat(tp),flat(den)).reshape(len(w),10,3,2).mean(2)
            estimates.append((block[:,:,None]*sample).sum(1))
        values=estimates[1]-estimates[0]
        for j,metric in enumerate(['macro_f1','accuracy']):
            out.append([key,metric,*np.quantile(values[:,j],[.025,.975])])
    z=pd.DataFrame(out,columns='sample metric resample_people_and_seed_blocks_lo hi'.split())
    z.to_csv(HERE/'block_sensitivity.csv',index=False,float_format='%.10g')
    print(z.round(3).to_string(index=False))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        standardized()
        blocked()
