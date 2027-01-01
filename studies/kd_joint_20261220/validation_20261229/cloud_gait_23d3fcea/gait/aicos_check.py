"""Post hoc sensitivity to device exclusion, odds regularization and sign controls on AICOS walk/down."""
from probes import *
def check():
    t,raw=get('AICOS')
    keep=t.y.isin([0,3]).values;t=t[keep].reset_index(drop=True);raw=raw[keep]
    A,a=desc(raw[:,:,:3]);G,g=desc(raw[:,:,3:]);D0,d=desc(np.diff(raw[:,:,:3],axis=1,prepend=raw[:,:1,:3]))
    zero=np.zeros(len(t),int)
    AD=np.c_[A,D0,coupling(a,d,zero)];AG=np.c_[A,G,coupling(a,g,zero)]
    O=features(raw[:,:,:3].astype(float))
    # magnitude skew, centered-difference skew, antisymmetric cross-lag, plus cropping sensitivity
    mid=features(raw[:,10:-10,:3].astype(float))
    H=np.c_[AD,O,G,coupling(a,g,zero)]
    mats={'AD':AD,'AG':AG,'ADO':np.c_[AD,O],'AGO':np.c_[AG,O],'joint':H,'AOm':np.c_[AD,O[:,::3]],
          'AOd':np.c_[AD,O[:,1::3]],'AOc':np.c_[AD,O[:,2::3]],'AOmiddle':np.c_[AD,mid],
          'ADabs':np.c_[AD,abs(O)],'ADreverse':np.c_[AD,-O],'O':O}
    y=(t.y==3).values.astype(int);records=[];meta=[];pr=[]
    saved=pd.read_csv(D/'probe_predictions.csv.gz').query("ds=='AICOS' and pair=='walk-down'")
    assert np.array_equal(t.row.values,saved.row)
    for scenario,c in [('base',1.),('no_device',1.),('low_C',.1),('high_C',10.)]:
        out={nm:np.full(len(y),np.nan) for nm in mats}
        for (h,dev),ii in t.groupby(['fold','device']).indices.items():
            tr=t.fold.values!=h
            if scenario=='no_device':tr&=t.device.values!=dev
            assert t.person[tr].nunique()>=2 and not set(t.person[tr])&set(t.person.iloc[ii])
            wt=(1/t[tr].groupby(['person','y']).row.transform('size')).values;wt*=len(wt)/wt.sum()
            meta.append([scenario,h,dev,t.person[tr].nunique(),tr.sum(),len(ii)])
            for nm,X in mats.items():
                ss=StandardScaler().fit(X[tr],sample_weight=wt)
                f=LogisticRegression(C=c,solver='lbfgs',max_iter=500).fit(ss.transform(X[tr]),y[tr],sample_weight=wt)
                out[nm][ii]=f.predict_proba(ss.transform(X[ii]))[:,1]
        assert np.isfinite(np.array(list(out.values()))).all()
        if scenario=='base':
            for nm in ['AD','AG','ADO','AGO']:np.testing.assert_allclose(out[nm],saved[nm],atol=1e-7)
        pr.append(pd.concat([t[['row','person','fold','device','y']].assign(scenario=scenario),pd.DataFrame(out)],axis=1))
        for (p,dev),idx in t.groupby(['person','device']).indices.items():
            f=idx[y[idx]==0];r=idx[y[idx]==1]
            d=dict(scenario=scenario,person=p,device=dev)
            for nm,z in out.items():
                d[nm]=50*((z[f]<.5).mean()+(z[r]>=.5).mean())
                d[nm+'_auc']=100*auc(z[r],z[f])
            for suf in ('','_auc'):
                for a1,b1,col in [('ADO','AD','gain'),('AG','AD','org'),('AGO','ADO','aug'),('joint','ADO','add_g'),('ADO','ADabs','vs_abs'),('AOmiddle','AD','crop_gain'),('ADreverse','AD','flip_gain')]:
                    d[col+suf]=d[a1+suf]-d[b1+suf]
                d['interact'+suf]=d['aug'+suf]-d['org'+suf]
            records.append(d)
    z=pd.DataFrame(records);z.to_csv(D/'aicos_per_device.csv',index=False)
    summarise(z.drop(columns='device'),['scenario'],'aicos')
    pd.DataFrame(meta,columns=['scenario','hold_fold','device','people_fit','n_fit','n_test']).to_csv(D/'aicos_support.csv',index=False)
    pd.concat(pr).to_csv(D/'aicos_predictions.csv.gz',index=False,float_format='%.9g')
if __name__=='__main__':check()
