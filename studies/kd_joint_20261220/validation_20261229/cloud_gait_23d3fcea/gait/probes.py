"""Exact person-held-out probe recipe of repository 23d3fcea biomechanics_probe/probe.py + a time-odd feature block."""
from common import *
import itertools
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from scipy.stats import rankdata
def auc(x,y):
    return (rankdata(np.r_[x,y])[:len(x)].mean()-(len(x)+1)*.5)/len(y)
def features(x):
    # Invariant under a fixed rotation and positive scale. Odd under reversal.
    u=np.linalg.norm(x[:,1:-1],axis=2);v=np.linalg.norm(x[:,2:]-x[:,:-2],axis=2)
    u-=u.mean(1,keepdims=True);v-=v.mean(1,keepdims=True)
    z=[]
    for l in (1,2,4,8):
        for a in (u,v):
            a=a[:,l:]-a[:,:-l]
            z.append((a**3).sum(1)/np.maximum((abs(a)**3).sum(1),1e-25))
        z.append((u[:,:-l]*v[:,l:]-v[:,:-l]*u[:,l:]).sum(1)/
                 np.maximum(np.linalg.norm(u,axis=1)*np.linalg.norm(v,axis=1),1e-25))
    return np.stack(z,1)
def arrow(t,a,walk):
    f=features(a);fr=features(a[:,::-1])
    np.testing.assert_allclose(fr,-f,atol=2e-7)
    pred=np.zeros(len(t));coef=[]
    for h in FOLDS:
        ev=t.fold.values==h;fit=t[(~ev)&(t.y==walk)]
        w=1/fit.groupby('person').y.transform('size').to_numpy(dtype=float)
        w/=w.sum();tx=f[fit.index]
        scale=np.sqrt(w@(tx**2)).clip(1e-10);tx=tx/scale
        b=np.linalg.solve(tx.T@(tx*w[:,None])+.1*np.eye(tx.shape[1]),w@tx)
        pred[ev]=f[ev]@(b/scale)
        coef.append([h,len(fit),*list(b/scale)])
    return pred,coef
def corr(x,y,ctrl=None):
    if len(x)<6:return np.nan
    z=rankdata(np.c_[x,y],axis=0);z-=z.mean(0)
    if ctrl is not None:
        if len(x)<12:return np.nan
        c=rankdata(ctrl,axis=0);c-=c.mean(0)
        z-=c@np.linalg.lstsq(c,z,rcond=1e-9)[0]
    norm=np.prod(np.linalg.norm(z,axis=0))
    return z[:,0]@z[:,1]/norm if norm>1e-9 else np.nan
def controls(x):
    mag=np.linalg.norm(x,axis=2)
    power=abs(np.fft.rfft(mag,axis=1))**2;power/=power[:,1:].sum(1,keepdims=True).clip(1e-12)
    return np.c_[mag.std(1),np.mean((x[:,2:]-x[:,:-2])**2,axis=(1,2)),power[:,1:5].sum(1),power[:,5:9].sum(1)]
# Following two functions from pinned project biomechanical probe.
def desc(x):
    x=x.astype('float64');z=x-x.mean(1,keepdims=True);e=np.linalg.norm(z,axis=2)
    rms=np.sqrt(np.mean(e**2,axis=1));power=(abs(np.fft.rfft(z*np.hanning(100)[None,:,None],axis=1))**2).sum(2);f=np.fft.rfftfreq(100,1/50)
    pw=power[:,1:].sum(1)+1e-15
    def band(lo,hi):return power[:,(f>=lo)&(f<=hi)].sum(1)/pw
    lags=np.arange(15,51); ac=np.column_stack([(z[:,:-i]*z[:,i:]).sum((1,2))/(np.sqrt((z[:,:-i]**2).sum((1,2))*(z[:,i:]**2).sum((1,2)))+1e-15) for i in lags])
    return np.column_stack([np.log(np.maximum(rms,1e-10)),np.quantile(e,.9,axis=1)/(rms+1e-15),band(.5,1.5),band(2,3),band(3.5,8),(power[:,1:]*f[1:]).sum(1)/pw,ac.max(1),lags[ac.argmax(1)]/50]),e
def coupling(a,b,offset):
    a=a-a.mean(1,keepdims=True);b=b-b.mean(1,keepdims=True)
    scale=np.sqrt((a*a).sum(1)*(b*b).sum(1))+1e-15
    def cc(i):
        q=(np.arange(100)[None,:]-offset[:,None]-i)%100
        return (a*np.take_along_axis(b,q,axis=1)).sum(1)/scale
    return np.column_stack([cc(0),cc(5)-cc(-5),cc(10)-cc(-10)])

def probe(ds):
    t,raw=get(ds);names=LABELS[ds].split();x=raw[:,:,:3].astype(float)
    aa,coef=arrow(t,x,names.index('walk'));ft=features(x)
    uniq=np.zeros(len(t),bool)
    uniq[np.unique(np.ascontiguousarray(x).reshape(len(x),-1),axis=0,return_index=True)[1]]=True
    s=t.assign(act=np.array(names)[t.y],arrow=aa,unique=uniq)
    for j in range(ft.shape[1]):s['odd'+str(j)]=ft[:,j]
    s.to_csv(D/(ds+'_arrow.csv.gz'),index=False,float_format='%.12g')
    ar=[];ap=[];comparisons=[];devices=[];preds=[]
    for (p,c),g in s.groupby(['person','act']):
        a=aa[g.index]
        ar.append(dict(ds=ds,person=p,act=c,forward_pct=100*(a>0).mean(),score=a.mean(),median=np.median(a),forward_dedup=100*(a[uniq[g.index]]>0).mean(),
                       lag1_skew=ft[g.index,0].mean(),lag1_change_skew=ft[g.index,1].mean(),lag1_cross=ft[g.index,2].mean()))
    ix=s.act.isin(('walk','up','down','stairs'));t=s[ix].reset_index(drop=True);raw=raw[ix];ft=ft[ix]
    A,a=desc(raw[:,:,:3]);G,g=desc(raw[:,:,3:]);D0,d=desc(np.diff(raw[:,:,:3],axis=1,prepend=raw[:,:1,:3]))
    zero=np.zeros(len(t),int)
    AD=np.c_[A,D0,coupling(a,d,zero)];AG=np.c_[A,G,coupling(a,g,zero)]
    blocks={'A':A,'AD':AD,'AG':AG,'O':ft,'AO':np.c_[A,ft],'ADO':np.c_[AD,ft],'AGO':np.c_[AG,ft],
            'AD_abs':np.c_[AD,abs(ft)],'AG_abs':np.c_[AG,abs(ft)],'AD_sq':np.c_[AD,ft**2],
            'ADO_G':np.c_[AD,ft,G,coupling(a,g,zero)]}
    pairs=[('walk','stairs')] if ds=='WISDM' else [('walk','down'),('up','down'),('walk','up')]
    for pos,neg in pairs:
        mask=t.act.isin((pos,neg)).values;u=t[mask].reset_index(drop=True)
        y=(u.act==neg).to_numpy(int);fold=u.fold.to_numpy();person=u.person.values
        pp={}
        for nm,X in blocks.items():
            X=X[mask];p=np.full(len(u),np.nan)
            for h in FOLDS:
                tr=fold!=h;te=~tr;assert set(person[tr]).isdisjoint(person[te])
                wt=(1/u[tr].groupby(['person','act']).row.transform('size')).to_numpy();wt*=len(wt)/wt.sum()
                ss=StandardScaler().fit(X[tr],sample_weight=wt)
                m=LogisticRegression(C=1,solver='lbfgs',max_iter=500).fit(ss.transform(X[tr]),y[tr],sample_weight=wt)
                p[te]=m.predict_proba(ss.transform(X[te]))[:,1]
            assert np.isfinite(p).all()
            pp[nm]=p
        pair=pos+'-'+neg
        preds.append(pd.concat([u[['person','device','row','act','fold']].assign(ds=ds,pair=pair),pd.DataFrame(pp)],axis=1))
        def score(ind):
            l=ind[y[ind]==0];r=ind[y[ind]==1]
            rec={}
            for nm,p in pp.items():
                rec[nm]=50*((p[l]<.5).mean()+(p[r]>=.5).mean())
                rec[nm+'_auc']=100*auc(p[r],p[l])
            for suffix in ('','_auc'):
                for x0,x1,name in [('AG','AD','original'),('AGO','ADO','plus_odd'),('AG_abs','AD_abs','plus_abs'),
                                       ('ADO','AD','gain_D'),('AGO','AG','gain_G'),('ADO','AD_abs','odd_v_abs'),
                                       ('ADO','AD_sq','odd_v_square'),('ADO_G','ADO','add_G'),('ADO','AG','acc_v_gyro')]:
                    rec[name+suffix]=rec[x0+suffix]-rec[x1+suffix]
                rec['interaction'+suffix]=rec['plus_odd'+suffix]-rec['original'+suffix]
            return rec
        for idp,idx in u.groupby('person').indices.items():
            l=idx[y[idx]==0];r=idx[y[idx]==1];a0=u.arrow.values;uq=u.unique.values
            ap.append(dict(ds=ds,pair=pair,person=idp,auc=100*auc(a0[l],a0[r]),ba=50*((a0[l]>0).mean()+(a0[r]<0).mean()),diff=a0[l].mean()-a0[r].mean(),
                 auc_dedup=100*auc(a0[l[uq[l]]],a0[r[uq[r]]])))
            comparisons.append(dict(ds=ds,person=idp,pair=pair,**score(idx)))
        if ds=='AICOS':
            for (idp,dev),idx in u.groupby(['person','device']).indices.items():
                devices.append(dict(ds=ds,person=idp,device=dev,pair=pair,**score(idx)))
    print('probe',ds,flush=True)
    return ar,ap,comparisons,devices,[[ds,*row] for row in coef],pd.concat(preds)
if __name__=='__main__':
    result=parallel(probe,DS,3)
    ar,ap,co,de,cf=[sum([r[i] for r in result],[]) for i in range(5)]
    summarise(ar,['ds','act'],'walk_arrow')
    summarise(ap,['ds','pair'],'walk_pairs')
    summarise(co,['ds','pair'],'probe')
    pd.DataFrame(de).to_csv(D/'device_raw.csv',index=False)
    summarise(pd.DataFrame(de).drop(columns='device'),['ds','pair'],'device_equal')
    pd.DataFrame(cf,columns=['ds','h','n_train_walk']+[i+str(l) for l in (1,2,4,8) for i in ('m','d','c')]).to_csv(D/'coefficients.csv',index=False)
    pd.concat([r[5] for r in result]).to_csv(D/'probe_predictions.csv.gz',index=False,float_format='%.9g')
